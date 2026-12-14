"""Walk-Forward Multi-Sport Backtest & Model Audit Runner (NFL, NBA, NHL)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from betting_analyst.models import (
    DEFAULT_MODELS_DIR,
    MultiSportEnsemble,
    run_walk_forward_backtest,
    save_backtest_summary,
)
from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR


def _format_sport_report(sport: str, m: dict[str, Any]) -> str:
    lines = [
        f"\n{'=' * 78}",
        f"  {sport} WALK-FORWARD OUT-OF-SAMPLE BACKTEST ({m['oos_eval_games']} OOS games | {m['oos_date_range']})",
        f"{'=' * 78}",
        f"{'MODEL':<32} {'LOG-LOSS':>10} {'BRIER':>10} {'ECE':>9} {'ACC%':>8}",
        "-" * 74,
    ]
    for name, vals in m["models"].items():
        lines.append(
            f"{name:<32} {vals['log_loss']:>10.5f} {vals['brier']:>10.5f} {vals['ece']:>9.5f} {vals['accuracy_pct']:>7.2f}%"
        )
    sc = m["scoring_accuracy"]
    lines.append("-" * 74)
    lines.append(
        f"Margin MAE: Public Avg = {sc['public_avg_margin_mae']:.3f} | Ensemble = {sc['ensemble_margin_mae']:.3f}"
        + (f" | Vegas = {sc['vegas_spread_mae']:.3f}" if "vegas_spread_mae" in sc else "")
    )
    lines.append(
        f"Total  MAE: Public Avg = {sc['public_avg_total_mae']:.3f} | Ensemble = {sc['ensemble_total_mae']:.3f}"
        + (f" | Vegas = {sc['vegas_total_mae']:.3f}" if "vegas_total_mae" in sc else "")
    )
    evp = m["edge_vs_public"]
    lines.append(
        f"Edge vs Public Baselines: LogLoss {evp['log_loss_improvement']:+.5f} | "
        f"Brier {evp['brier_improvement']:+.5f} | Margin MAE {evp['margin_mae_improvement']:+.3f} | "
        f"BEATS PUBLIC = {evp['beats_public_baselines']}"
    )
    if "market_benchmark" in m:
        mb = m["market_benchmark"]
        lines.append("-" * 74)
        lines.append(
            f"Vegas Closing Line Benchmark ({mb['n_games_with_closing_lines']} games): "
            f"Optimal Model Blend Weight = {mb['optimal_model_blend_weight']:.2f} | "
            f"2nd-Half Vegas LL = {mb['vegas_2nd_half_log_loss']:.5f} vs Blended LL = {mb['blended_2nd_half_log_loss']:.5f}"
        )
        lines.append("Guarded Betting Backtest vs Real Closing Lines (ML / Spreads ATS / Totals O/U):")
        bt_mkt = mb.get("betting_backtest_vs_close", {})
        for mkt_name, buckets in bt_mkt.items():
            lines.append(f"  [{mkt_name.upper()}]")
            for thresh, stats in buckets.items():
                extra = (
                    f" | 0.25x Kelly End: ${stats['kelly_end_bankroll']:>8.2f} (MaxDD {stats['kelly_max_dd_pct']:.1f}%)"
                    if "kelly_end_bankroll" in stats
                    else (f" | Pushes: {int(stats.get('pushes', 0))}" if "pushes" in stats else "")
                )
                lines.append(
                    f"    {thresh:<12} | Bets: {int(stats['bets']):>4d} | Win%: {stats['win_rate_pct']:>5.1f}% | "
                    f"Flat ROI: {stats['flat_roi_pct']:>+6.2f}%{extra}"
                )
    return "\n".join(lines)


def run_all_backtests(
    sports: tuple[str, ...] = ("NFL", "NBA", "NHL"),
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_dir: Path = DEFAULT_MODELS_DIR,
    mc_sims: int = 4_000,
) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for sport in sports:
        path = cache_dir / f"{sport.lower()}_games.csv"
        if not path.exists():
            print(f"[SKIP] {sport}: cache file not found at {path}")
            continue
        df = pd.read_csv(path)
        rep = run_walk_forward_backtest(
            df,
            sport=sport,
            warmup_frac=0.40,
            n_refits=8,
            run_mc_sim_eval=True,
            mc_sims_per_game=mc_sims,
        )
        reports[sport] = rep
        print(_format_sport_report(sport, rep["metrics"]))

        # Fit final production ensemble on full history & save summary metadata
        final_ens = MultiSportEnsemble(sport).fit(df)
        meta_path = out_dir / f"{sport.lower()}_model_meta.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(
                {
                    "sport": sport,
                    "trained_games": int(len(df)),
                    "date_range": f"{df['game_date'].min()} -> {df['game_date'].max()}",
                    "n_features": len(final_ens.feature_cols),
                    "features": final_ens.feature_cols,
                    "prob_weights": {
                        "structural_elo": final_ens.prob_weights[0],
                        "linear_logistic": final_ens.prob_weights[1],
                        "xgboost": final_ens.prob_weights[2],
                    },
                    "temperature_calibration": {
                        "temperature": round(final_ens.calibrator.temperature, 4),
                        "bias": round(final_ens.calibrator.bias, 4),
                        "is_fitted": final_ens.calibrator.is_fitted,
                    },
                    "margin_residual_std": round(final_ens.margin_std, 3),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if reports:
        saved = save_backtest_summary(reports, out_dir / "backtest_report.json")
        print(f"\nSaved full backtest report to: {saved}")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run chronological walk-forward backtests across NFL, NBA, NHL.")
    parser.add_argument("--sports", nargs="+", default=["NFL", "NBA", "NHL"])
    parser.add_argument("--mc-sims", type=int, default=4_000)
    args = parser.parse_args()
    run_all_backtests(sports=tuple(s.upper() for s in args.sports), mc_sims=args.mc_sims)
