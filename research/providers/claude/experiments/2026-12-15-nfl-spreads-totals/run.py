"""NFL spreads and totals against the closing line, on one identical cohort.

The shared lab scores the model's margin error over every game but the closing line's over
non-push games only. A push is a game the line got exactly right, so dropping pushes removes
zeros from the line's average. This script scores both on the same games, with intervals.

    PYTHONPATH=.:src python research/providers/claude/experiments/2026-12-15-nfl-spreads-totals/run.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import betting_analyst.model_lab as model_lab
from research.providers.claude.evaluation.oos_export import (
    WARMUP_FRAC,
    _scored_cohort,
    load_config,
    log_loss_vec,
    sha256_file,
    week_clusters,
)
from research.providers.claude.evaluation.stats import calibration_line, clustered_paired_bootstrap

DATA, CONFIG = Path("data/cache/nfl_games.csv"), Path("configs/models/nfl_v4.json")
MC_SIMS = 8000


def main() -> None:
    df = pd.read_csv(DATA)
    scored: list[tuple[np.ndarray, np.ndarray]] = []
    frames: list[pd.DataFrame] = []
    score, predict = model_lab._eval_prob_metrics, model_lab.ConfigurableEnsemble.predict_frame

    def rec_score(p, y, sport):
        scored.append((np.array(p, dtype=float), np.array(y)))
        return score(p, y, sport)

    def rec_predict(self, df_eval):
        out = predict(self, df_eval)
        frames.append(out.assign(game_id=df_eval["game_id"].to_numpy())[["game_id", "pred_margin_home", "pred_total"]])
        return out

    model_lab._eval_prob_metrics, model_lab.ConfigurableEnsemble.predict_frame = rec_score, rec_predict
    try:
        lab = model_lab.evaluate_config_walk_forward(
            df, load_config(CONFIG), warmup_frac=WARMUP_FRAC, mc_sims_per_game=MC_SIMS
        )
    finally:
        model_lab._eval_prob_metrics, model_lab.ConfigurableEnsemble.predict_frame = score, predict

    # The last prediction for a game is the walk-forward one; earlier calls are inner folds.
    preds = pd.concat(frames).drop_duplicates("game_id", keep="last")
    oos = _scored_cohort(df).merge(preds, on="game_id", validate="one_to_one")
    assert abs((oos["margin_home"] - oos["pred_margin_home"]).abs().mean() - lab["scoring_accuracy"]["ensemble_margin_mae"]) < 1e-3
    assert abs((oos["total_points"] - oos["pred_total"]).abs().mean() - lab["scoring_accuracy"]["ensemble_total_mae"]) < 1e-3

    out: dict = {
        "data_sha256": sha256_file(DATA),
        "config_sha256": sha256_file(CONFIG),
        "mc_sims": MC_SIMS,
        "dates": [str(oos["game_date"].min()), str(oos["game_date"].max())],
    }
    markets = {
        "spread": (oos["margin_home"], oos["pred_margin_home"], -oos["market_spread_home"], scored[-2]),
        "total": (oos["total_points"], oos["pred_total"], oos["market_total"], scored[-1]),
    }
    for name, (actual, pred, line, (p, y)) in markets.items():
        has = line.notna()
        push = (actual - line).abs() <= 1e-6
        rows = oos[has & ~push]
        assert np.array_equal(y, (actual > line)[has & ~push].astype(int).to_numpy())
        err_m, err_l = (actual - pred).abs()[has], (actual - line).abs()[has]
        out[name] = {
            "games_with_line": int(has.sum()),
            "pushes": int(push.sum()),
            "model_mae": round(float(err_m.mean()), 4),
            "line_mae_same_games": round(float(err_l.mean()), 4),
            "line_mae_as_lab_reports_it": round(float(err_l[~push[has]].mean()), 4),
            "mae_model_minus_line": clustered_paired_bootstrap(
                (err_m - err_l).to_numpy(), week_clusters(oos.loc[has, "game_date"])
            ),
            "cover_log_loss": round(float(log_loss_vec(p, y).mean()), 5),
            "coin_flip_log_loss": round(float(np.log(2)), 5),
            "cover_log_loss_minus_coin_flip": clustered_paired_bootstrap(
                log_loss_vec(p, y) - np.log(2), week_clusters(rows["game_date"])
            ),
            "calibration": calibration_line(p, y),
        }
    (Path(__file__).parent / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
