"""NFL Player Props Lab: walk-forward calibration backtest for the prop projection config.

There is no free archive of historical player-prop prices, so this lab cannot measure edge versus
the market. What it CAN measure, strictly out-of-sample, is whether the projection's probabilities
are honest: for every player-week it projects P(stat >= line) from prior games only, across a fixed
ladder of lines around the player's own baseline, and scores those probabilities against what
happened (log-loss, Brier, calibration slope, reliability by bucket).

An overconfident projection manufactures phantom "edges" against any market, so a config must win
here before it is promoted:

    python -m betting_analyst.props_lab --config configs/models/nfl_props_v3.json \
        --compare configs/models/nfl_props_v4.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from betting_analyst.model_lab import load_model_config, paired_bootstrap_delta
from betting_analyst.pm_us_props import (
    PROP_MARKET_MAP,
    compute_opponent_defense_multipliers,
    compute_population_prop_means,
    compute_position_defense_multipliers,
    fetch_and_cache_nfl_player_weeks,
    project_player_prop_prob,
)
from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR

PROPS_LAB_CACHE = DEFAULT_CACHE_DIR / "nfl_player_weeks_lab.csv"

# Line ladders mirroring typical Polymarket US rungs per prop type
PROP_LADDERS: dict[str, tuple[float, ...]] = {
    "INT": (1.0, 2.0),
    "REC": (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0),
    "REC_YDS": (20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0, 120.0),
    "RUSH_YDS": (20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0, 120.0),
    "PASS_YDS": (175.0, 200.0, 225.0, 250.0, 275.0, 300.0, 325.0),
    "PASS_TD": (1.0, 2.0, 3.0),
    "ANYTIME_TD": (1.0, 2.0),
    "SCRIM_YDS": (40.0, 60.0, 80.0, 100.0, 120.0, 140.0),
    "RUSH_ATT": (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0),
    "PASS_ATT": (26.0, 29.0, 32.0, 35.0, 38.0, 41.0),
    "PASS_COMP": (16.0, 18.0, 20.0, 22.0, 24.0, 26.0),
    "PPR_FPTS": (6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0),
}
_PASSING_STATS = {"passing_yards", "passing_tds", "interceptions", "attempts", "completions"}


def _game_total_lookup() -> dict[tuple[int, int, str], float]:
    """(season, week, team) -> closing game total, used for the game-environment multiplier."""
    path = DEFAULT_CACHE_DIR / "nfl_games.csv"
    if not path.exists():
        return {}
    g = pd.read_csv(path, usecols=lambda c: c in {"season", "week", "home_team", "away_team", "market_total"})
    if "market_total" not in g.columns:
        return {}
    out: dict[tuple[int, int, str], float] = {}
    for s, w, h, a, t in zip(g["season"], g["week"], g["home_team"], g["away_team"], g["market_total"]):
        if pd.notna(t):
            out[(int(s), int(w), str(h))] = float(t)
            out[(int(s), int(w), str(a))] = float(t)
    return out


def _home_win_prob_lookup() -> dict[tuple[int, int, str], float]:
    """(season, week, team) -> that team's closing de-vigged win probability (spread-script input)."""
    path = DEFAULT_CACHE_DIR / "nfl_games.csv"
    if not path.exists():
        return {}
    g = pd.read_csv(path, usecols=lambda c: c in {"season", "week", "home_team", "away_team", "market_fair_prob_home"})
    if "market_fair_prob_home" not in g.columns:
        return {}
    out: dict[tuple[int, int, str], float] = {}
    for s, w, h, a, p in zip(g["season"], g["week"], g["home_team"], g["away_team"], g["market_fair_prob_home"]):
        if pd.notna(p):
            out[(int(s), int(w), str(h))] = float(p)
            out[(int(s), int(w), str(a))] = 1.0 - float(p)
    return out


def _script_multiplier(prop_type: str, team_wp: float | None, strength: float) -> float:
    """Same favourite/underdog game-script scaling the live props scan applies."""
    if team_wp is None or strength <= 0.0 or prop_type == "INT":
        return 1.0
    wp_delta = team_wp - 0.50
    if prop_type in {"RUSH_YDS", "RUSH_ATT"}:
        return float(np.clip(1.0 + strength * wp_delta, 0.92, 1.08))
    if prop_type in {"PASS_YDS", "PASS_ATT", "PASS_COMP", "REC", "REC_YDS"}:
        return float(np.clip(1.0 - 0.5 * strength * wp_delta, 0.94, 1.06))
    if prop_type in {"ANYTIME_TD", "PASS_TD", "PPR_FPTS"}:
        return float(np.clip(1.0 + 0.6 * strength * wp_delta, 0.94, 1.06))
    return 1.0


def _eligible(stat_col: str, hist: pd.DataFrame, row: pd.Series) -> bool:
    """Only score props a book would plausibly list for this player this week."""
    if stat_col in _PASSING_STATS:
        return str(row["position"]) == "QB" and float(row["attempts"]) >= 10 and float(hist["attempts"].tail(3).mean()) >= 15
    recent = hist.tail(4)
    if stat_col in {"receptions", "receiving_yards"}:
        return float(recent["targets"].mean()) >= 3.5
    if stat_col in {"rushing_yards", "carries"}:
        return float(recent["carries"].mean()) >= 6.0
    return float((recent["targets"] + recent["carries"]).mean()) >= 5.0


def evaluate_props_config(
    config: dict[str, Any],
    df_players: pd.DataFrame,
    eval_seasons: Sequence[int],
    min_week: int = 4,
    min_prior_games: int = 5,
) -> pd.DataFrame:
    """Return one row per (player-week, prop, line) with the walk-forward projected probability."""
    proj_cfg = config.get("projection", {})
    env_strength = float(proj_cfg.get("game_total_scale_strength", 0.0))
    script_strength = float(proj_cfg.get("spread_script_strength", 0.0))
    use_pos_def = bool(proj_cfg.get("use_position_defense", False))
    totals = _game_total_lookup()
    win_probs = _home_win_prob_lookup() if script_strength > 0.0 else {}
    df = df_players[df_players["player_norm"].notna() & (df_players["player_norm"].astype(str).str.len() > 0)]
    df = df.sort_values(["season", "week"]).reset_index(drop=True)
    by_player = {k: v for k, v in df.groupby("player_norm", sort=False)}
    rows: list[dict[str, Any]] = []

    for season in eval_seasons:
        weeks = sorted(int(w) for w in df.loc[df["season"] == season, "week"].unique())
        for week in weeks:
            if week < min_week:
                continue
            past = df[(df["season"] < season) | ((df["season"] == season) & (df["week"] < week))]
            def_kwargs = {
                "shrinkage": float(proj_cfg.get("opp_defense_shrinkage", 0.45)),
                "clip_min": float(proj_cfg.get("opp_defense_clip_min", 0.80)),
                "clip_max": float(proj_cfg.get("opp_defense_clip_max", 1.25)),
            }
            pos_mults: dict[tuple[str, str, str], float] = {}
            if use_pos_def:
                pos_mults, opp_mults = compute_position_defense_multipliers(past, **def_kwargs)
            else:
                opp_mults = compute_opponent_defense_multipliers(past, **def_kwargs)
            pop_means = compute_population_prop_means(past)
            cur = df[(df["season"] == season) & (df["week"] == week)]
            for _, r in cur.iterrows():
                p_all = by_player[r["player_norm"]]
                hist = p_all[(p_all["season"] < season) | ((p_all["season"] == season) & (p_all["week"] < week))]
                if len(hist) < min_prior_games:
                    continue
                stint = hist[hist["team"] == r["team"]]
                tot = totals.get((int(season), int(week), str(r["team"])))
                env = 1.0
                if tot is not None and env_strength > 0.0:
                    env = float(np.clip(1.0 + env_strength * ((tot - 44.5) / 44.5), 0.88, 1.12))
                team_wp = win_probs.get((int(season), int(week), str(r["team"])))
                pos = str(r["position"]).upper()
                opp = str(r["opponent_team"])

                for _, (prop_type, stat_col, family) in PROP_MARKET_MAP.items():
                    if not _eligible(stat_col, hist, r):
                        continue
                    p_sub = stint if (len(stint) >= 3 or (stat_col in _PASSING_STATS and len(stint) >= 2)) else hist
                    base = float(hist[stat_col].tail(16).mean())
                    actual = float(r[stat_col])
                    opp_m = opp_mults.get((opp, stat_col), 1.0)
                    if use_pos_def and pos in {"QB", "RB", "WR", "TE"}:
                        opp_m = pos_mults.get((opp, pos, stat_col), opp_m)
                    prop_env = (1.0 if prop_type == "INT" else env) * _script_multiplier(prop_type, team_wp, script_strength)
                    for line in PROP_LADDERS[prop_type]:
                        # Same rung set for every config: lines within a tradable band of the long-run baseline
                        if family == "count":
                            if not (0.25 * line <= base + 0.35 <= 2.5 * line):
                                continue
                        elif not (0.45 * base <= line <= 1.9 * base):
                            continue
                        proj = project_player_prop_prob(
                            p_sub,
                            stat_col=stat_col,
                            dist_family=family,
                            line=line,
                            opp_multiplier=opp_m,
                            proj_cfg=proj_cfg,
                            game_env_multiplier=prop_env,
                            population_mean=pop_means.get((str(r["position"]), stat_col)),
                        )
                        if proj is None:
                            continue
                        rows.append(
                            {
                                "key": f"{season}-{week}-{r['player_norm']}-{prop_type}-{line:g}",
                                "season": int(season),
                                "week": int(week),
                                "prop_type": prop_type,
                                "line": line,
                                "prob": float(proj["prob_yes"]),
                                "proj_mean": float(proj["proj_mean"]),
                                "actual": actual,
                                "hit": int(actual >= line),
                            }
                        )
    return pd.DataFrame(rows)


def summarize_props_eval(ev: pd.DataFrame) -> dict[str, Any]:
    """Proper-scoring + calibration summary overall and by prop type."""

    def _block(d: pd.DataFrame) -> dict[str, float]:
        p = np.clip(d["prob"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
        y = d["hit"].to_numpy(dtype=np.float64)
        lg = np.log(p / (1.0 - p)).reshape(-1, 1)
        slope = float("nan")
        if len(np.unique(y)) == 2 and len(d) >= 200:
            slope = float(LogisticRegression(C=1e6, max_iter=500).fit(lg, y).coef_[0][0])
        conf = d[(d["prob"] >= 0.60) | (d["prob"] <= 0.40)]
        conf_p = np.where(conf["prob"] >= 0.5, conf["prob"], 1.0 - conf["prob"])
        conf_hit = np.where(conf["prob"] >= 0.5, conf["hit"], 1 - conf["hit"])
        return {
            "n": int(len(d)),
            "log_loss": round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 5),
            "brier": round(float(np.mean((p - y) ** 2)), 5),
            "base_rate_log_loss": round(float(-np.mean(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean()))), 5) if 0 < y.mean() < 1 else float("nan"),
            "calibration_slope": round(slope, 3),
            "confident_n": int(len(conf)),
            "confident_pred_pct": round(100.0 * float(conf_p.mean()), 2) if len(conf) else float("nan"),
            "confident_hit_pct": round(100.0 * float(conf_hit.mean()), 2) if len(conf) else float("nan"),
        }

    out: dict[str, Any] = {"overall": _block(ev), "by_prop": {k: _block(v) for k, v in ev.groupby("prop_type")}}
    buckets = pd.cut(ev["prob"], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    rel = ev.groupby(buckets, observed=True).agg(n=("hit", "size"), pred=("prob", "mean"), actual=("hit", "mean"))
    out["reliability"] = [
        {"bucket": str(idx), "n": int(r["n"]), "pred_pct": round(100 * r["pred"], 1), "actual_pct": round(100 * r["actual"], 1)}
        for idx, r in rel.iterrows()
    ]
    return out


def format_props_report(name: str, summ: dict[str, Any]) -> str:
    lines = [
        f"\n{'=' * 92}",
        f"  PROPS LAB WALK-FORWARD CALIBRATION: {name}",
        f"{'=' * 92}",
        f"{'PROP':<11} {'N':>7} {'LOG-LOSS':>9} {'BASE LL':>9} {'BRIER':>8} {'SLOPE':>6} | {'CONF N':>7} {'PRED%':>6} {'HIT%':>6}",
        "-" * 92,
    ]
    for label, b in [("ALL", summ["overall"])] + sorted(summ["by_prop"].items()):
        lines.append(
            f"{label:<11} {b['n']:>7} {b['log_loss']:>9.5f} {b['base_rate_log_loss']:>9.5f} {b['brier']:>8.5f} {b['calibration_slope']:>6.3f} | "
            f"{b['confident_n']:>7} {b['confident_pred_pct']:>6.1f} {b['confident_hit_pct']:>6.1f}"
        )
    lines.append("SLOPE: 1.0 = calibrated, <1 = overconfident. CONF = picks where model prob is >=60% for its side.")
    lines.append("Reliability: " + " | ".join(f"{r['bucket']} n={r['n']} pred {r['pred_pct']} act {r['actual_pct']}" for r in summ["reliability"]))
    return "\n".join(lines)


def load_lab_player_weeks(seasons: Sequence[int], force_refresh: bool = False) -> pd.DataFrame:
    return fetch_and_cache_nfl_player_weeks(seasons=tuple(seasons), cache_path=PROPS_LAB_CACHE, force_refresh=force_refresh)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Walk-forward calibration backtest for NFL player-prop projection configs.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--compare", type=str, default=None)
    parser.add_argument("--history-seasons", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    parser.add_argument("--eval-seasons", type=int, nargs="+", default=[2025, 2026])
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)

    df = load_lab_player_weeks(args.history_seasons, force_refresh=args.refresh)
    cfg_a = load_model_config(args.config)
    ev_a = evaluate_props_config(cfg_a, df, args.eval_seasons)
    print(format_props_report(str(cfg_a["model_version"]), summarize_props_eval(ev_a)))
    if args.compare:
        cfg_b = load_model_config(args.compare)
        ev_b = evaluate_props_config(cfg_b, df, args.eval_seasons)
        print(format_props_report(str(cfg_b["model_version"]), summarize_props_eval(ev_b)))

        def _pg(ev: pd.DataFrame) -> pd.DataFrame:
            p = np.clip(ev["prob"].to_numpy(), 1e-4, 1 - 1e-4)
            y = ev["hit"].to_numpy()
            return pd.DataFrame({"game_id": ev["key"], "log_loss": -(y * np.log(p) + (1 - y) * np.log(1 - p)), "brier": (p - y) ** 2})

        print(f"\nA/B ({cfg_a['model_version']} vs {cfg_b['model_version']}) paired bootstrap on shared rungs (positive = second better; 90% CI):")
        for metric in ("log_loss", "brier"):
            bs = paired_bootstrap_delta(_pg(ev_a), _pg(ev_b), metric=metric)
            sig = bs["ci_lo"] > 0 or bs["ci_hi"] < 0
            print(
                f"  {metric:<9} n={bs['n']} delta={bs['delta']:+.5f} CI=[{bs['ci_lo']:+.5f}, {bs['ci_hi']:+.5f}] "
                f"P(second better)={bs['p_b_better']:.3f} {'SIGNIFICANT' if sig else 'within noise'}"
            )


if __name__ == "__main__":
    main()
