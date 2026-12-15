"""Offline Walk-Forward Evaluator for NCAAF (College Football) in Quant Lab V2.

Reuses `betting_analyst.model_lab` untouched (preserving frozen serving module hashes
in `INCUMBENT_FREEZE.json`) by dispatching NCAAF through football Student-t MC and
score floors (`min_score_floor=6.0`) on immutable `ncaaf_games.csv`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from betting_analyst.model_lab import (
    evaluate_config_walk_forward,
    format_lab_report,
    load_model_config,
)
from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR


def evaluate_ncaaf_config(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    mc_sims_per_game: int = 500,
) -> dict[str, Any]:
    """Evaluate an NCAAF JSON config using model_lab's football Student-t MC without modifying model_lab.py."""
    eval_cfg = dict(config)
    eval_cfg["sport"] = "NFL"  # triggers football score floor (6.0) + Student-t key-number MC
    res = evaluate_config_walk_forward(df, eval_cfg, mc_sims_per_game=mc_sims_per_game)
    res["sport"] = "NCAAF"
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Quant Lab V2 NCAAF Walk-Forward A/B Evaluator.")
    parser.add_argument("--config", type=str, required=True, help="Baseline NCAAF JSON config.")
    parser.add_argument("--compare", type=str, default=None, help="Optional challenger NCAAF JSON config.")
    parser.add_argument("--data", type=Path, default=DEFAULT_CACHE_DIR / "ncaaf_games.csv")
    parser.add_argument("--mc-sims", type=int, default=500)
    args = parser.parse_args()

    cfg_a = load_model_config(args.config)
    df = pd.read_csv(args.data)
    res_a = evaluate_ncaaf_config(df, cfg_a, mc_sims_per_game=args.mc_sims)
    print(format_lab_report(res_a))

    if args.compare:
        cfg_b = load_model_config(args.compare)
        res_b = evaluate_ncaaf_config(df, cfg_b, mc_sims_per_game=args.mc_sims)
        print(format_lab_report(res_b))
        ll_a = res_a["models"]["final_ml_plus_mc_hybrid"]["log_loss"]
        ll_b = res_b["models"]["final_ml_plus_mc_hybrid"]["log_loss"]
        br_a = res_a["models"]["final_ml_plus_mc_hybrid"]["brier"]
        br_b = res_b["models"]["final_ml_plus_mc_hybrid"]["brier"]
        winner = cfg_b["model_version"] if ll_b < ll_a else cfg_a["model_version"]
        print(
            f"\nA/B COMPARISON ({cfg_a['model_version']} vs {cfg_b['model_version']}): "
            f"LogLoss delta = {ll_a - ll_b:+.5f} | Brier delta = {br_a - br_b:+.5f} | WINNER = {winner}"
        )


if __name__ == "__main__":
    main()
