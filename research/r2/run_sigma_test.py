"""CLI: variance-scaled tail calibration test on one sport (offline; closing lines used for scoring only).

    flock -x $LAB/data/artifacts/eval.lock python -m research.r2.run_sigma_test \
        --sport NBA --dev <DEV snapshot> --base configs/models/nba_v6.json --odds-dir <local odds dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from betting_analyst import model_lab
from betting_analyst.r2_features import add_r2_features
from research.r2.market_join import attach_market
from research.r2.run_r2_ab import summarize
from research.r2.sigma_test import run_with_oos, sigma_scaling_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", required=True, choices=["NBA", "NCAAB"])
    ap.add_argument("--dev", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--odds-dir", default=None)
    ap.add_argument("--mc-sims", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if "holdout" in str(a.dev).lower():
        raise SystemExit("refusing: final holdout must never be used for development runs")

    df = pd.read_csv(Path(a.dev) / f"{a.sport.lower()}_games.csv", parse_dates=["game_date"]).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    market_info = None
    if a.odds_dir:
        df, market_info = attach_market(df, Path(a.odds_dir) / f"{a.sport.lower()}.jsonl")
        print(f"[{a.sport}] market join: {json.dumps(market_info)}", flush=True)
    cfg = model_lab.load_model_config(a.base)
    res, oos = run_with_oos(df, cfg, a.mc_sims)
    r2 = add_r2_features(df, a.sport)[["game_id", "r2_sigma_margin_hat", "r2_sigma_total_hat"]]
    oos = oos.drop(columns=[c for c in ("r2_sigma_margin_hat", "r2_sigma_total_hat") if c in oos.columns]).merge(r2, on="game_id", how="left")
    rep = sigma_scaling_report(oos)
    out = {"sport": a.sport, "base": cfg["model_version"], "market_join": market_info, "base_summary": summarize(res), "sigma_scaling": rep}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.sport.lower()}_sigma.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["base_summary"]), flush=True)
    print(json.dumps(rep, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
