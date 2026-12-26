"""CLI: does the model add information beyond the closing line, and where does it lose to it? (offline)

    flock -x $LAB/data/artifacts/eval.lock python -m research.r2.run_market_info \
        --sport NBA --dev <DEV snapshot> --base configs/models/nba_v6.json --odds-dir <local odds dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from betting_analyst import model_lab
from research.r2.market_info import full_report
from research.r2.market_join import attach_market
from research.r2.run_r2_ab import summarize
from research.r2.sigma_test import run_with_oos


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", required=True, choices=["NBA", "NCAAB"])
    ap.add_argument("--dev", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--odds-dir", required=True)
    ap.add_argument("--mc-sims", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if "holdout" in str(a.dev).lower():
        raise SystemExit("refusing: final holdout must never be used for development runs")
    df = pd.read_csv(Path(a.dev) / f"{a.sport.lower()}_games.csv", parse_dates=["game_date"]).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    df, info = attach_market(df, Path(a.odds_dir) / f"{a.sport.lower()}.jsonl")
    cfg = model_lab.load_model_config(a.base)
    res, oos = run_with_oos(df, cfg, a.mc_sims)
    out = {"sport": a.sport, "model": cfg["model_version"], "market_join": {k: info[k] for k in ("coverage_pct", "sources")}, "summary": summarize(res), "report": full_report(oos)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.sport.lower()}_{cfg['model_version']}_marketinfo.json").write_text(json.dumps(out, indent=1))
    print(f"[{a.sport}] {cfg['model_version']} blend: {json.dumps(out['report']['blend'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
