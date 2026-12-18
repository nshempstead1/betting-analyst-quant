"""Unified CLI for Shared Research Evaluation & Flagship NCAAB Walk-Forward Benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.evaluation.framework import run_flagship_ncaab_benchmark
from research.shared.adapters import get_provider_coverage_matrix
from research.shared.db import DEFAULT_LAKE_ROOT, ResearchDatabase
from research.shared.odds import estimate_odds_api_historical_credits


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared Quantitative Sports Research CLI (Strictly Read-Only)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_manifest = sub.add_parser("manifest", help="Print research lake table counts & deterministic snapshot hash")
    p_manifest.add_argument("--lake-root", default=str(DEFAULT_LAKE_ROOT))

    sub.add_parser("providers", help="Print the 10-provider coverage, licensing, cost, and credential-presence matrix")

    p_est = sub.add_parser("estimate-odds-credits", help="Estimate The Odds API historical backfill credit consumption")
    p_est.add_argument("--sports", default="NCAAB,NFL,NBA,NHL")
    p_est.add_argument("--seasons", type=int, default=2)
    p_est.add_argument("--regions", default="eu")

    p_bench = sub.add_parser("benchmark-ncaab", help="Run flagship NCAAB chronological walk-forward benchmark")
    p_bench.add_argument("--lake-root", default=str(DEFAULT_LAKE_ROOT))
    p_bench.add_argument("--max-games", type=int, default=1200)
    p_bench.add_argument("--horizon-hours", type=float, default=6.0)
    p_bench.add_argument("--bootstrap", type=int, default=300)
    p_bench.add_argument("--out", default="")

    args = parser.parse_args()
    if args.cmd == "manifest":
        db = ResearchDatabase(args.lake_root, read_only=True)
        print(json.dumps(db.snapshot_manifest(), indent=2))
    elif args.cmd == "providers":
        print(json.dumps(get_provider_coverage_matrix(), indent=2))
    elif args.cmd == "estimate-odds-credits":
        sports = [s.strip().upper() for s in args.sports.split(",") if s.strip()]
        regions = [r.strip().lower() for r in args.regions.split(",") if r.strip()]
        out = estimate_odds_api_historical_credits(
            sports=sports,
            seasons_by_sport={s: args.seasons for s in sports},
            regions=regions,
        )
        print(json.dumps(out, indent=2))
    elif args.cmd == "benchmark-ncaab":
        report = run_flagship_ncaab_benchmark(
            lake_root=args.lake_root,
            max_games=args.max_games,
            horizon_hours=args.horizon_hours,
            n_bootstrap=args.bootstrap,
        )
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        summary = {
            "sport": report["sport"],
            "experiment_id": report["experiment_id"],
            "data_snapshot_hash": report["data_snapshot_hash"],
            "holdout_split": report["holdout_split"],
            "candidate": {k: v for k, v in report["candidate"].items() if k != "calibration_bins"},
            "simple_elo_delta": report["benchmarks"]["simple_elo"]["paired_bootstrap_vs_candidate"],
            "contemp_market_coverage": report["benchmarks"]["contemporaneous_novig_market"]["coverage"],
            "bias_axes": list(report["bias_reports"].keys()),
        }
        print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
