"""Antigravity V4 End-to-End 5-Sport Runner — Executes STRICTLY as isolated `antigravity-research` OS User!

Trains & chronologically evaluates ALL 5 sports (NFL, NBA, NHL, NCAAB, NCAAF) x ALL 5 model families:
  A: ag_v4_fundamental      (pure raw warehouse only)
  B: ag_v4_enhanced         (authorized non-market external data: KenPom PIT / NFL injuries)
  C: ag_v4_market_informed  (nonlinear stack of A + opening market)
  D: ag_v4_market_residual  (LightGBM residual offset learning from logit(open_p_home))
  E: ag_v4_baseline_glm     (simple regularized GLM/Ridge baseline)

Outputs under `/opt/quant-lab-v2/workspaces/antigravity/independent-v4/`:
- `predictions/<sport>_<family>_oof.csv`
- `artifacts/<sport>_<family>.pkl` (with SHA-256)
- `receipts/<sport>_<family>_receipt.json` (programmatic DatasetAccessTracker evidence!)
- `experiments/<sport>_summary.json` & `experiments/all_sports_summary.json`
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import pathlib
import pickle
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

from betting_analyst.antigravity_v4.engine import run_expanding_walk_forward_suite
from betting_analyst.antigravity_v4.feature_builders import (
    build_nba_dataset,
    build_ncaab_dataset,
    build_ncaaf_dataset,
    build_nfl_dataset,
    build_nhl_dataset,
)
from betting_analyst.utilization_receipts import (
    DatasetAccessTracker,
    ModelUtilizationReceipt,
    sha256_file,
    utc_now_iso,
    validate_receipt,
)

DEFAULT_WORKSPACE = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4")

SPORT_BUILDERS = {
    "NFL": build_nfl_dataset,
    "NBA": build_nba_dataset,
    "NHL": build_nhl_dataset,
    "NCAAB": build_ncaab_dataset,
    "NCAAF": build_ncaaf_dataset,
}

FAMILY_META = {
    "ag_v4_baseline_glm": ("BASELINE", "Regularized Logistic/Ridge Baseline (Raw Warehouse)"),
    "ag_v4_fundamental": ("FUNDAMENTAL", "Antigravity V4 Nonlinear Distributional Stack (LGBM + XGB + SplineGAM + Quantile)"),
    "ag_v4_enhanced": ("ENHANCED", "Antigravity V4 Nonlinear Distributional Stack + Authorized Non-Market External"),
    "ag_v4_market_informed": ("MARKET_INFORMED", "Antigravity V4 Nonlinear Distributional Stack + Pregame Opening Market"),
    "ag_v4_market_residual": ("MARKET_RESIDUAL", "Antigravity V4 LightGBM Log-Odds Residual Offset Booster (init=logit(open))"),
}


def run_sport(sport: str, *, workspace: pathlib.Path, code_commit: str, fast_mode: bool = False) -> Dict[str, Any]:
    sp = sport.upper()
    t0 = time.time()
    print(f"\n================ ANTIGRAVITY V4: {sp} (user={getpass.getuser()}) ================", flush=True)

    # Track ALL raw-warehouse / KenPom PIT reads programmatically!
    tracker = DatasetAccessTracker(
        allowed_data_classes=("RAW_EVENT", "RAW_BOX_STATS", "ROSTER_AVAILABILITY", "SCHEDULE_VENUE", "EXTERNAL_RATING_PIT")
    )
    bundle = SPORT_BUILDERS[sp](tracker)
    df = bundle["df"]
    access_summary = tracker.summary()
    print(
        f"  [{sp}] Built feature matrix: games={len(df):,}, raw_files={access_summary['files_consumed_count']}, "
        f"raw_rows={access_summary['raw_rows_processed']:,}, seasons={sorted(df['season'].unique().tolist())}",
        flush=True,
    )

    # Compute access log SHA-256
    al_dir = workspace / "receipts"
    al_dir.mkdir(parents=True, exist_ok=True)
    al_path = al_dir / f"{sp.lower()}_dataset_access_log.json"
    al_path.write_text(json.dumps(access_summary, indent=2), encoding="utf-8")
    al_sha = sha256_file(al_path)

    res = run_expanding_walk_forward_suite(
        df,
        sport=sp,
        fundamental_features=bundle["fundamental_features"],
        enhanced_features=bundle["enhanced_features"],
        baseline_features=bundle["baseline_features"],
        feature_groups=bundle["feature_groups"],
        eval_seasons=bundle["eval_seasons"],
        seed=42,
        fast_mode=fast_mode,
    )

    pred_dir = workspace / "predictions"
    art_dir = workspace / "artifacts"
    exp_dir = workspace / "experiments"
    for d in (pred_dir, art_dir, exp_dir):
        d.mkdir(parents=True, exist_ok=True)

    receipt_paths: Dict[str, str] = {}
    for fam, metrics in res["families"].items():
        oof_df = res["oof_frames"][fam]
        oof_path = pred_dir / f"{sp.lower()}_{fam}_oof.csv"
        oof_df.to_csv(oof_path, index=False)

        art_path = art_dir / f"{sp.lower()}_{fam}.pkl"
        with art_path.open("wb") as fh:
            pickle.dump(res["artifacts"].get(fam), fh)
        art_sha = sha256_file(art_path)

        fam_cls, arch_desc = FAMILY_META[fam]
        feats_used = (
            bundle["baseline_features"] if fam == "ag_v4_baseline_glm"
            else bundle["enhanced_features"] if fam == "ag_v4_enhanced"
            else res["artifacts"].get(fam, {}).get("features", bundle["fundamental_features"])
        )

        # Build strictly scoped access sample (for FUNDAMENTAL, filter out KenPom PIT if NCAAB)
        scoped_events = [
            e for e in access_summary["access_log"]
            if fam_cls != "FUNDAMENTAL" or e["data_class"] != "EXTERNAL_RATING_PIT"
        ]
        scoped_rows = sum(e["rows_read"] for e in scoped_events)
        scoped_sources = sorted({e["source"] for e in scoped_events if e["source"]})
        scoped_seasons = sorted({e["season"] for e in scoped_events if e["season"]})

        receipt = ModelUtilizationReceipt(
            model_owner="antigravity",
            sport=sp,
            model_version=f"{fam}_v4.0",
            model_architecture=arch_desc,
            model_family=fam_cls,
            lifecycle_stage="HISTORICALLY_TESTED",
            dataset_release_ids=access_summary["release_ids"],
            files_consumed_count=len(scoped_events),
            sources_consumed=scoped_sources,
            historical_seasons_consumed=scoped_seasons,
            raw_rows_processed=scoped_rows,
            unique_historical_games_processed=int(len(df)),
            training_examples_generated=int(len(df) - len(oof_df)),
            oos_games_evaluated=int(len(oof_df)),
            features_generated=list(bundle["enhanced_features"]),
            features_passed_to_training=list(feats_used),
            features_used_at_live_inference=[],  # Honestly empty until promoted to live inference!
            excluded_datasets_and_reasons=access_summary["excluded_datasets"],
            last_successful_training_utc=utc_now_iso(),
            last_successful_inference_utc=None,
            model_artifact_path=str(art_path),
            model_artifact_sha256=art_sha,
            code_commit=code_commit,
            training_config={
                "eval_seasons": list(bundle["eval_seasons"]),
                "walk_forward": "whole_date_expanding_midseason_refit",
                "nested_temporal_cv": True,
                "hyperparams": res["artifacts"].get(fam, {}).get("hyperparams", {}),
            },
            test_results={
                "n_oos_games": metrics["n_games"],
                "log_loss": metrics["log_loss"],
                "brier": metrics["brier"],
                "ece": metrics["ece"],
                "margin_mae": metrics["margin_mae"],
                "total_mae": metrics["total_mae"],
                "ats_accuracy_open": metrics["ats_accuracy_open"],
                "ou_accuracy_open": metrics["ou_accuracy_open"],
            },
            prospective_registration_status="READY_FOR_BLIND_REGISTRATION",
            execution_os_user=getpass.getuser(),
            programmatic_evidence_verified=True,
            access_log_sample=scoped_events[:12],
            access_log_sha256=al_sha,
        )
        r_path = al_dir / f"{sp.lower()}_{fam}_receipt.json"
        receipt.save(r_path)
        v = validate_receipt(r_path)
        if not v["ok"]:
            raise RuntimeError(f"Receipt validation failed for {sp}/{fam}: {v['errors']}")
        receipt_paths[fam] = str(r_path)

        print(
            f"  [{sp}] {fam:24s} ({fam_cls:15s}): N={metrics['n_games']:5d}, LL={metrics['log_loss']:.5f}, "
            f"Brier={metrics['brier']:.5f}, ECE={metrics['ece']:.5f}, MargMAE={metrics['margin_mae']:.3f}, TotMAE={metrics['total_mae']:.3f}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 1)
    summary_clean = {
        "sport": sp,
        "completed_utc": utc_now_iso(),
        "elapsed_sec": elapsed,
        "execution_os_user": getpass.getuser(),
        "raw_warehouse_release_id": access_summary["release_ids"].get("raw_warehouse"),
        "raw_files_consumed": access_summary["files_consumed_count"],
        "raw_rows_processed": access_summary["raw_rows_processed"],
        "unique_games_total": int(len(df)),
        "families": res["families"],
        "ablations": res["ablations"],
        "receipts": receipt_paths,
    }
    (exp_dir / f"{sp.lower()}_summary.json").write_text(json.dumps(summary_clean, indent=2), encoding="utf-8")
    print(f"  [{sp}] Completed in {elapsed}s", flush=True)
    return summary_clean


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Antigravity V4 independent 5-sport nonlinear distributional research suite")
    parser.add_argument("--sports", nargs="+", default=["NFL", "NBA", "NHL", "NCAAB", "NCAAF"])
    parser.add_argument("--workspace", type=pathlib.Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--commit", type=str, default="antigravity_v4_dev")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    # Enforce strict OS isolation: refuse running research training as root!
    if os.geteuid() == 0:
        raise PermissionError("Refusing to run Antigravity V4 research training as root! Run as unprivileged `antigravity-research`.")

    all_res: Dict[str, Any] = {"run_utc": utc_now_iso(), "os_user": getpass.getuser(), "sports": {}}
    for sp in args.sports:
        all_res["sports"][sp.upper()] = run_sport(sp, workspace=args.workspace, code_commit=args.commit, fast_mode=args.fast)

    out_all = args.workspace / "experiments" / "all_sports_summary.json"
    out_all.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\n=== ALL SPORTS COMPLETE -> {out_all} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
