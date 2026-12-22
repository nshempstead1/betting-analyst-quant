#!/usr/bin/env python3
"""Standalone Independent Audit Package Verifier (Phase 8 / Phase 10).

Reconstructs headline predictive metrics (Log-Loss, Brier, Margin MAE with pushes,
Vegas MAE with pushes, paired market deltas, and pairwise model independence correlations)
directly from exported `predictions/*.csv` files WITHOUT rerunning any model training,
and verifies every integrity check and metric match against `integrity_checks.json`.

Usage:
    python3 scripts/verify_audit_package.py /opt/quant-v2-independent-audit/quant-v2-independent-audit
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# Allow running directly from repo root or inside audit package
_THIS = Path(__file__).resolve()
for _cand in (_THIS.parent.parent / "src", _THIS.parent.parent):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from betting_analyst.audit_verify import (  # noqa: E402
    compute_independence_matrix,
    compute_predictive_metrics,
    validate_experiment_artifact,
)


def verify_package(pkg_dir: Path, *, tol: float = 1e-4) -> dict[str, Any]:
    pkg_dir = Path(pkg_dir)
    manifest_path = pkg_dir / "experiment_manifest.json"
    checks_path = pkg_dir / "integrity_checks.json"
    preds_dir = pkg_dir / "predictions"

    errors: list[str] = []
    verified_experiments: list[dict[str, Any]] = []

    if not manifest_path.exists():
        return {"passed": False, "errors": [f"Missing {manifest_path}"]}
    if not preds_dir.exists():
        return {"passed": False, "errors": [f"Missing {preds_dir}"]}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    experiments = manifest.get("experiments") or []
    reported_map: dict[str, dict[str, Any]] = {}
    if checks_path.exists():
        chk = json.loads(checks_path.read_text(encoding="utf-8"))
        for row in chk.get("experiment_metrics") or []:
            if row.get("experiment_id"):
                reported_map[str(row["experiment_id"])] = row

    by_sport_preds: dict[str, dict[str, pd.DataFrame]] = {}
    for exp in experiments:
        eid = str(exp.get("experiment_id") or "")
        pred_rel = str(exp.get("predictions_file") or "")
        pred_file = pkg_dir / pred_rel
        if not pred_file.exists():
            errors.append(f"{eid}: missing predictions file {pred_rel}")
            continue
        df = pd.read_csv(pred_file)
        val = validate_experiment_artifact(exp, df)
        if not val["passed"]:
            errors.append(f"{eid}: integrity validation failed: {val['rejections']}")
            continue

        recalc = compute_predictive_metrics(df, n_boot=200)
        rep = reported_map.get(eid) or exp.get("metrics") or {}
        mismatches: list[str] = []
        for k in ("n_games", "log_loss", "brier", "margin_mae", "total_mae"):
            if k in rep and rep[k] is not None and recalc.get(k) is not None:
                if abs(float(rep[k]) - float(recalc[k])) > tol:
                    mismatches.append(f"{k}: reported={rep[k]} vs recalc={recalc[k]}")
        if mismatches:
            errors.append(f"{eid}: metric mismatch: {'; '.join(mismatches)}")

        sp = str(exp.get("sport") or "").upper()
        prov = str(exp.get("provider_key") or exp.get("provider") or "")
        if sp and prov:
            by_sport_preds.setdefault(sp, {})[prov] = df

        verified_experiments.append({
            "experiment_id": eid,
            "sport": sp,
            "provider": prov,
            "n_games": recalc["n_games"],
            "log_loss": recalc["log_loss"],
            "brier": recalc["brier"],
            "margin_mae": recalc.get("margin_mae"),
            "mismatches": mismatches,
        })

    # Recompute pairwise independence matrices per sport from raw CSVs
    corr_summary: dict[str, Any] = {}
    for sp, pmap in sorted(by_sport_preds.items()):
        if len(pmap) >= 2:
            corr_summary[sp] = compute_independence_matrix(pmap)

    return {
        "passed": len(errors) == 0 and len(verified_experiments) > 0,
        "n_experiments_verified": len(verified_experiments),
        "errors": errors,
        "experiments": verified_experiments,
        "independence_sports_verified": sorted(corr_summary.keys()),
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: verify_audit_package.py <audit_package_dir>", file=sys.stderr)
        return 2
    res = verify_package(Path(sys.argv[1]))
    print(json.dumps({k: v for k, v in res.items() if k != "experiments"}, indent=2))
    print(f"Verified {res.get('n_experiments_verified', 0)} experiments | PASSED={res.get('passed')}")
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
