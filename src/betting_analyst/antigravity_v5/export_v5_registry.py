"""Append sanitized Antigravity V5 Strategy Lab results to control/EXPERIMENT_REGISTRY.jsonl."""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime, timezone


def append_v5_to_registry(summary_json: pathlib.Path, registry_jsonl: pathlib.Path) -> int:
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    existing_lines = [ln for ln in registry_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()] if registry_jsonl.exists() else []
    existing_ids = set()
    kept_lines = []
    for ln in existing_lines:
        try:
            obj = json.loads(ln)
            eid = obj.get("experiment_id", "")
            if eid.startswith("dec027_ag_v5_"):
                continue  # replace stale v5 entry on clean rerun
            existing_ids.add(eid)
        except Exception:
            pass
        kept_lines.append(ln)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    added = 0
    for c in data.get("strategy_cells", []):
        sp = c["sport"]
        win = c["window"].lower()
        mkt = c["market"].lower()
        eid = f"dec027_ag_v5_{sp.lower()}_{win}_{mkt}"
        fr = c.get("frozen_rule") or {}
        s24 = c.get("dev_2024_stats") or {}
        s25 = c.get("replay_2025_stats") or {}
        rec = {
            "experiment_id": eid,
            "decision_id": "DEC-027",
            "evaluated_utc": now_utc,
            "provider": "antigravity",
            "developer": "antigravity",
            "sport": sp,
            "window": c["window"],
            "quote_timing_provenance": c["quote_timing_provenance"],
            "market": c["market"],
            "model_version": f"ag_v5_{fr.get('model_family', 'ABSTAIN')}",
            "wave_selected": c.get("wave_selected"),
            "rebuild_triggered": bool(c.get("rebuild_triggered", False)),
            "spec_hash": c.get("spec_hash"),
            "status": c["status"],
            "status_reason": c["status_reason"],
            "dev_2024_n_plays": s24.get("n_plays", 0),
            "dev_2024_roi_pct": round(s24["roi_base"] * 100, 2) if s24.get("roi_base") is not None else None,
            "dev_2024_slip1pct_roi_pct": round(s24["roi_slip1pct"] * 100, 2) if s24.get("roi_slip1pct") is not None else None,
            "replay_2025_n_plays": s25.get("n_plays", 0),
            "replay_2025_pnl_usd100": s25.get("pnl_usd_base", 0.0),
            "replay_2025_roi_pct": round(s25["roi_base"] * 100, 2) if s25.get("roi_base") is not None else None,
            "replay_2025_slip1pct_roi_pct": round(s25["roi_slip1pct"] * 100, 2) if s25.get("roi_slip1pct") is not None else None,
            "replay_2025_delta_ll_selected": s25.get("delta_ll_selected"),
            "replay_2025_max_dd_u": s25.get("max_drawdown_u"),
            "verification_tier": "HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY",
            "report_path": "control/evaluations/ANTIGRAVITY_V5_STRATEGY_LAB_REPORT.md",
        }
        kept_lines.append(json.dumps(rec, sort_keys=True))
        added += 1

    registry_jsonl.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")
    return added


if __name__ == "__main__":
    n = append_v5_to_registry(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
    print(f"Appended {n} DEC-027 V5 entries to {sys.argv[2]}")
