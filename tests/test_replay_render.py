"""Synthetic checks that historical reports reflect the current run."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from betting_analyst.replay_2025 import render_timing_repaired_reports as reports


def _summary():
    return {
        "schema_version": 3,
        "generated_utc": "2026-11-01T19:00:00Z",
        "timing_audit": {
            "total_forecast_price_pairs_audited": 4,
            "timing_classification_counts": {"UNVERIFIED_OPEN_TIMING": 3, "STALE_QUOTE_EXCLUDED": 1},
            "hard_exclusions_by_sport_regime_reason": {"NBA|T60|STALE_QUOTE_EXCLUDED": 1},
        },
        "rebuilt_status": {"NBA": "MISSING_CLAUDE"},
        "matched_3agent_timing_repaired": [],
        "v42_vs_v41_preregistered_gate": [{
            "sport": "NBA", "v41_model": "older", "v42_model": "newer", "n_matched": 2,
            "price_regime": "T60", "dd_v41_usd": None, "roi_v42_pct": None,
            "gate_verdict": "INCONCLUSIVE", "gate_reason": "UNVERIFIED_TIMING",
        }],
        "monthly_3pct": [],
        "master_accuracy": [],
    }


class TestReplayRenderer(unittest.TestCase):
    def test_old_schema_or_inconsistent_counts_are_rejected(self):
        for render in (reports.render_timing_audit, reports.render_comparison):
            with self.assertRaisesRegex(ValueError, "schema"):
                render({"schema_version": 2}, pd.DataFrame())
        data = _summary()
        data["timing_audit"]["total_forecast_price_pairs_audited"] += 1
        with self.assertRaisesRegex(ValueError, "reconcile"):
            reports.render_timing_audit(data, pd.DataFrame())

    def test_no_three_way_label_for_one_or_two_agent_results(self):
        data = _summary()
        data["rebuilt_status"]["NBA"] = "READY"
        rows = data["matched_3agent_timing_repaired"]
        for name in ("codex", "claude", "antigravity"):
            rows.append(dict(sport="NBA", model_family="FUNDAMENTAL", price_regime="T60",
                             agent=name, model_version=name + "_new", n_matched=22))
        self.assertIn("claude_new", reports.render_comparison(data, pd.DataFrame()))
        rows[0]["n_matched"] += 1
        with self.assertRaises(ValueError):
            reports.render_comparison(data, pd.DataFrame())
        rows.pop(0)
        with self.assertRaises(ValueError):
            reports.render_comparison(data, pd.DataFrame())

    def test_reports_render_in_selected_directory_and_separate_descriptive_rows(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "replay_2025_v3"
            dest.mkdir()
            (dest / reports.SUMMARY).write_text(json.dumps(_summary()), encoding="utf-8")
            pd.DataFrame([dict(sport="NBA", agent="codex", model_version="frozen",
                               edge_threshold_pct=3, price_regime="SPORTSBOOK_OPEN_SIM",
                               timing_classification="UNVERIFIED_OPEN_TIMING",
                               validated_for_profitability=False, market="ALL", plays=3,
                               net_usd=-55.0, roi_ci95_lo_pct=None, roi_ci95_hi_pct=None)
                          ]).to_csv(dest / reports.BETTING, index=False)
            with patch("sys.argv", ["render", "--directory", str(dest)]):
                reports.main()
            audit = (dest / reports.AUDIT).read_text(encoding="utf-8")
            report = (dest / reports.COMPARISON).read_text(encoding="utf-8")
            self.assertIn("75.00%", audit)
            self.assertIn("NBA | T60 | STALE_QUOTE_EXCLUDED | 1", audit)
            self.assertIn("MISSING_CLAUDE", report)
            self.assertIn("No three-agent comparison", report)
            self.assertIn("UNVERIFIED_TIMING", report)
            self.assertNotIn("nan", report)
            eligible, descriptive = report.split("## Descriptive benchmarks only at", 1)
            self.assertNotIn("frozen", eligible)
            self.assertIn("-55.00", descriptive)
