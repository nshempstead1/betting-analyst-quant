"""Regression tests for Verified Model Registry and Strict Pregame Classification.

Proves:
  1. Only the 3 validated & frozen 6-year models (`nba_6yr`, `ncaab_6yr`, `nfl_6yr`)
     qualify for Antigravity production; `nhl_6yr` and `ncaaf_6yr` are excluded.
  2. No model is ever auto-promoted based on its name (e.g. `foo_6yr`).
  3. Missing/None `pregame_valid` is quarantined even when `flags` is empty.
  4. Missing or post-start timestamps (`scheduled_start_utc`, `issue_utc`,
     `durable_write_utc`, `quote_utc`) or stale quotes (>300s) are quarantined.
  5. Frozen 6-year prospective models are tracked separately from previous/retired
     models in `build_six_category_records`.
"""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from betting_analyst.agent_views import build_six_category_records
from betting_analyst.verified_model_registry import (
    classify_play_record,
    get_frozen_prospective_models,
    verify_strict_pregame_eligibility,
)


def _valid_play(
    *,
    provider: str = "antigravity",
    sport: str = "NBA",
    model_version: str = "nba_6yr",
) -> dict:
    return {
        "provider": provider,
        "sport": sport,
        "model_version": model_version,
        "pregame_valid": True,
        "flags": [],
        "exclusion_reasons": [],
        "scheduled_start_utc": "2026-12-31T23:00:00Z",
        "issue_utc": "2026-12-31T17:00:00Z",
        "durable_write_utc": "2026-12-31T17:00:05Z",
        "quote_utc": "2026-12-31T16:59:30Z",
        "quote_age_seconds": 30.0,
        "current_status": "OPEN",
    }


class TestVerifiedRegistryAndClassification(unittest.TestCase):
    def test_only_three_surviving_6yr_models_are_frozen_production(self) -> None:
        frozen = get_frozen_prospective_models(agent="antigravity")
        versions = sorted(m["model_version"] for m in frozen)
        self.assertEqual(versions, ["nba_6yr", "ncaab_6yr", "nfl_6yr"])

    def test_unvalidated_nhl_6yr_and_ncaaf_6yr_cannot_qualify(self) -> None:
        for sport, mv in [("NHL", "nhl_6yr"), ("NCAAF", "ncaaf_6yr")]:
            bucket, q_stat, reasons, meta = classify_play_record(
                _valid_play(provider="antigravity", sport=sport, model_version=mv)
            )
            self.assertEqual(bucket, "experimental_models")
            self.assertFalse(meta["qualified_for_production"])
            self.assertEqual(meta["validation_status"], "FAILED_6YR_VALIDATION")
            self.assertEqual(reasons, [])
            self.assertIn("EXPERIMENTAL", q_stat)

    def test_unknown_6yr_name_is_never_auto_promoted(self) -> None:
        bucket, q_stat, reasons, meta = classify_play_record(
            _valid_play(provider="antigravity", sport="MLB", model_version="mlb_6yr")
        )
        self.assertEqual(bucket, "experimental_models")
        self.assertFalse(meta["registered"])
        self.assertFalse(meta["qualified_for_production"])
        self.assertEqual(meta["lifecycle_status"], "UNREGISTERED_EXPERIMENTAL")
        self.assertEqual(reasons, [])

    def test_missing_pregame_valid_is_quarantined_even_with_empty_flags(self) -> None:
        rec = _valid_play()
        rec.pop("pregame_valid")
        ok, reasons = verify_strict_pregame_eligibility(rec)
        self.assertFalse(ok)
        self.assertIn("MISSING_OR_UNVERIFIED_PREGAME_VALID", reasons)

        rec_none = _valid_play()
        rec_none["pregame_valid"] = None
        bucket, q_stat, b_reasons, _ = classify_play_record(rec_none)
        self.assertEqual(bucket, "quarantined_predictions")
        self.assertEqual(q_stat, "QUARANTINED")
        self.assertIn("MISSING_OR_UNVERIFIED_PREGAME_VALID", b_reasons)

    def test_missing_or_late_timestamps_and_stale_quotes_quarantined(self) -> None:
        for field, expected in [
            ("scheduled_start_utc", "MISSING_SCHEDULED_START_UTC"),
            ("issue_utc", "MISSING_PREDICTION_UTC"),
            ("durable_write_utc", "MISSING_PERSISTENCE_UTC"),
            ("quote_utc", "MISSING_QUOTE_UTC"),
        ]:
            rec = _valid_play()
            rec.pop(field)
            ok, reasons = verify_strict_pregame_eligibility(rec)
            self.assertFalse(ok)
            self.assertIn(expected, reasons)

        late_persist = _valid_play()
        late_persist["durable_write_utc"] = "2026-12-31T23:01:00Z"
        ok, reasons = verify_strict_pregame_eligibility(late_persist)
        self.assertFalse(ok)
        self.assertIn("LATE_PERSISTENCE", reasons)

        stale = _valid_play()
        stale["quote_age_seconds"] = 450.0
        ok, reasons = verify_strict_pregame_eligibility(stale)
        self.assertFalse(ok)
        self.assertIn("STALE_QUOTE", reasons)

    def test_frozen_6yr_tracked_separately_from_previous_and_retired_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            payload = {
                "counts": {"total_forecasts_recorded": 100},
                "prospective_challengers": [],
                "plays": [
                    {**_valid_play(sport="NBA", model_version="nba_6yr"), "current_status": "LOST", "units_pnl": -1.0},
                    {**_valid_play(sport="NCAAB", model_version="ncaab_6yr"), "current_status": "WON", "units_pnl": 0.91},
                    {**_valid_play(sport="NHL", model_version="nhl_6yr"), "current_status": "WON", "units_pnl": 1.1},
                    {**_valid_play(sport="NBA", model_version="nba_v12"), "current_status": "LOST", "units_pnl": -1.0},
                    {**_valid_play(sport="NBA", model_version="ag_v4_1_fundamental_v4.1"), "current_status": "LOST", "units_pnl": -1.0},
                ],
            }
            six = build_six_category_records(paper_payload=payload, data_root=pathlib.Path(tmp), agent_filter="antigravity")
            self.assertEqual(six["qualified_paper_plays"]["summary"]["total"], 2)
            self.assertEqual(six["qualified_paper_plays"]["frozen_6yr_prospective_summary"]["total"], 2)
            self.assertEqual(six["experimental_models"]["summary"]["total"], 3)
            self.assertEqual(six["quarantined_predictions"]["summary"]["total"], 0)
            self.assertEqual(six["registry_policy"]["lifecycle_counts"]["CURRENT_PRODUCTION_FROZEN"], 2)
            self.assertEqual(six["registry_policy"]["lifecycle_counts"]["EXPERIMENTAL"], 1)
            self.assertEqual(six["registry_policy"]["lifecycle_counts"]["PREVIOUS_PRODUCTION"], 1)
            self.assertEqual(six["registry_policy"]["lifecycle_counts"]["RETIRED"], 1)


if __name__ == "__main__":
    unittest.main()
