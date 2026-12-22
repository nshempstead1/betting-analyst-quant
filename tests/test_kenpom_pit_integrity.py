"""Regression tests for Official KenPom API Point-in-Time (PIT) integrity & leakage prevention."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from betting_analyst.kenpom_api import (
    FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS,
    PROVENANCE_OFFICIAL_KENPOM_API,
    PointInTimeKenPomStore,
    assert_no_kenpom_leakage,
    normalize_kenpom_ratings_rows,
    sanitize_archive_rows,
)


def _raw_archive_row(date: str, team: str = "Illinois", adjem: float = 30.5) -> dict:
    return {
        "ArchiveDate": date,
        "Season": 2026,
        "Preseason": "false",
        "TeamName": team,
        "Seed": 1,
        "Event": "NCAA",
        "ConfShort": "B10",
        "AdjEM": adjem,
        "RankAdjEM": 2,
        "AdjOE": 125.0,
        "RankAdjOE": 3,
        "AdjDE": 94.5,
        "RankAdjDE": 10,
        "AdjTempo": 71.0,
        "RankAdjTempo": 45,
        # All 11 retrospective final/change fields
        "AdjEMFinal": 39.7,
        "RankAdjEMFinal": 1,
        "AdjOEFinal": 132.0,
        "RankAdjOEFinal": 1,
        "AdjDEFinal": 92.3,
        "RankAdjDEFinal": 5,
        "AdjTempoFinal": 72.1,
        "RankAdjTempoFinal": 30,
        "RankChg": 1,
        "AdjEMChg": 9.2,
        "AdjTChg": 1.1,
    }


class TestKenPomPointInTimeIntegrity(unittest.TestCase):
    def test_sanitize_strips_all_13_retrospective_fields(self) -> None:
        raw = [_raw_archive_row("2025-11-15")]
        clean = sanitize_archive_rows(raw)
        self.assertEqual(len(clean), 1)
        row = clean[0]
        for forbidden in FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS:
            self.assertNotIn(forbidden, row, f"Forbidden leakage field survived sanitization: {forbidden}")
        self.assertEqual(row["TeamName"], "Illinois")
        self.assertAlmostEqual(row["AdjEM"], 30.5)
        self.assertEqual(row["Provenance"], PROVENANCE_OFFICIAL_KENPOM_API)
        assert_no_kenpom_leakage(clean, game_date="2025-11-16", allow_same_day=False)

    def test_assert_rejects_every_forbidden_retrospective_field(self) -> None:
        required_11 = {
            "AdjEMFinal",
            "RankAdjEMFinal",
            "AdjOEFinal",
            "RankAdjOEFinal",
            "AdjDEFinal",
            "RankAdjDEFinal",
            "AdjTempoFinal",
            "RankAdjTempoFinal",
            "RankChg",
            "AdjEMChg",
            "AdjTChg",
        }
        self.assertTrue(required_11.issubset(FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS))
        for field in sorted(FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS):
            bad_row = {"ArchiveDate": "2025-11-14", "TeamName": "Duke", "AdjEM": 25.0, field: 1.0}
            with self.assertRaises(ValueError, msg=f"Failed to reject forbidden field {field}"):
                assert_no_kenpom_leakage([bad_row], game_date="2025-11-15")

    def test_assert_rejects_live_ratings_endpoint_in_historical_lookup(self) -> None:
        live_row = {
            "DataThrough": "Tuesday, December 22",
            "Season": 2027,
            "TeamName": "Illinois",
            "AdjEM": 38.38,
            "SourceEndpoint": "ratings",
        }
        with self.assertRaises(ValueError):
            assert_no_kenpom_leakage([live_row], game_date="2025-12-01")

    def test_conservative_prior_day_rule_rejects_same_day_and_future(self) -> None:
        clean_same = sanitize_archive_rows([_raw_archive_row("2025-11-15")])
        with self.assertRaises(ValueError):
            assert_no_kenpom_leakage(clean_same, game_date="2025-11-15", allow_same_day=False)
        clean_future = sanitize_archive_rows([_raw_archive_row("2025-11-16")])
        with self.assertRaises(ValueError):
            assert_no_kenpom_leakage(clean_future, game_date="2025-11-15", allow_same_day=False)
        with self.assertRaises(ValueError):
            assert_no_kenpom_leakage(clean_future, game_date="2025-11-15", allow_same_day=True)

    def test_pit_store_prefix_invariance_under_future_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "archive_2025-11-14.json").write_text(
                json.dumps(sanitize_archive_rows([_raw_archive_row("2025-11-14", "Duke", 22.0)])),
                encoding="utf-8",
            )
            (root / "archive_2025-11-15.json").write_text(
                json.dumps(sanitize_archive_rows([_raw_archive_row("2025-11-15", "Duke", 24.0)])),
                encoding="utf-8",
            )
            store1 = PointInTimeKenPomStore(root, allow_same_day=False)
            d1, snap1, _, _ = store1.get_snapshot_for_game_date("2025-11-15")
            self.assertEqual(d1, "2025-11-14")
            self.assertAlmostEqual(snap1["Duke"]["AdjEM"], 22.0)

            # Mutate same-day and future archive files wildly -> prior-day lookup MUST remain identical!
            (root / "archive_2025-11-15.json").write_text(
                json.dumps(sanitize_archive_rows([_raw_archive_row("2025-11-15", "Duke", -99.0)])),
                encoding="utf-8",
            )
            (root / "archive_2025-11-16.json").write_text(
                json.dumps(sanitize_archive_rows([_raw_archive_row("2025-11-16", "Duke", 99.0)])),
                encoding="utf-8",
            )
            store2 = PointInTimeKenPomStore(root, allow_same_day=False)
            d2, snap2, _, _ = store2.get_snapshot_for_game_date("2025-11-15")
            self.assertEqual(d2, "2025-11-14")
            self.assertAlmostEqual(snap2["Duke"]["AdjEM"], 22.0)

    def test_normalize_archive_excludes_missing_live_only_fields(self) -> None:
        norm = normalize_kenpom_ratings_rows([_raw_archive_row("2025-11-14")], is_archive=True)
        self.assertEqual(len(norm), 1)
        self.assertEqual(norm[0]["Luck"], "")
        self.assertEqual(norm[0]["SOS_AdjEM"], "")
        self.assertEqual(norm[0]["Pythag"], "")
        self.assertEqual(norm[0]["ArchiveDate"], "2025-11-14")
        self.assertEqual(norm[0]["Provenance"], PROVENANCE_OFFICIAL_KENPOM_API)


if __name__ == "__main__":
    unittest.main()
