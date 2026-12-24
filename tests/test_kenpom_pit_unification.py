"""Regression tests for KenPom PIT filename unification and zero-leakage guarantees."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from betting_analyst.kenpom_api import (
    FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS,
    assert_no_kenpom_leakage,
    iter_kenpom_pit_csv_files,
    normalize_kenpom_ratings_rows,
    sanitize_archive_rows,
    write_kenpom_csv,
)


class TestKenPomPitUnification(unittest.TestCase):
    def test_iter_kenpom_pit_csv_files_dedupes_and_prefers_canonical(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "kenpom_pit_2025-01-15.csv").write_text("Team,AdjEM\nDuke,28.1\n", encoding="utf-8")
            (d / "kenpom_2026-12-21.csv").write_text("Team,AdjEM\nDuke,29.0\n", encoding="utf-8")
            (d / "kenpom_2026-12-22.csv").write_text("Team,AdjEM\nDuke,29.1\n", encoding="utf-8")
            (d / "kenpom_pit_2026-12-22.csv").write_text("Team,AdjEM\nDuke,29.2\n", encoding="utf-8")
            (d / "kenpom_ratings.csv").write_text("Team,AdjEM\nDuke,99.9\n", encoding="utf-8")

            pairs = iter_kenpom_pit_csv_files(d)
            self.assertEqual([dt for dt, _ in pairs], ["2025-01-15", "2026-12-21", "2026-12-22"])
            self.assertEqual(pairs[0][1].name, "kenpom_pit_2025-01-15.csv")
            self.assertEqual(pairs[1][1].name, "kenpom_2026-12-21.csv")
            # Canonical kenpom_pit_ overrides legacy kenpom_ for same date
            self.assertEqual(pairs[2][1].name, "kenpom_pit_2026-12-22.csv")

    def test_sanitize_and_write_strips_all_13_retrospective_fields(self) -> None:
        raw_payload = [
            {
                "ArchiveDate": "2025-01-15",
                "Season": 2025,
                "Preseason": "false",
                "TeamName": "Duke",
                "ConfShort": "ACC",
                "AdjEM": 28.4,
                "RankAdjEM": 2,
                "AdjOE": 124.1,
                "RankAdjOE": 3,
                "AdjDE": 95.7,
                "RankAdjDE": 6,
                "AdjTempo": 67.2,
                "RankAdjTempo": 180,
                # All 13 forbidden retrospective fields
                **{k: 999 for k in FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS},
            }
        ]
        clean = sanitize_archive_rows(raw_payload)
        self.assertEqual(len(clean), 1)
        assert_no_kenpom_leakage(clean, game_date="2025-01-16", allow_same_day=False)
        for bad_k in FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS:
            self.assertNotIn(bad_k, clean[0])

        # Same-day must fail closed under conservative prior-day rule
        with self.assertRaises(ValueError):
            assert_no_kenpom_leakage(clean, game_date="2025-01-15", allow_same_day=False)

        with tempfile.TemporaryDirectory() as td:
            out_csv = Path(td) / "kenpom_pit_2025-01-15.csv"
            norm = normalize_kenpom_ratings_rows(clean, is_archive=True)
            write_kenpom_csv(norm, out_csv, include_archive_meta=True)
            hdr = out_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
            self.assertFalse(set(hdr).intersection(FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS))


if __name__ == "__main__":
    unittest.main()
