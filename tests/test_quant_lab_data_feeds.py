"""Offline unit tests for KenPom paid API sync/CSV import and 5-sport forward-tape archiver."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from research.quant_lab.forward_tape import (
    capture_free_live_feeds,
    capture_pinnacle_tape,
    mirror_pregame_intel_caches,
)
from research.quant_lab.kenpom_sync import (
    import_kenpom_csv_file,
    normalize_ratings_rows,
    write_kenpom_csv,
)


class TestQuantLabDataFeeds(unittest.TestCase):
    def test_kenpom_normalization_csv_write_and_import(self) -> None:
        raw_api = [
            {
                "RankAdjEM": i + 1,
                "TeamName": f"Team_{i}",
                "ConfShort": "B10",
                "AdjOE": 120.5 - i * 0.05,
                "AdjDE": 92.1 + i * 0.04,
                "AdjTempo": 68.4,
                "Luck": 0.012,
                "SOS": 8.4,
                "Pythag": 0.91,
            }
            for i in range(320)
        ]
        norm = normalize_ratings_rows(raw_api)
        self.assertEqual(len(norm), 320)
        self.assertAlmostEqual(norm[0]["AdjEM"], 28.4, places=3)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_csv = write_kenpom_csv(norm, root / "export.csv")
            live_csv = root / "live" / "kenpom_ratings.csv"
            arch_dir = root / "immutable" / "kenpom_asof"
            manifest = import_kenpom_csv_file(
                source_csv=src_csv,
                live_csv_path=live_csv,
                archive_dir=arch_dir,
            )
            self.assertEqual(manifest["teams_count"], 320)
            self.assertTrue(live_csv.exists())
            self.assertTrue(Path(manifest["snapshot_csv"]).exists())
            self.assertTrue((arch_dir / "latest_manifest.json").exists())

    def test_forward_tape_pinnacle_sequence_and_pregame_dedupe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tape = root / "forward_tape"
            cache = root / "cache"
            cache.mkdir()
            (cache / "pregame_injuries_nfl.json").write_text('{"status":"ok"}', encoding="utf-8")
            (cache / "espn_odds_nba.json").write_text('{"games":1}', encoding="utf-8")

            def _fake_fetch(url: str, headers: dict | None = None):
                if "matchups" in url:
                    return [{"id": 101, "type": "matchup", "startTime": "2026-12-20T18:00:00Z", "isLive": False, "participants": [{"name": "CHI", "alignment": "home"}]}]
                if "markets/straight" in url:
                    return [{"matchupId": 101, "period": 0, "type": "moneyline", "prices": []}]
                if "college-football" in url:
                    return {"events": [{"id": "1"}]}
                if "nhle.com" in url:
                    return {"gameWeek": [{"date": "2026-12-15"}]}
                return {}

            p1 = capture_pinnacle_tape(tape, sports=("NFL", "NCAAF"), fetcher=_fake_fetch)
            self.assertTrue(p1["NFL"]["ok"])
            self.assertEqual(p1["NFL"]["seq"], 1)
            p2 = capture_pinnacle_tape(tape, sports=("NFL",), fetcher=_fake_fetch)
            self.assertEqual(p2["NFL"]["seq"], 2)
            self.assertIsNotNone(p2["NFL"]["gap_seconds"])

            m1 = mirror_pregame_intel_caches(source_cache_dir=cache, tape_root=tape)
            self.assertEqual(m1["copied"], 2)
            # Second mirror with unchanged files copies 0 (deduplicated by SHA-256)
            m2 = mirror_pregame_intel_caches(source_cache_dir=cache, tape_root=tape)
            self.assertEqual(m2["copied"], 0)
            self.assertEqual(m2["unchanged"], 2)

            live = capture_free_live_feeds(tape, fetcher=_fake_fetch)
            self.assertTrue(live["espn_ncaaf"]["ok"])
            self.assertTrue(live["nhl_official_api"]["ok"])


if __name__ == "__main__":
    unittest.main()
