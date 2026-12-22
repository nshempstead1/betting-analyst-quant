"""Unit tests for safe lossless prospective holdout compression & rotation (BLK-008)."""

from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import tempfile
import unittest

from scripts.rotate_prospective_holdout import rotate_prospective_holdout


class TestRotateProspectiveHoldout(unittest.TestCase):
    def test_compresses_prior_days_losslessly_and_skips_active_today(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            yday = root / "2026-12-21"
            today = root / "2026-12-22"
            blind_yday = root / "blind_predictions" / "2026-12-21"
            for d in (yday, today, blind_yday):
                d.mkdir(parents=True, exist_ok=True)

            sample_payload = "\n".join(
                json.dumps({"i": i, "sport": "NHL", "p_home": 0.55}) for i in range(200)
            ) + "\n"
            orig_bytes = sample_payload.encode("utf-8")
            orig_sha = hashlib.sha256(orig_bytes).hexdigest()

            (yday / "sportsbook_odds_horizons.jsonl").write_bytes(orig_bytes)
            (today / "sportsbook_odds_horizons.jsonl").write_bytes(orig_bytes)
            (blind_yday / "blind_forecasts.jsonl").write_bytes(orig_bytes)

            # Dry run leaves all files untouched
            dry = rotate_prospective_holdout(holdout_root=root, today_utc="2026-12-22", dry_run=True)
            self.assertEqual(dry["completed_dirs_scanned"], 2)
            self.assertEqual(dry["files_compressed"], 0)
            self.assertTrue((yday / "sportsbook_odds_horizons.jsonl").exists())

            # Real run compresses prior UTC day losslessly and skips active today
            real = rotate_prospective_holdout(holdout_root=root, today_utc="2026-12-22", dry_run=False)
            self.assertEqual(real["files_compressed"], 2)
            self.assertGreater(real["bytes_saved"], 0)

            # Prior day uncompressed removed, .gz verified bit-for-bit identical!
            self.assertFalse((yday / "sportsbook_odds_horizons.jsonl").exists())
            gz_path = yday / "sportsbook_odds_horizons.jsonl.gz"
            self.assertTrue(gz_path.exists())
            with gzip.open(gz_path, "rb") as f:
                decomp = f.read()
            self.assertEqual(hashlib.sha256(decomp).hexdigest(), orig_sha)
            self.assertEqual(decomp, orig_bytes)
            self.assertTrue((yday / "ARCHIVE_MANIFEST.json").exists())
            self.assertTrue((yday / "SHA256SUMS.txt").exists())

            # Active today folder untouched
            self.assertTrue((today / "sportsbook_odds_horizons.jsonl").exists())
            self.assertFalse((today / "sportsbook_odds_horizons.jsonl.gz").exists())


if __name__ == "__main__":
    unittest.main()
