"""Unit tests enforcing every DEC-011 recording rule in control/PAPER_TRACKING.md."""

from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from betting_analyst.paper_tracking import (
    DEC_011_CUTOVER_UTC,
    compute_paper_scoreboard,
    record_durable_issues,
    run_paper_tracking_tick,
)


class TestPaperTrackingDEC011(unittest.TestCase):
    def test_replay_adds_no_duplicate_and_withdrawn_play_stays_counted(self) -> None:
        play_a = {
            "provider": "codex",
            "model_version": "codex_nhl_informed_paper_v4.1",
            "model_sha256": "deadbeef",
            "sport": "NHL",
            "event_id": "2026020590",
            "event_slug": "nhl-stl-tb-2026-12-22",
            "market": "ML",
            "market_slug": "aec-nhl-stl-tb-2026-12-22",
            "side": "YES",
            "selection": "STL ML (YES)",
            "displayed_price": 0.34,
            "price_type": "bestAsk",
            "probability": 0.42,
            "edge": 0.06,
            "quote_utc": "2026-12-22T20:30:00Z",
            "data_cutoff_utc": "2026-12-22T20:25:00Z",
            "issue_utc": "2026-12-22T20:35:00Z",
            "scheduled_start_utc": "2026-12-23T00:00:00Z",
        }
        play_b = dict(
            play_a,
            provider="claude",
            model_version="nhl_fundamental_v3.0",
            probability=0.41,
        )
        with tempfile.TemporaryDirectory() as td:
            pdir = pathlib.Path(td)
            # First scan writes both provider plays (same market_slug + side -> 2 provider plays, 1 unique exposure!)
            r1 = record_durable_issues(
                paper_dir=pdir,
                plays=[play_a, play_b],
                durable_write_utc="2026-12-22T20:35:05Z",
            )
            self.assertEqual(r1["new_unique_writes"], 2)
            self.assertEqual(r1["duplicate_skips"], 0)

            # Exact replay adds ZERO duplicates
            r2 = record_durable_issues(
                paper_dir=pdir,
                plays=[play_a, play_b],
                durable_write_utc="2026-12-22T20:40:00Z",
            )
            self.assertEqual(r2["new_unique_writes"], 0)
            self.assertEqual(r2["duplicate_skips"], 2)

            # Subsequent scan drops play_a before game start -> WITHDRAWN appended, still counted!
            r3 = record_durable_issues(
                paper_dir=pdir,
                plays=[],
                active_scope=("codex", "codex_nhl_informed_paper_v4.1", "NHL"),
                durable_write_utc="2026-12-22T20:50:00Z",
                detect_withdrawals=True,
            )
            self.assertEqual(r3["withdrawn_events"], 1)

            sb = compute_paper_scoreboard(
                paper_dir=pdir,
                prod_data_dir=pdir,
                as_of_utc="2026-12-22T20:55:00Z",
            )
            tot = sb["windows"]["all_time"]["totals"]
            self.assertEqual(tot["issued_plays"], 2)
            self.assertEqual(tot["unique_exposures"], 1)  # unique exposure separate from provider totals!
            self.assertEqual(tot["withdrawn_plays"], 1)   # withdrawn play remains counted!
            self.assertIsNone(tot["avg_clv_cents"])        # missing CLV is None, never 0.0!

    def test_flags_late_and_unpriced_plays_and_excludes_from_pregame_valid(self) -> None:
        late_play = {
            "provider": "antigravity",
            "model_version": "ncaab_v12",
            "sport": "NCAAB",
            "event_id": "g1",
            "market": "SPREAD",
            "market_slug": "asc-1",
            "side": "YES",
            "selection": "Team A -3.5",
            "displayed_price": 0.52,
            "probability": 0.60,
            "issue_utc": "2026-12-22T21:05:00Z",
            "scheduled_start_utc": "2026-12-22T21:00:00Z",
        }
        unpriced_play = dict(
            late_play,
            event_id="g2",
            market_slug="asc-2",
            displayed_price=None,
            issue_utc="2026-12-22T20:30:00Z",
            scheduled_start_utc="2026-12-22T23:00:00Z",
        )
        with tempfile.TemporaryDirectory() as td:
            pdir = pathlib.Path(td)
            res = record_durable_issues(
                paper_dir=pdir,
                plays=[late_play, unpriced_play],
                durable_write_utc="2026-12-22T21:05:01Z",
            )
            self.assertEqual(res["new_unique_writes"], 2)
            self.assertEqual(res["timing_exceptions"], 1)
            self.assertEqual(res["unpriced_plays"], 1)

            sb = compute_paper_scoreboard(paper_dir=pdir, prod_data_dir=pdir, as_of_utc="2026-12-22T21:06:00Z")
            self.assertEqual(sb["windows"]["all_time"]["totals"]["issued_plays"], 2)
            self.assertEqual(sb["windows"]["all_time"]["pregame_valid_totals"]["issued_plays"], 0)

    def test_refuses_live_trading_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = pathlib.Path(td)
            with patch.dict(os.environ, {"POLYMARKET_LIVE_TRADING": "1"}):
                with self.assertRaises(RuntimeError):
                    run_paper_tracking_tick(paper_dir=pdir, prod_data_dir=pdir, invoke_codex_tick=False)


if __name__ == "__main__":
    unittest.main()
