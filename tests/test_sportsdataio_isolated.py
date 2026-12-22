"""Regression tests for SportsDataIO trial quarantine, Replay, and Discovery Lab pathways."""

from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from betting_analyst.sportsdataio_isolated import (
    PROVENANCE_DISCOVERY_LAB,
    PROVENANCE_REPLAY_DEV,
    PROVENANCE_TRIAL_SCRAMBLED,
    ScrambledTrialDataError,
    assert_not_scrambled_trial_data,
    eastern_to_utc_iso,
    fetch_discovery_lab_json,
    load_verified_discovery_records,
    payload_contains_scrambling_markers,
    save_isolated_snapshot,
)


class TestSportsDataIOIsolation(unittest.TestCase):
    def test_eastern_to_utc_handles_est_and_edt(self) -> None:
        # Winter (EST = UTC-5)
        self.assertEqual(eastern_to_utc_iso("2026-12-22T19:00:00"), "2026-12-23T00:00:00Z")
        # Summer (EDT = UTC-4)
        self.assertEqual(eastern_to_utc_iso("2026-08-29T19:00:00"), "2026-08-29T23:00:00Z")
        # Already UTC
        self.assertEqual(eastern_to_utc_iso("2026-12-22T20:00:00Z"), "2026-12-22T20:00:00Z")

    def test_detects_scrambled_strings_and_impossible_betting_splits(self) -> None:
        self.assertTrue(payload_contains_scrambling_markers({"Name": "Scrambled"}))
        self.assertTrue(payload_contains_scrambling_markers([{"Status": "Scrambled"}]))
        self.assertTrue(payload_contains_scrambling_markers({"BetPercentage": 126, "MoneyPercentage": 136}))
        self.assertFalse(payload_contains_scrambling_markers({"Name": "DraftKings", "BetPercentage": 54}))

    def test_refuses_trial_data_in_training_or_discovery_save(self) -> None:
        with self.assertRaises(ScrambledTrialDataError):
            assert_not_scrambled_trial_data(
                {"GameID": 1},
                provenance=PROVENANCE_TRIAL_SCRAMBLED,
                purpose="training",
            )
        with self.assertRaises(ScrambledTrialDataError):
            assert_not_scrambled_trial_data(
                {"GameID": 1},
                provenance=PROVENANCE_REPLAY_DEV,
                purpose="backtesting",
            )
        with self.assertRaises(ScrambledTrialDataError):
            assert_not_scrambled_trial_data(
                {"GameID": 1},
                provenance=PROVENANCE_DISCOVERY_LAB,
                source_path=pathlib.Path("/opt/quant-lab-v2/data/sportsdataio_trial/foo.json"),
                purpose="training",
            )
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ScrambledTrialDataError):
                save_isolated_snapshot(
                    payload=[{"Sportsbook": "Scrambled", "HomeMoneyLine": -110}],
                    pathway="discovery",
                    sport="NBA",
                    endpoint_name="game_odds",
                    date_tag="2025-12-15",
                    base_dir=pathlib.Path(td),
                )

    def test_discovery_and_replay_save_and_load_unscrambled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            p_disc = save_isolated_snapshot(
                payload=[{"GameID": 42, "DateTime": "2025-12-15T19:00:00", "Sportsbook": "DraftKings", "BetPercentage": 61}],
                pathway="discovery",
                sport="NHL",
                endpoint_name="game_odds",
                date_tag="2025-12-15",
                base_dir=root / "discovery",
            )
            loaded = load_verified_discovery_records([p_disc], purpose="backtesting")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["provenance"], PROVENANCE_DISCOVERY_LAB)
            self.assertEqual(loaded[0]["data"][0]["DateTime_utc"], "2025-12-16T00:00:00Z")

            p_rep = save_isolated_snapshot(
                payload=[{"GameID": 99, "DateTime": "2025-11-14T19:00:00", "Sportsbook": "Circa"}],
                pathway="replay",
                sport="NHL",
                endpoint_name="replay_snapshot",
                date_tag="2025-11-14",
                base_dir=root / "replay",
            )
            # Replay snapshots are strictly blocked from backtesting/training loaders
            with self.assertRaises(ScrambledTrialDataError):
                load_verified_discovery_records([p_rep], purpose="backtesting")

    def test_discovery_fetcher_never_falls_back_to_trial_key(self) -> None:
        with patch.dict(os.environ, {"SPORTSDATAIO_API_KEY": "trial-key-should-not-be-used"}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                fetch_discovery_lab_json("https://api.sportsdata.io/v3/nba/scores/json/GamesByDate/2025-12-15")
            self.assertIn("SPORTSDATAIO_DISCOVERY_API_KEY", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
