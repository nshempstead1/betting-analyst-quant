"""Synthetic regression cases for the replay's odds archive adapters."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from betting_analyst.replay_2025 import universe_and_prices as prices


START = "2025-11-16T18:00:00Z"


def game(sport):
    return dict(sport=sport, game_id="test", alt_id="test", game_date="2025-11-16",
                scheduled_start_utc=START, home_team="HOME", away_team="AWAY")


class TestSourceTiming(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for key in ("CACHE_ROOT", "DLAB_ROOT"):
            context = patch.object(prices, key, self.root)
            context.start()
            self.addCleanup(context.stop)

    def test_unknown_time_is_never_a_default_kickoff(self):
        for invalid in (None, "", "25:00", "13:00 invalid", pd.NA):
            self.assertIsNone(prices._et_date_time_to_utc("2025-11-16", invalid))
        self.assertIsNone(prices._espn_start("2025-11-16"))
        self.assertIsNone(prices._espn_start("2025-11-02 01:30"))
        self.assertIsNone(prices._espn_start("2025-03-09 02:30"))
        self.assertEqual(prices._espn_start("2025-11-16 13:00:00"), START)
        self.assertEqual(prices._espn_start("2025-11-16T18:00:00Z"), START)

    def test_untimed_close_has_neither_quote_nor_observation(self):
        (self.root / "past_close_odds_nba.jsonl").write_text(json.dumps({
            "game_id": "test", "odds": [{"open": {"ml_home": -110}, "close": {"ml_home": -115}}]
        }))
        (self.root / "nfl_games.csv").write_text("game_id,home_moneyline\ntest,-120\n")
        data, _ = prices.build_timestamped_2025_prices(pd.DataFrame([game("NFL"), game("NBA")]))
        self.assertEqual(len(data), 3)
        self.assertEqual(data.quote_timing_status.value_counts().to_dict(),
                         {"UNVERIFIED_CLOSE_TIMING": 2, "UNVERIFIED_OPEN_TIMING": 1})
        for column in ("quote_timestamp_utc", "observation_timestamp_utc", "decision_timestamp_utc",
                       "minutes_before_start", "quote_age_minutes"):
            self.assertTrue(data[column].isna().all())

    def _load_movement(self, *rows):
        root = self.root / "normalized/odds_pregame/sport=NFL/season=2025"
        root.mkdir(parents=True, exist_ok=True)
        (root / "pregame_odds_line_movement.parquet").touch()
        base = dict(date_time_utc=START, sportsbook="Consensus", home_team="HOME", away_team="AWAY",
                    home_moneyline=-110, minutes_before_start=60.0)
        with patch.object(prices.pd, "read_parquet", return_value=pd.DataFrame([base | r for r in rows])):
            data, audit = prices.build_timestamped_2025_prices(pd.DataFrame([game("NFL")]))
        return data, audit["source_exclusions"]["NFL|pregame_odds_line_movement"]

    def test_actual_instants_override_rounded_lead_and_lexical_order(self):
        data, excluded = self._load_movement(
            dict(updated_utc="2025-11-16T17:00:00.001Z", home_moneyline=-130),
            dict(updated_utc="2025-11-16T16:59:00Z", home_moneyline=-120),
            dict(updated_utc="2025-11-16T12:00:00-05:00", observation_timestamp_utc="2025-11-16T17:00:00Z"),
            dict(updated_utc=None), dict(updated_utc=START),
        )
        self.assertEqual(excluded["missing_or_invalid_time"], 1)
        self.assertEqual(excluded["post_start"], 1)
        row = data.set_index("price_regime").loc["CONSENSUS_DLAB_T60M"]
        self.assertEqual(row.ml_home, -110)
        self.assertEqual(row.quote_timestamp_utc, "2025-11-16T17:00:00Z")
        self.assertEqual(row.quote_timing_status, "QUOTE_TIMING_OK")

    def test_provider_timestamp_cannot_establish_observation(self):
        data, _ = self._load_movement(dict(updated_utc="2025-11-16T16:59:00Z"))
        self.assertTrue(data.observation_timestamp_utc.isna().all())
        self.assertEqual(set(data.quote_timing_status), {"UNVERIFIED_QUOTE_TIMING"})

    def test_observation_after_decision_and_stale_quotes_cannot_pass(self):
        data, _ = self._load_movement(dict(updated_utc="2025-11-16T16:59:00Z",
                                           observation_timestamp_utc="2025-11-16T17:01:00Z"))
        self.assertEqual(data.set_index("price_regime").loc["CONSENSUS_DLAB_T60M"].quote_timing_status,
                         "LATE_OBSERVATION_REJECTED")
        data, _ = self._load_movement(dict(updated_utc="2025-11-16T13:59:59.999Z"))
        self.assertEqual(set(data.quote_timing_status), {"STALE_QUOTE_EXCLUDED"})

    def test_conflicting_schedules_and_simultaneous_prices_are_excluded(self):
        data, excluded = self._load_movement(
            dict(updated_utc="2025-11-16T16:59:00Z", date_time_utc="2025-11-16T19:00:00Z"),
            dict(updated_utc="2025-11-16T16:59:00Z", home_moneyline=-130),
            dict(updated_utc="2025-11-16T16:59:00Z", home_moneyline=-140),
        )
        self.assertTrue(data.empty)
        self.assertEqual(excluded["conflicting_schedules"], 1)
        self.assertEqual(excluded["CONSENSUS_DLAB_T60M_conflicting_latest"], 2)

    def test_prior_season_price_and_cross_season_duplicates(self):
        row = dict(date_time_utc="2025-01-02T18:00:00Z", sportsbook="Consensus",
                   home_team="HOME", away_team="AWAY", home_moneyline=-110,
                   updated_utc="2025-01-02T17:00:00Z")
        fixture = dict(game("NBA"), game_date="2025-01-02", scheduled_start_utc=row["date_time_utc"])
        for year in (2025, 2026):
            root = self.root / f"normalized/odds_pregame/sport=NBA/season={year}"
            root.mkdir(parents=True)
            pd.DataFrame([row]).to_parquet(root / "pregame_odds.parquet", index=False)
            data, _ = prices.build_timestamped_2025_prices(pd.DataFrame([fixture]))
            self.assertEqual(len(data), 1)
            self.assertEqual(data.iloc[0].ml_home, -110)
