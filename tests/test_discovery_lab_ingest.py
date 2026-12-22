"""Regression tests for SportsDataIO Discovery Lab v2 physical outcome separation, PIT guards, versioning & rollback."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import polars as pl

from betting_analyst.discovery_lab_ingest import (
    DiscoveryLabLeakageError,
    DiscoveryLabPromotionError,
    FORBIDDEN_OUTCOME_COLS,
    FORBIDDEN_PROJECTION_POSTHOC_COLS,
    _promote_release,
    _store_immutable_parquet,
    extract_schedule_and_outcomes,
    load_discovery_lab_parquet,
    rollback_discovery_release,
    split_odds_and_outcomes,
    verify_discovery_release,
)


class TestDiscoveryLabHardening(unittest.TestCase):
    def test_physical_separation_of_scores_and_poststart_quarantine(self) -> None:
        games = [
            {
                "GameId": 1001,
                "SeasonType": 1,
                "DateTime": "2025-11-10T19:00:00",
                "HomeTeamName": "BOS",
                "AwayTeamName": "NYK",
                "Status": "Final",
                "HomeTeamScore": 115,
                "AwayTeamScore": 108,
                "PregameOdds": [
                    {
                        "GameOddId": 1,
                        "Sportsbook": "Consensus",
                        "SportsbookId": 99,
                        "OddType": "pregame",
                        "Created": "2025-11-10T10:00:00",
                        "Updated": "2025-11-10T18:55:00",  # 5m pregame -> VALID
                        "HomeMoneyLine": -180,
                        "AwayMoneyLine": 155,
                        "HomePointSpread": -4.5,
                        "AwayPointSpread": 4.5,
                        "OverUnder": 221.5,
                    },
                    {
                        "GameOddId": 2,
                        "Sportsbook": "Consensus",
                        "SportsbookId": 99,
                        "OddType": "pregame",
                        "Created": "2025-11-10T10:00:00",
                        "Updated": "2025-11-10T19:00:02",  # 2s post-start -> QUARANTINED
                        "HomeMoneyLine": -210,
                        "AwayMoneyLine": 175,
                        "HomePointSpread": -5.5,
                        "AwayPointSpread": 5.5,
                        "OverUnder": 222.0,
                    },
                ],
            }
        ]
        pre, post, outs = split_odds_and_outcomes(games, sport="NBA", season=2026)
        self.assertEqual(len(pre), 1)
        self.assertEqual(len(post), 1)
        self.assertEqual(len(outs), 1)

        # Zero outcome/score columns in pregame odds
        for bad in ("home_score", "away_score", "status", "HomeTeamScore", "AwayTeamScore", "Status"):
            self.assertNotIn(bad, pre[0])
        self.assertGreater(pre[0]["minutes_before_start"], 0.0)
        self.assertLessEqual(post[0]["minutes_before_start"], 0.0)

        # Final scores exist ONLY in settlement_outcomes
        self.assertEqual(outs[0]["home_score"], 115)
        self.assertEqual(outs[0]["away_score"], 108)
        self.assertEqual(outs[0]["status"], "Final")

    def test_schedule_strips_scores_and_market_prices(self) -> None:
        raw = [
            {
                "GameID": 55,
                "SeasonType": 3,
                "DateTime": "2026-04-20T20:00:00",
                "HomeTeam": "OKC",
                "AwayTeam": "DEN",
                "Status": "Final",
                "HomeTeamScore": 109,
                "AwayTeamScore": 102,
                "PointSpread": -6.5,
                "OverUnder": 218.5,
                "HomeTeamMoneyLine": -240,
                "StadiumID": 12,
            }
        ]
        sched, outs = extract_schedule_and_outcomes(raw, sport="NBA", season=2026)
        self.assertEqual(len(sched), 1)
        self.assertEqual(len(outs), 1)
        self.assertIn("StadiumID", sched[0])
        for col in ("HomeTeamScore", "AwayTeamScore", "Status", "PointSpread", "OverUnder", "HomeTeamMoneyLine"):
            self.assertNotIn(col, sched[0])
        self.assertTrue(outs[0]["is_postseason"])

    def test_leakage_guards_block_unverified_pit_and_outcomes_and_posthoc_cols(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Trying to store a pregame table with HomeTeamScore must fail
            with self.assertRaises(DiscoveryLabLeakageError):
                _store_immutable_parquet(
                    [{"game_id": 1, "HomeTeamScore": 100, "minutes_before_start": 10.0}],
                    root=root, sport="NBA", season=2026, dataset="pregame_odds",
                    category="odds_pregame", data_class="MARKET_PRICE_PREGAME",
                )

            # 2. Trying to store pregame odds with post-start timestamp must fail
            with self.assertRaises(DiscoveryLabLeakageError):
                _store_immutable_parquet(
                    [{"game_id": 1, "minutes_before_start": -0.5}],
                    root=root, sport="NBA", season=2026, dataset="pregame_odds",
                    category="odds_pregame", data_class="MARKET_PRICE_PREGAME",
                )

            # 3. Trying to store projection with post-hoc Started column must fail
            with self.assertRaises(DiscoveryLabLeakageError):
                _store_immutable_parquet(
                    [{"PlayerID": 1, "Minutes": 32.0, "Started": 1}],
                    root=root, sport="NBA", season=2026, dataset="player_game_projections",
                    category="projections", data_class="VENDOR_DERIVED_UNVERIFIED_PIT",
                    pit_status="UNVERIFIABLE_HISTORICAL_PIT", confirmatory_backtest_eligible=False,
                )

            # 4. Valid unverified-PIT projection & outcome stored, then blocked by guarded loader
            proj_e = _store_immutable_parquet(
                [{"PlayerID": 1, "Minutes": 32.0, "Points": 24.5}],
                root=root, sport="NBA", season=2026, dataset="player_game_projections",
                category="projections", data_class="VENDOR_DERIVED_UNVERIFIED_PIT",
                pit_status="UNVERIFIABLE_HISTORICAL_PIT", confirmatory_backtest_eligible=False,
            )
            out_e = _store_immutable_parquet(
                [{"game_id": 1, "home_score": 110, "away_score": 101, "status": "Final"}],
                root=root, sport="NBA", season=2026, dataset="settlement_outcomes",
                category="outcomes", data_class="SETTLEMENT_OUTCOME",
                pit_status="POST_GAME_OUTCOME", confirmatory_backtest_eligible=False,
            )
            pre_e = _store_immutable_parquet(
                [{"game_id": 1, "home_point_spread": -4.5, "minutes_before_start": 30.0}],
                root=root, sport="NBA", season=2026, dataset="pregame_odds",
                category="odds_pregame", data_class="MARKET_PRICE_PREGAME",
            )
            _promote_release(root=root, release_id="rel_001", new_entries=[proj_e, out_e, pre_e], call_stats={}, line_movement_status={})

            # Confirmatory loader MUST block unverified-PIT projections and outcomes
            with self.assertRaises(DiscoveryLabLeakageError):
                load_discovery_lab_parquet(proj_e["path"], root=root)
            with self.assertRaises(DiscoveryLabLeakageError):
                load_discovery_lab_parquet(out_e["path"], root=root)
            # Fundamental-only mode MUST block market prices
            with self.assertRaises(DiscoveryLabLeakageError):
                load_discovery_lab_parquet(pre_e["path"], root=root, allow_market_prices=False)

            # Exploratory / explicit opt-in succeeds
            self.assertEqual(load_discovery_lab_parquet(proj_e["path"], root=root, allow_unverified_pit=True).height, 1)
            self.assertEqual(load_discovery_lab_parquet(out_e["path"], root=root, allow_outcomes=True).height, 1)
            self.assertEqual(load_discovery_lab_parquet(pre_e["path"], root=root).height, 1)

    def test_complete_manifest_preservation_failure_gate_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            e1_nfl = _store_immutable_parquet(
                [{"game_id": 1, "home_point_spread": -3.0, "minutes_before_start": 60.0}],
                root=root, sport="NFL", season=2025, dataset="pregame_odds",
                category="odds_pregame", data_class="MARKET_PRICE_PREGAME",
            )
            e1_nba = _store_immutable_parquet(
                [{"game_id": 10, "home_point_spread": -5.0, "minutes_before_start": 45.0}],
                root=root, sport="NBA", season=2026, dataset="pregame_odds",
                category="odds_pregame", data_class="MARKET_PRICE_PREGAME",
            )
            mf1 = _promote_release(root=root, release_id="rel_v1", new_entries=[e1_nfl, e1_nba], call_stats={"NFL": {"fatal_errors": 0}}, line_movement_status={})
            self.assertEqual(mf1["dataset_count"], 2)

            # Fatal error MUST block promotion and preserve rel_v1 untouched
            with self.assertRaises(DiscoveryLabPromotionError):
                _promote_release(
                    root=root, release_id="rel_bad",
                    new_entries=[e1_nfl],
                    call_stats={"NBA": {"fatal_errors": 1}},
                    line_movement_status={},
                )
            self.assertEqual(verify_discovery_release(root=root)["release_id"], "rel_v1")

            # Release v2 updates ONLY NBA (+1 row) -> NFL MUST be preserved untouched!
            e2_nba = _store_immutable_parquet(
                [
                    {"game_id": 10, "home_point_spread": -5.0, "minutes_before_start": 45.0},
                    {"game_id": 11, "home_point_spread": -2.5, "minutes_before_start": 30.0},
                ],
                root=root, sport="NBA", season=2026, dataset="pregame_odds",
                category="odds_pregame", data_class="MARKET_PRICE_PREGAME",
            )
            mf2 = _promote_release(root=root, release_id="rel_v2", new_entries=[e2_nba], call_stats={"NBA": {"fatal_errors": 0}}, line_movement_status={})
            self.assertEqual(mf2["dataset_count"], 2)
            self.assertEqual(mf2["total_rows"], 3)

            # Row shrink without allow_shrink MUST be blocked
            with self.assertRaises(DiscoveryLabPromotionError):
                _promote_release(root=root, release_id="rel_shrink", new_entries=[e1_nba], call_stats={}, line_movement_status={})

            # Verify both releases & roll back to rel_v1
            self.assertTrue(verify_discovery_release(root=root)["ok"])
            self.assertTrue(verify_discovery_release(root=root, release_id="rel_v1")["ok"])
            rb = rollback_discovery_release(root=root, release_id="rel_v1")
            self.assertTrue(rb["ok"])
            self.assertEqual(verify_discovery_release(root=root)["release_id"], "rel_v1")
            self.assertEqual(pl.read_parquet(e1_nba["path"]).height, 1)


if __name__ == "__main__":
    unittest.main()
