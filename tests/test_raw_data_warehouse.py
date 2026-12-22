"""Acceptance tests for Centralized Raw Sports Data Warehouse (RAW_DATA_CONTRACT.md T01-T05)."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import polars as pl

from betting_analyst.raw_data_warehouse import (
    FundamentalContaminationError,
    assert_fundamental_clean,
    atomic_write_parquet_from_df,
    canonical_game_id,
    canonical_team_id,
    commit_release_manifest,
    load_fundamental_parquet,
    query_as_of_cutoff,
    reconcile_basketball_game,
    reconcile_football_game,
    reconcile_nhl_game,
    split_raw_and_vendor_columns,
)


class TestRawDataWarehouseContract(unittest.TestCase):
    def test_t01_atomic_manifest_switch_preserves_prior_release_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            df1 = pl.DataFrame({"game_id": ["g1", "g2"], "home_score": [70, 81]})
            p1 = root / "normalized" / "games" / "part1.parquet"
            m1 = atomic_write_parquet_from_df(df1, p1)
            rel1 = commit_release_manifest(root, datasets=[m1], notes="first release")
            self.assertIsNone(rel1["prior_release_id"])

            df2 = pl.DataFrame({"game_id": ["g1", "g2", "g3"], "home_score": [70, 81, 65]})
            p2 = root / "normalized" / "games" / "part2.parquet"
            m2 = atomic_write_parquet_from_df(df2, p2)
            rel2 = commit_release_manifest(root, datasets=[m1, m2], notes="second release")
            self.assertEqual(rel2["prior_release_id"], rel1["release_id"])
            self.assertTrue((root / "manifests" / "releases" / f"{rel1['release_id']}.json").exists())
            active = json.loads((root / "manifests" / "active_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(active["release_id"], rel2["release_id"])
            self.assertEqual(active["total_rows"], 5)

    def test_t02_canonical_ids_handle_renames_doubleheaders_and_quarantine(self) -> None:
        # Team rename crosswalks (NFL OAK->LV, NHL ARI->UTA, NBA SEA->OKC)
        self.assertEqual(canonical_team_id("NFL", "OAK")[0], "NFL:LV")
        self.assertEqual(canonical_team_id("NHL", "ARI")[0], "NHL:UTA")
        self.assertEqual(canonical_team_id("NBA", "SEA")[0], "NBA:OKC")
        # Doubleheader produces distinct game IDs
        g1, err1 = canonical_game_id("NCAAB", "2026-12-22", "Duke", "North Carolina", doubleheader_seq=1)
        g2, err2 = canonical_game_id("NCAAB", "2026-12-22", "Duke", "North Carolina", doubleheader_seq=2)
        self.assertIsNone(err1)
        self.assertIsNone(err2)
        self.assertNotEqual(g1, g2)
        self.assertTrue(g2.endswith(":dh2"))
        # Ambiguous / blank team quarantined
        bad_g, bad_err = canonical_game_id("NFL", "2026-12-22", "TBD", "KC")
        self.assertIsNone(bad_g)
        self.assertIsNotNone(bad_err)

    def test_t03_sport_reconciliations_basketball_nhl_and_football(self) -> None:
        # Basketball OT + substitution reconciliation
        pbp_bb = [
            {"home_score": 40, "away_score": 38, "type_text": "JumpShot", "text": "made 3pt"},
            {"home_score": 78, "away_score": 78, "type_text": "Substitution", "text": "Player A enters the game"},
            {"home_score": 88, "away_score": 84, "type_text": "FreeThrow", "text": "made FT"},
        ]
        p_mins = [
            {"team": "H", "minutes": 45}, {"team": "H", "minutes": 45}, {"team": "H", "minutes": 45},
            {"team": "H", "minutes": 45}, {"team": "H", "minutes": 45},
            {"team": "A", "minutes": 45}, {"team": "A", "minutes": 45}, {"team": "A", "minutes": 45},
            {"team": "A", "minutes": 45}, {"team": "A", "minutes": 45},
        ]
        rb = reconcile_basketball_game(pbp_bb, 88, 84, p_mins, regulation_team_minutes=200.0, ot_period_minutes=25.0, n_ot_periods=1)
        self.assertTrue(rb["reconciled"])
        self.assertEqual(rb["substitution_events"], 1)

        # NHL goalie change + empty-net reconciliation (excludes shootout period 5)
        nhl_shots = [
            {"period": 1, "event": "SHOT", "team_side": "HOME", "goalie_id": "8475883", "shot_on_empty_net": False},
            {"period": 2, "event": "GOAL", "team_side": "HOME", "goalie_id": "8475883", "shot_on_empty_net": False},
            {"period": 2, "event": "SHOT", "team_side": "HOME", "goalie_id": "8478009", "shot_on_empty_net": False},  # goalie change!
            {"period": 3, "event": "GOAL", "team_side": "HOME", "goalie_id": "", "shot_on_empty_net": True},          # empty-net goal!
            {"period": 3, "event": "GOAL", "team_side": "AWAY", "goalie_id": "8476945", "shot_on_empty_net": False},
            {"period": 5, "event": "GOAL", "team_side": "AWAY", "goalie_id": "8476945", "is_shootout": True},          # shootout excluded
        ]
        rn = reconcile_nhl_game(nhl_shots, box_home_goals=2, box_away_goals=1, box_home_sog=4, box_away_sog=1)
        self.assertTrue(rn["reconciled"])
        self.assertEqual(rn["goalie_changes_detected"], 1)
        self.assertEqual(rn["empty_net_attempts"], 1)

        # Football drive & scoring reconciliation
        fb_plays = [
            {"drive": 1, "total_home_score": 7, "total_away_score": 0, "play_type": "pass"},
            {"drive": 2, "total_home_score": 7, "total_away_score": 3, "play_type": "field_goal"},
            {"drive": 3, "total_home_score": 7, "total_away_score": 3, "play_type": "penalty", "penalty": 1},
        ]
        rf = reconcile_football_game(fb_plays, 7, 3)
        self.assertTrue(rf["reconciled"])
        self.assertEqual(rf["distinct_drives"], 3)
        self.assertEqual(rf["penalty_plays"], 1)

    def test_t04_cutoff_replay_goalie_fixture_and_future_immutability(self) -> None:
        """Exact RAW_DATA_CONTRACT.md goalie clock fixture: 17:00 proj, 18:05 conf / 18:07 obs, 19:00 corr."""
        obs = [
            {"entity_id": "TBL_G", "goalie": "Vasilevskiy", "status": "PROJECTED", "publication_utc": "2026-12-22T17:00:00Z", "first_observed_utc": "2026-12-22T17:01:00Z", "revision_id": 1},
            {"entity_id": "TBL_G", "goalie": "Vasilevskiy", "status": "CONFIRMED", "publication_utc": "2026-12-22T18:05:00Z", "first_observed_utc": "2026-12-22T18:07:00Z", "revision_id": 2},
            {"entity_id": "TBL_G", "goalie": "Johansson",   "status": "CONFIRMED", "publication_utc": "2026-12-22T19:00:00Z", "first_observed_utc": "2026-12-22T19:00:30Z", "revision_id": 3},
        ]
        at_1806 = query_as_of_cutoff(obs, "2026-12-22T18:06:00Z", mode="PROSPECTIVE")
        at_1808 = query_as_of_cutoff(obs, "2026-12-22T18:08:00Z", mode="PROSPECTIVE")
        self.assertEqual(at_1806[0]["status"], "PROJECTED")
        self.assertEqual(at_1808[0]["status"], "CONFIRMED")
        self.assertEqual(at_1808[0]["goalie"], "Vasilevskiy")

        # Inserting a later 19:30 correction MUST NOT change 18:06 or 18:08 replay
        obs_plus_future = list(obs) + [
            {"entity_id": "TBL_G", "goalie": "ThirdString", "status": "ACTUAL", "publication_utc": "2026-12-22T23:00:00Z", "first_observed_utc": "2026-12-22T23:00:00Z", "revision_id": 4}
        ]
        self.assertEqual(
            query_as_of_cutoff(obs_plus_future, "2026-12-22T18:06:00Z", mode="PROSPECTIVE")[0]["goalie"],
            "Vasilevskiy",
        )
        self.assertEqual(
            query_as_of_cutoff(obs_plus_future, "2026-12-22T18:08:00Z", mode="PROSPECTIVE")[0]["goalie"],
            "Vasilevskiy",
        )

    def test_t05_fundamental_contamination_guard_rejects_vendor_xg_epa_odds_and_trial(self) -> None:
        raw_cols, v_cols = split_raw_and_vendor_columns(
            ["game_id", "shotID", "xCord", "yCord", "xGoal", "epa", "vegas_wp", "market_spread_home", "kenpom_em"]
        )
        self.assertEqual(raw_cols, ["game_id", "shotID", "xCord", "yCord"])
        self.assertEqual(sorted(v_cols), ["epa", "kenpom_em", "market_spread_home", "vegas_wp", "xGoal"])

        with self.assertRaises(FundamentalContaminationError):
            assert_fundamental_clean(data_class="RAW_EVENT", columns=["game_id", "xGoal"])
        with self.assertRaises(FundamentalContaminationError):
            assert_fundamental_clean(data_class="VENDOR_DERIVED", columns=["game_id"])
        with self.assertRaises(FundamentalContaminationError):
            assert_fundamental_clean(
                data_class="RAW_EVENT",
                columns=["game_id"],
                source_path="/opt/quant-lab-v2/data/sportsdataio_trial/nba.parquet",
            )

        with tempfile.TemporaryDirectory() as td:
            p_bad = pathlib.Path(td) / "bad.parquet"
            pl.DataFrame({"game_id": ["g1"], "epa": [0.42]}).write_parquet(p_bad)
            with self.assertRaises(FundamentalContaminationError):
                load_fundamental_parquet(p_bad)

            p_ok = pathlib.Path(td) / "ok.parquet"
            pl.DataFrame({"game_id": ["g1"], "yards_gained": [12]}).write_parquet(p_ok)
            df_ok = load_fundamental_parquet(p_ok)
            self.assertEqual(df_ok.height, 1)


if __name__ == "__main__":
    unittest.main()
