"""Comprehensive regression & acceptance tests for Centralized Raw Sports Data Warehouse (v2).

Covers RAW_DATA_CONTRACT.md T01-T05 AND every DEC-017 review lifecycle scenario:
- Full backfill followed by daily-only refresh preserving 100% of unchanged historical datasets
- Stale cache defeat & freshness verification (HTTP 304 vs 200 changed hash + immutable revisions/)
- Provider failure & partial ingestion blocking promotion and preserving last-known-good release
- Immutable content-addressed storage (`objects/sha256/...`) enabling exact historical replay
- Atomic rollback (`rollback_to_release`) restoring active manifest & symlinks cleanly
- Independent release verification (`verify_release_manifest`) & exact sport-to-total row reconciliation
"""

from __future__ import annotations

import io
import json
import pathlib
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

import polars as pl

from betting_analyst.raw_data_warehouse import (
    FundamentalContaminationError,
    assert_fundamental_clean,
    canonical_active_path,
    canonical_game_id,
    canonical_team_id,
    commit_release_manifest,
    dataset_key_of,
    download_to_immutable,
    load_fundamental_parquet,
    query_as_of_cutoff,
    reconcile_basketball_game,
    reconcile_football_game,
    reconcile_nhl_game,
    resolve_release_dataset_path,
    rollback_to_release,
    run_bulk_ingestion,
    split_raw_and_vendor_columns,
    verify_release_manifest,
    write_content_addressed_parquet,
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200, etag: str = '"v1"') -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = {"ETag": etag, "Last-Modified": "Tue, 22 Dec 2026 20:00:00 GMT"}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args) -> None:
        return None


def _parquet_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


class TestRawDataWarehouseContract(unittest.TestCase):
    def test_t01_atomic_manifest_switch_preserves_prior_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            df1 = pl.DataFrame({"game_id": ["g1", "g2"], "home_score": [70, 81]})
            m1 = write_content_addressed_parquet(df1, root)
            m1.update({"sport": "NBA", "table": "games", "source": "sdv_espn", "season": 2025, "path": str(canonical_active_path(root, "games", "NBA", "sdv_espn", 2025))})
            rel1 = commit_release_manifest(root, datasets=[m1], notes="first release")
            self.assertIsNone(rel1["prior_release_id"])

            df2 = pl.DataFrame({"game_id": ["g3", "g4", "g5"], "home_score": [99, 102, 88]})
            m2 = write_content_addressed_parquet(df2, root)
            m2.update({"sport": "NBA", "table": "games", "source": "sdv_espn", "season": 2026, "path": str(canonical_active_path(root, "games", "NBA", "sdv_espn", 2026))})
            rel2 = commit_release_manifest(root, datasets=[m1, m2], notes="second release")
            self.assertEqual(rel2["prior_release_id"], rel1["release_id"])
            self.assertEqual(rel2["total_rows"], 5)
            self.assertEqual(rel2["rows_by_sport"], {"NBA": 5})
            self.assertTrue((root / "manifests" / "releases" / f"{rel1['release_id']}.json").exists())

    def test_t02_canonical_ids_handle_renames_doubleheaders_and_quarantine(self) -> None:
        self.assertEqual(canonical_team_id("NFL", "OAK")[0], "NFL:LV")
        self.assertEqual(canonical_team_id("NHL", "ARI")[0], "NHL:UTA")
        self.assertEqual(canonical_team_id("NBA", "SEA")[0], "NBA:OKC")
        g1, err1 = canonical_game_id("NCAAB", "2026-12-22", "Duke", "North Carolina", doubleheader_seq=1)
        g2, err2 = canonical_game_id("NCAAB", "2026-12-22", "Duke", "North Carolina", doubleheader_seq=2)
        self.assertIsNone(err1)
        self.assertIsNone(err2)
        self.assertNotEqual(g1, g2)
        self.assertTrue(g2.endswith(":dh2"))
        bad_g, bad_err = canonical_game_id("NFL", "2026-12-22", "TBD", "KC")
        self.assertIsNone(bad_g)
        self.assertIsNotNone(bad_err)

    def test_t03_sport_reconciliations_basketball_nhl_and_football(self) -> None:
        pbp_bb = [
            {"home_score": 40, "away_score": 38, "type_text": "JumpShot", "text": "made 3pt"},
            {"home_score": 78, "away_score": 78, "type_text": "Substitution", "text": "Player A enters the game"},
            {"home_score": 88, "away_score": 84, "type_text": "FreeThrow", "text": "made FT"},
        ]
        p_mins = [{"team": "H", "minutes": 45}] * 5 + [{"team": "A", "minutes": 45}] * 5
        rb = reconcile_basketball_game(pbp_bb, 88, 84, p_mins, regulation_team_minutes=200.0, ot_period_minutes=25.0, n_ot_periods=1)
        self.assertTrue(rb["reconciled"])
        self.assertEqual(rb["substitution_events"], 1)

        nhl_shots = [
            {"period": 1, "event": "SHOT", "team_side": "HOME", "goalie_id": "8475883", "shot_on_empty_net": False},
            {"period": 2, "event": "GOAL", "team_side": "HOME", "goalie_id": "8475883", "shot_on_empty_net": False},
            {"period": 2, "event": "SHOT", "team_side": "HOME", "goalie_id": "8478009", "shot_on_empty_net": False},
            {"period": 3, "event": "GOAL", "team_side": "HOME", "goalie_id": "", "shot_on_empty_net": True},
            {"period": 3, "event": "GOAL", "team_side": "AWAY", "goalie_id": "8476945", "shot_on_empty_net": False},
            {"period": 5, "event": "GOAL", "team_side": "AWAY", "goalie_id": "8476945", "is_shootout": True},
        ]
        rn = reconcile_nhl_game(nhl_shots, box_home_goals=2, box_away_goals=1, box_home_sog=4, box_away_sog=1)
        self.assertTrue(rn["reconciled"])
        self.assertEqual(rn["goalie_changes_detected"], 1)
        self.assertEqual(rn["empty_net_attempts"], 1)

        fb_plays = [
            {"drive": 1, "total_home_score": 7, "total_away_score": 0, "play_type": "pass"},
            {"drive": 2, "total_home_score": 7, "total_away_score": 3, "play_type": "field_goal"},
            {"drive": 3, "total_home_score": 7, "total_away_score": 3, "play_type": "penalty", "penalty": 1},
        ]
        rf = reconcile_football_game(fb_plays, 7, 3)
        self.assertTrue(rf["reconciled"])
        self.assertEqual(rf["distinct_drives"], 3)

    def test_t04_cutoff_replay_goalie_fixture_and_future_immutability(self) -> None:
        obs = [
            {"entity_id": "TBL_G", "goalie": "Vasilevskiy", "status": "PROJECTED", "publication_utc": "2026-12-22T17:00:00Z", "first_observed_utc": "2026-12-22T17:01:00Z", "revision_id": 1},
            {"entity_id": "TBL_G", "goalie": "Vasilevskiy", "status": "CONFIRMED", "publication_utc": "2026-12-22T18:05:00Z", "first_observed_utc": "2026-12-22T18:07:00Z", "revision_id": 2},
            {"entity_id": "TBL_G", "goalie": "Johansson",   "status": "CONFIRMED", "publication_utc": "2026-12-22T19:00:00Z", "first_observed_utc": "2026-12-22T19:00:30Z", "revision_id": 3},
        ]
        self.assertEqual(query_as_of_cutoff(obs, "2026-12-22T18:06:00Z", mode="PROSPECTIVE")[0]["status"], "PROJECTED")
        self.assertEqual(query_as_of_cutoff(obs, "2026-12-22T18:08:00Z", mode="PROSPECTIVE")[0]["status"], "CONFIRMED")

        obs_plus_future = list(obs) + [
            {"entity_id": "TBL_G", "goalie": "ThirdString", "status": "ACTUAL", "publication_utc": "2026-12-22T23:00:00Z", "first_observed_utc": "2026-12-22T23:00:00Z", "revision_id": 4}
        ]
        self.assertEqual(query_as_of_cutoff(obs_plus_future, "2026-12-22T18:08:00Z", mode="PROSPECTIVE")[0]["goalie"], "Vasilevskiy")

    def test_t05_fundamental_contamination_guard(self) -> None:
        raw_cols, v_cols = split_raw_and_vendor_columns(["game_id", "shotID", "xCord", "yCord", "xGoal", "epa", "vegas_wp", "market_spread_home", "kenpom_em"])
        self.assertEqual(raw_cols, ["game_id", "shotID", "xCord", "yCord"])
        self.assertEqual(sorted(v_cols), ["epa", "kenpom_em", "market_spread_home", "vegas_wp", "xGoal"])
        with self.assertRaises(FundamentalContaminationError):
            assert_fundamental_clean(data_class="RAW_EVENT", columns=["game_id", "xGoal"])
        with self.assertRaises(FundamentalContaminationError):
            assert_fundamental_clean(data_class="VENDOR_DERIVED", columns=["game_id"])
        with self.assertRaises(FundamentalContaminationError):
            assert_fundamental_clean(data_class="RAW_EVENT", columns=["game_id"], source_path="/opt/quant-lab-v2/data/sportsdataio_trial/nba.parquet")

        with tempfile.TemporaryDirectory() as td:
            p_bad = pathlib.Path(td) / "bad.parquet"
            pl.DataFrame({"game_id": ["g1"], "epa": [0.42]}).write_parquet(p_bad)
            with self.assertRaises(FundamentalContaminationError):
                load_fundamental_parquet(p_bad)

    def test_stale_cache_defeat_304_and_changed_payload_revisions(self) -> None:
        """Verify refresh_live=True checks upstream (304 unchanged vs 200 changed hash archiving prior revision)."""
        with tempfile.TemporaryDirectory() as td:
            dest = pathlib.Path(td) / "raw" / "nba_2027.parquet"
            b1 = _parquet_bytes(pl.DataFrame({"game_id": [1, 2], "pts": [100, 105]}))
            b2 = _parquet_bytes(pl.DataFrame({"game_id": [1, 2, 3], "pts": [100, 105, 112]}))

            # 1. Initial download
            with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(b1, 200, '"etag-v1"')):
                m1 = download_to_immutable("https://example.com/nba_2027.parquet", dest, provider="sdv", sport="NBA", dataset="pbp", season=2027, rights_class="OPEN")
            self.assertEqual(m1["freshness_status"], "NEW_INGEST")

            # 2. Daily refresh with HTTP 304 -> VERIFIED_FRESH_UNCHANGED_HASH
            def _raise_304(req, timeout=90):
                self.assertEqual(req.get_header("If-none-match"), '"etag-v1"')
                raise urllib.error.HTTPError(req.full_url, 304, "Not Modified", {}, None)

            with patch("urllib.request.urlopen", side_effect=_raise_304):
                m2 = download_to_immutable("https://example.com/nba_2027.parquet", dest, provider="sdv", sport="NBA", dataset="pbp", season=2027, rights_class="OPEN", refresh_live=True)
            self.assertEqual(m2["freshness_status"], "VERIFIED_FRESH_UNCHANGED_HASH")
            self.assertEqual(m2["sha256"], m1["sha256"])

            # 3. Daily refresh with NEW upstream bytes -> UPDATED_NEW_HASH & prior revision preserved!
            with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(b2, 200, '"etag-v2"')):
                m3 = download_to_immutable("https://example.com/nba_2027.parquet", dest, provider="sdv", sport="NBA", dataset="pbp", season=2027, rights_class="OPEN", refresh_live=True)
            self.assertEqual(m3["freshness_status"], "UPDATED_NEW_HASH")
            self.assertNotEqual(m3["sha256"], m1["sha256"])
            revs = list((dest.parent / "revisions").glob("*"))
            self.assertEqual(len(revs), 1)

    def test_backfill_then_daily_refresh_preserves_history_replay_and_rollback(self) -> None:
        """Full backfill -> daily_only refresh (new 2027 rows) -> replay rel1 -> rollback to rel1."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # Seed an initial multi-sport release (historical NFL 2024 + NBA 2026 + current NBA 2027 v1)
            nfl_2024 = write_content_addressed_parquet(pl.DataFrame({"game_id": ["nfl1"], "yards": [10]}), root)
            nfl_2024.update({"sport": "NFL", "table": "plays_and_shots", "source": "nflverse_pbp", "season": 2024, "data_class": "RAW_EVENT", "path": str(canonical_active_path(root, "plays_and_shots", "NFL", "nflverse_pbp", 2024))})

            nba_2026 = write_content_addressed_parquet(pl.DataFrame({"game_id": ["nba26_1", "nba26_2"], "pts": [2, 3]}), root)
            nba_2026.update({"sport": "NBA", "table": "plays_and_shots", "source": "sdv_espn_pbp", "season": 2026, "data_class": "RAW_EVENT", "path": str(canonical_active_path(root, "plays_and_shots", "NBA", "sdv_espn_pbp", 2026))})

            nba_2027_v1_df = pl.DataFrame({"game_id": ["nba27_1"], "pts": [2]})
            nba_2027_v1 = write_content_addressed_parquet(nba_2027_v1_df, root)
            nba_2027_v1.update({"sport": "NBA", "table": "plays_and_shots", "source": "sdv_espn_pbp", "season": 2027, "data_class": "RAW_EVENT", "path": str(canonical_active_path(root, "plays_and_shots", "NBA", "sdv_espn_pbp", 2027))})

            rel1 = commit_release_manifest(root, datasets=[nfl_2024, nba_2026, nba_2027_v1], notes="backfill v1")
            self.assertEqual(rel1["dataset_count"], 3)
            self.assertEqual(rel1["total_rows"], 4)

            # Daily refresh for NBA only: upstream 2027 endpoints return NEW rows!
            b_pbp_v2 = _parquet_bytes(pl.DataFrame({"game_id": ["nba27_1", "nba27_2", "nba27_3"], "pts": [2, 3, 2]}))
            b_small = _parquet_bytes(pl.DataFrame({"game_id": ["nba27_1"], "val": [1]}))

            def _fake_open(req, timeout=90):
                if "espn_nba_pbp" in req.full_url:
                    return _FakeHTTPResponse(b_pbp_v2, 200, '"pbp-v2"')
                return _FakeHTTPResponse(b_small, 200, '"other-v1"')

            with patch("urllib.request.urlopen", side_effect=_fake_open):
                res = run_bulk_ingestion(root=root, sports=["NBA"], daily_only=True)

            self.assertTrue(res["promoted"])
            rel2_id = res["release_id"]
            # MUST preserve unchanged historical NFL 2024 + NBA 2026 AND add/refresh NBA 2027 tables!
            self.assertGreaterEqual(res["datasets_total"], 7)
            self.assertEqual(res["datasets_carried_forward"], 2)  # NFL 2024 + NBA 2026 preserved!

            # Active symlink for NBA 2027 PBP now points to v2 (3 rows)
            active_pbp = pl.read_parquet(canonical_active_path(root, "plays_and_shots", "NBA", "sdv_espn_pbp", 2027))
            self.assertEqual(active_pbp.height, 3)

            # HISTORICAL REPLAY: rel1 NBA 2027 PBP is STILL 100% reproducible via immutable objects/sha256/ (1 row)!
            rel1_pbp_obj = resolve_release_dataset_path(root, rel1["release_id"], "NBA|plays_and_shots|sdv_espn_pbp|2027")
            self.assertEqual(pl.read_parquet(rel1_pbp_obj).height, 1)
            self.assertTrue(verify_release_manifest(root, release_id=rel1["release_id"])["verified"])
            self.assertTrue(verify_release_manifest(root)["verified"])

            # ROLLBACK to rel1: active symlink & active_manifest.json snap back to 1 row & 3 datasets!
            rb = rollback_to_release(root, rel1["release_id"])
            self.assertEqual(rb["release_id"], rel1["release_id"])
            self.assertEqual(pl.read_parquet(canonical_active_path(root, "plays_and_shots", "NBA", "sdv_espn_pbp", 2027)).height, 1)
            self.assertTrue(verify_release_manifest(root)["verified"])
            # And rel2 is STILL intact in immutable objects/sha256/!
            self.assertTrue(verify_release_manifest(root, release_id=rel2_id)["verified"])

    def test_provider_failure_and_partial_ingestion_block_promotion(self) -> None:
        """If ANY provider fails during daily refresh, active_manifest & symlinks MUST stay on last-known-good."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            nba_2027_v1 = write_content_addressed_parquet(pl.DataFrame({"game_id": ["g1"], "pts": [10]}), root)
            nba_2027_v1.update({"sport": "NBA", "table": "plays_and_shots", "source": "sdv_espn_pbp", "season": 2027, "data_class": "RAW_EVENT", "path": str(canonical_active_path(root, "plays_and_shots", "NBA", "sdv_espn_pbp", 2027))})
            lkg = commit_release_manifest(root, datasets=[nba_2027_v1], notes="lkg")

            # Simulate partial failure: espn_nba_pbp succeeds with new rows, but espn_nba_schedules returns HTTP 500!
            b_new = _parquet_bytes(pl.DataFrame({"game_id": ["g1", "g2"], "pts": [10, 20]}))

            def _partial_fail(req, timeout=90):
                if "schedules" in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 500, "Internal Server Error", {}, None)
                return _FakeHTTPResponse(b_new, 200, '"partial-v2"')

            with patch("urllib.request.urlopen", side_effect=_partial_fail), patch("time.sleep", return_value=None):
                res = run_bulk_ingestion(root=root, sports=["NBA"], daily_only=True)

            self.assertFalse(res["promoted"])
            self.assertEqual(res["preserved_active_release_id"], lkg["release_id"])
            self.assertGreater(res["errors_count"], 0)
            # Active manifest & symlink MUST still point to LKG (1 row, NOT partial 2 rows!)
            active = json.loads((root / "manifests" / "active_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(active["release_id"], lkg["release_id"])
            self.assertEqual(pl.read_parquet(canonical_active_path(root, "plays_and_shots", "NBA", "sdv_espn_pbp", 2027)).height, 1)
            # Failed release diagnostic logged under manifests/failed/
            self.assertEqual(len(list((root / "manifests" / "failed").glob("failed_*.json"))), 1)

    def test_verify_release_manifest_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            m = write_content_addressed_parquet(pl.DataFrame({"game_id": ["g1"], "pts": [10]}), root)
            m.update({"sport": "NHL", "table": "player_appearances", "source": "nhl_api_shifts", "season": 2025, "data_class": "RAW_EVENT", "path": str(canonical_active_path(root, "player_appearances", "NHL", "nhl_api_shifts", 2025))})
            commit_release_manifest(root, datasets=[m], notes="tamper test")
            self.assertTrue(verify_release_manifest(root)["verified"])

            # Corrupt immutable object -> verifier MUST fail!
            pathlib.Path(m["object_path"]).write_bytes(b"corrupted")
            v = verify_release_manifest(root)
            self.assertFalse(v["verified"])
            self.assertEqual(v["failures"][0]["reason"], "SHA256_MISMATCH")


if __name__ == "__main__":
    unittest.main()
