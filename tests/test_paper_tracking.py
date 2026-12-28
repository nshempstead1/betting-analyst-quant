"""Comprehensive regression tests for DEC-011 Official Model Plays, Settlement & CLV Engine.

Covers every defect and verification requirement:
1. Automatic settlement: WON / LOST / PUSH / VOID across ML (incl. OT), Spread, Total,
   Alternate lines, Player Props (Polymarket official resolution), postponements & cancellations.
2. Withdrawn selections remain permanently counted AND automatically graded on original terms.
3. Post-start durable persistence (`LATE_PERSISTENCE`, OpenAI synthetic defect) and full
   chronological ordering (`CHRONOLOGY_VIOLATION`).
4. Stale quote detection (`STALE_QUOTE`) and pre-issuance live Polymarket book refresh + edge recompute.
5. Independent pre-start CLV capture (strictly `closing_quote_utc < scheduled_start_utc`; missing CLV = None).
6. Duplicate prevention, opposite-side deduplication, consensus/disagreement tracking, and
   dashboard scoreboard reconciliation (Daily / Weekly / Monthly / All-Time).
7. Hard refusal if `POLYMARKET_LIVE_TRADING=1`.
"""

from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from betting_analyst.paper_tracking import (
    _refresh_play_quote_before_issue,
    capture_clv_and_settle,
    compute_paper_scoreboard,
    evaluate_record_integrity,
    grade_play_from_pm_market,
    grade_play_from_scores,
    record_durable_issues,
    run_paper_tracking_tick,
)


class TestPaperTrackingDEC011(unittest.TestCase):
    def test_post_start_durable_persistence_fails_pregame_validation(self) -> None:
        """Reproduces OpenAI synthetic test: pregame issue_utc + post-start durable_write_utc."""
        rec = {
            "provider": "codex",
            "model_version": "codex_nhl_informed_paper_v4.1",
            "sport": "NHL",
            "selection": "STL ML (YES)",
            "side": "YES",
            "displayed_price": 0.40,
            "probability": 0.48,
            "feature_availability_utc": "2026-12-22T20:20:00Z",
            "prediction_utc": "2026-12-22T20:25:00Z",
            "quote_utc": "2026-12-22T20:58:00Z",
            "issue_utc": "2026-12-22T20:59:00Z",          # pre-start!
            "durable_write_utc": "2026-12-22T21:00:05Z",  # AFTER 21:00 start!
            "scheduled_start_utc": "2026-12-22T21:00:00Z",
        }
        flags, qage = evaluate_record_integrity(rec)
        self.assertIn("LATE_PERSISTENCE", flags)
        self.assertNotIn("LATE_ISSUE", flags)
        self.assertEqual(qage, 60.0)

        with tempfile.TemporaryDirectory() as td:
            pdir = pathlib.Path(td)
            record_durable_issues(
                paper_dir=pdir,
                plays=[rec],
                durable_write_utc="2026-12-22T21:00:05Z",
            )
            sb = compute_paper_scoreboard(paper_dir=pdir, prod_data_dir=pdir, as_of_utc="2026-12-22T21:05:00Z")
            # Retained in total official ledger, excluded from pregame_valid_totals!
            self.assertEqual(sb["windows"]["all_time"]["totals"]["issued_plays"], 1)
            self.assertEqual(sb["windows"]["all_time"]["totals"]["late_persistence_exceptions"], 1)
            self.assertEqual(sb["windows"]["all_time"]["pregame_valid_totals"]["issued_plays"], 0)

    def test_chronology_violation_and_stale_quote_detection(self) -> None:
        stale_and_bad_order = {
            "provider": "antigravity",
            "model_version": "ncaaf_v4",
            "sport": "NCAAF",
            "selection": "TOL ML (YES)",
            "side": "YES",
            "displayed_price": 0.25,
            "probability": 0.35,
            "feature_availability_utc": "2026-12-22T20:40:00Z",
            "prediction_utc": "2026-12-22T20:30:00Z",  # prediction BEFORE feature availability -> violation!
            "quote_utc": "2026-12-22T18:01:59Z",       # > 2h stale!
            "issue_utc": "2026-12-22T20:45:52Z",
            "durable_write_utc": "2026-12-22T20:45:53Z",
            "scheduled_start_utc": "2026-12-22T22:00:00Z",
        }
        flags, qage = evaluate_record_integrity(stale_and_bad_order)
        self.assertIn("STALE_QUOTE", flags)
        self.assertIn("CHRONOLOGY_VIOLATION", flags)
        self.assertGreater(qage, 9000.0)

    def test_live_quote_refresh_recomputes_edge_and_rejects_nonqualifying(self) -> None:
        cand = {
            "provider": "claude",
            "model_version": "nhl_fundamental_v3.0",
            "sport": "NHL",
            "event_slug": "nhl-stl-tb-2026-12-22",
            "market_slug": "tsc-nhl-stl-tb-2026-12-22-5pt5",
            "side": "YES",
            "line": 5.5,
            "probability": 0.60,
            "displayed_price": 0.50,
            "quote_utc": "2026-12-22T18:00:00Z",
            "issue_utc": "2026-12-22T20:45:00Z",
        }
        # Live book moved to 0.59 ask -> after fee (~0.0168), net edge = -0.0068 < 0.02 -> rejected!
        cache_bad = {
            "tsc-nhl-stl-tb-2026-12-22-5pt5": {
                "yes_bid": 0.58,
                "yes_ask": 0.59,
                "yes_bid_size": 100.0,
                "yes_ask_size": 250.0,
                "no_bid": 0.41,
                "no_ask": 0.42,
                "no_bid_size": 250.0,
                "no_ask_size": 100.0,
                "quote_utc": "2026-12-22T20:55:00Z",
                "quote_source": "polymarket_us_public_book_live",
            }
        }
        res_bad = _refresh_play_quote_before_issue(
            cand, min_edge=0.02, existing_ids=set(), book_cache=cache_bad, refresh_live_books=True
        )
        self.assertIsNone(res_bad)

        # Live book at 0.52 ask -> after fee (~0.0173), net edge = +0.0627 >= 0.02 -> accepted with live size & quote!
        cache_good = {
            "tsc-nhl-stl-tb-2026-12-22-5pt5": {
                "yes_bid": 0.51,
                "yes_ask": 0.52,
                "yes_bid_size": 120.0,
                "yes_ask_size": 310.0,
                "no_bid": 0.48,
                "no_ask": 0.49,
                "no_bid_size": 310.0,
                "no_ask_size": 120.0,
                "quote_utc": "2026-12-22T20:55:00Z",
                "quote_source": "polymarket_us_public_book_live",
            }
        }
        res_good = _refresh_play_quote_before_issue(
            cand, min_edge=0.02, existing_ids=set(), book_cache=cache_good, refresh_live_books=True
        )
        self.assertIsNotNone(res_good)
        self.assertEqual(res_good["displayed_price"], 0.52)
        self.assertEqual(res_good["ask_size"], 310.0)
        self.assertEqual(res_good["quote_source"], "polymarket_us_public_book_live")
        self.assertGreater(res_good["edge"], 0.05)

    def test_automatic_settlement_rules_ml_spread_total_push_void_ot_and_props(self) -> None:
        # 1. ML OT win
        ml_play = {"market": "ML", "side": "NO", "home_team": "TBL", "away_team": "STL", "selection": "TBL ML (NO)"}
        self.assertEqual(grade_play_from_scores(ml_play, home_score=4, away_score=3, game_status="F/OT"), "WON")
        self.assertEqual(grade_play_from_scores(ml_play, home_score=3, away_score=4, game_status="FINAL"), "LOST")

        # 2. Spread exact PUSH vs cover vs loss
        sp_play = {"market": "SPREAD", "side": "NO", "home_team": "UCF", "away_team": "MINN", "selection": "UCF -3.0 (NO)", "line": 3.0}
        self.assertEqual(grade_play_from_scores(sp_play, home_score=27, away_score=24, game_status="FINAL"), "PUSH")
        self.assertEqual(grade_play_from_scores(sp_play, home_score=28, away_score=24, game_status="FINAL"), "WON")
        self.assertEqual(grade_play_from_scores(sp_play, home_score=26, away_score=24, game_status="FINAL"), "LOST")

        # 3. Total exact PUSH vs over vs under
        tot_play = {"market": "TOTAL", "side": "YES", "selection": "Over 150.0 (YES)", "line": 150.0}
        self.assertEqual(grade_play_from_scores(tot_play, home_score=78, away_score=72, game_status="FINAL"), "PUSH")
        self.assertEqual(grade_play_from_scores(tot_play, home_score=79, away_score=72, game_status="FINAL"), "WON")
        self.assertEqual(grade_play_from_scores(tot_play, home_score=77, away_score=72, game_status="FINAL"), "LOST")

        # 4. Postponement / Cancellation -> VOID
        self.assertEqual(grade_play_from_scores(ml_play, home_score=0, away_score=0, game_status="STATUS_POSTPONED"), "VOID")
        self.assertEqual(grade_play_from_scores(tot_play, home_score=None, away_score=None, game_status="CANCELED"), "VOID")

        # 5. Player Prop official Polymarket resolution (WON / LOST / PUSH / VOID)
        prop_play = {"market": "PROP", "side": "YES", "selection": "Jordan Love PASS_ATT >=36 (YES)"}
        self.assertEqual(grade_play_from_pm_market(prop_play, {"settled": True, "winningOutcome": "YES"}), "WON")
        self.assertEqual(grade_play_from_pm_market(prop_play, {"settled": True, "winningOutcome": "NO"}), "LOST")
        self.assertEqual(grade_play_from_pm_market(prop_play, {"settled": True, "settlementPrice": 0.5}), "PUSH")
        self.assertEqual(grade_play_from_pm_market(prop_play, {"status": "VOIDED"}), "VOID")

    def test_withdrawn_play_stays_counted_gets_clv_and_grades_on_original_terms_plus_consensus(self) -> None:
        play_codex = {
            "provider": "codex",
            "model_version": "codex_nhl_informed_paper_v4.1",
            "model_sha256": "deadbeef",
            "sport": "NHL",
            "event_id": "2026020590",
            "event_slug": "nhl-stl-tb-2026-12-22",
            "home_team": "TBL",
            "away_team": "STL",
            "market": "ML",
            "market_slug": "aec-nhl-stl-tb-2026-12-22",
            "side": "YES",
            "selection": "STL ML (YES)",
            "displayed_price": 0.40,
            "fee": 0.0167,
            "price_type": "bestAsk",
            "probability": 0.48,
            "edge": 0.0633,
            "quote_utc": "2026-12-22T20:34:00Z",
            "data_cutoff_utc": "2026-12-22T20:25:00Z",
            "issue_utc": "2026-12-22T20:35:00Z",
            "scheduled_start_utc": "2026-12-22T21:00:00Z",
        }
        play_claude_agree = dict(
            play_codex,
            provider="claude",
            model_version="nhl_fundamental_v3.0",
            probability=0.47,
        )
        play_ag_disagree = dict(
            play_codex,
            provider="antigravity",
            model_version="nhl_v8",
            market_slug="aec-nhl-bos-nyi-2026-12-22",
            home_team="NYI",
            away_team="BOS",
            side="NO",
            selection="NYI ML (NO)",
            displayed_price=0.50,
            fee=0.0174,
        )
        play_claude_opp = dict(
            play_ag_disagree,
            provider="claude",
            model_version="nhl_fundamental_v3.0",
            side="YES",
            selection="BOS ML (YES)",
            displayed_price=0.50,
        )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pdir = root / "paper"
            hdir = root / "holdout"
            (hdir / "2026-12-22").mkdir(parents=True)

            # Seed pre-start holdout quote (20:58Z < 21:00Z) AND post-start quote (21:05Z -> MUST BE IGNORED!)
            (hdir / "2026-12-22" / "polymarket_orderbooks_and_trades.jsonl").write_text(
                json.dumps({
                    "market_slug": "aec-nhl-stl-tb-2026-12-22",
                    "captured_utc": "2026-12-22T20:58:00Z",
                    "scheduled_start_utc": "2026-12-22T21:00:00Z",
                    "best_bid": 0.44,
                    "best_ask": 0.46,
                }) + "\n" + json.dumps({
                    "market_slug": "aec-nhl-stl-tb-2026-12-22",
                    "captured_utc": "2026-12-22T21:05:00Z",
                    "scheduled_start_utc": "2026-12-22T21:00:00Z",
                    "best_bid": 0.80,
                    "best_ask": 0.82,
                }) + "\n",
                encoding="utf-8",
            )

            # 1. Record 4 plays (2 agreeing on STL, 2 disagreeing on BOS vs NYI)
            r1 = record_durable_issues(
                paper_dir=pdir,
                plays=[play_codex, play_claude_agree, play_ag_disagree, play_claude_opp],
                durable_write_utc="2026-12-22T20:35:05Z",
            )
            self.assertEqual(r1["new_unique_writes"], 4)

            # 2. Replay adds ZERO duplicates
            r_dup = record_durable_issues(
                paper_dir=pdir,
                plays=[play_codex, play_claude_agree],
                durable_write_utc="2026-12-22T20:40:00Z",
            )
            self.assertEqual(r_dup["new_unique_writes"], 0)
            self.assertEqual(r_dup["duplicate_skips"], 2)

            # 3. Withdraw play_codex before start
            r_wd = record_durable_issues(
                paper_dir=pdir,
                plays=[],
                active_scope=("codex", "codex_nhl_informed_paper_v4.1", "NHL"),
                durable_write_utc="2026-12-22T20:50:00Z",
                detect_withdrawals=True,
            )
            self.assertEqual(r_wd["withdrawn_events"], 1)

            # 4. Run automatic CLV capture + settlement after games finish (mocking Polymarket resolution)
            mock_res = {
                "aec-nhl-stl-tb-2026-12-22": {"settled": True, "winningOutcome": "YES"},
                "aec-nhl-bos-nyi-2026-12-22": {"settled": True, "winningOutcome": "NO"},
            }
            with patch("betting_analyst.paper_tracking.fetch_pm_us_market_status", side_effect=lambda slug, **kw: mock_res.get(slug)), \
                 patch("betting_analyst.paper_tracking._fetch_espn_final_scores", return_value=[]):
                st = capture_clv_and_settle(
                    paper_dir=pdir,
                    holdout_root=hdir,
                    now_dt=datetime(2026, 12, 22, 23, 30, 0, tzinfo=timezone.utc),
                    enable_network=True,
                )
            self.assertEqual(st["clv_captured_new"], 2)   # Only STL market had pre-start holdout quote!
            self.assertEqual(st["settled_new"], 4)        # Including the WITHDRAWN Codex play!

            sb = compute_paper_scoreboard(paper_dir=pdir, prod_data_dir=pdir, as_of_utc="2026-12-22T23:31:00Z")
            all_t = sb["windows"]["all_time"]
            self.assertIn("monthly", sb["windows"])
            self.assertEqual(all_t["totals"]["issued_plays"], 4)
            self.assertEqual(all_t["totals"]["withdrawn_plays"], 1)
            self.assertEqual(all_t["totals"]["wins"], 3)
            self.assertEqual(all_t["totals"]["losses"], 1)
            self.assertEqual(all_t["totals"]["open_plays"], 0)
            # Pre-start mid = 0.45 vs orig 0.40 -> +5.0c CLV (NOT +41c from post-start 0.81 quote!)
            self.assertAlmostEqual(all_t["totals"]["avg_clv_cents"], 5.0, places=2)
            self.assertEqual(all_t["totals"]["clv_n"], 2)
            # Consensus vs Disagreement breakdown reconciled!
            self.assertEqual(all_t["consensus_disagreement"]["consensus_2_agents"]["wins"], 2)
            self.assertEqual(all_t["consensus_disagreement"]["disagreement_opposite_sides"]["wins"], 1)
            self.assertEqual(all_t["consensus_disagreement"]["disagreement_opposite_sides"]["losses"], 1)

    def test_prestart_quote_tape_captures_clv_and_rejects_poststart(self) -> None:
        """Verify prestart_quote_tape.jsonl records pre-start quotes and feeds CLV once game starts."""
        play = {
            "provider": "claude",
            "model_version": "ncaab_fundamental_v3.0",
            "sport": "NCAAB",
            "event_slug": "cbb-duke-unc-2026-12-22",
            "home_team": "North Carolina",
            "away_team": "Duke",
            "market": "ML",
            "market_slug": "aec-cbb-duke-unc-2026-12-22",
            "side": "YES",
            "selection": "Duke ML (YES)",
            "displayed_price": 0.55,
            "fee": 0.017,
            "price_type": "bestAsk",
            "probability": 0.63,
            "edge": 0.063,
            "quote_utc": "2026-12-22T20:34:00Z",
            "data_cutoff_utc": "2026-12-22T20:31:00Z",
            "issue_utc": "2026-12-22T20:35:00Z",
            "scheduled_start_utc": "2026-12-22T22:00:00Z",
        }
        with tempfile.TemporaryDirectory() as td:
            pdir = pathlib.Path(td) / "paper"
            hdir = pathlib.Path(td) / "empty_holdout"
            hdir.mkdir(parents=True)
            record_durable_issues(paper_dir=pdir, plays=[play], durable_write_utc="2026-12-22T20:35:02Z")

            # Tick 1 at 21:50Z (10m before start): prestart_quote_tape should record 0.59/0.61 (mid 0.60)
            pre_book = {
                "yes_bid": 0.59,
                "yes_ask": 0.61,
                "no_bid": 0.39,
                "no_ask": 0.41,
                "quote_utc": "2026-12-22T21:50:00Z",
                "quote_source": "polymarket_us_public_book_live",
            }
            with patch("betting_analyst.paper_tracking.fetch_pm_us_market_book", return_value=pre_book):
                st1 = capture_clv_and_settle(
                    paper_dir=pdir,
                    holdout_root=hdir,
                    now_dt=datetime(2026, 12, 22, 21, 30, 0, tzinfo=timezone.utc),  # 30m before start (not in 20m window)
                    enable_network=True,
                )
            self.assertEqual(st1["clv_captured_new"], 0)
            self.assertEqual(st1["current_quotes_refreshed"], 1)
            self.assertTrue((pdir / "prestart_quote_tape.jsonl").exists())

            # Inject a post-start bogus row into tape (MUST be ignored!)
            with (pdir / "prestart_quote_tape.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "market_slug": "aec-cbb-duke-unc-2026-12-22",
                    "yes_bid": 0.90,
                    "yes_ask": 0.92,
                    "quote_utc": "2026-12-22T22:05:00Z",
                    "scheduled_start_utc": "2026-12-22T22:00:00Z",
                }) + "\n")

            # Tick 2 at 22:15Z (after start): CLV must resolve from 21:50Z tape row (mid 0.60 -> +5.0c CLV)
            with patch("betting_analyst.paper_tracking.fetch_pm_us_market_status", return_value=None), \
                 patch("betting_analyst.paper_tracking._fetch_espn_final_scores", return_value=[]):
                st2 = capture_clv_and_settle(
                    paper_dir=pdir,
                    holdout_root=hdir,
                    now_dt=datetime(2026, 12, 22, 22, 15, 0, tzinfo=timezone.utc),
                    enable_network=True,
                )
            self.assertEqual(st2["clv_captured_new"], 1)
            sb = compute_paper_scoreboard(paper_dir=pdir, prod_data_dir=pdir, as_of_utc="2026-12-22T22:16:00Z")
            self.assertAlmostEqual(sb["windows"]["all_time"]["totals"]["avg_clv_cents"], 5.0, places=2)

    def test_espn_team_aliases_and_date_matching(self) -> None:
        from betting_analyst.paper_tracking import _match_espn_game, grade_play_from_scores

        # NBA GSW vs ESPN GS + rematch date guard
        espn_nba = [
            {"sport": "NBA", "espn_event_id": "1", "date": "20261223", "home_abbr": "GS", "away_abbr": "DAL", "home_score": 110, "away_score": 100, "status": "FINAL"},
            {"sport": "NBA", "espn_event_id": "2", "date": "20261225", "home_abbr": "GS", "away_abbr": "DEN", "home_score": 120, "away_score": 115, "status": "FINAL"},
            {"sport": "NBA", "espn_event_id": "3", "date": "20261225", "home_abbr": "NY", "away_abbr": "SA", "home_score": 105, "away_score": 102, "status": "FINAL"},
            {"sport": "NBA", "espn_event_id": "4", "date": "20261224", "home_abbr": "WSH", "away_abbr": "CLE", "home_score": 98, "away_score": 112, "status": "FINAL"},
        ]
        g1 = _match_espn_game({"sport": "NBA", "home_team": "GSW", "away_team": "DEN", "scheduled_start_utc": "2026-12-26T03:00:00Z"}, espn_nba)
        self.assertIsNotNone(g1)
        self.assertEqual(g1["espn_event_id"], "2")

        g2 = _match_espn_game({"sport": "NBA", "home_team": "NYK", "away_team": "SAS", "scheduled_start_utc": "2026-12-25T17:00:00Z"}, espn_nba)
        self.assertIsNotNone(g2)
        self.assertEqual(g2["espn_event_id"], "3")

        g3 = _match_espn_game({"sport": "NBA", "home_team": "WAS", "away_team": "CLE", "scheduled_start_utc": "2026-12-24T23:00:00Z"}, espn_nba)
        self.assertIsNotNone(g3)
        self.assertEqual(g3["espn_event_id"], "4")

        # NHL SJS/LAK/TBL -> ESPN SJ/LA/TB
        espn_nhl = [
            {"sport": "NHL", "espn_event_id": "10", "date": "20261223", "home_abbr": "SEA", "away_abbr": "SJ", "home_score": 4, "away_score": 2, "status": "FINAL"},
            {"sport": "NHL", "espn_event_id": "11", "date": "20261223", "home_abbr": "TB", "away_abbr": "STL", "home_score": 3, "away_score": 1, "status": "FINAL"},
        ]
        self.assertEqual(_match_espn_game({"sport": "NHL", "home_team": "SEA", "away_team": "SJS", "scheduled_start_utc": "2026-12-24T03:00:00Z"}, espn_nhl)["espn_event_id"], "10")
        self.assertEqual(_match_espn_game({"sport": "NHL", "home_team": "TBL", "away_team": "STL", "scheduled_start_utc": "2026-12-24T00:00:00Z"}, espn_nhl)["espn_event_id"], "11")

        # NFL LA <-> LAR + ML score grading
        espn_nfl = [
            {"sport": "NFL", "espn_event_id": "20", "date": "20261225", "home_abbr": "SEA", "away_abbr": "LAR", "home_score": 17, "away_score": 24, "status": "FINAL"},
        ]
        nfl_play = {"sport": "NFL", "home_team": "SEA", "away_team": "LA", "matchup": "LA @ SEA", "scheduled_start_utc": "2026-12-26T01:15:00Z", "market": "ML", "selection": "LA ML (YES)", "side": "YES"}
        gn = _match_espn_game(nfl_play, espn_nfl)
        self.assertIsNotNone(gn)
        self.assertEqual(gn["espn_event_id"], "20")
        self.assertEqual(grade_play_from_scores(nfl_play, home_score=17, away_score=24, game_status="FINAL"), "WON")

        # College St. -> State and UL @ JVST
        espn_cbb = [
            {"sport": "NCAAB", "espn_event_id": "30", "date": "20261223", "home_abbr": "UNM", "home_short": "New Mexico", "away_abbr": "BOIS", "away_short": "Boise State", "home_score": 70, "away_score": 75, "status": "FINAL"},
        ]
        self.assertEqual(_match_espn_game({"sport": "NCAAB", "matchup": "Boise St. @ New Mexico", "scheduled_start_utc": "2026-12-23T20:30:00Z"}, espn_cbb)["espn_event_id"], "30")
        espn_cfb = [
            {"sport": "NCAAF", "espn_event_id": "31", "date": "20261223", "home_abbr": "JXST", "away_abbr": "ULL", "home_score": 21, "away_score": 28, "status": "FINAL"},
        ]
        self.assertEqual(_match_espn_game({"sport": "NCAAF", "matchup": "UL @ JVST", "scheduled_start_utc": "2026-12-23T19:00:00Z"}, espn_cfb)["espn_event_id"], "31")

    def test_nfl_props_espn_boxscore_grading(self) -> None:
        from betting_analyst.paper_tracking import _parse_espn_nfl_boxscore_players, grade_nfl_prop_from_boxscore

        summary = {
            "boxscore": {
                "players": [
                    {
                        "team": {"abbreviation": "HOU"},
                        "statistics": [
                            {"name": "passing", "labels": ["C/ATT", "YDS", "TD", "INT"], "athletes": [{"athlete": {"displayName": "C.J. Stroud"}, "stats": ["16/28", "114", "2", "0"]}]},
                            {"name": "receiving", "labels": ["REC", "YDS", "TD"], "athletes": [{"athlete": {"displayName": "Marvin Harrison Jr."}, "stats": ["6", "66", "1"]}]},
                        ],
                    },
                    {
                        "team": {"abbreviation": "PHI"},
                        "statistics": [
                            {"name": "rushing", "labels": ["CAR", "YDS", "TD"], "athletes": [{"athlete": {"displayName": "Tank Bigsby"}, "stats": ["12", "69", "1"]}]},
                        ],
                    },
                ]
            }
        }
        box = _parse_espn_nfl_boxscore_players(summary)
        # Marvin Harrison Jr. ANYTIME_TD >= 1 (YES) -> WON (actual 1.0)
        r1, v1 = grade_nfl_prop_from_boxscore({"market": "ANYTIME_TD", "selection": "Marvin Harrison Jr. ANYTIME_TD >=1 (YES)", "side": "YES", "line": 1.0}, box)
        self.assertEqual((r1, v1), ("WON", 1.0))
        # C.J. Stroud PASS_YDS >= 275 (YES) -> LOST (actual 114.0)
        r2, v2 = grade_nfl_prop_from_boxscore({"market": "PASS_YDS", "selection": "C.J. Stroud PASS_YDS >=275 (YES)", "side": "YES", "line": 275.0}, box)
        self.assertEqual((r2, v2), ("LOST", 114.0))
        # C.J. Stroud PASS_ATT < 36 (NO) -> WON (actual 28.0)
        r3, v3 = grade_nfl_prop_from_boxscore({"market": "PASS_ATT", "selection": "C.J. Stroud PASS_ATT <36 (NO)", "side": "NO", "line": 36.0}, box)
        self.assertEqual((r3, v3), ("WON", 28.0))
        # Tank Bigsby RUSH_YDS < 30 (NO) -> LOST (actual 69.0)
        r4, v4 = grade_nfl_prop_from_boxscore({"market": "RUSH_YDS", "selection": "Tank Bigsby RUSH_YDS <30 (NO)", "side": "NO", "line": 30.0}, box)
        self.assertEqual((r4, v4), ("LOST", 69.0))
        # Inactive Tank Dell REC >= 4 (YES) -> LOST under Polymarket binary boxscore settlement (actual 0.0)
        r5, v5 = grade_nfl_prop_from_boxscore({"market": "REC", "selection": "Tank Dell REC >=4 (YES)", "side": "YES", "line": 4.0}, box)
        self.assertEqual((r5, v5), ("LOST", 0.0))
        # Empty boxscore guard -> must NOT grade as 0.0!
        self.assertEqual(grade_nfl_prop_from_boxscore({"market": "REC", "selection": "Tank Dell REC >=4 (YES)", "side": "YES", "line": 4.0}, {}), (None, None))
        # Postponed game -> VOID
        self.assertEqual(grade_nfl_prop_from_boxscore({"market": "REC", "selection": "Tank Dell REC >=4 (YES)", "side": "YES", "line": 4.0}, box, game_status="POSTPONED"), ("VOID", None))

    def test_refuses_live_trading_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = pathlib.Path(td)
            with patch.dict(os.environ, {"POLYMARKET_LIVE_TRADING": "1"}):
                with self.assertRaises(RuntimeError):
                    run_paper_tracking_tick(paper_dir=pdir, prod_data_dir=pdir, invoke_codex_tick=False)

    def test_antigravity_v7_sharp_power_collection_rules(self) -> None:
        from betting_analyst.paper_tracking import (
            _collect_antigravity_v7_sharp_power,
            _v7_nhl_total_prob_from_pinnacle,
            classify_qualification_tier,
        )

        self.assertEqual(classify_qualification_tier("antigravity", "ag_v7_sharp_power"), "PROSPECTIVE_EXPERIMENTAL")
        # NHL discrete 2025 push mass: Pinnacle 6.0 at 50/50 -> P(Over 5.5) = 0.1313 + 0.5*(1-0.1313) = 0.56565
        p_o55 = _v7_nhl_total_prob_from_pinnacle({6.0: {"over_prob": 0.50}}, 5.5)
        self.assertIsNotNone(p_o55)
        self.assertAlmostEqual(p_o55, 0.56565, places=4)

        with tempfile.TemporaryDirectory() as td:
            prod = pathlib.Path(td)
            cdir = prod / "cache"
            cdir.mkdir(parents=True)
            now_str = "2026-12-28T16:00:00Z"
            start_str = "2026-12-28T23:00:00Z"

            # Fresh NHL Pinnacle cache with ML (-150/+135), Spread (home -1.5, home -2.5), and Total 6.0 (Over -120/Under +105)
            nhl_pin = {
                "sport": "NHL",
                "fetched_utc": "2026-12-28T15:55:00Z",
                "matchups": [
                    {
                        "id": 9001,
                        "type": "matchup",
                        "parentId": None,
                        "isLive": False,
                        "startTime": start_str,
                        "participants": [
                            {"alignment": "home", "name": "Carolina Hurricanes"},
                            {"alignment": "away", "name": "Tampa Bay Lightning"},
                        ],
                    }
                ],
                "markets": [
                    {"matchupId": 9001, "period": 0, "status": "open", "type": "moneyline", "isAlternate": False, "prices": [{"designation": "home", "price": -150}, {"designation": "away", "price": 135}]},
                    {"matchupId": 9001, "period": 0, "status": "open", "type": "spread", "isAlternate": False, "prices": [{"designation": "home", "points": -1.5, "price": 120}, {"designation": "away", "points": 1.5, "price": -135}]},
                    {"matchupId": 9001, "period": 0, "status": "open", "type": "spread", "isAlternate": True, "prices": [{"designation": "home", "points": -2.5, "price": 220}, {"designation": "away", "points": 2.5, "price": -260}]},
                    {"matchupId": 9001, "period": 0, "status": "open", "type": "total", "isAlternate": False, "prices": [{"designation": "over", "points": 6.0, "price": -120}, {"designation": "under", "points": 6.0, "price": 105}]},
                ],
            }
            (cdir / "pinnacle_direct_nhl.json").write_text(json.dumps(nhl_pin), encoding="utf-8")

            # Stale NBA Pinnacle cache (> 30 min old) must be skipped cleanly
            nba_pin = {
                "sport": "NBA",
                "fetched_utc": "2026-12-28T14:00:00Z",
                "matchups": [],
                "markets": [],
            }
            (cdir / "pinnacle_direct_nba.json").write_text(json.dumps(nba_pin), encoding="utf-8")

            arena_items = [
                # ML: Pinnacle home ~0.585 -> NO (CAR) fair ~0.585 vs ask 0.50 -> ~+6.8c net edge (QUALIFIES!)
                {
                    "sport": "NHL", "event_slug": "nhl-tbl-car-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "aec-nhl-tbl-car-2026-12-28", "market_type": "ML",
                    "line": None, "matchup": "TBL @ CAR", "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                },
                # Two alt spreads on SAME game: both qualify, ONLY 1 highest-edge play must be issued (anti-stacking!)
                # Spread 1: away +1.5 (home -1.5 fair ~0.443 -> YES away +1.5 fair ~0.557 vs ask 0.48 -> +6c net edge)
                {
                    "sport": "NHL", "event_slug": "nhl-tbl-car-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "asc-nhl-tbl-car-pos-1pt5", "market_type": "SPREAD",
                    "line": 1.5, "matchup": "TBL @ CAR", "side": "YES", "price_paid": 0.48, "maker_bid_price": 0.47,
                    "live_quote_utc": now_str,
                },
                # Spread 2: away +2.5 (home -2.5 fair ~0.295 -> YES away +2.5 fair ~0.705 vs ask 0.65 -> +3.9c net edge)
                {
                    "sport": "NHL", "event_slug": "nhl-tbl-car-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "asc-nhl-tbl-car-pos-2pt5", "market_type": "SPREAD",
                    "line": 2.5, "matchup": "TBL @ CAR", "side": "YES", "price_paid": 0.65, "maker_bid_price": 0.64,
                    "live_quote_utc": now_str,
                },
                # Total 5.5 via NHL discrete push mass from Pinnacle 6.0 (Over 6.0 ~0.529 -> Over 5.5 ~0.591 vs ask 0.52 -> +5.3c net edge)
                {
                    "sport": "NHL", "event_slug": "nhl-tbl-car-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "atc-nhl-tbl-car-5pt5", "market_type": "TOTAL",
                    "line": 5.5, "matchup": "TBL @ CAR", "side": "YES", "price_paid": 0.52, "maker_bid_price": 0.51,
                    "live_quote_utc": now_str,
                },
                # Longshot trap (< 20c ask) on another game/slug -> MUST BE REJECTED!
                {
                    "sport": "NHL", "event_slug": "nhl-tbl-car-2026-12-28-ls", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "aec-nhl-tbl-car-ls", "market_type": "ML",
                    "line": None, "matchup": "TBL @ CAR", "side": "YES", "price_paid": 0.15, "maker_bid_price": 0.14,
                    "live_quote_utc": now_str,
                },
                # Stale NBA item
                {
                    "sport": "NBA", "event_slug": "nba-gsw-phx-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "aec-nba-gsw-phx", "market_type": "ML",
                    "line": None, "matchup": "GSW @ PHX", "side": "YES", "price_paid": 0.45, "maker_bid_price": 0.44,
                    "live_quote_utc": now_str,
                },
            ]

            plays, fcs, meta = _collect_antigravity_v7_sharp_power(
                prod_data_dir=prod,
                arena_items=arena_items,
                gen_utc=now_str,
                now_str=now_str,
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            # Stale NBA cache rejected
            self.assertTrue(any(x.startswith("NBA:") for x in meta["v7_stale_sports_skipped"]))
            # Forecasts recorded for upcoming games
            self.assertGreaterEqual(len(fcs), 1)
            self.assertEqual(fcs[0]["model_version"], "ag_v7_sharp_power")
            # Longshot (<20c) excluded; only 1 spread (not 2!) on same event; ML + SPREAD + TOTAL = 3 plays!
            slugs = {p["market_slug"] for p in plays}
            self.assertIn("aec-nhl-tbl-car-2026-12-28", slugs)
            self.assertIn("asc-nhl-tbl-car-pos-1pt5", slugs)
            self.assertNotIn("asc-nhl-tbl-car-pos-2pt5", slugs)  # Anti-alt-line-stacking enforced!
            self.assertIn("atc-nhl-tbl-car-5pt5", slugs)
            self.assertNotIn("aec-nhl-tbl-car-ls", slugs)  # <20c longshot rejected!
            self.assertEqual(len(plays), 3)
            for p in plays:
                self.assertEqual(p["qualification_tier"], "PROSPECTIVE_EXPERIMENTAL")
                self.assertTrue(0.20 <= p["best_ask"] <= 0.80)
                self.assertGreaterEqual(p["edge"], 0.015)

    def test_antigravity_v8_ncaab_collection_and_retired_models_excluded(self) -> None:
        from betting_analyst.paper_tracking import (
            _collect_antigravity_v8_ncaab,
            _v8_recommended_units,
            classify_qualification_tier,
        )

        # Winning models are PROSPECTIVE_EXPERIMENTAL; retired losing models are LEGACY_PRESERVED
        self.assertEqual(classify_qualification_tier("antigravity", "ag_v8_ncaab"), "PROSPECTIVE_EXPERIMENTAL")
        self.assertEqual(classify_qualification_tier("antigravity", "ag_v7_sharp_power"), "PROSPECTIVE_EXPERIMENTAL")
        self.assertEqual(classify_qualification_tier("antigravity", "ag_v6_fundamental_v6.0"), "LEGACY_PRESERVED")
        self.assertEqual(classify_qualification_tier("claude", "ncaab_roster_v3.2"), "LEGACY_PRESERVED")

        # Edge-scaled unit tiers: 1u (5-7%), 2u (7-10%), 3u (10%+)
        self.assertEqual(_v8_recommended_units(0.055), 1.0)
        self.assertEqual(_v8_recommended_units(0.082), 2.0)
        self.assertEqual(_v8_recommended_units(0.115), 3.0)

        with tempfile.TemporaryDirectory() as td:
            prod = pathlib.Path(td)
            cdir = prod / "cache"
            cdir.mkdir(parents=True)
            now_str = "2026-12-28T16:00:00Z"
            start_str = "2026-12-29T01:00:00Z"

            # Fresh V8 prediction cache: Home (Duke) favored by +12.0 pts, ML 0.85, sigma 11.5
            (cdir / "ag_v8_ncaab_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "ag_v8_ncaab",
                        "model_sha256": "deadbeef1234",
                        "generated_utc": "2026-12-28T13:15:00Z",
                        "config": {"kenpom_snapshot_date": "2026-12-27", "data_cutoff_date": "2026-12-27"},
                        "games": [
                            {
                                "game_id": "401900001",
                                "game_date": "2026-12-28",
                                "scheduled_start_utc": start_str,
                                "home_team": "Duke Blue Devils",
                                "away_team": "Cornell Big Red",
                                "home_location": "Duke",
                                "away_location": "Cornell",
                                "has_kenpom": True,
                                "v8_margin": 12.0,
                                "v8_ml_prob": 0.85,
                                "v8_sigma_m": 11.5,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            arena_items = [
                # Spread #1: away +4.5 -> home_spread = -4.5. V8_Shrink50: 0.5*(12 - 4.5)/11.5 = +0.326 -> P(NO/Home) ~ 0.628
                # NO ask = 0.50, fee = 0.02 -> net edge ~ +0.108 (>= 10% -> 3u!)
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "asc-cbb-cornel-duke-pos-4pt5", "market_type": "SPREAD",
                    "line": 4.5, "matchup": "Cornell @ Duke", "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                },
                # Alt Spread #2 on SAME game -> lower edge, MUST BE DROPPED by anti-alt-line-stacking!
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "asc-cbb-cornel-duke-pos-6pt5", "market_type": "SPREAD",
                    "line": 6.5, "matchup": "Cornell @ Duke", "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                },
                # TOTAL market -> MUST BE EXCLUDED (Totals excluded from V8!)
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "atc-cbb-cornel-duke-145pt5", "market_type": "TOTAL",
                    "line": 145.5, "matchup": "Cornell @ Duke", "side": "YES", "price_paid": 0.45, "maker_bid_price": 0.44,
                    "live_quote_utc": now_str,
                },
                # ML market: market mid ~0.60, V8 ML 0.85 -> Shrink50 logit ~0.745, NO ask = 0.60, fee = 0.02 -> net edge ~ +0.125 (3u!)
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "aec-cbb-cornel-duke-2026-12-28", "market_type": "ML",
                    "line": None, "matchup": "Cornell @ Duke", "side": "NO", "price_paid": 0.60, "maker_bid_price": 0.59,
                    "live_quote_utc": now_str,
                },
            ]

            plays, fcs, meta = _collect_antigravity_v8_ncaab(
                prod_data_dir=prod,
                arena_items=arena_items,
                gen_utc=now_str,
                now_str=now_str,
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertEqual(meta["v8_cache_status"], "ok")
            self.assertEqual(len(fcs), 1)
            self.assertEqual(fcs[0]["model_version"], "ag_v8_ncaab")
            slugs = {p["market_slug"] for p in plays}
            self.assertEqual(slugs, {"asc-cbb-cornel-duke-pos-4pt5", "aec-cbb-cornel-duke-2026-12-28"})
            for p in plays:
                self.assertEqual(p["qualification_tier"], "PROSPECTIVE_EXPERIMENTAL")
                self.assertGreaterEqual(p["edge"], 0.05)
                self.assertIn(p["recommended_units"], (1.0, 2.0, 3.0))

            # Stale cache (> 40h old) must be rejected cleanly
            stale_plays, stale_fcs, stale_meta = _collect_antigravity_v8_ncaab(
                prod_data_dir=prod,
                arena_items=arena_items,
                gen_utc=now_str,
                now_str="2026-12-30T16:00:00Z",
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertEqual(len(stale_plays), 0)
            self.assertEqual(len(stale_fcs), 0)
            self.assertTrue(stale_meta["v8_cache_status"].startswith("stale_cache:"))


if __name__ == "__main__":
    unittest.main()
