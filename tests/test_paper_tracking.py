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

        self.assertEqual(classify_qualification_tier("antigravity", "nfl_6yr"), "PROSPECTIVE_EXPERIMENTAL")
        self.assertEqual(classify_qualification_tier("antigravity", "ncaaf_6yr"), "PROSPECTIVE_EXPERIMENTAL")
        # NHL discrete 2025 push mass helper remains intact for reference
        p_o55 = _v7_nhl_total_prob_from_pinnacle({6.0: {"over_prob": 0.50}}, 5.5)
        self.assertIsNotNone(p_o55)
        self.assertAlmostEqual(p_o55, 0.56565, places=4)

        with tempfile.TemporaryDirectory() as td:
            prod = pathlib.Path(td)
            cdir = prod / "cache"
            cdir.mkdir(parents=True)
            now_str = "2026-12-28T16:00:00Z"
            start_str = "2026-12-28T20:00:00Z"

            # Fresh NFL Pinnacle cache with ML (-150/+135), Spread (home -3.5, home -6.5), and Total 45.5 (Over -120/Under +105)
            nfl_pin = {
                "sport": "NFL",
                "fetched_utc": "2026-12-28T15:55:00Z",
                "matchups": [
                    {
                        "id": 9001,
                        "type": "matchup",
                        "parentId": None,
                        "isLive": False,
                        "startTime": start_str,
                        "participants": [
                            {"alignment": "home", "name": "Buffalo Bills"},
                            {"alignment": "away", "name": "Miami Dolphins"},
                        ],
                    }
                ],
                "markets": [
                    {"matchupId": 9001, "period": 0, "status": "open", "type": "moneyline", "isAlternate": False, "prices": [{"designation": "home", "price": -150}, {"designation": "away", "price": 135}]},
                    {"matchupId": 9001, "period": 0, "status": "open", "type": "spread", "isAlternate": False, "prices": [{"designation": "home", "points": -3.5, "price": 120}, {"designation": "away", "points": 3.5, "price": -135}]},
                    {"matchupId": 9001, "period": 0, "status": "open", "type": "spread", "isAlternate": True, "prices": [{"designation": "home", "points": -6.5, "price": 220}, {"designation": "away", "points": 6.5, "price": -260}]},
                    {"matchupId": 9001, "period": 0, "status": "open", "type": "total", "isAlternate": False, "prices": [{"designation": "over", "points": 45.5, "price": -140}, {"designation": "under", "points": 45.5, "price": 125}]},
                ],
            }
            (cdir / "pinnacle_direct_nfl.json").write_text(json.dumps(nfl_pin), encoding="utf-8")

            # Stale NCAAF Pinnacle cache (> 30 min old) must be skipped cleanly
            ncaaf_pin = {
                "sport": "NCAAF",
                "fetched_utc": "2026-12-28T14:00:00Z",
                "matchups": [],
                "markets": [],
            }
            (cdir / "pinnacle_direct_ncaaf.json").write_text(json.dumps(ncaaf_pin), encoding="utf-8")

            arena_items = [
                {
                    "sport": "NFL", "event_slug": "nfl-mia-buf-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "aec-nfl-mia-buf-2026-12-28", "market_type": "ML",
                    "line": None, "matchup": "MIA @ BUF", "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NFL", "event_slug": "nfl-mia-buf-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "asc-nfl-mia-buf-pos-3pt5", "market_type": "SPREAD",
                    "line": 3.5, "matchup": "MIA @ BUF", "side": "YES", "price_paid": 0.48, "maker_bid_price": 0.47,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NFL", "event_slug": "nfl-mia-buf-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "asc-nfl-mia-buf-pos-6pt5", "market_type": "SPREAD",
                    "line": 6.5, "matchup": "MIA @ BUF", "side": "YES", "price_paid": 0.65, "maker_bid_price": 0.64,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NFL", "event_slug": "nfl-mia-buf-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "atc-nfl-mia-buf-45pt5", "market_type": "TOTAL",
                    "line": 45.5, "matchup": "MIA @ BUF", "side": "YES", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NFL", "event_slug": "nfl-mia-buf-2026-12-28-ls", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "aec-nfl-mia-buf-ls", "market_type": "ML",
                    "line": None, "matchup": "MIA @ BUF", "side": "YES", "price_paid": 0.15, "maker_bid_price": 0.14,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NCAAF", "event_slug": "cfb-duke-arz-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "aec-cfb-duke-arz", "market_type": "ML",
                    "line": None, "matchup": "DUKE @ ARIZ", "side": "YES", "price_paid": 0.45, "maker_bid_price": 0.44,
                    "live_quote_utc": now_str,
                },
            ]

            # 4h before kickoff (>90m): NFL forecasts recorded, plays deferred until post-inactives (<=90m)
            early_plays, early_fcs, early_meta = _collect_antigravity_v7_sharp_power(
                prod_data_dir=prod,
                arena_items=arena_items,
                gen_utc=now_str,
                now_str=now_str,
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertEqual(len(early_plays), 0)
            self.assertGreaterEqual(len(early_fcs), 1)
            self.assertGreaterEqual(early_meta["v7_window_deferred"], 3)

            # 1h before kickoff (<=90m): NFL plays issue normally (refresh pinnacle timestamp to 5m ago)
            late_now = "2026-12-28T19:00:00Z"
            nfl_pin["fetched_utc"] = "2026-12-28T18:55:00Z"
            (cdir / "pinnacle_direct_nfl.json").write_text(json.dumps(nfl_pin), encoding="utf-8")
            for it in arena_items:
                it["live_quote_utc"] = late_now
            plays, fcs, meta = _collect_antigravity_v7_sharp_power(
                prod_data_dir=prod,
                arena_items=arena_items,
                gen_utc=late_now,
                now_str=late_now,
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertTrue(any(x.startswith("NCAAF:") for x in meta["v7_stale_sports_skipped"]))
            self.assertGreaterEqual(len(fcs), 1)
            self.assertEqual(fcs[0]["model_version"], "nfl_6yr")
            slugs = {p["market_slug"] for p in plays}
            self.assertIn("aec-nfl-mia-buf-2026-12-28", slugs)
            self.assertIn("asc-nfl-mia-buf-pos-3pt5", slugs)
            self.assertNotIn("asc-nfl-mia-buf-pos-6pt5", slugs)  # Anti-alt-line-stacking enforced!
            self.assertIn("atc-nfl-mia-buf-45pt5", slugs)
            self.assertNotIn("aec-nfl-mia-buf-ls", slugs)  # <20c longshot rejected!
            self.assertEqual(len(plays), 3)
            for p in plays:
                self.assertEqual(p["model_version"], "nfl_6yr")
                self.assertEqual(p["qualification_tier"], "PROSPECTIVE_EXPERIMENTAL")
                self.assertTrue(0.20 <= p["best_ask"] <= 0.80)
                self.assertGreaterEqual(p["edge"], 0.015)

    def test_antigravity_v8_ncaab_collection_and_retired_models_excluded(self) -> None:
        from betting_analyst.paper_tracking import (
            _collect_antigravity_v8_ncaab,
            _v8_recommended_units,
            classify_qualification_tier,
        )

        # Strictly 5 clean 6-year models are PROSPECTIVE_EXPERIMENTAL; old names are LEGACY_PRESERVED
        for mv in ("ncaab_6yr", "nba_6yr", "nhl_6yr", "nfl_6yr", "ncaaf_6yr"):
            self.assertEqual(classify_qualification_tier("antigravity", mv), "PROSPECTIVE_EXPERIMENTAL")
        for old_mv in ("ncaab_v10", "nba_v12", "nhl_v11", "nfl_v7", "ncaaf_v7", "ncaab_v9", "ncaab_v8", "nba_v11", "nba_v10", "nhl_v10", "nba_v9", "nhl_v9", "nba_v8", "nhl_v8", "nba_v7", "nhl_v7", "ag_v8_ncaab", "ag_v7_sharp_power", "ag_v6_fundamental_v6.0", "ncaab_roster_v3.2"):
            self.assertEqual(classify_qualification_tier("antigravity", old_mv), "LEGACY_PRESERVED")

        # Edge-scaled unit tiers: 1u (5-7%), 2u (7-10%), 3u (10%+)
        self.assertEqual(_v8_recommended_units(0.055), 1.0)
        self.assertEqual(_v8_recommended_units(0.082), 2.0)
        self.assertEqual(_v8_recommended_units(0.115), 3.0)

        with tempfile.TemporaryDirectory() as td:
            prod = pathlib.Path(td)
            cdir = prod / "cache"
            cdir.mkdir(parents=True)
            now_str = "2026-12-28T21:00:00Z"
            start_str = "2026-12-29T01:00:00Z"

            # Fresh V10 prediction cache: Home (Duke) favored by +12.0 pts, ML 0.85, heteroskedastic sigma 11.5
            (cdir / "ag_v8_ncaab_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "ncaab_6yr",
                        "model_sha256": "deadbeef1234",
                        "generated_utc": "2026-12-28T13:15:00Z",
                        "config": {"kenpom_snapshot_date": "2026-12-28", "data_cutoff_date": "2026-12-27"},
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
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "asc-cbb-cornel-duke-pos-4pt5", "market_type": "SPREAD",
                    "line": 4.5, "matchup": "Cornell @ Duke", "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "asc-cbb-cornel-duke-pos-6pt5", "market_type": "SPREAD",
                    "line": 6.5, "matchup": "Cornell @ Duke", "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "asc-cbb-cornel-duke-pos-21pt5", "market_type": "SPREAD",
                    "line": 21.5, "matchup": "Cornell @ Duke", "side": "YES", "price_paid": 0.45, "maker_bid_price": 0.44,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "atc-cbb-cornel-duke-145pt5", "market_type": "TOTAL",
                    "line": 145.5, "matchup": "Cornell @ Duke", "side": "YES", "price_paid": 0.45, "maker_bid_price": 0.44,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-28", "event_date": "2026-12-28",
                    "start_time": start_str, "market_slug": "aec-cbb-cornel-duke-2026-12-28", "market_type": "ML",
                    "line": None, "matchup": "Cornell @ Duke", "side": "NO", "price_paid": 0.60, "maker_bid_price": 0.59,
                    "live_quote_utc": now_str,
                },
            ]

            # >6h out (9h before tip): forecasts & opening quotes recorded, plays deferred
            early_plays, early_fcs, early_meta = _collect_antigravity_v8_ncaab(
                prod_data_dir=prod,
                arena_items=arena_items,
                gen_utc="2026-12-28T16:00:00Z",
                now_str="2026-12-28T16:00:00Z",
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertEqual(len(early_plays), 0)
            self.assertEqual(len(early_fcs), 1)
            self.assertGreaterEqual(early_meta["v8_window_deferred"], 2)

            # Inside <=6h (4h before tip): qualifying plays issue normally; blowout |line|=21.5 rejected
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
            self.assertEqual(fcs[0]["model_version"], "ncaab_6yr")
            slugs = {p["market_slug"] for p in plays}
            self.assertEqual(slugs, {"asc-cbb-cornel-duke-pos-4pt5", "aec-cbb-cornel-duke-2026-12-28"})
            self.assertNotIn("asc-cbb-cornel-duke-pos-21pt5", slugs)
            for p in plays:
                self.assertEqual(p["model_version"], "ncaab_6yr")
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

    def test_antigravity_v8_nba_and_nhl_collection_rules(self) -> None:
        from betting_analyst.paper_tracking import (
            _collect_antigravity_v8_nba,
            _collect_antigravity_v8_nhl,
        )

        with tempfile.TemporaryDirectory() as td:
            prod = pathlib.Path(td)
            cdir = prod / "cache"
            cdir.mkdir(parents=True)
            now_str = "2026-12-28T21:00:00Z"
            start_str = "2026-12-29T01:00:00Z"

            (cdir / "nba_v8_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "nba_v8",
                        "model_sha256": "nba8sha",
                        "generated_utc": "2026-12-28T16:00:00Z",
                        "config": {"data_cutoff_date": "2026-12-27"},
                        "games": [
                            {
                                "game_id": "401900001",
                                "game_date": "2026-12-28",
                                "scheduled_start_utc": start_str,
                                "home_team": "Boston Celtics",
                                "away_team": "Cleveland Cavaliers",
                                "v8_margin": 11.0,
                                "v8_ml_prob": 0.84,
                                "v8_sigma_m": 12.2,
                                "v12_reg_total": 238.0,
                                "v12_exp_total": 239.4,
                                "v12_p_ot": 0.055,
                                "v12_ot_add": 25.3,
                                "v12_sig_reg": 17.55,
                                "v12_sig_ot": 21.26,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (cdir / "nhl_v8_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "nhl_v8",
                        "model_sha256": "nhl8sha",
                        "generated_utc": "2026-12-28T16:00:00Z",
                        "config": {"data_cutoff_date": "2026-12-27"},
                        "games": [
                            {
                                "game_id": "2026020600",
                                "game_date": "2026-12-28",
                                "scheduled_start_utc": start_str,
                                "home_code": "CAR",
                                "away_code": "TBL",
                                "home_team": "Carolina Hurricanes",
                                "away_team": "Tampa Bay Lightning",
                                "v8_ml_prob": 0.68,
                                "v8_pl_h_m15": 0.50,
                                "v8_pl_h_p15": 0.85,
                                "v8_margin": 1.1,
                                "v8_sigma_m": 2.4,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            early_arena_items = [
                # Early >6h quotes (0.54/0.53 ML NO, 0.48/0.47 Spread NO) -> move +0.02 in BOS favor by 21:00Z!
                {"sport": "NBA", "event_slug": "nba-cle-bos-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "aec-nba-cle-bos-2026-12-28", "market_type": "ML", "line": None, "matchup": "CLE @ BOS",
                 "side": "NO", "price_paid": 0.54, "maker_bid_price": 0.53, "live_quote_utc": "2026-12-28T16:00:00Z"},
                {"sport": "NBA", "event_slug": "nba-cle-bos-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "asc-nba-cle-bos-pos-3pt5", "market_type": "SPREAD", "line": 3.5, "matchup": "CLE @ BOS",
                 "side": "NO", "price_paid": 0.48, "maker_bid_price": 0.47, "live_quote_utc": "2026-12-28T16:00:00Z"},
                {"sport": "NBA", "event_slug": "nba-cle-bos-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "atc-nba-cle-bos-225pt5", "market_type": "TOTAL", "line": 225.5, "matchup": "CLE @ BOS",
                 "side": "YES", "price_paid": 0.48, "maker_bid_price": 0.47, "live_quote_utc": "2026-12-28T16:00:00Z"},
                # NHL ML (qualifies inside <=6h) + Puckline & Total (excluded)
                {"sport": "NHL", "event_slug": "nhl-tb-car-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "aec-nhl-tb-car-2026-12-28", "market_type": "ML", "line": None, "matchup": "TB @ CAR",
                 "side": "NO", "price_paid": 0.54, "maker_bid_price": 0.53, "live_quote_utc": "2026-12-28T16:00:00Z"},
                {"sport": "NHL", "event_slug": "nhl-tb-car-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "asc-nhl-tb-car-pos-1pt5", "market_type": "SPREAD", "line": 1.5, "matchup": "TB @ CAR",
                 "side": "NO", "price_paid": 0.40, "maker_bid_price": 0.39, "live_quote_utc": "2026-12-28T16:00:00Z"},
                {"sport": "NHL", "event_slug": "nhl-tb-car-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "atc-nhl-tb-car-6pt5", "market_type": "TOTAL", "line": 6.5, "matchup": "TB @ CAR",
                 "side": "YES", "price_paid": 0.45, "maker_bid_price": 0.44, "live_quote_utc": "2026-12-28T16:00:00Z"},
            ]

            arena_items = [
                # NBA ML + Spread (with +2c confirming steam!) + Total (all 3 qualify under nba_v12 inside <=6h!)
                {"sport": "NBA", "event_slug": "nba-cle-bos-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "aec-nba-cle-bos-2026-12-28", "market_type": "ML", "line": None, "matchup": "CLE @ BOS",
                 "side": "NO", "price_paid": 0.56, "maker_bid_price": 0.55, "live_quote_utc": now_str},
                {"sport": "NBA", "event_slug": "nba-cle-bos-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "asc-nba-cle-bos-pos-3pt5", "market_type": "SPREAD", "line": 3.5, "matchup": "CLE @ BOS",
                 "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49, "live_quote_utc": now_str},
                {"sport": "NBA", "event_slug": "nba-cle-bos-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "atc-nba-cle-bos-225pt5", "market_type": "TOTAL", "line": 225.5, "matchup": "CLE @ BOS",
                 "side": "YES", "price_paid": 0.48, "maker_bid_price": 0.47, "live_quote_utc": now_str},
                # NHL ML (qualifies inside <=6h) + Puckline & Total (excluded)
                {"sport": "NHL", "event_slug": "nhl-tb-car-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "aec-nhl-tb-car-2026-12-28", "market_type": "ML", "line": None, "matchup": "TB @ CAR",
                 "side": "NO", "price_paid": 0.54, "maker_bid_price": 0.53, "live_quote_utc": now_str},
                {"sport": "NHL", "event_slug": "nhl-tb-car-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "asc-nhl-tb-car-pos-1pt5", "market_type": "SPREAD", "line": 1.5, "matchup": "TB @ CAR",
                 "side": "NO", "price_paid": 0.40, "maker_bid_price": 0.39, "live_quote_utc": now_str},
                {"sport": "NHL", "event_slug": "nhl-tb-car-2026-12-28", "event_date": "2026-12-28", "start_time": start_str,
                 "market_slug": "atc-nhl-tb-car-6pt5", "market_type": "TOTAL", "line": 6.5, "matchup": "TB @ CAR",
                 "side": "YES", "price_paid": 0.45, "maker_bid_price": 0.44, "live_quote_utc": now_str},
            ]

            # >6h out (9h before start): plays deferred, forecasts & opening quotes still recorded
            nba_e_plays, nba_e_fcs, nba_e_meta = _collect_antigravity_v8_nba(
                prod_data_dir=prod, arena_items=early_arena_items, gen_utc="2026-12-28T16:00:00Z", now_str="2026-12-28T16:00:00Z",
                existing_ids=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual(len(nba_e_plays), 0)
            self.assertEqual(len(nba_e_fcs), 1)
            self.assertEqual(nba_e_meta["v8_nba_window_deferred"], 3)

            nhl_e_plays, nhl_e_fcs, nhl_e_meta = _collect_antigravity_v8_nhl(
                prod_data_dir=prod, arena_items=early_arena_items, gen_utc="2026-12-28T16:00:00Z", now_str="2026-12-28T16:00:00Z",
                existing_ids=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual(len(nhl_e_plays), 0)
            self.assertEqual(len(nhl_e_fcs), 1)
            self.assertEqual(nhl_e_meta["v8_nhl_window_deferred"], 1)

            # Inside <=6h (4h before start): qualifying plays issue normally
            nba_plays, nba_fcs, nba_meta = _collect_antigravity_v8_nba(
                prod_data_dir=prod, arena_items=arena_items, gen_utc=now_str, now_str=now_str,
                existing_ids=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual(nba_meta["v8_nba_cache_status"], "ok")
            self.assertEqual(len(nba_fcs), 1)
            self.assertEqual(nba_fcs[0]["model_version"], "nba_6yr")
            self.assertAlmostEqual(nba_fcs[0]["pred_total"], 239.4, places=1)
            self.assertEqual(
                {p["market_slug"] for p in nba_plays},
                {"aec-nba-cle-bos-2026-12-28", "asc-nba-cle-bos-pos-3pt5", "atc-nba-cle-bos-225pt5"},
            )
            for p in nba_plays:
                self.assertEqual(p["model_version"], "nba_6yr")
                self.assertGreaterEqual(p["edge"], 0.03)

            nhl_plays, nhl_fcs, nhl_meta = _collect_antigravity_v8_nhl(
                prod_data_dir=prod, arena_items=arena_items, gen_utc=now_str, now_str=now_str,
                existing_ids=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual(nhl_meta["v8_nhl_cache_status"], "ok")
            self.assertEqual(len(nhl_fcs), 1)
            self.assertEqual(nhl_fcs[0]["model_version"], "nhl_6yr")
            # NHL V11 is consistently ML-only across all horizons (excludes pucklines & totals both early and late)
            self.assertEqual({p["market_slug"] for p in nhl_plays}, {"aec-nhl-tb-car-2026-12-28"})
            for p in nhl_plays:
                self.assertEqual(p["model_version"], "nhl_6yr")
                self.assertGreaterEqual(p["edge"], 0.025)

            late_now = "2026-12-28T23:00:00Z"  # 2h before 2026-12-29T01:00:00Z start
            nhl_late_plays, _, _ = _collect_antigravity_v8_nhl(
                prod_data_dir=prod, arena_items=arena_items, gen_utc=late_now, now_str=late_now,
                existing_ids=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual({p["market_slug"] for p in nhl_late_plays}, {"aec-nhl-tb-car-2026-12-28"})

    def test_steam_requires_independent_early_observation(self):
        from betting_analyst.paper_tracking import _evaluate_steam_circuit_breaker, parse_utc
        now = "2026-12-29T21:00:00Z"
        args = dict(sport="NCAAB", event_slug="event", market_type="SPREAD", side="NO",
                    p_mkt_no=0.50, line=3.5, now_str=now, now_dt=parse_utc(now),
                    start_dt=parse_utc("2026-12-30T00:00:00Z"))
        ledger = {}
        for _ in range(2):
            self.assertEqual(_evaluate_steam_circuit_breaker(ledger=ledger, **args)[:2], (False, None))
        self.assertEqual(ledger, {})
        early = "2026-12-29T12:00:00Z"
        for stamp, price, line in [(now, .50, 3.5), ("2026-12-29T22:00:00Z", .49, 3.5),
                                   (None, .49, 3.5), (early, None, 3.5), (early, .49, None),
                                   ("2026-12-29T19:00:00Z", .49, 3.5), (early, float("nan"), 3.5)]:
            ledger["NCAAB|event|SPREAD"] = dict(first_seen_utc=stamp, open_p_mkt_no=price, open_line=line)
            self.assertEqual(_evaluate_steam_circuit_breaker(ledger=ledger, **args)[:2], (False, None))
        ledger["NCAAB|event|SPREAD"] = dict(first_seen_utc=early, open_p_mkt_no=.50, open_line=3.5)
        self.assertEqual(_evaluate_steam_circuit_breaker(ledger=ledger, **args)[:2], (True, 0.0))

    def test_steam_circuit_breaker_ml_and_spread(self) -> None:
        from betting_analyst.paper_tracking import _evaluate_steam_circuit_breaker, parse_utc

        ledger: dict = {}
        start_dt = parse_utc("2026-12-29T00:00:00Z")
        t_open = parse_utc("2026-12-28T00:00:00Z")  # 24h before start
        t_late = parse_utc("2026-12-28T23:00:00Z")  # 1h before start

        # Record opening ML quote at 24h (Home NO = 0.55)
        ok_open, stm_open, hrs_open = _evaluate_steam_circuit_breaker(
            ledger=ledger, sport="NCAAB", event_slug="ev-1", market_type="ML", side="NO",
            p_mkt_no=0.55, line=None, now_str="2026-12-28T00:00:00Z", now_dt=t_open, start_dt=start_dt,
            min_steam_for_us=0.0, late_window_hours=6.0,
        )
        self.assertTrue(ok_open)
        self.assertAlmostEqual(stm_open, 0.0)
        self.assertAlmostEqual(hrs_open, 24.0)

        # At 1h before start, Home NO drops 0.55 -> 0.51 (adverse steam -0.04 against NO!) -> MUST BLOCK NO, ALLOW YES
        ok_no, stm_no, _ = _evaluate_steam_circuit_breaker(
            ledger=ledger, sport="NCAAB", event_slug="ev-1", market_type="ML", side="NO",
            p_mkt_no=0.51, line=None, now_str="2026-12-28T23:00:00Z", now_dt=t_late, start_dt=start_dt,
            min_steam_for_us=0.0, late_window_hours=6.0,
        )
        self.assertFalse(ok_no)
        self.assertAlmostEqual(stm_no, -0.04)

        ok_yes, stm_yes, _ = _evaluate_steam_circuit_breaker(
            ledger=ledger, sport="NCAAB", event_slug="ev-1", market_type="ML", side="YES",
            p_mkt_no=0.51, line=None, now_str="2026-12-28T23:00:00Z", now_dt=t_late, start_dt=start_dt,
            min_steam_for_us=0.0, late_window_hours=6.0,
        )
        self.assertTrue(ok_yes)
        self.assertAlmostEqual(stm_yes, +0.04)

        # Spread test: away line moves +4.5 -> +5.5 (Home becomes 1pt bigger favorite -> +4% steam FOR NO!)
        _evaluate_steam_circuit_breaker(
            ledger=ledger, sport="NBA", event_slug="ev-2", market_type="SPREAD", side="NO",
            p_mkt_no=0.50, line=4.5, now_str="2026-12-28T00:00:00Z", now_dt=t_open, start_dt=start_dt,
        )
        ok_sp_no, stm_sp_no, _ = _evaluate_steam_circuit_breaker(
            ledger=ledger, sport="NBA", event_slug="ev-2", market_type="SPREAD", side="NO",
            p_mkt_no=0.50, line=5.5, now_str="2026-12-28T23:00:00Z", now_dt=t_late, start_dt=start_dt,
            min_steam_for_us=0.0, late_window_hours=6.0,
        )
        self.assertTrue(ok_sp_no)
        self.assertAlmostEqual(stm_sp_no, +0.04)
        ok_sp_yes, stm_sp_yes, _ = _evaluate_steam_circuit_breaker(
            ledger=ledger, sport="NBA", event_slug="ev-2", market_type="SPREAD", side="YES",
            p_mkt_no=0.50, line=5.5, now_str="2026-12-28T23:00:00Z", now_dt=t_late, start_dt=start_dt,
            min_steam_for_us=0.0, late_window_hours=6.0,
        )
        self.assertFalse(ok_sp_yes)
        self.assertAlmostEqual(stm_sp_yes, -0.04)

    def test_v12_2_nba_totals_tail_guard_and_pinnacle_hybrid(self) -> None:
        from betting_analyst.paper_tracking import (
            _collect_antigravity_v8_nba,
            _v12_nba_pinnacle_over_prob_from_map,
        )

        # 1. Exact Pinnacle line vs <= 2.5pt adjacent line logit translation vs > 2.5pt skip
        tmap = {225.5: {"over_prob": 0.54, "under_prob": 0.46}}
        self.assertAlmostEqual(_v12_nba_pinnacle_over_prob_from_map(tmap, 225.5), 0.54, places=6)
        adj_higher = _v12_nba_pinnacle_over_prob_from_map(tmap, 226.5)
        self.assertIsNotNone(adj_higher)
        self.assertLess(adj_higher, 0.54)
        self.assertGreater(adj_higher, 0.50)
        self.assertIsNone(_v12_nba_pinnacle_over_prob_from_map(tmap, 230.5))

        # 2. Tail guard blocks |line - (lg_anchor + 1.0)| > 12.5 while allowing normal totals & Pinnacle hybrid
        with tempfile.TemporaryDirectory() as td:
            prod = pathlib.Path(td)
            cdir = prod / "cache"
            cdir.mkdir(parents=True)
            now_str = "2026-12-29T21:00:00Z"
            start_str = "2026-12-30T00:00:00Z"

            (cdir / "nba_v8_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "nba_v12",
                        "model_sha256": "v122sha",
                        "generated_utc": "2026-12-29T20:30:00Z",
                        "config": {"data_cutoff_date": "2026-12-28", "totals_lg_anchor": 221.5},
                        "games": [
                            {
                                "game_id": "401900101",
                                "game_date": "2026-12-29",
                                "scheduled_start_utc": start_str,
                                "home_team": "Charlotte Hornets",
                                "away_team": "Orlando Magic",
                                "v8_margin": -2.0,
                                "v8_ml_prob": 0.44,
                                "v8_sigma_m": 12.5,
                                "v12_reg_total": 218.0,
                                "v12_exp_total": 219.4,
                                "v12_p_ot": 0.055,
                                "v12_ot_add": 25.3,
                                "v12_sig_reg": 16.8,
                                "v12_sig_ot": 20.6,
                                "v12_lg_anchor": 221.5,
                                "min_prior_g": 28,
                            },
                            {
                                "game_id": "401900102",
                                "game_date": "2026-12-29",
                                "scheduled_start_utc": start_str,
                                "home_team": "Atlanta Hawks",
                                "away_team": "Chicago Bulls",
                                "v8_margin": 4.0,
                                "v8_ml_prob": 0.62,
                                "v8_sigma_m": 13.0,
                                "v12_reg_total": 238.5,
                                "v12_exp_total": 239.9,
                                "v12_p_ot": 0.055,
                                "v12_ot_add": 25.3,
                                "v12_sig_reg": 18.2,
                                "v12_sig_ot": 21.8,
                                "v12_lg_anchor": 221.5,
                                "min_prior_g": 29,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Fresh Pinnacle NBA cache supporting Over 226.5 on CHI @ ATL (-135 / +118)
            (cdir / "pinnacle_direct_nba.json").write_text(
                json.dumps(
                    {
                        "sport": "NBA",
                        "fetched_utc": "2026-12-29T20:56:00Z",
                        "matchups": [
                            {
                                "id": 7002,
                                "type": "matchup",
                                "parentId": None,
                                "isLive": False,
                                "startTime": start_str,
                                "participants": [
                                    {"alignment": "home", "name": "Atlanta Hawks"},
                                    {"alignment": "away", "name": "Chicago Bulls"},
                                ],
                            }
                        ],
                        "markets": [
                            {
                                "matchupId": 7002,
                                "period": 0,
                                "status": "open",
                                "type": "total",
                                "isAlternate": False,
                                "prices": [
                                    {"designation": "over", "points": 226.5, "price": -135},
                                    {"designation": "under", "points": 226.5, "price": 118},
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            arena_items = [
                # Tail total 203.5 vs lg_anchor+1.0 = 222.5 (|diff| = 19.0 > 12.5) -> MUST BE TAIL-BLOCKED!
                {
                    "sport": "NBA", "event_slug": "nba-orl-cha-2026-12-29", "event_date": "2026-12-29",
                    "start_time": start_str, "market_slug": "atc-nba-orl-cha-203pt5", "market_type": "TOTAL",
                    "line": 203.5, "matchup": "ORL @ CHA", "side": "YES", "price_paid": 0.45, "maker_bid_price": 0.44,
                    "live_quote_utc": now_str,
                },
                # Normal total 226.5 vs lg_anchor+1.0 = 222.5 (|diff| = 4.0 <= 12.5) -> QUALIFIES with 35% Pinnacle hybrid!
                {
                    "sport": "NBA", "event_slug": "nba-chi-atl-2026-12-29", "event_date": "2026-12-29",
                    "start_time": start_str, "market_slug": "atc-nba-chi-atl-226pt5", "market_type": "TOTAL",
                    "line": 226.5, "matchup": "CHI @ ATL", "side": "YES", "price_paid": 0.49, "maker_bid_price": 0.48,
                    "live_quote_utc": now_str,
                },
            ]

            (prod / "cache" / "opening_market_quotes.json").write_text(json.dumps({
                "NBA|nba-chi-atl-2026-12-29|TOTAL": dict(first_seen_utc="2026-12-29T12:00:00Z", open_p_mkt_no=0.515, open_line=226.5),
            }))
            plays, fcs, meta = _collect_antigravity_v8_nba(
                prod_data_dir=prod,
                arena_items=arena_items,
                gen_utc=now_str,
                now_str=now_str,
                existing_ids=set(),
                book_cache={},
                refresh_live_books=False,
            )
            self.assertEqual(meta["v8_nba_tail_blocked"], 1)
            self.assertEqual(meta["v8_nba_pin_hybrid_totals"], 1)
            self.assertEqual(len(fcs), 2)
            self.assertEqual({p["market_slug"] for p in plays}, {"atc-nba-chi-atl-226pt5"})
            self.assertGreaterEqual(plays[0]["edge"], 0.030)

    def test_6yr_validated_ncaab_pinnacle_hybrid_and_nba_confirming_steam(self) -> None:
        from betting_analyst.paper_tracking import (
            _collect_antigravity_v8_nba,
            _collect_antigravity_v8_ncaab,
            _v10_ncaab_pinnacle_home_cover_from_map,
        )

        # 1. NCAAB spread translation: home_spread = -8.0 vs Pinnacle -9.0 (50%) -> higher home cover prob!
        smap = {-9.0: {"home_cover_prob": 0.50}}
        self.assertAlmostEqual(_v10_ncaab_pinnacle_home_cover_from_map(smap, -9.0), 0.50, places=6)
        easier_home = _v10_ncaab_pinnacle_home_cover_from_map(smap, -8.0)
        self.assertIsNotNone(easier_home)
        self.assertGreater(easier_home, 0.52)
        self.assertIsNone(_v10_ncaab_pinnacle_home_cover_from_map(smap, -5.5))

        with tempfile.TemporaryDirectory() as td:
            prod = pathlib.Path(td)
            cdir = prod / "cache"
            cdir.mkdir(parents=True)
            now_str = "2026-12-29T21:00:00Z"
            start_str = "2026-12-30T00:00:00Z"

            # 2. NCAAB V10 + 25% Pinnacle hybrid + min_prior_g >= 4 warmup guard
            (cdir / "ag_v8_ncaab_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "ncaab_v10",
                        "model_sha256": "v10pin25",
                        "generated_utc": "2026-12-29T20:00:00Z",
                        "config": {"kenpom_snapshot_date": "2026-12-29", "data_cutoff_date": "2026-12-28"},
                        "games": [
                            {
                                "game_id": "401900201",
                                "game_date": "2026-12-29",
                                "scheduled_start_utc": start_str,
                                "home_team": "Duke Blue Devils",
                                "away_team": "Cornell Big Red",
                                "home_location": "Duke",
                                "away_location": "Cornell",
                                "has_kenpom": True,
                                "min_prior_g": 12,
                                "v8_margin": 10.0,
                                "v8_ml_prob": 0.78,
                                "v8_sigma_m": 11.0,
                            },
                            {
                                "game_id": "401900202",
                                "game_date": "2026-12-29",
                                "scheduled_start_utc": start_str,
                                "home_team": "Kansas Jayhawks",
                                "away_team": "Howard Bison",
                                "home_location": "Kansas",
                                "away_location": "Howard",
                                "has_kenpom": True,
                                "min_prior_g": 2,  # Early-November warmup (< 4 games) -> BLOCKED!
                                "v8_margin": 14.0,
                                "v8_ml_prob": 0.88,
                                "v8_sigma_m": 11.5,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (cdir / "pinnacle_direct_ncaab.json").write_text(
                json.dumps(
                    {
                        "sport": "NCAAB",
                        "fetched_utc": "2026-12-29T20:55:00Z",
                        "matchups": [
                            {
                                "id": 8101,
                                "type": "matchup",
                                "parentId": None,
                                "isLive": False,
                                "startTime": start_str,
                                "participants": [
                                    {"alignment": "home", "name": "Duke Blue Devils"},
                                    {"alignment": "away", "name": "Cornell Big Red"},
                                ],
                            }
                        ],
                        "markets": [
                            {
                                "matchupId": 8101,
                                "period": 0,
                                "status": "open",
                                "type": "spread",
                                "isAlternate": False,
                                "prices": [
                                    {"designation": "home", "points": -8.5, "price": -155},
                                    {"designation": "away", "points": 8.5, "price": 132},
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ncaab_arena = [
                {
                    "sport": "NCAAB", "event_slug": "cbb-cornel-duke-2026-12-29", "event_date": "2026-12-29",
                    "start_time": start_str, "market_slug": "asc-cbb-cornel-duke-pos-6pt5", "market_type": "SPREAD",
                    "line": 6.5, "matchup": "Cornell @ Duke", "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NCAAB", "event_slug": "cbb-how-ku-2026-12-29", "event_date": "2026-12-29",
                    "start_time": start_str, "market_slug": "asc-cbb-how-ku-pos-6pt5", "market_type": "SPREAD",
                    "line": 6.5, "matchup": "Howard @ Kansas", "side": "NO", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                },
            ]
            (prod / "cache" / "opening_market_quotes.json").write_text(json.dumps({
                "NCAAB|cbb-cornel-duke-2026-12-29|SPREAD": dict(first_seen_utc="2026-12-29T12:00:00Z", open_p_mkt_no=0.495, open_line=6.5),
                "NBA|nba-nyk-mia-2026-12-29|ML": dict(first_seen_utc="2026-12-29T12:00:00Z", open_p_mkt_no=0.545, open_line=None),
            }))
            c_plays, _, c_meta = _collect_antigravity_v8_ncaab(
                prod_data_dir=prod, arena_items=ncaab_arena, gen_utc=now_str, now_str=now_str,
                existing_ids=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual(c_meta["v8_warmup_blocked"], 1)
            self.assertEqual(c_meta["v8_pin_hybrid_markets"], 1)
            self.assertEqual({p["market_slug"] for p in c_plays}, {"asc-cbb-cornel-duke-pos-6pt5"})
            self.assertIn("pinnacle_direct_25pct_hybrid", c_plays[0]["input_sources"])
            self.assertGreaterEqual(c_plays[0]["edge"], 0.045)

            # 3. NBA S/ML blocks dead-flat (0.0) steam while NBA Totals blocks min_prior_g < 10
            (cdir / "nba_v8_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "nba_v12",
                        "model_sha256": "v12stm",
                        "generated_utc": "2026-12-29T20:00:00Z",
                        "config": {"data_cutoff_date": "2026-12-28", "totals_lg_anchor": 225.0},
                        "games": [
                            {
                                "game_id": "401900301",
                                "game_date": "2026-12-29",
                                "scheduled_start_utc": start_str,
                                "home_team": "Miami Heat",
                                "away_team": "New York Knicks",
                                "min_prior_g": 6,  # < 10 -> Totals blocked, S/ML tested for steam!
                                "v8_margin": 11.0,
                                "v8_ml_prob": 0.80,
                                "v8_sigma_m": 12.0,
                                "v12_reg_total": 240.0,
                                "v12_exp_total": 241.4,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            flat_nba_arena = [
                {
                    "sport": "NBA", "event_slug": "nba-nyk-mia-2026-12-29", "event_date": "2026-12-29",
                    "start_time": start_str, "market_slug": "aec-nba-nyk-mia-2026-12-29", "market_type": "ML",
                    "line": None, "matchup": "NYK @ MIA", "side": "NO", "price_paid": 0.55, "maker_bid_price": 0.54,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NBA", "event_slug": "nba-nyk-mia-2026-12-29", "event_date": "2026-12-29",
                    "start_time": start_str, "market_slug": "atc-nba-nyk-mia-225pt5", "market_type": "TOTAL",
                    "line": 225.5, "matchup": "NYK @ MIA", "side": "YES", "price_paid": 0.48, "maker_bid_price": 0.47,
                    "live_quote_utc": now_str,
                },
            ]
            # Dead-flat quote (no prior steam > +0.5%) + min_prior_g=6 (<10) -> 0 plays issued!
            n_plays_flat, _, n_meta_flat = _collect_antigravity_v8_nba(
                prod_data_dir=prod, arena_items=flat_nba_arena, gen_utc=now_str, now_str=now_str,
                existing_ids=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual(len(n_plays_flat), 0)
            self.assertEqual(n_meta_flat["v8_nba_warmup_blocked"], 1)
            self.assertEqual(n_meta_flat["v8_nba_steam_blocked"], 1)

            # Now market moves +1.0c in MIA favor (0.55/0.54 -> 0.56/0.55, steam = +0.010 >= +0.005) -> ML fires!
            steamed_nba_arena = [
                {
                    "sport": "NBA", "event_slug": "nba-nyk-mia-2026-12-29", "event_date": "2026-12-29",
                    "start_time": start_str, "market_slug": "aec-nba-nyk-mia-2026-12-29", "market_type": "ML",
                    "line": None, "matchup": "NYK @ MIA", "side": "NO", "price_paid": 0.56, "maker_bid_price": 0.55,
                    "live_quote_utc": "2026-12-29T21:15:00Z",
                },
            ]
            n_plays_stm, _, _ = _collect_antigravity_v8_nba(
                prod_data_dir=prod, arena_items=steamed_nba_arena, gen_utc="2026-12-29T21:15:00Z", now_str="2026-12-29T21:15:00Z",
                existing_ids=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual({p["market_slug"] for p in n_plays_stm}, {"aec-nba-nyk-mia-2026-12-29"})
            self.assertGreaterEqual(n_plays_stm[0]["edge"], 0.030)

    def test_blocks_one_sided_alt_spread_shrink_bug_and_cross_tick_line_move_duplicates(self) -> None:
        from betting_analyst.paper_tracking import (
            _collect_antigravity_v8_nba,
            _collect_antigravity_v8_ncaab,
            _load_edge_comparison_arena_items,
            compute_stable_issuance_id,
            parse_utc,
        )

        with tempfile.TemporaryDirectory() as td:
            prod = pathlib.Path(td)
            cdir = prod / "cache"
            cdir.mkdir(parents=True)
            now_str = "2026-12-29T22:00:00Z"
            start_str = "2026-12-30T01:00:00Z"

            # 1. Exact reproduction of Dec 29 Chicago State +5.5 @ Northwestern (ask=0.20, bid=None / 0.16, model margin=14.9)
            comp_file = prod / "latest.json"
            comp_file.write_text(
                json.dumps(
                    {
                        "generated_utc": now_str,
                        "events": [
                            {
                                "sport": "NCAAB",
                                "event_slug": "cbb-chist-nw-2026-12-29",
                                "event_date": "2026-12-29",
                                "start_time": start_str,
                                "away": "Chicago State Cougars",
                                "home": "Northwestern Wildcats",
                                "markets": [
                                    {
                                        "market_slug": "asc-cbb-chist-nw-2026-12-29-pos-5pt5",
                                        "market_type": "SPREAD",
                                        "line": 5.5,
                                        "main": "inferred",
                                        "ask": 0.20,
                                        "bid": None,
                                        "quotes_checked_utc": now_str,
                                    },
                                    {
                                        "market_slug": "asc-cbb-chist-nw-2026-12-29-pos-14pt5",
                                        "market_type": "SPREAD",
                                        "line": 14.5,
                                        "main": "inferred",
                                        "ask": 0.22,
                                        "bid": 0.18,
                                        "quotes_checked_utc": now_str,
                                    },
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            arena_from_comp, _ = _load_edge_comparison_arena_items(comp_file, parse_utc(now_str))
            self.assertEqual(arena_from_comp, [])

            # Even if passed directly to _collect_antigravity_v8_ncaab, one-sided & 20c alt spreads MUST issue 0 plays!
            (cdir / "ag_v8_ncaab_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "ncaab_v10",
                        "model_sha256": "v10sha",
                        "generated_utc": "2026-12-29T21:00:00Z",
                        "config": {"kenpom_snapshot_date": "2026-12-29"},
                        "games": [
                            {
                                "game_id": "401827162",
                                "game_date": "2026-12-29",
                                "scheduled_start_utc": start_str,
                                "home_team": "Northwestern Wildcats",
                                "away_team": "Chicago State Cougars",
                                "home_location": "Northwestern",
                                "away_location": "Chicago State",
                                "min_prior_g": 12,
                                "v8_margin": 14.87,
                                "v8_ml_prob": 0.8927,
                                "v8_sigma_m": 11.12,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            bad_alt_arena = [
                {
                    "sport": "NCAAB",
                    "event_slug": "cbb-chist-nw-2026-12-29",
                    "event_date": "2026-12-29",
                    "start_time": start_str,
                    "market_slug": "asc-cbb-chist-nw-2026-12-29-pos-5pt5",
                    "market_type": "SPREAD",
                    "line": 5.5,
                    "matchup": "Chicago State Cougars @ Northwestern Wildcats",
                    "side": "YES",
                    "price_paid": 0.20,
                    "maker_bid_price": None,
                    "live_quote_utc": now_str,
                },
                {
                    "sport": "NCAAB",
                    "event_slug": "cbb-chist-nw-2026-12-29",
                    "event_date": "2026-12-29",
                    "start_time": start_str,
                    "market_slug": "asc-cbb-chist-nw-2026-12-29-pos-6pt5",
                    "market_type": "SPREAD",
                    "line": 6.5,
                    "matchup": "Chicago State Cougars @ Northwestern Wildcats",
                    "side": "YES",
                    "price_paid": 0.22,
                    "maker_bid_price": 0.18,
                    "live_quote_utc": now_str,
                },
            ]
            cbb_plays, _, _ = _collect_antigravity_v8_ncaab(
                prod_data_dir=prod, arena_items=bad_alt_arena, gen_utc=now_str, now_str=now_str,
                existing_ids=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual(cbb_plays, [])

            # 2. Cross-tick duplicate lock: once BKN @ POR TOTAL Under 221.5 is issued, a 1pt move to 223.5 issues 0 new TOTAL plays!
            (cdir / "nba_v8_predictions.json").write_text(
                json.dumps(
                    {
                        "model_version": "nba_v12",
                        "model_sha256": "v12sha",
                        "generated_utc": "2026-12-29T21:00:00Z",
                        "config": {"data_cutoff_date": "2026-12-28", "totals_lg_anchor": 222.0},
                        "games": [
                            {
                                "game_id": "401900201",
                                "game_date": "2026-12-29",
                                "scheduled_start_utc": start_str,
                                "home_team": "Portland Trail Blazers",
                                "away_team": "Brooklyn Nets",
                                "min_prior_g": 28,
                                "v8_margin": 4.0,
                                "v8_ml_prob": 0.61,
                                "v8_sigma_m": 12.5,
                                "v12_reg_total": 210.0,
                                "v12_exp_total": 211.4,
                                "v12_lg_anchor": 222.0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            tick1_arena = [
                {
                    "sport": "NBA", "event_slug": "nba-bkn-por-2026-12-29", "event_date": "2026-12-29",
                    "start_time": start_str, "market_slug": "atc-nba-bkn-por-221pt5", "market_type": "TOTAL",
                    "line": 221.5, "matchup": "BKN @ POR", "side": "YES", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": now_str,
                }
            ]
            (prod / "cache" / "opening_market_quotes.json").write_text(json.dumps({
                "NBA|nba-bkn-por-2026-12-29|TOTAL": dict(first_seen_utc="2026-12-29T12:00:00Z", open_p_mkt_no=0.505, open_line=221.5),
            }))
            t1_plays, _, _ = _collect_antigravity_v8_nba(
                prod_data_dir=prod, arena_items=tick1_arena, gen_utc=now_str, now_str=now_str,
                existing_ids=set(), existing_event_markets=set(), book_cache={}, refresh_live_books=False,
            )
            self.assertEqual(len(t1_plays), 1)
            t1_iid = compute_stable_issuance_id(
                provider="antigravity", model_version="nba_6yr", sport="NBA",
                event_key="nba-bkn-por-2026-12-29", market_slug="atc-nba-bkn-por-221pt5",
                side=t1_plays[0]["side"], line=221.5,
            )

            # Tick 2: main line moves to 223.5 (221.5 disappears from board). Must NOT issue a 2nd TOTAL play!
            tick2_arena = [
                {
                    "sport": "NBA", "event_slug": "nba-bkn-por-2026-12-29", "event_date": "2026-12-29",
                    "start_time": start_str, "market_slug": "atc-nba-bkn-por-223pt5", "market_type": "TOTAL",
                    "line": 223.5, "matchup": "BKN @ POR", "side": "YES", "price_paid": 0.50, "maker_bid_price": 0.49,
                    "live_quote_utc": "2026-12-29T22:15:00Z",
                }
            ]
            t2_plays, _, _ = _collect_antigravity_v8_nba(
                prod_data_dir=prod, arena_items=tick2_arena, gen_utc="2026-12-29T22:15:00Z", now_str="2026-12-29T22:15:00Z",
                existing_ids={t1_iid},
                existing_event_markets={("nba_6yr", "nba-bkn-por-2026-12-29", "TOTAL")},
                book_cache={}, refresh_live_books=False,
            )
            self.assertEqual(t2_plays, [])

    def test_scoreboard_winning_models_only_excludes_legacy_and_withdrawn(self) -> None:
        from betting_analyst.paper_tracking import _append_jsonl, compute_paper_scoreboard

        with tempfile.TemporaryDirectory() as td:
            pdir = pathlib.Path(td) / "paper"
            prod = pathlib.Path(td) / "prod"
            pdir.mkdir(parents=True)
            prod.mkdir(parents=True)
            base_play = {
                "provider": "antigravity",
                "sport": "NBA",
                "event_id": "nba-a-b",
                "event_slug": "nba-a-b",
                "market": "SPREAD",
                "market_slug": "asc-nba-a-b-pos-2pt5",
                "side": "YES",
                "selection": "A +2.5 (YES)",
                "line": 2.5,
                "displayed_price": 0.50,
                "best_ask": 0.50,
                "best_bid": 0.49,
                "fee": 0.0174,
                "probability": 0.56,
                "edge": 0.0426,
                "issue_utc": "2026-12-30T15:00:00Z",
                "quote_utc": "2026-12-30T14:59:00Z",
                "data_cutoff_utc": "2026-12-30T14:55:00Z",
                "durable_write_utc": "2026-12-30T15:00:05Z",
                "scheduled_start_utc": "2026-12-30T19:00:00Z",
            }
            _append_jsonl(
                pdir / "issued_plays.jsonl",
                [
                    dict(base_play, issuance_id="keep-6yr", model_version="nba_6yr"),
                    dict(base_play, issuance_id="wd-6yr", model_version="nba_6yr", market_slug="asc-nba-wd"),
                    dict(base_play, issuance_id="old-v12", model_version="nba_v12"),
                    dict(base_play, issuance_id="old-v10", sport="NCAAB", model_version="ncaab_v10"),
                    dict(base_play, issuance_id="old-v11", sport="NHL", model_version="nhl_v11"),
                    dict(base_play, issuance_id="old-codex", provider="codex", model_version="codex_nba_U03_1"),
                    dict(base_play, issuance_id="old-claude", provider="claude", model_version="nba_v3.2"),
                ],
            )
            _append_jsonl(
                pdir / "play_events.jsonl",
                [
                    {"issuance_id": "wd-6yr", "event_type": "WITHDRAWN", "event_utc": "2026-12-30T15:05:00Z"},
                    {"issuance_id": "wd-6yr", "event_type": "SETTLED", "result": "LOST", "event_utc": "2026-12-30T22:00:00Z", "paper_pnl": -10.0, "units_pnl": -1.0},
                ],
            )
            _append_jsonl(
                pdir / "forecasts.jsonl",
                [
                    {"provider": "antigravity", "sport": "NBA", "model_version": "nba_6yr", "game_id": "g1", "forecast_utc": "2026-12-30T14:00:00Z"},
                    {"provider": "antigravity", "sport": "NBA", "model_version": "nba_v12", "game_id": "g1", "forecast_utc": "2026-12-30T14:00:00Z"},
                    {"provider": "claude", "sport": "NBA", "model_version": "nba_v3.2", "game_id": "g1", "forecast_utc": "2026-12-30T14:00:00Z"},
                ],
            )

            sb = compute_paper_scoreboard(
                paper_dir=pdir,
                prod_data_dir=prod,
                as_of_utc="2026-12-30T23:00:00Z",
                winning_models_only=True,
            )
            self.assertEqual([p["issuance_id"] for p in sb["plays"]], ["keep-6yr"])
            self.assertEqual(sb["codex_ledger"], [])
            self.assertEqual(sb["pre_cutover_preserved"], {})
            self.assertEqual(sb["counts"]["total_forecasts_recorded"], 1)
            self.assertEqual(len(sb["availability"]), 5)
            self.assertEqual({a["provider"] for a in sb["availability"]}, {"antigravity"})
            self.assertEqual({a["sport"] for a in sb["availability"]}, {"NBA", "NHL", "NCAAB", "NFL", "NCAAF"})


if __name__ == "__main__":
    unittest.main()

