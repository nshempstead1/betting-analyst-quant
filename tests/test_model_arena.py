"""Unit tests for the strictly read-only 4-Way Live Model Arena (Claude vs OpenAI vs Gemini vs Ensemble)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from betting_analyst.dashboard import DASHBOARD_HTML, _attach_original_forecasts
from betting_analyst.model_arena import (
    build_arena_dashboard_payload,
    build_consensus_board_from_records,
    build_live_arena_summary,
    compute_meta_ensemble_prob,
    load_quant_lab_oos_leaderboard,
)


class TestModelArena(unittest.TestCase):
    def test_games_home_and_archive_navigation(self):
        for tab in ("picks", "games", "proj", "trade", "record", "account"):
            self.assertIn(f'id="nt-{tab}"', DASHBOARD_HTML)
        for tab in ("picks", "games", "proj", "trade", "account"):
            self.assertIn(f'id="mn-{tab}"', DASHBOARD_HTML)
        self.assertIn("let CUR_TAB = 'picks';", DASHBOARD_HTML)
        self.assertIn('<section id="tab-picks">', DASHBOARD_HTML)
        self.assertNotIn("arenaBadge", DASHBOARD_HTML)
        self.assertNotIn('id="quick-gemini"', DASHBOARD_HTML)
        for selector in ("ar-mode-gemini", "ar-mode-incumbent", "ar-mode-saved"):
            self.assertIn('id="'+selector+'"', DASHBOARD_HTML.split('id="tab-arena"')[1].split('</section>')[0])
        self.assertIn("goTo('account', 'acct-ord-tbl')", DASHBOARD_HTML)
        self.assertIn("loadTradeBook(slug,side)", DASHBOARD_HTML)
        self.assertIn("gmMain(g)", DASHBOARD_HTML)

    def test_original_forecast_exact_contract_and_side(self):
        row = dict(market_slug="test", side="NO", incumbent_prob=.5851)
        board = [row, dict(row, side="YES"), dict(row, market_slug="alternate")]
        play = dict(market_slug="test", side="NO", raw_model_prob=.6729,
                    snapshot_utc="quote", model_version="nba_v6")
        pending = {("test", "NO"): {"snapshot_utc": "forecast"}}
        _attach_original_forecasts(board, [], [play], pending)
        self.assertEqual(row["original"], dict(prob=.6729, version="nba_v6", forecast_utc="forecast"))
        self.assertEqual(row["incumbent_prob"], .5851)
        self.assertIsNone(board[1]["original"])
        self.assertIsNone(board[2]["original"])
        self.assertIn("Original Model %", DASHBOARD_HTML)

    def test_individual_no_side_latest_scan_and_missing_provider(self):
        row = dict(status="PENDING", market_slug="test", side="NO", event_date="2099-01-01",
                   start_time="2099-01-01T23:00:00Z", snapshot_utc="2026-12-17T11:00:00Z",
                   closing_captured_utc="2026-12-17T12:00:00Z", closing_yes_bid=.45,
                   closing_yes_ask=.49, provider="openai", model_prob=.57)
        ws = {"test": dict(received_utc="2026-12-17T11:59:00Z", yes_bid=.42, yes_ask=.43)}
        board, _ = build_consensus_board_from_records(
            [row, dict(row, provider="gemini", model_prob=.50)], ws_live_books=ws)
        x, = board
        self.assertEqual((x["maker_bid_price"], x["price_paid"]), (.52, .55))
        self.assertEqual(x["live_quote_utc"], row["closing_captured_utc"])
        self.assertEqual(x["models"]["openai"]["forecast_utc"], row["snapshot_utc"])
        self.assertEqual(x["models"]["openai"]["maker_edge"], 5)
        self.assertLess(x["models"]["openai"]["taker_edge"], 2)
        self.assertEqual(x["models"]["gemini"]["maker_edge"], -2)
        self.assertNotIn("claude", x["models"])

    def test_model_arena_is_strictly_readonly(self) -> None:
        src = Path("src/betting_analyst/model_arena.py").read_text(encoding="utf-8")
        for forbidden in ("orders.create", "orders.cancel", "POLYMARKET_LIVE_TRADING", "execute_single_order"):
            self.assertNotIn(forbidden, src)

    def test_meta_ensemble_log_odds_and_consensus_tags(self) -> None:
        # 3/3 LLMs all beat 45c maker price by >= 1.5c -> 3/3 CONSENSUS
        res3 = compute_meta_ensemble_prob(
            {"claude": 0.56, "openai": 0.58, "gemini": 0.54, "incumbent": 0.52},
            ref_price=0.45,
            min_edge_cents=1.5,
        )
        self.assertEqual(res3["agree_count"], 3)
        self.assertEqual(res3["total_llms"], 3)
        self.assertEqual(res3["consensus_tag"], "3/3 CONSENSUS")
        self.assertAlmostEqual(res3["disagreement_pct"], 4.0, places=1)
        self.assertGreater(res3["ensemble_prob"], 0.55)
        self.assertLess(res3["ensemble_prob"], 0.57)

        # Only 1/3 beats ref_price -> 1/3 SINGLE
        res1 = compute_meta_ensemble_prob(
            {"claude": 0.62, "openai": 0.49, "gemini": 0.48},
            ref_price=0.50,
            min_edge_cents=1.5,
        )
        self.assertEqual(res1["agree_count"], 1)
        self.assertEqual(res1["consensus_tag"], "1/3 SINGLE")
        self.assertAlmostEqual(res1["disagreement_pct"], 14.0, places=1)

    def test_oos_leaderboard_live_summary_and_ws_consensus_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            exp_p = tdir / "experiments.jsonl"
            exp_rows = [
                {
                    "experiment_id": "inc-nba",
                    "sport": "NBA",
                    "provider": "incumbent",
                    "version": "nba_v4",
                    "status": "INCUMBENT_BASELINE",
                    "dev_metrics": {"scored_count": 2918, "log_loss": 0.60102, "brier": 0.20718, "ece": 0.0191},
                    "paired_vs_incumbent": {"delta_log_loss": 0.0, "delta_brier": 0.0},
                },
                {
                    "experiment_id": "openai-nba",
                    "sport": "NBA",
                    "provider": "openai",
                    "version": "openai_nba_r1_v1",
                    "status": "CANDIDATE_BEAT_INCUMBENT",
                    "dev_metrics": {"scored_count": 2918, "log_loss": 0.59961, "brier": 0.20664, "ece": 0.0184},
                    "paired_vs_incumbent": {"delta_log_loss": -0.00141, "delta_brier": -0.00054},
                },
                {
                    "experiment_id": "claude-nba",
                    "sport": "NBA",
                    "provider": "claude",
                    "version": "claude_nba_r1_v1",
                    "status": "CANDIDATE_BEAT_INCUMBENT",
                    "dev_metrics": {"scored_count": 2918, "log_loss": 0.59984, "brier": 0.20674, "ece": 0.0164},
                    "paired_vs_incumbent": {"delta_log_loss": -0.00118, "delta_brier": -0.00044},
                },
            ]
            exp_p.write_text("\n".join(json.dumps(r) for r in exp_rows) + "\n", encoding="utf-8")

            oos = load_quant_lab_oos_leaderboard(exp_p)
            self.assertTrue(oos["available"])
            self.assertEqual(oos["by_sport"]["NBA"][0]["provider"], "openai")
            self.assertEqual(oos["provider_summary"]["openai"]["first_place_sports"], 1)
            self.assertEqual(oos["provider_summary"]["claude"]["sports_beat_incumbent"], 1)

            # Live forward graded + pending Arena ledger rows
            ldg_p = tdir / "model_arena_ledger.jsonl"
            ldg_rows = [
                # Graded win for ensemble_3llm with +3c CLV & better Brier than 0.50 market
                {
                    "arena_id": "ensemble_3llm__past-game__YES",
                    "provider": "ensemble_3llm",
                    "sport": "NBA",
                    "market_slug": "past-game",
                    "market_type": "ML",
                    "side": "YES",
                    "status": "WON",
                    "snapshot_utc": "2026-12-16T18:00:00Z",
                    "start_time": "2026-12-16T23:00:00Z",
                    "model_prob": 0.65,
                    "entry_market_mid": 0.50,
                    "closing_market_prob": 0.53,
                    "clv_cents": 3.0,
                    "paper_stake_usd": 25.0,
                    "paper_pnl_usd": 23.0,
                    "maker_paper_pnl_usd": 25.0,
                },
                # Upcoming pending game across all 3 LLMs
                {
                    "arena_id": "claude__aec-nba-test-2099-01-01__YES",
                    "provider": "claude",
                    "sport": "NBA",
                    "event_date": "2099-01-01",
                    "start_time": "2099-01-01T23:00:00Z",
                    "market_slug": "aec-nba-test-2099-01-01",
                    "market_type": "ML",
                    "matchup": "CHI @ NYK",
                    "side": "YES",
                    "selection": "CHI ML (YES)",
                    "tick": 0.01,
                    "model_prob": 0.57,
                    "price_paid": 0.50,
                    "maker_bid_price": 0.49,
                    "snapshot_utc": "2026-12-17T10:00:00Z",
                    "status": "PENDING",
                },
                {
                    "arena_id": "openai__aec-nba-test-2099-01-01__YES",
                    "provider": "openai",
                    "sport": "NBA",
                    "event_date": "2099-01-01",
                    "start_time": "2099-01-01T23:00:00Z",
                    "market_slug": "aec-nba-test-2099-01-01",
                    "market_type": "ML",
                    "matchup": "CHI @ NYK",
                    "side": "YES",
                    "selection": "CHI ML (YES)",
                    "tick": 0.01,
                    "model_prob": 0.59,
                    "price_paid": 0.50,
                    "maker_bid_price": 0.49,
                    "snapshot_utc": "2026-12-17T10:00:00Z",
                    "status": "PENDING",
                },
                {
                    "arena_id": "gemini__aec-nba-test-2099-01-01__YES",
                    "provider": "gemini",
                    "sport": "NBA",
                    "event_date": "2099-01-01",
                    "start_time": "2099-01-01T23:00:00Z",
                    "market_slug": "aec-nba-test-2099-01-01",
                    "market_type": "ML",
                    "matchup": "CHI @ NYK",
                    "side": "YES",
                    "selection": "CHI ML (YES)",
                    "tick": 0.01,
                    "model_prob": 0.55,
                    "price_paid": 0.50,
                    "maker_bid_price": 0.49,
                    "snapshot_utc": "2026-12-17T10:00:00Z",
                    "status": "PENDING",
                },
            ]
            ldg_p.write_text("\n".join(json.dumps(r) for r in ldg_rows) + "\n", encoding="utf-8")

            live_sum = build_live_arena_summary(ldg_rows)
            ens_s = live_sum["by_provider"]["ensemble_3llm"]
            self.assertEqual(ens_s["wins"], 1)
            self.assertGreater(ens_s["brier_skill_vs_market"], 0.0)
            self.assertEqual(ens_s["mean_clv_cents"], 3.0)
            self.assertEqual(ens_s["beat_close_pct"], 100.0)

            ws_books = {
                "aec-nba-test-2099-01-01": {
                    "yes_bid": 0.47,
                    "yes_ask": 0.48,
                    "received_utc": "2026-12-17T14:55:00Z",
                }
            }
            payload = build_arena_dashboard_payload(
                ledger_path=ldg_p,
                quant_lab_experiments_path=exp_p,
                report_path=None,
                ws_live_books=ws_books,
            )
            self.assertEqual(len(payload["consensus_board"]), 1)
            c0 = payload["consensus_board"][0]
            self.assertEqual(c0["consensus_tag"], "3/3 CONSENSUS")
            self.assertAlmostEqual(c0["price_paid"], 0.48, places=4)
            self.assertAlmostEqual(c0["maker_bid_price"], 0.47, places=4)
            self.assertEqual(c0["live_quote_utc"], "2026-12-17T14:55:00Z")

    def test_dashboard_html_wires_model_arena_tab_and_consensus(self) -> None:
        for marker in (
            'id="nt-arena"',
            'id="tab-arena"',
            'id="ar-kpis"',
            'id="ar-body"',
            "renderArena",
            "/api/arena/scan",
            "Research Archive",
            "ar-mode-consensus",
        ):
            self.assertIn(marker, DASHBOARD_HTML)

    def test_own_pick_divergence_and_settled_only_clv(self) -> None:
        # Paired settled game where ONLY Claude saw +EV (>= 2.5%), while Gemini did not (-1.0%).
        # Also include a PENDING row with clv_cents=0.0 and a settled entry-placeholder row
        # (closing_captured_utc == snapshot_utc and clv_cents == 0.0) to verify P0-11.
        rows = [
            {
                "arena_id": "claude__g1__YES",
                "provider": "claude",
                "sport": "NBA",
                "market_slug": "g1",
                "side": "YES",
                "status": "WON",
                "model_prob": 0.60,
                "maker_bid_price": 0.50,
                "maker_ev_pct": 20.0,
                "entry_market_mid": 0.50,
                "closing_market_prob": 0.54,
                "snapshot_utc": "2026-12-17T10:00:00Z",
                "start_time": "2026-12-18T00:00:00Z",
                "closing_captured_utc": "2026-12-17T23:50:00Z",
                "clv_cents": 4.0,
                "paper_stake_usd": 25.0,
                "paper_pnl_usd": 25.0,
                "maker_paper_pnl_usd": 25.0,
            },
            {
                "arena_id": "gemini__g1__YES",
                "provider": "gemini",
                "sport": "NBA",
                "market_slug": "g1",
                "side": "YES",
                "status": "WON",
                "model_prob": 0.49,
                "maker_bid_price": 0.50,
                "maker_ev_pct": -2.0,
                "entry_market_mid": 0.50,
                "closing_market_prob": 0.54,
                "snapshot_utc": "2026-12-17T10:00:00Z",
                "start_time": "2026-12-18T00:00:00Z",
                "closing_captured_utc": "2026-12-17T23:50:00Z",
                "clv_cents": 4.0,
                "paper_stake_usd": 25.0,
                "paper_pnl_usd": 25.0,
                "maker_paper_pnl_usd": 25.0,
            },
            # Pending row with 0.0 clv_cents must NOT dilute Claude's CLV
            {
                "arena_id": "claude__g2__YES",
                "provider": "claude",
                "sport": "NBA",
                "market_slug": "g2",
                "side": "YES",
                "status": "PENDING",
                "model_prob": 0.62,
                "maker_bid_price": 0.50,
                "maker_ev_pct": 24.0,
                "snapshot_utc": "2026-12-18T10:00:00Z",
                "start_time": "2026-12-19T00:00:00Z",
                "closing_captured_utc": "2026-12-18T10:00:00Z",
                "clv_cents": 0.0,
            },
            # Settled own pick with entry-placeholder closing timestamp & 0.0 CLV must NOT dilute CLV
            {
                "arena_id": "claude__g3__YES",
                "provider": "claude",
                "sport": "NBA",
                "market_slug": "g3",
                "side": "YES",
                "status": "LOST",
                "model_prob": 0.58,
                "maker_bid_price": 0.50,
                "maker_ev_pct": 16.0,
                "entry_market_mid": 0.50,
                "closing_market_prob": 0.50,
                "snapshot_utc": "2026-12-17T12:00:00Z",
                "start_time": "2026-12-18T00:00:00Z",
                "closing_captured_utc": "2026-12-17T12:00:00Z",
                "clv_cents": 0.0,
                "paper_stake_usd": 25.0,
                "paper_pnl_usd": -25.0,
                "maker_paper_pnl_usd": -25.0,
            },
        ]
        summary = build_live_arena_summary(rows)
        cl = summary["by_provider"]["claude"]
        gm = summary["by_provider"]["gemini"]
        self.assertEqual((cl["wins"], cl["losses"], cl["settled"], cl["pending"]), (1, 1, 2, 1))
        self.assertEqual((gm["wins"], gm["losses"], gm["settled"], gm["pending"]), (0, 0, 0, 0))
        # Paired Brier/Log-Loss still computed for Gemini on g1 even though not Gemini's own pick
        self.assertIsNotNone(gm["brier"])
        # CLV excludes pending g2 and entry-placeholder g3 -> only g1 (+4.0c, 100% beat close)
        self.assertEqual(cl["clv_count"], 1)
        self.assertAlmostEqual(cl["mean_clv_cents"], 4.0, places=2)
        self.assertAlmostEqual(cl["beat_close_pct"], 100.0, places=1)
        self.assertEqual(gm["clv_count"], 0)
        self.assertIsNone(gm["mean_clv_cents"])


if __name__ == "__main__":
    unittest.main()
