"""Unit tests for the read-only Polymarket US Quant Market-Making Engine & Shadow Simulator."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from betting_analyst.daemon_24x7 import decide_due_jobs
from betting_analyst.pm_us_mm import (
    compute_avellaneda_stoikov_quotes,
    compute_mm_fair_value,
    compute_toxicity_score,
    floor_to_tick,
    format_tick_price,
    load_latest_mm_payload,
    update_shadow_mm_book,
)


class TestMarketMakerEngine(unittest.TestCase):
    def test_tick_math_and_formatting(self) -> None:
        self.assertEqual(floor_to_tick(0.573, Decimal("0.005")), Decimal("0.570"))
        self.assertEqual(floor_to_tick(0.573, Decimal("0.0025")), Decimal("0.5725"))
        self.assertEqual(format_tick_price(Decimal("0.5725"), Decimal("0.0025")), "0.5725")
        self.assertEqual(format_tick_price(Decimal("0.42"), Decimal("0.01")), "0.42")
        self.assertEqual(format_tick_price(Decimal("0.4750"), Decimal("0.005")), "0.475")

    def test_inventory_skew_and_obi_direction(self) -> None:
        base = compute_avellaneda_stoikov_quotes(
            p_fair_yes=0.50,
            sigma_fair=0.04,
            yes_bid=0.47,
            yes_ask=0.53,
            tick=0.01,
            net_yes_usd=0.0,
            obi=0.0,
        )
        long_yes = compute_avellaneda_stoikov_quotes(
            p_fair_yes=0.50,
            sigma_fair=0.04,
            yes_bid=0.47,
            yes_ask=0.53,
            tick=0.01,
            net_yes_usd=250.0,
            obi=0.0,
        )
        long_no = compute_avellaneda_stoikov_quotes(
            p_fair_yes=0.50,
            sigma_fair=0.04,
            yes_bid=0.47,
            yes_ask=0.53,
            tick=0.01,
            net_yes_usd=-250.0,
            obi=0.0,
        )
        pos_obi = compute_avellaneda_stoikov_quotes(
            p_fair_yes=0.50,
            sigma_fair=0.04,
            yes_bid=0.47,
            yes_ask=0.53,
            tick=0.01,
            net_yes_usd=0.0,
            obi=0.80,
        )
        # Holding long YES lowers reservation price (discourages buying more YES, encourages NO hedge)
        self.assertLess(long_yes["reservation_yes"], base["reservation_yes"])
        self.assertGreater(long_yes["inventory_skew_cents"], 0.0)
        # Holding long NO raises reservation price
        self.assertGreater(long_no["reservation_yes"], base["reservation_yes"])
        # Positive OBI (heavy bid depth > ask depth) raises reservation price
        self.assertGreater(pos_obi["reservation_yes"], base["reservation_yes"])

    def test_two_sided_spread_capture_and_post_only_non_crossing(self) -> None:
        for tick in (0.01, 0.005, 0.0025):
            q = compute_avellaneda_stoikov_quotes(
                p_fair_yes=0.50,
                sigma_fair=0.025,
                yes_bid=0.47,
                yes_ask=0.53,
                tick=tick,
                toxicity_score=5,
                has_external_anchor=False,
            )
            self.assertEqual(q["strategy_type"], "TWO_SIDED_SPREAD")
            ts = q["two_sided"]
            self.assertIsNotNone(ts)
            # Strict post-only non-crossing invariant
            self.assertLessEqual(ts["yes_bid_quote"], 0.53 - tick + 1e-9)
            self.assertLessEqual(ts["no_bid_quote"], (1.0 - 0.47) - tick + 1e-9)
            # Positive round-trip spread capture
            self.assertLessEqual(ts["combined_cost"], 0.985)
            self.assertGreaterEqual(ts["spread_capture_cents"], 1.5)

    def test_directional_maker_anchored_quote(self) -> None:
        fair = compute_mm_fair_value(
            yes_bid=0.48,
            yes_ask=0.49,
            sharp_prob_yes=0.54,
            has_pinnacle=True,
            model_prob_yes=0.55,
            model_sd=0.02,
        )
        self.assertEqual(fair["anchor_source"], "PINNACLE+MODEL")
        self.assertGreater(fair["p_fair_yes"], 0.52)

        q = compute_avellaneda_stoikov_quotes(
            p_fair_yes=fair["p_fair_yes"],
            sigma_fair=fair["sigma_fair"],
            yes_bid=0.48,
            yes_ask=0.49,
            tick=0.01,
            toxicity_score=10,
            has_external_anchor=True,
            yes_top_bid_usd=1200.0,
        )
        self.assertEqual(q["strategy_type"], "DIRECTIONAL_MAKER")
        dm = q["directional"]
        self.assertIsNotNone(dm)
        self.assertEqual(dm["side"], "YES")
        self.assertEqual(dm["bid_quote"], 0.48)
        self.assertGreater(dm["maker_ev_pct"], 5.0)
        self.assertGreater(dm["maker_advantage_pct"], 0.0)

    def test_toxicity_shield_pulls_quotes_near_start_or_injury(self) -> None:
        # Clean futures market should have 0 toxicity
        fut_tox = compute_toxicity_score(sport_group="NFL_FUTURES", minutes_to_start=None, obi=0.1, spread_cents=4.0)
        self.assertEqual(fut_tox["toxicity_status"], "SAFE")
        self.assertFalse(fut_tox["pull_quotes"])

        # Live in-play + extreme OBI -> hard TOXIC pull
        live_tox = compute_toxicity_score(
            sport_group="NBA",
            minutes_to_start=-5.0,
            obi=0.85,
            injury_flagged=True,
            spread_cents=3.0,
        )
        self.assertGreaterEqual(live_tox["toxicity_score"], 70)
        self.assertTrue(live_tox["pull_quotes"])

        # Quoter must refuse to emit quotes when toxicity >= 70
        blocked = compute_avellaneda_stoikov_quotes(
            p_fair_yes=0.55,
            sigma_fair=0.03,
            yes_bid=0.47,
            yes_ask=0.53,
            tick=0.01,
            toxicity_score=live_tox["toxicity_score"],
            has_external_anchor=True,
        )
        self.assertEqual(blocked["strategy_type"], "NONE")
        self.assertIsNone(blocked["two_sided"])
        self.assertIsNone(blocked["directional"])

    def test_shadow_mm_book_fills_markout_round_trips_and_toxic_pulls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mm_dir = Path(td)
            ledger = mm_dir / "shadow_mm_ledger.jsonl"
            summary = mm_dir / "shadow_mm_summary.json"
            t0 = datetime(2026, 12, 15, 18, 0, 0, tzinfo=timezone.utc)

            quotes = [
                {
                    "market_slug": "prop-kittle-4rec",
                    "strategy_type": "TWO_SIDED_SPREAD",
                    "universe": "NFL_PROPS",
                    "sport": "NFL_PROPS",
                    "event_title": "SF vs LAC",
                    "question": "Will George Kittle record 4+ receptions?",
                    "pm_mid_yes": 0.61,
                    "toxicity_score": 0,
                    "two_sided": {
                        "yes_bid_quote": 0.59,
                        "no_bid_quote": 0.37,
                        "spread_capture_cents": 4.0,
                        "yes_queue_priority": "FRONT_OF_QUEUE (#1)",
                        "no_queue_priority": "FRONT_OF_QUEUE (#1)",
                        "yes_queue_ahead_usd": 0.0,
                        "no_queue_ahead_usd": 0.0,
                    },
                },
                {
                    "market_slug": "nba-toxic-game",
                    "strategy_type": "DIRECTIONAL_MAKER",
                    "universe": "GAMES_ALTS",
                    "sport": "NBA",
                    "event_title": "A vs B",
                    "question": "A vs B — Moneyline",
                    "pm_mid_yes": 0.50,
                    "toxicity_score": 10,
                    "directional": {
                        "side": "YES",
                        "bid_quote": 0.49,
                        "queue_priority": "JOIN_TOP_BID",
                        "queue_ahead_usd": 500.0,
                        "maker_ev_pct": 8.0,
                    },
                },
            ]

            # Tick 1: Post 3 virtual resting quotes (2 legs + 1 directional), zero fills yet
            s1 = update_shadow_mm_book(
                quotes=quotes,
                live_bbo_by_slug={
                    "prop-kittle-4rec": {"yes_bid": 0.58, "yes_ask": 0.64, "p_fair_yes": 0.61, "toxicity_score": 0},
                    "nba-toxic-game": {"yes_bid": 0.49, "yes_ask": 0.51, "p_fair_yes": 0.54, "toxicity_score": 10},
                },
                ledger_path=ledger,
                summary_path=summary,
                now_utc=t0,
            )
            self.assertEqual(s1["open_quotes"], 3)
            self.assertEqual(s1["filled_quotes"], 0)

            # Tick 2 (+10m): Market drops so YES ask crosses 0.59 (YES fills!), while nba-toxic-game hits toxicity 80 (auto-pulls!)
            s2 = update_shadow_mm_book(
                quotes=[],
                live_bbo_by_slug={
                    "prop-kittle-4rec": {"yes_bid": 0.57, "yes_ask": 0.59, "p_fair_yes": 0.58, "toxicity_score": 0},
                    "nba-toxic-game": {"yes_bid": 0.49, "yes_ask": 0.50, "p_fair_yes": 0.54, "toxicity_score": 80},
                },
                ledger_path=ledger,
                summary_path=summary,
                now_utc=t0 + timedelta(minutes=10),
            )
            self.assertEqual(s2["filled_quotes"], 1)
            self.assertEqual(s2["toxic_pulls_avoided"], 1)
            # Filled YES at 59c while mid is 58c -> negative markout (-1.0c adverse selection accurately measured!)
            self.assertAlmostEqual(s2["avg_markout_cents"], -1.0, places=2)

            # Tick 3 (+20m): Market rebounds to 63/65 -> NO ask (=1-0.63=0.37) crosses our NO bid at 0.37! Round-trip completes!
            s3 = update_shadow_mm_book(
                quotes=[],
                live_bbo_by_slug={
                    "prop-kittle-4rec": {"yes_bid": 0.63, "yes_ask": 0.65, "p_fair_yes": 0.64, "toxicity_score": 0},
                },
                ledger_path=ledger,
                summary_path=summary,
                now_utc=t0 + timedelta(minutes=20),
            )
            self.assertEqual(s3["filled_quotes"], 2)
            self.assertEqual(s3["matched_round_trips"], 1)
            self.assertGreater(s3["locked_round_trip_pnl_usd"], 0.0)

            # Verify live inventory skew updates cached quotes on load_latest_mm_payload
            (mm_dir / "mm_quotes_latest.json").write_text(
                '{"generated_utc":"2026-12-15T18:00:00Z","quotes":[{"market_slug":"prop-kittle-4rec","universe":"NFL_PROPS","p_fair_yes":0.61,"sigma_fair":0.03,"yes_bid":0.58,"yes_ask":0.64,"tick":0.01,"toxicity_score":0,"obi":0,"held_net_yes_usd":0,"has_external_anchor":false}]}',
                encoding="utf-8",
            )
            loaded = load_latest_mm_payload(
                mm_dir=mm_dir,
                account_positions=[{"market_slug": "prop-kittle-4rec", "side": "YES", "cost_usd": 200.0}],
            )
            self.assertEqual(loaded["quotes"][0]["held_net_yes_usd"], 200.0)
            self.assertGreater(loaded["quotes"][0]["inventory_skew_cents"], 0.0)

    def test_pm_us_mm_is_strictly_read_only_and_daemon_schedules_mm_scan(self) -> None:
        mm_src = (Path(__file__).resolve().parents[1] / "src" / "betting_analyst" / "pm_us_mm.py").read_text(encoding="utf-8")
        for forbidden in ("pm_us_trade", ".orders.create", ".orders.cancel", "POLYMARKET_SECRET_KEY", "POLYMARKET_LIVE_TRADING"):
            self.assertNotIn(forbidden, mm_src)

        # Verify daemon schedules mm_scan outside Thursday maintenance
        t_tue = datetime(2026, 12, 15, 19, 0, 0, tzinfo=timezone.utc)
        due = decide_due_jobs({"last_morning_grade_date": "2026-12-15", "last_clv_epoch": t_tue.timestamp(), "last_mm_epoch": 0.0}, now_utc=t_tue)
        self.assertIn("mm_scan", due)


if __name__ == "__main__":
    unittest.main()
