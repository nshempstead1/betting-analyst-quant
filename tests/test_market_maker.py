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

        t_tue = datetime(2026, 12, 15, 19, 0, 0, tzinfo=timezone.utc)
        due = decide_due_jobs({"last_morning_grade_date": "2026-12-15", "last_clv_epoch": t_tue.timestamp(), "last_mm_epoch": 0.0}, now_utc=t_tue)
        self.assertIn("mm_scan", due)

    def test_pinnacle_two_way_reverse_line_neutral_swap_and_stale_outlier(self) -> None:
        from betting_analyst.book_edge import evaluate_book_edge_side
        from betting_analyst.sharp_consensus import lookup_sharp_market_prob, parse_sharp_consensus

        events = [
            {
                "home_team": "Los Angeles Chargers",
                "away_team": "San Francisco 49ers",
                "commence_time": "2026-12-18T01:15:00Z",
                "bookmakers": [
                    {
                        "key": "pinnacle",
                        "markets": [
                            {
                                "key": "spreads",
                                "outcomes": [
                                    {"name": "Los Angeles Chargers", "point": 11.5, "price": -120},
                                    {"name": "San Francisco 49ers", "point": -11.5, "price": 107},
                                ],
                            },
                            {
                                "key": "totals",
                                "outcomes": [
                                    {"name": "Over", "point": 42.5, "price": -119},
                                    {"name": "Under", "point": 42.5, "price": -102},
                                ],
                            },
                        ],
                    },
                    {
                        "key": "betonlineag",
                        "markets": [
                            {
                                "key": "spreads",
                                "outcomes": [
                                    {"name": "Los Angeles Chargers", "point": 11.5, "price": -115},
                                    {"name": "San Francisco 49ers", "point": -115, "price": -105},
                                ],
                            },
                            {
                                "key": "totals",
                                "outcomes": [
                                    {"name": "Over", "point": 45.0, "price": -110},
                                    {"name": "Under", "point": 45.0, "price": -110},
                                ],
                            },
                        ],
                    },
                ],
            }
        ]
        smap = parse_sharp_consensus(events, "NFL")
        # Polymarket US convention: yes_is_home=False (YES = SF -11.5, NO = LAC +11.5)
        no_info = lookup_sharp_market_prob(smap, "SF", "LAC", "SPREAD", "NO", line=11.5, yes_is_home=False, event_date="2026-12-17")
        self.assertIsNotNone(no_info)
        self.assertEqual(no_info["pinnacle_side_odds"], -120)
        self.assertEqual(no_info["pinnacle_opp_odds"], 107)
        self.assertEqual(no_info["pinnacle_reverse_mirror_odds"], 120)
        # Opposite side +107 implies 100/207 = 48.31%, so reverse arb ceiling = 1 - 0.4831 = 51.69%
        self.assertAlmostEqual(no_info["pinnacle_reverse_arb_ceiling"], 1.0 - (100.0 / 207.0), places=3)

        # Reverse/neutral-site lookup when away/home are swapped must return the EXACT same side odds!
        yes_swapped = lookup_sharp_market_prob(smap, "LAC", "SF", "SPREAD", "YES", line=-11.5, yes_is_home=False, event_date="2026-12-17")
        self.assertIsNotNone(yes_swapped)
        self.assertEqual(yes_swapped["pinnacle_side_odds"], -120)
        self.assertEqual(yes_swapped["pinnacle_opp_odds"], 107)

        # Stale single-book outlier line: Pinnacle alone at 42.5 while consensus median is 43.75 (gap 1.25 >= 1.0)
        stale_info = lookup_sharp_market_prob(smap, "SF", "LAC", "TOTAL", "NO", line=42.5, yes_is_home=False, event_date="2026-12-17")
        self.assertIsNotNone(stale_info)
        ev_item = evaluate_book_edge_side(
            market={"sport": "NFL", "market_slug": "tsc-nfl-sf-lac-42pt5", "market_type": "TOTAL", "line": 42.5, "yes_bid": 0.57, "yes_ask": 0.58, "tick": 0.01},
            side="NO",
            selection="Under 42.5 (NO)",
            side_bid=0.42,
            price_paid=0.43,
            sharp_info=stale_info,
            snapshot_utc="2026-12-15T19:00:00Z",
        )
        self.assertTrue(ev_item["stale_line_flag"])
        self.assertIn("-102 / Opp -119", ev_item["pinnacle_quote_str"])

    def test_correlated_factor_risk_futures_coherence_2level_ladder_and_hostile_stress(self) -> None:
        from betting_analyst.pm_us_mm import (
            compute_correlated_factor_exposure,
            compute_futures_coherence_map,
            compute_hostile_stress_test,
            extract_market_factors,
        )

        # 1. Correlated Bears portfolio exposure across 4 distinct slugs -> single TEAM:NFL:CHI factor!
        bears_positions = [
            {"market_slug": "tec-nfl-champ-2027-02-14-w-chibea", "side": "YES", "cost_usd": 1250.0},
            {"market_slug": "tec-nfl-nfcchamp-2027-01-31-w-chi", "side": "YES", "cost_usd": 1261.72},
            {"market_slug": "tec-nfl-coty-2027-02-11-w-benjoh", "side": "YES", "cost_usd": 250.0},
            {"market_slug": "aachc-nfl-2027-01-10-4000passyds-calewil", "side": "YES", "cost_usd": 25.99},
        ]
        f_net, f_rows = compute_correlated_factor_exposure(bears_positions)
        self.assertAlmostEqual(f_net["TEAM:NFL:CHI"], 2787.71, places=2)
        self.assertEqual(f_rows[0]["risk_level"], "HIGH")
        # Totals and unrelated NFC single games should NOT inherit CONF:NFC futures skew
        self.assertNotIn("CONF:NFC", extract_market_factors("tsc-nfl-sf-lac-2026-12-17-total-43pt5", event_slug="nfl-sf-lac-2026-12-17"))
        self.assertNotIn("CONF:NFC", extract_market_factors("asc-nfl-mia-gb-2026-12-20-pos-13pt5", event_slug="nfl-mia-gb-2026-12-20"))
        self.assertIn("TEAM:NFL:CHI", extract_market_factors("aec-nfl-chi-det-2026-12-20", event_slug="nfl-chi-det-2026-12-20"))
        self.assertIn("TEAM:NFL:CHI", extract_market_factors("astatc-nfl-passyds-ou-2027-01-10-calewil"))
        self.assertIn("CONF:NFC", extract_market_factors("tec-nfl-nfcchamp-2027-01-31-w-det", event_slug="nfl-nfcchamp-2027-01-31-w"))

        # Correlated skew lowers reservation price even when single-ticker inventory is $0!
        no_corr = compute_avellaneda_stoikov_quotes(p_fair_yes=0.50, sigma_fair=0.04, yes_bid=0.47, yes_ask=0.53, tick=0.01, correlated_yes_usd=0.0)
        hi_corr = compute_avellaneda_stoikov_quotes(p_fair_yes=0.50, sigma_fair=0.04, yes_bid=0.47, yes_ask=0.53, tick=0.01, correlated_yes_usd=2500.0)
        self.assertLess(hi_corr["reservation_yes"], no_corr["reservation_yes"])
        self.assertGreater(hi_corr["correlated_skew_cents"], 0.0)
        # Verify 2-level liquidity ladder (25% L1 touch / 75% L2 deeper)
        self.assertEqual(len(no_corr["two_sided"]["yes_ladder"]), 2)
        self.assertEqual(no_corr["two_sided"]["yes_ladder"][0]["weight_pct"], 25)
        self.assertEqual(no_corr["two_sided"]["yes_ladder"][1]["weight_pct"], 75)
        self.assertLess(no_corr["two_sided"]["yes_ladder"][1]["price"], no_corr["two_sided"]["yes_ladder"][0]["price"])

        # 2. Joint Sum-to-1 Futures Coherence normalizes overpriced 108% book down to 100%
        cands = [
            {"universe": "FUTURES_AWARDS", "event_slug": "nfl-champ", "market_slug": "m1", "yes_bid": 0.44, "yes_ask": 0.46},
            {"universe": "FUTURES_AWARDS", "event_slug": "nfl-champ", "market_slug": "m2", "yes_bid": 0.34, "yes_ask": 0.36},
            {"universe": "FUTURES_AWARDS", "event_slug": "nfl-champ", "market_slug": "m3", "yes_bid": 0.27, "yes_ask": 0.29},
        ]
        coh = compute_futures_coherence_map(cands)
        self.assertAlmostEqual(coh["m1"]["event_overround"], 1.08, places=4)
        self.assertAlmostEqual(sum(v["futures_coherent_yes"] for v in coh.values()), 1.0, places=2)

        # 3. Hostile Go/No-Go Stress Test distinguishes PASS vs FAIL accurately
        good_rows = [{"status": "FILLED", "contracts": 100.0, "unrealized_pnl_usd": 3.0, "markout_cents": 3.0} for _ in range(16)]
        bad_rows = [{"status": "FILLED", "contracts": 100.0, "unrealized_pnl_usd": -1.0, "markout_cents": -1.0} for _ in range(16)]
        self.assertEqual(compute_hostile_stress_test(good_rows)["verdict"], "PASS")
        self.assertEqual(compute_hostile_stress_test(bad_rows)["verdict"], "FAIL")
        self.assertEqual(compute_hostile_stress_test(good_rows[:5])["verdict"], "BUILDING_SAMPLE")

    def test_ws_l2_recorder_queue_depletion_subminute_markouts_and_anti_wall_gate(self) -> None:
        import json

        from betting_analyst.pm_us_ws_recorder import (
            WebSocketShadowTracker,
            load_fresh_ws_books,
            parse_ws_market_data_to_book_metrics,
        )

        # 1. Verify pm_us_ws_recorder.py is strictly read-only (zero order or PrivateWebSocket code)
        ws_src = Path("src/betting_analyst/pm_us_ws_recorder.py").read_text(encoding="utf-8")
        for forbidden in ("orders.create", "orders.cancel", "PrivateWebSocket(", "POLYMARKET_LIVE_TRADING"):
            self.assertNotIn(forbidden, ws_src)

        # 2. Anti-Wall Queue Gate blocks 2-sided spread on crowded 2c book ($10k wall) when not jumping to #1
        crowded = compute_avellaneda_stoikov_quotes(
            p_fair_yes=0.50,
            sigma_fair=0.05,
            yes_bid=0.49,
            yes_ask=0.51,
            tick=0.01,
            has_external_anchor=False,
            yes_top_bid_usd=10000.0,
            no_top_bid_usd=10000.0,
            min_two_sided_capture_cents=1.5,
        )
        self.assertTrue(crowded["wall_blocked"])
        self.assertIsNone(crowded["two_sided"])
        self.assertIn("CROWDED_WALL", crowded["wall_block_reason"])

        # Uncrowded 4c spread with shallow $400 queue passes as UNCROWDED sweet spot
        uncrowded = compute_avellaneda_stoikov_quotes(
            p_fair_yes=0.50,
            sigma_fair=0.02,
            yes_bid=0.48,
            yes_ask=0.52,
            tick=0.01,
            has_external_anchor=False,
            yes_top_bid_usd=400.0,
            no_top_bid_usd=400.0,
        )
        self.assertFalse(uncrowded["wall_blocked"])
        self.assertIsNotNone(uncrowded["two_sided"])
        self.assertTrue(uncrowded["two_sided"]["uncrowded_sweet_spot"])

        # 3. WS L2 message parser + conservative queue depletion + +5s/+30s/+5m markouts + picked-off detection
        with tempfile.TemporaryDirectory() as tmp:
            mm_dir = Path(tmp)
            tracker = WebSocketShadowTracker(mm_dir=mm_dir)
            slug = "asc-nfl-chi-buf-2026-12-19-neg-3pt5"
            t0 = datetime(2026, 12, 15, 20, 0, 0, tzinfo=timezone.utc)

            # Seed one OPEN shadow quote at 49c behind $500 queue ahead
            seed_row = {
                "shadow_id": "mm_ws_test_yes",
                "pair_id": None,
                "posted_utc": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "status": "OPEN",
                "strategy_type": "DIRECTIONAL_MAKER",
                "universe": "GAMES_ALTS",
                "sport": "NFL",
                "market_slug": slug,
                "side": "YES",
                "quote_price": 0.49,
                "contracts": 100.0,
                "notional_usd": 49.0,
                "entry_mid_side": 0.505,
                "is_front_of_queue": False,
                "queue_ahead_usd": 500.0,
                "remaining_queue_ahead_usd": 500.0,
                "traded_through_usd": 0.0,
            }
            (mm_dir / "shadow_mm_ledger.jsonl").write_text(json.dumps(seed_row) + "\n", encoding="utf-8")

            # Initial L2 book at t0: 0.51 bid / 0.53 ask (mid 0.52)
            md0 = {
                "marketData": {
                    "marketSlug": slug,
                    "bids": [{"px": {"value": "0.51"}, "qty": "800"}, {"px": {"value": "0.50"}, "qty": "1200"}],
                    "offers": [{"px": {"value": "0.53"}, "qty": "600"}, {"px": {"value": "0.54"}, "qty": "1500"}],
                    "transactTime": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            }
            parsed = parse_ws_market_data_to_book_metrics(md0, received_utc=t0.strftime("%Y-%m-%dT%H:%M:%SZ"))
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed[1]["book_source"], "WS_L2")
            self.assertAlmostEqual(parsed[1]["yes_top_bid_usd"], 408.0, places=1)
            tracker.on_market_data(md0, now_utc=t0)

            # Trade #1 at t0+10s: $294 (600 shares @ 49c) -> NOT enough to clear $500 queue (must stay OPEN!)
            tr1 = {"trade": {"marketSlug": slug, "price": {"value": "0.49"}, "quantity": {"value": "600"}}}
            tracker.on_trade(tr1, now_utc=t0 + timedelta(seconds=10))
            rows1 = [json.loads(x) for x in (mm_dir / "shadow_mm_ledger.jsonl").read_text().splitlines() if x.strip()]
            self.assertEqual(rows1[0]["status"], "OPEN")
            self.assertAlmostEqual(rows1[0]["remaining_queue_ahead_usd"], 206.0, places=1)

            # Sudden 2.5c adverse drop in L2 mid at t0+20s (0.49 bid / 0.50 ask -> mid 0.495, down 2.5c from 0.52)
            md1 = {
                "marketData": {
                    "marketSlug": slug,
                    "bids": [{"px": {"value": "0.49"}, "qty": "500"}],
                    "offers": [{"px": {"value": "0.50"}, "qty": "500"}],
                }
            }
            tracker.on_market_data(md1, now_utc=t0 + timedelta(seconds=20))

            # Trade #2 at t0+25s: $245 (500 shares @ 49c) -> clears remaining $206 queue -> FILLED & PICKED-OFF!
            tr2 = {"trade": {"marketSlug": slug, "price": {"value": "0.49"}, "quantity": {"value": "500"}}}
            t_fill = t0 + timedelta(seconds=25)
            tracker.on_trade(tr2, now_utc=t_fill)
            rows2 = [json.loads(x) for x in (mm_dir / "shadow_mm_ledger.jsonl").read_text().splitlines() if x.strip()]
            self.assertEqual(rows2[0]["status"], "FILLED")
            self.assertEqual(rows2[0]["fill_reason"], "WS_QUEUE_CLEARED")
            self.assertTrue(rows2[0]["ws_queue_verified"])
            self.assertTrue(rows2[0]["preceded_by_price_move"])

            # L2 updates at +6s (mid 0.48), +35s (mid 0.47), +310s (mid 0.51) stamp exact sub-minute markouts!
            for dt_s, b_px, a_px in ((6, "0.47", "0.49"), (35, "0.46", "0.48"), (310, "0.50", "0.52")):
                tracker.on_market_data(
                    {"marketData": {"marketSlug": slug, "bids": [{"px": {"value": b_px}, "qty": "400"}], "offers": [{"px": {"value": a_px}, "qty": "400"}]}},
                    now_utc=t_fill + timedelta(seconds=dt_s),
                )

            summary = json.loads((mm_dir / "shadow_mm_summary.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(summary["markout_horizons"]["m_5s"], -1.0, places=2)
            self.assertAlmostEqual(summary["markout_horizons"]["m_30s"], -2.0, places=2)
            self.assertAlmostEqual(summary["markout_horizons"]["m_5m"], 2.0, places=2)
            fd = summary["fill_diagnostics"]
            self.assertEqual(fd["yes_fills"], 1)
            self.assertEqual(fd["no_fills"], 0)
            self.assertEqual(fd["ws_queue_verified_fills"], 1)
            self.assertEqual(fd["preceded_by_move_pct"], 100.0)
            self.assertAlmostEqual(fd["net_edge_per_contract_cents"], 2.0, places=2)

            # Flush & reload fresh WS L2 books
            tracker.connected = True
            tracker.flush_books_to_disk(force=True)
            fresh, ws_st = load_fresh_ws_books(ws_books_path=mm_dir / "ws_books_latest.json", now_utc=t_fill + timedelta(seconds=320))
            self.assertIn(slug, fresh)
            self.assertTrue(ws_st["connected"])
            self.assertEqual(ws_st["l2_books_live"], 1)

    def test_smart_execution_advisor_api_rebate_and_split_5050_preview(self) -> None:
        from betting_analyst.pm_us_paper import (
            DEFAULT_TAKER_FEE_THETA,
            polymarket_us_net_api_taker_theta,
            recommend_execution_style,
        )
        from betting_analyst.pm_us_trade import prepare_and_preview_custom_orders

        # 1. Date-aware 70% API taker rebate: active Dec 15, 2026, auto-expires Jan 1, 2027
        net_th_dec, reb_dec = polymarket_us_net_api_taker_theta(now_utc=datetime(2026, 12, 15, 20, 0, tzinfo=timezone.utc))
        self.assertEqual(reb_dec, 0.70)
        self.assertAlmostEqual(net_th_dec, DEFAULT_TAKER_FEE_THETA * 0.30, places=5)
        net_th_jan, reb_jan = polymarket_us_net_api_taker_theta(now_utc=datetime(2027, 1, 1, 0, 1, tzinfo=timezone.utc))
        self.assertEqual(reb_jan, 0.0)
        self.assertAlmostEqual(net_th_jan, DEFAULT_TAKER_FEE_THETA, places=5)

        dec_now = datetime(2026, 12, 15, 20, 0, tzinfo=timezone.utc)
        # 2. Blues scenario: 50c bid / 51c ask (1c spread), 54% fair + positive OBI steam -> TAKE NOW (0.52c net fee!)
        take_adv = recommend_execution_style(
            fair_prob=0.54, ask_price=0.51, maker_price=0.50, spread_cents=1.0, side="YES", obi=0.35, now_utc=dec_now
        )
        self.assertEqual(take_adv["exec_tag"], "TAKE NOW")
        self.assertEqual(take_adv["exec_style"], "ioc")
        self.assertAlmostEqual(take_adv["net_fee_cents"], 0.52, places=2)
        self.assertGreater(take_adv["net_taker_ev_pct"], take_adv["gross_taker_ev_pct"])

        # Moderate edge on 1c spread without steam/wall -> SPLIT 50/50
        split_adv = recommend_execution_style(
            fair_prob=0.53, ask_price=0.51, maker_price=0.50, spread_cents=1.0, side="YES", obi=0.0, now_utc=dec_now
        )
        self.assertEqual(split_adv["exec_tag"], "SPLIT 50/50")
        self.assertEqual(split_adv["exec_style"], "split")

        # Wide 3c spread or thin taker EV -> MAKE #1 ($0 fee)
        make_adv = recommend_execution_style(
            fair_prob=0.515, ask_price=0.51, maker_price=0.50, spread_cents=1.0, side="YES", obi=0.0, now_utc=dec_now
        )
        self.assertEqual(make_adv["exec_tag"], "MAKE #1")
        self.assertEqual(make_adv["exec_style"], "maker")

        # 3. Split 50/50 custom order preview expands 1 bet into 1 IOC leg + 1 $0-fee GTC Maker leg (fake client only!)
        class _FakeAcct:
            def balances(self, *_a, **_kw):
                return {"balances": [{"currentBalance": 500.0, "buyingPower": 500.0, "openOrders": 0.0}]}
        class _FakePortfolio:
            def positions(self, *_a, **_kw):
                return {"positions": {}}
        class _FakeMarkets:
            def retrieve_by_slug(self, slug):
                return {"market": {"slug": slug, "status": "MARKET_STATUS_OPEN", "orderPriceMinTickSize": "0.01", "minimumTradeQty": "1", "question": "Blues ML"}}
            def bbo(self, slug):
                return {"marketData": {"bestBid": {"value": "0.50"}, "bestAsk": {"value": "0.51"}}}
        class _FakeOrders:
            def list(self, *_a, **_kw):
                return {"orders": []}
            def preview(self, payload):
                return {"order": {**payload, "state": "ORDER_STATE_PENDING_NEW"}}
        class _FakeClient:
            account = _FakeAcct()
            portfolio = _FakePortfolio()
            markets = _FakeMarkets()
            orders = _FakeOrders()

        with tempfile.TemporaryDirectory() as tmp:
            res = prepare_and_preview_custom_orders(
                client=_FakeClient(),
                items=[{"market_slug": "aec-nhl-stl-dal-2026-12-15", "side": "YES", "stake_usd": 100.0, "selection": "STL ML"}],
                order_style="split",
                audit_path=Path(tmp) / "audit.jsonl",
            )
            self.assertEqual(len(res["orders"]), 2)
            self.assertFalse(res["orders"][0]["post_only"])
            self.assertEqual(res["orders"][0]["tif"], "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL")
            self.assertTrue(res["orders"][1]["post_only"])
            self.assertEqual(res["orders"][1]["tif"], "TIME_IN_FORCE_GOOD_TILL_CANCEL")
            self.assertGreater(res["total_max_gross_fee"], 0.0)
            self.assertLess(res["est_net_fee_after_rebate"], res["total_max_gross_fee"])

    def test_direct_pinnacle_arcadia_merge_and_mm_no_flip(self) -> None:
        import json

        from betting_analyst.book_edge import evaluate_book_edge_side
        from betting_analyst.pm_us_mm import _load_local_anchors
        from betting_analyst.sharp_consensus import (
            lookup_sharp_market_prob,
            merge_direct_pinnacle_into_consensus,
            parse_pinnacle_direct_to_consensus,
        )

        # 1. Direct Pinnacle Arcadia parser: -100 -> +100, alt lines included, isLive/parentId/team-totals excluded
        matchups = [
            {
                "id": 1001,
                "type": "matchup",
                "parentId": None,
                "isLive": False,
                "startTime": "2026-12-16T01:10:00Z",
                "participants": [
                    {"alignment": "home", "name": "Cleveland Cavaliers"},
                    {"alignment": "away", "name": "San Antonio Spurs"},
                ],
            },
            # Live matchup must be excluded
            {
                "id": 1002,
                "type": "matchup",
                "parentId": None,
                "isLive": True,
                "startTime": "2026-12-15T20:00:00Z",
                "participants": [
                    {"alignment": "home", "name": "Boston Celtics"},
                    {"alignment": "away", "name": "Miami Heat"},
                ],
            },
            # Child prop/special matchup (parentId != None) must be excluded
            {
                "id": 1003,
                "type": "matchup",
                "parentId": 1001,
                "isLive": False,
                "startTime": "2026-12-16T01:10:00Z",
                "participants": [
                    {"alignment": "home", "name": "Cleveland Cavaliers"},
                    {"alignment": "away", "name": "San Antonio Spurs"},
                ],
            },
        ]
        markets = [
            # Full-game ML
            {"matchupId": 1001, "period": 0, "status": "open", "type": "moneyline", "side": None, "isAlternate": False,
             "prices": [{"designation": "home", "price": 185}, {"designation": "away", "price": -214}]},
            # Main spread
            {"matchupId": 1001, "period": 0, "status": "open", "type": "spread", "side": None, "isAlternate": False,
             "prices": [{"designation": "home", "points": 5.5, "price": -108}, {"designation": "away", "points": -5.5, "price": -105}]},
            # Alternate spread
            {"matchupId": 1001, "period": 0, "status": "open", "type": "spread", "side": None, "isAlternate": True,
             "prices": [{"designation": "home", "points": 4.5, "price": 105}, {"designation": "away", "points": -4.5, "price": -120}]},
            # Total with Pinnacle -100 even-money quirk -> must normalize to +100!
            {"matchupId": 1001, "period": 0, "status": "open", "type": "total", "side": None, "isAlternate": False,
             "prices": [{"designation": "over", "points": 223.5, "price": -100}, {"designation": "under", "points": 223.5, "price": -114}]},
            # Team total (side != None) -> MUST be excluded!
            {"matchupId": 1001, "period": 0, "status": "open", "type": "total", "side": "home", "isAlternate": False,
             "prices": [{"designation": "over", "points": 110.5, "price": -110}, {"designation": "under", "points": 110.5, "price": -110}]},
            # 1st half (period != 0) -> MUST be excluded!
            {"matchupId": 1001, "period": 1, "status": "open", "type": "total", "side": None, "isAlternate": False,
             "prices": [{"designation": "over", "points": 112.5, "price": -110}, {"designation": "under", "points": 112.5, "price": -110}]},
        ]
        direct_map = parse_pinnacle_direct_to_consensus(matchups, markets, sport="NBA", fetched_utc="2026-12-15T20:10:00Z")
        self.assertEqual(list(direct_map.keys()), [("SAS", "CLE")])
        rec = direct_map[("SAS", "CLE")]
        self.assertEqual(rec["ml_pinnacle_away_odds"], -214)
        self.assertEqual(rec["ml_pinnacle_home_odds"], 185)
        self.assertIn(5.5, rec["spreads"])
        self.assertIn(4.5, rec["spreads"])  # alt spread captured!
        self.assertIn(223.5, rec["totals"])
        self.assertNotIn(110.5, rec["totals"])  # team total excluded!
        self.assertNotIn(112.5, rec["totals"])  # 1H total excluded!
        self.assertEqual(rec["totals"][223.5]["pinnacle_over_odds"], 100)  # -100 normalized to +100!
        self.assertEqual(rec["totals"][223.5]["pinnacle_under_odds"], -114)

        # 2. Merge direct Pinnacle over stale Odds API cache -> fresh direct Pinnacle overrides & keeps dispersion
        stale_base = {
            ("SAS", "CLE"): {
                "away_team": "SAS",
                "home_team": "CLE",
                "commence_time": "2026-12-16T01:10:00Z",
                "ml_home_prob": 0.40,
                "ml_pinnacle_home_prob": 0.40,
                "ml_pinnacle_home_odds": 145,
                "ml_pinnacle_away_odds": -165,
                "ml_book_dispersion": 0.015,
                "ml_books": ["onexbet", "pinnacle"],
                "ml_has_tier1": True,
                "spreads": {},
                "totals": {
                    223.5: {
                        "over_prob": 0.505,
                        "pinnacle_prob": 0.509,
                        "pinnacle_over_odds": -109,
                        "pinnacle_under_odds": -105,
                        "book_dispersion": 0.012,
                        "line_gap_vs_consensus": 0.0,
                        "consensus_median_line": 223.5,
                        "books": ["onexbet", "pinnacle"],
                        "has_tier1": True,
                    }
                },
            }
        }
        merged = merge_direct_pinnacle_into_consensus(stale_base, direct_map)
        lu = lookup_sharp_market_prob(merged, "SAS", "CLE", "TOTAL", "YES", line=223.5, yes_is_home=False)
        self.assertIsNotNone(lu)
        self.assertTrue(lu["pinnacle_direct"])
        self.assertEqual(lu["pinnacle_side_odds"], 100)  # fresh Over +100 replaced stale -109!
        self.assertEqual(lu["pinnacle_opp_odds"], -114)
        self.assertAlmostEqual(lu["book_dispersion"], 0.012, places=4)  # dispersion preserved!
        # Alt spread +4.5 also available via merged map!
        lu_alt = lookup_sharp_market_prob(merged, "SAS", "CLE", "SPREAD", "YES", line=4.5, yes_is_home=False)
        self.assertIsNotNone(lu_alt)
        self.assertEqual(lu_alt["pinnacle_side_odds"], -120)

        # 3. Stale non-Pinnacle half-point soft book MUST be flagged stale; direct Pinnacle alt MUST NOT
        base_mkt = {
            "sport": "NCAAB", "event_slug": "cbb-test", "event_date": "2026-12-15", "market_slug": "asc-cbb-test",
            "market_type": "SPREAD", "line": 18.5, "away_team": "Stony Brook", "home_team": "Ohio State",
            "yes_bid": 0.48, "yes_ask": 0.50, "tick": 0.01, "min_qty": 0.01,
        }
        soft_ev = evaluate_book_edge_side(
            market=base_mkt, side="YES", selection="Stony Brook +18.5 (YES)", side_bid=0.48, price_paid=0.50,
            sharp_info={"sharp_prob": 0.53, "pinnacle_prob": None, "books": ["sport888", "onexbet"], "has_tier1": False, "line_gap_vs_consensus": 0.5, "consensus_median_line": 19.0},
            snapshot_utc="2026-12-15T20:10:00Z",
        )
        self.assertTrue(soft_ev["stale_line_flag"])
        pin_ev = evaluate_book_edge_side(
            market=base_mkt, side="YES", selection="Stony Brook +18.5 (YES)", side_bid=0.48, price_paid=0.50,
            sharp_info={"sharp_prob": 0.53, "pinnacle_prob": 0.53, "pinnacle_direct": True, "pinnacle_side_odds": -115, "pinnacle_opp_odds": -101, "books": ["pinnacle"], "has_tier1": True, "line_gap_vs_consensus": 0.5, "consensus_median_line": 19.0},
            snapshot_utc="2026-12-15T20:10:00Z",
        )
        self.assertFalse(pin_ev["stale_line_flag"])

        # 4. Market Maker _load_local_anchors MUST flip pinnacle_side_odds <-> pinnacle_opp_odds when side == NO!
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "reports"
            ldir = Path(tmp) / "ledgers"
            rdir.mkdir()
            ldir.mkdir()
            # Book edge play is on CLE ML (NO side: +185, Opp SAS YES: -214), book_fair_prob for NO = 0.338
            (rdir / "book_edge_latest.json").write_text(
                json.dumps({
                    "generated_utc": "2026-12-15T20:10:00Z",
                    "plays": [{
                        "market_slug": "aec-nba-sa-cle-2026-12-15",
                        "side": "NO",
                        "selection": "CLE ML (NO)",
                        "book_fair_prob": 0.338,
                        "has_pinnacle": True,
                        "pinnacle_direct": True,
                        "pinnacle_fetched_utc": "2026-12-15T20:09:30Z",
                        "pinnacle_side_odds": 185,
                        "pinnacle_opp_odds": -214,
                        "pinnacle_quote_str": "+185 / Opp -214",
                        "book_label": "Pinnacle",
                    }],
                }),
                encoding="utf-8",
            )
            sharp_by_slug, _ = _load_local_anchors(ledger_dir=ldir, reports_dir=rdir, now_utc=datetime(2026, 12, 15, 20, 10, 0, tzinfo=timezone.utc))
            anc = sharp_by_slug["aec-nba-sa-cle-2026-12-15"]
            # YES is SAS (favorite -214, 66.2%) -> PinRaw MUST be "-214 / Opp +185", NEVER "+185 / Opp -214"!
            self.assertAlmostEqual(anc["sharp_prob_yes"], 0.662, places=3)
            self.assertEqual(anc["pinnacle_quote_str"], "-214 / Opp +185")
            self.assertAlmostEqual(anc["feed_age_min"], 0.5, places=1)

    def test_order_book_fill_prob_volume_scoring_and_locked_ledger(self) -> None:
        from betting_analyst.best_value import rank_pure_model_plays, score_pure_model_play
        from betting_analyst.pm_us_paper import (
            _load_ledger,
            _save_ledger,
            estimate_maker_fill_prob,
            recommend_execution_style,
        )

        dec_now = datetime(2026, 12, 16, 18, 0, tzinfo=timezone.utc)

        # 1. Low-volume market ($120 traded, $150 queue ahead) -> LOW fill prob, switches to TAKE NOW when taker EV is positive
        low_fill = estimate_maker_fill_prob(
            side_bid=0.44, side_ask=0.45, maker_price=0.44, spread_cents=1.0,
            market_volume_usd=120.0, top3_book_depth_usd=650.0, top_ask_usd=500.0,
            queue_ahead_usd=150.0, hours_to_start=4.0, order_size_usd=75.0,
        )
        self.assertLess(low_fill["maker_fill_prob"], 0.30)
        self.assertIn(low_fill["fill_prob_label"], {"LOW", "VERY LOW"})
        self.assertEqual(low_fill["book_quality"], "ILLIQUID")

        adv_take = recommend_execution_style(
            fair_prob=0.51, ask_price=0.45, maker_price=0.44, spread_cents=1.0, side="YES",
            side_bid=0.44, market_volume_usd=120.0, top3_book_depth_usd=650.0,
            top_ask_usd=500.0, queue_ahead_usd=150.0, hours_to_start=4.0, now_utc=dec_now,
        )
        self.assertEqual(adv_take["exec_tag"], "TAKE NOW")
        self.assertEqual(adv_take["exec_style"], "ioc")
        self.assertLess(adv_take["fill_adj_maker_ev_pct"], adv_take["net_taker_ev_pct"])

        # 2. Dead-volume market with thin/negative taker EV -> flagged LOW FILL (never phantom MAKE #1)
        adv_dead = recommend_execution_style(
            fair_prob=0.455, ask_price=0.45, maker_price=0.44, spread_cents=1.0, side="YES",
            side_bid=0.44, market_volume_usd=60.0, top3_book_depth_usd=450.0,
            top_ask_usd=28.0, queue_ahead_usd=120.0, hours_to_start=4.0, now_utc=dec_now,
        )
        self.assertEqual(adv_dead["exec_tag"], "LOW FILL")
        self.assertTrue(adv_dead["thin_ask_warning"])

        # 3. Liquid market ($18k vol) stepping to #1 front-of-queue on 2c spread -> HIGH fill prob & beats low-vol play in value_score
        liq_fill = estimate_maker_fill_prob(
            side_bid=0.43, side_ask=0.45, maker_price=0.44, spread_cents=2.0,
            market_volume_usd=18000.0, top3_book_depth_usd=5200.0, top_ask_usd=900.0,
            queue_ahead_usd=1200.0, hours_to_start=6.0, order_size_usd=75.0,
        )
        self.assertTrue(liq_fill["is_front_of_queue"])
        self.assertEqual(liq_fill["effective_queue_ahead_usd"], 0.0)
        self.assertGreaterEqual(liq_fill["maker_fill_prob"], 0.70)
        self.assertEqual(liq_fill["book_quality"], "DEEP")

        base_play = {
            "trade_id": "t_liq",
            "sport": "NCAAB",
            "model_version": "ncaab_v8",
            "event_slug": "cbb-a-b-2026-12-16",
            "event_date": "2026-12-16",
            "start_time": "2099-12-16T23:00:00Z",
            "market_slug": "tsc-cbb-a-b-2026-12-16-140pt5",
            "market_type": "TOTAL",
            "side": "YES",
            "selection": "Over 140.5 (YES)",
            "price_paid": 0.45,
            "side_bid": 0.43,
            "maker_bid_price": 0.44,
            "market_mid_prob": 0.44,
            "raw_model_prob": 0.51,
            "model_uncertainty": 0.02,
            "spread_cents": 2.0,
            "top3_book_depth_usd": 3500.0,
            "top_ask_usd": 800.0,
            "queue_ahead_usd": 0.0,
            "market_volume_usd": 15000.0,
            "status": "PENDING",
        }
        s_liq = score_pure_model_play(base_play)
        s_dead = score_pure_model_play({**base_play, "trade_id": "t_dead", "market_volume_usd": 50.0, "top_ask_usd": 30.0, "side_bid": 0.44, "queue_ahead_usd": 200.0})
        self.assertGreater(s_liq["value_score"], s_dead["value_score"] + 10.0)
        self.assertGreater(s_liq["fill_adj_maker_ev_pct"], s_dead["fill_adj_maker_ev_pct"] * 2.0)

        # Dead-volume maker-only play must be filtered out by rank_pure_model_plays
        phantom_maker = {
            **base_play,
            "trade_id": "t_phantom",
            "maker_only_spread": True,
            "raw_model_prob": 0.468,  # negative/thin taker EV, ~6% raw maker EV
            "side_bid": 0.44,
            "maker_bid_price": 0.44,
            "price_paid": 0.45,
            "spread_cents": 1.0,
            "market_volume_usd": 45.0,
            "queue_ahead_usd": 250.0,
        }
        ranked = rank_pure_model_plays([phantom_maker], exclude_started=False)
        self.assertEqual(len(ranked), 0)

        # 4. Concurrency-safe _save_ledger preserves on-disk rows appended by another process
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "test_ledger.jsonl"
            _save_ledger(lp, [{"trade_id": "row_1", "status": "PENDING"}, {"trade_id": "row_2_concurrent", "status": "PENDING"}])
            # Stale writer only had row_1 in memory -> saving must NOT delete row_2_concurrent!
            _save_ledger(lp, [{"trade_id": "row_1", "status": "PENDING", "closing_yes_ask": 0.46}])
            loaded = _load_ledger(lp)
            ids = {r["trade_id"] for r in loaded}
            self.assertEqual(ids, {"row_1", "row_2_concurrent"})

    def test_projection_vs_line_and_score_errors(self) -> None:
        from betting_analyst.best_value import compute_projection_vs_line, score_pure_model_play

        # 1. Total Over: Alabama St. Over 137.5 with Sim 68.3-76.9 -> Proj 145.2 vs 137.5 · +7.7
        over_rec = {
            "sport": "NCAAB",
            "market_type": "TOTAL",
            "selection": "Over 137.5 (YES)",
            "side": "YES",
            "line": 137.5,
            "away_team": "Alabama State",
            "home_team": "Memphis",
            "sim_away_score": 68.3,
            "sim_home_score": 76.9,
            "actual_away_score": 65.0,
            "actual_home_score": 78.0,
        }
        p_over = compute_projection_vs_line(over_rec)
        self.assertEqual(p_over["proj_value"], 145.2)
        self.assertEqual(p_over["proj_line"], 137.5)
        self.assertEqual(p_over["proj_gap"], 7.7)
        self.assertEqual(p_over["proj_vs_line"], "Proj 145.2 vs 137.5")
        self.assertEqual(p_over["proj_display"], "Proj 145.2 vs 137.5 · +7.7")
        # Actual total = 143.0, sim total = 145.2 -> total_proj_error = +2.2
        self.assertEqual(p_over["total_proj_error"], 2.2)
        # Sim home margin = +8.6, actual home margin = +13.0 -> margin_proj_error = -4.4
        self.assertEqual(p_over["margin_proj_error"], -4.4)

        # 2. Total Under: Proj 159.7 vs 163.5 -> +3.8 gap favoring Under
        under_rec = {
            "sport": "NCAAB",
            "market_type": "TOTAL",
            "selection": "Under 163.5 (NO)",
            "side": "NO",
            "line": 163.5,
            "sim_away_score": 78.0,
            "sim_home_score": 81.7,
        }
        p_under = compute_projection_vs_line(under_rec)
        self.assertEqual(p_under["proj_gap"], 3.8)
        self.assertEqual(p_under["proj_display"], "Proj 159.7 vs 163.5 · +3.8")

        # 3. Spread underdog: SAC +13.5 (away), sim 106.1 - 118.0 -> fair +11.9 vs +13.5 · +1.6
        dog_rec = {
            "sport": "NBA",
            "market_type": "SPREAD",
            "selection": "SAC +13.5 (NO)",
            "side": "NO",
            "line": 13.5,
            "away_team": "SAC",
            "home_team": "BOS",
            "sim_away_score": 106.1,
            "sim_home_score": 118.0,
        }
        p_dog = compute_projection_vs_line(dog_rec)
        self.assertEqual(p_dog["proj_value"], 11.9)
        self.assertEqual(p_dog["proj_line"], 13.5)
        self.assertEqual(p_dog["proj_gap"], 1.6)
        self.assertEqual(p_dog["proj_display"], "Proj +11.9 vs +13.5 · +1.6")

        # 4. Spread favorite: OKC -27.5 (home), sim 90.0 - 121.8 -> fair -31.8 vs -27.5 · +4.3
        fav_rec = {
            "sport": "NBA",
            "market_type": "SPREAD",
            "selection": "OKC -27.5 (YES)",
            "side": "YES",
            "line": -27.5,
            "away_team": "WAS",
            "home_team": "OKC",
            "sim_away_score": 90.0,
            "sim_home_score": 121.8,
        }
        p_fav = compute_projection_vs_line(fav_rec)
        self.assertEqual(p_fav["proj_value"], -31.8)
        self.assertEqual(p_fav["proj_line"], -27.5)
        self.assertEqual(p_fav["proj_gap"], 4.3)
        self.assertEqual(p_fav["proj_display"], "Proj -31.8 vs -27.5 · +4.3")

        # 5. Moneyline: DET ML (away), sim 114.2 - 108.0 -> Proj +6.2 margin
        ml_rec = {
            "sport": "NBA",
            "market_type": "ML",
            "selection": "DET ML (YES)",
            "side": "YES",
            "away_team": "DET",
            "home_team": "CHI",
            "sim_away_score": 114.2,
            "sim_home_score": 108.0,
        }
        p_ml = compute_projection_vs_line(ml_rec)
        self.assertEqual(p_ml["proj_gap"], 6.2)
        self.assertEqual(p_ml["proj_display"], "Proj +6.2 vs PK · +6.2")

        # 6. NFL Player Prop: proj_mean 74.3 vs 65 -> +9.3
        prop_rec = {
            "sport": "NFL_PROPS",
            "market_type": "RUSH_YDS",
            "selection": "B. Tuten RUSH_YDS >=65 (YES)",
            "side": "YES",
            "line": 65.0,
            "proj_mean": 74.3,
        }
        p_prop = compute_projection_vs_line(prop_rec)
        self.assertEqual(p_prop["proj_gap"], 9.3)
        self.assertEqual(p_prop["proj_display"], "Proj 74.3 vs 65 · +9.3")

        # 7. score_pure_model_play attaches proj_display and proj_gap
        scored = score_pure_model_play({
            **over_rec,
            "trade_id": "t_proj",
            "model_version": "ncaab_v8",
            "event_slug": "cbb-alst-mem-2026-12-16",
            "event_date": "2026-12-16",
            "market_slug": "tsc-cbb-alst-mem-2026-12-16-137pt5",
            "price_paid": 0.52,
            "maker_bid_price": 0.51,
            "raw_model_prob": 0.6426,
            "status": "PENDING",
        })
        self.assertEqual(scored["proj_display"], "Proj 145.2 vs 137.5 · +7.7")
        self.assertEqual(scored["proj_gap"], 7.7)

    def test_dashboard_edge_clarity_sorting_and_model_tracking(self) -> None:
        import re
        import subprocess
        from betting_analyst.dashboard import DASHBOARD_HTML

        # Verify all required Plays board & Model Tracking controls exist
        for marker in [
            "At my bid",
            "Fill now",
            "edge_dash_prefs_v1",
            "bv-group",
            "bv-min-edge",
            "toggleSort",
            "Model Tracking",
            "tr-model",
            "tr-sport",
            "tr-btype",
            "tr-date",
            "cal-chart",
            "edge-bucket-tbl",
            "proj-acc-tbl",
            "nt-trade",
            "tab-trade",
            "trd-book-grid",
            "trd-fee-box",
            "previewTradeTicket",
            "loadTradeBook",
            "mm-book-filter",
            "GHOST BOOK",
            "/manifest.webmanifest",
            "/apple-touch-icon.png",
            "mob-nav",
            "btn-install-pwa",
            "navigator.serviceWorker.register",
            "openClaudePlay",
            "previewClaudeOrder",
            "sortTable",
            "openRow",
            "mn-positions",
            "nt-claude",
            "gmBook",
        ]:
            self.assertIn(marker, DASHBOARD_HTML, f"Missing marker in DASHBOARD_HTML: {marker}")

        import json
        from betting_analyst.dashboard import PWA_MANIFEST_JSON, PWA_SERVICE_WORKER_JS, _render_pwa_png_icon
        mf = json.loads(PWA_MANIFEST_JSON)
        self.assertEqual(mf["display"], "standalone")
        self.assertIn("/api/", PWA_SERVICE_WORKER_JS)
        png192 = _render_pwa_png_icon(192)
        self.assertTrue(png192.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(png192), 200)

        # Verify inline JS parses cleanly and 1-decimal rounding reconciles 64.26% - 51.0% = +13.3% (not +13.2%)
        m = re.search(r"<script>(.*?)</script>", DASHBOARD_HTML, re.S)
        self.assertIsNotNone(m)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(m.group(1))
            js_path = f.name
        try:
            chk = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"JS syntax error: {chk.stderr}")
            # Verify exact reconciliation logic matching _rowMetrics
            rec_chk = subprocess.run(
                [
                    "node",
                    "-e",
                    "const _r1=x=>Math.round(x*10)/10; const f=_r1(0.6426*100); const p=_r1(0.5104*100); const e=_r1(f-p); if (f!==64.3 || p!==51.0 || e!==13.3) process.exit(1);",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rec_chk.returncode, 0)
        finally:
            Path(js_path).unlink(missing_ok=True)

    def test_ghost_book_gate_blocks_paper_thin_and_unverified_books(self) -> None:
        from betting_analyst.pm_us_mm import evaluate_ghost_book

        # 1. Saquon Barkley ghost book: verified L2 with $0.75 bid depth, $43 ask depth, 0 shares traded -> BLOCKED
        g1, r1 = evaluate_ghost_book(
            book_verified=True,
            has_external_anchor=False,
            bid_depth_top3_usd=0.75,
            ask_depth_top3_usd=42.78,
            total_depth_top3_usd=43.53,
            shares_traded=0.0,
        )
        self.assertTrue(g1)
        self.assertIn("GHOST_BOOK", r1 or "")

        # 2. Unverified + unanchored book -> BLOCKED
        g2, r2 = evaluate_ghost_book(book_verified=False, has_external_anchor=False)
        self.assertTrue(g2)
        self.assertIn("UNVERIFIED_UNANCHORED", r2 or "")

        # 3. Verified deep real book (e.g., McCaffrey $1,438 depth across both sides) -> ALLOWED
        g3, r3 = evaluate_ghost_book(
            book_verified=True,
            has_external_anchor=False,
            bid_depth_top3_usd=620.0,
            ask_depth_top3_usd=818.0,
            total_depth_top3_usd=1438.0,
            shares_traded=350.0,
        )
        self.assertFalse(g3)
        self.assertIsNone(r3)

        # 4. External Pinnacle/Futures anchor on unverified event BBO -> ALLOWED
        g4, r4 = evaluate_ghost_book(book_verified=False, has_external_anchor=True)
        self.assertFalse(g4)
        self.assertIsNone(r4)

    def test_reset_watch_window_snapshot_and_trade_ui(self) -> None:
        from betting_analyst.dashboard import (
            DASHBOARD_HTML,
            _fetch_reset_watch_snapshot,
            compute_thu_reset_window,
        )

        # 1. Normal Wed afternoon -> Thu 8:00 AM EST (13:00 UTC)
        w_wed = compute_thu_reset_window(datetime(2026, 12, 16, 22, 45, 0, tzinfo=timezone.utc))
        self.assertEqual(w_wed["phase"], "normal")
        self.assertEqual(w_wed["next_reopen_utc"], "2026-12-17T13:00:00Z")

        # 2. Inside Thu 6:00-8:00 AM EST maintenance window (7:30 AM EST = 12:30 UTC)
        w_maint = compute_thu_reset_window(datetime(2026, 12, 17, 12, 30, 0, tzinfo=timezone.utc))
        self.assertEqual(w_maint["phase"], "maintenance")
        self.assertEqual(w_maint["seconds_to_reopen"], 1800)

        # 3. Fresh reopen window (Thu 8:05 AM EST = 13:05 UTC)
        w_fresh = compute_thu_reset_window(datetime(2026, 12, 17, 13, 5, 0, tzinfo=timezone.utc))
        self.assertEqual(w_fresh["phase"], "fresh_reopen")

        # 4. Parallel reset watch snapshot detects empty queue, spread gap, and bid imbalance
        fake_books = {
            "tec-nfl-champ-2027-02-14-w-chibea": {
                "ok": True,
                "market_slug": "tec-nfl-champ-2027-02-14-w-chibea",
                "title": "Bears Super Bowl 2027",
                "status": "MARKET_STATUS_OPEN",
                "tick": 0.01,
                "checked_utc": "2026-12-17T13:00:05Z",
                "yes_bid": 0.09,
                "yes_ask": 0.10,
                "spread_cents": 1.0,
                "yes_bids": [{"price": 0.09, "contracts": 10.0, "usd": 0.90}],
                "yes_asks": [{"price": 0.10, "contracts": 500.0, "usd": 50.0}],
            },
            "tec-nfl-nfcchamp-2027-01-31-w-chi": {
                "ok": True,
                "market_slug": "tec-nfl-nfcchamp-2027-01-31-w-chi",
                "title": "Bears NFC Champ 2027",
                "status": "MARKET_STATUS_OPEN",
                "tick": 0.01,
                "checked_utc": "2026-12-17T13:00:05Z",
                "yes_bid": 0.16,
                "yes_ask": 0.18,
                "spread_cents": 2.0,
                "yes_bids": [{"price": 0.16, "contracts": 4000.0, "usd": 640.0}],
                "yes_asks": [{"price": 0.18, "contracts": 1000.0, "usd": 180.0}],
            },
        }
        snap = _fetch_reset_watch_snapshot(
            ["tec-nfl-champ-2027-02-14-w-chibea", "tec-nfl-nfcchamp-2027-01-31-w-chi"],
            book_fetcher=lambda s: fake_books[s],
            now_utc=datetime(2026, 12, 17, 13, 0, 5, tzinfo=timezone.utc),
        )
        self.assertTrue(snap["ok"])
        self.assertEqual(snap["reset_window"]["phase"], "fresh_reopen")
        m_sb, m_nfc = snap["markets"]
        self.assertTrue(m_sb["empty_bid_queue"])
        self.assertIsNone(m_sb["gap_tick_bid"])
        self.assertFalse(m_nfc["empty_bid_queue"])
        self.assertEqual(m_nfc["gap_tick_bid"], 0.17)
        self.assertEqual(m_nfc["bid_imbalance_pct"], 80.0)

        # 4b. Transient L2 failure (book_ok=False) must NEVER falsely trigger empty_bid_queue
        snap_err = _fetch_reset_watch_snapshot(
            ["aec-nfl-chi-buf-2026-12-19"],
            book_fetcher=lambda s: {
                "ok": True,
                "book_ok": False,
                "market_slug": s,
                "yes_bid": 0.41,
                "yes_ask": 0.4125,
                "yes_bids": [],
                "yes_asks": [],
            },
            now_utc=datetime(2026, 12, 16, 22, 50, 0, tzinfo=timezone.utc),
        )
        m_err = snap_err["markets"][0]
        self.assertFalse(m_err["book_ok"])
        self.assertFalse(m_err["empty_bid_queue"])
        self.assertIsNone(m_err["best_bid_qty"])

        # 5. Dashboard HTML wires Reset Watch Strip strictly as human-confirmed prefill
        for marker in (
            'id="rw-panel"',
            'id="rw-clock-pill"',
            'id="rw-cards"',
            "/api/market/reset_watch",
            "prefillResetWatchOrder",
            "addCurrentMarketToResetWatch",
        ):
            self.assertIn(marker, DASHBOARD_HTML)

    def test_live_bbo_overlay_and_stale_pinnacle_moved_line_clearing(self) -> None:
        import json

        from betting_analyst.best_value import score_best_value_play
        from betting_analyst.book_edge import enrich_model_plays_with_cached_pinnacle
        from betting_analyst.dashboard import (
            _overlay_live_bbo_on_book_edge,
            _overlay_live_bbo_on_pending_plays,
        )

        # 1. Historical pending row from 17:20Z at 39c/40c gets overlaid with live 23:00Z 37c/38c BBO without mutating original
        orig = {
            "trade_id": "ncaab_v8__tsc-cbb-dart-templ-2026-12-16-152pt5__YES",
            "sport": "NCAAB",
            "market_slug": "tsc-cbb-dart-templ-2026-12-16-152pt5",
            "event_slug": "cbb-dart-templ-2026-12-16",
            "event_date": "2026-12-16",
            "away_team": "Dartmouth",
            "home_team": "Temple",
            "market_type": "TOTAL",
            "line": 152.5,
            "side": "YES",
            "selection": "Over 152.5 (YES)",
            "price_paid": 0.40,
            "maker_bid_price": 0.39,
            "side_bid": 0.39,
            "market_mid_prob": 0.395,
            "raw_model_prob": 0.5425,
            "sharp_prob": 0.4281,
            "sharp_has_tier1": True,
            "tick": 0.01,
            "snapshot_utc": "2026-12-16T17:20:34Z",
            "status": "PENDING",
        }
        overlaid = _overlay_live_bbo_on_pending_plays(
            [orig],
            live_bbo_map={
                "tsc-cbb-dart-templ-2026-12-16-152pt5": {
                    "yes_bid": 0.37,
                    "yes_ask": 0.38,
                    "checked_utc": "2026-12-16T23:00:09Z",
                }
            },
        )
        # Original historical ledger entry stays intact for CLV/grading
        self.assertEqual(orig["price_paid"], 0.40)
        self.assertNotIn("closing_yes_ask", orig)

        scored = score_best_value_play(overlaid[0])
        self.assertAlmostEqual(scored["price_paid"], 0.38, places=4)
        self.assertAlmostEqual(scored["maker_bid_price"], 0.37, places=4)
        self.assertEqual(scored["live_quote_utc"], "2026-12-16T23:00:09Z")
        self.assertEqual(scored["entry_snapshot_utc"], "2026-12-16T17:20:34Z")

        # 2. Book Edge overlay recomputes live prices and EV
        be_row = {
            "market_slug": "tsc-cbb-dart-templ-2026-12-16-148pt5",
            "side": "YES",
            "tick": 0.01,
            "price_paid": 0.49,
            "maker_bid_price": 0.48,
            "book_fair_prob": 0.5092,
            "snapshot_utc": "2026-12-16T21:49:34Z",
        }
        be_live = _overlay_live_bbo_on_book_edge(
            [be_row],
            live_bbo_map={
                "tsc-cbb-dart-templ-2026-12-16-148pt5": {
                    "yes_bid": 0.47,
                    "yes_ask": 0.48,
                    "checked_utc": "2026-12-16T23:00:09Z",
                }
            },
        )[0]
        self.assertAlmostEqual(be_live["price_paid"], 0.48, places=4)
        self.assertAlmostEqual(be_live["maker_bid_price"], 0.47, places=4)
        self.assertEqual(be_live["live_quote_utc"], "2026-12-16T23:00:09Z")

        # 3. When Pinnacle moves its total from 152.5 to 148.5, stale sharp_prob is cleared and pinnacle_line_moved flagged
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp)
            pinnacle_direct = {
                "fetched_utc": "2026-12-16T22:55:00Z",
                "matchups": [
                    {
                        "id": 999,
                        "type": "matchup",
                        "parentId": None,
                        "isLive": False,
                        "startTime": "2026-12-16T23:30:00Z",
                        "participants": [
                            {"alignment": "away", "name": "Dartmouth"},
                            {"alignment": "home", "name": "Temple"},
                        ],
                    }
                ],
                "markets": [
                    {
                        "matchupId": 999,
                        "period": 0,
                        "status": "open",
                        "side": None,
                        "type": "total",
                        "isAlternate": False,
                        "prices": [
                            {"designation": "over", "points": 148.5, "price": -115},
                            {"designation": "under", "points": 148.5, "price": -107},
                        ],
                    }
                ],
            }
            (cdir / "pinnacle_direct_ncaab.json").write_text(json.dumps(pinnacle_direct), encoding="utf-8")
            plays = [scored]
            enrich_model_plays_with_cached_pinnacle(plays, cache_dir=cdir)
            self.assertIsNone(plays[0]["sharp_prob"])
            self.assertIsNone(plays[0]["pinnacle_prob"])
            self.assertTrue(plays[0]["pinnacle_line_moved"])
            self.assertEqual(plays[0]["pinnacle_main_line"], 148.5)


if __name__ == "__main__":
    unittest.main()

