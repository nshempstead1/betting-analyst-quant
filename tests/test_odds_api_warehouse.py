"""Fixture-based unit tests for The Odds API v4 shared warehouse (`odds_api_warehouse.py`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from betting_analyst.odds_api_warehouse import (
    OddsApiWarehouseClient,
    billable_regions_count,
    canonical_request_key,
    compute_line_movement,
    compute_novig_consensus,
    estimate_request_credits,
    parse_odds_snapshot,
    two_way_novig,
)


def _sample_historical_payload(
    *,
    snap_utc: str = "2026-01-18T19:00:00Z",
    commence_utc: str = "2026-01-18T20:00:00Z",
    bm_update_utc: str = "2026-01-18T18:55:00Z",
    dk_spread: float = -3.5,
    pin_spread: float = -3.5,
) -> dict:
    return {
        "timestamp": snap_utc,
        "previous_timestamp": "2026-01-18T18:55:00Z",
        "next_timestamp": "2026-01-18T19:05:00Z",
        "data": [
            {
                "id": "ev_nfl_001",
                "sport_key": "americanfootball_nfl",
                "commence_time": commence_utc,
                "home_team": "Kansas City Chiefs",
                "away_team": "Buffalo Bills",
                "bookmakers": [
                    {
                        "key": "draftkings",
                        "title": "DraftKings",
                        "last_update": bm_update_utc,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": bm_update_utc,
                                "outcomes": [
                                    {"name": "Kansas City Chiefs", "price": -165},
                                    {"name": "Buffalo Bills", "price": 140},
                                ],
                            },
                            {
                                "key": "spreads",
                                "last_update": bm_update_utc,
                                "outcomes": [
                                    {"name": "Kansas City Chiefs", "price": -110, "point": dk_spread},
                                    {"name": "Buffalo Bills", "price": -110, "point": -dk_spread},
                                ],
                            },
                            {
                                "key": "totals",
                                "last_update": bm_update_utc,
                                "outcomes": [
                                    {"name": "Over", "price": -108, "point": 47.5},
                                    {"name": "Under", "price": -112, "point": 47.5},
                                ],
                            },
                        ],
                    },
                    {
                        "key": "pinnacle",
                        "title": "Pinnacle",
                        "last_update": bm_update_utc,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": bm_update_utc,
                                "outcomes": [
                                    {"name": "Kansas City Chiefs", "price": -160},
                                    {"name": "Buffalo Bills", "price": 145},
                                ],
                            },
                            {
                                "key": "spreads",
                                "last_update": bm_update_utc,
                                "outcomes": [
                                    {"name": "Kansas City Chiefs", "price": -105, "point": pin_spread},
                                    {"name": "Buffalo Bills", "price": -105, "point": -pin_spread},
                                ],
                            },
                        ],
                    },
                ],
            }
        ],
    }


class TestOddsApiWarehouse(unittest.TestCase):
    def test_billing_and_credit_rules(self) -> None:
        self.assertEqual(billable_regions_count(regions=["us"]), 1)
        self.assertEqual(billable_regions_count(regions=["us", "us_ex"]), 2)
        self.assertEqual(
            billable_regions_count(bookmakers=["draftkings", "fanduel", "pinnacle", "kalshi", "polymarket"]),
            1,
        )
        self.assertEqual(
            billable_regions_count(bookmakers=[f"b{i}" for i in range(11)]),
            2,
        )
        self.assertEqual(estimate_request_credits(endpoint_kind="sports"), 0)
        self.assertEqual(estimate_request_credits(endpoint_kind="historical_events"), 1)
        self.assertEqual(
            estimate_request_credits(
                endpoint_kind="historical_odds",
                markets=("h2h", "spreads", "totals"),
                bookmakers=("draftkings", "fanduel", "pinnacle", "kalshi", "polymarket"),
            ),
            30,
        )
        self.assertEqual(
            estimate_request_credits(
                endpoint_kind="historical_odds",
                markets=("h2h", "spreads", "totals"),
                regions=("us", "us_ex"),
            ),
            60,
        )

    def test_parse_preserves_all_timestamps_and_novig_math(self) -> None:
        payload = _sample_historical_payload()
        rows, rej = parse_odds_snapshot(
            payload,
            sport="NFL",
            requested_time_utc="2026-01-18T19:00:00Z",
            observation_time_utc="2026-12-24T17:00:00Z",
        )
        self.assertEqual(len(rows), 5)
        self.assertEqual(rej["poststart_snapshot"], 0)
        self.assertEqual(rej["stale_quote"], 0)
        r0 = rows[0]
        self.assertEqual(r0["requested_time_utc"], "2026-01-18T19:00:00Z")
        self.assertEqual(r0["snapshot_time_utc"], "2026-01-18T19:00:00Z")
        self.assertEqual(r0["bookmaker_update_time_utc"], "2026-01-18T18:55:00Z")
        self.assertEqual(r0["observation_time_utc"], "2026-12-24T17:00:00Z")
        self.assertEqual(r0["scheduled_start_utc"], "2026-01-18T20:00:00Z")
        self.assertAlmostEqual(r0["horizon_minutes"], 60.0)
        self.assertAlmostEqual(r0["quote_age_minutes"], 5.0)
        self.assertTrue(r0["is_pregame_valid"])
        self.assertFalse(r0["is_stale_quote"])

        cons = compute_novig_consensus(rows)
        h2h_cons = [c for c in cons if c["market"] == "h2h"][0]
        self.assertEqual(h2h_cons["n_books"], 2)
        self.assertIsNotNone(h2h_cons["sharp_side_a_novig_prob"])
        # Pinnacle -160 / +145 has lower vig than DK -165 / +140
        self.assertEqual(h2h_cons["best_side_a_book"], "pinnacle")
        self.assertEqual(h2h_cons["best_side_b_book"], "pinnacle")

    def test_rejects_poststart_stale_corrupted_line_and_negative_vig(self) -> None:
        # 1. Post-start snapshot flagged
        p_post = _sample_historical_payload(
            snap_utc="2026-01-18T20:05:00Z",
            commence_utc="2026-01-18T20:00:00Z",
            bm_update_utc="2026-01-18T20:04:00Z",
        )
        rows, rej = parse_odds_snapshot(p_post, sport="NFL", requested_time_utc="2026-01-18T20:05:00Z")
        self.assertEqual(rej["poststart_snapshot"], 5)
        self.assertEqual(compute_novig_consensus(rows, require_pregame_valid=True), [])

        # 2. Stale quote flagged (>360m old)
        p_stale = _sample_historical_payload(
            snap_utc="2026-01-18T19:00:00Z",
            commence_utc="2026-01-18T20:00:00Z",
            bm_update_utc="2026-01-18T10:00:00Z",
        )
        rows_s, rej_s = parse_odds_snapshot(p_stale, sport="NFL", requested_time_utc="2026-01-18T19:00:00Z")
        self.assertEqual(rej_s["stale_quote"], 5)
        self.assertEqual(compute_novig_consensus(rows_s, exclude_stale=True), [])

        # 3. Corrupted American-odds-as-spread line (-110) rejected by SPORT_LINE_BOUNDS
        p_bad_line = _sample_historical_payload(dk_spread=-110.0)
        rows_bl, rej_bl = parse_odds_snapshot(p_bad_line, sport="NFL", requested_time_utc="2026-01-18T19:00:00Z")
        self.assertEqual(rej_bl["line_out_of_bounds"], 1)
        self.assertEqual(len(rows_bl), 4)

        # 4. Negative vig (3-way ML mislabeled as 2-way, e.g. +140 / +150) rejected
        with self.assertRaises(ValueError):
            two_way_novig(2.40, 2.50)

    def test_line_movement_and_cross_agent_dedup_and_paid_guard(self) -> None:
        r_open, _ = parse_odds_snapshot(
            _sample_historical_payload(
                snap_utc="2026-01-17T20:00:00Z",
                bm_update_utc="2026-01-17T19:50:00Z",
                dk_spread=-2.5,
                pin_spread=-2.5,
            ),
            sport="NFL",
            requested_time_utc="2026-01-17T20:00:00Z",
        )
        r_close, _ = parse_odds_snapshot(
            _sample_historical_payload(
                snap_utc="2026-01-18T19:55:00Z",
                bm_update_utc="2026-01-18T19:54:00Z",
                dk_spread=-3.5,
                pin_spread=-3.5,
            ),
            sport="NFL",
            requested_time_utc="2026-01-18T19:55:00Z",
        )
        moves = compute_line_movement(r_open + r_close)
        dk_sp = [m for m in moves if m["bookmaker_key"] == "draftkings" and m["market"] == "spreads"][0]
        self.assertEqual(dk_sp["open_line"], -2.5)
        self.assertEqual(dk_sp["latest_line"], -3.5)
        self.assertEqual(dk_sp["line_move"], -1.0)

        # Deterministic deduplication key regardless of bookmaker/market order
        k1 = canonical_request_key(
            endpoint_kind="historical_odds",
            sport_key="americanfootball_nfl",
            requested_time_utc="2026-01-18T19:00:00Z",
            markets=["totals", "h2h", "spreads"],
            bookmakers=["pinnacle", "draftkings"],
        )
        k2 = canonical_request_key(
            endpoint_kind="historical_odds",
            sport_key="americanfootball_nfl",
            requested_time_utc="2026-01-18T19:00:00+00:00",
            markets=["h2h", "spreads", "totals"],
            bookmakers=["draftkings", "pinnacle"],
        )
        self.assertEqual(k1, k2)

        with tempfile.TemporaryDirectory() as td:
            client = OddsApiWarehouseClient(warehouse_root=Path(td), allow_paid=False, dry_run=True)
            # Blocked by default paid guard
            res = client.fetch_or_load_historical_odds(
                sport="NFL",
                requested_time_utc="2026-01-18T19:00:00Z",
                bookmakers=["draftkings", "pinnacle"],
                requester_agent="antigravity",
            )
            self.assertTrue(res["blocked"])
            self.assertEqual(res["credits_charged"], 0)
            self.assertEqual(res["estimated_credits"], 30)

            # Seed shared cache -> Claude & Codex get instant 0-credit cache hit!
            cpath = Path(td) / "raw_cache" / "historical_odds" / "americanfootball_nfl" / f"{k1}.json"
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps({"cache_key": k1, "payload": _sample_historical_payload()}), encoding="utf-8")
            hit = client.fetch_or_load_historical_odds(
                sport="NFL",
                requested_time_utc="2026-01-18T19:00:00Z",
                bookmakers=["pinnacle", "draftkings"],
                requester_agent="claude",
            )
            self.assertTrue(hit["cache_hit"])
            self.assertEqual(hit["credits_charged"], 0)

    def test_odds_2526_01_safeguards_books_clock_exchanges_and_spend_caps(self) -> None:
        from betting_analyst.odds_api_warehouse import (
            AUTHORIZED_BOOKMAKERS,
            AUTHORIZED_EXCHANGES,
            AUTHORIZED_SPORTSBOOKS,
            COMBINED_HARD_CEILING,
            PILOT_CREDIT_CAP,
            SpendGuardHaltedError,
            moneypuck_to_nhl_game_id,
        )

        # 1. Exact contract named books (williamhill_us & polymarket_us, NOT caesars/polymarket)
        self.assertEqual(
            set(AUTHORIZED_BOOKMAKERS),
            {"draftkings", "fanduel", "pinnacle", "betmgm", "williamhill_us", "kalshi", "polymarket_us"},
        )
        self.assertEqual(len(AUTHORIZED_SPORTSBOOKS), 5)
        self.assertEqual(len(AUTHORIZED_EXCHANGES), 2)
        self.assertEqual(PILOT_CREDIT_CAP, 6_000)
        self.assertEqual(COMBINED_HARD_CEILING, 900_000)
        self.assertEqual(estimate_request_credits(endpoint_kind="historical_odds", bookmakers=AUTHORIZED_BOOKMAKERS), 30)

        # 2. Deterministic NHL MoneyPuck -> 10-digit NHL game ID crosswalk
        self.assertEqual(moneypuck_to_nhl_game_id(2025, 20001), "2025020001")
        self.assertEqual(moneypuck_to_nhl_game_id(2026, 20600), "2026020600")
        self.assertEqual(moneypuck_to_nhl_game_id(2026, "2026020600"), "2026020600")

        # 3. Strict clock ordering: snap_dt > req_dt must be quarantined
        p_clock_bad = _sample_historical_payload(
            snap_utc="2026-01-18T19:05:00Z",  # AFTER requested_time_utc 19:00:00Z!
            bm_update_utc="2026-01-18T19:00:00Z",
        )
        rows_cb, rej_cb = parse_odds_snapshot(p_clock_bad, sport="NFL", requested_time_utc="2026-01-18T19:00:00Z")
        self.assertGreater(rej_cb["clock_ordering_violation"], 0)
        self.assertTrue(all(not r["is_pregame_valid"] for r in rows_cb))

        # 4. Sportsbook consensus strictly separated from prediction exchanges (kalshi / polymarket_us)
        payload = _sample_historical_payload(
            snap_utc="2026-01-18T19:00:00Z",
            bm_update_utc="2026-01-18T18:55:00Z",
        )
        payload["data"][0]["bookmakers"].append(
            {
                "key": "polymarket_us",
                "title": "Polymarket US",
                "last_update": "2026-01-18T18:58:00Z",
                "markets": [
                    {
                        "key": "h2h",
                        "last_update": "2026-01-18T18:58:00Z",
                        "outcomes": [
                            {"name": "Kansas City Chiefs", "price": -300},
                            {"name": "Buffalo Bills", "price": 250},
                        ],
                    }
                ],
            }
        )
        rows_ex, _ = parse_odds_snapshot(payload, sport="NFL", requested_time_utc="2026-01-18T19:00:00Z")
        cons = compute_novig_consensus(rows_ex)
        h2h = [c for c in cons if c["market"] == "h2h"][0]
        self.assertEqual(h2h["sportsbook_books"], ["draftkings", "pinnacle"])
        self.assertEqual(h2h["exchange_books"], ["polymarket_us"])
        self.assertNotIn("polymarket_us", h2h["bookmakers"])
        self.assertIsNotNone(h2h["sportsbook_consensus_side_a_novig_prob"])
        self.assertIsNotNone(h2h["exchange_consensus_side_a_novig_prob"])
        # Exchange extreme -300/+250 must NOT contaminate sportsbook consensus
        self.assertLess(h2h["sportsbook_consensus_side_a_novig_prob"], 0.65)
        self.assertGreater(h2h["exchange_consensus_side_a_novig_prob"], 0.70)

        # 5. Fixed official host enforced
        with self.assertRaises(ValueError):
            OddsApiWarehouseClient(base_url="https://evil.example.com")

        # 6. Persistent pilot cap (6,000), drift halt, and 0-credit cache replay
        with tempfile.TemporaryDirectory() as td:
            c = OddsApiWarehouseClient(
                warehouse_root=Path(td),
                api_key="testkey_1234567890abcdef",
                allow_paid=True,
                dry_run=False,
                pilot_mode=True,
                pilot_ceiling=60,
                hard_ceiling=90,
            )
            calls = {"n": 0}

            def fake_http(req_path: str):
                calls["n"] += 1
                rem = 5_000_000 - calls["n"] * 30
                return _sample_historical_payload(), {
                    "x-requests-used": str(calls["n"] * 30),
                    "x-requests-remaining": str(rem),
                    "x-requests-last": "30",
                }

            c._http_get_json_path = fake_http  # type: ignore[method-assign]
            r1 = c.fetch_or_load_historical_odds(sport="NFL", requested_time_utc="2026-01-18T18:00:00Z", bookmakers=AUTHORIZED_BOOKMAKERS)
            self.assertEqual(r1["credits_charged"], 30)
            # Replay same key -> 0 credits, no HTTP call
            r1_hit = c.fetch_or_load_historical_odds(sport="NFL", requested_time_utc="2026-01-18T18:00:00Z", bookmakers=AUTHORIZED_BOOKMAKERS)
            self.assertTrue(r1_hit["cache_hit"])
            self.assertEqual(r1_hit["credits_charged"], 0)
            self.assertEqual(calls["n"], 1)
            # Second distinct call -> 60 total (at pilot cap)
            r2 = c.fetch_or_load_historical_odds(sport="NFL", requested_time_utc="2026-01-18T19:00:00Z", bookmakers=AUTHORIZED_BOOKMAKERS)
            self.assertEqual(r2["credits_charged"], 30)
            # Third call exceeds pilot_ceiling=60 -> MUST halt!
            with self.assertRaises(SpendGuardHaltedError):
                c.fetch_or_load_historical_odds(sport="NFL", requested_time_utc="2026-01-18T19:55:00Z", bookmakers=AUTHORIZED_BOOKMAKERS)

        # 7. Credit drift halt when actual_last > reserved
        with tempfile.TemporaryDirectory() as td:
            c2 = OddsApiWarehouseClient(
                warehouse_root=Path(td),
                api_key="testkey_1234567890abcdef",
                allow_paid=True,
                dry_run=False,
            )
            c2._http_get_json_path = lambda _p: (  # type: ignore[method-assign]
                _sample_historical_payload(),
                {"x-requests-used": "60", "x-requests-remaining": "4999940", "x-requests-last": "60"},
            )
            with self.assertRaises(SpendGuardHaltedError):
                c2.fetch_or_load_historical_odds(sport="NFL", requested_time_utc="2026-01-18T18:00:00Z", bookmakers=AUTHORIZED_BOOKMAKERS)
            # Subsequent request stays halted until manually cleared
            with self.assertRaises(SpendGuardHaltedError):
                c2.fetch_or_load_historical_odds(sport="NFL", requested_time_utc="2026-01-18T19:00:00Z", bookmakers=AUTHORIZED_BOOKMAKERS)

    def test_pilot_data_gates_are_truly_data_driven(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "odds_2526_collector",
            Path(__file__).resolve().parents[1] / "scripts" / "odds_2526_collector.py",
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Clean valid payload with both sportsbooks and exchange -> BOTH gates PASS
        payload = _sample_historical_payload(
            snap_utc="2026-01-18T19:00:00Z",
            bm_update_utc="2026-01-18T18:55:00Z",
        )
        payload["data"][0]["bookmakers"].append(
            {
                "key": "polymarket_us",
                "title": "Polymarket US",
                "last_update": "2026-01-18T18:58:00Z",
                "markets": [
                    {
                        "key": "h2h",
                        "last_update": "2026-01-18T18:58:00Z",
                        "outcomes": [
                            {"name": "Kansas City Chiefs", "price": -250},
                            {"name": "Buffalo Bills", "price": 210},
                        ],
                    }
                ],
            }
        )
        rows, _ = parse_odds_snapshot(payload, sport="NFL", requested_time_utc="2026-01-18T19:00:00Z")
        cons = compute_novig_consensus(rows)
        ok_res = mod.evaluate_pilot_data_gates(rows, cons)
        self.assertTrue(ok_res["clock_ordering_checked"])
        self.assertTrue(ok_res["sportsbook_vs_exchange_separated"])

        # Corrupted clock ordering on a pregame-valid row -> clock_ordering_checked MUST FAIL
        bad_rows = [dict(r) for r in rows]
        bad_rows[0]["snapshot_time_utc"] = "2026-01-18T19:05:00Z"  # > requested 19:00:00Z
        bad_clk = mod.evaluate_pilot_data_gates(bad_rows, cons)
        self.assertFalse(bad_clk["clock_ordering_checked"])
        self.assertEqual(bad_clk["diagnostics"]["pregame_clock_violations"], 1)

        # Exchange leaked into sportsbook consensus -> sportsbook_vs_exchange_separated MUST FAIL
        bad_cons = [dict(c) for c in cons]
        bad_cons[0]["bookmakers"] = list(bad_cons[0]["bookmakers"]) + ["polymarket_us"]
        bad_sep = mod.evaluate_pilot_data_gates(rows, bad_cons)
        self.assertFalse(bad_sep["sportsbook_vs_exchange_separated"])
        self.assertEqual(bad_sep["diagnostics"]["exchange_leaked_into_sportsbooks"], 1)


if __name__ == "__main__":
    unittest.main()
