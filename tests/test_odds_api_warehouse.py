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


if __name__ == "__main__":
    unittest.main()
