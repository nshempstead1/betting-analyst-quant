"""Offline unit tests for the Gameday NFL Props, Ladders & SGP Hub (`gameday_props.py` & `dashboard.py`)."""

from __future__ import annotations

import inspect
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from betting_analyst import gameday_props as gp
from betting_analyst.dashboard import DASHBOARD_HTML


class _FakeEventsAPI:
    def list(self, params: dict) -> dict:
        return {
            "events": [
                {
                    "slug": "nfl-chi-buf-2026-12-19",
                    "title": "CHI Bears vs. BUF Bills",
                    "startTime": "2026-12-20T01:20:00Z",
                    "active": True,
                    "closed": False,
                },
                {
                    "slug": "nfl-sea-phi-2026-12-19",
                    "title": "SEA Seahawks vs. PHI Eagles",
                    "startTime": "2026-12-19T22:00:00Z",
                    "active": True,
                    "closed": False,
                },
            ]
        }

    def retrieve_by_slug(self, slug: str) -> dict:
        if "phi" in slug:
            return {
                "event": {
                    "slug": slug,
                    "title": "SEA Seahawks vs. PHI Eagles",
                    "startTime": "2026-12-19T22:00:00Z",
                    "markets": [
                        {
                            "slug": f"astatc-{slug}-recyd-devsmi-gte{ln}",
                            "sportsMarketType": "football_player_receiving_yards",
                            "question": f"Will DeVonta Smith record {ln}+ receiving yards?",
                            "line": ln,
                            "status": "MARKET_STATUS_OPEN",
                            "closed": False,
                            "active": True,
                            "orderPriceMinTickSize": 0.01,
                            "minimumTradeQty": 0.01,
                            "bestBidQuote": {"value": f"{bid:.4f}"},
                            "bestAskQuote": {"value": f"{ask:.4f}"},
                        }
                        for ln, bid, ask in [
                            (50, 0.61, 0.62),
                            (60, 0.50, 0.51),
                            (70, 0.39, 0.40),
                            (80, 0.32, 0.33),
                            (90, 0.24, 0.25),
                            (100, 0.19, 0.20),
                        ]
                    ]
                    + [
                        {
                            "slug": f"astatc-{slug}-tftd-phi-devsmi",
                            "sportsMarketType": "football_player_team_first_touchdown",
                            "question": "Will DeVonta Smith score the first Philadelphia Eagles touchdown?",
                            "line": None,
                            "status": "MARKET_STATUS_OPEN",
                            "closed": False,
                            "active": True,
                            "orderPriceMinTickSize": 0.01,
                            "minimumTradeQty": 0.01,
                            "bestBidQuote": {"value": "0.1700"},
                            "bestAskQuote": {"value": "0.1800"},
                        },
                        {
                            "slug": f"astatc-{slug}-td-devsmi-gte1",
                            "sportsMarketType": "football_player_touchdowns",
                            "question": "Will DeVonta Smith record 1+ touchdowns?",
                            "line": 1,
                            "status": "MARKET_STATUS_OPEN",
                            "closed": False,
                            "active": True,
                            "orderPriceMinTickSize": 0.01,
                            "minimumTradeQty": 0.01,
                            "bestBidQuote": {"value": "0.2400"},
                            "bestAskQuote": {"value": "0.2500"},
                        },
                        {
                            "slug": f"astatc-{slug}-rec-devsmi-gte5",
                            "sportsMarketType": "football_player_receptions",
                            "question": "Will DeVonta Smith record 5+ receptions?",
                            "line": 5,
                            "status": "MARKET_STATUS_OPEN",
                            "closed": False,
                            "active": True,
                            "orderPriceMinTickSize": 0.01,
                            "minimumTradeQty": 0.01,
                            "bestBidQuote": {"value": "0.5800"},
                            "bestAskQuote": {"value": "0.5900"},
                        },
                    ],
                }
            }
        return {
            "event": {
                "slug": slug,
                "title": "CHI Bears vs. BUF Bills",
                "startTime": "2026-12-20T01:20:00Z",
                "markets": [
                    {
                        "slug": f"aec-{slug}",
                        "sportsMarketType": "football_team_full_game_winner",
                        "title": "CHI Bears vs. BUF Bills",
                        "question": "CHI Bears vs. BUF Bills",
                        "isMainLine": True,
                        "status": "MARKET_STATUS_OPEN",
                        "closed": False,
                        "active": True,
                        "orderPriceMinTickSize": 0.01,
                        "minimumTradeQty": 1,
                        "bestBidQuote": {"value": "0.4100"},
                        "bestAskQuote": {"value": "0.4200"},
                    },
                    {
                        "slug": f"astatc-{slug}-passyd-calewil-gte250",
                        "sportsMarketType": "football_player_passing_yards",
                        "question": "Will Caleb Williams record 250+ passing yards?",
                        "line": 250,
                        "status": "MARKET_STATUS_OPEN",
                        "closed": False,
                        "active": True,
                        "bestBidQuote": {"value": "0.5000"},
                        "bestAskQuote": {"value": "0.5100"},
                    },
                    {
                        "slug": f"astatc-{slug}-passyd-calewil-gte275",
                        "sportsMarketType": "football_player_passing_yards",
                        "question": "Will Caleb Williams record 275+ passing yards?",
                        "line": 275,
                        "status": "MARKET_STATUS_OPEN",
                        "closed": False,
                        "active": True,
                        "bestBidQuote": {"value": "0.3800"},
                        "bestAskQuote": {"value": "0.3900"},
                    },
                    {
                        "slug": f"astatc-{slug}-recyd-romodu-gte60",
                        "sportsMarketType": "football_player_receiving_yards",
                        "question": "Will Rome Odunze record 60+ receiving yards?",
                        "line": 60,
                        "status": "MARKET_STATUS_OPEN",
                        "closed": False,
                        "active": True,
                        "bestBidQuote": {"value": "0.4900"},
                        "bestAskQuote": {"value": "0.5000"},
                    },
                    {
                        "slug": f"astatc-{slug}-rushyd-dswi-gte60",
                        "sportsMarketType": "football_player_rushing_yards",
                        "question": "Will D'Andre Swift record 60+ rushing yards?",
                        "line": 60,
                        "status": "MARKET_STATUS_OPEN",
                        "closed": False,
                        "active": True,
                        "bestBidQuote": {"value": "0.4800"},
                        "bestAskQuote": {"value": "0.4900"},
                    },
                    {
                        "slug": f"astatc-{slug}-tftd-chi-dswi",
                        "sportsMarketType": "football_player_team_first_touchdown",
                        "question": "Will D'Andre Swift score the first Chicago Bears touchdown?",
                        "line": None,
                        "status": "MARKET_STATUS_OPEN",
                        "closed": False,
                        "active": True,
                        "bestBidQuote": {"value": "0.2100"},
                        "bestAskQuote": {"value": "0.2200"},
                    },
                ],
            }
        }


class _FakeSearchAPI:
    def query(self, params: dict) -> dict:
        return {"events": []}


class _FakeClient:
    def __init__(self) -> None:
        self.events = _FakeEventsAPI()
        self.search = _FakeSearchAPI()


class TestGamedayPropsHub(unittest.TestCase):
    def test_gameday_props_module_is_strictly_readonly(self) -> None:
        src = inspect.getsource(gp)
        for forbidden in ("orders.create", "orders.cancel", "orders.modify", "POLYMARKET_LIVE_TRADING", "POLYMARKET_SECRET_KEY"):
            self.assertNotIn(forbidden, src)

    def test_devonta_smith_60_to_100_ladder_and_rebate_math(self) -> None:
        fake = _FakeClient()
        res = gp.build_gameday_nfl_hub(
            event_slug="nfl-sea-phi-2026-12-19",
            client=fake,
            player_cache_path=Path("/nonexistent/player_stats.parquet"),
        )
        self.assertEqual(res["selected_event"]["event_slug"], "nfl-sea-phi-2026-12-19")
        self.assertGreater(res["api_rebate_pct"], 0.0)
        q = next((x for x in res["quick_ladders"] if x["id"] == "devonta-60-100"), None)
        self.assertIsNotNone(q)
        self.assertEqual(q["rung_count"], 5)
        self.assertEqual(q["min_line"], 60.0)
        self.assertEqual(q["max_line"], 100.0)
        # Verify fee profile has rebate savings
        dev = next(p for p in res["players"] if p["player_name"] == "DeVonta Smith")
        self.assertEqual(dev["team"], "PHI")
        r60 = next(r for r in dev["ladders"]["REC_YDS"]["rungs"] if r["line"] == 60.0)
        self.assertGreater(r60["yes_gross_fee_c"], r60["yes_net_fee_c"])
        self.assertGreater(r60["yes_rebate_c"], 0.0)
        # Correlated DeVonta ceiling script built from live slugs
        self.assertTrue(any(s["id"] == "devonta-ceiling" for s in res["sgp_scripts"]))

    def test_bears_hub_default_and_sgp_scripts(self) -> None:
        fake = _FakeClient()
        res = gp.build_gameday_nfl_hub(
            event_slug="nfl-chi-buf-2026-12-19",
            client=fake,
            player_cache_path=Path("/nonexistent/player_stats.parquet"),
        )
        self.assertEqual(res["selected_event"]["away_team"], "CHI")
        self.assertTrue(any(p["player_name"] == "D'Andre Swift" and p["team"] == "CHI" for p in res["players"]))
        self.assertTrue(any(s["id"] == "bears-air-raid" for s in res["sgp_scripts"]))

    def test_dashboard_wires_gamenight_tab_and_js_parses(self) -> None:
        for token in (
            'id="nt-gamenight"',
            'id="mn-gamenight"',
            'id="tab-gamenight"',
            "/api/gameday-props",
            "loadDevontaStarterLadder",
            "previewGamedayLadder",
            "quoteGamedayTicketCombo",
            "toggleGnTicketBySlug",
            "setGnRrPreset",
            "toggleGnRrSize",
            "_buildGnRrTickets",
            'id="gn-rr-box"',
            'id="gn-rr-stake-mode"',
            'id="gn-lad-sweep"',
            'id="gn-ticket-sweep"',
            "dust_skipped",
            "refreshed_count",
        ):
            self.assertIn(token, DASHBOARD_HTML)
        m = re.search(r"<script>(.*)</script>", DASHBOARD_HTML, flags=re.DOTALL)
        self.assertIsNotNone(m)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(m.group(1))
            js_path = tf.name
        try:
            proc = subprocess.run(["node", "--check", js_path], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
        finally:
            Path(js_path).unlink(missing_ok=True)

    def test_l2_dust_skip_sweep_skips_prop_dust_within_cap(self) -> None:
        from decimal import Decimal
        from betting_analyst.pm_us_trade import _resolve_l2_ioc_sweep_price

        class _FakeBookMarkets:
            def __init__(self, books: dict) -> None:
                self._books = books

            def book(self, slug: str) -> dict:
                return {"marketData": self._books[slug]}

        class _Client:
            def __init__(self, books: dict) -> None:
                self.markets = _FakeBookMarkets(books)

        client = _Client(
            {
                # Real DeVonta Smith 70+ scenario: 0.35 sh dust at 40c, 1311 sh MM wall at 42c
                "devonta-70": {
                    "offers": [
                        {"px": {"value": "0.40"}, "qty": 0.35},
                        {"px": {"value": "0.42"}, "qty": 1311.0},
                    ],
                    "bids": [{"px": {"value": "0.39"}, "qty": 1200.0}],
                },
                # Liquid 60+ rung: 1389 sh right at 48c -> 0 ticks crossed!
                "devonta-60": {
                    "offers": [
                        {"px": {"value": "0.48"}, "qty": 1389.0},
                        {"px": {"value": "0.49"}, "qty": 500.0},
                    ],
                    "bids": [{"px": {"value": "0.46"}, "qty": 1000.0}],
                },
                # Wall too far (+5c): must NOT cross past +2c cap
                "thin-far": {
                    "offers": [
                        {"px": {"value": "0.30"}, "qty": 1.0},
                        {"px": {"value": "0.35"}, "qty": 900.0},
                    ],
                    "bids": [{"px": {"value": "0.28"}, "qty": 500.0}],
                },
            }
        )

        px70, meta70 = _resolve_l2_ioc_sweep_price(
            client, "devonta-70", "YES", {"bestBid": {"value": "0.39"}, "bestAsk": {"value": "0.40"}}, Decimal("0.01"), 100.0, sweep_ticks=2
        )
        self.assertEqual(px70, Decimal("0.42"))
        self.assertTrue(meta70["dust_skipped"])
        self.assertEqual(meta70["ticks_crossed"], 2)
        self.assertAlmostEqual(meta70["avail_shares_at_limit"], 1311.35, places=2)
        self.assertFalse(meta70["thin_book"])

        # Top ask only (sweep_ticks=0) stays at 0.40 and flags thin book
        px70_0, meta70_0 = _resolve_l2_ioc_sweep_price(
            client, "devonta-70", "YES", {"bestBid": {"value": "0.39"}, "bestAsk": {"value": "0.40"}}, Decimal("0.01"), 100.0, sweep_ticks=0
        )
        self.assertEqual(px70_0, Decimal("0.40"))
        self.assertFalse(meta70_0["dust_skipped"])
        self.assertTrue(meta70_0["thin_book"])

        # Liquid rung pays 0 extra ticks
        px60, meta60 = _resolve_l2_ioc_sweep_price(
            client, "devonta-60", "YES", {"bestBid": {"value": "0.46"}, "bestAsk": {"value": "0.48"}}, Decimal("0.01"), 100.0, sweep_ticks=2
        )
        self.assertEqual(px60, Decimal("0.48"))
        self.assertEqual(meta60["ticks_crossed"], 0)
        self.assertFalse(meta60["dust_skipped"])
        self.assertFalse(meta60["thin_book"])

        # Wall beyond +2c cap stays capped and warns thin book
        px_far, meta_far = _resolve_l2_ioc_sweep_price(
            client, "thin-far", "YES", {"bestBid": {"value": "0.28"}, "bestAsk": {"value": "0.30"}}, Decimal("0.01"), 100.0, sweep_ticks=2
        )
        self.assertLessEqual(px_far, Decimal("0.32"))
        self.assertTrue(meta_far["thin_book"])

    def test_combo_id_cache_and_stale_quote_refresh_with_slippage_guard(self) -> None:
        import json
        import threading
        import time
        import urllib.request
        from http.server import ThreadingHTTPServer
        from unittest import mock

        from betting_analyst.dashboard import make_handler
        from betting_analyst.pm_us_trade import request_combo_rfq_quote

        class _FakeComboClient:
            def __init__(self) -> None:
                self.combo_calls = 0
                self.rfq_calls = 0
                self.quote_seq = 0
                self.accepted: list[tuple[str, str]] = []
                # Combo 1 refreshes cleanly at 0.21 (orig 0.20 -> +5% OK); Combo 2 spikes to 0.35 (+75% -> MUST SKIP!)
                self.refresh_prices = {"cmb-1": "0.2100", "cmb-2": "0.3500"}
                self.seen_rfq_by_combo: dict[str, int] = {}

            class _Account:
                def balances(self):
                    return {"balances": [{"currentBalance": 1000.0, "buyingPower": 1000.0}]}

            class _Portfolio:
                def positions(self, params=None):
                    return {"positions": {}}

            class _Orders:
                def list(self, params=None):
                    return {"orders": []}

            account = _Account()
            portfolio = _Portfolio()
            orders = _Orders()

            def _request(self, method: str, path: str, query=None, body=None, authenticated: bool = True):
                if method == "POST" and path == "/v1/combos":
                    self.combo_calls += 1
                    return {"combo": {"id": f"cmb-{self.combo_calls}"}}
                if method == "POST" and path == "/v1/rfqs":
                    self.rfq_calls += 1
                    cid = body["symbol"]
                    self.seen_rfq_by_combo[cid] = self.seen_rfq_by_combo.get(cid, 0) + 1
                    return {"rfqId": f"rfq-{cid}-{self.seen_rfq_by_combo[cid]}"}
                if method == "GET" and path == "/v1/rfqs/quotes":
                    rfq_id = (query or {}).get("rfqId", "")
                    parts = rfq_id.split("-")
                    cid = f"{parts[1]}-{parts[2]}"
                    attempt = int(parts[3])
                    px = "0.2000" if attempt == 1 else self.refresh_prices[cid]
                    self.quote_seq += 1
                    return {
                        "quotes": [
                            {
                                "id": f"q-{cid}-{attempt}-{self.quote_seq}",
                                "buyPrice": px,
                                "buyQtyDecimal": str(round(50.0 / float(px), 4)),
                                "status": "QUOTE_STATUS_ACTIVE",
                            }
                        ]
                    }
                raise AssertionError(f"Unexpected call {method} {path}")

        fake = _FakeComboClient()
        cache: dict = {}
        legs_a = [{"market_slug": "m1", "side": "YES"}, {"market_slug": "m2", "side": "YES"}]
        with tempfile.TemporaryDirectory() as tmp:
            audit_p = Path(tmp) / "audit.jsonl"
            q1 = request_combo_rfq_quote(fake, legs_a, 50.0, poll_seconds=0.2, pace_seconds=0.0, audit_path=audit_p, combo_id_cache=cache)
            q2 = request_combo_rfq_quote(fake, legs_a, 50.0, poll_seconds=0.2, pace_seconds=0.0, audit_path=audit_p, combo_id_cache=cache)
            self.assertEqual(fake.combo_calls, 1)
            self.assertFalse(q1["combo_cache_hit"])
            self.assertTrue(q2["combo_cache_hit"])

            # Now test /api/combo/accept stale-quote auto-refresh & +15% slippage guard via mocked gateway (no live env!)
            fake2 = _FakeComboClient()
            handler_cls = make_handler(
                ledger_dir=Path(tmp),
                reports_dir=Path(tmp),
                bot_state_dir=Path(tmp),
                include_account=True,
                client_factory=lambda: fake2,
                combo_pace_seconds=0.0,
                combo_poll_seconds=0.2,
                combo_stale_after_seconds=0.01,
                combo_max_slippage_pct=0.15,
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                def _post(path: str, payload: dict) -> dict:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        return json.loads(resp.read().decode())

                cq = _post(
                    "/api/combo/quote",
                    {
                        "tickets": [
                            {"label": "RR #1", "legs": [{"market_slug": "m1", "side": "YES"}, {"market_slug": "m2", "side": "YES"}], "stake_usd": 50.0},
                            {"label": "RR #2", "legs": [{"market_slug": "m1", "side": "YES"}, {"market_slug": "m3", "side": "YES"}], "stake_usd": 50.0},
                        ]
                    },
                )
                self.assertTrue(cq["ok"])
                self.assertEqual(len(cq["quoted"]), 2)
                time.sleep(0.03)  # make both quotes older than combo_stale_after_seconds=0.01

                accepted_records: list[dict] = []

                def _fake_accept_gw(client, rfq_id, quote_id, combo_id, stake_usd, confirm_live=False, audit_path=None):
                    accepted_records.append({"rfq_id": rfq_id, "quote_id": quote_id, "combo_id": combo_id})
                    return {
                        "mode": "LIVE",
                        "submitted": True,
                        "rfq_id": rfq_id,
                        "quote_id": quote_id,
                        "combo_id": combo_id,
                        "stake_usd": stake_usd,
                        "quote_status": "QUOTE_STATUS_ACCEPTED",
                        "order_id": f"ord-{combo_id}",
                    }

                with (
                    mock.patch("betting_analyst.dashboard.is_live_trading_armed", return_value=True),
                    mock.patch("betting_analyst.pm_us_trade.accept_combo_rfq_quote_gateway", side_effect=_fake_accept_gw),
                ):
                    ca = _post("/api/combo/accept", {"combo_token": cq["combo_token"], "confirm_live": True})

                self.assertTrue(ca["ok"])
                self.assertEqual(ca["placed_count"], 1)
                self.assertEqual(ca["failed_count"], 1)
                self.assertEqual(ca["refreshed_count"], 1)
                # Combo 1 refreshed from rfq-cmb-1-1 -> rfq-cmb-1-2 at $0.21 (+5% OK) and accepted!
                r1, r2 = ca["results"]
                self.assertTrue(r1["submitted"])
                self.assertTrue(r1["refreshed"])
                self.assertEqual(r1["rfq_id"], "rfq-cmb-1-2")
                self.assertEqual(r1["buy_price_str"], "0.2100")
                # Combo 2 spiked 0.20 -> 0.35 (+75% > +15% cap) and was SKIPPED without accepting!
                self.assertFalse(r2["submitted"])
                self.assertEqual(r2["mode"], "PRICE_MOVED")
                self.assertEqual(len(accepted_records), 1)
                self.assertEqual(accepted_records[0]["combo_id"], "cmb-1")
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()

