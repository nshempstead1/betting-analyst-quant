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


if __name__ == "__main__":
    unittest.main()
