import unittest
from datetime import UTC, datetime

from model import over
from prices import fee, match


class PropsTest(unittest.TestCase):
    def setUp(self):
        self.slug = "nba-gs-tor-2026-12-18"
        self.start = datetime(2026, 12, 19, tzinfo=UTC)
        self.m = {
            "sportsMarketType": "basketball_player_points",
            "active": True,
            "status": "MARKET_STATUS_OPEN",
            "title": "Example Player 20+ points",
            "gameStartTime": self.start.isoformat(),
            "line": 20,
            "slug": "astatc-" + self.slug + "-pts-sample-gte20",
            "marketSides": [
                {
                    "long": True,
                    "description": "Yes",
                    "tradable": True,
                    "team": {"abbreviation": "gs"},
                },
                {"long": False, "description": "No", "tradable": True},
            ],
            "bestBidQuote": {"value": ".47"},
            "bestAskQuote": {"value": ".52"},
        }
        self.p = {"name": "Example Player", "points": 30, "appearances": 9}
        self.teams = {
            "gs": {
                "players": [self.p],
                "team": "GSW",
                "game": "GSW @ TOR",
                "start": self.start.isoformat(),
            }
        }

    def quote(self):
        return match(self.m, self.slug, self.teams, self.start)

    def test_sides(self):
        self.assertEqual(self.quote()["side"], "YES")
        self.assertAlmostEqual(self.quote()["cost"], 0.54)
        self.p["points"] = 10
        self.assertEqual(self.quote()["side"], "NO")
        self.assertAlmostEqual(self.quote()["cost"], 0.55)
        self.assertEqual(fee(0.5), 0.02)
        self.assertGreater(over(20, 15), over(20))

    def test_mismatch(self):
        self.m["line"] = 10
        self.assertIsNone(self.quote())
        self.m["line"] = 20
        self.teams["gs"]["players"].append(self.p)
        self.assertIsNone(self.quote())

    def test_no_edge(self):
        self.p["points"] = 20
        self.m["bestBidQuote"]["value"] = ".35"
        self.assertEqual(self.quote(), {})
        self.m["closed"] = True
        self.assertIsNone(self.quote())
