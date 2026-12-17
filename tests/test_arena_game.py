import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from betting_analyst import arena_game as ag


class TestArenaGame(unittest.TestCase):
    def setUp(self):
        self.t = datetime(2026, 12, 17, 16, tzinfo=timezone.utc)
        self.slug = "nba-test-team-2026-12-17"
        self.market = {"slug": "aec-" + self.slug, "status": "MARKET_STATUS_OPEN",
                       "bestBidQuote": {"value": "0.52"}, "bestAskQuote": {"value": "0.53"}}
        self.game = dict(slug=self.slug, active=True, startTime="2026-12-18T01:00:00Z", markets=[self.market])

    def test_keyless_quotes_and_reject_stale_or_crossed(self):
        self.assertEqual(ag.build_game(self.game, self.slug, self.t)["quotes"][self.market["slug"]], [.52, .53])
        for change in [dict(closed=True), dict(active=False), dict(bestBidQuote=None),
                       dict(bestBidQuote={"value": ".54"}),dict(slug="aec-wrong-game")]:
            self.assertFalse(ag._quotes(dict(self.game, markets=[dict(self.market, **change)])))
        for change in [dict(closed=True), dict(live=True), dict(startTime=self.t.isoformat()),dict(slug="other")]:
            with self.assertRaises(ValueError):
                ag.build_game(dict(self.game, **change), self.slug, self.t)

    def test_no_remote_lookup_on_invalid_event(self):
        with patch.object(ag, "_fetch") as fetch:
            for text in ("../foo", "https://example.org", self.slug + "?x=1", ""):
                with self.assertRaises(ValueError):
                    ag.lookup(text)
            fetch.assert_not_called()

    def test_cache_and_no_calls_to_account(self):
        with patch.object(ag, "_cache", {}), patch.object(ag, "_fetch", return_value=self.game) as fetch:
            with patch.object(ag, "datetime", wraps=datetime) as clock:
                clock.now.return_value = self.t
                for _ in range(2):
                    self.assertEqual(ag.lookup(self.slug)["event"],self.slug)
            fetch.assert_called_once_with(self.slug)

    def test_incomplete_intel_does_not_invent_projections(self):
        with patch.object(ag, "_nfl", side_effect=OSError):
            d=ag.build_game(dict(self.game, slug=ag.FEATURE), ag.FEATURE, self.t)
            self.assertEqual(d["props"], [])
            self.assertIn("unavailable", d["warning"])
