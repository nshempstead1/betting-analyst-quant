"""Synthetic schedule tests with no external reads or network calls."""
import unittest

from scripts.rebuild_odds_budget import estimate


def game(stamp="2025-01-01T00:30:00Z", sport="NFL"):
    return {"sport": sport, "scheduled_start_utc": stamp}


class OddsBudgetTests(unittest.TestCase):
    def test_utc_batching_and_horizon_collisions(self):
        rows = [game(), game("2024-12-31T19:30:00-05:00", "americanfootball_nfl"),
                game("2025-01-01T01:25:00Z"), game(sport="NBA")]
        result = estimate(rows, horizons=[60, 5, 5], regions=["us", "us_ex"])
        self.assertEqual(result["unbatched_pulls"], 8)
        self.assertEqual(result["total"], dict(pulls=5, historical_credits=300, current_credits=30))
        self.assertEqual(result["by_sport"]["americanfootball_nfl"]["pulls"], 3)
        self.assertEqual(result["by_decision_month_utc"]["2024-12"]["pulls"], 2)

    def test_book_groups_and_markets(self):
        for n, groups in ((1, 1), (10, 1), (11, 2), (20, 2), (21, 3)):
            books = ["b0"] + [f"b{i}" for i in range(n)]
            r = estimate([game()], bookmakers=books, markets=["h2h", "H2H", "totals"])
            self.assertEqual(r["total"]["historical_credits"], 80 * groups)
            self.assertEqual(r["total"]["current_credits"], 8 * groups)

    def test_future_filter_applies_to_requested_time(self):
        r = estimate([game()], through_utc="2024-12-31T23:30:00Z")
        self.assertEqual((r["total"]["pulls"], r["skipped_future"]), (3, 1))

    def test_no_guessing_schedule_timestamps(self):
        for bad in ("", None, "2025-02-29T12:30:00Z", "2025-01-01",
                    "2025-01-01T12:30:00", "2025-01-01T12:30:00+01:89"):
            with self.assertRaisesRegex(ValueError, "row 2 invalid scheduled_start_utc"):
                estimate([game(), game(bad)])

    def test_unsupported_scope(self):
        for kwargs in (dict(markets=["player_points"]), dict(bookmakers=[]),
                       dict(horizons=[0]), dict(regions=["us"], bookmakers=["kalshi"])):
            with self.assertRaises(ValueError):
                estimate([game()], **kwargs)
