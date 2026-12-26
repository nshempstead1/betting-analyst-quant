"""Checks on the live board: sides, fees, verdicts, grading and past closing lines."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import requests

from research.providers.claude.models import board, lines
from research.providers.claude.models.grade import won

FC = {"p_home": 0.60, "margin": 3.0, "total": 220.0}


class Model:
    @staticmethod
    def cover_prob(margin, p_home, home_line):
        return 0.5 + (margin + home_line) / 40

    @staticmethod
    def over_prob(total, line):
        return 0.5 + (total - line) / 40


def market(kind, line, bid, ask):
    return {"market_type": kind, "line": line, "yes_bid": bid, "yes_ask": ask, "away_team": "A", "home_team": "B", "event_date": "2026-12-16", "market_slug": "s"}


class Board(unittest.TestCase):
    def test_yes_is_the_away_side_or_the_over(self) -> None:
        self.assertAlmostEqual(board.yes_prob(market("ML", None, 0.4, 0.41), FC, Model), 0.40)
        # Away +3 is home -3: the model says home by exactly 3, so it is a coin flip.
        self.assertAlmostEqual(board.yes_prob(market("SPREAD", 3.0, 0.5, 0.51), FC, Model), 0.5)
        self.assertGreater(board.yes_prob(market("SPREAD", 7.0, 0.5, 0.51), FC, Model), 0.5)
        self.assertLess(board.yes_prob(market("TOTAL", 230.0, 0.5, 0.51), FC, Model), 0.5)

    def test_home_side_pays_one_minus_the_bid(self) -> None:
        (row,) = board.rows_for(market("ML", None, 0.45, 0.46), FC, Model, {}, "NHL")
        self.assertEqual((row["pick"], row["side"], row["ask"]), ("B", "NO", 0.55))
        self.assertAlmostEqual(row["fee"], 0.0695 * 0.55 * 0.45, places=4)
        self.assertEqual(row["verdict"], "NO_PINNACLE")
        # Sports priced from the market keep both sides, the raw model's choice first.
        both = board.rows_for(market("ML", None, 0.45, 0.46), FC, Model, {}, "NBA")
        self.assertEqual({r["side"] for r in both}, {"YES", "NO"})
        self.assertGreaterEqual(both[0]["edge"], both[1]["edge"])

    def test_maker_bids_inside_a_wide_spread_and_pays_no_fee(self) -> None:
        wide = board.side_row(market("ML", None, 0.36, 0.40), "YES", 0.42, {}, "NBA")
        self.assertEqual(wide["maker_bid"], 0.39)
        self.assertAlmostEqual(wide["maker_edge"], 0.03)
        self.assertAlmostEqual(wide["edge"], 0.02 - 0.0695 * 0.4 * 0.6, places=4)
        tight = board.side_row(market("ML", None, 0.39, 0.40), "NO", 0.42, {}, "NBA")
        self.assertEqual((wide["first_in_line"], tight["first_in_line"]), (True, False))
        self.assertEqual((tight["bid"], tight["maker_bid"], tight["ask"]), (0.6, 0.6, 0.61))  # joins the queue, never crosses

    def test_a_model_only_gap_is_never_called_value(self) -> None:
        self.assertEqual(board.verdict(-0.01, 0.09, 0.08, -0.01), "MODEL_ONLY")
        self.assertEqual(board.verdict(0.01, 0.05, 0.04, -0.005), "LEAN")
        self.assertEqual(board.verdict(0.01, 0.02, 0.01, 0.01), "VALUE")
        self.assertEqual(board.verdict(0.01, 0.2, 0.18, 0.01), "CHECK_NEWS")
        self.assertEqual(board.verdict(None, 0.2, None, None), "NO_PINNACLE")

    def test_zero_weight_means_pinnacle_alone(self) -> None:
        self.assertAlmostEqual(board.fair_prob(0.8, 0.55, 0.0), 0.55)
        self.assertTrue(0.55 < board.fair_prob(0.8, 0.55, 0.3) < 0.8)
        for s in board.SPORTS:
            self.assertTrue(0 <= board.MARKET_TEST[s]["weight"] < 0.5 and board.MARKET_TEST[s]["n"] > 1000)

    def test_main_line_is_the_one_nearest_even(self) -> None:
        picked = board.main_lines([market("TOTAL", 210.0, 0.8, 0.82), market("TOTAL", 220.0, 0.49, 0.51), market("ML", None, 0.3, 0.5)])
        self.assertEqual([m["line"] for m in picked], [220.0])

    def test_grading_sides_and_pushes(self) -> None:
        self.assertEqual(won({"type": "SPREAD", "side": "YES", "line": 3.5}, 3, 0), 1.0)
        self.assertEqual(won({"type": "SPREAD", "side": "NO", "line": 3.5}, 3, 0), 0.0)
        self.assertIsNone(won({"type": "SPREAD", "side": "YES", "line": 3.0}, 3, 0))
        self.assertEqual(won({"type": "ML", "side": "NO", "line": None}, 3, 0), 1.0)
        self.assertEqual(won({"type": "TOTAL", "side": "NO", "line": 220.5}, 3, 219), 1.0)

    def test_no_order_code_or_keys(self) -> None:
        text = Path(board.__file__).read_text()
        for word in ("SECRET", "KEY_ID", "ODDS_API", "pm_us_trade", "pm_us_bot", "orders."):
            self.assertNotIn(word, text)


def odds(ml_home, ml_away, spread, total):
    return {"items": [{"provider": {"name": "DraftKings"}, "spread": spread, "overUnder": total,
                       "homeTeamOdds": {"moneyLine": ml_home}, "awayTeamOdds": {"moneyLine": ml_away}}]}


class PastLines(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        patch = mock.patch.object(lines, "LINES_DIR", self.dir)
        patch.start()
        self.addCleanup(patch.stop)
        self.games = pd.DataFrame({"game_id": ["NBA_1", "NBA_2", "NBA_3"], "game_date": ["2026-12-10", "2026-12-14", "2026-12-15"],
                                   "home_team": ["A"] * 3, "away_team": ["B"] * 3})
        self.games.to_csv(self.dir / "nba_games.csv", index=False)

    def start(self, rows) -> None:
        pd.DataFrame(rows, columns=lines.FIELDS).to_csv(lines.lines_path("NBA"), index=False)

    def test_prices_stored_as_lines_are_rejected(self) -> None:
        got = lines.closing_line("NBA", lines.trim(odds(-150, 130, -110, -110)))
        self.assertTrue(0.55 < got["close_p"] < 0.60)
        self.assertTrue(np.isnan(got["close_spread"]) and np.isnan(got["close_total"]))

    def test_refresh_fetches_only_what_is_missing(self) -> None:
        self.start([["NBA_1", np.nan, np.nan, np.nan], ["NBA_2", 0.5, -1.0, 220.0]])
        asked = []
        added = lines.refresh("NBA", self.dir, fetch=lambda url, **k: asked.append(url) or odds(-150, 130, -3.5, 221.5))
        self.assertEqual((added, len(asked)), (1, 1))  # NBA_1 is settled as having no line, NBA_2 is known
        at = lines.attach("NBA", self.games).iloc[2]
        self.assertEqual((at["line_home"], at["line_away"]), (112.5, 109.0))

    def test_a_dead_source_changes_nothing(self) -> None:
        self.start([["NBA_2", 0.5, -1.0, 220.0]])
        before = lines.lines_path("NBA").read_text()

        def down(url, **k):
            raise requests.ConnectionError

        self.assertEqual(lines.refresh("NBA", self.dir, fetch=down), 0)
        self.assertEqual(lines.lines_path("NBA").read_text(), before)

    def test_no_history_means_claude_v1(self) -> None:
        self.assertEqual(lines.refresh("NBA", self.dir), 0)
        self.assertEqual(lines.coverage(lines.attach("NBA", self.games)), 0.0)


if __name__ == "__main__":
    unittest.main()
