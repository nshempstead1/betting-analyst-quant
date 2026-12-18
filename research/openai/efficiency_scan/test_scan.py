"""Offline synthetic fixtures. No network or archived games required."""

import unittest

import numpy as np
import pandas as pd

from screen import quoted, rows
from stats import analyze


class TestScan(unittest.TestCase):
    def setUp(self):
        rows.clear()
        self.x = pd.DataFrame(
            {
                "key": range(10),
                "day": pd.date_range("2025-01-01", periods=10, freq="7D").strftime(
                    "%Y-%m-%d"
                ),
                "sport": "NBA",
                "ask": 0.55,
                "bid": 0.51,
                "won": [1, 0] * 5,
            }
        )

    def tearDown(self):
        rows.clear()

    def test_ask_and_inverse_bid(self):
        quoted("fixture", self.x, self.x.won == 1)
        np.testing.assert_allclose(rows[0].cost, [0.58, 0.52] * 5)
        np.testing.assert_allclose(rows[0].stress, [0.60, 0.54] * 5)
        self.assertEqual(rows[0].won.sum(), 10)

    def test_split_by_date_and_group_game(self):
        quoted("fixture", self.x, True)
        d = pd.concat([rows[0], rows[0].iloc[:2]])
        r = analyze(d).iloc[0]
        self.assertEqual((r.early_n, r.late_n, r.contracts), (6, 4, 12))
        self.assertEqual(r.cut, self.x.day.iloc[6])
        self.assertFalse(r.robust)
        self.assertAlmostEqual(r.late, 0.5 / 0.58 - 1)

    def test_bad_settlement(self):
        quoted("fixture", self.x, True)
        with self.assertRaises(AssertionError):
            analyze(rows[0].assign(won=-1))
