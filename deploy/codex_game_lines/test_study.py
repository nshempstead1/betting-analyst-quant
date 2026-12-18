import unittest

import numpy as np
import pandas as pd

from study import closest, costs, evaluate, rolling


class StudyTests(unittest.TestCase):
    def test_month_boundary(self):
        d = pd.DataFrame(
            {
                "day": ["2025-01-10"] * 150
                + ["2025-01-31", "2025-02-01", "2025-02-01"],
                "worker": 0.67,
                "mid": 0.60,
                "win": [1, 0, 1] * 51,
            }
        )
        p = rolling(d)
        d.loc[150:, "win"] = 0
        np.testing.assert_allclose(rolling(d), p)

    def test_main(self):
        df = pd.DataFrame(
            {
                "key": "g",
                "kind": "spread",
                "mid": [0.61, 0.49],
                "slug": ["a", "b"],
                "win": [1, 0],
            }
        )
        self.assertEqual(closest(df).iloc[0].slug, "b")

    def test_no_price_lookahead(self):
        d = pd.DataFrame(
            {
                "day": ["2025-12-01", "2025-12-02"],
                "worker": [0.65, 0.20],
                "venue": "PM prints",
                "win": [1, 0],
                "mid": 0.5,
                "bid": 0.5,
                "ask": 0.5,
                "exec_bid": [0.5, np.nan],
                "exec_ask": [0.7, np.nan],
            }
        )
        r = evaluate(d, "worker", "early", "NFL", "ml")
        self.assertEqual((r["signals"], r["n"]), (2, 1))
        self.assertAlmostEqual(r["cost"], 0.73)
        self.assertAlmostEqual(costs(0.5, 0.07, 0.01), 0.53)
