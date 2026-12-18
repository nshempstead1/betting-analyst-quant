import unittest

import numpy as np
import pandas as pd

from rotation import allocate
from study import costs, measure, win_model


class TestReaction(unittest.TestCase):
    def test_cap_and_conservation(self):
        a = allocate([41, 39, 36, 33, 30, 12, 10, 4], np.ones(8))
        self.assertAlmostEqual(a.sum(), 240)
        self.assertLessEqual(max(a), 42)

    def test_fee_and_side(self):
        self.assertAlmostEqual(costs(0.49, 0.01), 0.52)
        d = pd.DataFrame(
            {
                "day": ["2026-11-01"] * 2,
                "bid": [0.44, 0.44],
                "ask": [0.46, 0.46],
                "won": [1, 0],
            }
        )
        self.assertAlmostEqual(measure(d, pd.Series([1, -1]))["net"], 2 - 0.49 - 0.59)

    def test_later_grades_cannot_fit(self):
        x = pd.DataFrame(
            {
                "phase": ["early", "early", "later"],
                "won": [1, 0, 0],
                "complete": [True] * 3,
                -1: [0.5, 0.6, 0.7],
                "count": [1, -1, 1],
            }
        )
        expect = win_model(x, ["count"])
        x.loc[2, "won"] = 1
        np.testing.assert_allclose(expect, win_model(x, ["count"]))
