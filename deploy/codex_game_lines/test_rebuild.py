import unittest

import numpy as np
import pandas as pd

from residual import residual
from score import calibrate


class RebuildTests(unittest.TestCase):
    def test_cutoff(self):
        d = pd.DataFrame(
            {
                "day": ["2025-11-12"] * 100
                + ["2025-11-30"] * 100
                + ["2025-12-01", "2026-01-05"],
                "mid": 0.48,
                "worker": 0.6,
                "hybrid": 0.58,
                "ridge": 0.65,
                "win": [1, 0, 1, 1] * 50 + [1, 1],
                "line": -2.5,
                "away": 0.57,
                "phase": ["early"] * 200 + ["later"] * 2,
                "venue": "PM prints",
            }
        )
        for fn in (calibrate, residual):
            a = fn(d)
            flip = d.copy()
            flip.loc[100:, "win"] = 1 - d.loc[100:, "win"]
            np.testing.assert_allclose(a, fn(flip))
            self.assertAlmostEqual(a[-2], a[-1])
            self.assertAlmostEqual(a[0], 0.48)
            self.assertGreater(a[-1], 0.48)

    def test_duplicate_venue(self):
        d = pd.DataFrame(
            {
                "day": ["2025-08-01"] * 100 + ["2025-10-01"],
                "mid": 0.48,
                "worker": 0.6,
                "hybrid": 0.58,
                "ridge": 0.65,
                "win": 1,
                "line": -2.5,
                "away": 0.57,
                "phase": ["early"] * 100 + ["later"],
                "venue": "Kalshi quotes",
            }
        )
        for fn in (calibrate, residual):
            np.testing.assert_allclose(fn(d), 0.48)
