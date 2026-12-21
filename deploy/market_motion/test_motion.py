import unittest
from datetime import datetime

import numpy as np
import pandas as pd

from reference import match
from train import BASE, CROSS, METHODS, TAPE, TEAMS, forecast, grade


class Tests(unittest.TestCase):
    def test_no_future(self):
        rng = np.random.default_rng(8)
        d = pd.DataFrame({k: rng.normal(size=350) for k in BASE + TAPE + CROSS + TEAMS})
        d = d.assign(
            sport="NBA",
            mid60=0.5,
            win=rng.integers(2, size=350),
            day="2026-11-03",
            p60=0.56,
            worker=0.64,
            bid59=0.42,
            ask59=0.48,
        )
        a = d.iloc[:300]
        b = d.iloc[300:].assign(day="2026-12-04")
        before = forecast(a, b)
        after = forecast(a, b.assign(win=1 - b.win, bid59=0.62, ask59=0.80))
        np.testing.assert_allclose(before[METHODS], after[METHODS])
        with self.assertRaises(AssertionError):
            forecast(a, a)

    def test_execution(self):
        x = pd.DataFrame(
            {
                "worker": [0.61, 0.61, 0.61, 0.35],
                "kind": "ml",
                "sport": "NBA",
                "day": "2026-11-15",
                "period": "November",
                "game_id": range(4),
                "win": 1,
                "mid60": 0.5,
                "bid60": 0.49,
                "ask60": 0.51,
                "bid59": [0.48, 0.51, np.nan, 0.48],
                "ask59": [0.52, 0.53, np.nan, 0.54],
                "bid15": 0.55,
                "ask15": 0.56,
            }
        )
        self.assertEqual(grade(x, "worker").priced.tolist(), [True, False, False, True])

    def test_alignment(self):
        d = {
            "away_team": "BOS",
            "home_team": "NY",
            "market_type": "SPREAD",
            "line": 1.5,
            "start_time": "2026-12-11T23:00Z",
            "side": "NO",
        }
        q = {
            ("bos", "ny", "SPREAD", 1.5): [
                (datetime.fromisoformat(d["start_time"]), 0.7, "2026-12-11T22:00Z")
            ]
        }
        self.assertAlmostEqual(match(q, d)["prob"], 0.3)
        self.assertIsNone(match(q, dict(d, line=-1.5)))
