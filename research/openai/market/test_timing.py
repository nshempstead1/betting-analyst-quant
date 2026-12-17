"""Regression tests for the timing boundary. No provider inputs."""

import unittest

import numpy as np
import pandas as pd

from .efficiency import latent
from .inventory import availability
from .model import prior
from .study import residual


class TimingTests(unittest.TestCase):
    def test_regulation_updates(self):
        d = pd.DataFrame(
            {
                "game_date": ["A", "A", "B"],
                "game_id": ["s_1", "s_2", "s_3"],
                "season": 2026,
                "home_team": "alpha",
                "away_team": "beta",
                "neutral_site": 0,
            }
        )
        g = pd.DataFrame(
            {
                "pace": 67.0,
                "home_score_reg": 72,
                "away_score_reg": 62,
                "home_team_id": 1,
                "away_team_id": 2,
            },
            index=[1, 2, 3],
        )
        players = pd.DataFrame(columns=["game_id", "team_id"])
        before = latent(d, g)
        base = prior(d, g, players)
        g.loc[1, ["pace", "home_score_reg"]] = [60.0, 40]
        after = latent(d, g)
        changed = prior(d, g, players)
        for a, b in [(before, after), (base, changed)]:
            np.testing.assert_equal(a[:2], b[:2])
            self.assertFalse(np.allclose(a[2], b[2], equal_nan=True))

    def test_status_window(self):
        g = pd.DataFrame(
            {"id": [1, 2, 3], "home_team_id": 1, "away_team_id": 2, "start": [0, 1, 2]}
        )
        news = pd.DataFrame(
            {
                "team_id": [1],
                "athlete_id": [8],
                "effective_after": [0],
                "ends_before": [2],
            }
        )
        b = pd.DataFrame({"team_id": [1], "athlete_id": [8], "game_id": [1]})
        out, bad = availability(g, b, news)
        self.assertEqual(out.id.tolist(), [2])
        self.assertEqual(bad, 0)

    def test_market_prefix(self):
        rng = np.random.default_rng(48)
        d = pd.DataFrame(
            {
                "game_date": np.repeat(np.arange(60), 3),
                "home_win": rng.integers(0, 2, 180),
                "trade": rng.uniform(0.1, 0.9, 180),
                "efficiency": rng.uniform(0.1, 0.9, 180),
            }
        )
        initial = residual(d.copy())
        d.loc[120:, "home_win"] = 1 - d.loc[120:, "home_win"]
        final = residual(d.copy())
        self.assertEqual(initial.index.min(), 60)
        np.testing.assert_equal(
            initial.assisted.loc[:122].values, final.assisted.loc[:122].values
        )
