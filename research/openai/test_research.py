"""All fixtures synthetic. No API, service or proprietary input needed."""

import unittest

import numpy as np
import pandas as pd

from .dynamic import states
from .possession import Team, market, period, rates, simulate, summary
from .validation import asof, blocks, discrete, execution, stack


class TestPossessions(unittest.TestCase):
    def test_seed_and_invariants(self):
        h, a = simulate(Team(), Team(), seed=73)
        np.testing.assert_equal((h, a), simulate(Team(), Team(), seed=73))
        assert not (h == a).any()
        s = summary(h, a, (-5, -4.5, 0, 5), (130, 150))
        self.assertEqual(s["ml"], s["spreads"][0])
        for key in ["margin", "total", "home", "away"]:
            self.assertAlmostEqual(sum(s[key]["pmf"].values()), 1)
        self.assertAlmostEqual(s["margin"]["mean"], h.mean() - a.mean())
        self.assertAlmostEqual(s["total"]["mean"], h.mean() + a.mean())
        self.assertLessEqual(s["totals"][150]["win"], s["totals"][130]["win"])
        self.assertEqual(s["spreads"][-4.5]["push"], 0)
        self.assertGreaterEqual(s["spreads"][5]["win"], s["ml"]["win"])
        self.assertAlmostEqual(s["ml"]["loss"], (a > h).mean())

    def test_restart_expectation(self):
        t = Team()
        f, two = rates(t)
        n = 20000
        points = period(
            np.random.default_rng(15),
            np.full(n, 70),
            t,
            (np.full(n, two), np.full(n, t.three), f),
        )
        self.assertAlmostEqual(points.mean() / 70, t.ppp, delta=0.005)

    def test_push(self):
        self.assertIsNone(market(np.zeros(4))["no_push"])
        p = market(np.array([0, -1, 1, 1]))
        self.assertEqual(p["push"], 0.25)
        self.assertEqual(p["no_push"], 2 / 3)
        self.assertEqual(discrete({"0": 0.5, "2": 0.5}, 1)[2], 0.5)

    def test_convergence(self):
        h, a = simulate(Team(), Team(), n=50000, seed=40)
        self.assertLess(abs((h > a).mean() - 0.5), 0.012)
        self.assertGreater(np.corrcoef(h, a)[0, 1], 0)
        with self.assertRaises(ValueError):
            simulate(Team(), Team(), n=999)

    def test_no_same_day_updates(self):
        d = pd.DataFrame(
            {
                "game_date": ["A", "A", "B", "C"],
                "season": 1,
                "home_team": "A",
                "away_team": "B",
                "neutral_site": 0,
                "margin_home": 5.0,
                "total_points": 140.0,
            }
        )
        old = states(d)
        d.loc[1:, "margin_home"] = -99
        new = states(d)
        np.testing.assert_equal(old[:2], new[:2])
        self.assertNotEqual(old[2, 0], new[2, 0])

    def test_stacking_prefix(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(0.1, 0.9, (120, 3))
        y = rng.integers(0, 2, 120)
        dates = np.repeat(
            pd.date_range("2024-01-01", periods=60).strftime("%Y-%m-%d").values, 2
        )
        base, w = stack(x, y, dates)
        self.assertTrue(base.iloc[:40].isna().all().all())
        y[80:] = 1 - y[80:]
        pd.testing.assert_frame_equal(base[:80], stack(x, y, dates)[0][:80])
        self.assertAlmostEqual(sum(w[0][1:]), 1)
        np.testing.assert_equal(blocks(dates, np.ones(120)), [1.0, 1.0])

    def test_execution(self):
        t = ["2026-01-01T0" + str(i) + ":00:00Z" for i in range(4)]
        with self.assertRaises(ValueError):
            asof(t[3], t[1], t[0], t[2])
        frame = pd.DataFrame(
            [
                {
                    "game_id": 1,
                    "start": t[3],
                    "predicted": t[2],
                    "cutoff": t[0],
                    "quoted": t[1],
                    "ask": 0.6,
                    "fee": 0.01,
                    "slippage": 0.01,
                    "depth": 2,
                    "close": 0.65,
                    "outcome": 0,
                }
            ]
        )
        self.assertEqual(execution(frame)["scenario_roi"], -1)
        with self.assertRaises(ValueError):
            execution(pd.concat([frame, frame]))


class TestScenarios(unittest.TestCase):
    def test_sports(self):
        from .scenarios import football, hockey, nba, ncaab_context, settle_count

        z = [0.0, 0.0]
        f = football(z, [0.42, 0.41], z, z, 14, 23)
        self.assertEqual(f.shape, (2, 1000))
        self.assertGreaterEqual(f.min(), 0)
        scores, shootouts = hockey(
            [29, 31],
            [0.08, 0.08],
            [0.7, 0.6],
            [0.005, 0.006],
            [0.2, 0.17],
            [0.81, 0.83],
            77,
        )
        self.assertTrue((scores[0] != scores[1]).all())
        self.assertTrue(shootouts.any())
        roster = {
            "minutes": [35] * 8,
            "availability": [1] * 7 + [0.5],
            "impact": np.ones(8),
            "usage": np.ones(8),
        }
        result, teams = nba(roster, roster, z, 100, 13)
        self.assertTrue((result[0] != result[1]).all())
        for minutes, attempts, _ in teams:
            np.testing.assert_allclose(minutes.sum(1), 240)
            self.assertFalse(attempts[minutes == 0].any())
        self.assertEqual(
            settle_count(
                6, 5, appeared=True, void_dnp=True, includes_ot=False, regulation=5
            ),
            "push",
        )
        self.assertEqual(
            settle_count(
                None, 5, appeared=False, void_dnp=True, includes_ot=True, regulation=0
            ),
            "void",
        )
        ts = ["2026-01-01T0" + str(i) + ":00:00Z" for i in range(3)]
        h, a = ncaab_context(
            Team(),
            Team(),
            69,
            start=ts[2],
            prediction=ts[1],
            as_of=ts[0],
            availability=[0.5, 1],
            impact=[2, 1],
            travel=z,
            seed=1,
            n=1000,
        )
        self.assertFalse((h == a).any())


class TestMarket(unittest.TestCase):
    def test_timestamp_quorum_and_residual(self):
        from .consensus import consensus, residual

        ts = ["2026-01-01T0" + str(i) + ":00:00Z" for i in range(4)]
        quotes = pd.DataFrame(
            {
                "game_id": 1,
                "market": "ML",
                "line": None,
                "rules": "OT",
                "book": ["a", "b", "b"],
                "observed": [ts[1], ts[1], ts[2]],
                "published": ts[0],
                "decimal_yes": [2.0, 2.0, 1.2],
                "decimal_no": 2.0,
            }
        )
        self.assertEqual(consensus(quotes, ts[3], ts[1], ts[1]), (0.5, 0.0, 2))
        with self.assertRaises(ValueError):
            consensus(quotes, ts[3], ts[2], ts[1])
        day = pd.date_range("2025-01-01", periods=120, tz="UTC")
        frame = pd.DataFrame(
            {
                "game_id": range(120),
                "sport": "NCAAB",
                "market": "ML",
                "rules": "OT",
                "predicted": day,
                "cutoff": day,
                "quoted": day,
                "start": day + pd.Timedelta("2h"),
                "settled": day + pd.Timedelta("6h"),
                "forecast": 0.6,
                "consensus": 0.51,
                "outcome": np.arange(120) % 2,
            }
        )
        obs = residual(frame)
        self.assertTrue(obs.assisted[:100].isna().all())
        np.testing.assert_allclose(obs.assisted[100:], 0.51)
