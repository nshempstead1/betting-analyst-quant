"""Synthetic strategy gates and prefix-invariance regression tests."""
import unittest
import numpy as np
import pandas as pd
import strategy_trial as s


def games():
    k = np.arange(950)
    return pd.DataFrame(dict(game_id=k.astype(str),
                             game_date=pd.date_range("2022-07-01", periods=len(k)).strftime("%Y-%m-%d"),
                             home_team=(k % 4).astype(str), away_team=((k + 1) % 4).astype(str),
                             home_score=60 + k % 17, away_score=50 + k % 19))


class Strategy(unittest.TestCase):
    def test_prefix_embargo_and_frozen_fit(self):
        g = games()
        f, m = s.forecasts(g, 2025)
        g.loc[g.game_date.ge("2025-01-01"), "home_score"] += 100
        f2, m2 = s.forecasts(g, 2025)
        self.assertEqual(m, m2)
        np.testing.assert_allclose(f.p_home.iloc[:2], f2.p_home.iloc[:2])
        self.assertFalse(np.allclose(f.p_home, f2.p_home))
        self.assertEqual(s.forecasts(g[g.game_date.lt("2025-01-01")], 2024)[1]["model_sha256"], m["model_sha256"])

    def test_integer_push_charged_and_mass_conserved(self):
        d = pd.DataFrame(dict(margin=[3.], actual_margin=[3], margin_sd=[9.], spread_home=[-3.],
                              spread_home_odds=[2.4], spread_away_odds=[1.6], game_date=["d"], game_id=["1"]))
        a, b, outcome, *_ = s.outcomes(d, "SPREAD")
        self.assertLess(float(a[0] + b[0]), 1)
        self.assertEqual(outcome[0], 0)
        book, _ = s.paired_book(d, "SPREAD")
        bets = s.pick(s.choices(book, "U02"), 3, "all")
        self.assertEqual(s.stats(bets, 30)["net_usd"], -1.)
        self.assertEqual(s.stats(bets, 30)["pushes"], 1)
        self.assertAlmostEqual(s.choices(book, "U02").ev.iloc[0], a[0]*1.4 - b[0] - .01)

    def test_price_and_side_checks(self):
        d = pd.DataFrame(dict(p_home=.63, actual_margin=1, game_date="day", game_id=list("abcd"),
                              ml_home=[1.2, 2, 2, 1.9], ml_away=[1.2, np.nan, 1.7, 1.95],
                              spread_home=[0, 0, -7, 1]))
        book, counts = s.paired_book(d, "ML")
        self.assertEqual(counts["excluded"], 2)
        self.assertEqual(book.game.tolist(), ["d"])

    def test_shrink_and_choices_do_not_use_result(self):
        d = pd.DataFrame(dict(day=["d"], game=["x"], a=2., b=2., q=.5, p=.6, r=.4, result=-1))
        direct = s.choices(d, "U02")
        shrink = s.choices(d, "shrink")
        self.assertAlmostEqual(direct.ev[0], .19)
        self.assertAlmostEqual(shrink.ev[0], .04)
        d["result"] = 1
        self.assertEqual(direct.ev[0], s.choices(d, "U02").ev[0])
        self.assertTrue(s.pick(shrink, 5, "all").empty)

    def test_no_price_or_one_date_no_qualification(self):
        self.assertIsNone(s.choose({})["selected"])
        d = pd.DataFrame(dict(day="d", game=np.arange(75), odds=2., outcome=1))
        self.assertFalse(s.stats(d, 30)["passed"])
        with self.assertRaisesRegex(ValueError, "repeated"):
            s.stats(pd.concat([d, d]), 30)

    def test_penalty_and_halves(self):
        d = pd.DataFrame(dict(day=np.arange(100), game=np.arange(100), odds=2., outcome=1))
        d.loc[:20, "outcome"] = -1
        self.assertLess(s.stats(d, 30)["lower"], s.stats(d, 1)["lower"])
        d.loc[:30, "outcome"] = -1
        self.assertFalse(s.stats(d, 30)["passed"])

    def test_cannot_score_without_freeze(self):
        with self.assertRaises(ValueError):
            s.freeze_or_score(None, 2025)
