"""The variance-scaling tester must find real heteroskedasticity and must not invent it."""

import unittest

import numpy as np
import pandas as pd

from research.r2.sigma_test import GAMMAS, multiplier, sigma_scaling_report


def synth(n=8000, informative=True, seed=0, with_market=True):
    rng = np.random.default_rng(seed)
    hat_m = rng.uniform(6, 20, n)
    hat_t = rng.uniform(8, 24, n)
    pm = rng.normal(0, 8, n)
    pt = rng.normal(220, 8, n)
    true_sm = hat_m if informative else np.full(n, 13.0)
    true_st = hat_t if informative else np.full(n, 16.0)
    margin = pm + rng.normal(0, 1, n) * true_sm
    total = pt + rng.normal(0, 1, n) * true_st
    df = pd.DataFrame({
        "game_date": pd.date_range("2025-01-01", periods=n, freq="h"), "game_id": np.arange(n),
        "pred_margin_home": pm, "pred_total": pt, "margin_home": margin, "total_points": total,
        "fold_margin_std": 13.0, "fold_total_std": 16.0, "r2_sigma_margin_hat": hat_m, "r2_sigma_total_hat": hat_t,
    })
    if with_market:  # lines deviate from the model, so the tail width actually matters
        df["market_spread_home"] = -pm + rng.normal(0, 8, n)
        df["market_total"] = pt + rng.normal(0, 8, n)
    return df


class MultiplierTests(unittest.TestCase):
    def test_uses_only_prior_games(self) -> None:
        x = pd.Series(np.random.default_rng(1).uniform(5, 15, 800))
        base = multiplier(x, 1.0)
        y = x.copy()
        y.iloc[600:] = 1000.0  # change the future
        pd.testing.assert_series_equal(base.iloc[:600], multiplier(y, 1.0).iloc[:600])

    def test_gamma_zero_is_identity_and_warmup_is_neutral(self) -> None:
        x = pd.Series(np.random.default_rng(2).uniform(5, 15, 500))
        self.assertTrue((multiplier(x, 0.0) == 1.0).all())
        self.assertTrue((multiplier(x, 1.0).iloc[:200] == 1.0).all())  # not enough prior games yet


class ReportTests(unittest.TestCase):
    def test_finds_real_heteroskedasticity(self) -> None:
        rep = sigma_scaling_report(synth(informative=True))
        for key in ("ml_win", "spread_cover", "total_over"):
            r = rep[key]
            self.assertGreaterEqual(r["gamma_selected"], 1.0, key)
            self.assertLess(r["heldout_d_ll"], 0, key)
        for key in ("spread_cover", "total_over"):
            self.assertLess(rep[key]["heldout_d_ll_ci95"][1], 0.0, key)  # significant where the lines deviate from the model

    def test_does_not_invent_signal_when_variance_is_constant(self) -> None:
        rep = sigma_scaling_report(synth(informative=False, seed=5))
        for key in ("ml_win", "spread_cover", "total_over"):
            lo, hi = rep[key]["heldout_d_ll_ci95"]
            self.assertTrue(lo <= 0.0005 or rep[key]["gamma_selected"] == 0.0, (key, lo, hi))
            self.assertGreater(rep[key]["heldout_d_ll"], -0.01, key)

    def test_selection_uses_first_half_only_and_reports_both_halves(self) -> None:
        rep = sigma_scaling_report(synth(n=2000))
        r = rep["ml_win"]
        self.assertEqual(r["n_first"] + r["n_second"], 2000)
        self.assertEqual(set(r["first_half_ll_by_gamma"]), {str(g) for g in GAMMAS})

    def test_market_targets_skipped_without_lines(self) -> None:
        rep = sigma_scaling_report(synth(with_market=False))
        self.assertIn("ml_win", rep)
        self.assertNotIn("spread_cover", rep)
        self.assertNotIn("total_over", rep)


if __name__ == "__main__":
    unittest.main()
