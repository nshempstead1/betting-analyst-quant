"""The market-information tester must say 'model adds nothing' when true and 'model adds information' when true."""

import unittest

import numpy as np
import pandas as pd

from research.r2.market_info import blend_test, full_report, scale_test, segment_gaps


def world(n=9000, sd_market=0.05, sd_model=0.5, seed=0, b2b_extra=0.0):
    """Latent truth; the market and the model each see it through their own noise."""
    rng = np.random.default_rng(seed)
    ell = rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-ell))).astype(int)
    b2b = (rng.random(n) < 0.25).astype(int)
    model_noise = rng.normal(0, 1, n) * (sd_model + b2b_extra * b2b)
    lm, lc = ell + model_noise, ell + rng.normal(0, sd_market, n)
    mu = 4.0 * ell                                              # true expected margin
    margin = mu + rng.normal(0, 12, n)
    total = 220 + rng.normal(0, 1, n) * 5 + rng.normal(0, 14, n)
    return pd.DataFrame({
        "game_date": pd.date_range("2025-01-01", periods=n, freq="h"), "game_id": np.arange(n), "home_win": y,
        "prob_final_hybrid": 1 / (1 + np.exp(-lm)), "market_fair_prob_home": 1 / (1 + np.exp(-lc)),
        "pred_margin_home": mu + model_noise * 4.0, "market_spread_home": -(mu + rng.normal(0, 4.0 * sd_market, n)), "margin_home": margin,
        "pred_total": total - rng.normal(0, 6 + 10 * sd_model, n), "market_total": total + rng.normal(0, 0.4, n) * 0 + rng.normal(0, 6 * sd_market, n),
        "total_points": total + rng.normal(0, 14, n),
        "home_prior_games": rng.integers(4, 70, n), "away_prior_games": rng.integers(4, 70, n),
        "home_is_b2b": b2b, "away_is_b2b": np.zeros(n, int), "neutral_site": (rng.random(n) < 0.1).astype(int),
    })


class BlendTests(unittest.TestCase):
    def test_noisy_model_adds_nothing_beyond_an_informed_market(self) -> None:
        r = blend_test(world(sd_market=0.05, sd_model=0.6))
        self.assertLessEqual(r["a_selected_first_half"], 0.15)
        self.assertGreater(r["heldout_model_minus_close"]["mean"], 0.02)           # model alone is clearly worse
        self.assertGreater(r["heldout_blend_minus_close"]["ci95"][1], -1e-4)       # blend does not beat the close

    def test_model_that_sees_more_than_a_noisy_market_is_detected(self) -> None:
        r = blend_test(world(sd_market=0.7, sd_model=0.1, seed=2))
        self.assertGreaterEqual(r["a_selected_first_half"], 0.7)
        self.assertLess(r["heldout_blend_minus_close"]["ci95"][1], 0.0)            # significant held-out improvement
        self.assertLess(r["heldout_model_minus_close"]["mean"], 0.0)

    def test_split_is_chronological_and_rows_without_a_line_are_dropped(self) -> None:
        w = world(n=2000)
        w.loc[:99, "market_fair_prob_home"] = np.nan
        r = blend_test(w)
        self.assertEqual(r["n"], 1900)
        self.assertEqual(r["n_first"] + r["n_second"], 1900)


class ScaleTests(unittest.TestCase):
    def test_margin_and_total_adjustments_do_not_invent_information(self) -> None:
        s = scale_test(world(sd_market=0.05, sd_model=0.6, seed=4))
        self.assertAlmostEqual(s["margin"]["k_first_half"], 0.0, delta=0.15)
        self.assertGreater(s["margin"]["heldout_adjusted_minus_close"]["ci95"][1], -0.02)
        self.assertGreater(s["margin"]["heldout_mae_model_only"], s["margin"]["heldout_mae_close"])

    def test_informative_model_gets_a_positive_k_and_lower_mae(self) -> None:
        s = scale_test(world(sd_market=0.8, sd_model=0.05, seed=6))
        self.assertGreater(s["margin"]["k_first_half"], 0.5)
        self.assertLess(s["margin"]["heldout_adjusted_minus_close"]["ci95"][1], 0.0)


class SegmentTests(unittest.TestCase):
    def test_gap_is_localised_to_the_segment_where_the_model_is_worse(self) -> None:
        rows = segment_gaps(world(sd_model=0.15, b2b_extra=0.8, seed=8))
        b2b = {r["bucket"]: r for r in rows if r["segment"] == "back-to-back"}
        self.assertTrue(b2b["either team on a back-to-back"]["significant"])
        self.assertGreater(b2b["either team on a back-to-back"]["mean_gap_ll"], b2b["neither"]["mean_gap_ll"] + 0.03)

    def test_full_report_shape(self) -> None:
        rep = full_report(world(n=3000))
        self.assertEqual(set(rep), {"oos_games", "blend", "scale", "segments"})
        self.assertTrue(all({"segment", "bucket", "n", "mean_gap_ll", "ci95", "significant"} <= set(r) for r in rep["segments"]))


if __name__ == "__main__":
    unittest.main()
