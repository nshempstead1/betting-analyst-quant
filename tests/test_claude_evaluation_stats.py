"""Checks that Claude's inference helpers find real effects and reject invented ones."""

from __future__ import annotations

import unittest

import numpy as np

from research.providers.claude.evaluation.stats import (
    calibration_line,
    clustered_paired_bootstrap,
    fit_market_pool,
    market_add_value,
    reality_check,
)


def _sig(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class ClusteredBootstrapTests(unittest.TestCase):
    def test_duplicated_rows_within_a_cluster_do_not_shrink_the_interval(self) -> None:
        rng = np.random.default_rng(1)
        d = rng.normal(0.0, 1.0, 80)
        one = clustered_paired_bootstrap(d, np.arange(80))
        ten = clustered_paired_bootstrap(np.repeat(d, 10), np.repeat(np.arange(80), 10))
        width = lambda r: r["ci95"][1] - r["ci95"][0]  # noqa: E731
        self.assertAlmostEqual(width(one), width(ten), places=6)

    def test_interval_covers_zero_at_roughly_the_nominal_rate(self) -> None:
        rng = np.random.default_rng(2)
        hits = 0
        for i in range(200):
            effect = np.repeat(rng.normal(0, 1, 60), 5) + rng.normal(0, 1, 300)
            lo, hi = clustered_paired_bootstrap(effect, np.repeat(np.arange(60), 5), n_boot=800, seed=i)["ci95"]
            hits += lo <= 0 <= hi
        self.assertGreater(hits / 200, 0.89)


class RealityCheckTests(unittest.TestCase):
    def test_best_of_many_useless_variants_is_not_significant(self) -> None:
        rng = np.random.default_rng(3)
        false_alarms = naive_alarms = 0
        for i in range(100):
            rep = reality_check(rng.normal(0, 1, (250, 25)), np.arange(250), n_boot=500, seed=i)
            false_alarms += rep["p_selection_adjusted"] < 0.05
            naive_alarms += rep["p_single_test"] < 0.05
        self.assertLess(false_alarms, 13)
        self.assertGreater(naive_alarms, 40)

    def test_a_real_improvement_survives_the_adjustment(self) -> None:
        rng = np.random.default_rng(4)
        d = rng.normal(0, 1, (500, 25))
        d[:, 7] -= 0.3
        rep = reality_check(d, np.arange(500), n_boot=1000)
        self.assertEqual(rep["best_index"], 7)
        self.assertLess(rep["p_selection_adjusted"], 0.01)


class MarketPoolTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(5)
        n = 4000
        self.market_z = rng.normal(0, 0.8, n)
        self.private_z = rng.normal(0, 0.5, n)
        self.noise_z = rng.normal(0, 0.5, n)
        self.y = (rng.random(n) < _sig(self.market_z + self.private_z)).astype(float)
        self.clusters = np.repeat(np.arange(n // 20), 20)

    def test_model_with_private_information_earns_weight(self) -> None:
        rep = market_add_value(
            _sig(self.market_z + self.private_z), _sig(self.market_z), self.y, self.clusters, n_boot=100
        )
        self.assertGreater(rep["weight_ci95"][0], 0.5)
        self.assertLess(rep["walk_forward_vs_market"]["ci95"][1], 0.0)

    def test_calibration_line_detects_overconfidence(self) -> None:
        z = self.market_z + self.private_z
        self.assertAlmostEqual(calibration_line(_sig(z), self.y)["slope"], 1.0, delta=0.1)
        self.assertAlmostEqual(calibration_line(_sig(2 * z), self.y)["slope"], 0.5, delta=0.05)

    def test_noisy_copy_of_the_market_earns_no_weight(self) -> None:
        w = fit_market_pool(_sig(self.market_z + self.noise_z), _sig(self.market_z), self.y)
        self.assertLess(abs(w), 0.15)


if __name__ == "__main__":
    unittest.main()
