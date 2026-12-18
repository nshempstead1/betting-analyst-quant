"""Edge evidence: conservative verdicts, invalid closes never count, calibration z-scores behave."""

import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from betting_analyst.edge_evidence import MIN_VALID_FOR_ANY_VERDICT, edge_evidence, group_evidence, wilson

NOW = datetime.now(timezone.utc)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def row(gross_c, *, valid=True, model="m1", won=True, p=0.5, price=0.45, stake=10.0, rng=None):
    start = NOW - timedelta(days=1)
    cap = start - timedelta(minutes=20) if valid else start + timedelta(minutes=90)
    mid = price + gross_c / 100.0
    pnl = stake * ((1 / price) - 1) if won else -stake
    return {"status": "WON" if won else "LOST", "model_version": model, "price_paid": price, "effective_cost": price + 0.015,
            "closing_mid_prob": mid, "closing_yes_bid": mid - 0.005, "closing_yes_ask": mid + 0.005, "start_time": iso(start),
            "closing_captured_utc": iso(cap), "clv_cents": (mid - price - 0.015) * 100.0, "blended_prob": p, "raw_model_prob": p,
            "paper_stake_usd": stake, "paper_pnl_usd": pnl}


def rows_with_gross_mean(mean, n=200, sd=1.5, seed=0, **kw):
    g = np.random.default_rng(seed).normal(mean, sd, n)
    return [row(float(x), **kw) for x in g]


class VerdictTests(unittest.TestCase):
    def test_positive_needs_the_interval_above_zero_and_enough_bets(self) -> None:
        g = group_evidence(rows_with_gross_mean(+1.2, n=200))
        self.assertEqual(g["verdict_code"], "POSITIVE")
        self.assertGreater(g["gross_clv_ci95"][0], 0)
        self.assertEqual(g["more_valid_bets_needed"], 0)

    def test_no_edge_is_inconclusive_and_says_how_many_more_bets(self) -> None:
        g = group_evidence(rows_with_gross_mean(0.0, n=200, seed=3))
        self.assertEqual(g["verdict_code"], "INCONCLUSIVE")
        self.assertLessEqual(g["gross_clv_ci95"][0], 0.0)
        self.assertGreaterEqual(g["gross_clv_ci95"][1], 0.0)

    def test_small_positive_mean_reports_bets_needed(self) -> None:
        g = group_evidence(rows_with_gross_mean(+0.25, n=60, seed=1))
        self.assertEqual(g["verdict_code"], "INCONCLUSIVE")
        self.assertGreater(g["valid_bets_needed_to_resolve"], 60)
        self.assertEqual(g["more_valid_bets_needed"], g["valid_bets_needed_to_resolve"] - 60)

    def test_negative(self) -> None:
        g = group_evidence(rows_with_gross_mean(-1.5, n=150, seed=2))
        self.assertEqual(g["verdict_code"], "NEGATIVE")
        self.assertLess(g["gross_clv_ci95"][1], 0)

    def test_not_measurable_below_the_minimum(self) -> None:
        g = group_evidence(rows_with_gross_mean(+3.0, n=MIN_VALID_FOR_ANY_VERDICT - 1))
        self.assertEqual(g["verdict_code"], "NOT_MEASURABLE")

    def test_positive_requires_100_valid_closes_even_if_interval_clears_zero(self) -> None:
        g = group_evidence(rows_with_gross_mean(+4.0, n=50, sd=1.0))
        self.assertGreater(g["gross_clv_ci95"][0], 0)
        self.assertEqual(g["verdict_code"], "INCONCLUSIVE")  # clears zero but under 100 valid closes


class InvalidClosesNeverCountTests(unittest.TestCase):
    def test_wild_post_kickoff_clv_does_not_move_the_statistics(self) -> None:
        good = rows_with_gross_mean(0.0, n=120, seed=5)
        junk = [row(float(x), valid=False) for x in np.random.default_rng(9).normal(-40, 25, 300)]
        clean_only = group_evidence(good)
        mixed = group_evidence(good + junk)
        self.assertEqual(mixed["valid_closes"], 120)
        self.assertEqual(mixed["gross_clv_cents"], clean_only["gross_clv_cents"])
        self.assertEqual(mixed["verdict_code"], clean_only["verdict_code"])
        self.assertAlmostEqual(mixed["valid_share_pct"], 100 * 120 / 420, places=1)

    def test_data_quality_counts_reasons(self) -> None:
        ev = edge_evidence(rows_with_gross_mean(0.0, n=40) + [row(5.0, valid=False) for _ in range(10)])
        self.assertEqual(ev["data_quality"]["close_reasons"]["ok"], 40)
        self.assertEqual(ev["data_quality"]["close_reasons"]["captured_after_start"], 10)

    def test_model_with_no_valid_closes_is_not_measurable(self) -> None:
        ev = edge_evidence(rows_with_gross_mean(0.0, n=80, model="old") + [row(1.0, valid=False, model="new") for _ in range(100)])
        self.assertEqual(ev["by_model"]["new"]["verdict_code"], "NOT_MEASURABLE")
        self.assertEqual(ev["by_model"]["new"]["valid_closes"], 0)
        self.assertEqual(ev["by_model"]["old"]["valid_closes"], 80)


class CalibrationAndRoiTests(unittest.TestCase):
    def test_outcomes_drawn_from_the_models_own_probabilities_are_calibrated(self) -> None:
        rng = np.random.default_rng(4)
        rows = []
        for _ in range(600):
            p = float(rng.uniform(0.3, 0.7))
            rows.append(row(0.0, won=bool(rng.random() < p), p=p))
        z = group_evidence(rows)["calibration_blended"]["z"]
        self.assertLess(abs(z), 3.0)

    def test_overstated_model_probabilities_give_a_large_negative_z(self) -> None:
        rng = np.random.default_rng(6)
        rows = [row(0.0, won=bool(rng.random() < 0.40), p=0.55) for _ in range(500)]
        g = group_evidence(rows)
        self.assertLess(g["calibration_blended"]["z"], -4.0)
        self.assertLess(g["taker_roi_ci95"][1], 100)  # interval present

    def test_roi_interval_present_and_ordered(self) -> None:
        g = group_evidence(rows_with_gross_mean(0.0, n=100, seed=7))
        lo, hi = g["taker_roi_ci95"]
        self.assertLessEqual(lo, g["taker_roi_pct"])
        self.assertGreaterEqual(hi, g["taker_roi_pct"])

    def test_deterministic_with_fixed_seed(self) -> None:
        r = rows_with_gross_mean(0.3, n=80, seed=8)
        self.assertEqual(group_evidence(r), group_evidence(r))

    def test_wilson(self) -> None:
        lo, hi = wilson(50, 100)
        self.assertAlmostEqual(lo, 40.4, delta=0.3)
        self.assertAlmostEqual(hi, 59.6, delta=0.3)
        self.assertIsNone(wilson(0, 0))


if __name__ == "__main__":
    unittest.main()
