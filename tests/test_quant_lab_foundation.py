"""Synthetic, offline tests for the research-only foundation."""
import unittest
from datetime import datetime, timedelta, timezone
from research.quant_lab.contracts import FAMILIES, Experiment, Forecast, evaluate_binary


class QuantLabFoundationTests(unittest.TestCase):
    def setUp(self):
        self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.f = Forecast("synthetic", self.t, self.t, .75)
        self.labels = {("synthetic", self.t): 1}

    def test_matrix(self):
        self.assertEqual(len(set(FAMILIES)), 15)

    def test_manifest(self):
        Experiment("openai", "NFL", "v1", "code", "data", "config", "split", "test")
        with self.assertRaises(ValueError):
            Experiment("unknown", "NFL", "v1", "code", "data", "config", "split", "test")

    def test_score(self):
        result = evaluate_binary([self.f], self.labels)
        self.assertEqual(result["count"], 1)
        self.assertAlmostEqual(result["brier"], .0625)
        self.assertAlmostEqual(result["log_loss"], .2876820724517809)

    def test_invalid_forecasts(self):
        for p in (float("nan"), float("inf"), -.1, 1.1):
            with self.assertRaises(ValueError):
                Forecast("synthetic", self.t, self.t, p)
        with self.assertRaises(ValueError):
            Forecast("synthetic", self.t, self.t + timedelta(seconds=1), .5)
        with self.assertRaises(ValueError):
            Forecast("synthetic", self.t.replace(tzinfo=None), self.t, .5)

    def test_cohort_integrity(self):
        for rows, labels in (([], {}), ([self.f, self.f], self.labels),
                             ([self.f], {}), ([self.f], {("synthetic", self.t): 2}),
                             ([self.f], {("synthetic", self.t + timedelta(seconds=1)): 1})):
            with self.assertRaises(ValueError):
                evaluate_binary(rows, labels)


if __name__ == "__main__":
    unittest.main()
