"""Synthetic regressions for the V4.2 historical decision rule."""

import unittest

from betting_analyst.replay_2025.validation_gate import evaluate_gate


def _gate(**overrides):
    evidence = dict(
        delta_ll=-0.001, delta_brier=0, ece=0.025, cal_slope=1.12,
        matched_games=400, timing_verified=True, timing_violations=0,
        baseline_roi=1.5, candidate_roi=2.0, candidate_roi_ci=(0.1, 3.9),
        baseline_dd=1000.0, candidate_dd=1000.0,
    )
    return evaluate_gate(**{**evidence, **overrides})


class TestReplayGate(unittest.TestCase):
    def test_drawdown_cannot_increase_even_by_one_cent(self):
        self.assertEqual(_gate()[0], "VALIDATED_IMPROVEMENT")
        self.assertEqual(_gate(candidate_dd=1000.01), ("INCONCLUSIVE", "DRAWDOWN_INCREASED"))

    def test_losing_less_is_insufficient(self):
        self.assertEqual(_gate(baseline_roi=-5.0, candidate_roi=-4.0,
                               candidate_roi_ci=(-7.0, -1.0))[0], "INCONCLUSIVE")
        self.assertEqual(_gate(baseline_roi=2.01)[0], "INCONCLUSIVE")
        for interval in (None, (None, None), (float("nan"), 2), (-1, 5), (0, 4), (3, 1)):
            with self.subTest(interval=interval):
                self.assertEqual(_gate(candidate_roi_ci=interval)[0], "INCONCLUSIVE")

    def test_unverified_or_unmatched_evidence(self):
        for field, value in (("matched_games", 0), ("matched_games", None),
                             ("timing_verified", False), ("timing_verified", None),
                             ("timing_violations", None), ("candidate_dd", None),
                             ("delta_ll", float("nan")), ("baseline_roi", float("inf"))):
            with self.subTest(field=field, value=value):
                verdict, reason = _gate(**{field: value})
                self.assertEqual(verdict, "INCONCLUSIVE")
                if field.startswith("timing"):
                    self.assertIn("UNVERIFIED_TIMING", reason)

    def test_known_failures_survive_missing_profitability_evidence(self):
        for change in (dict(timing_violations=1), dict(delta_ll=0.00001), dict(ece=0.036)):
            with self.subTest(change=change):
                self.assertEqual(_gate(timing_verified=False, candidate_roi=None, **change)[0], "FAILED")

    def test_predictive_and_calibration_gates(self):
        self.assertEqual(_gate(delta_ll=0)[0], "INCONCLUSIVE")
        self.assertEqual(_gate(delta_brier=0.001)[0], "INCONCLUSIVE")
        self.assertEqual(_gate(ece=0.035)[0], "INCONCLUSIVE")
        self.assertEqual(_gate(cal_slope=0.87)[0], "INCONCLUSIVE")
        self.assertEqual(_gate(cal_slope=0.87, baseline_longshot_bias=0.10,
                               candidate_longshot_bias=0.06)[0], "VALIDATED_IMPROVEMENT")
        self.assertEqual(_gate(cal_slope=0.87, baseline_longshot_bias=0.10,
                               candidate_longshot_bias=-0.11)[0], "INCONCLUSIVE")
