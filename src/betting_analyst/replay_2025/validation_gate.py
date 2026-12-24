"""V4.2 historical development gate. A pass never authorizes live promotion."""

from __future__ import annotations

from math import isfinite
from numbers import Integral, Real
from typing import Optional, Tuple


def _finite(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def evaluate_gate(
    *,
    delta_ll: Optional[float],
    delta_brier: Optional[float],
    ece: Optional[float],
    cal_slope: Optional[float],
    matched_games: Optional[int],
    timing_verified: Optional[bool],
    timing_violations: Optional[int],
    baseline_roi: Optional[float],
    candidate_roi: Optional[float],
    candidate_roi_ci: Optional[Tuple[float, float]],
    baseline_dd: Optional[float],
    candidate_dd: Optional[float],
    baseline_longshot_bias: Optional[float] = None,
    candidate_longshot_bias: Optional[float] = None,
) -> Tuple[str, str]:
    """Apply V42_PREREGISTERED_GATE.md on one prespecified, paired horizon.

    The caller supplies the common eligible games before selecting plays, raw
    candidate-minus-baseline deltas, same-unit ROI and clustered 95% bounds,
    and positive drawdown magnitudes. Use None for unavailable evidence. Any
    bias comparison must be on matched, timing-verified ML odds above 5.0.
    """
    failures = []
    if _finite(timing_violations) and timing_violations > 0:
        failures.append("TIMING_VIOLATION")
    if _finite(delta_ll) and delta_ll > 0:
        failures.append("WORSE_LOG_LOSS")
    if _finite(ece) and ece > 0.035:
        failures.append("EXCESS_CALIBRATION_ERROR")

    missing = []
    if (timing_verified is not True or not isinstance(timing_violations, Integral)
            or isinstance(timing_violations, bool) or timing_violations != 0):
        missing.append("UNVERIFIED_TIMING")
    if (not isinstance(matched_games, Integral) or isinstance(matched_games, bool)
            or matched_games <= 0):
        missing.append("NO_MATCHED_GAMES")
    if failures:
        return "FAILED", ",".join(failures + missing)
    if missing:
        return "INCONCLUSIVE", ",".join(missing)

    if not all(_finite(v) for v in (delta_ll, delta_brier, ece, cal_slope,
                                    baseline_roi, candidate_roi, baseline_dd, candidate_dd)):
        return "INCONCLUSIVE", "MISSING_OR_NONFINITE_METRICS"
    if ece < 0 or min(baseline_dd, candidate_dd) < 0:
        return "INCONCLUSIVE", "INVALID_METRICS"
    if delta_ll >= 0 or delta_brier > 0:
        return "INCONCLUSIVE", "PREDICTIVE_CRITERIA_UNMET"

    # A sign flip to a larger error cannot count as reduced overconfidence.
    bias_reduced = (
        _finite(baseline_longshot_bias) and _finite(candidate_longshot_bias)
        and 0 < baseline_longshot_bias <= 1
        and abs(candidate_longshot_bias) <= 0.60 * baseline_longshot_bias
    )
    if ece > 0.025 or not (0.88 <= cal_slope <= 1.12 or bias_reduced):
        return "INCONCLUSIVE", "CALIBRATION_CRITERIA_UNMET"
    if candidate_roi <= 0 or candidate_roi < baseline_roi:
        return "INCONCLUSIVE", "NONPOSITIVE_OR_DEGRADED_ROI"
    if (not isinstance(candidate_roi_ci, (tuple, list)) or len(candidate_roi_ci) != 2
            or not all(_finite(v) for v in candidate_roi_ci)
            or not 0 < candidate_roi_ci[0] <= candidate_roi_ci[1]):
        return "INCONCLUSIVE", "ROI_INTERVAL_UNRESOLVED"
    if candidate_dd > baseline_dd:
        return "INCONCLUSIVE", "DRAWDOWN_INCREASED"
    return "VALIDATED_IMPROVEMENT", "MATCHED_HISTORICAL_GATE_PASSED"
