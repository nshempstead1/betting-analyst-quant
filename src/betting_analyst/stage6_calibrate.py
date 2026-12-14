"""Stage 6: Probability Calibration, Reliability Audits, Market Blending & Feature Weight Loops."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class GradedPrediction:
    game_id: str
    sport: str
    predicted_prob: float
    actual_outcome: int  # 1 if hit, 0 if miss
    script_accuracy: float  # 0.0 to 1.0 post-game audit score


def brier_score(preds: Iterable[GradedPrediction]) -> float:
    """Compute mean squared probability error (lower is better)."""
    items = list(preds)
    if not items:
        raise ValueError("Need at least one prediction.")
    return sum((p.predicted_prob - p.actual_outcome) ** 2 for p in items) / len(items)


def log_loss(preds: Iterable[GradedPrediction], eps: float = 1e-6) -> float:
    """Compute binary log-loss across graded predictions (lower is better)."""
    items = list(preds)
    if not items:
        raise ValueError("Need at least one prediction.")
    total = 0.0
    for p in items:
        prob = min(max(p.predicted_prob, eps), 1.0 - eps)
        total -= (p.actual_outcome * math.log(prob)) + ((1 - p.actual_outcome) * math.log(1.0 - prob))
    return total / len(items)


def reliability_bins(
    preds: Iterable[GradedPrediction],
    n_bins: int = 10,
) -> list[dict[str, float]]:
    """Group predictions into probability bins to audit calibration (predicted vs actual hit rate)."""
    items = list(preds)
    if not items:
        raise ValueError("Need at least one prediction.")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    probs = np.array([p.predicted_prob for p in items], dtype=np.float64)
    outcomes = np.array([p.actual_outcome for p in items], dtype=np.float64)

    bins: list[dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_pred = float(np.mean(probs[mask]))
        avg_obs = float(np.mean(outcomes[mask]))
        bins.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": float(count),
                "avg_predicted": round(avg_pred, 4),
                "actual_rate": round(avg_obs, 4),
                "abs_gap": round(abs(avg_pred - avg_obs), 4),
            }
        )
    return bins


def expected_calibration_error(preds: Iterable[GradedPrediction], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (weighted average |predicted - actual| across bins)."""
    items = list(preds)
    if not items:
        raise ValueError("Need at least one prediction.")
    bins = reliability_bins(items, n_bins=n_bins)
    n = len(items)
    ece = sum((b["count"] / n) * b["abs_gap"] for b in bins)
    return round(float(ece), 6)


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class PlattCalibrator:
    """Out-of-fold Platt (logistic) calibrator mapping raw probabilities to calibrated probabilities."""

    def __init__(self) -> None:
        self.slope: float = 1.0
        self.intercept: float = 0.0
        self.is_fitted: bool = False

    def fit(self, probs: Sequence[float], outcomes: Sequence[int]) -> "PlattCalibrator":
        from sklearn.linear_model import LogisticRegression

        p = np.asarray(probs, dtype=np.float64)
        y = np.asarray(outcomes, dtype=np.int64)
        if len(p) < 20 or len(np.unique(y)) < 2:
            self.slope, self.intercept, self.is_fitted = 1.0, 0.0, False
            return self
        logits = _logit(p).reshape(-1, 1)
        lr = LogisticRegression(C=2.0, solver="lbfgs")
        lr.fit(logits, y)
        self.slope = float(lr.coef_[0, 0])
        self.intercept = float(lr.intercept_[0])
        self.is_fitted = True
        return self

    def transform(self, probs: Sequence[float]) -> np.ndarray:
        p = np.asarray(probs, dtype=np.float64)
        if not self.is_fitted:
            return np.clip(p, 1e-4, 1.0 - 1e-4)
        cal = _sigmoid(self.slope * _logit(p) + self.intercept)
        return np.clip(cal, 1e-4, 1.0 - 1e-4)

    def predict_one(self, prob: float) -> float:
        return float(self.transform([prob])[0])


def blend_with_market(
    model_prob: float,
    market_fair_prob: float,
    model_weight: float = 0.35,
) -> float:
    """Bayesian log-odds shrinkage combining model probability with sharp no-vig market price.

    Prevents phantom +EV plays when the market has priced in unmodeled injury/lineup news.
    """
    if not 0.0 <= model_weight <= 1.0:
        raise ValueError("model_weight must be in [0, 1].")
    lm = float(_logit(np.array([model_prob]))[0])
    lk = float(_logit(np.array([market_fair_prob]))[0])
    blended_logit = model_weight * lm + (1.0 - model_weight) * lk
    return float(_sigmoid(np.array([blended_logit]))[0])


def optimize_blend_weight(
    model_probs: Sequence[float],
    market_probs: Sequence[float],
    outcomes: Sequence[int],
    grid_steps: int = 41,
) -> tuple[float, float]:
    """Grid-search optimal model_weight in [0, 1] minimizing binary log-loss."""
    mp = np.asarray(model_probs, dtype=np.float64)
    kp = np.asarray(market_probs, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    lm = _logit(mp)
    lk = _logit(kp)

    best_w = 0.5
    best_ll = float("inf")
    for w in np.linspace(0.0, 1.0, grid_steps):
        p = np.clip(_sigmoid(w * lm + (1.0 - w) * lk), 1e-6, 1.0 - 1e-6)
        ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if ll < best_ll:
            best_ll = ll
            best_w = float(w)
    return round(best_w, 4), round(best_ll, 6)


def update_feature_weights(
    weights: dict[str, float],
    feature_errors: dict[str, float],
    learning_rate: float = 0.05,
) -> dict[str, float]:
    """Update and re-normalize sport model feature weights from post-game audit errors."""
    updated = {
        k: max(0.01, weights[k] * (1.0 - learning_rate * feature_errors.get(k, 0.0)))
        for k in weights
    }
    norm = sum(updated.values())
    return {k: round(v / norm, 4) for k, v in updated.items()}
