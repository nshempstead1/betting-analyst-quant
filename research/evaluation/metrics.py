"""Phase 5 — Core Proper Scoring Rules, Calibration, Paper ROI, Drawdown & Paired Block-Bootstrap CIs.

Strictly offline, deterministic, and read-only. Never fabricates missing metrics:
when an input array (e.g. closing odds or margins) is unavailable, the metric is
explicitly returned as `None` alongside `n_obs = 0`.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

EPS = 1e-6


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0 - EPS)


def compute_log_loss(y_true: Sequence[float], probs: Sequence[float]) -> float | None:
    y = np.asarray(y_true, dtype=np.float64)
    p = _clip_probs(np.asarray(probs, dtype=np.float64))
    mask = np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return None
    y, p = y[mask], p[mask]
    return round(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))), 6)


def compute_brier_score(y_true: Sequence[float], probs: Sequence[float]) -> float | None:
    y = np.asarray(y_true, dtype=np.float64)
    p = _clip_probs(np.asarray(probs, dtype=np.float64))
    mask = np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return None
    return round(float(np.mean((p[mask] - y[mask]) ** 2)), 6)


def compute_calibration_curve_and_ece(
    y_true: Sequence[float],
    probs: Sequence[float],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute reliability diagram bins and Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = _clip_probs(np.asarray(probs, dtype=np.float64))
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    n_total = int(len(y))
    if n_total == 0:
        return {"ece": None, "n_obs": 0, "bins": []}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            in_bin = (p >= lo) & (p <= hi)
        else:
            in_bin = (p >= lo) & (p < hi)
        cnt = int(np.sum(in_bin))
        if cnt == 0:
            bins.append(
                {
                    "bin_lo": round(lo, 2),
                    "bin_hi": round(hi, 2),
                    "n": 0,
                    "mean_pred": None,
                    "observed_rate": None,
                    "calibration_gap": None,
                }
            )
            continue
        mp = float(np.mean(p[in_bin]))
        obs = float(np.mean(y[in_bin]))
        gap = mp - obs
        ece += (cnt / n_total) * abs(gap)
        bins.append(
            {
                "bin_lo": round(lo, 2),
                "bin_hi": round(hi, 2),
                "n": cnt,
                "mean_pred": round(mp, 5),
                "observed_rate": round(obs, 5),
                "calibration_gap": round(gap, 5),
            }
        )

    return {"ece": round(float(ece), 6), "n_obs": n_total, "bins": bins}


def compute_mae(actual: Sequence[float | None], predicted: Sequence[float | None]) -> tuple[float | None, float | None, int]:
    """Return (MAE, signed Bias = mean(pred - actual), n_valid)."""
    a = pd.to_numeric(pd.Series(actual), errors="coerce").to_numpy(dtype=np.float64)
    pr = pd.to_numeric(pd.Series(predicted), errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(pr)
    n = int(np.sum(mask))
    if n == 0:
        return None, None, 0
    diff = pr[mask] - a[mask]
    return round(float(np.mean(np.abs(diff))), 4), round(float(np.mean(diff)), 4), n


def compute_clv(
    entry_probs: Sequence[float | None],
    closing_probs: Sequence[float | None],
) -> dict[str, Any]:
    """Compute signed Closing-Line Value (closing_novig_prob - entry_price_prob)."""
    e = pd.to_numeric(pd.Series(entry_probs), errors="coerce").to_numpy(dtype=np.float64)
    c = pd.to_numeric(pd.Series(closing_probs), errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(e) & np.isfinite(c)
    n = int(np.sum(mask))
    if n == 0:
        return {"mean_clv": None, "beat_close_rate": None, "n_obs": 0}
    diff = c[mask] - e[mask]
    return {
        "mean_clv": round(float(np.mean(diff)), 6),
        "beat_close_rate": round(float(np.mean(diff > 0.0)), 4),
        "n_obs": n,
    }


def compute_paper_roi_and_drawdown(
    y_true: Sequence[float],
    model_probs: Sequence[float],
    market_prices: Sequence[float | None],
    *,
    min_edge: float = 0.02,
    cost_rate: float = 0.02,
    stake_per_bet: float = 1.0,
) -> dict[str, Any]:
    """Simulate flat-stake paper betting after explicit transaction costs & compute max drawdown.

    For each chronological observation where `market_price` is known and `model_prob - effective_price >= min_edge`:
      - Effective price = `min(0.99, market_price + cost_rate * market_price * (1 - market_price))`
        (binary exchange taker fee structure; generalizes cleanly to vig/commission).
      - Win payout = `(1.0 - effective_price) / effective_price * stake` (risking `stake` per bet).
      - Loss = `-stake`.
    Also checks the opposite side (`1 - model_prob` vs `1 - market_price`) when not already positive on side A.
    """
    y = pd.to_numeric(pd.Series(y_true), errors="coerce").to_numpy(dtype=np.float64)
    p = pd.to_numeric(pd.Series(model_probs), errors="coerce").to_numpy(dtype=np.float64)
    m = pd.to_numeric(pd.Series(market_prices), errors="coerce").to_numpy(dtype=np.float64)

    n_bets = 0
    wins = 0
    total_staked = 0.0
    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0

    for yi, pi, mi in zip(y, p, m):
        if not (math.isfinite(yi) and math.isfinite(pi) and math.isfinite(mi)):
            continue
        if not (0.02 <= mi <= 0.98):
            continue

        # Check YES/Side-A and NO/Side-B
        fee_a = cost_rate * mi * (1.0 - mi)
        eff_a = min(0.99, mi + fee_a)
        edge_a = pi - eff_a

        mi_b = 1.0 - mi
        fee_b = cost_rate * mi_b * (1.0 - mi_b)
        eff_b = min(0.99, mi_b + fee_b)
        edge_b = (1.0 - pi) - eff_b

        if edge_a >= min_edge and edge_a >= edge_b:
            bet_win = (yi >= 0.5)
            eff = eff_a
        elif edge_b >= min_edge:
            bet_win = (yi < 0.5)
            eff = eff_b
        else:
            continue

        n_bets += 1
        total_staked += stake_per_bet
        if bet_win:
            wins += 1
            pnl = stake_per_bet * ((1.0 - eff) / eff)
        else:
            pnl = -stake_per_bet
        cum_pnl += pnl
        if cum_pnl > peak_pnl:
            peak_pnl = cum_pnl
        dd = peak_pnl - cum_pnl
        if dd > max_dd:
            max_dd = dd

    if n_bets == 0:
        return {
            "n_bets": 0,
            "win_rate": None,
            "total_staked": 0.0,
            "net_pnl": 0.0,
            "paper_roi": None,
            "max_drawdown": 0.0,
            "max_drawdown_pct_of_staked": None,
            "min_edge": min_edge,
            "cost_rate": cost_rate,
        }

    return {
        "n_bets": n_bets,
        "win_rate": round(wins / n_bets, 4),
        "total_staked": round(total_staked, 2),
        "net_pnl": round(cum_pnl, 4),
        "paper_roi": round(cum_pnl / total_staked, 6),
        "max_drawdown": round(max_dd, 4),
        "max_drawdown_pct_of_staked": round(max_dd / total_staked, 6),
        "min_edge": min_edge,
        "cost_rate": cost_rate,
    }


def paired_block_bootstrap_ci(
    y_true: Sequence[float],
    model_probs: Sequence[float],
    benchmark_probs: Sequence[float],
    block_ids: Sequence[Any],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired date/slate block-bootstrap confidence intervals for Δ Log-Loss & Δ Brier.

    Delta is defined as `(model_loss - benchmark_loss)`:
      - NEGATIVE delta means the candidate model BEATS the benchmark!
      - Significant improvement when `ci_hi < 0.0`.
    Resampling entire calendar dates / event blocks preserves cross-game correlation
    within the same slate.
    """
    y = pd.to_numeric(pd.Series(y_true), errors="coerce").to_numpy(dtype=np.float64)
    pm = pd.to_numeric(pd.Series(model_probs), errors="coerce").to_numpy(dtype=np.float64)
    pb = pd.to_numeric(pd.Series(benchmark_probs), errors="coerce").to_numpy(dtype=np.float64)
    blocks = np.asarray([str(b) for b in block_ids])

    mask = np.isfinite(y) & np.isfinite(pm) & np.isfinite(pb)
    y, pm, pb, blocks = y[mask], _clip_probs(pm[mask]), _clip_probs(pb[mask]), blocks[mask]
    n = int(len(y))
    if n == 0:
        return {"n_obs": 0, "n_blocks": 0, "delta_log_loss": None, "delta_brier": None}

    ll_diff = -(y * np.log(pm) + (1.0 - y) * np.log(1.0 - pm)) + (y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))
    br_diff = ((pm - y) ** 2) - ((pb - y) ** 2)

    uniq_blocks, inv = np.unique(blocks, return_inverse=True)
    n_blocks = len(uniq_blocks)

    # Pre-aggregate sum and count per block for ultra-fast vectorized block bootstrap
    block_counts = np.bincount(inv).astype(np.float64)
    block_ll_sums = np.bincount(inv, weights=ll_diff)
    block_br_sums = np.bincount(inv, weights=br_diff)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n_resamples, n_blocks))
    sample_counts = np.sum(block_counts[idx], axis=1)
    boot_ll = np.sum(block_ll_sums[idx], axis=1) / sample_counts
    boot_br = np.sum(block_br_sums[idx], axis=1) / sample_counts

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    obs_ll = float(np.mean(ll_diff))
    obs_br = float(np.mean(br_diff))

    return {
        "n_obs": n,
        "n_blocks": int(n_blocks),
        "n_resamples": int(n_resamples),
        "delta_log_loss": {
            "point": round(obs_ll, 6),
            "ci_lo": round(float(np.percentile(boot_ll, lo_q)), 6),
            "ci_hi": round(float(np.percentile(boot_ll, hi_q)), 6),
            "p_model_better": round(float(np.mean(boot_ll < 0.0)), 4),
            "significant_improvement": bool(np.percentile(boot_ll, hi_q) < 0.0),
        },
        "delta_brier": {
            "point": round(obs_br, 6),
            "ci_lo": round(float(np.percentile(boot_br, lo_q)), 6),
            "ci_hi": round(float(np.percentile(boot_br, hi_q)), 6),
            "p_model_better": round(float(np.mean(boot_br < 0.0)), 4),
            "significant_improvement": bool(np.percentile(boot_br, hi_q) < 0.0),
        },
    }


def summarize_predictions(
    df: pd.DataFrame,
    *,
    prob_col: str = "calibrated_prob",
    y_col: str = "outcome",
    margin_pred_col: str = "pred_margin_home",
    margin_act_col: str = "actual_margin_home",
    total_pred_col: str = "pred_total",
    total_act_col: str = "actual_total_points",
    market_prob_col: str = "contemp_market_prob",
    closing_prob_col: str = "closing_market_prob",
    cost_rate: float = 0.02,
    min_edge: float = 0.02,
) -> dict[str, Any]:
    """Compute the full required suite of evaluation metrics on a scored DataFrame."""
    if df is None or df.empty:
        return {"n_obs": 0, "log_loss": None, "brier_score": None, "ece": None}

    y = df[y_col].to_numpy(dtype=np.float64)
    p = df[prob_col].to_numpy(dtype=np.float64)
    cal = compute_calibration_curve_and_ece(y, p)
    m_mae, m_bias, m_n = (
        compute_mae(df[margin_act_col], df[margin_pred_col])
        if {margin_act_col, margin_pred_col}.issubset(df.columns)
        else (None, None, 0)
    )
    t_mae, t_bias, t_n = (
        compute_mae(df[total_act_col], df[total_pred_col])
        if {total_act_col, total_pred_col}.issubset(df.columns)
        else (None, None, 0)
    )
    clv = (
        compute_clv(df[market_prob_col], df[closing_prob_col])
        if {market_prob_col, closing_prob_col}.issubset(df.columns)
        else {"mean_clv": None, "beat_close_rate": None, "n_obs": 0}
    )
    roi = (
        compute_paper_roi_and_drawdown(
            y, p, df[market_prob_col], min_edge=min_edge, cost_rate=cost_rate
        )
        if market_prob_col in df.columns
        else {"n_bets": 0, "paper_roi": None, "max_drawdown": 0.0}
    )
    return {
        "n_obs": int(len(df)),
        "observed_win_rate": round(float(np.nanmean(y)), 5) if len(y) else None,
        "mean_pred_prob": round(float(np.nanmean(p)), 5) if len(p) else None,
        "prob_bias": round(float(np.nanmean(p) - np.nanmean(y)), 5) if len(y) else None,
        "log_loss": compute_log_loss(y, p),
        "brier_score": compute_brier_score(y, p),
        "ece": cal["ece"],
        "calibration_bins": cal["bins"],
        "margin_mae": m_mae,
        "margin_bias": m_bias,
        "margin_n": m_n,
        "total_mae": t_mae,
        "total_bias": t_bias,
        "total_n": t_n,
        "clv": clv,
        "paper_betting": roi,
    }
