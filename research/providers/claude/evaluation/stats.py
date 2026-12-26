"""Inference helpers: clustered paired bootstrap, selection-adjusted tests, market add-value.

Sign convention: a delta is (challenger loss - baseline loss), so negative is better.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(q / (1 - q))


def _cluster_draws(clusters: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cluster index per row, and an (n_boot, n_clusters) matrix of resampling counts."""
    _, idx = np.unique(np.asarray(clusters), return_inverse=True)
    k = int(idx.max()) + 1
    counts = np.random.default_rng(seed).multinomial(k, np.full(k, 1.0 / k), size=n_boot)
    return idx, counts


def _boot_means(deltas: np.ndarray, idx: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Bootstrap means, shape (n_boot, n_columns), for a (rows, columns) delta matrix."""
    k = counts.shape[1]
    sums = np.zeros((k, deltas.shape[1]))
    np.add.at(sums, idx, deltas)
    sizes = np.bincount(idx, minlength=k)
    return (counts @ sums) / (counts @ sizes)[:, None]


def clustered_paired_bootstrap(
    delta: np.ndarray, clusters: np.ndarray, *, n_boot: int = 10_000, seed: int = 20261215
) -> dict[str, Any]:
    d = np.asarray(delta, dtype=float)[:, None]
    idx, counts = _cluster_draws(clusters, n_boot, seed)
    boot = _boot_means(d, idx, counts)[:, 0]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": int(len(d)),
        "clusters": int(counts.shape[1]),
        "delta": round(float(d.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "p_better": round(float((boot < 0).mean()), 4),
    }


def reality_check(
    deltas: np.ndarray, clusters: np.ndarray, *, n_boot: int = 10_000, seed: int = 20261215
) -> dict[str, Any]:
    """White's Reality Check: is the best of K variants better than chance, given that K were tried?

    `deltas` is (games, variants). The null is that no variant beats the baseline. Each
    variant's bootstrap distribution is recentred on zero, and the best observed improvement
    is compared with the best improvement that resampling noise alone produces.
    """
    d = np.asarray(deltas, dtype=float)
    idx, counts = _cluster_draws(clusters, n_boot, seed)
    means = d.mean(axis=0)
    boot = _boot_means(d, idx, counts)
    best = int(np.argmin(means))
    null_best = (boot - means).min(axis=1)
    return {
        "variants": int(d.shape[1]),
        "best_index": best,
        "best_delta": round(float(means[best]), 6),
        "p_single_test": round(float(((boot - means)[:, best] <= means[best]).mean()), 4),
        "p_selection_adjusted": round(float((null_best <= means[best]).mean()), 4),
        "expected_best_under_null": round(float(null_best.mean()), 6),
    }


def calibration_line(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Logistic recalibration of y on logit(p). Perfect is slope 1, intercept 0; slope < 1 is overconfident."""
    z, y = _logit(p), np.asarray(y, dtype=float)

    def nll(w: np.ndarray) -> float:
        eta = w[0] + w[1] * z
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta))

    intercept, slope = minimize(nll, x0=np.array([0.0, 1.0]), method="BFGS").x
    return {"slope": round(float(slope), 4), "intercept": round(float(intercept), 4)}


def fit_market_pool(p_model: np.ndarray, p_market: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> float:
    """Weight w in logit(p) = logit(market) + w * (logit(model) - logit(market))."""
    base = _logit(p_market)
    gap = _logit(p_model) - base

    def nll(w: np.ndarray) -> float:
        z = base + w[0] * gap
        return float(np.mean(np.logaddexp(0.0, z) - y * z)) + ridge * float(w[0] ** 2)

    return float(minimize(nll, x0=np.array([0.0]), method="BFGS").x[0])


def market_add_value(
    p_model: np.ndarray,
    p_market: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
    *,
    min_train: int = 300,
    n_boot: int = 2000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Does the model add information beyond the market price?

    Reports the pooled weight with a clustered interval, and the out-of-sample log-loss change
    when the weight for each cluster is fitted only on earlier clusters. Rows must be
    chronological.
    """
    p_model, p_market, y = (np.asarray(a, dtype=float) for a in (p_model, p_market, y))
    clusters = np.asarray(clusters)
    order = list(dict.fromkeys(clusters.tolist()))
    rows_of = {c: np.flatnonzero(clusters == c) for c in order}

    rng = np.random.default_rng(seed)
    weights = []
    for _ in range(n_boot):
        take = np.concatenate([rows_of[order[i]] for i in rng.integers(0, len(order), len(order))])
        weights.append(fit_market_pool(p_model[take], p_market[take], y[take]))
    lo, hi = np.quantile(weights, [0.025, 0.975])

    deltas, used = [], []
    seen = np.array([], dtype=int)
    for c in order:
        now = rows_of[c]
        if len(seen) >= min_train:
            w = fit_market_pool(p_model[seen], p_market[seen], y[seen])
            z_mkt = _logit(p_market[now])
            z = z_mkt + w * (_logit(p_model[now]) - z_mkt)
            loss = np.logaddexp(0.0, z) - y[now] * z
            deltas.append(loss - (np.logaddexp(0.0, z_mkt) - y[now] * z_mkt))
            used.append(clusters[now])
        seen = np.concatenate([seen, now])

    return {
        "weight_full_sample": round(fit_market_pool(p_model, p_market, y), 4),
        "weight_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "walk_forward_vs_market": clustered_paired_bootstrap(np.concatenate(deltas), np.concatenate(used), seed=seed)
        if deltas
        else None,
    }
