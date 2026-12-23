"""Antigravity V4 Nonlinear Distributional ML Engine, Nested Temporal CV & Rigorous Evaluator.

Independent mathematical architecture:
- Heterogeneous Nonlinear Stack (strictly training-only OOF stacking):
  1. LightGBM GBDT Classifier (interaction-rich nonlinear splits, L1/L2 leaf regularization)
  2. XGBoost Depth-Regularized Classifier (independent exact/hist split finder)
  3. Spline Generalized Additive Model (SplineTransformer + L2 LogisticRegression — smooth curves)
  4. Distributional Quantile Score Model (LightGBM L1 median + 0.10/0.90 quantile spread ->
     heteroskedastic conditional scale sigma_hat(x) for Moneyline, Spread/Puck Line, and Totals!)
- 5 Model Families per sport:
  A: ag_v4_fundamental      (pure raw-warehouse observations only; ZERO vendor xG/EPA/KenPom/odds)
  B: ag_v4_enhanced         (A + authorized non-market external data, e.g. KenPom PIT / NFL injuries)
  C: ag_v4_market_informed  (nonlinear stack of A + pregame opening market features; NEVER close)
  D: ag_v4_market_residual  (LightGBM log-odds residual boosting with init_score = logit(p_open))
  E: ag_v4_baseline_glm     (simple regularized Logistic/Ridge on rolling raw margin + home flag)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import pickle
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit as sp_logit
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

EPS = 1e-6


def safe_logit(p: np.ndarray) -> np.ndarray:
    return sp_logit(np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5))


def log_loss_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    y_a = np.asarray(y, dtype=float)
    return -(y_a * np.log(p_c) + (1.0 - y_a) * np.log(1.0 - p_c))


def brier_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) ** 2


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y_a = np.asarray(y, dtype=float)
    p_a = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_a)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_a >= lo) & (p_a <= hi if i == n_bins - 1 else p_a < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_a[mask].mean()) - float(p_a[mask].mean()))
    return float(ece)


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    y_a = np.asarray(y, dtype=float)
    z = safe_logit(p).reshape(-1, 1)
    if len(np.unique(y_a)) < 2:
        return 0.0, 1.0
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
        lr.fit(z, y_a.astype(int))
        return float(lr.intercept_[0]), float(lr.coef_[0, 0])
    except Exception:
        return float("nan"), float("nan")


def block_bootstrap_paired_ci(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    cluster_ids: Sequence[Any],
    *,
    n_boot: int = 1500,
    seed: int = 42,
) -> Dict[str, float]:
    """Calendar/game-clustered paired bootstrap 95% CI & two-sided p-value (loss_a - loss_b)."""
    la = np.asarray(loss_a, dtype=float)
    lb = np.asarray(loss_b, dtype=float)
    diff = la - lb
    n = len(diff)
    if n < 5:
        return {"mean_diff": float(np.mean(diff)) if n else float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_value": float("nan")}

    # Group indices by cluster (e.g., calendar date) to preserve within-day correlation
    clusters: Dict[Any, List[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        clusters.setdefault(cid, []).append(idx)
    c_sums = np.array([diff[idxs].sum() for idxs in clusters.values()], dtype=float)
    c_cnts = np.array([len(idxs) for idxs in clusters.values()], dtype=float)
    k = len(c_sums)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        boot_means[b] = c_sums[pick].sum() / max(1.0, c_cnts[pick].sum())

    mean_d = float(diff.mean())
    lo = float(np.quantile(boot_means, 0.025))
    hi = float(np.quantile(boot_means, 0.975))
    p_pos = float(np.mean(boot_means >= 0.0))
    p_neg = float(np.mean(boot_means <= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {"mean_diff": round(mean_d, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6), "p_value": round(p_val, 5)}


def holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
    items = [(k, v) for k, v in p_values.items() if np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[k] = round(running_max, 5)
    return adj


def evaluate_four_tier_returns(
    y_win: np.ndarray,
    p_model: np.ndarray,
    p_market_open: np.ndarray,
    *,
    vig_half_spread: float = 0.0238,  # Standard -110/-110 sportsbook half-vig (~4.55% overround)
    thresholds: Sequence[float] = (0.01, 0.02, 0.03, 0.05),
) -> Dict[str, Any]:
    """Strictly separated 4-tier return report (NEVER fabricates order-book fills)."""
    valid = np.isfinite(p_market_open) & (p_market_open > 0.02) & (p_market_open < 0.98)
    y = y_win[valid]
    pm = p_model[valid]
    po = p_market_open[valid]

    sb_tier: Dict[str, Any] = {}
    ex_tier: Dict[str, Any] = {}

    for th in thresholds:
        key = f"edge_{int(round(th * 100))}pp"
        # Side selection: bet home if pm - po >= th, bet away if (1-pm) - (1-po) >= th
        bet_home = (pm - po) >= th
        bet_away = ((1.0 - pm) - (1.0 - po)) >= th
        n_bets = int(bet_home.sum() + bet_away.sum())
        if n_bets == 0:
            sb_tier[key] = {"n_bets": 0, "roi": None}
            ex_tier[key] = {"n_bets": 0, "roi_0c_slip": None, "roi_1c_slip": None, "roi_2c_slip": None, "roi_3c_slip": None}
            continue

        # Tier 1: Sportsbook flat-stake w/ explicit vig_half_spread added to no-vig fair price
        sb_pnl = []
        ex_pnl_by_slip = {0: [], 1: [], 2: [], 3: []}
        for i in range(len(y)):
            if bet_home[i]:
                won = y[i] == 1.0
                fair_p = float(po[i])
            elif bet_away[i]:
                won = y[i] == 0.0
                fair_p = float(1.0 - po[i])
            else:
                continue
            sb_price = min(0.98, fair_p + vig_half_spread)
            sb_pnl.append((1.0 / sb_price - 1.0) if won else -1.0)
            for slip_c in (0, 1, 2, 3):
                # Modeled exchange taker price = fair_p + 0.01 half-spread + slip_c cents + 0.1% fee
                ex_price = min(0.99, fair_p + 0.01 + slip_c * 0.01)
                fee = 0.001 * ex_price * (1.0 - ex_price)
                cost = ex_price + fee
                ex_pnl_by_slip[slip_c].append(((1.0 - cost) / cost) if won else -1.0)

        sb_arr = np.array(sb_pnl, dtype=float)
        cum = np.cumsum(sb_arr)
        max_dd = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], cum])) - np.concatenate([[0.0], cum])))
        sb_tier[key] = {
            "n_bets": n_bets,
            "win_rate": round(float(np.mean(sb_arr > 0)), 4),
            "flat_roi": round(float(np.mean(sb_arr)), 4),
            "net_units": round(float(np.sum(sb_arr)), 2),
            "max_drawdown_units": round(max_dd, 2),
        }
        ex_tier[key] = {
            "n_bets": n_bets,
            "assumption": "MODELED_EXCHANGE_TAKER (1c half-spread + 0.1% fee + explicit slippage sensitivity; NOT historical orderbook replay)",
            "roi_0c_slip": round(float(np.mean(ex_pnl_by_slip[0])), 4),
            "roi_1c_slip": round(float(np.mean(ex_pnl_by_slip[1])), 4),
            "roi_2c_slip": round(float(np.mean(ex_pnl_by_slip[2])), 4),
            "roi_3c_slip": round(float(np.mean(ex_pnl_by_slip[3])), 4),
        }

    return {
        "tier_1_sportsbook_historical_with_vig": sb_tier,
        "tier_2_simulated_exchange_modeled": ex_tier,
        "tier_3_actual_historical_executable_exchange": "UNAVAILABLE (historical Polymarket orderbook depth/fills do not exist pre-2026-12-22)",
        "tier_4_official_prospective_graded": "TRACKED_SEPARATELY_IN_DEC011_LEDGER",
    }


class NonlinearDistributionalStack:
    """Antigravity V4 heterogeneous nonlinear model (LightGBM + XGBoost + SplineGAM + Quantile Distributional)."""

    def __init__(self, *, sport: str, seed: int = 42, fast_mode: bool = False) -> None:
        self.sport = sport.upper()
        self.seed = seed
        self.fast_mode = fast_mode
        self.imputer = SimpleImputer(strategy="median")
        self.lgb_cls: Optional[lgb.LGBMClassifier] = None
        self.xgb_cls: Optional[xgb.XGBClassifier] = None
        self.gam_cls: Optional[Pipeline] = None
        self.margin_med: Optional[lgb.LGBMRegressor] = None
        self.margin_q10: Optional[lgb.LGBMRegressor] = None
        self.margin_q90: Optional[lgb.LGBMRegressor] = None
        self.total_med: Optional[lgb.LGBMRegressor] = None
        self.total_q10: Optional[lgb.LGBMRegressor] = None
        self.total_q90: Optional[lgb.LGBMRegressor] = None
        self.stacker: Optional[LogisticRegression] = None
        self.best_hyperparams: Dict[str, Any] = {}
        self.base_margin_sigma: float = 12.0
        self.base_total_sigma: float = 14.0

    def _fit_submodels(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        m_tr: np.ndarray,
        t_tr: np.ndarray,
        params: Dict[str, Any],
    ) -> Tuple[lgb.LGBMClassifier, xgb.XGBClassifier, Pipeline, lgb.LGBMRegressor, lgb.LGBMRegressor, lgb.LGBMRegressor, lgb.LGBMRegressor, lgb.LGBMRegressor, lgb.LGBMRegressor]:
        n_est = params["n_estimators"]
        lr = params["learning_rate"]
        leaves = params["num_leaves"]
        min_leaf = params["min_child_samples"]
        reg_l2 = params["reg_lambda"]

        lgb_c = lgb.LGBMClassifier(
            n_estimators=n_est,
            learning_rate=lr,
            num_leaves=leaves,
            min_child_samples=min_leaf,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=reg_l2,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        lgb_c.fit(X_tr, y_tr)

        xgb_c = xgb.XGBClassifier(
            n_estimators=n_est,
            learning_rate=lr,
            max_depth=params["max_depth"],
            min_child_weight=max(5, min_leaf // 3),
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=reg_l2 * 1.5,
            eval_metric="logloss",
            tree_method="hist",
            random_state=self.seed + 7,
            n_jobs=1,
            verbosity=0,
        )
        xgb_c.fit(X_tr, y_tr)

        # Smooth Generalized Additive Model via B-splines on top-variance features (bounded dimensionality for speed/stability)
        gam_c = Pipeline([
            ("scaler", StandardScaler()),
            ("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
            ("lr", LogisticRegression(C=params["gam_C"], max_iter=400, solver="lbfgs")),
        ])
        gam_c.fit(X_tr, y_tr)

        def _reg(obj: str, alpha: Optional[float] = None) -> lgb.LGBMRegressor:
            kw: Dict[str, Any] = dict(
                objective=obj,
                n_estimators=max(80, int(n_est * 0.85)),
                learning_rate=lr,
                num_leaves=max(7, leaves // 2),
                min_child_samples=max(20, min_leaf),
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=1.0,
                reg_lambda=reg_l2,
                random_state=self.seed + 19,
                n_jobs=1,
                verbose=-1,
            )
            if alpha is not None:
                kw["alpha"] = alpha
            return lgb.LGBMRegressor(**kw)

        m_med = _reg("huber").fit(X_tr, m_tr)
        m_q10 = _reg("quantile", alpha=0.10).fit(X_tr, m_tr)
        m_q90 = _reg("quantile", alpha=0.90).fit(X_tr, m_tr)

        t_med = _reg("huber").fit(X_tr, t_tr)
        t_q10 = _reg("quantile", alpha=0.10).fit(X_tr, t_tr)
        t_q90 = _reg("quantile", alpha=0.90).fit(X_tr, t_tr)

        return lgb_c, xgb_c, gam_c, m_med, m_q10, m_q90, t_med, t_q10, t_q90

    def fit(self, X_raw: np.ndarray, y: np.ndarray, margin: np.ndarray, total: np.ndarray, dates: Sequence[str]) -> "NonlinearDistributionalStack":
        """Fit with strictly nested chronological internal validation for hyperparameter selection & stacking."""
        X = self.imputer.fit_transform(X_raw)
        y_int = y.astype(int)
        self.base_margin_sigma = float(max(1.5, np.std(margin)))
        self.base_total_sigma = float(max(1.5, np.std(total)))

        # Strictly chronological internal split (first 80% inner-train, last 20% inner-val by whole date)
        uniq_dates = sorted(set(dates))
        split_idx = max(1, int(len(uniq_dates) * 0.80))
        cut_date = uniq_dates[min(split_idx, len(uniq_dates) - 1)]
        tr_mask = np.array([d < cut_date for d in dates])
        va_mask = ~tr_mask
        if tr_mask.sum() < 80 or va_mask.sum() < 30:
            # Fallback chronological index split
            cut_i = int(len(y_int) * 0.80)
            tr_mask = np.arange(len(y_int)) < cut_i
            va_mask = ~tr_mask

        # Nested candidate grid (kept compact & well-regularized to prevent overfitting)
        grid = [
            {"n_estimators": 140, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 3, "min_child_samples": 40, "reg_lambda": 5.0, "gam_C": 0.05},
            {"n_estimators": 200, "learning_rate": 0.025, "num_leaves": 23, "max_depth": 4, "min_child_samples": 60, "reg_lambda": 10.0, "gam_C": 0.02},
        ] if not self.fast_mode else [
            {"n_estimators": 120, "learning_rate": 0.035, "num_leaves": 15, "max_depth": 3, "min_child_samples": 45, "reg_lambda": 8.0, "gam_C": 0.03},
        ]

        best_ll = float("inf")
        best_params = grid[0]
        best_val_feats = None

        for cfg in grid:
            sub = self._fit_submodels(X[tr_mask], y_int[tr_mask], margin[tr_mask], total[tr_mask], cfg)
            lgb_c, xgb_c, gam_c, m_med, m_q10, m_q90, _, _, _ = sub
            p_lgb = lgb_c.predict_proba(X[va_mask])[:, 1]
            p_xgb = xgb_c.predict_proba(X[va_mask])[:, 1]
            p_gam = gam_c.predict_proba(X[va_mask])[:, 1]
            mu_m = m_med.predict(X[va_mask])
            sig_m = np.clip((m_q90.predict(X[va_mask]) - m_q10.predict(X[va_mask])) / 2.563, 0.35 * self.base_margin_sigma, 2.2 * self.base_margin_sigma)
            p_dist = norm.cdf(mu_m / sig_m)
            # Blend check on inner validation
            p_avg = 0.30 * p_lgb + 0.30 * p_xgb + 0.25 * p_gam + 0.15 * p_dist
            ll = float(log_loss_vec(y_int[va_mask], p_avg).mean())
            if ll < best_ll:
                best_ll = ll
                best_params = cfg
                best_val_feats = np.column_stack([safe_logit(p_lgb), safe_logit(p_xgb), safe_logit(p_gam), safe_logit(p_dist)])

        self.best_hyperparams = best_params

        # Fit strictly training-only regularized stacker on inner-val OOF logits
        self.stacker = LogisticRegression(C=0.25, solver="lbfgs", max_iter=400)
        self.stacker.fit(best_val_feats, y_int[va_mask])

        # Refit final base models on 100% of training window using selected hyperparameters
        (
            self.lgb_cls,
            self.xgb_cls,
            self.gam_cls,
            self.margin_med,
            self.margin_q10,
            self.margin_q90,
            self.total_med,
            self.total_q10,
            self.total_q90,
        ) = self._fit_submodels(X, y_int, margin, total, best_params)
        return self

    def predict_distributions(self, X_raw: np.ndarray) -> Dict[str, np.ndarray]:
        X = self.imputer.transform(X_raw)
        p_lgb = self.lgb_cls.predict_proba(X)[:, 1]
        p_xgb = self.xgb_cls.predict_proba(X)[:, 1]
        p_gam = self.gam_cls.predict_proba(X)[:, 1]

        mu_m = self.margin_med.predict(X)
        sig_m = np.clip(
            (self.margin_q90.predict(X) - self.margin_q10.predict(X)) / 2.563,
            0.35 * self.base_margin_sigma,
            2.2 * self.base_margin_sigma,
        )
        p_dist = norm.cdf(mu_m / sig_m)

        mu_t = self.total_med.predict(X)
        sig_t = np.clip(
            (self.total_q90.predict(X) - self.total_q10.predict(X)) / 2.563,
            0.35 * self.base_total_sigma,
            2.2 * self.base_total_sigma,
        )

        Z = np.column_stack([safe_logit(p_lgb), safe_logit(p_xgb), safe_logit(p_gam), safe_logit(p_dist)])
        p_home = np.clip(self.stacker.predict_proba(Z)[:, 1], 0.005, 0.995)
        return {
            "p_home": p_home,
            "p_lgb": p_lgb,
            "p_xgb": p_xgb,
            "p_gam": p_gam,
            "p_dist": p_dist,
            "pred_margin": mu_m,
            "pred_margin_sigma": sig_m,
            "pred_total": mu_t,
            "pred_total_sigma": sig_t,
        }


def _fit_simplex_weights_mse(preds: List[np.ndarray], target: np.ndarray) -> np.ndarray:
    """Choose non-negative convex weights on inner-chronological val minimizing MSE (zero look-ahead)."""
    P = np.column_stack(preds)
    k = P.shape[1]
    best_w = np.ones(k) / k
    best_mse = float(np.mean((P @ best_w - target) ** 2))
    # Deterministic coarse-to-fine simplex grid (k=3 -> Ridge, LGBM, XGB)
    if k == 3:
        for w0 in np.linspace(0.0, 1.0, 21):
            for w1 in np.linspace(0.0, 1.0 - w0, 21):
                w2 = max(0.0, 1.0 - w0 - w1)
                w = np.array([w0, w1, w2])
                s = w.sum()
                if s <= 0:
                    continue
                w /= s
                mse = float(np.mean((P @ w - target) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_w = w
    return best_w


class NonNegativeLogitStacker:
    """Convex L2-regularized non-negative logit stacker (eliminates collinear negative weights & logit over-scaling)."""

    def __init__(self, l2_prior: float = 0.0015) -> None:
        self.l2_prior = float(l2_prior)
        self.coef_: np.ndarray = np.zeros((1, 1), dtype=float)
        self.intercept_: np.ndarray = np.zeros(1, dtype=float)

    def fit(self, Z: np.ndarray, y: np.ndarray) -> "NonNegativeLogitStacker":
        from scipy.optimize import minimize

        Z_arr = np.asarray(Z, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        k = Z_arr.shape[1]
        w_prior = np.full(k, 1.0 / max(1, k), dtype=float)
        x0 = np.concatenate([w_prior, [0.0]])
        bounds = [(0.0, 1.5)] * k + [(-0.5, 0.5)]
        sign = 1.0 - 2.0 * y_arr  # +1 for y=0, -1 for y=1

        def obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            w = theta[:k]
            b = theta[k]
            logits = Z_arr @ w + b
            s_l = sign * logits
            # Stable softplus: log(1 + exp(s_l))
            loss = float(np.mean(np.logaddexp(0.0, s_l)))
            pen = self.l2_prior * float(np.sum((w - w_prior) ** 2)) + 0.005 * float(b * b)
            p = expit(logits)
            diff = (p - y_arr) / len(y_arr)
            gw = Z_arr.T @ diff + 2.0 * self.l2_prior * (w - w_prior)
            gb = float(np.sum(diff)) + 0.01 * b
            return loss + pen, np.concatenate([gw, [gb]])

        res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        self.coef_ = res.x[:k].reshape(1, -1)
        self.intercept_ = np.array([float(res.x[k])], dtype=float)
        return self

    def predict_proba(self, Z: np.ndarray) -> np.ndarray:
        Z_arr = np.asarray(Z, dtype=float)
        logits = Z_arr @ self.coef_[0] + float(self.intercept_[0])
        p1 = expit(logits)
        return np.column_stack([1.0 - p1, p1])


class NonlinearDistributionalStackV41:
    """Antigravity V4.1 — Upgraded 5-Pillar Win Stack + RidgeCV/LGBM/XGB Distributional Margin & Total Engine.

    Fixes V4.0's Huber(alpha=1.0) margin under-fitting by stacking standardized RidgeCV + L2 LightGBM +
    L2 XGBoost strictly via inner-chronological validation, calibrating heteroskedastic residual scale,
    and combining 5 diverse win-probability pillars (LGBM, XGB, SplineGAM, L2 Logistic, Distributional CDF).
    """

    def __init__(self, *, seed: int = 42, fast_mode: bool = False) -> None:
        self.seed = seed
        self.fast_mode = fast_mode
        self.imputer = SimpleImputer(strategy="median")
        self.lgb_cls: Optional[lgb.LGBMClassifier] = None
        self.xgb_cls: Optional[xgb.XGBClassifier] = None
        self.gam_cls: Optional[Pipeline] = None
        self.lin_cls: Optional[Pipeline] = None
        self.m_ridge: Optional[Pipeline] = None
        self.m_lgb: Optional[lgb.LGBMRegressor] = None
        self.m_xgb: Optional[xgb.XGBRegressor] = None
        self.m_q10: Optional[lgb.LGBMRegressor] = None
        self.m_q90: Optional[lgb.LGBMRegressor] = None
        self.t_ridge: Optional[Pipeline] = None
        self.t_lgb: Optional[lgb.LGBMRegressor] = None
        self.t_xgb: Optional[xgb.XGBRegressor] = None
        self.t_q10: Optional[lgb.LGBMRegressor] = None
        self.t_q90: Optional[lgb.LGBMRegressor] = None
        self.w_margin: np.ndarray = np.array([0.5, 0.25, 0.25])
        self.w_total: np.ndarray = np.array([0.5, 0.25, 0.25])
        self.stacker: Optional[LogisticRegression] = None
        self.best_hyperparams: Dict[str, Any] = {}
        self.base_margin_sigma: float = 12.0
        self.base_total_sigma: float = 14.0
        self.val_margin_rmse: float = 12.0
        self.val_total_rmse: float = 14.0

    def _fit_submodels(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        m_tr: np.ndarray,
        t_tr: np.ndarray,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        n_est = params["n_estimators"]
        lr = params["learning_rate"]
        leaves = params["num_leaves"]
        min_leaf = params["min_child_samples"]
        reg_l2 = params["reg_lambda"]

        lgb_c = lgb.LGBMClassifier(
            n_estimators=n_est,
            learning_rate=lr,
            num_leaves=leaves,
            max_depth=params["max_depth"],
            min_child_samples=min_leaf,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.72,
            reg_alpha=1.5,
            reg_lambda=reg_l2,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        ).fit(X_tr, y_tr)

        xgb_c = xgb.XGBClassifier(
            n_estimators=n_est,
            learning_rate=lr,
            max_depth=params["max_depth"],
            min_child_weight=max(8, min_leaf // 3),
            subsample=0.8,
            colsample_bytree=0.72,
            reg_alpha=1.5,
            reg_lambda=reg_l2 * 1.8,
            eval_metric="logloss",
            tree_method="hist",
            random_state=self.seed + 7,
            n_jobs=1,
            verbosity=0,
        ).fit(X_tr, y_tr)

        gam_c = Pipeline([
            ("scaler", StandardScaler()),
            ("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
            ("lr", LogisticRegression(C=params["gam_C"], max_iter=400, solver="lbfgs")),
        ]).fit(X_tr, y_tr)

        lin_c = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=params["lin_C"], max_iter=400, solver="lbfgs")),
        ]).fit(X_tr, y_tr)

        alphas = np.array([1.0, 5.0, 20.0, 80.0, 300.0, 1200.0])
        m_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))]).fit(X_tr, m_tr)
        t_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))]).fit(X_tr, t_tr)

        def _lgb_reg(obj: str, alpha: Optional[float] = None) -> lgb.LGBMRegressor:
            kw: Dict[str, Any] = dict(
                objective=obj,
                n_estimators=max(90, int(n_est * 0.85)),
                learning_rate=lr,
                num_leaves=max(7, leaves // 2),
                max_depth=params["max_depth"],
                min_child_samples=max(25, min_leaf),
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.72,
                reg_alpha=1.5,
                reg_lambda=reg_l2 * 1.5,
                random_state=self.seed + 19,
                n_jobs=1,
                verbose=-1,
            )
            if alpha is not None:
                kw["alpha"] = alpha
            return lgb.LGBMRegressor(**kw)

        m_lgb = _lgb_reg("regression").fit(X_tr, m_tr)
        t_lgb = _lgb_reg("regression").fit(X_tr, t_tr)

        m_xgb = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=max(90, int(n_est * 0.85)),
            learning_rate=lr,
            max_depth=params["max_depth"],
            min_child_weight=max(10, min_leaf // 2),
            subsample=0.8,
            colsample_bytree=0.72,
            reg_alpha=1.5,
            reg_lambda=reg_l2 * 2.0,
            tree_method="hist",
            random_state=self.seed + 29,
            n_jobs=1,
            verbosity=0,
        ).fit(X_tr, m_tr)

        t_xgb = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=max(90, int(n_est * 0.85)),
            learning_rate=lr,
            max_depth=params["max_depth"],
            min_child_weight=max(10, min_leaf // 2),
            subsample=0.8,
            colsample_bytree=0.72,
            reg_alpha=1.5,
            reg_lambda=reg_l2 * 2.0,
            tree_method="hist",
            random_state=self.seed + 31,
            n_jobs=1,
            verbosity=0,
        ).fit(X_tr, t_tr)

        m_q10 = _lgb_reg("quantile", alpha=0.10).fit(X_tr, m_tr)
        m_q90 = _lgb_reg("quantile", alpha=0.90).fit(X_tr, m_tr)
        t_q10 = _lgb_reg("quantile", alpha=0.10).fit(X_tr, t_tr)
        t_q90 = _lgb_reg("quantile", alpha=0.90).fit(X_tr, t_tr)

        return {
            "lgb_c": lgb_c, "xgb_c": xgb_c, "gam_c": gam_c, "lin_c": lin_c,
            "m_ridge": m_ridge, "m_lgb": m_lgb, "m_xgb": m_xgb, "m_q10": m_q10, "m_q90": m_q90,
            "t_ridge": t_ridge, "t_lgb": t_lgb, "t_xgb": t_xgb, "t_q10": t_q10, "t_q90": t_q90,
        }

    def fit(self, X_raw: np.ndarray, y: np.ndarray, margin: np.ndarray, total: np.ndarray, dates: Sequence[str]) -> "NonlinearDistributionalStackV41":
        X = self.imputer.fit_transform(X_raw)
        y_int = y.astype(int)
        self.base_margin_sigma = float(max(1.5, np.std(margin)))
        self.base_total_sigma = float(max(1.5, np.std(total)))

        uniq_dates = sorted(set(dates))
        split_idx = max(1, int(len(uniq_dates) * 0.80))
        cut_date = uniq_dates[min(split_idx, len(uniq_dates) - 1)]
        tr_mask = np.array([d < cut_date for d in dates])
        va_mask = ~tr_mask
        if tr_mask.sum() < 80 or va_mask.sum() < 30:
            cut_i = int(len(y_int) * 0.80)
            tr_mask = np.arange(len(y_int)) < cut_i
            va_mask = ~tr_mask

        grid = [
            {"n_estimators": 160, "learning_rate": 0.025, "num_leaves": 15, "max_depth": 3, "min_child_samples": 45, "reg_lambda": 10.0, "gam_C": 0.03, "lin_C": 0.15},
            {"n_estimators": 220, "learning_rate": 0.02, "num_leaves": 23, "max_depth": 4, "min_child_samples": 65, "reg_lambda": 18.0, "gam_C": 0.015, "lin_C": 0.05},
        ] if not self.fast_mode else [
            {"n_estimators": 140, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 3, "min_child_samples": 50, "reg_lambda": 12.0, "gam_C": 0.025, "lin_C": 0.10},
        ]

        best_ll = float("inf")
        best_params = grid[0]
        best_val_feats = None
        best_wm = np.array([0.5, 0.25, 0.25])
        best_wt = np.array([0.5, 0.25, 0.25])
        best_m_rmse = self.base_margin_sigma
        best_t_rmse = self.base_total_sigma

        for cfg in grid:
            sub = self._fit_submodels(X[tr_mask], y_int[tr_mask], margin[tr_mask], total[tr_mask], cfg)
            X_va = X[va_mask]
            p_lgb = sub["lgb_c"].predict_proba(X_va)[:, 1]
            p_xgb = sub["xgb_c"].predict_proba(X_va)[:, 1]
            p_gam = sub["gam_c"].predict_proba(X_va)[:, 1]
            p_lin = sub["lin_c"].predict_proba(X_va)[:, 1]

            wm = _fit_simplex_weights_mse(
                [sub["m_ridge"].predict(X_va), sub["m_lgb"].predict(X_va), sub["m_xgb"].predict(X_va)],
                margin[va_mask],
            )
            wt = _fit_simplex_weights_mse(
                [sub["t_ridge"].predict(X_va), sub["t_lgb"].predict(X_va), sub["t_xgb"].predict(X_va)],
                total[va_mask],
            )
            mu_m = wm[0] * sub["m_ridge"].predict(X_va) + wm[1] * sub["m_lgb"].predict(X_va) + wm[2] * sub["m_xgb"].predict(X_va)
            mu_t = wt[0] * sub["t_ridge"].predict(X_va) + wt[1] * sub["t_lgb"].predict(X_va) + wt[2] * sub["t_xgb"].predict(X_va)
            m_rmse = float(max(1.2, np.sqrt(np.mean((mu_m - margin[va_mask]) ** 2))))
            t_rmse = float(max(1.2, np.sqrt(np.mean((mu_t - total[va_mask]) ** 2))))

            q_sig = np.clip((sub["m_q90"].predict(X_va) - sub["m_q10"].predict(X_va)) / 2.563, 0.45 * m_rmse, 1.8 * m_rmse)
            sig_m = 0.65 * m_rmse + 0.35 * q_sig
            p_dist = norm.cdf(mu_m / sig_m)

            p_avg = 0.22 * p_lgb + 0.22 * p_xgb + 0.18 * p_gam + 0.20 * p_lin + 0.18 * p_dist
            ll = float(log_loss_vec(y_int[va_mask], p_avg).mean())
            if ll < best_ll:
                best_ll = ll
                best_params = cfg
                best_wm, best_wt = wm, wt
                best_m_rmse, best_t_rmse = m_rmse, t_rmse
                best_val_feats = np.column_stack([
                    safe_logit(p_lgb), safe_logit(p_xgb), safe_logit(p_gam), safe_logit(p_lin), safe_logit(p_dist)
                ])

        self.best_hyperparams = best_params
        self.w_margin = best_wm
        self.w_total = best_wt
        self.val_margin_rmse = best_m_rmse
        self.val_total_rmse = best_t_rmse

        n_va_eff = max(100, int(va_mask.sum()))
        l2_eff = 0.0005 if n_va_eff > 2500 else 0.025
        self.stacker = NonNegativeLogitStacker(l2_prior=l2_eff)
        self.stacker.fit(best_val_feats, y_int[va_mask])

        sub_full = self._fit_submodels(X, y_int, margin, total, best_params)
        self.lgb_cls = sub_full["lgb_c"]
        self.xgb_cls = sub_full["xgb_c"]
        self.gam_cls = sub_full["gam_c"]
        self.lin_cls = sub_full["lin_c"]
        self.m_ridge = sub_full["m_ridge"]
        self.m_lgb = sub_full["m_lgb"]
        self.m_xgb = sub_full["m_xgb"]
        self.m_q10 = sub_full["m_q10"]
        self.m_q90 = sub_full["m_q90"]
        self.t_ridge = sub_full["t_ridge"]
        self.t_lgb = sub_full["t_lgb"]
        self.t_xgb = sub_full["t_xgb"]
        self.t_q10 = sub_full["t_q10"]
        self.t_q90 = sub_full["t_q90"]
        return self

    def predict_distributions(self, X_raw: np.ndarray) -> Dict[str, np.ndarray]:
        X = self.imputer.transform(X_raw)
        p_lgb = self.lgb_cls.predict_proba(X)[:, 1]
        p_xgb = self.xgb_cls.predict_proba(X)[:, 1]
        p_gam = self.gam_cls.predict_proba(X)[:, 1]
        p_lin = self.lin_cls.predict_proba(X)[:, 1]

        mu_m = (
            self.w_margin[0] * self.m_ridge.predict(X)
            + self.w_margin[1] * self.m_lgb.predict(X)
            + self.w_margin[2] * self.m_xgb.predict(X)
        )
        q_sig_m = np.clip(
            (self.m_q90.predict(X) - self.m_q10.predict(X)) / 2.563,
            0.45 * self.val_margin_rmse,
            1.8 * self.val_margin_rmse,
        )
        sig_m = 0.65 * self.val_margin_rmse + 0.35 * q_sig_m
        p_dist = norm.cdf(mu_m / sig_m)

        mu_t = (
            self.w_total[0] * self.t_ridge.predict(X)
            + self.w_total[1] * self.t_lgb.predict(X)
            + self.w_total[2] * self.t_xgb.predict(X)
        )
        q_sig_t = np.clip(
            (self.t_q90.predict(X) - self.t_q10.predict(X)) / 2.563,
            0.45 * self.val_total_rmse,
            1.8 * self.val_total_rmse,
        )
        sig_t = 0.65 * self.val_total_rmse + 0.35 * q_sig_t

        Z = np.column_stack([safe_logit(p_lgb), safe_logit(p_xgb), safe_logit(p_gam), safe_logit(p_lin), safe_logit(p_dist)])
        p_home = np.clip(self.stacker.predict_proba(Z)[:, 1], 0.005, 0.995)
        return {
            "p_home": p_home,
            "p_lgb": p_lgb,
            "p_xgb": p_xgb,
            "p_gam": p_gam,
            "p_lin": p_lin,
            "p_dist": p_dist,
            "pred_margin": mu_m,
            "pred_margin_sigma": sig_m,
            "pred_total": mu_t,
            "pred_total_sigma": sig_t,
        }


class MarketResidualV41:
    """Strictly inner-CV regularized Market-Residual model:
       logit(p) = logit(open_p_home) + w_fund * (logit(p_fund) - logit(open_p_home)) + w_tree * f_tree(X)
    where (w_fund, w_tree) are selected ONLY on inner-chronological validation so it never overfits the market.
    """

    def __init__(self, *, seed: int = 42) -> None:
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median")
        self.booster: Optional[lgb.Booster] = None
        self.w_fund: float = 0.0
        self.w_tree: float = 0.0
        self.bias: float = 0.0

    def fit(
        self,
        X_raw: np.ndarray,
        y: np.ndarray,
        open_p: np.ndarray,
        fund_p: np.ndarray,
        dates: Sequence[str],
    ) -> "MarketResidualV41":
        X = self.imputer.fit_transform(X_raw)
        y_int = y.astype(int)
        l_open = safe_logit(open_p)
        l_diff = safe_logit(fund_p) - l_open

        uniq_dates = sorted(set(dates))
        split_idx = max(1, int(len(uniq_dates) * 0.78))
        cut_date = uniq_dates[min(split_idx, len(uniq_dates) - 1)]
        tr_m = np.array([d < cut_date for d in dates])
        va_m = ~tr_m
        if tr_m.sum() < 60 or va_m.sum() < 25:
            ci = int(len(y_int) * 0.78)
            tr_m = np.arange(len(y_int)) < ci
            va_m = ~tr_m

        # 1. Fit shallow heavily-regularized residual tree on inner train
        dtr = lgb.Dataset(X[tr_m], label=y_int[tr_m], init_score=l_open[tr_m])
        bst_inner = lgb.train(
            {
                "objective": "binary",
                "learning_rate": 0.015,
                "num_leaves": 5,
                "max_depth": 2,
                "min_child_samples": max(60, int(tr_m.sum() * 0.03)),
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.7,
                "reg_alpha": 3.0,
                "reg_lambda": 30.0,
                "seed": self.seed,
                "n_jobs": 1,
                "verbose": -1,
            },
            dtr,
            num_boost_round=70,
        )
        va_tree = bst_inner.predict(X[va_m], raw_score=True)

        # 2. Optimize shrunk (w_fund, w_tree) on inner-val log-loss
        best_ll = float(log_loss_vec(y_int[va_m], expit(l_open[va_m])).mean())
        best_wf, best_wt = 0.0, 0.0
        for wf in (0.0, 0.04, 0.08, 0.12, 0.18, 0.25, 0.35):
            for wt in (0.0, 0.25, 0.50, 0.75, 1.0):
                p_try = expit(l_open[va_m] + wf * l_diff[va_m] + wt * va_tree)
                ll = float(log_loss_vec(y_int[va_m], p_try).mean())
                if ll < best_ll - 1e-6:
                    best_ll = ll
                    best_wf, best_wt = wf, wt

        self.w_fund = best_wf
        self.w_tree = best_wt

        # 3. Refit residual tree on 100% of training window
        if self.w_tree > 0.0:
            dfull = lgb.Dataset(X, label=y_int, init_score=l_open)
            self.booster = lgb.train(
                {
                    "objective": "binary",
                    "learning_rate": 0.015,
                    "num_leaves": 5,
                    "max_depth": 2,
                    "min_child_samples": max(60, int(len(y_int) * 0.03)),
                    "subsample": 0.8,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.7,
                    "reg_alpha": 3.0,
                    "reg_lambda": 30.0,
                    "seed": self.seed,
                    "n_jobs": 1,
                    "verbose": -1,
                },
                dfull,
                num_boost_round=70,
            )
        return self

    def predict_proba(self, X_raw: np.ndarray, open_p: np.ndarray, fund_p: np.ndarray) -> np.ndarray:
        X = self.imputer.transform(X_raw)
        l_open = safe_logit(open_p)
        l_diff = safe_logit(fund_p) - l_open
        tree_off = self.booster.predict(X, raw_score=True) if (self.booster is not None and self.w_tree > 0.0) else 0.0
        return np.clip(expit(l_open + self.w_fund * l_diff + self.w_tree * tree_off), 0.005, 0.995)


def run_expanding_walk_forward_suite(
    df: pd.DataFrame,
    *,
    sport: str,
    fundamental_features: List[str],
    enhanced_features: List[str],
    baseline_features: List[str],
    feature_groups: Dict[str, List[str]],
    eval_seasons: Sequence[int],
    seed: int = 42,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """Run strictly chronological expanding-window walk-forward evaluation across ALL 5 model families (A–E).

    For every evaluation season `s` in `eval_seasons`:
      - Fits ONLY on seasons strictly `< s` (or earlier calendar dates inside season `s` via bi-monthly refits!)
      - Strictly enforces `train_date < test_date` on every single observation.
      - Evaluates Families A, B, C, D, E on identical games + computes feature-group ablations + bootstrap CIs.
    """
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    # Build chronological retrain blocks: split each eval season into 2 chronological halves so models adapt in-season without lookahead
    eval_mask = df["season"].isin(eval_seasons).values
    if eval_mask.sum() < 50:
        raise ValueError(f"{sport}: insufficient eval games ({eval_mask.sum()}) for seasons {eval_seasons}")

    # Storage for OOF predictions per family
    families = [
        "ag_v4_baseline_glm",      # E
        "ag_v4_fundamental",       # A
        "ag_v4_enhanced",          # B
        "ag_v4_market_informed",   # C
        "ag_v4_market_residual",   # D
    ]
    oof_store: Dict[str, List[pd.DataFrame]] = {f: [] for f in families}
    last_artifacts: Dict[str, Any] = {}
    ablation_oof: Dict[str, List[pd.DataFrame]] = {grp: [] for grp in feature_groups}

    has_open_mkt = "open_p_home" in df.columns and df["open_p_home"].notna().sum() >= 100
    has_enhanced_diff = set(enhanced_features) != set(fundamental_features)

    # Walk forward chronologically by season (with mid-season refit strictly on earlier dates)
    for s in sorted(set(int(x) for x in eval_seasons)):
        s_df = df[df["season"] == s]
        if len(s_df) == 0:
            continue
        uniq_d = sorted(s_df["game_date"].unique())
        mid_d = uniq_d[len(uniq_d) // 2]
        blocks = [
            (uniq_d[0], mid_d, True),   # first half: [start, mid_d)
            (mid_d, uniq_d[-1], False), # second half: [mid_d, end]
        ] if len(uniq_d) >= 12 else [(uniq_d[0], uniq_d[-1], False)]

        for b_start, b_end, exclusive_end in blocks:
            tr_df = df[df["game_date"] < b_start]
            if exclusive_end:
                te_df = df[(df["season"] == s) & (df["game_date"] >= b_start) & (df["game_date"] < b_end)]
            else:
                te_df = df[(df["season"] == s) & (df["game_date"] >= b_start) & (df["game_date"] <= b_end)]

            if len(tr_df) < 150 or len(te_df) == 0:
                continue

            # Verify strict chronological separation (zero same-day overlap!)
            assert str(tr_df["game_date"].max()) < str(te_df["game_date"].min()), "Chronological split violation!"

            y_tr = tr_df["home_win"].values.astype(int)
            m_tr = tr_df["actual_margin"].values.astype(float)
            t_tr = tr_df["actual_total"].values.astype(float)
            d_tr = tr_df["game_date"].astype(str).tolist()

            base_meta = te_df[["game_id", "game_date", "season", "home_team", "away_team", "home_win", "actual_margin", "actual_total"]].copy()
            for mcol in ("open_p_home", "open_spread_home", "open_total", "close_p_home", "close_spread_home", "close_total"):
                if mcol in te_df.columns:
                    base_meta[mcol] = te_df[mcol].values
            base_meta["train_cutoff_date"] = str(tr_df["game_date"].max())

            # ---- Family E: Simple Statistical Baseline (GLM + Ridge) ----
            imp_e = SimpleImputer(strategy="median")
            sc_e = StandardScaler()
            Xe_tr = sc_e.fit_transform(imp_e.fit_transform(tr_df[baseline_features].values.astype(float)))
            Xe_te = sc_e.transform(imp_e.transform(te_df[baseline_features].values.astype(float)))
            lr_e = LogisticRegression(C=0.5, max_iter=300).fit(Xe_tr, y_tr)
            rm_e = Ridge(alpha=10.0).fit(Xe_tr, m_tr)
            rt_e = Ridge(alpha=10.0).fit(Xe_tr, t_tr)
            df_e = base_meta.copy()
            df_e["p_home"] = np.clip(lr_e.predict_proba(Xe_te)[:, 1], 0.005, 0.995)
            df_e["pred_margin"] = rm_e.predict(Xe_te)
            df_e["pred_margin_sigma"] = float(np.std(m_tr))
            df_e["pred_total"] = rt_e.predict(Xe_te)
            df_e["pred_total_sigma"] = float(np.std(t_tr))
            oof_store["ag_v4_baseline_glm"].append(df_e)
            last_artifacts["ag_v4_baseline_glm"] = {"lr": lr_e, "rm": rm_e, "rt": rt_e, "features": baseline_features}

            # ---- Family A: Fundamental Raw-Observation Nonlinear Distributional Stack ----
            Xa_tr = tr_df[fundamental_features].values.astype(float)
            Xa_te = te_df[fundamental_features].values.astype(float)
            model_a = NonlinearDistributionalStack(sport=sport, seed=seed, fast_mode=fast_mode).fit(Xa_tr, y_tr, m_tr, t_tr, d_tr)
            out_a = model_a.predict_distributions(Xa_te)
            df_a = base_meta.copy()
            for k, v in out_a.items():
                df_a[k] = v
            oof_store["ag_v4_fundamental"].append(df_a)
            last_artifacts["ag_v4_fundamental"] = {"model": model_a, "features": fundamental_features, "hyperparams": model_a.best_hyperparams}

            # ---- Feature-Group Removal Ablations on Family A ----
            for grp_name, drop_cols in feature_groups.items():
                keep = [c for c in fundamental_features if c not in set(drop_cols)]
                if len(keep) < 3 or len(keep) == len(fundamental_features):
                    continue
                m_abl = NonlinearDistributionalStack(sport=sport, seed=seed, fast_mode=True).fit(
                    tr_df[keep].values.astype(float), y_tr, m_tr, t_tr, d_tr
                )
                o_abl = m_abl.predict_distributions(te_df[keep].values.astype(float))
                df_ab = base_meta[["game_id", "game_date", "season", "home_win"]].copy()
                df_ab["p_home"] = o_abl["p_home"]
                ablation_oof[grp_name].append(df_ab)

            # ---- Family B: Enhanced External-Data Model ----
            if has_enhanced_diff:
                Xb_tr = tr_df[enhanced_features].values.astype(float)
                Xb_te = te_df[enhanced_features].values.astype(float)
                model_b = NonlinearDistributionalStack(sport=sport, seed=seed + 101, fast_mode=fast_mode).fit(Xb_tr, y_tr, m_tr, t_tr, d_tr)
                out_b = model_b.predict_distributions(Xb_te)
                df_b = base_meta.copy()
                for k, v in out_b.items():
                    df_b[k] = v
                oof_store["ag_v4_enhanced"].append(df_b)
                last_artifacts["ag_v4_enhanced"] = {"model": model_b, "features": enhanced_features, "hyperparams": model_b.best_hyperparams}
            else:
                oof_store["ag_v4_enhanced"].append(df_a.copy())
                last_artifacts["ag_v4_enhanced"] = last_artifacts["ag_v4_fundamental"]

            # ---- Family C & D: Market-Informed & Market-Residual (strictly Opening Odds ONLY!) ----
            if has_open_mkt:
                tr_mkt_mask = tr_df["open_p_home"].notna().values
                te_mkt_mask = te_df["open_p_home"].notna().values
                if tr_mkt_mask.sum() >= 120 and te_mkt_mask.sum() > 0:
                    tr_m = tr_df[tr_mkt_mask]
                    te_m = te_df[te_mkt_mask]
                    mkt_cols = [c for c in ("open_p_home", "open_spread_home", "open_total") if c in df.columns and tr_m[c].notna().sum() >= 80]
                    c_feats = list(dict.fromkeys(fundamental_features + mkt_cols))
                    # Family C: Nonlinear Stack combining Fundamental + Pregame Opening Market
                    model_c = NonlinearDistributionalStack(sport=sport, seed=seed + 202, fast_mode=True).fit(
                        tr_m[c_feats].values.astype(float),
                        tr_m["home_win"].values.astype(int),
                        tr_m["actual_margin"].values.astype(float),
                        tr_m["actual_total"].values.astype(float),
                        tr_m["game_date"].astype(str).tolist(),
                    )
                    out_c = model_c.predict_distributions(te_m[c_feats].values.astype(float))
                    df_c = base_meta.loc[te_m.index].copy()
                    for k, v in out_c.items():
                        df_c[k] = v
                    oof_store["ag_v4_market_informed"].append(df_c)
                    last_artifacts["ag_v4_market_informed"] = {"model": model_c, "features": c_feats, "hyperparams": model_c.best_hyperparams}

                    # Family D: True Market-Residual Offset Boosting (init_score = logit(open_p_home))
                    imp_d = SimpleImputer(strategy="median")
                    Xd_tr = imp_d.fit_transform(tr_m[fundamental_features].values.astype(float))
                    Xd_te = imp_d.transform(te_m[fundamental_features].values.astype(float))
                    init_tr = safe_logit(tr_m["open_p_home"].values.astype(float))
                    init_te = safe_logit(te_m["open_p_home"].values.astype(float))
                    dtrain = lgb.Dataset(Xd_tr, label=tr_m["home_win"].values.astype(int), init_score=init_tr)
                    bst_d = lgb.train(
                        {
                            "objective": "binary",
                            "learning_rate": 0.015,
                            "num_leaves": 7,
                            "min_data_in_leaf": 60,
                            "feature_fraction": 0.7,
                            "bagging_fraction": 0.8,
                            "bagging_freq": 1,
                            "lambda_l1": 3.0,
                            "lambda_l2": 20.0,
                            "seed": seed + 303,
                            "num_threads": 1,
                            "verbose": -1,
                        },
                        dtrain,
                        num_boost_round=45,
                    )
                    raw_res = bst_d.predict(Xd_te, raw_score=True)
                    p_d = np.clip(expit(init_te + raw_res), 0.005, 0.995)
                    df_d = base_meta.loc[te_m.index].copy()
                    df_d["p_home"] = p_d
                    df_d["pred_margin"] = out_c["pred_margin"]
                    df_d["pred_margin_sigma"] = out_c["pred_margin_sigma"]
                    df_d["pred_total"] = out_c["pred_total"]
                    df_d["pred_total_sigma"] = out_c["pred_total_sigma"]
                    oof_store["ag_v4_market_residual"].append(df_d)
                    last_artifacts["ag_v4_market_residual"] = {"booster": bst_d, "imputer": imp_d, "features": fundamental_features}

    # Concatenate & evaluate every family rigorously
    eval_summary: Dict[str, Any] = {"sport": sport, "families": {}, "ablations": {}, "oof_frames": {}}
    fam_dfs: Dict[str, pd.DataFrame] = {}
    for fam in families:
        if not oof_store[fam]:
            continue
        fdf = pd.concat(oof_store[fam], ignore_index=True).sort_values(["game_date", "game_id"]).reset_index(drop=True)
        # Add derived spread/total cover probabilities from heteroskedastic distributional forecasts
        if "open_spread_home" in fdf.columns:
            sp = fdf["open_spread_home"].values.astype(float)
            fdf["p_cover_open_spread"] = np.where(
                np.isfinite(sp),
                norm.cdf((fdf["pred_margin"].values + sp) / np.maximum(1.0, fdf["pred_margin_sigma"].values)),
                np.nan,
            )
        if "open_total" in fdf.columns:
            tot = fdf["open_total"].values.astype(float)
            fdf["p_over_open_total"] = np.where(
                np.isfinite(tot),
                norm.cdf((fdf["pred_total"].values - tot) / np.maximum(1.0, fdf["pred_total_sigma"].values)),
                np.nan,
            )
        fam_dfs[fam] = fdf
        eval_summary["oof_frames"][fam] = fdf

        y = fdf["home_win"].values.astype(float)
        p = fdf["p_home"].values.astype(float)
        m_act = fdf["actual_margin"].values.astype(float)
        t_act = fdf["actual_total"].values.astype(float)
        m_pred = fdf["pred_margin"].values.astype(float)
        t_pred = fdf["pred_total"].values.astype(float)
        ll = log_loss_vec(y, p)
        br = brier_vec(y, p)
        c_int, c_slp = calibration_intercept_slope(y, p)

        # ATS & O/U accuracy on non-push games (while including pushes in MAE/RMSE!)
        ats_acc = None
        ou_acc = None
        if "open_spread_home" in fdf.columns:
            sp = fdf["open_spread_home"].values.astype(float)
            ok = np.isfinite(sp) & ((m_act + sp) != 0)
            if ok.sum() > 20:
                ats_acc = round(float(np.mean((m_pred[ok] + sp[ok] > 0) == (m_act[ok] + sp[ok] > 0))), 4)
        if "open_total" in fdf.columns:
            tl = fdf["open_total"].values.astype(float)
            ok = np.isfinite(tl) & (t_act != tl)
            if ok.sum() > 20:
                ou_acc = round(float(np.mean((t_pred[ok] > tl[ok]) == (t_act[ok] > tl[ok]))), 4)

        # Season-level stability
        by_season = {}
        for sv, grp in fdf.groupby("season"):
            gy = grp["home_win"].values.astype(float)
            gp = grp["p_home"].values.astype(float)
            by_season[str(int(sv))] = {
                "n_games": int(len(grp)),
                "log_loss": round(float(log_loss_vec(gy, gp).mean()), 5),
                "brier": round(float(brier_vec(gy, gp).mean()), 5),
                "margin_mae": round(float(np.mean(np.abs(grp["actual_margin"].values - grp["pred_margin"].values))), 3),
            }

        # Paired market benchmarks (identical matched game IDs, including pushes in MAE!)
        mkt_comp: Dict[str, Any] = {}
        for m_label, p_col, s_col, t_col in [
            ("open_market", "open_p_home", "open_spread_home", "open_total"),
            ("close_market", "close_p_home", "close_spread_home", "close_total"),
        ]:
            if p_col in fdf.columns:
                ok = fdf[p_col].notna().values
                if ok.sum() >= 30:
                    pm = fdf.loc[ok, p_col].values.astype(float)
                    ym = fdf.loc[ok, "home_win"].values.astype(float)
                    llm = log_loss_vec(ym, pm)
                    ci = block_bootstrap_paired_ci(ll[ok], llm, fdf.loc[ok, "game_date"].tolist())
                    mc = {
                        "n_matched": int(ok.sum()),
                        "model_ll": round(float(ll[ok].mean()), 5),
                        "market_ll": round(float(llm.mean()), 5),
                        "delta_model_minus_market": ci,
                    }
                    if s_col in fdf.columns and fdf.loc[ok, s_col].notna().sum() >= 30:
                        ok_s = ok & fdf[s_col].notna().values
                        mc["model_margin_mae_matched"] = round(float(np.mean(np.abs(m_act[ok_s] - m_pred[ok_s]))), 3)
                        mc["market_spread_mae_matched"] = round(float(np.mean(np.abs(m_act[ok_s] - (-fdf.loc[ok_s, s_col].values.astype(float))))), 3)
                    if t_col in fdf.columns and fdf.loc[ok, t_col].notna().sum() >= 30:
                        ok_t = ok & fdf[t_col].notna().values
                        mc["model_total_mae_matched"] = round(float(np.mean(np.abs(t_act[ok_t] - t_pred[ok_t]))), 3)
                        mc["market_total_mae_matched"] = round(float(np.mean(np.abs(t_act[ok_t] - fdf.loc[ok_t, t_col].values.astype(float)))), 3)
                    mkt_comp[m_label] = mc

        # Paired comparison vs Baseline GLM (E)
        vs_base = None
        if "ag_v4_baseline_glm" in fam_dfs and fam != "ag_v4_baseline_glm":
            j_b = fdf[["game_id", "game_date", "home_win", "p_home"]].merge(
                fam_dfs["ag_v4_baseline_glm"][["game_id", "p_home"]], on="game_id", suffixes=("_f", "_b")
            )
            if len(j_b) >= 30:
                vs_base = block_bootstrap_paired_ci(
                    log_loss_vec(j_b["home_win"].values, j_b["p_home_f"].values),
                    log_loss_vec(j_b["home_win"].values, j_b["p_home_b"].values),
                    j_b["game_date"].tolist(),
                )

        # 4-tier returns against opening market
        returns = (
            evaluate_four_tier_returns(y, p, fdf["open_p_home"].values.astype(float))
            if "open_p_home" in fdf.columns
            else {"note": "no_opening_market_odds_available"}
        )

        eval_summary["families"][fam] = {
            "n_games": int(len(fdf)),
            "seasons": sorted(int(x) for x in fdf["season"].unique()),
            "log_loss": round(float(ll.mean()), 5),
            "brier": round(float(br.mean()), 5),
            "accuracy": round(float(np.mean((p >= 0.5) == (y == 1.0))), 4),
            "ece": round(compute_ece(y, p), 5),
            "cal_intercept": round(c_int, 4),
            "cal_slope": round(c_slp, 4),
            "margin_mae": round(float(np.mean(np.abs(m_act - m_pred))), 3),
            "margin_rmse": round(float(np.sqrt(np.mean((m_act - m_pred) ** 2))), 3),
            "total_mae": round(float(np.mean(np.abs(t_act - t_pred))), 3),
            "total_rmse": round(float(np.sqrt(np.mean((t_act - t_pred) ** 2))), 3),
            "ats_accuracy_open": ats_acc,
            "ou_accuracy_open": ou_acc,
            "vs_baseline_glm": vs_base,
            "market_comparisons": mkt_comp,
            "by_season": by_season,
            "four_tier_returns": returns,
        }

    # Feature-group removal ablations (with Holm-Bonferroni multiple-testing correction)
    if "ag_v4_fundamental" in fam_dfs:
        f_a = fam_dfs["ag_v4_fundamental"][["game_id", "game_date", "home_win", "p_home"]]
        raw_pvals: Dict[str, float] = {}
        for grp_name, parts in ablation_oof.items():
            if not parts:
                continue
            ab_df = pd.concat(parts, ignore_index=True)
            jm = f_a.merge(ab_df[["game_id", "p_home"]], on="game_id", suffixes=("_full", "_dropped"))
            if len(jm) < 30:
                continue
            ll_full = log_loss_vec(jm["home_win"].values, jm["p_home_full"].values)
            ll_drop = log_loss_vec(jm["home_win"].values, jm["p_home_dropped"].values)
            # Positive delta = dropping group WORSENS log loss (group is HELPFUL!)
            ci = block_bootstrap_paired_ci(ll_drop, ll_full, jm["game_date"].tolist())
            raw_pvals[grp_name] = ci["p_value"]
            eval_summary["ablations"][grp_name] = {
                "n_games": int(len(jm)),
                "full_ll": round(float(ll_full.mean()), 5),
                "dropped_ll": round(float(ll_drop.mean()), 5),
                "delta_dropped_minus_full": ci,
                "helpful": ci["mean_diff"] > 0,
            }
        adj = holm_bonferroni(raw_pvals)
        for grp_name, p_adj in adj.items():
            eval_summary["ablations"][grp_name]["holm_bonferroni_p"] = p_adj

    eval_summary["artifacts"] = last_artifacts
    return eval_summary
