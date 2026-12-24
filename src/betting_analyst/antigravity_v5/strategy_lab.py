"""Antigravity V5 — Market-Beating Strategy Lab (DEC-027).

Implements the exact 7-step protocol:
1. Train strictly on historical data through 2023-12-31 (where available).
2. Develop, iterate (Wave 1 V5.0 + Wave 2 V5.1 rebuild on failed cells), and optimize
   strategy rules strictly on Calendar Year 2024 (`2024-01-01 .. 2024-12-31`).
3. Apply a disciplined pre-registered 2024 selection gate with half-year consistency,
   +1% slippage profitability, and calibration checks; output explicit `ABSTAIN (0 plays)`
   wherever no edge is established.
4. Freeze all 2024-selected strategies before evaluating Calendar Year 2025.
5. Replay every eligible Calendar Year 2025 game (`2025-01-01 .. 2025-12-31`)
   chronologically against historical sportsbook lines (labeled `HISTORICAL_DEVELOPMENT_EVIDENCE`).
6. Separate Frozen 2024->2025 Strategy Scorecard from 2025 Diagnostic Threshold Grids
   and 2025 Discovery Lab window tests.
7. Freeze surviving candidates with immutable SHA-256 specs for prospective DEC-011
   unseen-game validation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

from .dlab_bridge import is_dlab
from betting_analyst.antigravity_v5.historical_odds_2020_2025 import (
    american_to_decimal,
    apply_slippage_decimal,
    expected_value_per_unit,
    load_multiyear_odds,
    settle_bet_pnl,
    settle_ml,
    settle_spread,
    settle_total,
)
from betting_analyst.antigravity_v5.market_beating_features import build_v5_sport_dataset
from betting_analyst.utilization_receipts import DatasetAccessTracker

OUT_ROOT = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v5")
STAKE_USD = 100.0
SPORTS_ALL = ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"]
MARKETS_ALL = ["ML", "SPREAD", "TOTAL"]

MIN_PLAYS_2024 = {"NFL": 20, "NCAAF": 20, "NBA": 35, "NHL": 35, "NCAAB": 35}
MIN_PLAYS_2025 = {"NFL": 12, "NCAAF": 12, "NBA": 20, "NHL": 20, "NCAAB": 20}

ODDS_BANDS_ML = {
    "ALL": (1.01, 999.0),
    "NO_LONGSHOT_3.5": (1.01, 3.50),
    "MODERATE_1.5_2.5": (1.50, 2.50),
    "COINFLIP_1.75_2.2": (1.75, 2.20),
    "MOD_DOG_2.0_3.5": (2.00, 3.50),
}


def _clip_p(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 0.015, 0.985)


def binary_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return float("nan")
    yy = y[mask]
    pp = _clip_p(p[mask])
    return float(-np.mean(yy * np.log(pp) + (1.0 - yy) * np.log(1.0 - pp)))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return float("nan")
    return float(np.mean((y[mask] - _clip_p(p[mask])) ** 2))


def date_clustered_roi_ci(
    dates: np.ndarray, pnls: np.ndarray, stake: float = STAKE_USD, n_boot: int = 800, seed: int = 42
) -> Tuple[Optional[float], Optional[float]]:
    """Bootstrap 95% ROI CI resampled by game_date to keep same-day correlated bets together."""
    if len(pnls) < 5:
        return None, None
    df_tmp = pd.DataFrame({"d": dates, "p": pnls})
    grp = df_tmp.groupby("d", sort=True)["p"].agg(["sum", "count"])
    sums = grp["sum"].values.astype(float)
    cnts = grp["count"].values.astype(float)
    m = len(sums)
    if m < 3:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot_roi = sums[idx].sum(axis=1) / np.maximum(1.0, cnts[idx].sum(axis=1) * stake)
    lo, hi = np.percentile(boot_roi, [2.5, 97.5])
    return float(lo), float(hi)


def max_drawdown_units(pnls: np.ndarray, stake: float = STAKE_USD) -> float:
    if len(pnls) == 0:
        return 0.0
    cum = np.cumsum(pnls / stake)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = peak - cum
    return float(np.max(dd)) if len(dd) else 0.0


class OffsetResidualLogistic:
    """Market-anchored regularized logistic model: logit(p) = offset + b0 + X @ w.

    Exact convex L2-penalized objective solved via L-BFGS-B. Guarantees w -> 0 when
    features carry zero predictive signal beyond the market offset!
    """

    def __init__(self, l2_lambda: float = 100.0):
        self.l2_lambda = float(l2_lambda)
        self.scaler = StandardScaler()
        self.medians_: Optional[np.ndarray] = None
        self.w_: Optional[np.ndarray] = None
        self.b0_: float = 0.0

    def _clean(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if fit:
            med = np.nanmedian(arr, axis=0)
            self.medians_ = np.where(np.isfinite(med), med, 0.0)
        assert self.medians_ is not None
        out = np.where(np.isfinite(arr), arr, self.medians_)
        out = np.clip(out, -1e4, 1e4)
        return self.scaler.fit_transform(out) if fit else self.scaler.transform(out)

    def fit(self, X: np.ndarray, y: np.ndarray, offset_logit: np.ndarray) -> "OffsetResidualLogistic":
        Xs = self._clean(X, fit=True)
        yy = np.asarray(y, dtype=float)
        off = np.asarray(offset_logit, dtype=float)
        n, d = Xs.shape
        lam = self.l2_lambda

        def loss_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            b0 = theta[0]
            w = theta[1:]
            z = np.clip(off + b0 + Xs @ w, -20.0, 20.0)
            p = expit(z)
            # Negative log-likelihood + 0.5 * lam * ||w||^2 + 0.5 * (lam * 0.25) * b0^2
            nll = -np.sum(yy * np.log(np.clip(p, 1e-9, 1.0)) + (1.0 - yy) * np.log(np.clip(1.0 - p, 1e-9, 1.0)))
            reg = 0.5 * lam * float(np.dot(w, w)) + 0.5 * (lam * 0.25) * float(b0 * b0)
            diff = p - yy
            gb0 = float(np.sum(diff)) + (lam * 0.25) * b0
            gw = Xs.T @ diff + lam * w
            return float(nll + reg), np.concatenate(([gb0], gw))

        res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 150})
        self.b0_ = float(res.x[0])
        self.w_ = res.x[1:].copy()
        return self

    def predict_proba(self, X: np.ndarray, offset_logit: np.ndarray) -> np.ndarray:
        assert self.w_ is not None
        Xs = self._clean(X, fit=False)
        z = np.clip(np.asarray(offset_logit, dtype=float) + self.b0_ + Xs @ self.w_, -15.0, 15.0)
        return _clip_p(expit(z))


class ResidualLightGBM:
    """Constrained shallow residual LightGBM anchored at `init_score = logit(p_mkt)`."""

    def __init__(self, reg_lambda: float = 35.0, max_depth: int = 2, n_estimators: int = 75):
        self.reg_lambda = float(reg_lambda)
        self.max_depth = int(max_depth)
        self.n_estimators = int(n_estimators)
        self.medians_: Optional[np.ndarray] = None
        self.booster_: Any = None
        self.fallback_: Optional[OffsetResidualLogistic] = None

    def _clean(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if fit:
            med = np.nanmedian(arr, axis=0)
            self.medians_ = np.where(np.isfinite(med), med, 0.0)
        assert self.medians_ is not None
        return np.where(np.isfinite(arr), arr, self.medians_)

    def fit(self, X: np.ndarray, y: np.ndarray, offset_logit: np.ndarray) -> "ResidualLightGBM":
        Xc = self._clean(X, fit=True)
        yy = np.asarray(y, dtype=float)
        off = np.asarray(offset_logit, dtype=float)
        if (not HAS_LGB) or len(yy) < 160:
            self.fallback_ = OffsetResidualLogistic(l2_lambda=120.0).fit(Xc, yy, off)
            return self
        # Chronological inner split (80/20) for early stopping so trees stop immediately if noise!
        cut = max(100, int(0.80 * len(yy)))
        dtr = lgb.Dataset(Xc[:cut], label=yy[:cut], init_score=off[:cut], free_raw_data=False)
        dva = lgb.Dataset(Xc[cut:], label=yy[cut:], init_score=off[cut:], reference=dtr, free_raw_data=False)
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.02,
            "max_depth": self.max_depth,
            "num_leaves": max(3, 2 ** self.max_depth),
            "min_child_samples": max(35, min(80, len(yy) // 12)),
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": 2.0,
            "verbose": -1,
            "n_jobs": 2,
            "seed": 42,
        }
        callbacks = [lgb.early_stopping(stopping_rounds=15, verbose=False)]
        self.booster_ = lgb.train(
            params, dtr, num_boost_round=self.n_estimators,
            valid_sets=[dva], callbacks=callbacks,
        )
        return self

    def predict_proba(self, X: np.ndarray, offset_logit: np.ndarray) -> np.ndarray:
        Xc = self._clean(X, fit=False)
        off = np.asarray(offset_logit, dtype=float)
        if self.fallback_ is not None:
            return self.fallback_.predict_proba(Xc, off)
        assert self.booster_ is not None
        if self.booster_.best_iteration == 0:
            return _clip_p(expit(off))
        raw_delta = self.booster_.predict(Xc, raw_score=True, num_iteration=self.booster_.best_iteration)
        return _clip_p(expit(np.clip(off + raw_delta, -15.0, 15.0)))


class HuberResidualSpreadTotal:
    """Wave-2 Huber point-residual model for SPREAD (`margin+spread`) and TOTAL (`total-line`)."""

    def __init__(self, alpha: float = 50.0, shrink: float = 0.50):
        self.alpha = float(alpha)
        self.shrink = float(shrink)
        self.scaler = StandardScaler()
        self.medians_: Optional[np.ndarray] = None
        self.model = HuberRegressor(alpha=alpha, max_iter=300)
        self.sigma_: float = 10.0

    def _clean(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if fit:
            med = np.nanmedian(arr, axis=0)
            self.medians_ = np.where(np.isfinite(med), med, 0.0)
        assert self.medians_ is not None
        out = np.where(np.isfinite(arr), arr, self.medians_)
        out = np.clip(out, -1e4, 1e4)
        return self.scaler.fit_transform(out) if fit else self.scaler.transform(out)

    def fit(self, X: np.ndarray, y_cont: np.ndarray) -> "HuberResidualSpreadTotal":
        Xs = self._clean(X, fit=True)
        yc = np.asarray(y_cont, dtype=float)
        self.model.fit(Xs, yc)
        preds = self.model.predict(Xs)
        resid = yc - preds
        self.sigma_ = max(1.0, float(np.std(resid)))
        return self

    def predict_proba(self, X: np.ndarray, offset_logit: np.ndarray) -> np.ndarray:
        Xs = self._clean(X, fit=False)
        pred_delta = self.model.predict(Xs) * self.shrink
        # Convert predicted point residual relative to line into probability shift over market offset
        p_raw = norm.cdf(pred_delta / self.sigma_)
        z_shift = logit(_clip_p(p_raw))
        return _clip_p(expit(np.clip(np.asarray(offset_logit, dtype=float) + z_shift, -15.0, 15.0)))


class PureFundamentalBase:
    """Strictly raw-warehouse fundamental model (ZERO market inputs during training!)."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.medians_: Optional[np.ndarray] = None
        self.clf = LogisticRegression(C=0.12, max_iter=500)
        self.reg_m = Ridge(alpha=60.0)
        self.reg_t = Ridge(alpha=60.0)
        self.sigma_m_: float = 12.0
        self.sigma_t_: float = 16.0

    def _clean(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if fit:
            med = np.nanmedian(arr, axis=0)
            self.medians_ = np.where(np.isfinite(med), med, 0.0)
        assert self.medians_ is not None
        out = np.where(np.isfinite(arr), arr, self.medians_)
        out = np.clip(out, -1e4, 1e4)
        return self.scaler.fit_transform(out) if fit else self.scaler.transform(out)

    def fit(self, X: np.ndarray, y_win: np.ndarray, y_margin: np.ndarray, y_total: np.ndarray) -> "PureFundamentalBase":
        Xs = self._clean(X, fit=True)
        # Filter non-ties for binary win classifier
        non_tie = (y_win == 0.0) | (y_win == 1.0)
        self.clf.fit(Xs[non_tie], y_win[non_tie].astype(int))
        self.reg_m.fit(Xs, y_margin)
        self.reg_t.fit(Xs, y_total)
        self.sigma_m_ = max(1.5, float(np.std(y_margin - self.reg_m.predict(Xs))))
        self.sigma_t_ = max(1.5, float(np.std(y_total - self.reg_t.predict(Xs))))
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xs = self._clean(X, fit=False)
        p_win = _clip_p(self.clf.predict_proba(Xs)[:, 1])
        pred_m = self.reg_m.predict(Xs)
        pred_t = self.reg_t.predict(Xs)
        return p_win, pred_m, pred_t


def _prepare_market_table(
    games_df: pd.DataFrame,
    odds_df: pd.DataFrame,
    window: str,
    market: str,
) -> pd.DataFrame:
    """Join games with a single pricing window & construct exact target/odds columns for `market`."""
    ow = odds_df[odds_df["price_regime"] == window].copy()
    if len(ow) == 0:
        return pd.DataFrame()
    g = games_df.copy()
    g["game_id_s"] = g["game_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    if is_dlab(window):
        # Never let incidental price fields on the game history shadow the target quote.
        g = g.drop(columns=list((set(g.columns) & set(ow.columns)) - {"game_id"}))
        g = g[g["game_date"].astype(str).str.startswith("2025-")]
    m = g.merge(ow, left_on="game_id_s", right_on="game_id", how="inner", suffixes=("", "_odds"))
    if len(m) == 0:
        return pd.DataFrame()

    # Attach open-to-close line movement ONLY when window == SPORTSBOOK_CLOSE_SIM (NEVER for OPEN!)
    m["uses_opening_odds_input"] = False
    m["v5_line_move_spread"] = 0.0
    m["v5_line_move_total"] = 0.0
    m["v5_line_move_logit"] = 0.0
    if window == "SPORTSBOOK_CLOSE_SIM":
        op = odds_df[odds_df["price_regime"] == "SPORTSBOOK_OPEN_SIM"][
            ["game_id", "spread_home", "total_line", "p_ml_home_novig"]
        ].rename(columns={
            "spread_home": "_op_spread", "total_line": "_op_total", "p_ml_home_novig": "_op_p_ml"
        })
        if len(op) > 0:
            m = m.merge(op, left_on="game_id_s", right_on="game_id", how="left", suffixes=("", "_op"))
            has_op = m["_op_spread"].notna() | m["_op_total"].notna() | m["_op_p_ml"].notna()
            if has_op.any():
                m["uses_opening_odds_input"] = has_op.values
                m["v5_line_move_spread"] = (m["spread_home"] - m["_op_spread"]).fillna(0.0)
                m["v5_line_move_total"] = (m["total_line"] - m["_op_total"]).fillna(0.0)
                p_c = _clip_p(m["p_ml_home_novig"].fillna(0.5).values)
                p_o = _clip_p(m["_op_p_ml"].fillna(0.5).values)
                m["v5_line_move_logit"] = np.where(
                    m["p_ml_home_novig"].notna() & m["_op_p_ml"].notna(),
                    logit(p_c) - logit(p_o),
                    0.0,
                )
            m.drop(columns=["game_id_op", "_op_spread", "_op_total", "_op_p_ml"], inplace=True, errors="ignore")

    if market == "ML":
        m = m[m["p_ml_home_novig"].notna() & m["ml_home"].notna() & m["ml_away"].notna()].copy()
        m["p_mkt"] = _clip_p(m["p_ml_home_novig"].values)
        m["odds_pos"] = m["ml_home"].apply(american_to_decimal)
        m["odds_neg"] = m["ml_away"].apply(american_to_decimal)
        m["vig_mkt"] = m["vig_ml"].fillna(0.045)
        m["line_val"] = 0.0
        m["y_bin"] = np.where(m["actual_margin"] > 0, 1.0, np.where(m["actual_margin"] < 0, 0.0, np.nan))
        m["y_cont"] = m["actual_margin"].astype(float)
        m["side_pos_name"] = "HOME"
        m["side_neg_name"] = "AWAY"
    elif market == "SPREAD":
        m = m[m["spread_home"].notna() & m["spread_home_odds"].notna() & m["spread_away_odds"].notna()].copy()
        m["p_mkt"] = _clip_p(m["p_spread_home_novig"].fillna(0.5).values)
        m["odds_pos"] = m["spread_home_odds"].apply(american_to_decimal)
        m["odds_neg"] = m["spread_away_odds"].apply(american_to_decimal)
        m["vig_mkt"] = m["vig_spread"].fillna(0.045)
        m["line_val"] = m["spread_home"].astype(float)
        adj = m["actual_margin"].astype(float) + m["spread_home"].astype(float)
        m["y_bin"] = np.where(adj > 1e-9, 1.0, np.where(adj < -1e-9, 0.0, np.nan))
        m["y_cont"] = adj
        m["side_pos_name"] = "HOME"
        m["side_neg_name"] = "AWAY"
    elif market == "TOTAL":
        m = m[m["total_line"].notna() & m["over_odds"].notna() & m["under_odds"].notna()].copy()
        m["p_mkt"] = _clip_p(m["p_over_novig"].fillna(0.5).values)
        m["odds_pos"] = m["over_odds"].apply(american_to_decimal)
        m["odds_neg"] = m["under_odds"].apply(american_to_decimal)
        m["vig_mkt"] = m["vig_total"].fillna(0.045)
        m["line_val"] = m["total_line"].astype(float)
        diff = m["actual_total"].astype(float) - m["total_line"].astype(float)
        m["y_bin"] = np.where(diff > 1e-9, 1.0, np.where(diff < -1e-9, 0.0, np.nan))
        m["y_cont"] = diff
        m["side_pos_name"] = "OVER"
        m["side_neg_name"] = "UNDER"
    else:
        raise ValueError(f"Unknown market: {market}")

    m = m[m["odds_pos"].notna() & m["odds_neg"].notna()].copy()
    m["mkt_logit"] = logit(_clip_p(m["p_mkt"].values))
    m["v5_mkt_spread_home"] = pd.to_numeric(m["spread_home"], errors="coerce").fillna(0.0)
    m["v5_abs_spread"] = np.abs(m["v5_mkt_spread_home"].values)
    m["v5_is_home_dog"] = (m["v5_mkt_spread_home"].values > 0.0).astype(float)
    m["v5_mkt_total_line"] = pd.to_numeric(m["total_line"], errors="coerce").fillna(0.0)
    m["v5_mkt_vig"] = pd.to_numeric(m["vig_mkt"], errors="coerce").fillna(0.045)
    m["year"] = m["game_date"].astype(str).str.slice(0, 4).astype(int)
    m["month"] = m["game_date"].astype(str).str.slice(0, 7)
    return m.sort_values(["game_date", "game_id_s"], kind="mergesort").reset_index(drop=True)


def _generate_model_predictions_for_period(
    all_games_df: pd.DataFrame,
    mkt_df: pd.DataFrame,
    fund_feats: List[str],
    ineff_feats: List[str],
    compact_feats: List[str],
    market: str,
    window: str,
    eval_year: int,
    *,
    wave: int = 1,
    evaluation_frame: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Chronologically generate predictions for `eval_year` (`2024` or `2025`) with ZERO leakage.

    - For `eval_year == 2024`:
      - PureFundamentalBase trains strictly on `all_games_df[game_date <= 2023-12-31]`.
      - Market-residual models train strictly on `mkt_df[game_date <= 2023-12-31]` whenever
        `n_pre2024 >= 220`; otherwise (NCAAB where odds start in 2024), use strictly causal
        monthly expanding walk-forward within 2024 (`train_date < month_start`, minimum 120 rows),
        explicitly disclosed in `meta["train_regime"]`.
    - For `eval_year == 2025`:
      - Chronological monthly expanding walk-forward (`train_date < eval_month`, starting with
        `<= 2024-12-31` for Jan 2025!) so every 2025 forecast uses ONLY strictly prior games.
    """
    # Keep the original strategy's prior training sample. Recompute all predictions
    # on the target line, price and no-vig probabilities, never another window's scores.
    target = mkt_df
    if evaluation_frame is not None:
        if eval_year != 2025 or not evaluation_frame["price_regime"].map(is_dlab).all():
            raise ValueError("Discovery Lab is for 2025 evaluation only")
        if evaluation_frame.price_regime.nunique() != 1 or evaluation_frame.game_id_s.duplicated().any():
            raise ValueError("expected a single, unambiguous evaluation window")
        target = evaluation_frame
    eval_df = target[target["year"] == eval_year].copy().reset_index(drop=True)
    if len(eval_df) == 0:
        return pd.DataFrame(), {"status": "NO_EVAL_GAMES"}

    # Quote-relative features strictly from this window ONLY (zero undated-open dependency in Close!)
    mkt_struct_cols = ["v5_mkt_spread_home", "v5_abs_spread", "v5_is_home_dog", "v5_mkt_total_line", "v5_mkt_vig"]

    resid_cols = [c for c in ineff_feats + mkt_struct_cols if c in mkt_df.columns] + ["_fund_gap"]
    compact_resid_cols = [c for c in compact_feats + mkt_struct_cols if c in mkt_df.columns] + ["_fund_gap"]

    pre_cutoff = f"{eval_year - 1}-12-31"
    pre_mkt = mkt_df[(mkt_df["game_date"].astype(str) <= pre_cutoff) & mkt_df["y_bin"].notna()]

    # Determine expanding monthly blocks vs single pre-year train
    if eval_year == 2024 and len(pre_mkt) >= 220:
        blocks = [(eval_df["month"].unique().tolist(), pre_cutoff, "STRICT_PRE_2024_TRAIN")]
    elif eval_year == 2024:
        # NCAAB odds begin in 2024: use strictly chronological expanding monthly blocks within 2024
        months_sorted = sorted(eval_df["month"].unique().tolist())
        blocks = [([mo], f"{mo}-01", "INTRA_2024_EXPANDING_ODDS_START") for mo in months_sorted]
    else:
        # 2025 chronological monthly expanding walk-forward (`game_date < YYYY-MM-01`)
        months_sorted = sorted(eval_df["month"].unique().tolist())
        blocks = [([mo], f"{mo}-01", "CHRONOLOGICAL_EXPANDING_MONTHLY") for mo in months_sorted]

    out_chunks = []
    train_regimes_used = set()
    min_train_n = 999999
    max_train_cutoff = ""

    for mo_list, cutoff_str, regime_lbl in blocks:
        is_lt = cutoff_str.endswith("-01")
        if is_lt:
            tr_all = all_games_df[all_games_df["game_date"].astype(str) < cutoff_str]
            tr_mkt = mkt_df[(mkt_df["game_date"].astype(str) < cutoff_str) & mkt_df["y_bin"].notna()].copy()
        else:
            tr_all = all_games_df[all_games_df["game_date"].astype(str) <= cutoff_str]
            tr_mkt = mkt_df[(mkt_df["game_date"].astype(str) <= cutoff_str) & mkt_df["y_bin"].notna()].copy()

        te = eval_df[eval_df["month"].isin(mo_list)].copy()
        if len(te) == 0 or len(tr_all) < 120:
            continue

        # 1. Fit PureFundamentalBase on raw warehouse games strictly before cutoff
        fb = PureFundamentalBase().fit(
            tr_all[fund_feats].values,
            tr_all["home_win"].values,
            tr_all["actual_margin"].values,
            tr_all["actual_total"].values,
        )
        p_win_te, pm_te, pt_te = fb.predict(te[fund_feats].values)

        if market == "ML":
            p_fund_te = p_win_te
        elif market == "SPREAD":
            p_fund_te = _clip_p(norm.cdf((pm_te + te["line_val"].values) / fb.sigma_m_))
        else:  # TOTAL
            p_fund_te = _clip_p(norm.cdf((pt_te - te["line_val"].values) / fb.sigma_t_))
        te["p_fund"] = p_fund_te

        # Compute IDENTICAL strictly causal Ridge `_fund_gap` formula on BOTH `tr_mkt` and `te`
        # (zero train/test covariate shift, zero in-sample leakage!)
        def _causal_ridge_gap(frame: pd.DataFrame) -> np.ndarray:
            if market == "ML":
                rm = frame["ridge_exp_margin"].fillna(0.0).values if "ridge_exp_margin" in frame.columns else np.zeros(len(frame))
                return logit(_clip_p(norm.cdf(rm / fb.sigma_m_))) - frame["mkt_logit"].values
            if market == "SPREAD":
                rm = frame["ridge_exp_margin"].fillna(0.0).values if "ridge_exp_margin" in frame.columns else np.zeros(len(frame))
                return (rm + frame["line_val"].values) / fb.sigma_m_
            rt = frame["ridge_exp_total"].fillna(frame["line_val"]).values if "ridge_exp_total" in frame.columns else frame["line_val"].values
            return (rt - frame["line_val"].values) / fb.sigma_t_

        te["_fund_gap"] = _causal_ridge_gap(te)

        if len(tr_mkt) >= 120:
            tr_mkt["_fund_gap"] = _causal_ridge_gap(tr_mkt)

            # Wave 1 models
            m_lin = OffsetResidualLogistic(l2_lambda=100.0).fit(
                tr_mkt[resid_cols].values, tr_mkt["y_bin"].values, tr_mkt["mkt_logit"].values
            )
            te["p_resid_linear"] = m_lin.predict_proba(te[resid_cols].values, te["mkt_logit"].values)

            m_gbdt = ResidualLightGBM(reg_lambda=35.0, max_depth=2, n_estimators=75).fit(
                tr_mkt[resid_cols].values, tr_mkt["y_bin"].values, tr_mkt["mkt_logit"].values
            )
            te["p_resid_gbdt"] = m_gbdt.predict_proba(te[resid_cols].values, te["mkt_logit"].values)

            # Wave 2 rebuild models (compact situational + Huber point-residual)
            m_comp = OffsetResidualLogistic(l2_lambda=180.0).fit(
                tr_mkt[compact_resid_cols].values, tr_mkt["y_bin"].values, tr_mkt["mkt_logit"].values
            )
            te["p_situational_compact"] = m_comp.predict_proba(te[compact_resid_cols].values, te["mkt_logit"].values)

            if market in ("SPREAD", "TOTAL"):
                m_hub = HuberResidualSpreadTotal(alpha=60.0, shrink=0.45).fit(
                    tr_mkt[compact_resid_cols].values, tr_mkt["y_cont"].values
                )
                te["p_huber_resid"] = m_hub.predict_proba(te[compact_resid_cols].values, te["mkt_logit"].values)
            else:
                # For ML Wave 2: ultra-shrunk linear residual (l2=300)
                m_lin_hi = OffsetResidualLogistic(l2_lambda=300.0).fit(
                    tr_mkt[compact_resid_cols].values, tr_mkt["y_bin"].values, tr_mkt["mkt_logit"].values
                )
                te["p_huber_resid"] = m_lin_hi.predict_proba(te[compact_resid_cols].values, te["mkt_logit"].values)

            min_train_n = min(min_train_n, len(tr_mkt))
            max_train_cutoff = max(max_train_cutoff, str(tr_mkt["game_date"].max()))
            train_regimes_used.add(regime_lbl)
        else:
            # Insufficient prior priced games (e.g. first month of NCAAB 2024): market-neutral fallback
            te["p_resid_linear"] = te["p_mkt"].values
            te["p_resid_gbdt"] = te["p_mkt"].values
            te["p_situational_compact"] = te["p_mkt"].values
            te["p_huber_resid"] = te["p_mkt"].values
            train_regimes_used.add("WARMUP_INSUFFICIENT_PRIOR_ODDS")

        # Pure fundamental shrunk toward market at pre-defined grid weights (no lookahead!)
        z_mkt = te["mkt_logit"].values
        z_f = logit(_clip_p(te["p_fund"].values))
        for w_tag, w_val in (("w08", 0.08), ("w15", 0.15), ("w25", 0.25), ("w40", 0.40), ("w100", 1.00)):
            te[f"p_fund_shrink_{w_tag}"] = _clip_p(expit((1.0 - w_val) * z_mkt + w_val * z_f))

        out_chunks.append(te)

    if not out_chunks:
        return pd.DataFrame(), {"status": "NO_EVAL_BLOCKS"}
    res_df = pd.concat(out_chunks, ignore_index=True).sort_values(["game_date", "game_id_s"]).reset_index(drop=True)
    meta = {
        "status": "OK",
        "eval_year": eval_year,
        "n_eval_games": int(len(res_df)),
        "min_train_priced_games": int(min_train_n) if min_train_n < 999999 else 0,
        "max_train_cutoff": max_train_cutoff,
        "train_regimes": sorted(train_regimes_used),
        "n_resid_features": len(resid_cols),
        "n_compact_features": len(compact_resid_cols),
    }
    return res_df, meta


def simulate_strategy(
    pred_df: pd.DataFrame,
    *,
    p_col: str,
    market: str,
    min_ev: float,
    side_filter: str = "BOTH",
    odds_band: str = "ALL",
    max_ev_cap: Optional[float] = None,
    stake: float = STAKE_USD,
    compute_ci: bool = False,
) -> Dict[str, Any]:
    """Evaluate a concrete betting strategy rule on `pred_df` with exact settlement & slippage stress."""
    if len(pred_df) == 0 or p_col not in pred_df.columns:
        return {"n_plays": 0, "roi_base": None}

    p_pos_arr = _clip_p(pred_df[p_col].values)
    p_mkt_arr = _clip_p(pred_df["p_mkt"].values)
    odds_pos_arr = pred_df["odds_pos"].values.astype(float)
    odds_neg_arr = pred_df["odds_neg"].values.astype(float)
    margins = pred_df["actual_margin"].values.astype(float)
    totals = pred_df["actual_total"].values.astype(float)
    lines = pred_df["line_val"].values.astype(float)
    dates = pred_df["game_date"].astype(str).values
    months = pred_df["month"].astype(str).values
    pos_name = str(pred_df["side_pos_name"].iloc[0])
    neg_name = str(pred_df["side_neg_name"].iloc[0])

    lo_odds, hi_odds = ODDS_BANDS_ML.get(odds_band, (1.01, 999.0)) if market == "ML" else (1.01, 999.0)

    sel_dates, sel_months = [], []
    pnls_0, pnls_1, pnls_2 = [], [], []
    wins = losses = pushes = 0
    sel_y, sel_p_mod, sel_p_mkt, sel_evs = [], [], [], []

    for i in range(len(pred_df)):
        p_pos = float(p_pos_arr[i])
        p_neg = 1.0 - p_pos
        d_pos = float(odds_pos_arr[i])
        d_neg = float(odds_neg_arr[i])
        ev_pos = p_pos * d_pos - 1.0
        ev_neg = p_neg * d_neg - 1.0

        # Pick higher-EV side (at most 1 bet per game-market!)
        if ev_pos >= ev_neg:
            side, ev, dec, p_sel, pm_sel, is_pos = pos_name, ev_pos, d_pos, p_pos, float(p_mkt_arr[i]), True
        else:
            side, ev, dec, p_sel, pm_sel, is_pos = neg_name, ev_neg, d_neg, p_neg, 1.0 - float(p_mkt_arr[i]), False

        if ev < min_ev:
            continue
        if max_ev_cap is not None and ev > max_ev_cap:
            continue
        if not (lo_odds <= dec <= hi_odds):
            continue

        # Side filter check
        if side_filter != "BOTH":
            if side_filter == "HOME_ONLY" and side != "HOME":
                continue
            elif side_filter == "AWAY_ONLY" and side != "AWAY":
                continue
            elif side_filter == "OVER_ONLY" and side != "OVER":
                continue
            elif side_filter == "UNDER_ONLY" and side != "UNDER":
                continue
            elif side_filter == "FAV_ONLY":
                # Favorite = lower decimal odds (or negative spread for home / positive for away)
                is_fav = (d_pos < d_neg) if is_pos else (d_neg < d_pos)
                if market == "SPREAD":
                    is_fav = (lines[i] < 0) if is_pos else (lines[i] > 0)
                if not is_fav:
                    continue
            elif side_filter == "DOG_ONLY":
                is_dog = (d_pos > d_neg) if is_pos else (d_neg > d_pos)
                if market == "SPREAD":
                    is_dog = (lines[i] > 0) if is_pos else (lines[i] < 0)
                if not is_dog:
                    continue

        # Settle exact outcome
        if market == "ML":
            oc = settle_ml(margins[i], side)
        elif market == "SPREAD":
            oc = settle_spread(margins[i], lines[i], side)
        else:
            oc = settle_total(totals[i], lines[i], side)

        if oc == "WON":
            wins += 1
            sel_y.append(1.0)
            sel_p_mod.append(p_sel)
            sel_p_mkt.append(pm_sel)
        elif oc == "LOST":
            losses += 1
            sel_y.append(0.0)
            sel_p_mod.append(p_sel)
            sel_p_mkt.append(pm_sel)
        else:
            pushes += 1

        pnls_0.append(settle_bet_pnl(oc, dec, stake=stake, slip_prob=0.0))
        pnls_1.append(settle_bet_pnl(oc, dec, stake=stake, slip_prob=0.01))
        pnls_2.append(settle_bet_pnl(oc, dec, stake=stake, slip_prob=0.02))
        sel_dates.append(dates[i])
        sel_months.append(months[i])
        sel_evs.append(ev)

    n_plays = len(pnls_0)
    if n_plays == 0:
        return {"n_plays": 0, "wins": 0, "losses": 0, "pushes": 0, "roi_base": None}

    p0 = np.array(pnls_0, dtype=float)
    p1 = np.array(pnls_1, dtype=float)
    p2 = np.array(pnls_2, dtype=float)
    risked = float(n_plays * stake)
    roi_0 = float(p0.sum() / risked)
    roi_1 = float(p1.sum() / risked)
    roi_2 = float(p2.sum() / risked)
    se_roi = float(np.std(p0 / stake, ddof=1) / math.sqrt(n_plays)) if n_plays > 1 else 0.0
    dd_u = max_drawdown_units(p0, stake=stake)

    # Monthly & Half-year consistency
    mdf = pd.DataFrame({"m": sel_months, "d": sel_dates, "p0": p0})
    m_grp = mdf.groupby("m")["p0"].agg(["count", "sum"])
    pos_months = int((m_grp["sum"] > 0).sum())
    tot_months = int(len(m_grp))
    pos_months_frac = float(pos_months / tot_months) if tot_months > 0 else 0.0
    monthly_dict = {
        str(mo): {"n": int(r["count"]), "pnl_usd": round(float(r["sum"]), 2), "roi": round(float(r["sum"] / (r["count"] * stake)), 4)}
        for mo, r in m_grp.iterrows()
    }

    # Chronological two-half split of selected plays
    half = n_plays // 2
    h1_roi = float(p0[:half].sum() / (half * stake)) if half >= 5 else None
    h2_roi = float(p0[half:].sum() / ((n_plays - half) * stake)) if (n_plays - half) >= 5 else None

    # Predictive log-loss & Brier on selected non-push bets
    y_arr = np.array(sel_y, dtype=float)
    ll_mod_sel = binary_log_loss(y_arr, np.array(sel_p_mod)) if len(y_arr) else None
    ll_mkt_sel = binary_log_loss(y_arr, np.array(sel_p_mkt)) if len(y_arr) else None
    brier_mod_sel = brier_score(y_arr, np.array(sel_p_mod)) if len(y_arr) else None
    brier_mkt_sel = brier_score(y_arr, np.array(sel_p_mkt)) if len(y_arr) else None

    ci_lo, ci_hi = date_clustered_roi_ci(np.array(sel_dates), p0, stake=stake) if compute_ci else (None, None)

    return {
        "n_plays": int(n_plays),
        "wins": int(wins),
        "losses": int(losses),
        "pushes": int(pushes),
        "win_rate": round(float(wins / max(1, wins + losses)), 4),
        "risked_usd": round(risked, 2),
        "pnl_usd_base": round(float(p0.sum()), 2),
        "pnl_usd_slip1pct": round(float(p1.sum()), 2),
        "pnl_usd_slip2pct": round(float(p2.sum()), 2),
        "roi_base": round(roi_0, 5),
        "roi_slip1pct": round(roi_1, 5),
        "roi_slip2pct": round(roi_2, 5),
        "se_roi": round(se_roi, 5),
        "roi_ci95_low": round(ci_lo, 5) if ci_lo is not None else None,
        "roi_ci95_high": round(ci_hi, 5) if ci_hi is not None else None,
        "max_drawdown_u": round(dd_u, 2),
        "max_drawdown_usd": round(dd_u * stake, 2),
        "h1_roi": round(h1_roi, 5) if h1_roi is not None else None,
        "h2_roi": round(h2_roi, 5) if h2_roi is not None else None,
        "pos_months": pos_months,
        "tot_months": tot_months,
        "pos_months_frac": round(pos_months_frac, 4),
        "monthly": monthly_dict,
        "mean_est_ev": round(float(np.mean(sel_evs)), 5),
        "ll_model_selected": round(ll_mod_sel, 5) if ll_mod_sel is not None else None,
        "ll_mkt_selected": round(ll_mkt_sel, 5) if ll_mkt_sel is not None else None,
        "delta_ll_selected": round(ll_mod_sel - ll_mkt_sel, 5) if (ll_mod_sel is not None and ll_mkt_sel is not None) else None,
        "brier_model_selected": round(brier_mod_sel, 5) if brier_mod_sel is not None else None,
        "brier_mkt_selected": round(brier_mkt_sel, 5) if brier_mkt_sel is not None else None,
    }


def _passes_2024_gate(stats: Dict[str, Any], sport: str) -> Tuple[bool, str]:
    min_n = MIN_PLAYS_2024.get(sport, 30)
    if stats.get("n_plays", 0) < min_n:
        return False, f"N<{min_n}"
    if (stats.get("roi_base") or -9.0) < 0.025:
        return False, "ROI_BASE<+2.5%"
    if (stats.get("roi_slip1pct") or -9.0) <= 0.0:
        return False, "ROI_SLIP1PCT<=0"
    h1, h2 = stats.get("h1_roi"), stats.get("h2_roi")
    if h1 is not None and h2 is not None:
        if h1 <= 0.0 or h2 <= 0.0:
            return False, "HALF_YEAR_UNSTABLE"
    if (stats.get("pos_months_frac") or 0.0) < 0.55:
        return False, "MONTHLY_CONSISTENCY<55%"
    dll = stats.get("delta_ll_selected")
    if dll is None or dll > 0.0:
        return False, "WORSE_LL_THAN_MKT_ON_SELECTED"
    if (stats.get("max_drawdown_u") or 999.0) > 15.0:
        return False, "DRAWDOWN>15U"
    return True, "PASSED_2024_GATE"


def _select_best_strategy_on_2024(
    dev_df: pd.DataFrame,
    sport: str,
    market: str,
    wave: int,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Sweep strategy rules strictly on 2024 Dev; return best passing candidate + top attempts."""
    if wave == 1:
        p_cols = [
            ("V5_RESID_LINEAR", "p_resid_linear"),
            ("V5_RESID_GBDT", "p_resid_gbdt"),
            ("V5_FUND_SHRINK_08", "p_fund_shrink_w08"),
            ("V5_FUND_SHRINK_15", "p_fund_shrink_w15"),
            ("V5_FUND_SHRINK_25", "p_fund_shrink_w25"),
            ("V5_FUND_SHRINK_40", "p_fund_shrink_w40"),
            ("V5_FUND_RAW_100", "p_fund_shrink_w100"),
        ]
        max_caps = [None]
    else:
        # Wave 2 rebuild: compact low-variance situational + Huber residual + outlier edge cap!
        p_cols = [
            ("V51_SITUATIONAL_COMPACT", "p_situational_compact"),
            ("V51_HUBER_RESID", "p_huber_resid"),
            ("V51_RESID_LINEAR_CAPPED", "p_resid_linear"),
            ("V51_FUND_SHRINK_15_CAPPED", "p_fund_shrink_w15"),
        ]
        max_caps = [0.12, None]

    side_filters = (
        ["BOTH", "HOME_ONLY", "AWAY_ONLY", "FAV_ONLY", "DOG_ONLY"]
        if market in ("ML", "SPREAD")
        else ["BOTH", "OVER_ONLY", "UNDER_ONLY"]
    )
    odds_bands = list(ODDS_BANDS_ML.keys()) if market == "ML" else ["ALL"]
    min_evs = [0.01, 0.02, 0.03, 0.05, 0.07]

    passing: List[Dict[str, Any]] = []
    all_tested: List[Dict[str, Any]] = []

    for fam_name, p_col in p_cols:
        if p_col not in dev_df.columns:
            continue
        # Whole-market predictive accuracy of this model family on 2024
        y_all = dev_df["y_bin"].values
        ll_mod_all = binary_log_loss(y_all, dev_df[p_col].values)
        ll_mkt_all = binary_log_loss(y_all, dev_df["p_mkt"].values)
        brier_mod_all = brier_score(y_all, dev_df[p_col].values)
        brier_mkt_all = brier_score(y_all, dev_df["p_mkt"].values)

        for min_ev in min_evs:
            for sf in side_filters:
                for ob in odds_bands:
                    for cap in max_caps:
                        st = simulate_strategy(
                            dev_df, p_col=p_col, market=market,
                            min_ev=min_ev, side_filter=sf, odds_band=ob, max_ev_cap=cap,
                            compute_ci=False,
                        )
                        if st["n_plays"] < MIN_PLAYS_2024.get(sport, 30):
                            continue
                        passed, reason = _passes_2024_gate(st, sport)
                        # Conservative score: slippage-adjusted ROI penalized by 0.5*SE
                        score = float((st["roi_slip1pct"] or -1.0) - 0.5 * (st["se_roi"] or 0.1))
                        cand = {
                            "wave": wave,
                            "model_family": fam_name,
                            "p_col": p_col,
                            "min_ev": min_ev,
                            "side_filter": sf,
                            "odds_band": ob,
                            "max_ev_cap": cap,
                            "dev_2024_passed": passed,
                            "dev_2024_reason": reason,
                            "dev_2024_rank_score": round(score, 5),
                            "dev_2024_all_ll_model": round(ll_mod_all, 5) if np.isfinite(ll_mod_all) else None,
                            "dev_2024_all_ll_mkt": round(ll_mkt_all, 5) if np.isfinite(ll_mkt_all) else None,
                            "dev_2024_all_delta_ll": round(ll_mod_all - ll_mkt_all, 5) if (np.isfinite(ll_mod_all) and np.isfinite(ll_mkt_all)) else None,
                            "dev_2024_all_brier_model": round(brier_mod_all, 5) if np.isfinite(brier_mod_all) else None,
                            "dev_2024_all_brier_mkt": round(brier_mkt_all, 5) if np.isfinite(brier_mkt_all) else None,
                            "dev_2024_stats": st,
                        }
                        all_tested.append(cand)
                        if passed:
                            passing.append(cand)

    all_tested.sort(key=lambda c: c["dev_2024_rank_score"], reverse=True)
    passing.sort(key=lambda c: c["dev_2024_rank_score"], reverse=True)

    best = None
    if passing:
        best = passing[0]
        # Compute full date-clustered 95% CI on winning 2024 candidate
        best["dev_2024_stats"] = simulate_strategy(
            dev_df, p_col=best["p_col"], market=market,
            min_ev=best["min_ev"], side_filter=best["side_filter"],
            odds_band=best["odds_band"], max_ev_cap=best["max_ev_cap"],
            compute_ci=True,
        )
    return best, all_tested[:5]


def _classify_2025_survival(sport: str, s25: Dict[str, Any]) -> Tuple[str, str]:
    min_n = max(MIN_PLAYS_2025.get(sport, 25), 15 if sport in ("NFL", "NCAAF") else 25)
    n = s25.get("n_plays", 0)
    if n < min_n:
        return "FAILED_2025_REPLAY", f"LOW_SAMPLE_2025(N={n}<{min_n}) -> ABSTAIN"
    r0 = s25.get("roi_base")
    r1 = s25.get("roi_slip1pct")
    dll = s25.get("delta_ll_selected")
    pmf = s25.get("pos_months_frac", 0.0)
    dd_u = s25.get("max_drawdown_u", 999.0)
    if r0 is None or r0 <= 0.0:
        return "FAILED_2025_REPLAY", f"NEGATIVE_2025_ROI({r0}) -> ABSTAIN"
    if r1 is None or r1 < -0.005:
        return "FAILED_2025_REPLAY", f"FAILS_1PCT_SLIPPAGE_2025({r1}) -> ABSTAIN"
    if dll is not None and dll > 0.002:
        return "FAILED_2025_REPLAY", f"WORSE_2025_LL_THAN_MKT({dll}) -> ABSTAIN"
    if pmf < 0.50:
        return "FAILED_2025_REPLAY", f"UNSTABLE_2025_MONTHS({pmf}) -> ABSTAIN"
    if dd_u > 20.0:
        return "PROVISIONAL_CANDIDATE", f"HIGH_VARIANCE_DRAWDOWN_2025({dd_u:.1f}u>20u; MONITOR_PROSPECTIVELY)"
    if r1 > 0.0 and (s25.get("roi_ci95_low") or -1.0) > 0.0:
        return "STRONG_PROSPECTIVE_CANDIDATE", "PASSED_2024_AND_2025_CI_POSITIVE (DEV_EVIDENCE_ONLY; FREEZE_FOR_UNSEEN_PROSPECTIVE)"
    if r1 > 0.0:
        return "PROSPECTIVE_CANDIDATE", "PASSED_2024_AND_2025_AFTER_1PCT_SLIP (DEV_EVIDENCE_ONLY; FREEZE_FOR_UNSEEN_PROSPECTIVE)"
    return "PROVISIONAL_CANDIDATE", "POSITIVE_2025_BASE_BORDERLINE_SLIP (MONITOR_PROSPECTIVELY)"


def _reprice_dlab(df, odds_df, mkt_df, features, market, window, dw, selected):
    """Descriptive transfer of one fixed rule. Never used for strategy selection."""
    dmkt = _prepare_market_table(df, odds_df, dw, market)
    result = dict(status="NO_MARKET_QUOTES", n_market_quotes=len(dmkt), n_matched_games=0,
                  training_window=window, evaluation_window=dw,
                  validated_for_profitability=False, evidence="DATE_ONLY_FEATURES")
    if dmkt.empty:
        return result
    # Daily features can contain the previous day's final scores. A decision on
    # that earlier date (e.g. T-24h) needs a separately rebuilt as-of snapshot.
    decision_day = pd.to_datetime(dmkt.decision_timestamp_utc, utc=True).dt.tz_convert(
        "America/New_York").dt.strftime("%Y-%m-%d")
    safe = decision_day.eq(dmkt.game_date.astype(str).str[:10])
    result["earlier_day_exclusions"] = int((~safe).sum())
    if not safe.any():
        return dict(result, status="NEEDS_EARLIER_FEATURE_SNAPSHOT")
    d_eval, meta = _generate_model_predictions_for_period(
        df, mkt_df, *features, market, window, eval_year=2025, evaluation_frame=dmkt.loc[safe]
    )
    if d_eval.empty:
        return dict(result, status=meta["status"])
    stats = simulate_strategy(
        d_eval, p_col=selected["p_col"], market=market, min_ev=selected["min_ev"],
        side_filter=selected["side_filter"], odds_band=selected["odds_band"],
        max_ev_cap=selected["max_ev_cap"], compute_ci=True,
    )
    result.update(status="DESCRIPTIVE_ONLY", n_matched_games=len(d_eval),
                  quote_provenance_counts=d_eval.quote_timing_provenance.value_counts().to_dict(),
                  training=meta)
    result.update({key: stats.get(key) for key in (
        "n_plays", "pnl_usd_base", "roi_base", "roi_slip1pct", "roi_ci95_low", "roi_ci95_high")})
    return result


def run_sport_v5_strategy_lab(sport: str, *, out_root=None) -> Dict[str, Any]:
    t0 = time.time()
    sp = sport.upper()
    print(f"\n[{sp}] Building V5 strictly causal dataset (<= 2025-12-31)...", flush=True)
    tracker = DatasetAccessTracker(
        allowed_data_classes=("RAW_EVENT", "RAW_BOX_STATS", "ROSTER_AVAILABILITY", "SCHEDULE_VENUE", "EXTERNAL_RATING_PIT")
    )
    bundle = build_v5_sport_dataset(sp, tracker)
    df = bundle["df"]
    fund_feats = bundle["fundamental_features"]
    ineff_feats = bundle["inefficiency_features"]
    compact_feats = bundle["compact_situational_features"]
    acc_sum = tracker.summary()

    odds_df = load_multiyear_odds(sp, df)
    avail_windows = sorted(odds_df["price_regime"].unique().tolist()) if len(odds_df) else []
    print(f"[{sp}] Games<=2025: {len(df)} | Odds rows: {len(odds_df)} | Windows: {avail_windows}", flush=True)

    primary_windows = [w for w in ("SPORTSBOOK_OPEN_SIM", "SPORTSBOOK_CLOSE_SIM") if w in avail_windows]
    dlab_windows = [w for w in avail_windows if is_dlab(w)]
    audit = odds_df.attrs["dlab_audit"]
    print(f"[{sp}] Discovery Lab audit {json.dumps(audit, sort_keys=True)}", flush=True)

    strategy_cells: List[Dict[str, Any]] = []
    diagnostic_grid_2025: List[Dict[str, Any]] = []
    frozen_candidates: List[Dict[str, Any]] = []

    for window in primary_windows:
        for market in MARKETS_ALL:
            mkt_df = _prepare_market_table(df, odds_df, window, market)
            if len(mkt_df) == 0:
                continue

            # 1. Generate strictly causal 2024 Dev predictions (<= 2023 train where available)
            dev_df, dev_meta = _generate_model_predictions_for_period(
                df, mkt_df, fund_feats, ineff_feats, compact_feats, market, window, eval_year=2024
            )
            # 2. Generate strictly causal 2025 Replay predictions (chronological expanding <= t-1)
            rep_df, rep_meta = _generate_model_predictions_for_period(
                df, mkt_df, fund_feats, ineff_feats, compact_feats, market, window, eval_year=2025
            )
            if len(dev_df) == 0 or len(rep_df) == 0:
                continue

            prov = str(dev_df["quote_timing_provenance"].iloc[0])

            # 3. Wave 1 (V5.0) Strategy Optimization strictly on 2024 Dev
            best_w1, top_w1 = _select_best_strategy_on_2024(dev_df, sp, market, wave=1)
            selected = best_w1
            wave_used = 1
            rebuild_triggered = False
            top_w2: List[Dict[str, Any]] = []

            # 4. Wave 2 (V5.1) Rebuild ONLY if Wave 1 failed 2024 gate (using <=2023 / 2024 ONLY!)
            if selected is None:
                rebuild_triggered = True
                best_w2, top_w2 = _select_best_strategy_on_2024(dev_df, sp, market, wave=2)
                if best_w2 is not None:
                    selected = best_w2
                    wave_used = 2

            # 5. Evaluate on Frozen 2025 Replay (or record ABSTAIN / 0 plays!)
            # Compute whole-market 2025 predictive accuracy for reference
            y25_all = rep_df["y_bin"].values
            mkt25_ll = binary_log_loss(y25_all, rep_df["p_mkt"].values)
            mkt25_brier = brier_score(y25_all, rep_df["p_mkt"].values)

            if selected is None:
                best_failed_24 = (top_w2[0] if top_w2 else (top_w1[0] if top_w1 else None))
                cell = {
                    "sport": sp,
                    "window": window,
                    "quote_timing_provenance": prov,
                    "market": market,
                    "status": "ABSTAIN_2024_NO_EDGE",
                    "status_reason": "Zero strategies passed pre-registered 2024 Dev Gate after Wave-1 & Wave-2 rebuilds -> 0 plays",
                    "rebuild_triggered": rebuild_triggered,
                    "wave_selected": None,
                    "dev_meta": dev_meta,
                    "replay_meta": rep_meta,
                    "frozen_rule": None,
                    "dev_2024_stats": None,
                    "replay_2025_stats": {"n_plays": 0, "pnl_usd_base": 0.0, "roi_base": 0.0},
                    "replay_2025_mkt_ll": round(mkt25_ll, 5) if np.isfinite(mkt25_ll) else None,
                    "best_rejected_2024": {
                        "model_family": best_failed_24["model_family"],
                        "min_ev": best_failed_24["min_ev"],
                        "side_filter": best_failed_24["side_filter"],
                        "odds_band": best_failed_24["odds_band"],
                        "reason": best_failed_24["dev_2024_reason"],
                        "dev_2024_n": best_failed_24["dev_2024_stats"]["n_plays"],
                        "dev_2024_roi_base": best_failed_24["dev_2024_stats"]["roi_base"],
                        "dev_2024_roi_slip1pct": best_failed_24["dev_2024_stats"]["roi_slip1pct"],
                    } if best_failed_24 else None,
                    "dlab_2025_windows": {},
                    "dlab_evaluation_status": "ABSTAIN_NO_FROZEN_RULE",
                }
            else:
                p_col = selected["p_col"]
                s25 = simulate_strategy(
                    rep_df, p_col=p_col, market=market,
                    min_ev=selected["min_ev"], side_filter=selected["side_filter"],
                    odds_band=selected["odds_band"], max_ev_cap=selected["max_ev_cap"],
                    compute_ci=True,
                )
                mod25_ll = binary_log_loss(y25_all, rep_df[p_col].values)
                mod25_brier = brier_score(y25_all, rep_df[p_col].values)
                surv_status, surv_reason = _classify_2025_survival(sp, s25)

                rule_spec = {
                    "sport": sp,
                    "window": window,
                    "market": market,
                    "wave": wave_used,
                    "model_family": selected["model_family"],
                    "p_col": p_col,
                    "min_ev": selected["min_ev"],
                    "side_filter": selected["side_filter"],
                    "odds_band": selected["odds_band"],
                    "max_ev_cap": selected["max_ev_cap"],
                    "uses_opening_odds_input": False,
                }
                spec_hash = hashlib.sha256(json.dumps(rule_spec, sort_keys=True).encode()).hexdigest()[:16]

                dlab_evals = {
                    dw: _reprice_dlab(df, odds_df, mkt_df, (fund_feats, ineff_feats, compact_feats),
                                      market, window, dw, selected)
                    for dw in dlab_windows
                }

                cell = {
                    "sport": sp,
                    "window": window,
                    "quote_timing_provenance": prov,
                    "market": market,
                    "status": surv_status,
                    "status_reason": surv_reason,
                    "rebuild_triggered": rebuild_triggered,
                    "wave_selected": wave_used,
                    "spec_hash": spec_hash,
                    "dev_meta": dev_meta,
                    "replay_meta": rep_meta,
                    "frozen_rule": rule_spec,
                    "dev_2024_all_delta_ll": selected["dev_2024_all_delta_ll"],
                    "dev_2024_stats": selected["dev_2024_stats"],
                    "replay_2025_all_ll_model": round(mod25_ll, 5) if np.isfinite(mod25_ll) else None,
                    "replay_2025_all_ll_mkt": round(mkt25_ll, 5) if np.isfinite(mkt25_ll) else None,
                    "replay_2025_all_delta_ll": round(mod25_ll - mkt25_ll, 5) if (np.isfinite(mod25_ll) and np.isfinite(mkt25_ll)) else None,
                    "replay_2025_all_brier_model": round(mod25_brier, 5) if np.isfinite(mod25_brier) else None,
                    "replay_2025_all_brier_mkt": round(mkt25_brier, 5) if np.isfinite(mkt25_brier) else None,
                    "replay_2025_stats": s25,
                    "dlab_2025_windows": dlab_evals,
                    "dlab_evaluation_status": audit["blocker"] or "SEE_WINDOW_RESULTS",
                }
                if surv_status in ("STRONG_PROSPECTIVE_CANDIDATE", "PROSPECTIVE_CANDIDATE", "PROVISIONAL_CANDIDATE"):
                    frozen_candidates.append({
                        "spec_hash": spec_hash,
                        "status": surv_status,
                        "quote_timing_provenance": prov,
                        "evidence_classification": "HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY",
                        "rule": rule_spec,
                        "dev_2024": {
                            "n_plays": selected["dev_2024_stats"]["n_plays"],
                            "pnl_usd_base": selected["dev_2024_stats"]["pnl_usd_base"],
                            "roi_base": selected["dev_2024_stats"]["roi_base"],
                            "roi_slip1pct": selected["dev_2024_stats"]["roi_slip1pct"],
                            "roi_ci95": [selected["dev_2024_stats"]["roi_ci95_low"], selected["dev_2024_stats"]["roi_ci95_high"]],
                        },
                        "replay_2025": {
                            "n_plays": s25["n_plays"],
                            "pnl_usd_base": s25["pnl_usd_base"],
                            "roi_base": s25["roi_base"],
                            "roi_slip1pct": s25["roi_slip1pct"],
                            "roi_slip2pct": s25["roi_slip2pct"],
                            "roi_ci95": [s25["roi_ci95_low"], s25["roi_ci95_high"]],
                            "max_drawdown_u": s25["max_drawdown_u"],
                            "pos_months_frac": s25["pos_months_frac"],
                            "delta_ll_selected": s25["delta_ll_selected"],
                        },
                    })

            strategy_cells.append(cell)
            s25_r = cell["replay_2025_stats"]
            print(
                f"  [{sp} | {window:20s} | {market:6s}] -> {cell['status']:28s} | "
                f"2025 N={s25_r.get('n_plays',0):4d} PnL=${s25_r.get('pnl_usd_base',0):+8.1f} "
                f"ROI={((s25_r.get('roi_base') or 0)*100):+6.2f}% "
                f"(slip1%={((s25_r.get('roi_slip1pct') or 0)*100):+6.2f}%)",
                flush=True,
            )

            # 6. Full 2025 Diagnostic Threshold Grid (1%, 2%, 3%, 5%, 10% across core V5 families)
            for fam_lbl, pc in (
                ("V5_RESID_LINEAR", "p_resid_linear"),
                ("V5_RESID_GBDT", "p_resid_gbdt"),
                ("V5_FUND_SHRINK_15", "p_fund_shrink_w15"),
                ("V51_SITUATIONAL_COMPACT", "p_situational_compact"),
            ):
                for thr in (0.01, 0.02, 0.03, 0.05, 0.10):
                    dg = simulate_strategy(rep_df, p_col=pc, market=market, min_ev=thr, compute_ci=False)
                    diagnostic_grid_2025.append({
                        "sport": sp, "window": window, "quote_timing_provenance": prov,
                        "market": market, "model_family": fam_lbl, "min_ev": thr,
                        "n_plays": dg["n_plays"], "wins": dg.get("wins", 0),
                        "losses": dg.get("losses", 0), "pushes": dg.get("pushes", 0),
                        "pnl_usd_base": dg.get("pnl_usd_base", 0.0),
                        "roi_base": dg.get("roi_base"),
                        "roi_slip1pct": dg.get("roi_slip1pct"),
                        "roi_slip2pct": dg.get("roi_slip2pct"),
                        "max_drawdown_u": dg.get("max_drawdown_u"),
                        "delta_ll_selected": dg.get("delta_ll_selected"),
                    })

    diagnostics = [item for cell in strategy_cells for item in cell["dlab_2025_windows"].values()]
    audit["scored_rule_windows"] = sum(d["status"] == "DESCRIPTIVE_ONLY" for d in diagnostics)
    audit["evaluation_status"] = (
        audit["blocker"] or
        ("NO_PRIMARY_TRAINING_WINDOWS" if not primary_windows else
         "NO_EVALUABLE_CELLS" if not strategy_cells else
         "ABSTAIN_NO_FROZEN_RULE" if not diagnostics else
         "NO_SCORABLE_WINDOWS" if not audit["scored_rule_windows"] else "DESCRIPTIVE_ONLY")
    )
    elapsed = round(time.time() - t0, 1)
    result = {
        "schema_version": "antigravity_v5_strategy_lab_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "agent": "antigravity",
        "execution_os_user": os.environ.get("USER"),
        "sport": sp,
        "evidence_classification": "HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY",
        "elapsed_sec": elapsed,
        "n_games_through_2025": int(len(df)),
        "dropped_unverified_features": bundle["dropped_unverified_features"],
        "n_fundamental_features": len(fund_feats),
        "n_inefficiency_features": len(ineff_feats),
        "n_compact_features": len(compact_feats),
        "dataset_access": acc_sum,
        "available_windows": avail_windows,
        "dlab_audit": audit,
        "strategy_cells": strategy_cells,
        "frozen_candidates": frozen_candidates,
        "diagnostic_grid_2025": diagnostic_grid_2025,
    }
    if out_root is None:
        out_root = OUT_ROOT / "dlab_replay"
    out_root = pathlib.Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    out_p = out_root / f"v5_strategy_lab_{sp.lower()}.json"
    with out_p.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(f"[{sp}] DONE in {elapsed}s -> {out_p} | frozen_candidates={len(frozen_candidates)}", flush=True)
    return result


def main() -> None:
    sports = [s.upper() for s in sys.argv[1:]] if len(sys.argv) > 1 else SPORTS_ALL
    if not set(sports).issubset(SPORTS_ALL) or len(set(sports)) != len(sports):
        raise ValueError("specify unique supported sports")
    out_root = pathlib.Path(os.environ.get("QUANT_V5_REPLAY_OUT", OUT_ROOT / "dlab_replay"))
    out_root.mkdir(mode=0o700, parents=True, exist_ok=False)
    all_res = {}
    all_frozen = []
    for sp in sports:
        r = run_sport_v5_strategy_lab(sp, out_root=out_root)
        all_res[sp] = {
            "dlab_audit": r["dlab_audit"],
            "n_games_through_2025": r["n_games_through_2025"],
            "n_cells": len(r["strategy_cells"]),
            "n_frozen_candidates": len(r["frozen_candidates"]),
            "n_abstain_2024": sum(1 for c in r["strategy_cells"] if c["status"] == "ABSTAIN_2024_NO_EDGE"),
            "n_failed_2025": sum(1 for c in r["strategy_cells"] if c["status"] == "FAILED_2025_REPLAY"),
        }
        all_frozen.extend(r["frozen_candidates"])

    combined = {
        "schema_version": "antigravity_v5_strategy_lab_summary_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "agent": "antigravity",
        "evidence_classification": "HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY",
        "by_sport": all_res,
        "frozen_candidates": all_frozen,
    }
    with (out_root / "v5_strategy_lab_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(combined, stream, indent=2)
    print("\n=== V5 STRATEGY LAB SUMMARY ===")
    print(json.dumps(combined["by_sport"], indent=2))
    print(f"Total frozen prospective candidates: {len(all_frozen)}")
    if any(row["dlab_audit"]["evaluation_status"] not in ("DESCRIPTIVE_ONLY", "ABSTAIN_NO_FROZEN_RULE")
           for row in all_res.values()):
        raise SystemExit("Discovery Lab incomplete. See per-sport dlab_audit in the new summary.")


if __name__ == "__main__":
    main()
