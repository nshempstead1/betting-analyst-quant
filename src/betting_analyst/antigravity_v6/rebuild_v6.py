"""Antigravity V6 — Independent 5-Sport 2025–2026 Rebuild, Ablation & Dual Chronological Evaluator.

Runs strictly as isolated OS user `antigravity-research` (`POLYMARKET_LIVE_TRADING=0`).
NEVER reads protected holdout (`>= 2026-12-22`), `prospective_holdout/`, `sportsdataio_trial/`,
or any Claude/Codex code or outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from betting_analyst.antigravity_v6.features_v6 import (
    EXTRACTION_CUTOFF_BEFORE_DATE,
    build_v6_sport_bundle,
)
from betting_analyst.antigravity_v6.odds_2020_2026 import (
    MAX_ORDINARY_DATE,
    american_to_decimal,
    attach_historical_odds_2020_2026,
    expected_value_per_unit,
    settle_bet_pnl,
    settle_ml,
    settle_spread,
    settle_total,
)
from betting_analyst.utilization_receipts import DatasetAccessTracker

MODEL_VERSION = "antigravity_v6.0"
SPORTS_ALL = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")
MIN_TRAIN_ROWS = 120
DEFAULT_SIGMA_MARGIN = {"NFL": 13.5, "NBA": 12.0, "NHL": 2.35, "NCAAB": 11.0, "NCAAF": 15.5}
DEFAULT_SIGMA_TOTAL = {"NFL": 13.0, "NBA": 18.5, "NHL": 2.40, "NCAAB": 15.5, "NCAAF": 16.5}


def _clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    pc = _clip_prob(p)
    yv = np.asarray(y, dtype=float)
    return float(-np.mean(yv * np.log(pc) + (1.0 - yv) * np.log(1.0 - pc)))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    yv = np.asarray(y, dtype=float)
    pv = _clip_prob(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yv)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (pv >= lo) & (pv <= hi if i == n_bins - 1 else pv < hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(yv[m])) - float(np.mean(pv[m])))
    return float(ece)


def _date_clustered_roi_ci(
    dates: Sequence[str],
    pnls_100: Sequence[float],
    *,
    n_boot: int = 400,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float]]:
    if len(pnls_100) < 5:
        return None, None
    by_day: Dict[str, List[float]] = {}
    for d, v in zip(dates, pnls_100):
        by_day.setdefault(str(d)[:10], []).append(float(v))
    day_sums = np.array([sum(vs) for vs in by_day.values()], dtype=float)
    day_cnts = np.array([len(vs) for vs in by_day.values()], dtype=float)
    if len(day_sums) < 3:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(day_sums), size=(n_boot, len(day_sums)))
    tot_pnl = day_sums[idx].sum(axis=1)
    tot_risk = day_cnts[idx].sum(axis=1) * 100.0
    rois = np.where(tot_risk > 0, (tot_pnl / tot_risk) * 100.0, 0.0)
    lo, hi = np.percentile(rois, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def _prepare_matrix(
    df_train: pd.DataFrame,
    df_eval: pd.DataFrame,
    cols: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputation & standardization STRICTLY on `df_train`, then transform both."""
    valid_cols = [c for c in cols if c in df_train.columns]
    Xtr = df_train[valid_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    Xev = df_eval[valid_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xev = np.where(np.isfinite(Xev), Xev, med)
    scaler = StandardScaler()
    Xtr_s = np.clip(scaler.fit_transform(Xtr), -6.0, 6.0)
    Xev_s = np.clip(scaler.transform(Xev), -6.0, 6.0)
    return Xtr_s, Xev_s, med


class V6StackedEnsemble:
    """Independent Antigravity V6 stacked linear + nonlinear HistGBR ensemble."""

    def __init__(self, sport: str, *, seed: int = 42) -> None:
        self.sport = sport.upper()
        self.seed = seed
        self.sigma_margin = DEFAULT_SIGMA_MARGIN.get(self.sport, 12.0)
        self.sigma_total = DEFAULT_SIGMA_TOTAL.get(self.sport, 15.0)
        self._cols: List[str] = []
        self._med: Optional[np.ndarray] = None
        self._scaler: Optional[StandardScaler] = None
        self._clf_lr: Optional[LogisticRegression] = None
        self._clf_gb: Optional[HistGradientBoostingClassifier] = None
        self._reg_m_lr: Optional[Ridge] = None
        self._reg_m_gb: Optional[HistGradientBoostingRegressor] = None
        self._reg_t_lr: Optional[Ridge] = None
        self._reg_t_gb: Optional[HistGradientBoostingRegressor] = None
        self._w_gb = 0.35

    def fit(self, df_train: pd.DataFrame, cols: Sequence[str]) -> "V6StackedEnsemble":
        self._cols = [c for c in cols if c in df_train.columns]
        X_raw = df_train[self._cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        med = np.nanmedian(X_raw, axis=0)
        self._med = np.where(np.isfinite(med), med, 0.0)
        X = np.where(np.isfinite(X_raw), X_raw, self._med)
        self._scaler = StandardScaler()
        Xs = np.clip(self._scaler.fit_transform(X), -6.0, 6.0)

        y_win = pd.to_numeric(df_train["home_win"], errors="coerce").fillna(0).astype(int).to_numpy()
        y_m = pd.to_numeric(df_train["margin"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        y_t = pd.to_numeric(df_train["total"], errors="coerce").fillna(np.nanmedian(df_train["total"])).to_numpy(dtype=float)

        # Time-decay sample weights (mild exponential recency weighting strictly within training history)
        n = len(df_train)
        w = np.exp(np.linspace(-0.75, 0.0, n))

        # 1. Moneyline classifiers
        self._clf_lr = LogisticRegression(C=0.25, max_iter=400, solver="lbfgs")
        self._clf_lr.fit(Xs, y_win, sample_weight=w)
        self._clf_gb = HistGradientBoostingClassifier(
            max_iter=65, max_depth=3, learning_rate=0.05, min_samples_leaf=40,
            l2_regularization=4.0, random_state=self.seed,
        )
        self._clf_gb.fit(Xs, y_win, sample_weight=w)

        # 2. Margin regressors
        self._reg_m_lr = Ridge(alpha=50.0)
        self._reg_m_lr.fit(Xs, y_m, sample_weight=w)
        self._reg_m_gb = HistGradientBoostingRegressor(
            max_iter=65, max_depth=3, learning_rate=0.05, min_samples_leaf=40,
            l2_regularization=4.0, random_state=self.seed,
        )
        self._reg_m_gb.fit(Xs, y_m, sample_weight=w)

        # 3. Total regressors
        self._reg_t_lr = Ridge(alpha=50.0)
        self._reg_t_lr.fit(Xs, y_t, sample_weight=w)
        self._reg_t_gb = HistGradientBoostingRegressor(
            max_iter=60, max_depth=3, learning_rate=0.05, min_samples_leaf=40,
            l2_regularization=4.0, random_state=self.seed,
        )
        self._reg_t_gb.fit(Xs, y_t, sample_weight=w)

        # Estimate residual std on last 25% of training history (causal within train only)
        tail = max(50, int(0.25 * n))
        pm = (1.0 - self._w_gb) * self._reg_m_lr.predict(Xs[-tail:]) + self._w_gb * self._reg_m_gb.predict(Xs[-tail:])
        pt = (1.0 - self._w_gb) * self._reg_t_lr.predict(Xs[-tail:]) + self._w_gb * self._reg_t_gb.predict(Xs[-tail:])
        sm = float(np.std(y_m[-tail:] - pm))
        st = float(np.std(y_t[-tail:] - pt))
        if np.isfinite(sm) and sm > 0.5:
            self.sigma_margin = sm
        if np.isfinite(st) and st > 0.5:
            self.sigma_total = st
        return self

    def predict(self, df_eval: pd.DataFrame) -> Dict[str, np.ndarray]:
        assert self._med is not None and self._scaler is not None
        assert self._clf_lr is not None and self._clf_gb is not None
        assert self._reg_m_lr is not None and self._reg_m_gb is not None
        assert self._reg_t_lr is not None and self._reg_t_gb is not None
        X_raw = df_eval[self._cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        X = np.where(np.isfinite(X_raw), X_raw, self._med)
        Xs = np.clip(self._scaler.transform(X), -6.0, 6.0)

        p_lr = self._clf_lr.predict_proba(Xs)[:, 1]
        p_gb = self._clf_gb.predict_proba(Xs)[:, 1]
        p_win = _clip_prob((1.0 - self._w_gb) * p_lr + self._w_gb * p_gb)

        m_pred = (1.0 - self._w_gb) * self._reg_m_lr.predict(Xs) + self._w_gb * self._reg_m_gb.predict(Xs)
        t_pred = (1.0 - self._w_gb) * self._reg_t_lr.predict(Xs) + self._w_gb * self._reg_t_gb.predict(Xs)
        return {
            "p_home": p_win,
            "pred_margin": m_pred,
            "pred_total": t_pred,
            "sigma_margin": np.full(len(df_eval), self.sigma_margin, dtype=float),
            "sigma_total": np.full(len(df_eval), self.sigma_total, dtype=float),
        }


def _fit_predict_market_residual(
    df_train: pd.DataFrame,
    p_fund_train: np.ndarray,
    df_eval: pd.DataFrame,
    p_fund_eval: np.ndarray,
    mkt_col: str,
) -> np.ndarray:
    """Fit a strictly causal market-residual logistic adjuster on training games with market odds.

    Uses ONLY pregame market probability `mkt_col` + fundamental divergence + structural features
    (`|p_mkt - 0.5|`, `v6_fatigue_asym`, `v6_early_decay`). Never sees future market odds.
    """
    m_tr = pd.to_numeric(df_train[mkt_col], errors="coerce").to_numpy(dtype=float)
    m_ev = pd.to_numeric(df_eval[mkt_col], errors="coerce").to_numpy(dtype=float)
    ok_tr = np.isfinite(m_tr) & (m_tr > 0.01) & (m_tr < 0.99)
    if int(ok_tr.sum()) < 80:
        out = np.where(
            np.isfinite(m_ev) & (m_ev > 0.01) & (m_ev < 0.99),
            expit(0.85 * logit(_clip_prob(np.where(np.isfinite(m_ev), m_ev, 0.5))) + 0.15 * logit(_clip_prob(p_fund_eval))),
            p_fund_eval,
        )
        return _clip_prob(out)

    def _build_res_x(df_sub: pd.DataFrame, p_f: np.ndarray, p_m: np.ndarray) -> np.ndarray:
        pm = _clip_prob(p_m)
        pf = _clip_prob(p_f)
        lm = logit(pm)
        lf_gap = logit(pf) - lm
        ext = np.abs(pm - 0.5)
        fat = pd.to_numeric(df_sub["v6_fatigue_asym"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "v6_fatigue_asym" in df_sub.columns else np.zeros(len(df_sub))
        ear = pd.to_numeric(df_sub["v6_early_decay"], errors="coerce").fillna(0.0).to_numpy(dtype=float) if "v6_early_decay" in df_sub.columns else np.zeros(len(df_sub))
        return np.column_stack([lm, lf_gap, ext, fat, ear, ear * lf_gap])

    Xtr = _build_res_x(df_train.loc[ok_tr], p_fund_train[ok_tr], m_tr[ok_tr])
    ytr = pd.to_numeric(df_train.loc[ok_tr, "home_win"], errors="coerce").fillna(0).astype(int).to_numpy()
    sc = StandardScaler()
    Xtr_s = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
    clf = LogisticRegression(C=0.15, max_iter=400, solver="lbfgs")
    clf.fit(Xtr_s, ytr)

    ok_ev = np.isfinite(m_ev) & (m_ev > 0.01) & (m_ev < 0.99)
    out = p_fund_eval.copy()
    if np.any(ok_ev):
        Xev = _build_res_x(df_eval.loc[ok_ev], p_fund_eval[ok_ev], m_ev[ok_ev])
        Xev_s = np.clip(sc.transform(Xev), -6.0, 6.0)
        out[ok_ev] = clf.predict_proba(Xev_s)[:, 1]
    return _clip_prob(out)


def run_expanding_walk_forward(
    df: pd.DataFrame,
    cols: Sequence[str],
    sport: str,
    *,
    eval_start: str = "2024-01-01",
    eval_end: str = MAX_ORDINARY_DATE,
    embargo_days: int = 1,
    semi_annual: bool = False,
) -> pd.DataFrame:
    """Expanding chronological walk-forward with strict 1-day embargo before each test block."""
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    eval_mask = (work["game_date"] >= eval_start) & (work["game_date"] <= eval_end)
    if semi_annual:
        b_labels = sorted(
            {f"{d[:4]}-H{1 if int(d[5:7]) <= 6 else 2}" for d in work.loc[eval_mask, "game_date"].tolist()}
        )
        b_start_month = {"H1": "01", "H2": "07"}
        b_end_month = {"H1": "06", "H2": "12"}
    else:
        b_labels = sorted(
            {f"{d[:4]}-Q{(int(d[5:7]) - 1) // 3 + 1}" for d in work.loc[eval_mask, "game_date"].tolist()}
        )
        b_start_month = {"Q1": "01", "Q2": "04", "Q3": "07", "Q4": "10"}
        b_end_month = {"Q1": "03", "Q2": "06", "Q3": "09", "Q4": "12"}

    preds = pd.DataFrame(index=work.index, columns=["p_home", "pred_margin", "pred_total", "sigma_margin", "sigma_total"], dtype=float)
    for bl in b_labels:
        yr, blk = bl.split("-")
        b_start = f"{yr}-{b_start_month[blk]}-01"
        b_end_m = f"{yr}-{b_end_month[blk]}-31"
        embargo_cut = (datetime.strptime(b_start, "%Y-%m-%d") - timedelta(days=embargo_days)).strftime("%Y-%m-%d")
        tr_idx = work.index[work["game_date"] <= embargo_cut]
        ev_idx = work.index[(work["game_date"] >= b_start) & (work["game_date"] <= min(b_end_m, eval_end))]
        if len(tr_idx) < MIN_TRAIN_ROWS or len(ev_idx) == 0:
            continue
        model = V6StackedEnsemble(sport=sport)
        model.fit(work.loc[tr_idx], cols)
        out = model.predict(work.loc[ev_idx])
        for k, vals in out.items():
            preds.loc[ev_idx, k] = vals
    return preds


def run_fixed_end2025_on_2026(
    df: pd.DataFrame,
    cols: Sequence[str],
    sport: str,
) -> pd.DataFrame:
    """Track B: Single frozen fit strictly on `<= 2025-12-30` (1-day embargo) scored untouched on 2026."""
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    tr_idx = work.index[work["game_date"] <= "2025-12-30"]
    ev_idx = work.index[(work["game_date"] >= "2026-01-01") & (work["game_date"] <= MAX_ORDINARY_DATE)]
    preds = pd.DataFrame(index=work.index, columns=["p_home", "pred_margin", "pred_total", "sigma_margin", "sigma_total"], dtype=float)
    if len(tr_idx) < MIN_TRAIN_ROWS or len(ev_idx) == 0:
        return preds
    model = V6StackedEnsemble(sport=sport)
    model.fit(work.loc[tr_idx], cols)
    out = model.predict(work.loc[ev_idx])
    for k, vals in out.items():
        preds.loc[ev_idx, k] = vals
    return preds


def evaluate_accuracy_block(
    df: pd.DataFrame,
    p_home: np.ndarray,
    pred_margin: np.ndarray,
    pred_total: np.ndarray,
    mkt_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute complete-sample AND matched-market accuracy, calibration, and residual correlation."""
    valid = np.isfinite(p_home) & np.isfinite(pd.to_numeric(df["home_win"], errors="coerce").to_numpy(dtype=float))
    n = int(valid.sum())
    if n == 0:
        return {"n_games": 0}
    y = df.loc[valid, "home_win"].astype(float).to_numpy()
    p = _clip_prob(p_home[valid])
    ym = df.loc[valid, "margin"].astype(float).to_numpy()
    yt = df.loc[valid, "total"].astype(float).to_numpy()
    pm = pred_margin[valid]
    pt = pred_total[valid]

    res: Dict[str, Any] = {
        "n_games": n,
        "accuracy_pct": round(100.0 * float(np.mean((p >= 0.5) == (y >= 0.5))), 2),
        "log_loss": round(_logloss(y, p), 5),
        "brier": round(_brier(y, p), 5),
        "ece": round(_ece(y, p), 5),
        "margin_mae": round(float(np.mean(np.abs(ym - pm))), 4) if np.all(np.isfinite(pm)) else None,
        "total_mae": round(float(np.mean(np.abs(yt - pt))), 4) if np.all(np.isfinite(pt)) else None,
    }
    if mkt_col and mkt_col in df.columns:
        mk = pd.to_numeric(df[mkt_col], errors="coerce").to_numpy(dtype=float)
        mm = valid & np.isfinite(mk) & (mk > 0.01) & (mk < 0.99)
        nm = int(mm.sum())
        if nm >= 10:
            ym_s = df.loc[mm, "home_win"].astype(float).to_numpy()
            pm_s = _clip_prob(p_home[mm])
            mk_s = _clip_prob(mk[mm])
            ll_m = _logloss(ym_s, pm_s)
            ll_k = _logloss(ym_s, mk_s)
            br_m = _brier(ym_s, pm_s)
            br_k = _brier(ym_s, mk_s)
            diff_m = pm_s - mk_s
            res_y = ym_s - mk_s
            corr = float(np.corrcoef(diff_m, res_y)[0, 1]) if (np.std(diff_m) > 1e-8 and np.std(res_y) > 1e-8) else 0.0
            res["matched_market"] = {
                "mkt_col": mkt_col,
                "n_matched": nm,
                "model_log_loss": round(ll_m, 5),
                "market_log_loss": round(ll_k, 5),
                "log_loss_delta_vs_mkt": round(ll_m - ll_k, 5),
                "model_brier": round(br_m, 5),
                "market_brier": round(br_k, 5),
                "brier_delta_vs_mkt": round(br_m - br_k, 5),
                "market_residual_corr": round(corr, 4),
            }
    return res


def simulate_market_strategy(
    df: pd.DataFrame,
    preds: pd.DataFrame,
    *,
    market: str,
    prefix: str,
    ev_min: float,
    odds_band: str = "ALL",
) -> Dict[str, Any]:
    """Simulate flat 1u / $100 strategy on one `(market, prefix)` with exact payouts, slippage, DD, CLV & CI."""
    dates_played: List[str] = []
    pnls_0: List[float] = []
    pnls_1: List[float] = []
    pnls_2: List[float] = []
    clv_bps_list: List[float] = []
    w_cnt = l_cnt = p_cnt = 0
    priced_cnt = 0
    uniq_exposures = set()

    for idx in df.index:
        p_h = preds.at[idx, "p_home"]
        pm = preds.at[idx, "pred_margin"]
        pt = preds.at[idx, "pred_total"]
        sm = preds.at[idx, "sigma_margin"]
        st = preds.at[idx, "sigma_total"]
        if not np.isfinite(p_h):
            continue
        r = df.loc[idx]
        gd = str(r["game_date"])[:10]
        gid = str(r["game_id"])
        actual_m = float(r["margin"])
        actual_t = float(r["total"])

        best_side = None
        best_ev = -1e9
        best_dec = None
        best_amer = None
        best_p_bet = None
        best_line = None

        if market == "ML":
            oh = r.get(f"{prefix}_ml_home")
            oa = r.get(f"{prefix}_ml_away")
            dh = american_to_decimal(oh)
            da = american_to_decimal(oa)
            if dh is None or da is None:
                continue
            priced_cnt += 1
            for side, p_s, dec_s, am_s in (("HOME", float(p_h), dh, float(oh)), ("AWAY", 1.0 - float(p_h), da, float(oa))):
                if odds_band == "BALANCED" and not (-200.0 <= am_s <= 200.0):
                    continue
                ev = expected_value_per_unit(p_s, dec_s, 0.0)
                if ev > best_ev:
                    best_ev, best_side, best_dec, best_amer, best_p_bet = ev, side, dec_s, am_s, p_s
        elif market == "SPREAD":
            line = r.get(f"{prefix}_spread_home")
            oh = r.get(f"{prefix}_spread_home_odds")
            oa = r.get(f"{prefix}_spread_away_odds")
            if line is None or not np.isfinite(float(line)) or not np.isfinite(pm) or not np.isfinite(sm) or sm <= 0.1:
                continue
            dh = american_to_decimal(oh)
            da = american_to_decimal(oa)
            if dh is None or da is None:
                continue
            priced_cnt += 1
            p_h_cov = float(norm.cdf((pm + float(line)) / sm))
            for side, p_s, dec_s, am_s in (("HOME", p_h_cov, dh, float(oh)), ("AWAY", 1.0 - p_h_cov, da, float(oa))):
                ev = expected_value_per_unit(p_s, dec_s, 0.0)
                if ev > best_ev:
                    best_ev, best_side, best_dec, best_amer, best_p_bet, best_line = ev, side, dec_s, am_s, p_s, float(line)
        elif market == "TOTAL":
            line = r.get(f"{prefix}_total_line")
            oo = r.get(f"{prefix}_over_odds")
            ou = r.get(f"{prefix}_under_odds")
            if line is None or not np.isfinite(float(line)) or not np.isfinite(pt) or not np.isfinite(st) or st <= 0.1:
                continue
            do = american_to_decimal(oo)
            du = american_to_decimal(ou)
            if do is None or du is None:
                continue
            priced_cnt += 1
            p_over = float(norm.cdf((pt - float(line)) / st))
            for side, p_s, dec_s, am_s in (("OVER", p_over, do, float(oo)), ("UNDER", 1.0 - p_over, du, float(ou))):
                ev = expected_value_per_unit(p_s, dec_s, 0.0)
                if ev > best_ev:
                    best_ev, best_side, best_dec, best_amer, best_p_bet, best_line = ev, side, dec_s, am_s, p_s, float(line)

        if best_side is None or best_dec is None or best_ev < ev_min:
            continue

        if market == "ML":
            out = settle_ml(actual_m, best_side)
            # Open->Close CLV if prefix == 'open' and close_p_home_novig available
            if prefix == "open":
                cl_p = r.get("close_p_home_novig")
                op_p = r.get("open_p_home_novig")
                if cl_p is not None and op_p is not None and np.isfinite(float(cl_p)) and np.isfinite(float(op_p)):
                    cl_side = float(cl_p) if best_side == "HOME" else (1.0 - float(cl_p))
                    op_side = float(op_p) if best_side == "HOME" else (1.0 - float(op_p))
                    clv_bps_list.append((cl_side - op_side) * 10000.0)
        elif market == "SPREAD":
            assert best_line is not None
            out = settle_spread(actual_m, best_line, best_side)
        else:
            assert best_line is not None
            out = settle_total(actual_t, best_line, best_side)

        if out == "WON":
            w_cnt += 1
        elif out == "LOST":
            l_cnt += 1
        else:
            p_cnt += 1
        dates_played.append(gd)
        uniq_exposures.add((gid, market))
        pnls_0.append(settle_bet_pnl(out, best_dec, 100.0, 0.0))
        pnls_1.append(settle_bet_pnl(out, best_dec, 100.0, 0.01))
        pnls_2.append(settle_bet_pnl(out, best_dec, 100.0, 0.02))

    n_plays = len(pnls_0)
    if n_plays == 0:
        return {
            "n_priced": priced_cnt, "n_plays": 0, "unique_exposures": 0,
            "W": 0, "L": 0, "P": 0, "V": 0,
            "flat_1u_pnl": 0.0, "flat_100_pnl": 0.0,
            "roi_pct": 0.0, "roi_after_1pct_slip_pct": 0.0, "roi_after_2pct_slip_pct": 0.0,
            "max_dd_usd": 0.0, "roi_ci95_pct": [None, None], "clv_open_to_close_bps": None,
        }
    eq = np.cumsum(pnls_0)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    mdd = float(np.max(peak - eq))
    tot0 = float(np.sum(pnls_0))
    tot1 = float(np.sum(pnls_1))
    tot2 = float(np.sum(pnls_2))
    risk = 100.0 * n_plays
    ci_lo, ci_hi = _date_clustered_roi_ci(dates_played, pnls_0)
    return {
        "n_priced": priced_cnt,
        "n_plays": n_plays,
        "unique_exposures": len(uniq_exposures),
        "W": w_cnt, "L": l_cnt, "P": p_cnt, "V": 0,
        "flat_1u_pnl": round(tot0 / 100.0, 3),
        "flat_100_pnl": round(tot0, 2),
        "roi_pct": round(100.0 * tot0 / risk, 2),
        "roi_after_1pct_slip_pct": round(100.0 * tot1 / risk, 2),
        "roi_after_2pct_slip_pct": round(100.0 * tot2 / risk, 2),
        "max_dd_usd": round(mdd, 2),
        "roi_ci95_pct": [ci_lo, ci_hi],
        "clv_open_to_close_bps": round(float(np.mean(clv_bps_list)), 1) if clv_bps_list else None,
    }


def select_predeclared_primary_rule(
    df_dev: pd.DataFrame,
    preds_dev: pd.DataFrame,
    *,
    market: str,
    prefix: str,
) -> Dict[str, Any]:
    """Select ONE primary rule strictly on earlier development folds; ABSTAIN if net ROI <= 0 or n < 25."""
    grid = [
        (ev, band)
        for ev in (0.02, 0.03, 0.05)
        for band in (("ALL", "BALANCED") if market == "ML" else ("ALL",))
    ]
    best = None
    for ev, band in grid:
        st = simulate_market_strategy(df_dev, preds_dev, market=market, prefix=prefix, ev_min=ev, odds_band=band)
        if st["n_plays"] >= 25 and st["roi_after_1pct_slip_pct"] > 0.0:
            if best is None or st["roi_after_1pct_slip_pct"] > best["dev_stats"]["roi_after_1pct_slip_pct"]:
                best = {"decision": "ACTIVE_RULE", "ev_min": ev, "odds_band": band, "dev_stats": st}
    if best is None:
        # Still record descriptive 3% benchmark stats for honest full transparency while marking ABSTAIN!
        bench = simulate_market_strategy(df_dev, preds_dev, market=market, prefix=prefix, ev_min=0.03, odds_band="ALL")
        return {"decision": "ABSTAIN", "ev_min": 0.03, "odds_band": "ALL", "dev_stats": bench}
    return best


def run_sport_rebuild_v6(
    sport: str,
    out_root: pathlib.Path,
) -> Dict[str, Any]:
    t0 = time.time()
    sp = sport.upper()
    print(f"\n================ ANTIGRAVITY V6 REBUILD: {sp} ================", flush=True)

    tracker = DatasetAccessTracker(
        allowed_data_classes=(
            "RAW_EVENT", "RAW_BOX_STATS", "ROSTER_AVAILABILITY", "SCHEDULE_VENUE", "EXTERNAL_RATING_PIT",
        )
    )
    bundle = build_v6_sport_bundle(sp, tracker, cutoff_before_date=EXTRACTION_CUTOFF_BEFORE_DATE)
    df_raw = bundle["df"]
    df, odds_coverage = attach_historical_odds_2020_2026(df_raw, sp, max_date=MAX_ORDINARY_DATE)
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    fund_cols = bundle["fund_cols"]
    enh_cols = bundle["enh_cols"]
    groups = bundle["feature_groups"]
    print(f"  [{sp}] rows={len(df)} [{df['game_date'].min()}..{df['game_date'].max()}] fund_cols={len(fund_cols)} enh_cols={len(enh_cols)}", flush=True)
    print(f"  [{sp}] odds_coverage={json.dumps(odds_coverage)}", flush=True)
    if sp == "NCAAB":
        print(f"  [NCAAB] kenpom_pit_coverage={json.dumps(bundle['kp_coverage'])}", flush=True)

    # Masks
    m24 = df["game_date"].str.startswith("2024")
    m25 = df["game_date"].str.startswith("2025")
    m26 = (df["game_date"] >= "2026-01-01") & (df["game_date"] <= MAX_ORDINARY_DATE)

    # --- TRACK A: Expanding Walk-Forward (2024 dev + 2025 + 2026) ---
    is_large = len(df) > 20000
    preds_fund_wf = run_expanding_walk_forward(df, fund_cols, sp, eval_start="2024-01-01", eval_end=MAX_ORDINARY_DATE, semi_annual=is_large)
    print(f"  [{sp}] Track A Fundamental done ({time.time() - t0:.1f}s)", flush=True)
    preds_enh_wf = (
        run_expanding_walk_forward(df, enh_cols, sp, eval_start="2024-01-01", eval_end=MAX_ORDINARY_DATE, semi_annual=is_large)
        if (sp == "NCAAB" and len(bundle["kp_cols"]) > 0)
        else None
    )
    if preds_enh_wf is not None:
        print(f"  [{sp}] Track A Enhanced KenPom done ({time.time() - t0:.1f}s)", flush=True)

    # Market-informed residual model (strictly chronological expanding fit per month on prior market-priced games!)
    mkt_anchor_col = "close_p_home_novig" if sp == "NFL" else "open_p_home_novig"
    preds_mkt_wf = preds_fund_wf.copy()
    months_all = sorted(df.loc[df["game_date"] >= "2024-01-01", "game_date"].str.slice(0, 7).unique().tolist())
    for ym in months_all:
        emb = (datetime.strptime(f"{ym}-01", "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        tr_m = (df["game_date"] >= "2024-01-01") & (df["game_date"] <= emb) & preds_fund_wf["p_home"].notna()
        ev_m = (df["game_date"].str.slice(0, 7) == ym) & (df["game_date"] <= MAX_ORDINARY_DATE) & preds_fund_wf["p_home"].notna()
        if int(ev_m.sum()) == 0:
            continue
        base_p_tr = preds_enh_wf.loc[tr_m, "p_home"].to_numpy() if preds_enh_wf is not None else preds_fund_wf.loc[tr_m, "p_home"].to_numpy()
        base_p_ev = preds_enh_wf.loc[ev_m, "p_home"].to_numpy() if preds_enh_wf is not None else preds_fund_wf.loc[ev_m, "p_home"].to_numpy()
        p_adj = _fit_predict_market_residual(df.loc[tr_m], base_p_tr, df.loc[ev_m], base_p_ev, mkt_anchor_col)
        preds_mkt_wf.loc[ev_m, "p_home"] = p_adj

    # --- TRACK B: Fixed End-2025 Fit Evaluated Untouched on 2026 ---
    preds_fund_fixed26 = run_fixed_end2025_on_2026(df, fund_cols, sp)
    preds_enh_fixed26 = (
        run_fixed_end2025_on_2026(df, enh_cols, sp)
        if (sp == "NCAAB" and len(bundle["kp_cols"]) > 0)
        else None
    )
    print(f"  [{sp}] Track B Fixed End-2025 done ({time.time() - t0:.1f}s)", flush=True)

    # --- CONTROLLED CHRONOLOGICAL FEATURE ABLATIONS (2025 & 2026) ---
    ablations: Dict[str, Any] = {}
    ablation_specs = [
        ("full_v6_fundamental", fund_cols),
        ("drop_player_roster", [c for c in fund_cols if c not in set(groups["player_roster"])]),
        ("drop_schedule_fatigue", [c for c in fund_cols if c not in set(groups["schedule_fatigue"])]),
        ("drop_v6_matchup_interactions", [c for c in fund_cols if c not in set(groups["v6_matchup_interactions"])]),
        ("drop_ridge_opponent", [c for c in fund_cols if c not in set(groups["ridge_opponent"])]),
    ]
    base_ll_25 = evaluate_accuracy_block(df.loc[m25], preds_fund_wf.loc[m25, "p_home"].to_numpy(), preds_fund_wf.loc[m25, "pred_margin"].to_numpy(), preds_fund_wf.loc[m25, "pred_total"].to_numpy(), mkt_anchor_col)
    base_ll_26 = evaluate_accuracy_block(df.loc[m26], preds_fund_wf.loc[m26, "p_home"].to_numpy(), preds_fund_wf.loc[m26, "pred_margin"].to_numpy(), preds_fund_wf.loc[m26, "pred_total"].to_numpy(), "dlab_p_home_novig" if sp != "NFL" else "close_p_home_novig")

    for ab_name, ab_cols in ablation_specs:
        if ab_name == "full_v6_fundamental":
            ablations[ab_name] = {"n_features": len(ab_cols), "y2025": base_ll_25, "y2026": base_ll_26, "delta_ll_2025": 0.0, "delta_ll_2026": 0.0}
            continue
        if len(ab_cols) == len(fund_cols) or len(ab_cols) < 3:
            ablations[ab_name] = {"skipped": True, "reason": "group_empty_or_too_small", "n_features": len(ab_cols)}
            continue
        apreds = run_expanding_walk_forward(df, ab_cols, sp, eval_start="2025-01-01", eval_end=MAX_ORDINARY_DATE, semi_annual=is_large)
        print(f"  [{sp}] Ablation {ab_name} done ({time.time() - t0:.1f}s)", flush=True)
        r25 = evaluate_accuracy_block(df.loc[m25], apreds.loc[m25, "p_home"].to_numpy(), apreds.loc[m25, "pred_margin"].to_numpy(), apreds.loc[m25, "pred_total"].to_numpy(), mkt_anchor_col)
        r26 = evaluate_accuracy_block(df.loc[m26], apreds.loc[m26, "p_home"].to_numpy(), apreds.loc[m26, "pred_margin"].to_numpy(), apreds.loc[m26, "pred_total"].to_numpy(), "dlab_p_home_novig" if sp != "NFL" else "close_p_home_novig")
        # Positive delta_ll means dropping the group HURT log-loss (i.e. group HELPED!)
        dl25 = round(r25["log_loss"] - base_ll_25["log_loss"], 5) if (r25.get("log_loss") and base_ll_25.get("log_loss")) else None
        dl26 = round(r26["log_loss"] - base_ll_26["log_loss"], 5) if (r26.get("log_loss") and base_ll_26.get("log_loss")) else None
        ablations[ab_name] = {"n_features": len(ab_cols), "y2025": r25, "y2026": r26, "delta_ll_when_dropped_2025": dl25, "delta_ll_when_dropped_2026": dl26}

    # NCAAB paired KenPom ablation (exact same games!)
    if sp == "NCAAB" and preds_enh_wf is not None:
        kp25 = evaluate_accuracy_block(df.loc[m25], preds_enh_wf.loc[m25, "p_home"].to_numpy(), preds_enh_wf.loc[m25, "pred_margin"].to_numpy(), preds_enh_wf.loc[m25, "pred_total"].to_numpy(), mkt_anchor_col)
        kp26 = evaluate_accuracy_block(df.loc[m26], preds_enh_wf.loc[m26, "p_home"].to_numpy(), preds_enh_wf.loc[m26, "pred_margin"].to_numpy(), preds_enh_wf.loc[m26, "pred_total"].to_numpy(), "dlab_p_home_novig")
        # Also score STRICTLY on games where KenPom PIT was matched!
        m25_kp = m25 & (df["kp_pit_avail"] > 0.5)
        m26_kp = m26 & (df["kp_pit_avail"] > 0.5)
        f25_kp = evaluate_accuracy_block(df.loc[m25_kp], preds_fund_wf.loc[m25_kp, "p_home"].to_numpy(), preds_fund_wf.loc[m25_kp, "pred_margin"].to_numpy(), preds_fund_wf.loc[m25_kp, "pred_total"].to_numpy(), mkt_anchor_col)
        e25_kp = evaluate_accuracy_block(df.loc[m25_kp], preds_enh_wf.loc[m25_kp, "p_home"].to_numpy(), preds_enh_wf.loc[m25_kp, "pred_margin"].to_numpy(), preds_enh_wf.loc[m25_kp, "pred_total"].to_numpy(), mkt_anchor_col)
        f26_kp = evaluate_accuracy_block(df.loc[m26_kp], preds_fund_wf.loc[m26_kp, "p_home"].to_numpy(), preds_fund_wf.loc[m26_kp, "pred_margin"].to_numpy(), preds_fund_wf.loc[m26_kp, "pred_total"].to_numpy(), "dlab_p_home_novig")
        e26_kp = evaluate_accuracy_block(df.loc[m26_kp], preds_enh_wf.loc[m26_kp, "p_home"].to_numpy(), preds_enh_wf.loc[m26_kp, "pred_margin"].to_numpy(), preds_enh_wf.loc[m26_kp, "pred_total"].to_numpy(), "dlab_p_home_novig")
        ablations["add_official_kenpom_pit"] = {
            "n_features": len(enh_cols),
            "all_2025": kp25,
            "all_2026": kp26,
            "delta_ll_all_2025": round(kp25["log_loss"] - base_ll_25["log_loss"], 5) if (kp25.get("log_loss") and base_ll_25.get("log_loss")) else None,
            "delta_ll_all_2026": round(kp26["log_loss"] - base_ll_26["log_loss"], 5) if (kp26.get("log_loss") and base_ll_26.get("log_loss")) else None,
            "paired_kp_matched_2025": {
                "n_games": f25_kp.get("n_games", 0),
                "fund_ll": f25_kp.get("log_loss"), "enh_ll": e25_kp.get("log_loss"),
                "delta_ll": round(e25_kp["log_loss"] - f25_kp["log_loss"], 5) if (e25_kp.get("log_loss") and f25_kp.get("log_loss")) else None,
                "fund_margin_mae": f25_kp.get("margin_mae"), "enh_margin_mae": e25_kp.get("margin_mae"),
            },
            "paired_kp_matched_2026": {
                "n_games": f26_kp.get("n_games", 0),
                "fund_ll": f26_kp.get("log_loss"), "enh_ll": e26_kp.get("log_loss"),
                "delta_ll": round(e26_kp["log_loss"] - f26_kp["log_loss"], 5) if (e26_kp.get("log_loss") and f26_kp.get("log_loss")) else None,
                "fund_margin_mae": f26_kp.get("margin_mae"), "enh_margin_mae": e26_kp.get("margin_mae"),
            },
        }

    # --- ACCURACY SUMMARY ACROSS ALL 3 FAMILIES + TRACK B FIXED END-2025 ---
    families: Dict[str, Tuple[pd.DataFrame, Optional[pd.DataFrame]]] = {
        "V6_FUNDAMENTAL": (preds_fund_wf, preds_fund_fixed26),
        "V6_MARKET_INFORMED": (preds_mkt_wf, None),
    }
    if preds_enh_wf is not None:
        families["V6_ENHANCED_KENPOM"] = (preds_enh_wf, preds_enh_fixed26)

    accuracy_summary: Dict[str, Any] = {}
    strategy_summary: Dict[str, Any] = {}
    regimes = [("close", "DATE_ONLY_CLOSE_SIM"), ("dlab", "PROVIDER_UPDATED_TS_ONLY")] if sp == "NFL" else [
        ("open", "DATE_ONLY_OPEN_SIM"), ("close", "DATE_ONLY_CLOSE_SIM"), ("dlab", "PROVIDER_UPDATED_TS_ONLY")
    ]

    for fam_name, (pwf, pfix26) in families.items():
        mkt_25 = mkt_anchor_col
        mkt_26 = "close_p_home_novig" if sp == "NFL" else "dlab_p_home_novig"
        accuracy_summary[fam_name] = {
            "track_a_wf_2025": evaluate_accuracy_block(df.loc[m25], pwf.loc[m25, "p_home"].to_numpy(), pwf.loc[m25, "pred_margin"].to_numpy(), pwf.loc[m25, "pred_total"].to_numpy(), mkt_25),
            "track_a_wf_2026": evaluate_accuracy_block(df.loc[m26], pwf.loc[m26, "p_home"].to_numpy(), pwf.loc[m26, "pred_margin"].to_numpy(), pwf.loc[m26, "pred_total"].to_numpy(), mkt_26),
            "track_b_fixed_end2025_on_2026": (
                evaluate_accuracy_block(df.loc[m26], pfix26.loc[m26, "p_home"].to_numpy(), pfix26.loc[m26, "pred_margin"].to_numpy(), pfix26.loc[m26, "pred_total"].to_numpy(), mkt_26)
                if pfix26 is not None else None
            ),
        }

        # Predeclared primary strategy evaluation (dev=2024 -> eval=2025 & 2026)
        strat_fam: Dict[str, Any] = {}
        for mkt in ("ML", "SPREAD", "TOTAL"):
            if fam_name == "V6_MARKET_INFORMED" and mkt != "ML":
                continue
            for pref, prov in regimes:
                cell_key = f"{mkt}_{pref.upper()}"
                # Dev fold for Track A 2025: 2024 (for dlab where 2024 doesn't exist, default conservative 3% descriptive)
                if pref == "dlab":
                    rule = {"decision": "DESCRIPTIVE_NO_2024_DEV", "ev_min": 0.03, "odds_band": "ALL", "dev_stats": None}
                else:
                    rule = select_predeclared_primary_rule(df.loc[m24], pwf.loc[m24], market=mkt, prefix=pref)
                e25 = simulate_market_strategy(df.loc[m25], pwf.loc[m25], market=mkt, prefix=pref, ev_min=rule["ev_min"], odds_band=rule["odds_band"])
                e26 = simulate_market_strategy(df.loc[m26], pwf.loc[m26], market=mkt, prefix=pref, ev_min=rule["ev_min"], odds_band=rule["odds_band"])
                e26_fix = (
                    simulate_market_strategy(df.loc[m26], pfix26.loc[m26], market=mkt, prefix=pref, ev_min=rule["ev_min"], odds_band=rule["odds_band"])
                    if pfix26 is not None else None
                )
                strat_fam[cell_key] = {
                    "market": mkt,
                    "price_prefix": pref,
                    "timing_provenance": prov,
                    "predeclared_decision": rule["decision"],
                    "ev_min": rule["ev_min"],
                    "odds_band": rule["odds_band"],
                    "dev_2024": rule["dev_stats"],
                    "wf_2025": e25,
                    "wf_2026": e26,
                    "fixed_end2025_on_2026": e26_fix,
                }
        strategy_summary[fam_name] = strat_fam

    # Save private game-level predictions strictly inside isolated workspace (NEVER pushed to GitHub!)
    sp_dir = out_root / sp.lower()
    sp_dir.mkdir(parents=True, exist_ok=True)
    pred_out = df[["game_id", "game_date", "home_team", "away_team", "home_win", "margin", "total"]].copy()
    pred_out["v6_fund_p_home"] = preds_fund_wf["p_home"]
    pred_out["v6_fund_margin"] = preds_fund_wf["pred_margin"]
    pred_out["v6_fund_total"] = preds_fund_wf["pred_total"]
    pred_out["v6_mkt_p_home"] = preds_mkt_wf["p_home"]
    pred_out["v6_fixed26_p_home"] = preds_fund_fixed26["p_home"]
    if preds_enh_wf is not None:
        pred_out["v6_enh_p_home"] = preds_enh_wf["p_home"]
        pred_out["v6_enh_margin"] = preds_enh_wf["pred_margin"]
    pred_path = sp_dir / f"v6_predictions_{sp.lower()}.parquet"
    pred_out[pred_out["game_date"] >= "2024-01-01"].to_parquet(pred_path, index=False)
    pred_sha = hashlib.sha256(pred_path.read_bytes()).hexdigest()

    # Utilization receipt
    acc_summary = tracker.summary()
    feat_hash = hashlib.sha256(json.dumps({"fund": fund_cols, "enh": enh_cols}, sort_keys=True).encode()).hexdigest()
    code_hash = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()

    receipt = {
        "model_version": MODEL_VERSION,
        "owner": "antigravity",
        "sport": sp,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_seconds": round(time.time() - t0, 2),
        "extraction_cutoff_date": MAX_ORDINARY_DATE,
        "protected_holdout_excluded": True,
        "peer_inputs_used": False,
        "code_sha256": code_hash,
        "feature_schema_sha256": feat_hash,
        "predictions_parquet_sha256": pred_sha,
        "counts": {
            "total_history_rows": int(len(df)),
            "history_min_date": str(df["game_date"].min()),
            "history_max_date": str(df["game_date"].max()),
            "games_2024": int(m24.sum()),
            "games_2025": int(m25.sum()),
            "games_2026": int(m26.sum()),
            "n_fund_features": len(fund_cols),
            "n_enh_features": len(enh_cols),
        },
        "feature_groups": {k: len(v) for k, v in groups.items()},
        "odds_coverage": odds_coverage,
        "kenpom_pit_coverage": bundle["kp_coverage"],
        "utilization_receipt": acc_summary,
        "accuracy": accuracy_summary,
        "ablations": ablations,
        "strategies": strategy_summary,
    }
    (sp_dir / f"v6_receipt_{sp.lower()}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"  [{sp}] DONE in {receipt['duration_seconds']}s | 2025_fund_LL={accuracy_summary['V6_FUNDAMENTAL']['track_a_wf_2025'].get('log_loss')} | 2026_fund_LL={accuracy_summary['V6_FUNDAMENTAL']['track_a_wf_2026'].get('log_loss')}", flush=True)
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Antigravity V6 Independent 5-Sport 2025-2026 Rebuild")
    ap.add_argument("sports", nargs="*", default=list(SPORTS_ALL))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/rebuild_2526/v6_out"))
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_receipts: Dict[str, Any] = {}
    for sp in args.sports:
        all_receipts[sp.upper()] = run_sport_rebuild_v6(sp.upper(), args.out_dir)
    summary_path = args.out_dir / "v6_master_summary.json"
    summary_path.write_text(json.dumps(all_receipts, indent=2), encoding="utf-8")
    print(f"\nALL_SPORTS_COMPLETE: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
