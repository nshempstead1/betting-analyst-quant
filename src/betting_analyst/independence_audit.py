"""Centralized Evaluator-Controlled Cross-Provider Independence Audit Framework (DEC-020).

Executes strictly under Evaluator (`root`) privileges so no individual researcher
(`antigravity-research`, Claude `quant-lab`, or Codex `quant-lab`) can access
competing submissions or protected evaluation outcomes during development.

Measures across identical matched games, markets, and families (FUNDAMENTAL,
ENHANCED, MARKET_INFORMED, MARKET_RESIDUAL):
- Raw probability correlation & logit correlation
- Market-relative probability correlation: corr(p_i - p_mkt, p_j - p_mkt)
- Prediction residual / forecast error correlation (overall & conditional on fav/dog)
- Bet selection overlap, Jaccard similarity, directional disagreement, unique selections
- Incremental predictive information (chronological OOF stacking beyond market & peers)
- Ensemble improvement over strongest individual model (calendar-clustered bootstrap 95% CI)
"""

from __future__ import annotations

import json
import pathlib
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit as sp_logit
from sklearn.linear_model import LogisticRegression

from betting_analyst.antigravity_v4.engine import block_bootstrap_paired_ci, brier_vec, compute_ece, log_loss_vec

TEAM_ALIAS = {
    # NFL
    "LA": "LAR", "WSH": "WAS", "JAC": "JAX",
    # NBA
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "PHO": "PHX", "UTAH": "UTA",
    # NHL
    "SJ": "SJS", "TB": "TBL", "NJ": "NJD", "MON": "MTL", "CLS": "CBJ", "VEG": "VGK",
}


def norm_team(s: Any) -> str:
    t = str(s or "").strip().upper()
    return TEAM_ALIAS.get(t, t)


def safe_logit(p: np.ndarray) -> np.ndarray:
    return sp_logit(np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 15 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return None
    return round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 5)


def compute_pairwise_independence(
    df_merged: pd.DataFrame,
    col_a: str,
    col_b: str,
    *,
    mkt_col: Optional[str] = "open_p_home",
    edge_threshold: float = 0.02,
) -> Dict[str, Any]:
    """Compute full independence battery between two providers on identical matched rows."""
    pa = df_merged[col_a].values.astype(float)
    pb = df_merged[col_b].values.astype(float)
    y = df_merged["home_win"].values.astype(float)

    err_a = pa - y
    err_b = pb - y
    res: Dict[str, Any] = {
        "n_matched": int(len(df_merged)),
        "raw_prob_corr": _safe_corr(pa, pb),
        "logit_corr": _safe_corr(safe_logit(pa), safe_logit(pb)),
        "forecast_error_corr": _safe_corr(err_a, err_b),
        "mean_abs_prob_diff": round(float(np.mean(np.abs(pa - pb))), 5),
        "pct_within_1pp": round(float(100.0 * np.mean(np.abs(pa - pb) <= 0.01)), 2),
        "pct_within_3pp": round(float(100.0 * np.mean(np.abs(pa - pb) <= 0.03)), 2),
        "pct_within_5pp": round(float(100.0 * np.mean(np.abs(pa - pb) <= 0.05)), 2),
        "opposite_winner_pick_pct": round(float(100.0 * np.mean((pa >= 0.5) != (pb >= 0.5))), 2),
    }

    if mkt_col and mkt_col in df_merged.columns:
        pm = df_merged[mkt_col].values.astype(float)
        ok = np.isfinite(pm)
        if ok.sum() >= 25:
            da = pa[ok] - pm[ok]
            db = pb[ok] - pm[ok]
            res["n_market_matched"] = int(ok.sum())
            res["market_relative_prob_corr"] = _safe_corr(da, db)
            res["market_relative_logit_corr"] = _safe_corr(safe_logit(pa[ok]) - safe_logit(pm[ok]), safe_logit(pb[ok]) - safe_logit(pm[ok]))

            # Conditional error correlation (Home Favorites vs Home Underdogs)
            fav = ok & (pm >= 0.55)
            dog = ok & (pm <= 0.45)
            res["cond_error_corr_home_fav"] = _safe_corr(err_a[fav], err_b[fav]) if fav.sum() >= 20 else None
            res["cond_error_corr_home_dog"] = _safe_corr(err_a[dog], err_b[dog]) if dog.sum() >= 20 else None

            # Bet selection overlap, Jaccard similarity, directional disagreement, unique selections at edge_threshold
            side_a = np.where(da >= edge_threshold, 1, np.where(da <= -edge_threshold, -1, 0))
            side_b = np.where(db >= edge_threshold, 1, np.where(db <= -edge_threshold, -1, 0))
            bet_a = side_a != 0
            bet_b = side_b != 0
            same_bet = (side_a != 0) & (side_a == side_b)
            opp_bet = (side_a != 0) & (side_b != 0) & (side_a != side_b)
            union_bet = bet_a | bet_b
            res["bet_overlap_2pp"] = {
                "a_bets": int(bet_a.sum()),
                "b_bets": int(bet_b.sum()),
                "same_side_overlap": int(same_bet.sum()),
                "opposite_side_disagreement": int(opp_bet.sum()),
                "unique_to_a": int((bet_a & ~same_bet).sum()),
                "unique_to_b": int((bet_b & ~same_bet).sum()),
                "jaccard_similarity": round(float(same_bet.sum() / max(1, union_bet.sum())), 4),
            }
    return res


def evaluate_chronological_oof_ensemble(
    df_merged: pd.DataFrame,
    model_cols: Sequence[str],
    *,
    mkt_col: Optional[str] = "open_p_home",
    min_warmup: int = 120,
) -> Dict[str, Any]:
    """Chronological OOF regularized stacking testing incremental value beyond market & peers."""
    df = df_merged.sort_values("game_date").reset_index(drop=True)
    if len(df) < min_warmup + 40 or len(model_cols) < 2:
        return {"status": "INSUFFICIENT_OVERLAP", "n_matched": int(len(df))}

    dates = sorted(df["game_date"].unique())
    # Split into chronological evaluation chunks after min_warmup games
    y_all = df["home_win"].values.astype(float)
    X_all = np.column_stack([safe_logit(df[c].values) for c in model_cols])
    has_mkt = bool(mkt_col and mkt_col in df.columns and df[mkt_col].notna().sum() >= min_warmup + 40)
    if has_mkt:
        mkt_mask = df[mkt_col].notna().values
        df = df[mkt_mask].reset_index(drop=True)
        y_all = df["home_win"].values.astype(float)
        X_all = np.column_stack([safe_logit(df[c].values) for c in model_cols])
        xm_all = safe_logit(df[mkt_col].values).reshape(-1, 1)
    else:
        xm_all = None

    # Monthly chronological refit blocks after warmup
    df["ym"] = df["game_date"].astype(str).str.slice(0, 7)
    yms = sorted(df["ym"].unique())
    oof_idx: List[int] = []
    ens_preds: List[float] = []
    ens_mkt_preds: List[float] = []
    lomo_preds: Dict[str, List[float]] = {c: [] for c in model_cols}

    for ym in yms:
        tr = (df["ym"] < ym).values
        te = (df["ym"] == ym).values
        if tr.sum() < min_warmup or te.sum() == 0:
            continue
        m_full = LogisticRegression(C=0.25, max_iter=300).fit(X_all[tr], y_all[tr].astype(int))
        ens_preds.extend(m_full.predict_proba(X_all[te])[:, 1])
        if has_mkt and xm_all is not None:
            Xm_tr = np.hstack([xm_all[tr], X_all[tr]])
            Xm_te = np.hstack([xm_all[te], X_all[te]])
            m_wm = LogisticRegression(C=0.25, max_iter=300).fit(Xm_tr, y_all[tr].astype(int))
            ens_mkt_preds.extend(m_wm.predict_proba(Xm_te)[:, 1])
        # Leave-one-model-out (LOMO)
        for j, c in enumerate(model_cols):
            keep = [k for k in range(len(model_cols)) if k != j]
            m_lo = LogisticRegression(C=0.25, max_iter=300).fit(X_all[tr][:, keep], y_all[tr].astype(int))
            lomo_preds[c].extend(m_lo.predict_proba(X_all[te][:, keep])[:, 1])
        oof_idx.extend(np.where(te)[0].tolist())

    if len(oof_idx) < 40:
        return {"status": "INSUFFICIENT_POST_WARMUP", "n_oof": len(oof_idx)}

    sub = df.iloc[oof_idx]
    y_o = y_all[oof_idx]
    gdates = sub["game_date"].tolist()
    indiv_ll: Dict[str, float] = {}
    indiv_vecs: Dict[str, np.ndarray] = {}
    for c in model_cols:
        v = log_loss_vec(y_o, sub[c].values)
        indiv_vecs[c] = v
        indiv_ll[c] = round(float(v.mean()), 5)

    best_single = min(indiv_ll, key=lambda k: indiv_ll[k])
    ll_ens = log_loss_vec(y_o, np.array(ens_preds))
    ens_vs_best = block_bootstrap_paired_ci(ll_ens, indiv_vecs[best_single], gdates)

    # Incremental predictive value of removing each model (positive = model adds value!)
    lomo_delta: Dict[str, Any] = {}
    for c in model_cols:
        ll_lo = log_loss_vec(y_o, np.array(lomo_preds[c]))
        lomo_delta[c] = block_bootstrap_paired_ci(ll_lo, ll_ens, gdates)

    out: Dict[str, Any] = {
        "n_oof_games": int(len(oof_idx)),
        "individual_ll": indiv_ll,
        "strongest_single_model": best_single,
        "strongest_single_ll": indiv_ll[best_single],
        "stacked_ensemble_ll": round(float(ll_ens.mean()), 5),
        "ensemble_minus_strongest_single": ens_vs_best,
        "lomo_incremental_value_dropped_minus_full": lomo_delta,
    }
    if has_mkt and ens_mkt_preds:
        ll_mkt = log_loss_vec(y_o, sub[mkt_col].values)
        ll_em = log_loss_vec(y_o, np.array(ens_mkt_preds))
        out["market_open_ll"] = round(float(ll_mkt.mean()), 5)
        out["market_plus_ensemble_ll"] = round(float(ll_em.mean()), 5)
        out["market_plus_ensemble_minus_market"] = block_bootstrap_paired_ci(ll_em, ll_mkt, gdates)
    return out
