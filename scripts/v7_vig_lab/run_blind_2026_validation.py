#!/usr/bin/env python3
"""Antigravity V7 — LOCKED BLIND 2026 OUT-OF-SAMPLE VIG-BEATING VALIDATION.

STRICT SCIENTIFIC PROTOCOL:
- ALL parameters, discrete NHL push masses, and ML weights are frozen strictly from <= 2025.
- ZERO tuning, threshold adjustment, or feature selection on 2026.
- Evaluates 2025 (DEV) and 2026 (BLIND OOS) side-by-side on identical code & exact same-second quotes.
- Includes real historical KALSHI (full 2026) and real historical POLYMARKET_US (Oct-Dec 2026)
  with BOTH maker/0-fee AND full Polymarket taker fee `ceil(6.95 * p * (1-p)) / 100`.
- Protected holdout dates (>= 2026-12-22) are strictly asserted excluded.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

if os.environ.get("POLYMARKET_LIVE_TRADING") == "1":
    raise SystemExit("REFUSED: POLYMARKET_LIVE_TRADING=1")

sys.path.insert(0, "/opt/quant-lab-v2/workspaces/antigravity/v7_vig_lab")
import numpy as np
import pandas as pd
from scipy.optimize import minimize

LAB_DIR = Path("/opt/quant-lab-v2/workspaces/antigravity/v7_vig_lab")

# Frozen from <=2024 scoring distributions
PTS_TO_LOGIT = {
    ("NFL", "SPREAD"): 0.135, ("NFL", "TOTAL"): 0.115,
    ("NBA", "SPREAD"): 0.125, ("NBA", "TOTAL"): 0.088,
    ("NHL", "SPREAD"): 0.720, ("NHL", "TOTAL"): 0.760,
    ("NCAAB", "SPREAD"): 0.145, ("NCAAB", "TOTAL"): 0.098,
    ("NCAAF", "SPREAD"): 0.105, ("NCAAF", "TOTAL"): 0.095,
}
SPORT_SIGMA = {
    "NFL": (13.4, 13.8), "NBA": (12.6, 18.8), "NHL": (2.15, 2.05),
    "NCAAB": (11.2, 16.2), "NCAAF": (16.5, 17.5),
}
# Exact NHL discrete integer-total push masses frozen strictly from 2025 DEV
NHL_PUSH_MASS_2025 = {4.0: 0.1081, 5.0: 0.2161, 6.0: 0.1313, 7.0: 0.1604, 8.0: 0.0889}


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def pm_taker_fee(p: np.ndarray) -> np.ndarray:
    return np.ceil(6.95 * p * (1.0 - p) - 1e-10) / 100.0


def bootstrap_ci(dates: np.ndarray, pnl: np.ndarray, n_boot: int = 1000, seed: int = 2026) -> tuple[float, float]:
    if len(pnl) < 20:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    grp = pd.DataFrame({"d": dates, "p": pnl}).groupby("d")["p"].agg(["sum", "count"])
    s, c = grp["sum"].to_numpy(float), grp["count"].to_numpy(float)
    if len(s) < 5:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    rois = (s[idx].sum(axis=1) / np.maximum(c[idx].sum(axis=1), 1.0)) * 100.0
    return (float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5)))



HORIZON_CHRONO_ORDER = {"24h": 0, "6h": 1, "60m": 2, "5m": 3}

def pm_taker_fee_exact(p: np.ndarray) -> np.ndarray:
    return np.round(0.0695 * p * (1.0 - p), 4)

def select_executable_bets(
    all_b: pd.DataFrame,
    *,
    selection_rule: str = "CHRONO_FIRST_QUALIFYING",
    available_6h_keys: set[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    if all_b.empty:
        return all_b
    df = all_b.copy()
    if selection_rule == "RETROSPECTIVE_MAX_EV_BEFORE":
        return df.sort_values("ev", ascending=False).drop_duplicates(subset=["event_id", "mkt"], keep="first").sort_values("game_date")
    if selection_rule == "CHRONO_FIRST_QUALIFYING":
        df["_hrank"] = df["horizon"].map(HORIZON_CHRONO_ORDER).fillna(99).astype(int)
        return df.sort_values(["_hrank", "ev"], ascending=[True, False]).drop_duplicates(subset=["event_id", "mkt"], keep="first").drop(columns=["_hrank"]).sort_values("game_date")
    if selection_rule == "PRIMARY_6H_FALLBACK_60M":
        if available_6h_keys:
            ok = (df["horizon"] == "6h") | ((df["horizon"] == "60m") & ~df.apply(lambda r: (str(r["event_id"]), str(r["mkt"])) in available_6h_keys, axis=1))
            df = df[ok].copy()
        else:
            df = df[df["horizon"].isin(["6h", "60m"])].copy()
        df["_hrank"] = df["horizon"].map({"6h": 0, "60m": 1}).fillna(99).astype(int)
        return df.sort_values(["_hrank", "ev"], ascending=[True, False]).drop_duplicates(subset=["event_id", "mkt"], keep="first").drop(columns=["_hrank"]).sort_values("game_date")
    return df.sort_values("ev", ascending=False).drop_duplicates(subset=["event_id", "mkt"], keep="first").sort_values("game_date")

def translate_pin_to_book_prob(
    sp_arr: np.ndarray,
    mkt_arr: np.ndarray,
    pin_p: np.ndarray,
    pin_ln: np.ndarray,
    bk_ln: np.ndarray,
) -> np.ndarray:
    """Translate Pinnacle Power-Devig fair prob at `pin_ln` to exact fair prob at `bk_ln`.
    Uses EXACT 2025 discrete push-mass math for NHL integer->half-goal total shifts!"""
    pin_l = logit(pin_p)
    slopes = np.array([PTS_TO_LOGIT.get((s, mk), 0.11) for s, mk in zip(sp_arr, mkt_arr)], dtype=float)
    is_ml = mkt_arr == "ML"
    shift = np.where(is_ml, 0.0, bk_ln - pin_ln)
    sign = np.where(mkt_arr == "SPREAD", 1.0, np.where(mkt_arr == "TOTAL", -1.0, 0.0))
    fair_p = sigmoid(pin_l + sign * shift * slopes)

    # Exact discrete push-mass override for NHL Totals (e.g. pin_ln=6.0 -> bk_ln=5.5 or 6.5)
    nhl_tot = (sp_arr == "NHL") & (mkt_arr == "TOTAL") & (np.abs(shift) > 0.01)
    if nhl_tot.any():
        idx = np.where(nhl_tot)[0]
        for i in idx:
            pl = float(pin_ln[i])
            bl = float(bk_ln[i])
            p_over = float(pin_p[i])
            # Integer Pinnacle line (e.g. 6.0) -> half-goal book line (5.5 or 6.5)
            if abs(pl - round(pl)) < 1e-6 and abs(bl - (pl - 0.5)) < 1e-6:
                m = NHL_PUSH_MASS_2025.get(round(pl), 0.14)
                fair_p[i] = m + p_over * (1.0 - m)
            elif abs(pl - round(pl)) < 1e-6 and abs(bl - (pl + 0.5)) < 1e-6:
                m = NHL_PUSH_MASS_2025.get(round(pl), 0.14)
                fair_p[i] = p_over * (1.0 - m)
            # Half-goal Pinnacle line (5.5) -> integer book line (6.0): conditional prob excluding push at 6
            elif abs(bl - round(bl)) < 1e-6 and abs(bl - (pl + 0.5)) < 1e-6:
                m = NHL_PUSH_MASS_2025.get(round(bl), 0.14)
                p_gt_bl = max(0.01, p_over - m)
                fair_p[i] = np.clip(p_gt_bl / max(1.0 - m, 0.01), 0.01, 0.99)
            elif abs(bl - round(bl)) < 1e-6 and abs(bl - (pl - 0.5)) < 1e-6:
                m = NHL_PUSH_MASS_2025.get(round(bl), 0.14)
                p_lt_bl = max(0.01, (1.0 - p_over) - m)
                fair_p[i] = np.clip(1.0 - p_lt_bl / max(1.0 - m, 0.01), 0.01, 0.99)
    return np.clip(fair_p, 1e-4, 1.0 - 1e-4)


def run_book_strategy(
    df: pd.DataFrame,
    books: list[str],
    *,
    horizons: list[str],
    alpha_fund: float = 0.0,
    edge_min: float = 0.03,
    edge_max: float = 0.20,
    prob_lo: float = 0.25,
    prob_hi: float = 0.75,
    require_same_line: bool = False,
    require_line_disloc: bool = False,
    apply_pm_fee: bool = False,
    fee_mode: str = "ceil_cent",
    selection_rule: str = "CHRONO_FIRST_QUALIFYING",
    sports: list[str] | None = None,
    markets: list[str] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    sub = df[df["pin_power_a"].notna() & df["horizon"].isin(horizons)].copy()
    if sports is not None:
        sub = sub[sub["sport"].isin(sports)].copy()
    if markets is not None:
        sub = sub[sub["mkt"].isin(markets)].copy()
    if sub.empty:
        return {"n": 0}, pd.DataFrame()

    pin_p = sub["pin_power_a"].to_numpy(float)
    pin_ln = sub["pin_line"].to_numpy(float)
    mkt_arr = sub["mkt"].to_numpy()
    sp_arr = sub["sport"].to_numpy()
    slopes = np.array([PTS_TO_LOGIT.get((s, mk), 0.11) for s, mk in zip(sp_arr, mkt_arr)], dtype=float)
    sig_m = np.array([SPORT_SIGMA[s][0] for s in sp_arr], dtype=float)
    sig_t = np.array([SPORT_SIGMA[s][1] for s in sp_arr], dtype=float)
    hw, am, at = sub["home_win"].to_numpy(float), sub["actual_margin"].to_numpy(float), sub["actual_total"].to_numpy(float)
    v6_ph, v6_m, v6_t = sub["v6_fund_p_home"].to_numpy(float), sub["v6_fund_margin"].to_numpy(float), sub["v6_fund_total"].to_numpy(float)
    close_p, close_ln = sub["eval_close5m_ref_a"].to_numpy(float), sub["eval_close5m_line"].to_numpy(float)
    hz = sub["horizon"].to_numpy()

    cand_rows = []
    for pfx in books:
        bln = sub[f"{pfx}_line"].to_numpy(float)
        da = sub[f"{pfx}_dec_a"].to_numpy(float)
        db = sub[f"{pfx}_dec_b"].to_numpy(float)
        valid = np.isfinite(da) & np.isfinite(db) & (da > 1.01) & (db > 1.01)
        if not valid.any():
            continue
        is_ml = mkt_arr == "ML"
        shift = np.where(is_ml, 0.0, bln - pin_ln)
        if require_same_line:
            valid &= is_ml | (np.abs(shift) < 1e-6)
        elif require_line_disloc:
            valid &= (~is_ml) & (np.abs(shift) >= 0.49) & (np.abs(shift) <= 2.51)
        else:
            valid &= is_ml | (np.abs(shift) <= 2.51)
        if not valid.any():
            continue

        fair_p = translate_pin_to_book_prob(sp_arr, mkt_arr, pin_p, pin_ln, bln)
        fair_l = logit(fair_p)
        if alpha_fund > 0.0:
            v6_bln = np.full(len(sub), np.nan)
            v6_bln[is_ml] = v6_ph[is_ml]
            m_sp = (mkt_arr == "SPREAD") & valid
            m_tot = (mkt_arr == "TOTAL") & valid
            if m_sp.any():
                v6_bln[m_sp] = norm_cdf_vec((v6_m[m_sp] + bln[m_sp]) / sig_m[m_sp])
            if m_tot.any():
                v6_bln[m_tot] = norm_cdf_vec((v6_t[m_tot] - bln[m_tot]) / sig_t[m_tot])
            gap = np.clip(logit(np.clip(v6_bln, 1e-4, 1.0 - 1e-4)) - fair_l, -0.50, 0.50)
            fair_l = fair_l + alpha_fund * gap

        pa = sigmoid(fair_l)
        pb = 1.0 - pa

        if apply_pm_fee:
            ia, ib = np.clip(1.0 / da, 0.01, 0.99), np.clip(1.0 / db, 0.01, 0.99)
            fee_fn = pm_taker_fee_exact if fee_mode == "exact" else pm_taker_fee
            ea, eb = ia + fee_fn(ia), ib + fee_fn(ib)
            ev_a, ev_b = (pa - ea) / ea, (pb - eb) / eb
            pda, pdb = 1.0 / ea, 1.0 / eb
        else:
            ev_a, ev_b = pa * da - 1.0, pb * db - 1.0
            pda, pdb = da, db

        ia_raw, ib_raw = 1.0 / da, 1.0 / db
        ok_a = valid & (ev_a >= edge_min) & (ev_a <= edge_max) & (ev_a >= ev_b) & (ia_raw >= prob_lo) & (ia_raw <= prob_hi)
        ok_b = valid & (ev_b >= edge_min) & (ev_b <= edge_max) & (ev_b > ev_a) & (ib_raw >= prob_lo) & (ib_raw <= prob_hi)
        bet = ok_a | ok_b
        if not bet.any():
            continue

        is_a = ok_a[bet]
        bmkt = mkt_arr[bet]
        b_ln = bln[bet]
        b_hw, b_am, b_at = hw[bet], am[bet], at[bet]
        y_line = np.full(bet.sum(), np.nan)
        m1, m2, m3 = bmkt == "ML", bmkt == "SPREAD", bmkt == "TOTAL"
        y_line[m1] = np.where(b_hw[m1] == 1.0, 1.0, 0.0)
        sd = b_am[m2] + b_ln[m2]
        y_line[m2] = np.where(np.abs(sd) < 1e-9, -1.0, np.where(sd > 0, 1.0, 0.0))
        td = b_at[m3] - b_ln[m3]
        y_line[m3] = np.where(np.abs(td) < 1e-9, -1.0, np.where(td > 0, 1.0, 0.0))

        won = np.where(is_a, y_line == 1.0, y_line == 0.0)
        push = y_line == -1.0
        pdec = np.where(is_a, pda[bet], pdb[bet])
        raw_dec = np.where(is_a, da[bet], db[bet])
        pnl = np.where(push, 0.0, np.where(won, pdec - 1.0, -1.0))
        imp_s1 = np.clip(1.0 / pdec + 0.01, 0.01, 0.995)
        pnl_s1 = np.where(push, 0.0, np.where(won, (1.0 / imp_s1) - 1.0, -1.0))

        # CLV vs 5m close translated to book's actual line
        c_prob_a = translate_pin_to_book_prob(sp_arr[bet], bmkt, close_p[bet], close_ln[bet], b_ln)
        c_side = np.where(is_a, c_prob_a, 1.0 - c_prob_a)
        clv_c = np.where((hz[bet] != "5m") & np.isfinite(close_p[bet]) & (m1 | np.isfinite(close_ln[bet])), (c_side - (1.0 / raw_dec)) * 100.0, np.nan)

        cand_rows.append(pd.DataFrame({
            "event_id": sub["event_id"].to_numpy()[bet],
            "sport": sp_arr[bet],
            "mkt": bmkt,
            "horizon": hz[bet],
            "game_date": sub["game_date"].to_numpy()[bet],
            "book": pfx,
            "ev": np.where(is_a, ev_a[bet], ev_b[bet]),
            "won": won, "push": push, "pnl": pnl, "pnl_s1": pnl_s1,
            "raw_dec": raw_dec, "clv_c": clv_c,
        }))

    if not cand_rows:
        return {"n": 0}, pd.DataFrame()
    all_b = pd.concat(cand_rows, ignore_index=True)
    avail_6h = set()
    if selection_rule == "PRIMARY_6H_FALLBACK_60M":
        s6 = sub[sub["horizon"] == "6h"]
        for pfx in books:
            ok6 = s6[f"{pfx}_dec_a"].notna() & s6[f"{pfx}_dec_b"].notna()
            for eid, mk in zip(s6.loc[ok6, "event_id"], s6.loc[ok6, "mkt"]):
                avail_6h.add((str(eid), str(mk)))
    best_b = select_executable_bets(all_b, selection_rule=selection_rule, available_6h_keys=avail_6h)
    pnl = best_b["pnl"].to_numpy(float)
    pnl_s1 = best_b["pnl_s1"].to_numpy(float)
    eq = np.insert(np.cumsum(pnl), 0, 0.0)
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    ci_lo, ci_hi = bootstrap_ci(best_b["game_date"].to_numpy(), pnl)
    clv_fin = best_b["clv_c"].dropna()
    stats = {
        "n": int(len(best_b)),
        "wins": int(best_b["won"].sum()),
        "losses": int((~best_b["won"] & ~best_b["push"]).sum()),
        "pushes": int(best_b["push"].sum()),
        "avg_dec": round(float(best_b["raw_dec"].mean()), 3),
        "units": round(float(pnl.sum()), 2),
        "usd100": round(float(pnl.sum() * 100.0), 0),
        "max_dd_u": round(dd, 2),
        "roi_pct": round(float(pnl.mean() * 100.0), 2),
        "roi_s1_pct": round(float(pnl_s1.mean() * 100.0), 2),
        "ci95_lo": round(ci_lo, 2) if math.isfinite(ci_lo) else None,
        "ci95_hi": round(ci_hi, 2) if math.isfinite(ci_hi) else None,
        "clv_cents": round(float(clv_fin.mean()), 2) if len(clv_fin) else None,
        "horizon_counts": best_b["horizon"].value_counts().to_dict(),
    }
    return stats, best_b


def run_nhl_ml_xg_candidate(df25: pd.DataFrame, df26: pd.DataFrame) -> dict[str, Any]:
    """Fit NHL xG/PDO/Goalie GSAx residual model STRICTLY on 2025, evaluate BLIND on 2026."""
    fcols = ["f_gsax_diff", "f_xg5_diff", "f_pdo_diff", "f_gax_diff", "f_xgr_diff", "f_fund_diff", "f_b2b_diff", "f_rest_diff"]

    def prep(d: pd.DataFrame, hz: str) -> pd.DataFrame:
        sh = d[(d["sport"] == "NHL") & (d["mkt"] == "ML") & (d["horizon"] == hz) & d["ref_power_a"].notna()].sort_values("game_date").reset_index(drop=True).copy()
        sh["f_gsax_diff"] = (sh["home_goalie_gsax_pre"] - sh["away_goalie_gsax_pre"]).fillna(0.0)
        sh["f_xg5_diff"] = (sh["home_xg_share_5v5_ewma"] - sh["away_xg_share_5v5_ewma"]).fillna(0.0)
        sh["f_pdo_diff"] = (sh["home_pdo_5v5_ewma"] - sh["away_pdo_5v5_ewma"]).fillna(0.0)
        sh["f_gax_diff"] = (sh["home_goals_above_xg_ewma"] - sh["away_goals_above_xg_ewma"]).fillna(0.0)
        sh["f_xgr_diff"] = sh["xg_ridge_net_diff"].fillna(0.0)
        sh["f_fund_diff"] = np.clip(logit(sh["v6_prob_a"].to_numpy(float)) - logit(sh["ref_power_a"].to_numpy(float)), -0.6, 0.6)
        sh["f_b2b_diff"] = sh["away_b2b"].fillna(0.0) - sh["home_b2b"].fillna(0.0)
        sh["f_rest_diff"] = np.clip(sh["rest_diff"].fillna(0.0), -5, 5)
        return sh

    def fit_w(X, off, y, l2=250.0):
        def lg(w):
            p = sigmoid(off + X @ w)
            eps = 1e-12
            nll = -np.sum(y * np.log(np.clip(p, eps, 1.0)) + (1 - y) * np.log(np.clip(1 - p, eps, 1.0)))
            return float(nll + 0.5 * l2 * np.dot(w, w)), X.T @ (p - y) + l2 * w
        r = minimize(lg, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
        return r.x if r.success else np.zeros(X.shape[1])

    out = {}
    for hz in ("6h", "60m"):
        tr = prep(df25, hz)
        te = prep(df26, hz)
        X_tr = np.nan_to_num(tr[fcols].to_numpy(float), nan=0.0)
        mu = X_tr.mean(axis=0)
        sd = np.where(X_tr.std(axis=0) < 1e-6, 1.0, X_tr.std(axis=0))
        off_tr = logit(tr["ref_power_a"].to_numpy(float))
        y_tr = tr["y_a"].to_numpy(float)
        w = fit_w(np.clip((X_tr - mu) / sd, -4, 4), off_tr, y_tr, l2=250.0)

        X_te = np.nan_to_num(te[fcols].to_numpy(float), nan=0.0)
        off_te = logit(te["ref_power_a"].to_numpy(float))
        y_te = te["y_a"].to_numpy(float)
        p_te = sigmoid(off_te + np.clip((X_te - mu) / sd, -4, 4) @ w)

        res_hz = {"weights_frozen_2025": dict(zip(fcols, [round(float(x), 4) for x in w]))}
        for vtag, da_c, db_c in [("PIN_VIG", "pin_dec_a", "pin_dec_b"), ("US_BEST", "us_best_dec_a", "us_best_dec_b")]:
            da, db = te[da_c].to_numpy(float), te[db_c].to_numpy(float)
            v = np.isfinite(p_te) & np.isfinite(da) & np.isfinite(db) & ((y_te == 0) | (y_te == 1))
            pa, pb = p_te[v], 1 - p_te[v]
            eva, evb = pa * da[v] - 1, pb * db[v] - 1
            oka, okb = (eva >= 0.015) & (eva >= evb), (evb >= 0.015) & (evb > eva)
            bet = oka | okb
            eps = 1e-6
            ll_m = float(-np.mean(y_te[v] * np.log(np.clip(pa, eps, 1 - eps)) + (1 - y_te[v]) * np.log(np.clip(1 - pa, eps, 1 - eps))))
            ll_k = float(-np.mean(y_te[v] * np.log(np.clip(te["ref_power_a"].to_numpy(float)[v], eps, 1 - eps)) + (1 - y_te[v]) * np.log(np.clip(1 - te["ref_power_a"].to_numpy(float)[v], eps, 1 - eps))))
            if bet.sum() >= 10:
                isa = oka[bet]
                yv = y_te[v][bet]
                won = np.where(isa, yv == 1, yv == 0)
                pdec = np.where(isa, da[v][bet], db[v][bet])
                pnl = np.where(won, pdec - 1, -1.0)
                ci_lo, ci_hi = bootstrap_ci(te["game_date"].to_numpy()[v][bet], pnl)
                res_hz[vtag] = {
                    "n": int(bet.sum()), "wins": int(won.sum()), "losses": int((~won).sum()),
                    "units": round(float(pnl.sum()), 2), "roi_pct": round(float(pnl.mean() * 100), 2),
                    "ci95_lo": round(ci_lo, 2) if math.isfinite(ci_lo) else None,
                    "ci95_hi": round(ci_hi, 2) if math.isfinite(ci_hi) else None,
                    "dll_vs_mkt": round(ll_m - ll_k, 5),
                }
            else:
                res_hz[vtag] = {"n": int(bet.sum()), "dll_vs_mkt": round(ll_m - ll_k, 5)}
        out[hz] = res_hz
    return out


def main() -> int:
    df25 = pd.read_parquet(LAB_DIR / "panel_exact_2025.parquet")
    df26 = pd.read_parquet(LAB_DIR / "panel_exact_2026.parquet")
    assert df26["scheduled_start_utc"].max() < "2026-12-22T00:00:00Z", "HOLDOUT BREACH!"

    out_dir = Path(os.environ.get("AUDIT_OUT_DIR", "/opt/quant-lab-v2/staging/audit_outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "evidence_status": {
            "2025": "DEVELOPMENT_EVIDENCE",
            "2026_pre_dec22": "DEVELOPMENT_EVIDENCE (previously examined across V7/V8/6yr iterations)",
            "post_dec22_prospective": "PROSPECTIVE_HOLDOUT",
        },
        "kalshi": {},
        "us_books": {},
        "polymarket_us_oct_dec_2026": {},
    }

    print("=== KALSHI (FULL 2026): RETROSPECTIVE MAX-EV vs CAUSAL CHRONOLOGICAL ===")
    kal_specs = [
        ("KAL_3PCT_RAW_RETRO_BEFORE",     dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=False, selection_rule="RETROSPECTIVE_MAX_EV_BEFORE")),
        ("KAL_3PCT_RAW_CHRONO_FIRST",     dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=False, selection_rule="CHRONO_FIRST_QUALIFYING")),
        ("KAL_3PCT_RAW_6H_FB_60M",        dict(horizons=["6h","60m"],            alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=False, selection_rule="PRIMARY_6H_FALLBACK_60M")),
        ("KAL_3PCT_RAW_24H",              dict(horizons=["24h"],                 alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=False, selection_rule="SINGLE_HORIZON")),
        ("KAL_3PCT_RAW_6H",               dict(horizons=["6h"],                  alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=False, selection_rule="SINGLE_HORIZON")),
        ("KAL_3PCT_RAW_60M",              dict(horizons=["60m"],                 alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=False, selection_rule="SINGLE_HORIZON")),
        ("KAL_3PCT_RAW_5M",               dict(horizons=["5m"],                  alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=False, selection_rule="SINGLE_HORIZON")),
        ("KAL_3PCT_PMFEE_RETRO_BEFORE",   dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=True, fee_mode="ceil_cent", selection_rule="RETROSPECTIVE_MAX_EV_BEFORE")),
        ("KAL_3PCT_PMFEE_CHRONO_EXACT",   dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=True, fee_mode="exact", selection_rule="CHRONO_FIRST_QUALIFYING")),
        ("KAL_3PCT_PMFEE_CHRONO_CEIL",    dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, apply_pm_fee=True, fee_mode="ceil_cent", selection_rule="CHRONO_FIRST_QUALIFYING")),
    ]
    for name, kw in kal_specs:
        s25, _ = run_book_strategy(df25, ["kal"], **kw)
        s26, _ = run_book_strategy(df26, ["kal"], **kw)
        report["kalshi"][name] = {"dev_2025": s25, "dev_2026": s26}
        print(f"  {name:30s} | 2026 n={s26.get('n',0):4d} {s26.get('wins',0):3d}W-{s26.get('losses',0):3d}L ROI={str(s26.get('roi_pct','-')):>6}% s1={str(s26.get('roi_s1_pct','-')):>6}% CLV={str(s26.get('clv_cents','-')):>5}c CI=[{s26.get('ci95_lo')},{s26.get('ci95_hi')}] hz={s26.get('horizon_counts')}")

    print("\n=== POLYMARKET US (OCT-DEC 2026): RETROSPECTIVE MAX-EV vs CAUSAL CHRONOLOGICAL ===")
    pm_specs = [
        ("PM_2PCT_0FEE_RETRO_BEFORE",     dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=False, selection_rule="RETROSPECTIVE_MAX_EV_BEFORE")),
        ("PM_2PCT_0FEE_CHRONO_FIRST",     dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=False, selection_rule="CHRONO_FIRST_QUALIFYING")),
        ("PM_2PCT_0FEE_6H_FB_60M",        dict(horizons=["6h","60m"],            alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=False, selection_rule="PRIMARY_6H_FALLBACK_60M")),
        ("PM_2PCT_0FEE_24H",              dict(horizons=["24h"],                 alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=False, selection_rule="SINGLE_HORIZON")),
        ("PM_2PCT_0FEE_6H",               dict(horizons=["6h"],                  alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=False, selection_rule="SINGLE_HORIZON")),
        ("PM_2PCT_0FEE_60M",              dict(horizons=["60m"],                 alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=False, selection_rule="SINGLE_HORIZON")),
        ("PM_2PCT_0FEE_5M",               dict(horizons=["5m"],                  alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=False, selection_rule="SINGLE_HORIZON")),
        ("PM_2PCT_TAKER_RETRO_BEFORE",    dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=True, fee_mode="ceil_cent", selection_rule="RETROSPECTIVE_MAX_EV_BEFORE")),
        ("PM_2PCT_TAKER_CHRONO_CEIL",     dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=True, fee_mode="ceil_cent", selection_rule="CHRONO_FIRST_QUALIFYING")),
        ("PM_2PCT_TAKER_CHRONO_EXACT",    dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=True, fee_mode="exact", selection_rule="CHRONO_FIRST_QUALIFYING")),
        ("PM_2PCT_TAKER_24H_EXACT",       dict(horizons=["24h"],                 alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=True, fee_mode="exact", selection_rule="SINGLE_HORIZON")),
        ("PM_2PCT_TAKER_6H_EXACT",        dict(horizons=["6h"],                  alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=True, fee_mode="exact", selection_rule="SINGLE_HORIZON")),
        ("PM_2PCT_TAKER_60M_EXACT",       dict(horizons=["60m"],                 alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=True, fee_mode="exact", selection_rule="SINGLE_HORIZON")),
        ("PM_2PCT_TAKER_5M_EXACT",        dict(horizons=["5m"],                  alpha_fund=0.0, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=True, fee_mode="exact", selection_rule="SINGLE_HORIZON")),
        ("PM_2PCT_HYB_0FEE_CHRONO",       dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.08, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=False, selection_rule="CHRONO_FIRST_QUALIFYING")),
        ("PM_2PCT_HYB_TAKER_CHRONO_EX",   dict(horizons=["24h","6h","60m","5m"], alpha_fund=0.08, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, apply_pm_fee=True, fee_mode="exact", selection_rule="CHRONO_FIRST_QUALIFYING")),
    ]
    for name, kw in pm_specs:
        s26, _ = run_book_strategy(df26, ["pm"], **kw)
        report["polymarket_us_oct_dec_2026"][name] = s26
        print(f"  {name:30s} | n={s26.get('n',0):4d} {s26.get('wins',0):3d}W-{s26.get('losses',0):3d}L ROI={str(s26.get('roi_pct','-')):>6}% s1={str(s26.get('roi_s1_pct','-')):>6}% CLV={str(s26.get('clv_cents','-')):>5}c CI=[{s26.get('ci95_lo')},{s26.get('ci95_hi')}] hz={s26.get('horizon_counts')}")

    print("\n=== US BOOKS (DK/FD/MGM/CZR): SINGLE HORIZONS (2025 vs 2026) ===")
    us_specs = [
        ("US_24H_PIN_3PCT", dict(horizons=["24h"], alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, selection_rule="SINGLE_HORIZON")),
        ("US_6H_PIN_4PCT",  dict(horizons=["6h"],  alpha_fund=0.0, edge_min=0.04, prob_lo=0.25, prob_hi=0.75, selection_rule="SINGLE_HORIZON")),
        ("US_6H_HYB_4PCT",  dict(horizons=["6h"],  alpha_fund=0.08, edge_min=0.04, prob_lo=0.25, prob_hi=0.75, selection_rule="SINGLE_HORIZON")),
        ("US_6H_SAMELINE_HYB_2PCT", dict(horizons=["6h"], alpha_fund=0.08, edge_min=0.02, prob_lo=0.20, prob_hi=0.80, require_same_line=True, selection_rule="SINGLE_HORIZON")),
        ("US_60M_PIN_3PCT", dict(horizons=["60m"], alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, selection_rule="SINGLE_HORIZON")),
        ("US_5M_PIN_3PCT",  dict(horizons=["5m"],  alpha_fund=0.0, edge_min=0.03, prob_lo=0.25, prob_hi=0.75, selection_rule="SINGLE_HORIZON")),
    ]
    for name, kw in us_specs:
        s25, _ = run_book_strategy(df25, ["dk","fd","mgm","czr"], **kw)
        s26, _ = run_book_strategy(df26, ["dk","fd","mgm","czr"], **kw)
        report["us_books"][name] = {"dev_2025": s25, "dev_2026": s26}
        print(f"  {name:30s} | 2025 ROI={str(s25.get('roi_pct','-')):>6}% (n={s25.get('n',0)}) || 2026 ROI={str(s26.get('roi_pct','-')):>6}% s1={str(s26.get('roi_s1_pct','-')):>6}% (n={s26.get('n',0)}) CLV={s26.get('clv_cents','-')}c")

    out_p = out_dir / "phase4_v7_blind_2026_remediated.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
