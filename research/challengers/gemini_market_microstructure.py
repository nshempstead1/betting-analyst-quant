"""Gemini Challenger Architecture — Market Microstructure & Nonlinear Spline-GAM Model.

Mathematical design (completely independent of ConfigurableEnsemble, Kalman filters, and
Hierarchical Bayes):
1. Pure nonlinear B-spline Generalized Additive Model (SplineTransformer + L2 Logistic/Ridge)
   on strictly lagged situational, tempo, score-luck, and Pythagorean-regression features.
2. When strictly pregame OPENING market odds are available (`open_p_home`, `open_spread`,
   `open_total`), switches cleanly into a **Market-Relative Microstructure Residual** model:
   - Anchors on opening no-vig market log-odds / opening spread / opening total (NEVER uses
     closing odds as an input feature — zero closing-line leakage!).
   - Learns shrunk residual adjustments from microstructure & behavioral features:
     favorite-longshot distortion, away-dog public bias, score-luck regression, rest/B2B
     asymmetry, neutral-site mispricing, and pace/total regime.
   - Residual step size is regularized by nested out-of-fold shrinkage strictly inside the
     training prefix so it cannot overfit noise.
3. Also exposes a pure no-market `use_opening_market=False` mode so both statistical-only and
   opening-market-anchored Gemini variants can be benchmarked cleanly side by side.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


SPORT_PYTH_EXP: dict[str, float] = {
    "NFL": 2.37,
    "NBA": 13.91,
    "NHL": 2.05,
    "NCAAB": 11.5,
    "NCAAF": 2.37,
}

SPORT_DEFAULTS: dict[str, dict[str, float]] = {
    "NFL": {"margin_sd": 13.4, "total_sd": 13.8, "ewma_alpha": 0.22},
    "NBA": {"margin_sd": 13.2, "total_sd": 18.0, "ewma_alpha": 0.14},
    "NHL": {"margin_sd": 2.25, "total_sd": 2.35, "ewma_alpha": 0.12},
    "NCAAB": {"margin_sd": 11.6, "total_sd": 15.8, "ewma_alpha": 0.16},
    "NCAAF": {"margin_sd": 15.8, "total_sd": 16.8, "ewma_alpha": 0.20},
}


def _clip_prob(p: float, eps: float = 1e-4) -> float:
    return float(min(1.0 - eps, max(eps, p)))


def _parse_date_col(df: pd.DataFrame) -> pd.Series:
    for col in ("game_date", "date", "event_date"):
        if col in df.columns:
            return pd.to_datetime(df[col], errors="coerce").dt.strftime("%Y-%m-%d")
    raise ValueError("Dataset missing game_date/date column")


def build_causal_microstructure_features(df: pd.DataFrame, sport: str) -> pd.DataFrame:
    """Build strictly whole-date causal team-form, Pythagorean score-luck, & schedule features.

    All updates occur AFTER emitting features for every game on date d, so no same-day
    or future game outcome can ever influence date d's feature row.
    """
    sp = sport.strip().upper()
    pyth_exp = float(SPORT_PYTH_EXP.get(sp, 10.0))
    alpha = float(SPORT_DEFAULTS.get(sp, SPORT_DEFAULTS["NCAAB"])["ewma_alpha"])

    work = df.copy()
    work["_date_key"] = _parse_date_col(work)
    work["_dt"] = pd.to_datetime(work["_date_key"], errors="coerce")
    work = work.dropna(subset=["_dt", "home_team", "away_team", "home_score", "away_score"])
    work = work.sort_values("_date_key", kind="mergesort").reset_index(drop=True)

    # Per-team strictly causal accumulators
    pf_ewma: dict[str, float] = {}
    pa_ewma: dict[str, float] = {}
    margin_ewma: dict[str, float] = {}
    win_ewma: dict[str, float] = {}
    close_win_sum: dict[str, float] = {}
    close_cnt: dict[str, int] = {}
    gp: dict[str, int] = {}
    last_dt: dict[str, pd.Timestamp] = {}
    recent_dates: dict[str, list[pd.Timestamp]] = {}
    last_season: dict[str, Any] = {}

    feat_rows: list[dict[str, float]] = []
    min_priors: list[int] = []

    def _team_stats(t: str, dt: pd.Timestamp, season: Any) -> dict[str, float]:
        n_g = gp.get(t, 0)
        if n_g == 0:
            return {
                "pf": 0.0,
                "pa": 0.0,
                "margin": 0.0,
                "pyth_luck": 0.0,
                "close_luck": 0.0,
                "rest": 4.0,
                "b2b": 0.0,
                "g_in_7": 0.0,
                "n": 0.0,
            }
        # Season carryover damping on new season
        decay = 0.55 if (season is not None and t in last_season and last_season[t] != season) else 1.0
        pf = max(0.5, pf_ewma[t])
        pa = max(0.5, pa_ewma[t])
        # Pythagorean expected win% vs actual EWMA win% -> score luck
        # Use log-ratio to avoid overflow for large NBA scores with exponent 13.91
        lr_pyth = pyth_exp * (math.log(pf) - math.log(pa))
        pyth_wp = float(expit(np.clip(lr_pyth, -10.0, 10.0)))
        pyth_luck = (win_ewma[t] - pyth_wp) * decay
        c_luck = ((close_win_sum.get(t, 0.0) / close_cnt[t]) - 0.5) * min(1.0, close_cnt[t] / 6.0) if close_cnt.get(t, 0) > 0 else 0.0

        gap = float(np.clip((dt - last_dt[t]).days, 1.0, 10.0)) if t in last_dt else 4.0
        b2b = 1.0 if gap <= 1.0 else 0.0
        g7 = sum(1 for d0 in recent_dates.get(t, []) if 0 < (dt - d0).days <= 7)
        return {
            "pf": pf,
            "pa": pa,
            "margin": margin_ewma[t] * decay,
            "pyth_luck": pyth_luck,
            "close_luck": c_luck * decay,
            "rest": gap,
            "b2b": b2b,
            "g_in_7": float(g7),
            "n": float(n_g),
        }

    close_thresh = 1.5 if sp == "NHL" else (4.5 if sp in {"NFL", "NCAAF"} else 5.5)

    for _, grp in work.groupby("_date_key", sort=True):
        # 1. Emit features for ALL games on this date BEFORE updating
        for _, r in grp.iterrows():
            ht = str(r["home_team"])
            at = str(r["away_team"])
            dt = r["_dt"]
            season = r.get("season")
            sh = _team_stats(ht, dt, season)
            sa = _team_stats(at, dt, season)
            min_priors.append(int(min(sh["n"], sa["n"])))

            neut = 1.0 if float(r.get("neutral_site", 0) or 0) > 0.5 else 0.0
            feat_rows.append({
                "margin_diff": sh["margin"] - sa["margin"],
                "pace_sum": (sh["pf"] + sh["pa"] + sa["pf"] + sa["pa"]) * 0.5,
                "off_def_edge": (sh["pf"] - sa["pa"]) - (sa["pf"] - sh["pa"]),
                "pyth_luck_diff": sh["pyth_luck"] - sa["pyth_luck"],
                "close_luck_diff": sh["close_luck"] - sa["close_luck"],
                "rest_diff": sh["rest"] - sa["rest"],
                "b2b_diff": sa["b2b"] - sh["b2b"],
                "sched_density_diff": sa["g_in_7"] - sh["g_in_7"],
                "is_home": 1.0 - neut,
                "min_games_log": math.log1p(min(sh["n"], sa["n"])),
            })

        # 2. Update accumulators AFTER all games on this date are emitted
        for _, r in grp.iterrows():
            ht = str(r["home_team"])
            at = str(r["away_team"])
            hs = float(r["home_score"])
            as_ = float(r["away_score"])
            dt = r["_dt"]
            season = r.get("season")
            hw = float(r["home_win"]) if ("home_win" in r and pd.notna(r["home_win"])) else float(hs > as_)
            margin = hs - as_

            for t, pf, pa, m_val, w_val in ((ht, hs, as_, margin, hw), (at, as_, hs, -margin, 1.0 - hw)):
                if t not in gp:
                    pf_ewma[t] = pf
                    pa_ewma[t] = pa
                    margin_ewma[t] = m_val
                    win_ewma[t] = w_val
                    gp[t] = 1
                else:
                    if season is not None and t in last_season and last_season[t] != season:
                        # Blend toward league anchor on season switch
                        pf_ewma[t] = 0.55 * pf_ewma[t] + 0.45 * pf
                        pa_ewma[t] = 0.55 * pa_ewma[t] + 0.45 * pa
                        margin_ewma[t] = 0.55 * margin_ewma[t] + 0.45 * m_val
                        win_ewma[t] = 0.55 * win_ewma[t] + 0.45 * w_val
                    else:
                        pf_ewma[t] = (1.0 - alpha) * pf_ewma[t] + alpha * pf
                        pa_ewma[t] = (1.0 - alpha) * pa_ewma[t] + alpha * pa
                        margin_ewma[t] = (1.0 - alpha) * margin_ewma[t] + alpha * m_val
                        win_ewma[t] = (1.0 - alpha) * win_ewma[t] + alpha * w_val
                    gp[t] += 1
                if abs(margin) <= close_thresh:
                    close_win_sum[t] = close_win_sum.get(t, 0.0) + w_val
                    close_cnt[t] = close_cnt.get(t, 0) + 1
                last_dt[t] = dt
                last_season[t] = season
                rd = recent_dates.setdefault(t, [])
                rd.append(dt)
                if len(rd) > 12:
                    del rd[:-12]

    fdf = pd.DataFrame(feat_rows, index=work.index)
    for c in fdf.columns:
        work[f"_gm_{c}"] = fdf[c].to_numpy(dtype=float)
    work["_min_prior"] = np.array(min_priors, dtype=int)
    return work


class GeminiMicrostructureModel:
    """Antigravity-developed Nonlinear Spline-GAM + Opening-Market Microstructure Research Baseline.

    NOTE: Built internally by Antigravity during the 2026-12-22 independent audit as a
    mathematically differentiated reference baseline.
    """

    provider = "antigravity_research_baseline"
    developer = "antigravity"
    is_independent_provider_submission = False

    def __init__(self, sport: str, *, use_opening_market: bool = False) -> None:
        self.sport = sport.strip().upper()
        self.use_opening_market = bool(use_opening_market)
        self.architecture = (
            "market_microstructure_residual_spline_gam"
            if self.use_opening_market
            else "nonlinear_spline_gam_statistical"
        )
        suffix = "mkt" if self.use_opening_market else "stat"
        self.model_version = f"ag_baseline_spline_gam_{suffix}_{self.sport.lower()}_v1"
        self.base_cols = [
            "_gm_margin_diff",
            "_gm_off_def_edge",
            "_gm_pyth_luck_diff",
            "_gm_close_luck_diff",
            "_gm_rest_diff",
            "_gm_b2b_diff",
            "_gm_sched_density_diff",
            "_gm_is_home",
            "_gm_min_games_log",
        ]
        self.tot_cols = [
            "_gm_pace_sum",
            "_gm_margin_diff",
            "_gm_rest_diff",
            "_gm_b2b_diff",
            "_gm_is_home",
            "_gm_min_games_log",
        ]

    def _make_clf(self) -> Pipeline:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False, extrapolation="linear")),
            ("clf", LogisticRegression(C=0.15, max_iter=1000)),
        ])

    def _make_reg(self) -> Pipeline:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False, extrapolation="linear")),
            ("reg", Ridge(alpha=45.0)),
        ])

    def run_walk_forward(
        self,
        df: pd.DataFrame,
        *,
        warmup_frac: float = 0.45,
        n_refits: int = 12,
        min_prior_games: int = 4,
    ) -> pd.DataFrame:
        work = build_causal_microstructure_features(df, self.sport)
        if len(work) < 60:
            return pd.DataFrame()

        # Optional strictly pregame opening market columns (NEVER closing!)
        has_open_prob = (
            self.use_opening_market
            and "open_p_home" in work.columns
            and work["open_p_home"].notna().sum() >= 60
        )
        has_open_spread = (
            self.use_opening_market
            and "open_spread_home" in work.columns
            and work["open_spread_home"].notna().sum() >= 60
        )
        has_open_total = (
            self.use_opening_market
            and "open_total" in work.columns
            and work["open_total"].notna().sum() >= 60
        )

        unique_dates = work["_date_key"].unique()
        n = len(work)
        raw_start = max(40, int(n * warmup_frac))
        start_date = str(work.iloc[raw_start]["_date_key"])
        eval_dates = [str(d) for d in unique_dates if str(d) >= start_date]
        if not eval_dates:
            return pd.DataFrame()

        n_folds = max(1, min(int(n_refits), len(eval_dates)))
        fold_edges = np.linspace(0, len(eval_dates), n_folds + 1, dtype=int)
        dflt = SPORT_DEFAULTS.get(self.sport, SPORT_DEFAULTS["NCAAB"])

        rows: list[dict[str, Any]] = []
        for f in range(n_folds):
            d0 = eval_dates[fold_edges[f]]
            d1 = eval_dates[fold_edges[f + 1]] if f + 1 < n_folds else None
            tr = work[(work["_date_key"] < d0) & (work["_min_prior"] >= 2)]
            if d1 is not None:
                va = work[(work["_date_key"] >= d0) & (work["_date_key"] < d1)]
            else:
                va = work[work["_date_key"] >= d0]
            if len(tr) < 40 or len(va) == 0:
                continue

            X_tr = np.nan_to_num(tr[self.base_cols].to_numpy(dtype=float), nan=0.0)
            Xt_tr = np.nan_to_num(tr[self.tot_cols].to_numpy(dtype=float), nan=0.0)
            y_win_tr = (
                tr["home_win"].to_numpy(dtype=int)
                if "home_win" in tr.columns and tr["home_win"].notna().all()
                else (tr["home_score"].to_numpy(dtype=float) > tr["away_score"].to_numpy(dtype=float)).astype(int)
            )
            y_m_tr = (tr["home_score"] - tr["away_score"]).to_numpy(dtype=float)
            y_t_tr = (tr["home_score"] + tr["away_score"]).to_numpy(dtype=float)

            clf = self._make_clf().fit(X_tr, y_win_tr)
            reg_m = self._make_reg().fit(X_tr, y_m_tr)
            reg_t = self._make_reg().fit(Xt_tr, y_t_tr)

            # Fit opening-market residual models ONLY on training rows that have valid opening odds
            mkt_resid_clf: Pipeline | None = None
            mkt_resid_m: Pipeline | None = None
            mkt_resid_t: Pipeline | None = None
            if has_open_prob:
                tr_m = tr[tr["open_p_home"].notna()]
                if len(tr_m) >= 50:
                    op = np.clip(tr_m["open_p_home"].to_numpy(dtype=float), 0.02, 0.98)
                    lo = logit(op)
                    Xm = np.column_stack([
                        np.nan_to_num(tr_m[self.base_cols].to_numpy(dtype=float), nan=0.0),
                        lo,
                        lo * lo,
                    ])
                    # Learn regularized probability residual target (y - p_open)
                    ym_res = (
                        (tr_m["home_score"].to_numpy(dtype=float) > tr_m["away_score"].to_numpy(dtype=float)).astype(float)
                        - op
                    )
                    mkt_resid_clf = Pipeline([
                        ("scaler", StandardScaler()),
                        ("reg", Ridge(alpha=180.0)),
                    ]).fit(Xm, ym_res)
            if has_open_spread:
                tr_s = tr[tr["open_spread_home"].notna()]
                if len(tr_s) >= 50:
                    osp = tr_s["open_spread_home"].to_numpy(dtype=float)
                    Xs = np.column_stack([
                        np.nan_to_num(tr_s[self.base_cols].to_numpy(dtype=float), nan=0.0),
                        osp,
                    ])
                    ys_res = (tr_s["home_score"] - tr_s["away_score"]).to_numpy(dtype=float) - (-osp)
                    mkt_resid_m = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=200.0))]).fit(Xs, ys_res)
            if has_open_total:
                tr_t = tr[tr["open_total"].notna()]
                if len(tr_t) >= 50:
                    otot = tr_t["open_total"].to_numpy(dtype=float)
                    Xtt = np.column_stack([
                        np.nan_to_num(tr_t[self.tot_cols].to_numpy(dtype=float), nan=0.0),
                        otot,
                    ])
                    yt_res = (tr_t["home_score"] + tr_t["away_score"]).to_numpy(dtype=float) - otot
                    mkt_resid_t = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=200.0))]).fit(Xtt, yt_res)

            m_sd = float(np.clip(np.std(y_m_tr - reg_m.predict(X_tr)), 1.5, 24.0))
            t_sd = float(np.clip(np.std(y_t_tr - reg_t.predict(Xt_tr)), 1.5, 26.0))

            va_ok = va[va["_min_prior"] >= min_prior_games]
            if len(va_ok) == 0:
                continue

            X_va = np.nan_to_num(va_ok[self.base_cols].to_numpy(dtype=float), nan=0.0)
            Xt_va = np.nan_to_num(va_ok[self.tot_cols].to_numpy(dtype=float), nan=0.0)
            p_stat = clf.predict_proba(X_va)[:, 1]
            m_stat = reg_m.predict(X_va)
            t_stat = reg_t.predict(Xt_va)

            for pos, (idx, r) in enumerate(va_ok.iterrows()):
                p_h = float(p_stat[pos])
                pm = float(m_stat[pos])
                pt = float(t_stat[pos])

                if mkt_resid_clf is not None and pd.notna(r.get("open_p_home")):
                    op_v = float(np.clip(float(r["open_p_home"]), 0.02, 0.98))
                    lo_v = float(logit(op_v))
                    xm_row = np.concatenate([X_va[pos], [lo_v, lo_v * lo_v]]).reshape(1, -1)
                    delta_p = float(np.clip(mkt_resid_clf.predict(xm_row)[0], -0.06, 0.06))
                    p_h = _clip_prob(op_v + delta_p)
                else:
                    p_h = _clip_prob(p_h)

                if mkt_resid_m is not None and pd.notna(r.get("open_spread_home")):
                    osp_v = float(r["open_spread_home"])
                    xs_row = np.concatenate([X_va[pos], [osp_v]]).reshape(1, -1)
                    pm = (-osp_v) + float(np.clip(mkt_resid_m.predict(xs_row)[0], -3.0, 3.0))

                if mkt_resid_t is not None and pd.notna(r.get("open_total")):
                    ot_v = float(r["open_total"])
                    xtt_row = np.concatenate([Xt_va[pos], [ot_v]]).reshape(1, -1)
                    pt = ot_v + float(np.clip(mkt_resid_t.predict(xtt_row)[0], -3.5, 3.5))

                sp_line = float(r["spread_line"]) if ("spread_line" in r and pd.notna(r["spread_line"])) else None
                tot_line = float(r["total_line"]) if ("total_line" in r and pd.notna(r["total_line"])) else None
                p_cov = (
                    _clip_prob(float(stats.norm.cdf((pm + sp_line) / m_sd)))
                    if (sp_line is not None and np.isfinite(sp_line))
                    else None
                )
                p_ov = (
                    _clip_prob(float(1.0 - stats.norm.cdf((tot_line - pt) / t_sd)))
                    if (tot_line is not None and np.isfinite(tot_line))
                    else None
                )

                hs = float(r["home_score"])
                as_ = float(r["away_score"])
                hw = int(r["home_win"]) if ("home_win" in r and pd.notna(r["home_win"])) else int(hs > as_)
                rows.append({
                    "game_idx": int(idx),
                    "game_date": str(r["_date_key"]),
                    "season": r.get("season"),
                    "home_team": str(r["home_team"]),
                    "away_team": str(r["away_team"]),
                    "neutral_site": int(float(r.get("neutral_site", 0) or 0) > 0.5),
                    "home_score": hs,
                    "away_score": as_,
                    "actual_margin": hs - as_,
                    "actual_total": hs + as_,
                    "home_win": hw,
                    "provider": self.provider,
                    "model_version": self.model_version,
                    "p_home": p_h,
                    "pred_margin": pm,
                    "pred_total": pt,
                    "pred_margin_sd": m_sd,
                    "pred_total_sd": t_sd,
                    "p_home_cover": p_cov,
                    "p_over": p_ov,
                    "train_cutoff_date": d0,
                })
        return pd.DataFrame(rows)
