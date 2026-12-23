"""Antigravity V4.1 — Strictly Causal Multi-Horizon Sparse Regularized Ridge Efficiency Solver.

Computes proprietary opponent-adjusted team Offense, Defense, Net Rating, Pace/Volume,
and Home-Court Advantage strictly chronologically (`game_date < eval_block_date`),
using ONLY raw game outcomes/box/play statistics from the 78M warehouse:
- Zero look-ahead (refits strictly on `game_date < block_start_date`).
- Smooth Huber blowout damping (`cap * tanh(margin / cap)`) so garbage time never warps ratings.
- Exponential recency + season-boundary prior carry (`0.5**(age_days/half_life) * carry**season_gap`).
- Fast sparse SPD normal equations (`(X^T W X + alpha * I) beta = X^T W y` via `scipy.sparse.linalg.spsolve`,
  solving a 730-team D1 basketball system in ~4ms).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve


def _solve_off_def_ridge(
    h_idx: np.ndarray,
    a_idx: np.ndarray,
    is_home_adv: np.ndarray,
    y_home_for: np.ndarray,
    y_away_for: np.ndarray,
    weights: np.ndarray,
    n_teams: int,
    alpha: float,
    margin_cap: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Solve joint Offense / Defense / HCA Ridge:
        home_for ≈ mu + off[h] - def[a] + 0.5 * hca * is_home_adv
        away_for ≈ mu + off[a] - def[h] - 0.5 * hca * is_home_adv
    Returns (off_vec, def_vec, intercept_mu, hca).
    """
    n_g = len(h_idx)
    if n_g < 10 or n_teams < 2:
        return np.zeros(n_teams), np.zeros(n_teams), float(np.nanmean(y_home_for)) if n_g else 0.0, 0.0

    y_h = y_home_for.astype(float).copy()
    y_a = y_away_for.astype(float).copy()
    if margin_cap is not None and margin_cap > 0:
        # Smooth Huber blowout damping on game margin while preserving game total
        raw_m = y_h - y_a
        tot = y_h + y_a
        damp_m = margin_cap * np.tanh(raw_m / margin_cap)
        y_h = 0.5 * (tot + damp_m)
        y_a = 0.5 * (tot - damp_m)

    mu = float(np.average(np.concatenate([y_h, y_a]), weights=np.concatenate([weights, weights])))
    y_all = np.concatenate([y_h - mu, y_a - mu])
    w_all = np.concatenate([weights, weights])

    # Columns: [0..n_teams-1] = off, [n_teams..2*n_teams-1] = def, [2*n_teams] = half_hca
    n_cols = 2 * n_teams + 1
    hca_col = 2 * n_teams
    r_idx = np.arange(2 * n_g, dtype=np.int32)

    rows = np.concatenate([r_idx[:n_g], r_idx[:n_g], r_idx[:n_g], r_idx[n_g:], r_idx[n_g:], r_idx[n_g:]])
    cols = np.concatenate([
        h_idx,
        n_teams + a_idx,
        np.full(n_g, hca_col, dtype=np.int32),
        a_idx,
        n_teams + h_idx,
        np.full(n_g, hca_col, dtype=np.int32),
    ])
    vals = np.concatenate([
        np.ones(n_g),
        -np.ones(n_g),
        0.5 * is_home_adv,
        np.ones(n_g),
        -np.ones(n_g),
        -0.5 * is_home_adv,
    ])
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(2 * n_g, n_cols))
    W = sparse.diags(w_all)
    XtW = X.T @ W
    A = (XtW @ X).tocsc()
    # Regularize team off/def with alpha; light regularization on HCA
    reg = np.full(n_cols, float(alpha), dtype=float)
    reg[hca_col] = min(2.0, float(alpha) * 0.1)
    A = A + sparse.diags(reg, format="csc")
    b = XtW @ y_all
    beta = np.asarray(spsolve(A, b), dtype=float)
    off = beta[:n_teams]
    deff = beta[n_teams : 2 * n_teams]
    # Center offense and defense around zero for clean interpretability
    off = off - float(np.mean(off))
    deff = deff - float(np.mean(deff))
    hca = float(beta[hca_col])
    return off, deff, mu, hca


def _solve_symmetric_ridge(
    h_idx: np.ndarray,
    a_idx: np.ndarray,
    y_game: np.ndarray,
    weights: np.ndarray,
    n_teams: int,
    alpha: float,
) -> Tuple[np.ndarray, float]:
    """Solve symmetric game-level additive Ridge (e.g., Pace/Tempo: y ≈ mu + pace[h] + pace[a])."""
    n_g = len(h_idx)
    if n_g < 10 or n_teams < 2:
        return np.zeros(n_teams), float(np.nanmean(y_game)) if n_g else 0.0
    mu = float(np.average(y_game, weights=weights))
    y_c = y_game - mu
    r_idx = np.arange(n_g, dtype=np.int32)
    rows = np.concatenate([r_idx, r_idx])
    cols = np.concatenate([h_idx, a_idx])
    vals = np.ones(2 * n_g)
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n_g, n_teams))
    W = sparse.diags(weights)
    XtW = X.T @ W
    A = (XtW @ X).tocsc() + sparse.diags(np.full(n_teams, float(alpha)), format="csc")
    beta = np.asarray(spsolve(A, XtW @ y_c), dtype=float)
    beta = beta - float(np.mean(beta))
    return beta, mu


def add_causal_ridge_efficiency(
    games_df: pd.DataFrame,
    *,
    home_val_col: str,
    away_val_col: str,
    pace_col: Optional[str] = None,
    extra_pairs: Optional[Sequence[Tuple[str, str, str, float]]] = None,
    prefix: str = "ridge",
    alpha_long: float = 12.0,
    alpha_short: float = 18.0,
    half_life_long: float = 55.0,
    half_life_short: float = 16.0,
    season_carry: float = 0.45,
    margin_cap: Optional[float] = 22.0,
    refit_days: int = 5,
    window_seasons: int = 2,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Attach strictly causal multi-horizon opponent-adjusted Ridge ratings to `games_df`.

    For every game date block `[d0, d0 + refit_days)`, solves Ridge ONLY on games with
    `game_date < d0` (zero look-ahead!). Also returns `latest_team_ridge_states` fitted on
    all completed rows in `games_df` for live pregame inference.
    """
    df = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    n = len(df)
    if n == 0:
        return df, {}

    teams = sorted(set(df["home_team"].astype(str)).union(set(df["away_team"].astype(str))))
    t2i = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)

    h_arr = np.array([t2i[str(t)] for t in df["home_team"]], dtype=np.int32)
    a_arr = np.array([t2i[str(t)] for t in df["away_team"]], dtype=np.int32)
    dt_ord = pd.to_datetime(df["game_date"]).astype("int64").values // 86_400_000_000_000
    sea_arr = df["season"].astype(int).values
    is_neut = df["is_neutral"].astype(float).values if "is_neutral" in df.columns else np.zeros(n)
    is_hadv = 1.0 - is_neut

    yh_all = pd.to_numeric(df[home_val_col], errors="coerce").values.astype(float)
    ya_all = pd.to_numeric(df[away_val_col], errors="coerce").values.astype(float)
    valid_main = np.isfinite(yh_all) & np.isfinite(ya_all)

    pace_all = pd.to_numeric(df[pace_col], errors="coerce").values.astype(float) if (pace_col and pace_col in df.columns) else None

    # Output feature arrays
    out: Dict[str, np.ndarray] = {
        f"{prefix}_off_h": np.zeros(n),
        f"{prefix}_def_h": np.zeros(n),
        f"{prefix}_off_a": np.zeros(n),
        f"{prefix}_def_a": np.zeros(n),
        f"{prefix}_net_diff": np.zeros(n),
        f"{prefix}_exp_margin": np.zeros(n),
        f"{prefix}_exp_total": np.full(n, np.nan),
        f"{prefix}_hca": np.zeros(n),
        f"{prefix}_short_net_diff": np.zeros(n),
        f"{prefix}_momentum_diff": np.zeros(n),
    }
    if pace_all is not None:
        out[f"{prefix}_pace_h"] = np.zeros(n)
        out[f"{prefix}_pace_a"] = np.zeros(n)
        out[f"{prefix}_exp_pace"] = np.full(n, np.nan)

    extra_data: List[Tuple[str, np.ndarray, np.ndarray, float]] = []
    for name, hc, ac, alp in (extra_pairs or []):
        if hc in df.columns and ac in df.columns:
            xh = pd.to_numeric(df[hc], errors="coerce").values.astype(float)
            xa = pd.to_numeric(df[ac], errors="coerce").values.astype(float)
            extra_data.append((name, xh, xa, alp))
            out[f"{prefix}_{name}_off_h"] = np.zeros(n)
            out[f"{prefix}_{name}_def_h"] = np.zeros(n)
            out[f"{prefix}_{name}_off_a"] = np.zeros(n)
            out[f"{prefix}_{name}_def_a"] = np.zeros(n)
            out[f"{prefix}_{name}_net_diff"] = np.zeros(n)

    uniq_days = np.unique(dt_ord)
    # Build refit blocks of `refit_days` calendar days
    blocks: List[Tuple[int, int]] = []
    i = 0
    while i < len(uniq_days):
        d0 = int(uniq_days[i])
        d1 = d0 + int(max(1, refit_days))
        blocks.append((d0, d1))
        while i < len(uniq_days) and uniq_days[i] < d1:
            i += 1

    def _fit_at_cutoff(cutoff_day: int, cur_season: int) -> Dict[str, object]:
        # Strictly prior dates: dt_ord < cutoff_day, bounded to last `window_seasons` seasons
        m_hist = (dt_ord < cutoff_day) & valid_main & (sea_arr >= cur_season - window_seasons)
        if m_hist.sum() < 15:
            return {}
        age = np.maximum(0.0, float(cutoff_day) - dt_ord[m_hist].astype(float))
        sgap = np.maximum(0, cur_season - sea_arr[m_hist])
        w_long = (0.5 ** (age / half_life_long)) * (season_carry ** sgap)
        off_l, def_l, mu_l, hca_l = _solve_off_def_ridge(
            h_arr[m_hist], a_arr[m_hist], is_hadv[m_hist],
            yh_all[m_hist], ya_all[m_hist], w_long, n_t, alpha_long, margin_cap=margin_cap,
        )

        # Short-window current-season Ridge (captures hot/cold form & mid-season lineup shifts)
        m_sh = (dt_ord < cutoff_day) & valid_main & (sea_arr == cur_season)
        if m_sh.sum() >= 25:
            age_s = np.maximum(0.0, float(cutoff_day) - dt_ord[m_sh].astype(float))
            w_sh = 0.5 ** (age_s / half_life_short)
            off_s, def_s, _, _ = _solve_off_def_ridge(
                h_arr[m_sh], a_arr[m_sh], is_hadv[m_sh],
                yh_all[m_sh], ya_all[m_sh], w_sh, n_t, alpha_short, margin_cap=margin_cap,
            )
        else:
            off_s, def_s = off_l, def_l

        res: Dict[str, object] = {
            "off_l": off_l, "def_l": def_l, "mu_l": mu_l, "hca_l": hca_l,
            "off_s": off_s, "def_s": def_s,
        }
        if pace_all is not None:
            mp = m_hist & np.isfinite(pace_all)
            if mp.sum() >= 15:
                age_p = np.maximum(0.0, float(cutoff_day) - dt_ord[mp].astype(float))
                sgap_p = np.maximum(0, cur_season - sea_arr[mp])
                wp = (0.5 ** (age_p / half_life_long)) * (season_carry ** sgap_p)
                pv, pmu = _solve_symmetric_ridge(h_arr[mp], a_arr[mp], pace_all[mp], wp, n_t, alpha_long)
                res["pace"] = pv
                res["pace_mu"] = pmu

        ex_res: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for name, xh, xa, alp in extra_data:
            me = m_hist & np.isfinite(xh) & np.isfinite(xa)
            if me.sum() >= 20:
                age_e = np.maximum(0.0, float(cutoff_day) - dt_ord[me].astype(float))
                sgap_e = np.maximum(0, cur_season - sea_arr[me])
                we = (0.5 ** (age_e / half_life_long)) * (season_carry ** sgap_e)
                eo, ed, _, _ = _solve_off_def_ridge(
                    h_arr[me], a_arr[me], is_hadv[me],
                    xh[me], xa[me], we, n_t, alp, margin_cap=None,
                )
                ex_res[name] = (eo, ed)
        res["extras"] = ex_res
        return res

    for d0, d1 in blocks:
        eval_mask = (dt_ord >= d0) & (dt_ord < d1)
        if not eval_mask.any():
            continue
        cur_sea = int(sea_arr[eval_mask][-1])
        sol = _fit_at_cutoff(d0, cur_sea)
        if not sol:
            continue
        idx = np.where(eval_mask)[0]
        hi, ai = h_arr[idx], a_arr[idx]
        off_l: np.ndarray = sol["off_l"]  # type: ignore[assignment]
        def_l: np.ndarray = sol["def_l"]  # type: ignore[assignment]
        off_s: np.ndarray = sol["off_s"]  # type: ignore[assignment]
        def_s: np.ndarray = sol["def_s"]  # type: ignore[assignment]
        mu_l = float(sol["mu_l"])  # type: ignore[arg-type]
        hca_l = float(sol["hca_l"])  # type: ignore[arg-type]

        out[f"{prefix}_off_h"][idx] = off_l[hi]
        out[f"{prefix}_def_h"][idx] = def_l[hi]
        out[f"{prefix}_off_a"][idx] = off_l[ai]
        out[f"{prefix}_def_a"][idx] = def_l[ai]
        net_l_diff = (off_l[hi] + def_l[hi]) - (off_l[ai] + def_l[ai])
        net_s_diff = (off_s[hi] + def_s[hi]) - (off_s[ai] + def_s[ai])
        out[f"{prefix}_net_diff"][idx] = net_l_diff
        out[f"{prefix}_short_net_diff"][idx] = net_s_diff
        out[f"{prefix}_momentum_diff"][idx] = net_s_diff - net_l_diff
        out[f"{prefix}_hca"][idx] = hca_l * is_hadv[idx]
        out[f"{prefix}_exp_margin"][idx] = net_l_diff + hca_l * is_hadv[idx]
        out[f"{prefix}_exp_total"][idx] = 2.0 * mu_l + (off_l[hi] - def_l[ai]) + (off_l[ai] - def_l[hi])

        if "pace" in sol:
            pv: np.ndarray = sol["pace"]  # type: ignore[assignment]
            pmu = float(sol["pace_mu"])  # type: ignore[arg-type]
            out[f"{prefix}_pace_h"][idx] = pv[hi]
            out[f"{prefix}_pace_a"][idx] = pv[ai]
            out[f"{prefix}_exp_pace"][idx] = pmu + pv[hi] + pv[ai]

        ex_res: Dict[str, Tuple[np.ndarray, np.ndarray]] = sol.get("extras", {})  # type: ignore[assignment]
        for name, (eo, ed) in ex_res.items():
            out[f"{prefix}_{name}_off_h"][idx] = eo[hi]
            out[f"{prefix}_{name}_def_h"][idx] = ed[hi]
            out[f"{prefix}_{name}_off_a"][idx] = eo[ai]
            out[f"{prefix}_{name}_def_a"][idx] = ed[ai]
            out[f"{prefix}_{name}_net_diff"][idx] = (eo[hi] + ed[hi]) - (eo[ai] + ed[ai])

    for k, v in out.items():
        df[k] = v

    # Compute latest live state strictly using all rows <= max_date (cutoff = max_date + 1)
    latest_sol = _fit_at_cutoff(int(dt_ord.max()) + 1, int(sea_arr.max()))
    latest_states: Dict[str, Dict[str, float]] = {}
    if latest_sol:
        off_l = latest_sol["off_l"]  # type: ignore[assignment]
        def_l = latest_sol["def_l"]  # type: ignore[assignment]
        off_s = latest_sol["off_s"]  # type: ignore[assignment]
        def_s = latest_sol["def_s"]  # type: ignore[assignment]
        pv = latest_sol.get("pace")  # type: ignore[assignment]
        ex_res = latest_sol.get("extras", {})  # type: ignore[assignment]
        meta_globals = {
            f"_{prefix}_mu": float(latest_sol["mu_l"]),  # type: ignore[arg-type]
            f"_{prefix}_hca": float(latest_sol["hca_l"]),  # type: ignore[arg-type]
            f"_{prefix}_pace_mu": float(latest_sol.get("pace_mu", 0.0)),  # type: ignore[arg-type]
        }
        for t, ti in t2i.items():
            rec: Dict[str, float] = {
                f"{prefix}_off": float(off_l[ti]),
                f"{prefix}_def": float(def_l[ti]),
                f"{prefix}_net": float(off_l[ti] + def_l[ti]),
                f"{prefix}_short_net": float(off_s[ti] + def_s[ti]),
            }
            if pv is not None:
                rec[f"{prefix}_pace"] = float(pv[ti])
            for name, (eo, ed) in ex_res.items():
                rec[f"{prefix}_{name}_off"] = float(eo[ti])
                rec[f"{prefix}_{name}_def"] = float(ed[ti])
                rec[f"{prefix}_{name}_net"] = float(eo[ti] + ed[ti])
            rec.update(meta_globals)
            latest_states[t] = rec

    return df, latest_states
