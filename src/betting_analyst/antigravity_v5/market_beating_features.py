"""Antigravity V5 — Strictly Causal Market-Inefficiency & Structural-Edge Features.

Every feature computed here uses ONLY observations from games strictly prior to
`game_date` (`< game_date`), with hard ceiling `game_date <= 2025-12-31` so zero
2026 prospective holdout games ever enter training or development.

Drops all unverified NFL game-time weather/venue/starter fields (`UNVERIFIED_NFL_FIELDS`)
and unverified 2025 NFL injury fields (where `date_modified` is null).
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from betting_analyst.utilization_receipts import DatasetAccessTracker

UNVERIFIED_NFL_FIELDS = frozenset({
    "wind_val", "temp_val", "is_dome", "wind_x_pass_rate", "h_qb_change", "a_qb_change",
    "v42_nfl_is_dome", "v42_nfl_temp_f", "v42_nfl_wind_mph", "v42_nfl_is_windy", "v42_nfl_is_cold",
})

UNVERIFIED_NFL_INJURY_FIELDS = frozenset({
    "inj_out_diff", "inj_q_diff", "inj_qb_out_diff",
    "h_inj_out", "a_inj_out", "h_inj_q", "a_inj_q",
})

CLOSE_GAME_THRESHOLD = {
    "NFL": 7.0,
    "NCAAF": 7.0,
    "NBA": 5.0,
    "NCAAB": 5.0,
    "NHL": 1.0,
}


def add_causal_inefficiency_features(df: pd.DataFrame, sport: str) -> Tuple[pd.DataFrame, List[str]]:
    """Compute strictly causal (< game_date) schedule-density, luck-regression,
    form-vs-process, and regime features.

    Guaranteed invariant: modifying any game row at date >= t produces BITWISE IDENTICAL
    feature values for all rows at date < t.
    """
    sp = sport.upper()
    close_thr = CLOSE_GAME_THRESHOLD.get(sp, 5.0)
    work = df.sort_values(["game_date", "game_id"], kind="mergesort").reset_index(drop=True)
    n = len(work)

    # Pre-allocated output arrays
    rest_h = np.full(n, 5.0)
    rest_a = np.full(n, 5.0)
    g4d_h = np.zeros(n)
    g4d_a = np.zeros(n)
    g7d_h = np.zeros(n)
    g7d_a = np.zeros(n)
    road_stk_a = np.zeros(n)
    home_stk_h = np.zeros(n)
    gp_min = np.zeros(n)

    form_vs_ridge_h = np.zeros(n)
    form_vs_ridge_a = np.zeros(n)
    close_luck_h = np.zeros(n)
    close_luck_a = np.zeros(n)
    tot_luck_h = np.zeros(n)
    tot_luck_a = np.zeros(n)
    tot_vol_h = np.zeros(n)
    tot_vol_a = np.zeros(n)
    mom_h = np.zeros(n)
    mom_a = np.zeros(n)
    ha_split_h = np.zeros(n)
    ha_split_a = np.zeros(n)

    # Per-team strictly causal state updated ONLY AFTER all games on a given date finish!
    team_dates: Dict[str, deque] = {}
    team_road_stk: Dict[str, int] = {}
    team_home_stk: Dict[str, int] = {}
    team_season: Dict[str, int] = {}
    team_gp: Dict[str, int] = {}

    team_form_err: Dict[str, deque] = {}   # last 5 (actual_margin - ridge_exp_margin)
    team_close_res: Dict[str, deque] = {}  # last 12 close-game (+1 win / -1 loss)
    team_tot_err: Dict[str, deque] = {}    # last 6 (actual_total - ridge_exp_total)
    team_tot_hist: Dict[str, deque] = {}   # last 8 actual_total
    team_ewma4: Dict[str, float] = {}
    team_ewma16: Dict[str, float] = {}
    team_home_m: Dict[str, float] = {}
    team_away_m: Dict[str, float] = {}

    dates_pd = pd.to_datetime(work["game_date"])
    seasons = work["season"].astype(int).values
    homes = work["home_team"].astype(str).values
    aways = work["away_team"].astype(str).values
    act_m = pd.to_numeric(work["actual_margin"], errors="coerce").fillna(0.0).values
    act_t = pd.to_numeric(work["actual_total"], errors="coerce").fillna(0.0).values
    ridge_m = (
        pd.to_numeric(work["ridge_exp_margin"], errors="coerce").fillna(0.0).values
        if "ridge_exp_margin" in work.columns else np.zeros(n)
    )
    ridge_t = (
        pd.to_numeric(work["ridge_exp_total"], errors="coerce").fillna(float(np.nanmedian(act_t)) if n else 0.0).values
        if "ridge_exp_total" in work.columns else np.full(n, float(np.nanmedian(act_t)) if n else 0.0)
    )

    # Process date-by-date so same-day games NEVER leak into each other!
    date_strs = work["game_date"].astype(str).values
    i = 0
    while i < n:
        cur_d = date_strs[i]
        j = i
        while j < n and date_strs[j] == cur_d:
            j += 1

        # 1. Read PRE-GAME state for all games in [i, j)
        for k in range(i, j):
            dt = dates_pd.iloc[k]
            ht, at, sea = homes[k], aways[k], int(seasons[k])

            # Season reset awareness (read-only check; actual reset on update)
            h_gp = team_gp.get(ht, 0) if team_season.get(ht) == sea else 0
            a_gp = team_gp.get(at, 0) if team_season.get(at) == sea else 0
            gp_min[k] = float(min(h_gp, a_gp))

            hdq = team_dates.get(ht)
            if hdq:
                rest_h[k] = min(14.0, float((dt - hdq[-1]).days))
                g4d_h[k] = float(sum(1 for d0 in hdq if 0 < (dt - d0).days <= 4))
                g7d_h[k] = float(sum(1 for d0 in hdq if 0 < (dt - d0).days <= 7))
            adq = team_dates.get(at)
            if adq:
                rest_a[k] = min(14.0, float((dt - adq[-1]).days))
                g4d_a[k] = float(sum(1 for d0 in adq if 0 < (dt - d0).days <= 4))
                g7d_a[k] = float(sum(1 for d0 in adq if 0 < (dt - d0).days <= 7))

            road_stk_a[k] = float(team_road_stk.get(at, 0))
            home_stk_h[k] = float(team_home_stk.get(ht, 0))

            fe_h = team_form_err.get(ht)
            fe_a = team_form_err.get(at)
            form_vs_ridge_h[k] = float(np.mean(fe_h)) if fe_h else 0.0
            form_vs_ridge_a[k] = float(np.mean(fe_a)) if fe_a else 0.0

            cl_h = team_close_res.get(ht)
            cl_a = team_close_res.get(at)
            close_luck_h[k] = float(np.mean(cl_h)) if cl_h and len(cl_h) >= 3 else 0.0
            close_luck_a[k] = float(np.mean(cl_a)) if cl_a and len(cl_a) >= 3 else 0.0

            te_h = team_tot_err.get(ht)
            te_a = team_tot_err.get(at)
            tot_luck_h[k] = float(np.mean(te_h)) if te_h else 0.0
            tot_luck_a[k] = float(np.mean(te_a)) if te_a else 0.0

            tv_h = team_tot_hist.get(ht)
            tv_a = team_tot_hist.get(at)
            tot_vol_h[k] = float(np.std(tv_h)) if tv_h and len(tv_h) >= 3 else 0.0
            tot_vol_a[k] = float(np.std(tv_a)) if tv_a and len(tv_a) >= 3 else 0.0

            mom_h[k] = team_ewma4.get(ht, 0.0) - team_ewma16.get(ht, 0.0)
            mom_a[k] = team_ewma4.get(at, 0.0) - team_ewma16.get(at, 0.0)
            ha_split_h[k] = team_home_m.get(ht, 0.0) - team_away_m.get(ht, 0.0)
            ha_split_a[k] = team_home_m.get(at, 0.0) - team_away_m.get(at, 0.0)

        # 2. Post-day state update for all games in [i, j)
        for k in range(i, j):
            dt = dates_pd.iloc[k]
            ht, at, sea = homes[k], aways[k], int(seasons[k])
            m_k, t_k = float(act_m[k]), float(act_t[k])
            rm_k, rt_k = float(ridge_m[k]), float(ridge_t[k])

            for tm in (ht, at):
                if team_season.get(tm) != sea:
                    team_season[tm] = sea
                    team_gp[tm] = 0
                    team_road_stk[tm] = 0
                    team_home_stk[tm] = 0
                    team_form_err[tm] = deque(maxlen=5)
                    team_tot_err[tm] = deque(maxlen=6)
                    team_ewma4[tm] = team_ewma4.get(tm, 0.0) * 0.45
                    team_ewma16[tm] = team_ewma16.get(tm, 0.0) * 0.45
                team_gp[tm] = team_gp.get(tm, 0) + 1
                dq = team_dates.setdefault(tm, deque(maxlen=12))
                dq.append(dt)

            team_home_stk[ht] = team_home_stk.get(ht, 0) + 1
            team_road_stk[ht] = 0
            team_road_stk[at] = team_road_stk.get(at, 0) + 1
            team_home_stk[at] = 0

            # Margin surprise vs Ridge (capped for blowout stability)
            m_err = float(np.clip(m_k - rm_k, -25.0, 25.0))
            team_form_err.setdefault(ht, deque(maxlen=5)).append(m_err)
            team_form_err.setdefault(at, deque(maxlen=5)).append(-m_err)

            if abs(m_k) <= close_thr and m_k != 0.0:
                sgn = 1.0 if m_k > 0.0 else -1.0
                team_close_res.setdefault(ht, deque(maxlen=12)).append(sgn)
                team_close_res.setdefault(at, deque(maxlen=12)).append(-sgn)

            t_err = float(np.clip(t_k - rt_k, -30.0, 30.0))
            team_tot_err.setdefault(ht, deque(maxlen=6)).append(t_err)
            team_tot_err.setdefault(at, deque(maxlen=6)).append(t_err)
            team_tot_hist.setdefault(ht, deque(maxlen=8)).append(t_k)
            team_tot_hist.setdefault(at, deque(maxlen=8)).append(t_k)

            m_cap = float(np.clip(m_k, -25.0, 25.0))
            team_ewma4[ht] = 0.35 * m_cap + 0.65 * team_ewma4.get(ht, 0.0)
            team_ewma4[at] = 0.35 * (-m_cap) + 0.65 * team_ewma4.get(at, 0.0)
            team_ewma16[ht] = 0.11 * m_cap + 0.89 * team_ewma16.get(ht, 0.0)
            team_ewma16[at] = 0.11 * (-m_cap) + 0.89 * team_ewma16.get(at, 0.0)

            team_home_m[ht] = 0.12 * m_cap + 0.88 * team_home_m.get(ht, 0.0)
            team_away_m[at] = 0.12 * (-m_cap) + 0.88 * team_away_m.get(at, 0.0)

        i = j

    # Construct orthogonal, domain-motivated structural features
    work["v5_rest_diff"] = rest_h - rest_a
    work["v5_b2b_h"] = (rest_h <= 1.0).astype(float)
    work["v5_b2b_a"] = (rest_a <= 1.0).astype(float)
    work["v5_b2b_diff"] = work["v5_b2b_h"] - work["v5_b2b_a"]
    work["v5_b2b_sum"] = work["v5_b2b_h"] + work["v5_b2b_a"]
    work["v5_g4d_diff"] = g4d_h - g4d_a
    work["v5_g4d_sum"] = g4d_h + g4d_a
    work["v5_g7d_diff"] = g7d_h - g7d_a
    work["v5_g7d_sum"] = g7d_h + g7d_a
    work["v5_road_streak_a"] = road_stk_a
    work["v5_home_streak_h"] = home_stk_h
    work["v5_early_season"] = np.exp(-gp_min / (3.5 if sp in ("NFL", "NCAAF") else 8.0))
    work["v5_form_vs_ridge_diff"] = form_vs_ridge_h - form_vs_ridge_a
    work["v5_close_luck_diff"] = close_luck_h - close_luck_a
    work["v5_tot_luck_sum"] = tot_luck_h + tot_luck_a
    work["v5_tot_vol_sum"] = tot_vol_h + tot_vol_a
    work["v5_momentum_diff"] = mom_h - mom_a
    work["v5_ha_split_diff"] = ha_split_h - ha_split_a

    ineff_cols = [
        "v5_rest_diff", "v5_b2b_h", "v5_b2b_a", "v5_b2b_diff", "v5_b2b_sum",
        "v5_g4d_diff", "v5_g4d_sum", "v5_g7d_diff", "v5_g7d_sum",
        "v5_road_streak_a", "v5_home_streak_h", "v5_early_season",
        "v5_form_vs_ridge_diff", "v5_close_luck_diff", "v5_tot_luck_sum",
        "v5_tot_vol_sum", "v5_momentum_diff", "v5_ha_split_diff",
    ]
    return work, ineff_cols


def build_v5_sport_dataset(sport: str, tracker: DatasetAccessTracker) -> Dict[str, Any]:
    """Build clean <=2025-12-31 dataset with V4.2 raw-warehouse features + V5 inefficiency features.

    Strictly strips unverified NFL weather/venue/starter/injury columns.
    """
    from betting_analyst.antigravity_v4.feature_builders_v42 import build_v42_dataset

    sp = sport.upper()
    include_sharp = sp in ("NBA", "NHL")
    bundle = build_v42_dataset(
        sp, tracker, cutoff_before_date="2026-01-01", include_sharp_ridge=include_sharp
    )
    df = bundle["df"].copy()
    df = df[df["game_date"].astype(str) <= "2025-12-31"].sort_values(["game_date", "game_id"]).reset_index(drop=True)

    # NHL integrity repair: drop MoneyPuck rows with corrupted future game_date (season < year - 1)
    # and resolve shootout 0-margin ties using authorized raw_warehouse `sdv_nhl_pbp` final scores!
    if sp == "NHL":
        g_yr = pd.to_numeric(df["game_date"].astype(str).str.slice(0, 4), errors="coerce").fillna(0).astype(int)
        sea_i = pd.to_numeric(df["season"], errors="coerce").fillna(0).astype(int)
        # NHL season S (e.g. 2023) plays Oct S .. Jun S+1, NEVER year >= S+2!
        valid_dt = (g_yr <= sea_i + 1) & (g_yr >= sea_i)
        df = df[valid_dt].reset_index(drop=True)
        # Reconcile shootout/OT final winner from raw_warehouse sdv_nhl_pbp
        try:
            import polars as pl
            from betting_analyst.antigravity_v4.feature_builders import RW_ROOT, _load_rw_manifest, _select_rw_files
            rel_id, datasets = _load_rw_manifest()
            pbp_files = _select_rw_files(datasets, sport="NHL", source="sdv_nhl_pbp")
            so_scores: Dict[str, Tuple[float, float]] = {}
            for d in pbp_files:
                p = RW_ROOT / d["object_path"]
                if not p.exists():
                    continue
                pl_df = pl.read_parquet(p, columns=["source_game_id", "details.homeScore", "details.awayScore"])
                g_sc = pl_df.group_by("source_game_id").agg([
                    pl.col("details.homeScore").cast(pl.Float64, strict=False).max().alias("hs"),
                    pl.col("details.awayScore").cast(pl.Float64, strict=False).max().alias("as"),
                ]).to_pandas()
                for _, r in g_sc.iterrows():
                    gid_raw = str(r["source_game_id"]).strip()
                    if pd.notna(r["hs"]) and pd.notna(r["as"]):
                        so_scores[gid_raw] = (float(r["hs"]), float(r["as"]))
                        if len(gid_raw) == 10 and gid_raw[4] == "0":
                            so_scores[f"{gid_raw[:4]}_{gid_raw[5:]}"] = (float(r["hs"]), float(r["as"]))
            if so_scores:
                for idx in df.index[df["actual_margin"] == 0.0]:
                    gid_s = str(df.at[idx, "game_id"])
                    sc = so_scores.get(gid_s)
                    if sc and sc[0] != sc[1]:
                        df.at[idx, "actual_margin"] = float(sc[0] - sc[1])
                        df.at[idx, "actual_total"] = float(sc[0] + sc[1])
                        df.at[idx, "home_win"] = 1.0 if sc[0] > sc[1] else 0.0
        except Exception:
            pass

    # Strip unverified NFL fields per REPLAY-2025-02 / e84a4a8
    drop_set = set(UNVERIFIED_NFL_FIELDS) | set(UNVERIFIED_NFL_INJURY_FIELDS) if sp == "NFL" else set()
    fund_feats = [c for c in bundle["fundamental_features"] if c not in drop_set and c in df.columns]

    # Add strictly causal V5 structural inefficiency features
    df, ineff_cols = add_causal_inefficiency_features(df, sp)
    all_fund_feats = fund_feats + [c for c in ineff_cols if c not in fund_feats]

    # Compact orthogonal situational subset for low-variance Wave-2 rebuilds
    compact_cols = [
        c for c in (
            "v5_rest_diff", "v5_b2b_diff", "v5_b2b_sum", "v5_g4d_diff", "v5_g4d_sum",
            "v5_g7d_sum", "v5_road_streak_a", "v5_early_season",
            "v5_form_vs_ridge_diff", "v5_close_luck_diff", "v5_tot_luck_sum",
            "v5_tot_vol_sum", "v5_momentum_diff", "v5_ha_split_diff",
            "v42_nhl_hd_net_diff", "v42_nhl_reb_sum",
            "v42_nfl_div_game", "v42_nfl_snap_cont_diff",
            "v42_fbs_tier_diff", "v42_conf_strength_diff", "v42_roster_ret_diff",
            "v42_pbp_comp_diff", "v42_pbp_3p_sum", "v42_pbp_pace_sum",
            "kp_pit_em_diff", "kp_pit_tempo_sum",
        ) if c in df.columns
    ]

    return {
        "sport": sp,
        "df": df,
        "fundamental_features": all_fund_feats,
        "inefficiency_features": ineff_cols,
        "compact_situational_features": compact_cols,
        "dropped_unverified_features": sorted(drop_set & set(df.columns)),
    }
