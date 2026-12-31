#!/usr/bin/env python3
"""Independent, Reproducible Validation Script:
   1. Full-Ledger 3-Agent Prospective Evaluation (Antigravity, Claude, Codex) across ALL 7 slices
      (zero 5,000-record truncation; CLV, Calibration ECE, Brier, Log Loss, ROI, Max Drawdown,
      Unique Games, Game-Clustered 95% CIs) + non-mutating revalidation of Codex INVALID_FEE plays.
   2. Complete 3-Sport (NBA + NCAAB + NFL) 6-Year (2021-2026) Raw-Parquet Backtest Reproduction
      using the SINGLE authoritative Polymarket US API taker fee curve (`exchange_fees.py`, Theta=0.0695).
   3. Strict Pregame-Clean NFL Ablation (zero hindsight QB, zero realized game-time weather).
   4. Explicit distinction between Real Pinnacle T-6h Odds vs SYNTHETIC Pinnacle-derived PM US
      Taker/Maker simulations (NEVER represented as real historical Polymarket US quotes).

Strictly read-only (refuses POLYMARKET_LIVE_TRADING=1).
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import pathlib
import sys
from typing import Any, Dict, List

if os.environ.get("POLYMARKET_LIVE_TRADING") == "1":
    raise SystemExit("REFUSED: POLYMARKET_LIVE_TRADING=1 (strictly read-only validation script)")

REPO_SRC = pathlib.Path(__file__).resolve().parents[2] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import numpy as np
import pandas as pd
from scipy.stats import norm

from betting_analyst.agent_views import (
    _summarize_play_slice,
    build_six_category_records,
    dedup_chronological_first,
    load_full_enriched_plays,
)
from betting_analyst.exchange_fees import (
    PM_US_API_TAKER_THETA,
    pm_us_fee_schedule_metadata,
    pm_us_taker_fee_array,
    revalidate_fee_quarantined_record,
)


def _logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(c / (1.0 - c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _mix_over(mu_reg, p_ot, ot_add, sig_reg, sig_ot, line):
    p_reg = 1.0 - norm.cdf((line - mu_reg) / np.clip(sig_reg, 4.0, 40.0))
    p_ot_ov = 1.0 - norm.cdf((line - (mu_reg + ot_add)) / np.clip(sig_ot, 4.0, 45.0))
    return np.clip((1.0 - p_ot) * p_reg + p_ot * p_ot_ov, 0.01, 0.99)


def _nfl_emp_cover_prob(p_margin: float, home_spread: float, sig_m: float, margin_hist: Dict[str, int], margin_mean: float) -> float:
    if margin_hist:
        win_w = 0.0
        loss_w = 0.0
        for k_str, cnt in margin_hist.items():
            if cnt <= 0:
                continue
            sim_m = round(float(p_margin) + (float(k_str) - float(margin_mean)))
            diff = sim_m + float(home_spread)
            if diff > 1e-9:
                win_w += cnt
            elif diff < -1e-9:
                loss_w += cnt
        if (win_w + loss_w) > 0.0:
            return max(0.02, min(0.98, win_w / (win_w + loss_w)))
    return max(0.02, min(0.98, float(norm.cdf((float(p_margin) + float(home_spread)) / max(float(sig_m), 9.0)))))


def audit_all_three_agents_full_ledger(data_root: pathlib.Path) -> Dict[str, Any]:
    """Full immutable ledger evaluation across Antigravity, Claude, and Codex (zero 5k cap)."""
    full_rows, src = load_full_enriched_plays(data_root=data_root)
    out: Dict[str, Any] = {
        "ledger_source": src,
        "total_immutable_records": len(full_rows),
        "truncated": False,
        "fee_schedule": pm_us_fee_schedule_metadata(),
        "agents": {},
    }
    for ag in ("antigravity", "claude", "codex", "all"):
        six = build_six_category_records(
            paper_payload={"counts": {"total_forecasts_recorded": 0}, "plays": []},
            data_root=data_root,
            agent_filter=ag,
            offset=0,
            limit=50,
        )
        ag_rows = [
            r for r in full_rows
            if ag == "all" or str(r.get("provider") or r.get("agent") or "").lower() == ag
        ]
        # Model-level breakdown on pregame-valid rows (strict pregame check)
        by_mv: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in ag_rows:
            if r.get("pregame_valid") is True and not (r.get("flags") or r.get("exclusion_reasons")):
                by_mv[str(r.get("model_version"))].append(r)

        # Codex INVALID_FEE reconstructed revalidation (non-mutating, never auto-qualified)
        inv_fee_reval_summary = None
        if ag in ("codex", "all"):
            inv_rows = [
                r for r in ag_rows
                if "INVALID_FEE" in (list(r.get("flags") or []) + list(r.get("exclusion_reasons") or []))
            ]
            revals = [revalidate_fee_quarantined_record(r) for r in inv_rows]
            passed = [x for x in revals if x["revalidation_passed"]]
            settled_p = [x for x in passed if x["current_status"] in ("WON", "LOST", "PUSH", "VOID")]
            w_p = sum(1 for x in settled_p if x["current_status"] == "WON")
            l_p = sum(1 for x in settled_p if x["current_status"] == "LOST")
            u_p = sum(float(x["recalculated_units_pnl"] or 0.0) for x in settled_p)
            fail_cnt: collections.Counter[str] = collections.Counter()
            for x in revals:
                if not x["revalidation_passed"]:
                    for f in x["revalidation_failures"]:
                        fail_cnt[f] += 1
            inv_fee_reval_summary = {
                "total_invalid_fee_records": len(inv_rows),
                "revalidation_passed_all_conditions": len(passed),
                "revalidation_passed_open": len(passed) - len(settled_p),
                "revalidation_passed_settled": len(settled_p),
                "revalidation_passed_wins": w_p,
                "revalidation_passed_losses": l_p,
                "revalidation_passed_recalc_units": round(u_p, 2),
                "still_rejected_count": len(inv_rows) - len(passed),
                "still_rejected_reasons": dict(fail_cnt),
                "original_records_preserved_immutable": True,
                "auto_qualified": False,
            }

        out["agents"][ag] = {
            "total_records": len(ag_rows),
            "lifecycle_counts": six["registry_policy"]["lifecycle_counts"],
            "seven_slice_evaluation": six["seven_slice_evaluation"],
            "frozen_6yr_prospective_summary": six["qualified_paper_plays"]["frozen_6yr_prospective_summary"],
            "strict_movement_challengers_summary": six["experimental_models"]["strict_movement_challengers_summary"],
            "quarantine_exclusion_reasons": six["quarantined_predictions"]["exclusion_reason_counts"],
            "invalid_fee_revalidation": inv_fee_reval_summary,
            "pregame_clean_by_model_version": {
                mv: _summarize_play_slice(rows, compute_ci=False)
                for mv, rows in sorted(by_mv.items(), key=lambda x: -len(x[1]))
            },
        }
    return out


def _eval_parquet_slice(
    df_all: pd.DataFrame,
    mkt: str,
    hz: str,
    raw_fn,
    *,
    shrink: float,
    thr: float,
    min_p: float,
    max_p: float,
    stm_min: float | None,
    max_abs_line: float | None = None,
    min_prior_g: int | None = None,
    max_edge: float = 0.25,
    extra_fn=None,
    strict_move: bool = False,
) -> Dict[str, Any]:
    from betting_analyst.strict_movement import STRICT_24H_HORIZON_CONTRACT

    sub = df_all[(df_all["horizon"] == hz) & (df_all["mkt"] == mkt)].copy()
    t_req = pd.to_datetime(sub["requested_time_utc"], utc=True, errors="coerce")
    t_st = pd.to_datetime(sub["scheduled_start_utc"], utc=True, errors="coerce")
    sub = sub[t_req.notna() & t_st.notna() & (t_req < t_st)].copy()

    h24_base = df_all[(df_all["horizon"] == "24h") & (df_all["mkt"] == mkt)][
        ["event_id", "ref_power_a", "ref_line", "requested_time_utc", "scheduled_start_utc"]
    ].copy()
    if strict_move:
        # Identical quote-selection rule to live prospective strict_movement:
        # Filter to [18h, 30h] before scheduled_start_utc and pick closest to 24.0h (tie: earliest).
        t24_b = pd.to_datetime(h24_base["requested_time_utc"], utc=True, errors="coerce")
        tst_b = pd.to_datetime(h24_base["scheduled_start_utc"], utc=True, errors="coerce")
        lead24_b = (tst_b - t24_b).dt.total_seconds() / 3600.0
        in_win = (
            lead24_b.notna()
            & (lead24_b >= STRICT_24H_HORIZON_CONTRACT.early_min_lead_hours)
            & (lead24_b <= STRICT_24H_HORIZON_CONTRACT.early_max_lead_hours)
        )
        h24_base = h24_base[in_win].copy()
        h24_base["_dist24"] = (lead24_b[in_win] - STRICT_24H_HORIZON_CONTRACT.early_target_lead_hours).abs()
        h24_base["_t24_ns"] = t24_b[in_win].astype("int64")
        h24 = (
            h24_base.sort_values(["event_id", "_dist24", "_t24_ns"])
            .drop_duplicates("event_id", keep="first")[["event_id", "ref_power_a", "ref_line", "requested_time_utc"]]
            .rename(columns={"ref_power_a": "_r24", "ref_line": "_l24", "requested_time_utc": "_t24"})
        )
    else:
        h24 = h24_base[["event_id", "ref_power_a", "ref_line", "requested_time_utc"]].drop_duplicates("event_id").rename(
            columns={"ref_power_a": "_r24", "ref_line": "_l24", "requested_time_utc": "_t24"}
        )
    h5 = df_all[(df_all["horizon"] == "5m") & (df_all["mkt"] == mkt)][
        ["event_id", "pin_power_a", "pin_line", "ref_power_a", "ref_line"]
    ].drop_duplicates("event_id").rename(
        columns={"pin_power_a": "_p5_pin", "pin_line": "_l5_pin", "ref_power_a": "_p5_ref", "ref_line": "_l5_ref"}
    )
    sub = sub.merge(h24, on="event_id", how="left").merge(h5, on="event_id", how="left")

    t24 = pd.to_datetime(sub["_t24"], utc=True, errors="coerce")
    t_cur = pd.to_datetime(sub["requested_time_utc"], utc=True, errors="coerce")
    t_start_sub = pd.to_datetime(sub["scheduled_start_utc"], utc=True, errors="coerce")
    ok24 = t24.notna() & (t24 < t_cur)
    if mkt == "ML":
        sub["_stm_a"] = np.where(ok24 & sub["_r24"].notna() & sub["ref_power_a"].notna(), sub["ref_power_a"] - sub["_r24"], 0.0)
    elif mkt == "SPREAD":
        same_ln = (sub["ref_line"] - sub["_l24"]).abs() < 1e-6
        sp_move = np.where(ok24 & same_ln & sub["_r24"].notna() & sub["ref_power_a"].notna(), sub["ref_power_a"] - sub["_r24"], 0.0)
        ln_move = np.where(ok24 & sub["_l24"].notna() & sub["ref_line"].notna(), sub["_l24"] - sub["ref_line"], 0.0)
        sub["_stm_a"] = STRICT_24H_HORIZON_CONTRACT.spread_line_prob_slope * ln_move + sp_move
    else:
        same_ln = (sub["ref_line"] - sub["_l24"]).abs() < 1e-6
        sp_move = np.where(ok24 & same_ln & sub["_r24"].notna() & sub["ref_power_a"].notna(), sub["ref_power_a"] - sub["_r24"], 0.0)
        ln_move = np.where(ok24 & sub["_l24"].notna() & sub["ref_line"].notna(), sub["ref_line"] - sub["_l24"], 0.0)
        sub["_stm_a"] = STRICT_24H_HORIZON_CONTRACT.total_line_prob_slope * ln_move + sp_move

    if strict_move:
        early_lead_h = (t_start_sub - t24).dt.total_seconds() / 3600.0
        cur_lead_h = (t_start_sub - t_cur).dt.total_seconds() / 3600.0
        elapsed_h = (t_cur - t24).dt.total_seconds() / 3600.0
        valid_horizon = (
            ok24
            & early_lead_h.between(STRICT_24H_HORIZON_CONTRACT.early_min_lead_hours, STRICT_24H_HORIZON_CONTRACT.early_max_lead_hours, inclusive="both")
            & (cur_lead_h > STRICT_24H_HORIZON_CONTRACT.current_min_lead_hours)
            & (cur_lead_h <= STRICT_24H_HORIZON_CONTRACT.current_max_lead_hours)
            & (elapsed_h >= STRICT_24H_HORIZON_CONTRACT.min_elapsed_hours)
        )
        valid_move = valid_horizon & sub["_r24"].between(0, 1, inclusive="neither") & sub["ref_power_a"].between(0, 1, inclusive="neither")
        if mkt != "ML":
            valid_move &= np.isfinite(sub["_l24"]) & np.isfinite(sub["ref_line"])
        sub.loc[~valid_move, "_stm_a"] = np.nan

    if min_prior_g is not None:
        col = "min_prior_g_clean" if "min_prior_g_clean" in sub.columns else "min_prior_g"
        sub = sub[sub[col].fillna(0) >= min_prior_g].copy()

    ln_c = "pin_line"
    if max_abs_line is not None and mkt == "SPREAD":
        sub = sub[sub[ln_c].abs() <= max_abs_line].copy()
    if extra_fn is not None:
        sub = sub[extra_fn(sub, ln_c)].copy()

    sub["_p_raw_a"] = raw_fn(sub, mkt, ln_c)
    req = ["_p_raw_a", "pin_dec_a", "pin_dec_b", "pin_power_a", "home_win"]
    if mkt == "SPREAD":
        req += [ln_c, "actual_margin"]
    elif mkt == "TOTAL":
        req += [ln_c, "actual_total"]
    sub = sub.dropna(subset=req).sort_values(["scheduled_start_utc", "event_id"]).reset_index(drop=True)

    pa_r = np.clip(sub["_p_raw_a"].to_numpy(float), 0.01, 0.99)
    pmkt = np.clip(sub["pin_power_a"].to_numpy(float), 0.01, 0.99)
    pa = _sigmoid((1.0 - shrink) * _logit(pa_r) + shrink * _logit(pmkt)) if shrink > 0 else pa_r
    pb = 1.0 - pa

    # Explicitly distinguish REAL historical sportsbook odds from SYNTHETIC Pinnacle-derived PM simulations!
    modes = [
        ("real_pinnacle_novig_0fee_theoretical", "THEORETICAL_ZERO_FEE"),
        ("real_pinnacle_t6h_with_vig", "REAL_HISTORICAL_SPORTSBOOK_ODDS"),
        ("synthetic_pm_taker_1c_fee_0695", "SYNTHETIC_PM_SIMULATION_NOT_REAL_PM_QUOTES"),
        ("synthetic_pm_taker_2c_fee_0695", "SYNTHETIC_PM_SIMULATION_NOT_REAL_PM_QUOTES"),
        ("synthetic_pm_maker_strict_through_fill", "SYNTHETIC_PM_SIMULATION_NOT_REAL_PM_QUOTES"),
    ]
    out: Dict[str, Any] = {}
    for mode, pricing_basis in modes:
        if mode == "real_pinnacle_novig_0fee_theoretical":
            ca, cb = pmkt, 1.0 - pmkt
            eda, edb = 1.0 / ca, 1.0 / cb
            imp_a, imp_b = ca, cb
        elif mode == "real_pinnacle_t6h_with_vig":
            da, db = sub["pin_dec_a"].to_numpy(float), sub["pin_dec_b"].to_numpy(float)
            ca, cb = 1.0 / da, 1.0 / db
            eda, edb = da, db
            imp_a, imp_b = ca, cb
        elif mode in ("synthetic_pm_taker_1c_fee_0695", "synthetic_pm_taker_2c_fee_0695"):
            hsp = 0.01 if "1c" in mode else 0.02
            qa = np.clip(pmkt + hsp, 0.01, 0.99)
            qb = np.clip((1.0 - pmkt) + hsp, 0.01, 0.99)
            ca = np.clip(qa + pm_us_taker_fee_array(qa, theta=PM_US_API_TAKER_THETA), 1e-6, 0.999)
            cb = np.clip(qb + pm_us_taker_fee_array(qb, theta=PM_US_API_TAKER_THETA), 1e-6, 0.999)
            eda, edb = 1.0 / ca, 1.0 / cb
            imp_a, imp_b = qa, qb
        else:
            qa = np.clip(pmkt - 0.005, 0.01, 0.99)
            qb = np.clip((1.0 - pmkt) - 0.005, 0.01, 0.99)
            ca, cb = qa, qb
            eda, edb = 1.0 / ca, 1.0 / cb
            imp_a, imp_b = qa, qb

        ea, eb = pa - ca, pb - cb
        pick_a = ea >= eb
        edge = np.where(pick_a, ea, eb)
        imp = np.where(pick_a, imp_a, imp_b)
        dex = np.where(pick_a, eda, edb)
        stm_u = np.where(pick_a, sub["_stm_a"].to_numpy(float), -sub["_stm_a"].to_numpy(float))

        mask = (edge >= thr) & (edge <= max_edge) & (imp >= min_p) & (imp <= max_p)
        if stm_min is not None:
            mask &= np.isfinite(stm_u) & (stm_u >= stm_min)

        s = sub[mask].reset_index(drop=True)
        pk = pick_a[mask]
        dex_m = dex[mask]
        if len(s) == 0:
            out[mode] = {"pricing_basis": pricing_basis, "n": 0, "units": 0.0, "roi_pct": 0.0, "pos_yrs": 0}
            continue

        if mkt == "SPREAD":
            diff = s["actual_margin"].to_numpy(float) + s[ln_c].to_numpy(float)
            push = diff == 0
            win = (~push) & np.where(pk, diff > 0, diff < 0)
            c5_ln = s["_l5_pin"].fillna(s["_l5_ref"]).to_numpy(float)
            filled = np.where(pk, c5_ln > s[ln_c].to_numpy(float) + 0.25, c5_ln < s[ln_c].to_numpy(float) - 0.25)
        elif mkt == "TOTAL":
            diff = s["actual_total"].to_numpy(float) - s[ln_c].to_numpy(float)
            push = diff == 0
            win = (~push) & np.where(pk, diff > 0, diff < 0)
            c5_ln = s["_l5_pin"].fillna(s["_l5_ref"]).to_numpy(float)
            filled = np.where(pk, c5_ln < s[ln_c].to_numpy(float) - 0.25, c5_ln > s[ln_c].to_numpy(float) + 0.25)
        else:
            y = s["home_win"].to_numpy(float)
            push = np.zeros(len(s), dtype=bool)
            win = np.where(pk, y == 1.0, y == 0.0)
            c5_p = s["_p5_pin"].fillna(s["_p5_ref"]).to_numpy(float)
            c5_u = np.where(pk, c5_p, 1.0 - c5_p)
            bid_u = np.where(pk, qa[mask], qb[mask]) if "maker" in mode else np.zeros(len(s))
            filled = c5_u <= (bid_u - 0.01)

        if "maker" in mode:
            s, win, push, dex_m = s[filled], win[filled], push[filled], dex_m[filled]
            if len(s) == 0:
                out[mode] = {"pricing_basis": pricing_basis, "n": 0, "units": 0.0, "roi_pct": 0.0, "pos_yrs": 0}
                continue

        pnl_u = np.where(push, 0.0, np.where(win, dex_m - 1.0, -1.0))
        yrs = s["eval_year"].to_numpy(int)
        pos_y = sum(1 for y in range(2021, 2027) if (yrs == y).sum() > 0 and pnl_u[yrs == y].sum() > 0)
        out[mode] = {
            "pricing_basis": pricing_basis,
            "n": int(len(s)),
            "wins": int(win.sum()),
            "losses": int((~win & ~push).sum()),
            "pushes": int(push.sum()),
            "units": round(float(pnl_u.sum()), 2),
            "roi_pct": round(float(pnl_u.sum() / len(s) * 100.0), 2),
            "pos_yrs": pos_y,
        }
    return out


def audit_all_three_sports_parquets(era_dir: pathlib.Path, v8_dir: pathlib.Path) -> Dict[str, Any]:
    """Independently reproduce ALL THREE sports (NBA, NCAAB, NFL) from raw parquets + NFL clean ablation."""
    jnba = pd.read_parquet(era_dir / "joined_6yr_nba.parquet")
    nba_m = pd.read_parquet(v8_dir / "nba_master_2016_2027.parquet")[["game_id", "prior_g_h", "prior_g_a"]].copy()
    nba_m["game_id"] = nba_m["game_id"].astype(str)
    nba_m["min_prior_g_clean"] = np.minimum(nba_m["prior_g_h"], nba_m["prior_g_a"])
    jnba["game_id_str"] = jnba["game_id"].fillna(jnba["espn_game_id"]).astype(str)
    jnba = jnba.merge(nba_m[["game_id", "min_prior_g_clean"]].drop_duplicates("game_id"), left_on="game_id_str", right_on="game_id", how="left", suffixes=("", "_m"))

    jnc = pd.read_parquet(era_dir / "joined_6yr_ncaab.parquet")
    jnc["min_prior_g_clean"] = jnc["min_prior_g"]

    jnfl = pd.read_parquet(era_dir / "joined_6yr_nfl.parquet")
    nfl_p = pd.read_parquet(era_dir / "nfl_clean_research_preds.parquet")
    nfl_m = pd.read_parquet(v8_dir / "nfl_master_2016_2026.parquet").sort_values(["game_date", "game_id"]).reset_index(drop=True)
    jnfl["gid"] = jnfl["game_id"].astype(str)
    nfl_p["gid"] = nfl_p["game_id"].astype(str)
    jnfl_merged = jnfl.merge(nfl_p.drop(columns=["game_id"]).drop_duplicates("gid"), on="gid", how="inner")

    # Prior integer margin histograms strictly < eval_year (causal) AND full-history reference
    hist_by_yr: Dict[int, tuple[Dict[str, int], float]] = {}
    for yr in range(2021, 2027):
        pr = nfl_m[nfl_m["game_date"] < f"{yr}-01-01"]["actual_margin"].dropna().astype(int).to_numpy()
        vc_y = pd.Series(pr).value_counts().sort_index()
        hist_by_yr[yr] = ({str(int(k)): int(v) for k, v in vc_y.items()}, float(np.mean(pr)))

    nc_sub = jnc[(jnc["horizon"] == "6h") & (jnc["mkt"] == "SPREAD")].drop_duplicates("event_id").dropna(subset=["v8_d0_margin", "v8_d1_margin", "actual_margin", "pin_line"])
    kp_corr = float(np.corrcoef(nc_sub["v8_d0_margin"] - nc_sub["v8_d1_margin"], nc_sub["actual_margin"] + nc_sub["pin_line"])[0, 1])

    def nba_ml_fn(s, m, lc): return s["v8_ml_prob"].to_numpy(float)
    def nba_sp_fn(s, m, lc):
        sig = np.where(np.isfinite(s["v8_sigma_m"].to_numpy(float)), s["v8_sigma_m"].to_numpy(float), 12.5)
        return norm.cdf((s["v8_margin"].to_numpy(float) + s[lc].to_numpy(float)) / sig)
    def nba_tot_fn(s, m, lc):
        return _mix_over(s["reg_up_g115"].to_numpy(float), s["p_ot_up"].to_numpy(float), s["ot_add_up"].to_numpy(float), s["sig_reg_het"].to_numpy(float), s["sig_ot_het"].to_numpy(float), s[lc].to_numpy(float))
    def nba_tot_tail(s, lc): return (s[lc] - s["lg_reg_30"] - 1.0).abs() <= 12.5
    def ncaab_d0_fn(s, m, lc):
        return norm.cdf((s["v8_d0_margin"].to_numpy(float) + s[lc].to_numpy(float)) / s["sigma_het"].to_numpy(float)) if m == "SPREAD" else s["v10_ml_prob"].to_numpy(float)
    def nfl_emp_fn(s, m, lc):
        return np.array([_nfl_emp_cover_prob(float(r.p_margin), float(getattr(r, lc)), float(r.sig_m), hist_by_yr[int(r.eval_year)][0], hist_by_yr[int(r.eval_year)][1]) for r in s.itertuples(index=False)])

    # Strictly pregame-clean NFL ablation (ZERO hindsight QB & ZERO realized weather)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb

    df_nfl = nfl_m.copy()
    df_nfl["ym"] = df_nfl["game_date"].str.slice(0, 7)
    clean_feats = [
        "d_r_epa_slow", "d_r_epa_fast", "d_r_notov_slow", "d_r_notov_fast", "d_r_succ_slow", "d_r_margin_slow",
        "d_epa_vs_margin", "r_epa_hca", "d_pass_match", "d_rush_match", "d_pts_match",
        "d_tov", "d_sack", "d_expl", "ew6_rz_h", "ew6_rz_a",
        "d_rest", "off_bye_h", "off_bye_a", "short_wk_h", "short_wk_a",
        "is_dome", "div_game", "is_neutral", "is_playoff", "alt_home", "tz_shift_a", "prior_g_h", "prior_g_a",
    ]
    df_nfl["p_margin"] = np.nan
    df_nfl["sig_m"] = np.nan
    for ym in sorted(df_nfl[df_nfl["game_date"] >= "2021-01-01"]["ym"].unique()):
        te = (df_nfl["ym"] == ym).values
        tr = (df_nfl["ym"] < ym).values & (df_nfl["season"] >= 2017).values
        if tr.sum() < 500 or te.sum() == 0:
            continue
        X_tr = df_nfl.loc[tr, clean_feats].astype(np.float32)
        X_te = df_nfl.loc[te, clean_feats].astype(np.float32)
        y_tr = df_nfl.loc[tr, "actual_margin"].to_numpy(float)
        sw = 0.88 ** (df_nfl.loc[tr, "season"].to_numpy(float).max() - df_nfl.loc[tr, "season"].to_numpy(float))
        rm = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("r", Ridge(alpha=250.0))])
        rm.fit(X_tr, np.clip(y_tr, -35.0, 35.0), r__sample_weight=sw)
        lgm = lgb.LGBMRegressor(objective="huber", alpha=14.0, n_estimators=160, learning_rate=0.025, num_leaves=15, min_child_samples=50, subsample=0.8, colsample_bytree=0.75, reg_alpha=5.0, reg_lambda=20.0, random_state=42, n_jobs=2, force_col_wise=True, verbose=-1)
        lgm.fit(X_tr, y_tr, sample_weight=sw)
        df_nfl.loc[te, "p_margin"] = 0.55 * rm.predict(X_te) + 0.45 * lgm.predict(X_te)
        df_nfl.loc[te, "sig_m"] = float(np.clip(np.std(y_tr - rm.predict(X_tr)), 11.5, 19.0))
    nfl_clean_p = df_nfl[df_nfl["game_date"] >= "2021-01-01"][["game_id", "p_margin", "sig_m"]].copy()
    nfl_clean_p["gid"] = nfl_clean_p["game_id"].astype(str)
    jnfl_clean = jnfl.merge(nfl_clean_p.drop(columns=["game_id"]).drop_duplicates("gid"), on="gid", how="inner")

    res: Dict[str, Any] = {
        "sports_reproduced": ["NBA", "NCAAB", "NFL"],
        "authoritative_fee_theta": PM_US_API_TAKER_THETA,
        "pricing_disclaimer": (
            "All `synthetic_pm_*` series use Pinnacle no-vig fair probabilities plus simulated spread and "
            "Polymarket US API taker fee (Theta=0.0695). They are SYNTHETIC simulations, NOT real historical "
            "executable Polymarket US order-book quotes."
        ),
        "kenpom_d0_vs_d1_ats_surprise_corr": round(kp_corr, 4),
        "regimes": {},
    }
    for strict in (False, True):
        key = "strict_move_true" if strict else "baseline_strict_move_false"
        slices_out = {
            "NBA_ML": _eval_parquet_slice(jnba, "ML", "6h", nba_ml_fn, shrink=0.5, thr=0.03, min_p=0.20, max_p=0.80, stm_min=0.005, max_edge=0.25, strict_move=strict),
            "NBA_SPREAD": _eval_parquet_slice(jnba, "SPREAD", "6h", nba_sp_fn, shrink=0.5, thr=0.03, min_p=0.20, max_p=0.80, stm_min=0.005, max_edge=0.25, strict_move=strict),
            "NBA_TOTAL": _eval_parquet_slice(jnba, "TOTAL", "6h", nba_tot_fn, shrink=0.5, thr=0.03, min_p=0.25, max_p=0.75, stm_min=0.0, min_prior_g=10, max_edge=0.25, extra_fn=nba_tot_tail, strict_move=strict),
            "NCAAB_SPREAD_D0": _eval_parquet_slice(jnc, "SPREAD", "6h", ncaab_d0_fn, shrink=0.5, thr=0.05, min_p=0.20, max_p=0.80, stm_min=0.0, max_abs_line=14.5, min_prior_g=4, max_edge=0.25, strict_move=strict),
            "NCAAB_ML_D0": _eval_parquet_slice(jnc, "ML", "6h", ncaab_d0_fn, shrink=0.5, thr=0.05, min_p=0.20, max_p=0.80, stm_min=0.0, min_prior_g=4, max_edge=0.25, strict_move=strict),
            "NFL_SPREAD_ORIGINAL_EMP_KEYNUM": _eval_parquet_slice(jnfl_merged, "SPREAD", "6h", nfl_emp_fn, shrink=0.5, thr=0.03, min_p=0.38, max_p=0.62, stm_min=0.005, max_edge=0.25, strict_move=strict),
            "NFL_SPREAD_CLEAN_NO_QB_NO_WEATHER": _eval_parquet_slice(jnfl_clean, "SPREAD", "6h", nfl_emp_fn, shrink=0.5, thr=0.03, min_p=0.38, max_p=0.62, stm_min=0.005, max_edge=0.25, strict_move=strict),
        }
        # Portfolio totals for BOTH original NFL and strict pregame-clean NFL
        for p_lbl, nfl_key in [("PORTFOLIO_3SPORT_ORIGINAL_NFL", "NFL_SPREAD_ORIGINAL_EMP_KEYNUM"), ("PORTFOLIO_3SPORT_CLEAN_NFL", "NFL_SPREAD_CLEAN_NO_QB_NO_WEATHER")]:
            ptot: Dict[str, Any] = {}
            for m_key in ("real_pinnacle_novig_0fee_theoretical", "real_pinnacle_t6h_with_vig", "synthetic_pm_taker_1c_fee_0695", "synthetic_pm_taker_2c_fee_0695", "synthetic_pm_maker_strict_through_fill"):
                n_sum = sum(slices_out[k][m_key]["n"] for k in ("NBA_ML", "NBA_SPREAD", "NBA_TOTAL", "NCAAB_SPREAD_D0", "NCAAB_ML_D0", nfl_key))
                u_sum = sum(slices_out[k][m_key]["units"] for k in ("NBA_ML", "NBA_SPREAD", "NBA_TOTAL", "NCAAB_SPREAD_D0", "NCAAB_ML_D0", nfl_key))
                ptot[m_key] = {
                    "pricing_basis": slices_out["NBA_ML"][m_key]["pricing_basis"],
                    "n": n_sum,
                    "units": round(u_sum, 2),
                    "roi_pct": round(u_sum / n_sum * 100.0, 2) if n_sum else 0.0,
                }
            slices_out[p_lbl] = ptot
        res["regimes"][key] = slices_out
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent validation of 3-agent full ledger and 3-sport 6-year backtest")
    ap.add_argument("--data-root", type=pathlib.Path, default=pathlib.Path("/opt/betting-analyst-quant/data"))
    ap.add_argument("--dash-csv", type=pathlib.Path, default=pathlib.Path("/opt/betting-analyst-quant/data/cache/historical_6yr_backtest.csv"))
    ap.add_argument("--era-dir", type=pathlib.Path, default=pathlib.Path("/opt/quant-lab-v2/evaluations/era_2021_2026"))
    ap.add_argument("--v8-dir", type=pathlib.Path, default=pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/v8_beat_book"))
    ap.add_argument("--reproduce-parquets", action="store_true", help="Run full 3-sport (NBA+NCAAB+NFL) raw-parquet reproduction + clean NFL ablation")
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    result: Dict[str, Any] = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "paper_only": True,
        "automated_trading_authorized": False,
    }
    if (args.data_root / "paper_tracking" / "issued_plays.jsonl").exists():
        result["three_agent_full_ledger_audit"] = audit_all_three_agents_full_ledger(args.data_root)
    if args.dash_csv.exists():
        df = pd.read_csv(args.dash_csv)
        t_q = pd.to_datetime(df["quote_utc"], utc=True, errors="coerce")
        t_s = pd.to_datetime(df["start_utc"], utc=True, errors="coerce")
        result["historical_6yr_csv_audit"] = {
            "total_rows": int(len(df)),
            "late_quotes": int((t_q >= t_s).sum()),
            "missing_timestamps": int(t_q.isna().sum() + t_s.isna().sum()),
            "total_units": round(float(df["units_pnl"].sum()), 4),
            "roi_pct": round(float(df["units_pnl"].sum() / max(len(df), 1) * 100.0), 2),
            "by_sport_market": {
                f"{sp}_{mk}": {
                    "n": int(len(g)),
                    "wins": int((g["result"] == "WON").sum()),
                    "losses": int((g["result"] == "LOST").sum()),
                    "pushes": int((g["result"] == "PUSH").sum()),
                    "units": round(float(g["units_pnl"].sum()), 4),
                    "roi_pct": round(float(g["units_pnl"].sum() / max(len(g), 1) * 100.0), 2),
                    "zero_steam_rows": int((g["steam"].abs() < 1e-9).sum()),
                }
                for (sp, mk), g in df.groupby(["sport", "market"])
            },
        }
    if args.reproduce_parquets and (args.era_dir / "joined_6yr_nba.parquet").exists():
        result["raw_parquet_3sport_reproduction"] = audit_all_three_sports_parquets(args.era_dir, args.v8_dir)

    out_txt = json.dumps(result, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_txt, encoding="utf-8")
    else:
        print(out_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
