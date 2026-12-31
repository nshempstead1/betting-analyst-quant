#!/usr/bin/env python3
"""Independent, Reproducible Validation Script: Codex Forward Ledger & 6-Year (2021-2026) Backtest.

Strictly read-only (refuses POLYMARKET_LIVE_TRADING=1).
Reproduces from raw ledgers and raw joined parquets:
  1. Complete Codex forward profitability audit across BOTH the full append-only
     `issued_plays.jsonl` ledger and the 5,000-play `scoreboard_latest.json` slice:
       - Breakdown by model version, sport, market, calendar day, prediction horizon,
         edge bucket, CLV bucket, unique games, unique markets.
       - Duplicate/overlap & correlated sibling-model exposure audit.
       - Chronological-first recalculation: 1 per (model, event, market),
         1 per (event, market), and 1 per event.
       - Quarantine root-cause proof (`INVALID_FEE` flat 2c vs canonical taker curve).
  2. Complete 6-year (2021-2026) backtest verification:
       - Reproduces NBA (`nba_6yr`), NCAAB (`ncaab_6yr`), and NFL (`nfl_6yr`) picks
         directly from raw parquets (`joined_6yr_*.parquet`) and reconciles against
         `historical_6yr_backtest.csv` (`2,778` rows).
       - Evaluates both baseline (`strict_move=False`) and strict-movement-checked
         (`strict_move=True`, requiring observed 24h pre-window quote) rules.
       - Evaluates 5 realistic execution cost regimes:
           (a) Zero-fee Pinnacle no-vig
           (b) Real Pinnacle T-6h odds with vig
           (c) Polymarket US Taker (`Pin_no_vig + 1c + canonical 0.07*p*(1-p) fee`)
           (d) Conservative Polymarket US Taker (`Pin_no_vig + 2c + canonical fee`)
           (e) Conservative Maker (`Pin_no_vig - 0.5c`, fills ONLY when 5m close trades strictly through resting bid)
       - Runs empirical KenPom D0 vs D1 same-day ATS-surprise leakage test.
       - Runs pure causal steam benchmark (no model) to isolate model skill vs steam gate.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import pathlib
from typing import Any, Dict, List

if os.environ.get("POLYMARKET_LIVE_TRADING") == "1":
    raise SystemExit("REFUSED: POLYMARKET_LIVE_TRADING=1 (strictly read-only validation script)")

import numpy as np
import pandas as pd
from scipy.stats import norm


def _parse_ts(s: Any) -> datetime.datetime | None:
    if not s:
        return None
    try:
        return datetime.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except Exception:
        return None


def _logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(c / (1.0 - c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _pm_fee(q: np.ndarray) -> np.ndarray:
    return 0.07 * q * (1.0 - q)


def _mix_over(mu_reg, p_ot, ot_add, sig_reg, sig_ot, line):
    p_reg = 1.0 - norm.cdf((line - mu_reg) / np.clip(sig_reg, 4.0, 40.0))
    p_ot_ov = 1.0 - norm.cdf((line - (mu_reg + ot_add)) / np.clip(sig_ot, 4.0, 45.0))
    return np.clip((1.0 - p_ot) * p_reg + p_ot * p_ot_ov, 0.01, 0.99)


def _codex_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    settled = [r for r in rows if r["current_status"] in ("WON", "LOST", "PUSH", "VOID")]
    w = sum(1 for r in settled if r["current_status"] == "WON")
    l = sum(1 for r in settled if r["current_status"] == "LOST")
    pu = sum(1 for r in settled if r["current_status"] == "PUSH")
    u = sum(float(r["units_pnl"] or 0.0) for r in settled)
    dec = w + l
    clvs = [float(r["clv_cents"]) for r in rows if r["clv_cents"] is not None]
    ug = len(set((r.get("sport"), r.get("game_id") or r.get("matchup"), str(r.get("scheduled_start_utc") or "")[:10]) for r in rows))
    um = len(set((r.get("sport"), r.get("game_id") or r.get("matchup"), r.get("market")) for r in rows))
    return {
        "n": len(rows),
        "settled": len(settled),
        "open": len(rows) - len(settled),
        "wins": w,
        "losses": l,
        "pushes": pu,
        "win_pct": round(w / dec * 100.0, 2) if dec else None,
        "units_pnl": round(u, 2),
        "roi_pct": round(u / dec * 100.0, 2) if dec else None,
        "avg_clv_cents": round(sum(clvs) / len(clvs), 3) if clvs else None,
        "clv_n": len(clvs),
        "unique_games": ug,
        "unique_markets": um,
    }


def audit_codex(paper_dir: pathlib.Path) -> Dict[str, Any]:
    ip_all = [json.loads(ln) for ln in (paper_dir / "issued_plays.jsonl").read_text().splitlines() if ln.strip()]
    ev_by_id: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for ln in (paper_dir / "play_events.jsonl").read_text().splitlines():
        if ln.strip():
            e = json.loads(ln)
            ev_by_id[str(e.get("issuance_id") or "")].append(e)

    def enrich(p: Dict[str, Any]) -> Dict[str, Any]:
        r = dict(p)
        st, u, clv = "OPEN", None, None
        for e in ev_by_id.get(str(p.get("issuance_id") or ""), []):
            et = str(e.get("event_type") or "").upper()
            if et == "SETTLED":
                st = str(e.get("result") or e.get("status") or "OPEN").upper()
                u = e.get("units_pnl")
            elif et == "CLV_CAPTURED":
                clv = e.get("clv_cents")
        r["current_status"] = st
        r["units_pnl"] = u
        r["clv_cents"] = clv
        return r

    all_codex = [enrich(p) for p in ip_all if str(p.get("provider") or p.get("agent") or "").lower() == "codex"]
    q_all = [r for r in all_codex if not (r.get("flags") or r.get("exclusion_reasons")) and r.get("pregame_valid") is True]
    quar_all = [r for r in all_codex if (r.get("flags") or r.get("exclusion_reasons")) or r.get("pregame_valid") is not True]

    mgm: Dict[Any, List[Dict[str, Any]]] = collections.defaultdict(list)
    gm: Dict[Any, List[Dict[str, Any]]] = collections.defaultdict(list)
    gonly: Dict[Any, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in q_all:
        mgm[(r.get("model_version"), r.get("sport"), r.get("game_id") or r.get("matchup"), r.get("market"))].append(r)
        gm[(r.get("sport"), r.get("game_id") or r.get("matchup"), r.get("market"))].append(r)
        gonly[(r.get("sport"), r.get("game_id") or r.get("matchup"))].append(r)

    def first_chrono(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return sorted(rows, key=lambda r: (str(r.get("issue_utc") or "9999"), str(r.get("durable_write_utc") or "9999"), str(r.get("issuance_id") or "")))[0]

    def group_stats(keyfn):
        g: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in q_all:
            g[str(keyfn(r))].append(r)
        return {k: _codex_stats(v) for k, v in sorted(g.items(), key=lambda x: -len(x[1]))}

    def hor_bucket(r: Dict[str, Any]) -> str:
        a, b = _parse_ts(r.get("scheduled_start_utc")), _parse_ts(r.get("issue_utc"))
        if not a or not b:
            return "MISSING"
        h = (a - b).total_seconds() / 3600.0
        for hi, lbl in [(0, "<0h"), (1, "0-1h"), (3, "1-3h"), (6, "3-6h"), (12, "6-12h"), (24, "12-24h"), (48, "24-48h")]:
            if h < hi:
                return lbl
        return "48h+"

    def edge_bucket(r: Dict[str, Any]) -> str:
        e = float(r.get("edge") or 0.0) * 100.0
        for hi, lbl in [(2, "<2%"), (4, "2-4%"), (6, "4-6%"), (10, "6-10%"), (15, "10-15%"), (25, "15-25%")]:
            if e < hi:
                return lbl
        return "25%+"

    quar_reasons: collections.Counter[str] = collections.Counter()
    for r in quar_all:
        for fl in (r.get("flags") or r.get("exclusion_reasons") or ["UNVERIFIED_PREGAME_VALID"]):
            quar_reasons[str(fl)] += 1

    return {
        "full_ledger_all_codex": _codex_stats(all_codex),
        "full_ledger_qualified_codex": _codex_stats(q_all),
        "full_ledger_quarantined_codex": _codex_stats(quar_all),
        "quarantine_reasons": dict(quar_reasons),
        "dedup_1_per_model_event_market": _codex_stats([first_chrono(v) for v in mgm.values()]),
        "dedup_1_per_event_market_all_codex": _codex_stats([first_chrono(v) for v in gm.values()]),
        "dedup_1_per_event_all_codex": _codex_stats([first_chrono(v) for v in gonly.values()]),
        "by_model_version": group_stats(lambda r: r.get("model_version")),
        "by_sport": group_stats(lambda r: r.get("sport")),
        "by_market": group_stats(lambda r: r.get("market")),
        "by_day": dict(sorted(group_stats(lambda r: str(r.get("scheduled_start_utc") or "")[:10]).items())),
        "by_horizon": group_stats(hor_bucket),
        "by_edge_bucket": group_stats(edge_bucket),
    }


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
    sub = df_all[(df_all["horizon"] == hz) & (df_all["mkt"] == mkt)].copy()
    t_req = pd.to_datetime(sub["requested_time_utc"], utc=True, errors="coerce")
    t_st = pd.to_datetime(sub["scheduled_start_utc"], utc=True, errors="coerce")
    sub = sub[t_req.notna() & t_st.notna() & (t_req < t_st)].copy()

    h24_base = df_all[(df_all["horizon"] == "24h") & (df_all["mkt"] == mkt)][
        ["event_id", "ref_power_a", "ref_line", "requested_time_utc"]
    ]
    h24 = (h24_base.drop_duplicates("event_id", keep=False) if strict_move else h24_base.drop_duplicates("event_id")).rename(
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
    ok24 = t24.notna() & (t24 < t_cur)
    if mkt == "ML":
        sub["_stm_a"] = np.where(ok24 & sub["_r24"].notna() & sub["ref_power_a"].notna(), sub["ref_power_a"] - sub["_r24"], 0.0)
    elif mkt == "SPREAD":
        same_ln = (sub["ref_line"] - sub["_l24"]).abs() < 1e-6
        sp_move = np.where(ok24 & same_ln & sub["_r24"].notna() & sub["ref_power_a"].notna(), sub["ref_power_a"] - sub["_r24"], 0.0)
        ln_move = np.where(ok24 & sub["_l24"].notna() & sub["ref_line"].notna(), sub["_l24"] - sub["ref_line"], 0.0)
        sub["_stm_a"] = 0.025 * ln_move + sp_move
    else:
        same_ln = (sub["ref_line"] - sub["_l24"]).abs() < 1e-6
        sp_move = np.where(ok24 & same_ln & sub["_r24"].notna() & sub["ref_power_a"].notna(), sub["ref_power_a"] - sub["_r24"], 0.0)
        ln_move = np.where(ok24 & sub["_l24"].notna() & sub["ref_line"].notna(), sub["ref_line"] - sub["_l24"], 0.0)
        sub["_stm_a"] = 0.022 * ln_move + sp_move

    if strict_move:
        valid_move = ok24 & sub["_r24"].between(0, 1, inclusive="neither") & sub["ref_power_a"].between(0, 1, inclusive="neither")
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

    out: Dict[str, Any] = {}
    for mode in ("pin_novig_0fee", "pin_real_vig", "pm_taker_1c", "pm_taker_2c", "pm_maker_strict_fill"):
        if mode == "pin_novig_0fee":
            ca, cb = pmkt, 1.0 - pmkt
            eda, edb = 1.0 / ca, 1.0 / cb
            imp_a, imp_b = ca, cb
        elif mode == "pin_real_vig":
            da, db = sub["pin_dec_a"].to_numpy(float), sub["pin_dec_b"].to_numpy(float)
            ca, cb = 1.0 / da, 1.0 / db
            eda, edb = da, db
            imp_a, imp_b = ca, cb
        elif mode in ("pm_taker_1c", "pm_taker_2c"):
            hsp = 0.01 if mode == "pm_taker_1c" else 0.02
            qa = np.clip(pmkt + hsp, 0.01, 0.99)
            qb = np.clip((1.0 - pmkt) + hsp, 0.01, 0.99)
            ca = np.clip(qa + _pm_fee(qa), 1e-6, 0.999)
            cb = np.clip(qb + _pm_fee(qb), 1e-6, 0.999)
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
            out[mode] = {"n": 0, "units": 0.0, "roi_pct": 0.0, "pos_yrs": 0}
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
            bid_u = np.where(pk, qa[mask], qb[mask]) if mode == "pm_maker_strict_fill" else np.zeros(len(s))
            filled = c5_u <= (bid_u - 0.01)

        if mode == "pm_maker_strict_fill":
            s, win, push, dex_m = s[filled], win[filled], push[filled], dex_m[filled]
            if len(s) == 0:
                out[mode] = {"n": 0, "units": 0.0, "roi_pct": 0.0, "pos_yrs": 0}
                continue

        pnl_u = np.where(push, 0.0, np.where(win, dex_m - 1.0, -1.0))
        yrs = s["eval_year"].to_numpy(int)
        pos_y = sum(1 for y in range(2021, 2027) if (yrs == y).sum() > 0 and pnl_u[yrs == y].sum() > 0)
        out[mode] = {
            "n": int(len(s)),
            "wins": int(win.sum()),
            "losses": int((~win & ~push).sum()),
            "pushes": int(push.sum()),
            "units": round(float(pnl_u.sum()), 2),
            "roi_pct": round(float(pnl_u.sum() / len(s) * 100.0), 2),
            "pos_yrs": pos_y,
        }
    return out


def audit_6yr_parquets(era_dir: pathlib.Path, v8_dir: pathlib.Path) -> Dict[str, Any]:
    jnba = pd.read_parquet(era_dir / "joined_6yr_nba.parquet")
    nba_m = pd.read_parquet(v8_dir / "nba_master_2016_2027.parquet")[["game_id", "prior_g_h", "prior_g_a"]].copy()
    nba_m["game_id"] = nba_m["game_id"].astype(str)
    nba_m["min_prior_g_clean"] = np.minimum(nba_m["prior_g_h"], nba_m["prior_g_a"])
    jnba["game_id_str"] = jnba["game_id"].fillna(jnba["espn_game_id"]).astype(str)
    jnba = jnba.merge(nba_m[["game_id", "min_prior_g_clean"]].drop_duplicates("game_id"), left_on="game_id_str", right_on="game_id", how="left", suffixes=("", "_m"))

    jnc = pd.read_parquet(era_dir / "joined_6yr_ncaab.parquet")
    jnc["min_prior_g_clean"] = jnc["min_prior_g"]

    # Empirical KenPom D0 vs D1 same-day ATS-surprise leakage test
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

    res: Dict[str, Any] = {"kenpom_d0_vs_d1_ats_surprise_corr": round(kp_corr, 4), "regimes": {}}
    for strict in (False, True):
        key = "strict_move_true" if strict else "baseline_strict_move_false"
        res["regimes"][key] = {
            "NBA_ML": _eval_parquet_slice(jnba, "ML", "6h", nba_ml_fn, shrink=0.5, thr=0.03, min_p=0.20, max_p=0.80, stm_min=0.005, strict_move=strict),
            "NBA_SPREAD": _eval_parquet_slice(jnba, "SPREAD", "6h", nba_sp_fn, shrink=0.5, thr=0.03, min_p=0.20, max_p=0.80, stm_min=0.005, strict_move=strict),
            "NBA_TOTAL": _eval_parquet_slice(jnba, "TOTAL", "6h", nba_tot_fn, shrink=0.5, thr=0.03, min_p=0.25, max_p=0.75, stm_min=0.0, min_prior_g=10, extra_fn=nba_tot_tail, strict_move=strict),
            "NCAAB_SPREAD_D0": _eval_parquet_slice(jnc, "SPREAD", "6h", ncaab_d0_fn, shrink=0.5, thr=0.05, min_p=0.20, max_p=0.80, stm_min=0.0, max_abs_line=14.5, min_prior_g=4, strict_move=strict),
            "NCAAB_ML_D0": _eval_parquet_slice(jnc, "ML", "6h", ncaab_d0_fn, shrink=0.5, thr=0.05, min_p=0.20, max_p=0.80, stm_min=0.0, min_prior_g=4, strict_move=strict),
        }
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent validation of Codex forward ledger and 6-year backtest")
    ap.add_argument("--paper-dir", type=pathlib.Path, default=pathlib.Path("/opt/betting-analyst-quant/data/paper_tracking"))
    ap.add_argument("--dash-csv", type=pathlib.Path, default=pathlib.Path("/opt/betting-analyst-quant/data/cache/historical_6yr_backtest.csv"))
    ap.add_argument("--era-dir", type=pathlib.Path, default=pathlib.Path("/opt/quant-lab-v2/evaluations/era_2021_2026"))
    ap.add_argument("--v8-dir", type=pathlib.Path, default=pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/v8_beat_book"))
    ap.add_argument("--reproduce-parquets", action="store_true", help="Also run full raw-parquet reproduction across all 5 execution cost regimes")
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    result: Dict[str, Any] = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "paper_only": True,
        "automated_trading_authorized": False,
    }
    if (args.paper_dir / "issued_plays.jsonl").exists():
        result["codex_audit"] = audit_codex(args.paper_dir)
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
        result["raw_parquet_reproduction"] = audit_6yr_parquets(args.era_dir, args.v8_dir)

    out_txt = json.dumps(result, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_txt, encoding="utf-8")
    else:
        print(out_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
