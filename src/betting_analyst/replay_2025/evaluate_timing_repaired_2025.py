"""Historical replay with source timestamps, separate descriptive cohorts and matched refits."""

from __future__ import annotations

import json
import gzip
import pathlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from betting_analyst.antigravity_v4.engine import (
    brier_vec,
    calibration_intercept_slope,
    compute_ece,
    log_loss_vec,
)
from betting_analyst.replay_2025.evaluate_2025_replay import (
    _game_clustered_roi_ci,
    _max_drawdown,
)
from .replay_evidence import _get, audit_pair, join_prices, load_forecasts
from .replay_comparison import compare_rebuilds, historical_gate
from betting_analyst.replay_2025.universe_and_prices import american_to_decimal


def _settle_ml(side: str, act_margin: float, is_tie: bool, dec: float) -> Tuple[str, float]:
    if is_tie or act_margin == 0.0:
        return "PUSH", 0.0
    won = (act_margin > 0) if side == "HOME" else (act_margin < 0)
    return ("WIN", dec - 1.0) if won else ("LOSS", -1.0)


def _settle_spread(side: str, act_margin: float, spread_home: float, dec: float) -> Tuple[str, float]:
    diff = act_margin + spread_home
    if abs(diff) < 1e-9:
        return "PUSH", 0.0
    won = (diff > 0) if side == "HOME_SPREAD" else (diff < 0)
    return ("WIN", dec - 1.0) if won else ("LOSS", -1.0)


def _settle_total(side: str, act_total: float, total_line: float, dec: float) -> Tuple[str, float]:
    diff = act_total - total_line
    if abs(diff) < 1e-9:
        return "PUSH", 0.0
    won = (diff > 0) if side == "OVER" else (diff < 0)
    return ("WIN", dec - 1.0) if won else ("LOSS", -1.0)

REPLAY_DIR = pathlib.Path("/opt/quant-lab-v2/evaluations/replay_2025")
V42_DIR = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4/v42_replay_2025_v3")
OUT_DIR = pathlib.Path("/opt/quant-lab-v2/evaluations/replay_2025_v3")


def _cdf(z: float, df_val: Optional[float] = None) -> float:
    if df_val is not None and np.isfinite(df_val) and 2.5 <= df_val < 100.0:
        return float(student_t.cdf(z, df=float(df_val)))
    return float(norm.cdf(z))


def _spread_probs_dist(mu_m: float, sig_m: float, spread_home: float, df_val: Optional[float] = None) -> Tuple[float, float, float]:
    s = max(1.0, float(sig_m))
    k = -float(spread_home)
    is_int = abs(k - round(k)) < 1e-6
    if is_int:
        p_home = 1.0 - _cdf((k + 0.5 - mu_m) / s, df_val)
        p_away = _cdf((k - 0.5 - mu_m) / s, df_val)
        p_push = max(0.0, 1.0 - p_home - p_away)
    else:
        p_home = 1.0 - _cdf((k - mu_m) / s, df_val)
        p_away = 1.0 - p_home
        p_push = 0.0
    return float(np.clip(p_home, 0.001, 0.999)), float(np.clip(p_away, 0.001, 0.999)), float(np.clip(p_push, 0.0, 0.25))


def _total_probs_dist(mu_t: float, sig_t: float, total_line: float, df_val: Optional[float] = None) -> Tuple[float, float, float]:
    s = max(1.0, float(sig_t))
    t = float(total_line)
    is_int = abs(t - round(t)) < 1e-6
    if is_int:
        p_over = 1.0 - _cdf((t + 0.5 - mu_t) / s, df_val)
        p_under = _cdf((t - 0.5 - mu_t) / s, df_val)
        p_push = max(0.0, 1.0 - p_over - p_under)
    else:
        p_over = 1.0 - _cdf((t - mu_t) / s, df_val)
        p_under = 1.0 - p_over
        p_push = 0.0
    return float(np.clip(p_over, 0.001, 0.999)), float(np.clip(p_under, 0.001, 0.999)), float(np.clip(p_push, 0.0, 0.25))


def _build_class(agent: str, mv: str) -> str:
    if mv.startswith("ag_v4_2_"):
        return "RECONSTRUCTED_V42"
    if mv.startswith("ag_v4_1_") and "no_" not in mv:
        return "REBUILT_V41_BASELINE"
    if "no_" in mv:
        return "CONTROLLED_ABLATION"
    if "baseline_glm" in mv:
        return "EXISTING_BASELINE"
    if mv.startswith("ag_v4_"):
        return "EXISTING_V40_BASELINE"
    if agent == "codex" and "U02_CY2025_refit" in mv:
        return "RECONSTRUCTED_U02"
    if agent == "claude" and "v3.1" in mv:
        return "CLAUDE_V31_REBUILT"
    if agent == "claude" and "v3.0" in mv:
        return "CLAUDE_V30_BASELINE"
    if agent == "codex" and ("U01" in mv or "kenpom_enhanced" in mv):
        return "CODEX_U01_REBUILT"
    return "HISTORICAL_BASELINE"


def run_timing_repaired_evaluation(*, archive=REPLAY_DIR, revised=V42_DIR, out=OUT_DIR,
                                   refits=None, rebuild_prices=True) -> Dict[str, Any]:
    from .universe_and_prices import build_canonical_2025_universe, build_timestamped_2025_prices
    # Separate private run directory. Never replace the original DEC-025/026 artifacts.
    if out.resolve() in {archive.resolve(), archive.with_name("replay_2025_v2").resolve()}:
        raise ValueError("Choose a separate v3 output directory")
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if rebuild_prices:
        univ, exclusions, recon = build_canonical_2025_universe()
        prices, coverage = build_timestamped_2025_prices(univ)
        univ.to_parquet(out / "universe_2025.parquet", index=False)
        exclusions.to_parquet(out / "schedule_exclusions_2025.parquet", index=False)
        prices.to_parquet(out / "prices_2025.parquet", index=False)
        (out / "source_coverage.json").write_text(json.dumps(
            {"reconciliation": recon, "price_coverage": coverage}, indent=2, default=str))
    else:
        univ = pd.read_parquet(out / "universe_2025.parquet")
        prices = pd.read_parquet(out / "prices_2025.parquet")
    fc = load_forecasts(univ, archive, revised, refits or out / "refits")
    joined = join_prices(fc, prices).reset_index(drop=True)
    if joined.empty:
        raise ValueError("No historical forecasts matched the price table")
    with gzip.open(out / "decision_audit.jsonl.gz", "wt", encoding="utf-8") as evidence:
        return _evaluate(joined, fc, univ, out, evidence)


def _evaluate(joined, fc, univ, out, evidence):
    timing_ok = np.zeros(len(joined), dtype=bool)
    rejected = np.zeros(len(joined), dtype=bool)
    markets = np.zeros((len(joined), 3), dtype=bool)
    timing_counts: Dict[str, int] = {}
    timing_by_sport_regime: Dict[str, Dict[str, int]] = {}
    play_rows: List[Dict[str, Any]] = []
    play_batches = []
    exclusion_counts: Dict[str, int] = {}

    for idx, r in enumerate(joined.itertuples(index=False)):
        if len(play_rows) >= 20000:
            play_batches.append(pd.DataFrame.from_records(play_rows))
            play_rows.clear()
        sp = str(r.sport)
        ag = str(r.agent)
        mv = str(r.model_version)
        reg = str(r.price_regime)
        gid = str(r.game_id)
        gd = str(r.game_date)
        dt_rec = audit_pair(r)
        evidence.write(json.dumps(dict(
            dt_rec.to_dict(), agent=ag, model_family=str(r.model_family),
            model_sha256=str(_get(r, "model_sha256") or ""),
            timing_evidence_sha256=str(_get(r, "timing_evidence_sha256") or ""),
        )) + "\n")
        timing_ok[idx] = dt_rec.validated_for_profitability
        tcls = dt_rec.timing_classification
        timing_counts[tcls] = timing_counts.get(tcls, 0) + 1
        sk = f"{sp}|{reg}"
        timing_by_sport_regime.setdefault(sk, {})
        timing_by_sport_regime[sk][tcls] = timing_by_sport_regime[sk].get(tcls, 0) + 1

        # Reject hard timing violations from play grading completely (log into exclusion counts!)
        if not timing_ok[idx] and not tcls.startswith("UNVERIFIED_"):
            rejected[idx] = True
            ek = f"{sp}|{reg}|{tcls}"
            exclusion_counts[ek] = exclusion_counts.get(ek, 0) + 1
            continue


        is_val_prof = dt_rec.validated_for_profitability
        p_h = float(r.p_home)
        if not np.isfinite(p_h):
            continue
        p_a = 1.0 - p_h
        mu_m = float(r.pred_margin) if pd.notna(r.pred_margin) else np.nan
        sig_m = float(r.pred_margin_sigma) if pd.notna(r.pred_margin_sigma) else np.nan
        mu_t = float(r.pred_total) if pd.notna(r.pred_total) else np.nan
        sig_t = float(r.pred_total_sigma) if pd.notna(r.pred_total_sigma) else np.nan
        m_df = getattr(r, "margin_df", None)
        m_df = float(m_df) if (m_df is not None and pd.notna(m_df)) else None
        t_df = getattr(r, "total_df", None)
        t_df = float(t_df) if (t_df is not None and pd.notna(t_df)) else None
        act_m = float(r.actual_margin)
        act_t = float(r.actual_total)
        is_tie = bool(r.is_tie)

        def _emit(mkt: str, side: str, ev: float, dec: float, p_mod: float, res: str, pnl_u: float) -> None:
            play_rows.append({
                "agent": ag, "sport": sp, "model_version": mv, "model_family": str(r.model_family),
                "build_class": ("OWNER_REFIT" if r.owner_refit else _build_class(ag, mv)),
                "price_regime": reg,
                "timing_classification": tcls,
                "validated_for_profitability": is_val_prof,
                "game_id": gid, "game_date": gd, "calendar_month": str(r.calendar_month),
                "market": mkt, "side": side, "ev": ev, "dec": dec,
                "p_model": p_mod, "result": res,
                "pnl_u": pnl_u, "pnl_usd": round(pnl_u * 100.0, 2),
                "quote_age_minutes": dt_rec.quote_age_minutes,
            })

        # 1. ML (best qualifying side >= 1% EV)
        dh = american_to_decimal(r.ml_home)
        da = american_to_decimal(r.ml_away)
        markets[idx, 0] = dh is not None or da is not None
        best_ml = None
        if dh is not None:
            ev_h = p_h * dh - 1.0
            if ev_h >= 0.01:
                best_ml = ("HOME", ev_h, dh, p_h)
        if da is not None:
            ev_a = p_a * da - 1.0
            if ev_a >= 0.01 and (best_ml is None or ev_a > best_ml[1]):
                best_ml = ("AWAY", ev_a, da, p_a)
        if best_ml is not None:
            sd, ev_v, dec_v, pm_v = best_ml
            res, pu = _settle_ml(sd, act_m, is_tie, dec_v)
            _emit("ML", sd, ev_v, dec_v, pm_v, res, pu)

        # 2. SPREAD
        if np.isfinite(mu_m) and np.isfinite(sig_m) and sig_m > 0 and pd.notna(r.spread_home):
            sp_h = float(r.spread_home)
            dsh = american_to_decimal(r.spread_home_odds)
            dsa = american_to_decimal(r.spread_away_odds)
            psh, psa, psp = _spread_probs_dist(mu_m, sig_m, sp_h, m_df)
            markets[idx, 1] = (dsh is not None or dsa is not None) and sig_m > 0
            best_sp = None
            if dsh is not None:
                ev_sh = psh * (dsh - 1.0) - psa
                if ev_sh >= 0.01:
                    best_sp = ("HOME_SPREAD", ev_sh, dsh, psh)
            if dsa is not None:
                ev_sa = psa * (dsa - 1.0) - psh
                if ev_sa >= 0.01 and (best_sp is None or ev_sa > best_sp[1]):
                    best_sp = ("AWAY_SPREAD", ev_sa, dsa, psa)
            if best_sp is not None:
                sd, ev_v, dec_v, pm_v = best_sp
                res, pu = _settle_spread(sd, act_m, sp_h, dec_v)
                _emit("SPREAD", sd, ev_v, dec_v, pm_v, res, pu)

        # 3. TOTAL
        if np.isfinite(mu_t) and np.isfinite(sig_t) and sig_t > 0 and pd.notna(r.total_line):
            tl = float(r.total_line)
            dov = american_to_decimal(r.over_odds)
            dun = american_to_decimal(r.under_odds)
            po, pu_p, _ = _total_probs_dist(mu_t, sig_t, tl, t_df)
            markets[idx, 2] = (dov is not None or dun is not None) and sig_t > 0
            best_tot = None
            if dov is not None:
                ev_ov = po * (dov - 1.0) - pu_p
                if ev_ov >= 0.01:
                    best_tot = ("OVER", ev_ov, dov, po)
            if dun is not None:
                ev_un = pu_p * (dun - 1.0) - po
                if ev_un >= 0.01 and (best_tot is None or ev_un > best_tot[1]):
                    best_tot = ("UNDER", ev_un, dun, pu_p)
            if best_tot is not None:
                sd, ev_v, dec_v, pm_v = best_tot
                res, pu = _settle_total(sd, act_t, tl, dec_v)
                _emit("TOTAL", sd, ev_v, dec_v, pm_v, res, pu)

    play_batches.append(pd.DataFrame(play_rows, columns=[
        "agent", "sport", "model_version", "model_family", "build_class", "price_regime",
        "timing_classification", "validated_for_profitability", "game_id", "game_date",
        "calendar_month", "market", "side", "ev", "dec", "p_model", "result", "pnl_u",
        "pnl_usd", "quote_age_minutes",
    ]))
    plays_df = pd.concat(play_batches, ignore_index=True)
    del play_rows, play_batches
    plays_df.sort_values(["game_date", "game_id", "market"], kind="stable", inplace=True)
    plays_df.to_parquet(out / "plays_2025_timing_repaired.parquet", index=False)
    decisions = joined[["sport", "agent", "game_id", "model_family", "model_version",
                        "price_regime", "p_home", "home_win", "owner_refit"]].copy()
    decisions["timing_ok"] = timing_ok
    decisions["hard_reject"] = rejected
    decisions[["ML", "SPREAD", "TOTAL"]] = markets
    matched_rows, rebuilt_status = compare_rebuilds(decisions, plays_df)
    v42_vs_v41_gate = historical_gate(decisions, plays_df)

    # ---- Compute Master Accuracy + V4.2 vs V4.1 Matched A/B + Pre-Registered Gate Verdicts ----
    acc_rows: List[Dict[str, Any]] = []
    for (sp, ag, mv, horizon), grp in fc.groupby(["sport", "agent", "model_version", "requested_regime"]):
        y = grp["home_win"].values.astype(float)
        p = grp["p_home"].values.astype(float)
        ok = np.isfinite(y) & np.isfinite(p)
        y, p = y[ok], p[ok]
        if len(y) == 0:
            continue
        c_int, c_slp = calibration_intercept_slope(y, p)
        m_mae = float((grp["actual_margin"] - grp["pred_margin"]).abs().mean()) if grp["pred_margin"].notna().any() else None
        t_mae = float((grp["actual_total"] - grp["pred_total"]).abs().mean()) if grp["pred_total"].notna().any() else None
        acc_rows.append({
            "sport": sp, "agent": ag, "model_version": mv,
            "model_family": str(grp["model_family"].iloc[0]), "price_regime": horizon,
            "build_class": "OWNER_REFIT" if grp.owner_refit.iloc[0] else _build_class(ag, mv),
            "n_games": int(len(y)),
            "eligible_games": int((univ["sport"] == sp).sum()),
            "accuracy_pct": round(100.0 * float(np.mean((p >= 0.5) == (y == 1.0))), 2),
            "log_loss": round(float(log_loss_vec(y, p).mean()), 5),
            "brier": round(float(brier_vec(y, p).mean()), 5),
            "ece": round(float(compute_ece(y, p)), 4),
            "cal_slope": round(float(c_slp), 4),
            "cal_intercept": round(float(c_int), 4),
            "margin_mae": round(m_mae, 3) if m_mae is not None else None,
            "total_mae": round(t_mae, 3) if t_mae is not None else None,
        })

    # ---- Betting Summary (Flat 1u & $100) separated by Validated vs Descriptive Timing ----
    bet_rows: List[Dict[str, Any]] = []
    for (sp, ag, mv, reg, tcls, val_prof), grp in plays_df.groupby(
        ["sport", "agent", "model_version", "price_regime", "timing_classification", "validated_for_profitability"]
    ):
        for thr in (0.01, 0.03, 0.05, 0.10):
            sub = grp[grp["ev"] >= thr]
            if len(sub) == 0:
                continue
            for mkt in ("ALL", "ML", "SPREAD", "TOTAL"):
                ms = sub if mkt == "ALL" else sub[sub["market"] == mkt]
                if len(ms) == 0:
                    continue
                pnl_u = ms["pnl_u"].values.astype(float)
                n_p = int(len(ms))
                uniq_gm = int(ms[["game_id", "market"]].drop_duplicates().shape[0])
                tot_u = float(pnl_u.sum())
                roi = 100.0 * tot_u / n_p
                dd_u = _max_drawdown(pnl_u)
                lo, hi = _game_clustered_roi_ci(ms["game_date"].values, pnl_u, np.ones(n_p), n_boot=1500, seed=42)
                # Extreme longshot (dec > 5) ML overconfidence bias
                ls_bias = None
                ls_n = 0
                if mkt == "ML":
                    ls = ms[ms["dec"] > 5.0]
                    ls_n = int(len(ls))
                    if ls_n > 0:
                        ls_bias = round(float(ls["p_model"].mean() - (ls["result"] == "WIN").mean()), 4)
                bet_rows.append({
                    "sport": sp, "agent": ag, "model_version": mv,
                    "build_class": ms["build_class"].iloc[0],
                    "price_regime": reg,
                    "timing_classification": tcls,
                    "validated_for_profitability": bool(val_prof),
                    "edge_threshold_pct": round(thr * 100.0, 1),
                    "market": mkt,
                    "plays": n_p,
                    "unique_game_market_exposures": uniq_gm,
                    "wins": int((ms["result"] == "WIN").sum()),
                    "losses": int((ms["result"] == "LOSS").sum()),
                    "pushes": int((ms["result"] == "PUSH").sum()),
                    "net_u": round(tot_u, 2),
                    "net_usd": round(tot_u * 100.0, 2),
                    "roi_pct": round(roi, 2),
                    "roi_after_1pct_slip_pct": round(roi - 1.0, 2),
                    "roi_after_2pct_slip_pct": round(roi - 2.0, 2),
                    "roi_ci95_lo_pct": round(lo * 100.0, 2),
                    "roi_ci95_hi_pct": round(hi * 100.0, 2),
                    "max_dd_u": round(dd_u, 2),
                    "max_dd_usd": round(dd_u * 100.0, 2),
                    "longshot_dec_gt5_n": ls_n,
                    "longshot_dec_gt5_bias": ls_bias,
                })

    # ---- Monthly Summary for Primary Verified & Descriptive Horizons ----
    monthly_rows: List[Dict[str, Any]] = []
    for (sp, ag, mv, reg, val_prof, mo), grp in plays_df[plays_df["ev"] >= 0.03].groupby(
        ["sport", "agent", "model_version", "price_regime", "validated_for_profitability", "calendar_month"]
    ):
        pu = float(grp["pnl_u"].sum())
        monthly_rows.append({
            "sport": sp, "agent": ag, "model_version": mv, "price_regime": reg,
            "validated_for_profitability": bool(val_prof), "month": mo,
            "plays": int(len(grp)), "net_u": round(pu, 2), "net_usd": round(pu * 100.0, 2),
            "roi_pct": round(100.0 * pu / len(grp), 2),
        })

    summary = {
        "schema_version": 3, "rebuilt_status": rebuilt_status,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision_ref": "REPLAY-2025-02",
        "evidence_classification": "HISTORICAL_DEVELOPMENT_EVIDENCE",
        "polymarket_us_2025": "UNAVAILABLE",
        "timing_audit": {
            "total_forecast_price_pairs_audited": int(len(joined)),
            "timing_classification_counts": timing_counts,
            "timing_by_sport_regime": timing_by_sport_regime,
            "hard_exclusions_by_sport_regime_reason": exclusion_counts,
            "closing_input_contamination_violations": timing_counts.get("CLOSING_INPUT_CONTAMINATION_REJECTED", 0),
            "unpriced_forecasts": int(len(fc) - joined[["agent", "sport", "game_id", "model_version", "requested_regime"]].drop_duplicates().shape[0]),
        },
        "v42_vs_v41_preregistered_gate": v42_vs_v41_gate,
        "matched_3agent_timing_repaired": matched_rows,
        "master_accuracy": acc_rows,
        "monthly_3pct": monthly_rows,
    }
    # Insufficient sample statistics serialize as null, never zero or NaN.
    summary = json.loads(json.dumps(summary, default=float), parse_constant=lambda _: None)
    (out / "timing_repaired_2025_summary.json").write_text(json.dumps(
        summary, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    pd.DataFrame(bet_rows).to_csv(out / "timing_repaired_2025_betting.csv", index=False)
    print(f"DONE: plays={len(plays_df):,}, pairs_audited={len(joined):,}")
    print("TIMING COUNTS:", json.dumps(timing_counts, indent=2))
    return summary


if __name__ == "__main__":
    run_timing_repaired_evaluation()
