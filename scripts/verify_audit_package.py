#!/usr/bin/env python3
"""Standalone Independent Audit Package Verifier (v2 — Full 14-Category Reconstruction).

CRITICAL DESIGN PRINCIPLE:
  This script intentionally does NOT import metric, bootstrap, correlation, LOMO,
  execution, or bias functions from `betting_analyst.audit_verify`. Every mathematical
  formula is independently re-implemented from first principles using NumPy/SciPy/pandas/sklearn
  so defects in the production audit pipeline cannot hide behind shared helper code.

Independently reconstructs and verifies all 14 required categories from exported CSV/JSON files:
  1.  Core predictive metrics (n_games, log_loss, brier, brier_skill_score, ece, margin_mae, total_mae, accuracy, roc_auc)
  2.  Matched market benchmarks (close & open ML LL/Brier, Vegas Spread/Total MAE incl. pushes)
  3.  Paired market performance differences (ll_diff_model_minus_market, mae_diff_model_minus_vegas)
  4.  Confidence intervals (independent block-bootstrap 95% CI & exact cluster-count check)
  5.  Provider correlations (raw prob, log-odds, residual, mean |ΔP|, opposite-side rate)
  6.  Market-relative correlations ((p_a - p_mkt) vs (p_b - p_mkt))
  7.  Ensemble & OOF stacking performance (exact matched post-warmup individual vs stacked!)
  8.  Leave-one-model-out experiments (every without_k variant)
  9.  Feature ablation results (all 5 sports, exact ΔLL arithmetic & verdict consistency)
  10. Modeled maker & taker profitability (historical sportsbook price simulation + exchange replay)
  11. Execution sensitivity (+0c, +1c, +2c, +3c adverse price stress + monotonic checks)
  12. Modeled fill rates (exact 100% / 35% / 0% adverse-selection fill rate reconstruction)
  13. CLV (modeled execution CLV + Arena pregame CLV coverage & placeholder exclusion)
  14. Timing contamination & Bias segmentation (independently recomputed from raw CSVs / Arena ledger)

Also enforces strict completeness: missing expected experiments, sports, or metrics FAIL
verification unless explicitly marked `UNAVAILABLE`.

Usage:
    python3 scripts/verify_audit_package.py /opt/quant-v2-independent-audit/quant-v2-independent-audit
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SPORTS = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")
REQUIRED_REPORTS = (
    "EXECUTIVE_SUMMARY.md",
    "ORIGINAL_CLAIMS_VERIFICATION.md",
    "MODEL_ARCHITECTURE_AUDIT.md",
    "MODEL_INDEPENDENCE_REPORT.md",
    "DATA_LEAKAGE_AUDIT.md",
    "EXECUTION_INTEGRITY_REPORT.md",
    "CORRECTED_BACKTEST_RESULTS.md",
    "FEATURE_ABLATION_REPORT.md",
    "BIAS_ANALYSIS.md",
    "REMEDIATION_LOG.md",
    "OUTSTANDING_ISSUES.md",
    "REPRODUCTION_GUIDE.md",
)
REQUIRED_MANIFESTS = (
    "experiment_manifest.json",
    "model_registry.json",
    "dataset_manifest.json",
    "provider_availability.json",
    "integrity_checks.json",
)
REQUIRED_ABLATION_KEYS = (
    "no_k3_kalman",
    "no_score_luck_fade",
    "no_past_close_odds",
    "no_elo_ridge",
    "no_four_factors_eff",
    "no_rest_fatigue_b2b",
    "no_hca_venue",
    "no_sport_specific_qb_goalie_weather",
    "no_mc_blend_pure_analytical",
)
VALID_VERIFICATION_TIERS = {"HISTORICALLY_RECONSTRUCTED", "TIMESTAMP_VERIFIED_PROSPECTIVE"}


# ---------------------------------------------------------------------------
# Independent first-principles math implementations (ZERO shared imports!)
# ---------------------------------------------------------------------------

def _indep_parse_utc(raw: Any) -> datetime | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _indep_logloss_vec(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    yf = y.astype(np.float64)
    return -(yf * np.log(pc) + (1.0 - yf) * np.log(1.0 - pc))


def _indep_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    pc = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    yf = y.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(len(yf))
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (pc >= lo) & (pc <= hi if i == n_bins - 1 else pc < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / total) * abs(float(pc[m].mean()) - float(yf[m].mean()))
    return float(ece)


def _indep_block_bootstrap(dates: list[str], vals: np.ndarray, n_boot: int = 600, seed: int = 1337) -> tuple[float, float, int]:
    """Independent date-cluster bootstrap using explicit cluster-index sampling."""
    mask = np.isfinite(vals)
    v = vals[mask].astype(np.float64)
    d = [str(x)[:10] for x, ok in zip(dates, mask) if ok]
    buckets: dict[str, list[float]] = {}
    for dt_s, val in zip(d, v):
        buckets.setdefault(dt_s, []).append(float(val))
    keys = sorted(buckets.keys())
    n_c = len(keys)
    if n_c < 2:
        m = float(v.mean()) if len(v) else 0.0
        return m, m, n_c
    sums = np.array([sum(buckets[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(buckets[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c))
    means = sums[draws].sum(axis=1) / cnts[draws].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), n_c


def _indep_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 5:
        return None
    x = a[ok] - a[ok].mean()
    y = b[ok] - b[ok].mean()
    denom = float(math.sqrt(float((x * x).sum()) * float((y * y).sum())))
    if denom < 1e-12:
        return None
    return float((x * y).sum() / denom)


def _indep_exec_sim(
    df: pd.DataFrame,
    entry_col: str,
    close_col: str,
    mode: str,
    thr_pct: float,
    half_spread_cents: float = 1.0,
    theta: float = 0.01,
) -> dict[str, Any]:
    """Independent from-scratch implementation of modeled sportsbook price execution."""
    sub = df.dropna(subset=["p_home", entry_col, "home_win"]).copy()
    p_m = np.clip(sub["p_home"].to_numpy(dtype=np.float64), 0.02, 0.98)
    p_e = np.clip(sub[entry_col].to_numpy(dtype=np.float64), 0.05, 0.95)
    y_h = sub["home_win"].to_numpy(dtype=int)
    p_c = (
        np.clip(sub[close_col].to_numpy(dtype=np.float64), 0.02, 0.98)
        if close_col in sub.columns
        else np.full(len(sub), np.nan)
    )
    bet_h = p_m >= p_e
    sp = np.where(bet_h, p_m, 1.0 - p_m)
    se = np.where(bet_h, p_e, 1.0 - p_e)
    sc = np.where(bet_h, p_c, 1.0 - p_c)
    sy = np.where(bet_h, y_h, 1 - y_h)
    ok = (se >= 0.12) & (se <= 0.88)
    sp, se, sc, sy = sp[ok], se[ok], sc[ok], sy[ok]

    hs = half_spread_cents / 100.0
    mkr_px = np.maximum(0.02, se - hs)
    ask_raw = se + hs
    fees = theta * np.minimum(np.clip(ask_raw, 0.001, 0.999), 1.0 - np.clip(ask_raw, 0.001, 0.999))
    tkr_px = np.minimum(0.985, ask_raw + fees)

    if mode == "prob_point_edge":
        m_mkr = ((sp - mkr_px) * 100.0) >= thr_pct
        m_tkr = ((sp - tkr_px) * 100.0) >= thr_pct
    else:
        m_mkr = (((sp / mkr_px) - 1.0) * 100.0) >= thr_pct
        m_tkr = (((sp / tkr_px) - 1.0) * 100.0) >= thr_pct

    # Modeled 100% / 35% / 0% adverse-selection fill assumption
    if np.isfinite(sc).any():
        fw = np.where(~np.isfinite(sc), 0.40, np.where(sc <= mkr_px, 1.0, np.where(sc <= mkr_px + 0.02, 0.35, 0.0)))
    else:
        fw = np.full(len(sp), 0.40)

    def _roi_fill_clv(mask: np.ndarray, px_arr: np.ndarray, w_arr: np.ndarray) -> dict[str, Any]:
        n_pos = int(mask.sum())
        if n_pos == 0:
            return {"n_positions": 0, "n_filled": 0, "fill_rate": 0.0, "roi_pct": None, "clv_cents": None}
        px = np.clip(px_arr[mask], 0.02, 0.985)
        w = w_arr[mask]
        yy = sy[mask]
        cc = sc[mask]
        fm = w > 0
        if not fm.any():
            return {"n_positions": n_pos, "n_filled": 0, "fill_rate": 0.0, "roi_pct": None, "clv_cents": None}
        pnl = np.where(yy == 1, w * (1.0 / px - 1.0), -w)
        roi = float(pnl.sum() / w.sum() * 100.0)
        clv_ok = np.isfinite(cc) & fm
        clv = float(np.mean((cc[clv_ok] - px[clv_ok]) * 100.0)) if clv_ok.any() else None
        return {
            "n_positions": n_pos,
            "n_filled": int(fm.sum()),
            "fill_rate": round(float(w.mean()), 4),
            "roi_pct": round(roi, 2),
            "clv_cents": round(clv, 2) if clv is not None else None,
        }

    out = {
        "hypothetical_maker_100pct": _roi_fill_clv(m_mkr, mkr_px, np.ones(len(sp))),
        "conservative_simulated_maker": _roi_fill_clv(m_mkr, mkr_px, fw),
        "executable_taker": _roi_fill_clv(m_tkr, tkr_px, np.ones(len(sp))),
        "taker_stress": {},
    }
    for adv in (0.0, 1.0, 2.0, 3.0):
        out["taker_stress"][f"+{adv:g}c"] = _roi_fill_clv(m_tkr, tkr_px + adv / 100.0, np.ones(len(sp)))
    return out


# ---------------------------------------------------------------------------
# Full 14-Category Package Verifier
# ---------------------------------------------------------------------------

def verify_package(pkg_dir: Path, *, tol: float = 1e-4, ci_tol: float = 0.0045) -> dict[str, Any]:
    pkg_dir = Path(pkg_dir)
    errors: list[str] = []
    checks_passed: dict[str, int] = {
        "completeness": 0,
        "core_predictive": 0,
        "matched_market_benchmarks": 0,
        "paired_market_deltas": 0,
        "confidence_intervals": 0,
        "provider_correlations": 0,
        "market_relative_correlations": 0,
        "ensemble_and_stacking": 0,
        "lomo_experiments": 0,
        "feature_ablations": 0,
        "modeled_execution_and_fills": 0,
        "execution_sensitivity": 0,
        "clv_and_timing_contamination": 0,
        "bias_segmentation": 0,
    }

    def _chk_close(label: str, reported: Any, recalc: Any, abs_tol: float, bucket: str) -> None:
        if reported is None or recalc is None:
            if reported is None and recalc is None:
                checks_passed[bucket] += 1
                return
            errors.append(f"{label}: missing value (reported={reported}, recalc={recalc})")
            return
        if abs(float(reported) - float(recalc)) > abs_tol:
            errors.append(f"{label}: mismatch reported={reported} vs indep_recalc={recalc} (tol={abs_tol})")
        else:
            checks_passed[bucket] += 1

    # --- 0. Strict Completeness Check ---
    for fname in REQUIRED_MANIFESTS + REQUIRED_REPORTS:
        if not (pkg_dir / fname).exists():
            errors.append(f"COMPLETENESS: missing required file {fname}")
        else:
            checks_passed["completeness"] += 1

    if not (pkg_dir / "experiment_manifest.json").exists():
        return {"passed": False, "errors": errors, "checks_passed": checks_passed}

    manifest = json.loads((pkg_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
    bt_all = json.loads((pkg_dir / "statistical_tests" / "corrected_backtest_summary.json").read_text(encoding="utf-8"))
    ablat = json.loads((pkg_dir / "statistical_tests" / "feature_ablations.json").read_text(encoding="utf-8"))
    bias_rep = json.loads((pkg_dir / "statistical_tests" / "bias_analysis.json").read_text(encoding="utf-8"))
    arena_rep = json.loads((pkg_dir / "execution_results" / "arena_and_pm_forensics.json").read_text(encoding="utf-8"))

    experiments = manifest.get("experiments") or []
    if len(experiments) == 0:
        errors.append("COMPLETENESS: experiment_manifest has 0 experiments")

    # Verify every sport has all expected models present
    by_sport_dfs: dict[str, dict[str, pd.DataFrame]] = {}
    for exp in experiments:
        eid = str(exp.get("experiment_id") or "")
        sp = str(exp.get("sport") or "").upper()
        mkey = str(exp.get("provider_key") or "")
        v_tier = str(exp.get("verification_tier") or "")
        if v_tier not in VALID_VERIFICATION_TIERS:
            errors.append(f"{eid}: missing or invalid verification_tier={v_tier!r}")
        pred_file = pkg_dir / str(exp.get("predictions_file") or "")
        if not pred_file.exists():
            errors.append(f"{eid}: missing predictions file {pred_file}")
            continue
        df = pd.read_csv(pred_file)
        by_sport_dfs.setdefault(sp, {})[mkey] = df

        # Basic structural & timestamp integrity check
        if {"train_cutoff_date", "game_date"}.issubset(df.columns):
            if int((df["train_cutoff_date"].astype(str).str[:10] > df["game_date"].astype(str).str[:10]).sum()) > 0:
                errors.append(f"{eid}: FUTURE_LEAKAGE train_cutoff_date > game_date")
        if v_tier == "TIMESTAMP_VERIFIED_PROSPECTIVE":
            if not {"prediction_utc", "scheduled_start_utc"}.issubset(df.columns):
                errors.append(f"{eid}: prospective tier missing timestamp columns")
            else:
                for pr, sr in zip(df["prediction_utc"], df["scheduled_start_utc"]):
                    pdt, sdt = _indep_parse_utc(pr), _indep_parse_utc(sr)
                    if pdt is None or sdt is None or pdt >= sdt:
                        errors.append(f"{eid}: prospective tier invalid/post-start timestamp")
                        break

        rep_md = ((bt_all.get(sp) or {}).get("models") or {}).get(mkey)
        if not isinstance(rep_md, dict):
            errors.append(f"{eid}: missing from corrected_backtest_summary.json")
            continue

        # --- 1. Core Predictive Metrics (Independent Math) ---
        y = df["home_win"].to_numpy(dtype=int)
        p = np.clip(df["p_home"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        ll_v = _indep_logloss_vec(y, p)
        br_v = (p - y) ** 2
        base_br = float(np.mean((y.mean() - y) ** 2))
        bss = 1.0 - float(br_v.mean()) / max(base_br, 1e-9)
        acc = float(((p >= 0.5).astype(int) == y).mean())
        ece = _indep_ece(y, p)
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None

        _chk_close(f"{eid}.n_games", rep_md.get("n_games"), len(df), 0, "core_predictive")
        _chk_close(f"{eid}.log_loss", rep_md.get("log_loss"), float(ll_v.mean()), tol, "core_predictive")
        _chk_close(f"{eid}.brier", rep_md.get("brier"), float(br_v.mean()), tol, "core_predictive")
        _chk_close(f"{eid}.bss", rep_md.get("brier_skill_score"), bss, tol, "core_predictive")
        _chk_close(f"{eid}.accuracy", rep_md.get("accuracy"), acc, tol, "core_predictive")
        _chk_close(f"{eid}.ece", rep_md.get("ece"), ece, tol, "core_predictive")
        _chk_close(f"{eid}.roc_auc", rep_md.get("roc_auc"), auc, tol, "core_predictive")

        if {"pred_margin", "actual_margin"}.issubset(df.columns) and df["pred_margin"].notna().any():
            sub_m = df.dropna(subset=["pred_margin", "actual_margin"])
            _chk_close(f"{eid}.margin_mae", rep_md.get("margin_mae"), float(np.abs(sub_m["pred_margin"] - sub_m["actual_margin"]).mean()), 2e-4, "core_predictive")
        if {"pred_total", "actual_total"}.issubset(df.columns) and df["pred_total"].notna().any():
            sub_t = df.dropna(subset=["pred_total", "actual_total"])
            _chk_close(f"{eid}.total_mae", rep_md.get("total_mae"), float(np.abs(sub_t["pred_total"] - sub_t["actual_total"]).mean()), 2e-4, "core_predictive")

        # --- 2, 3, 4. Matched Market Benchmarks, Paired Differences, & Block-Bootstrap CIs ---
        for mcol, rep_key in (("close_p_home", "matched_market_ml"), ("open_p_home", "matched_open_market_ml")):
            if mcol in df.columns and df[mcol].notna().sum() >= 20:
                sub_mk = df.dropna(subset=[mcol])
                rep_mk = rep_md.get(rep_key)
                if not isinstance(rep_mk, dict):
                    errors.append(f"{eid}: missing {rep_key} despite {len(sub_mk)} matched rows")
                    continue
                ym = sub_mk["home_win"].to_numpy(dtype=int)
                pm = sub_mk["p_home"].to_numpy(dtype=np.float64)
                pk = sub_mk[mcol].to_numpy(dtype=np.float64)
                ll_m = _indep_logloss_vec(ym, pm)
                ll_k = _indep_logloss_vec(ym, pk)
                diff_v = ll_m - ll_k
                _chk_close(f"{eid}.{rep_key}.n_matched", rep_mk.get("n_matched"), len(sub_mk), 0, "matched_market_benchmarks")
                _chk_close(f"{eid}.{rep_key}.market_ll", rep_mk.get("market_log_loss"), float(ll_k.mean()), tol, "matched_market_benchmarks")
                _chk_close(f"{eid}.{rep_key}.model_ll", rep_mk.get("model_log_loss"), float(ll_m.mean()), tol, "matched_market_benchmarks")
                _chk_close(f"{eid}.{rep_key}.ll_diff", rep_mk.get("ll_diff_model_minus_market"), float(diff_v.mean()), tol, "paired_market_deltas")

                # Independent block-bootstrap CI & exact cluster count check
                ci_lo, ci_hi, n_cl = _indep_block_bootstrap(sub_mk["game_date"].astype(str).tolist(), diff_v, n_boot=600)
                rep_ci = rep_mk.get("ll_diff_ci") or {}
                _chk_close(f"{eid}.{rep_key}.ci_clusters", rep_ci.get("n_clusters"), n_cl, 0, "confidence_intervals")
                _chk_close(f"{eid}.{rep_key}.ci_lo", rep_ci.get("ci_lo"), ci_lo, ci_tol, "confidence_intervals")
                _chk_close(f"{eid}.{rep_key}.ci_hi", rep_ci.get("ci_hi"), ci_hi, ci_tol, "confidence_intervals")

        # Matched Spread & Total MAE INCLUDING PUSHES
        if {"close_spread_home", "pred_margin", "actual_margin"}.issubset(df.columns):
            sub_sp = df.dropna(subset=["close_spread_home", "pred_margin", "actual_margin"])
            if len(sub_sp) >= 10:
                rep_sp = rep_md.get("matched_spread") or {}
                ae_mod = np.abs(sub_sp["pred_margin"].to_numpy(dtype=float) - sub_sp["actual_margin"].to_numpy(dtype=float))
                ae_veg = np.abs((-sub_sp["close_spread_home"].to_numpy(dtype=float)) - sub_sp["actual_margin"].to_numpy(dtype=float))
                pushes = int((np.abs(sub_sp["actual_margin"].to_numpy(dtype=float) + sub_sp["close_spread_home"].to_numpy(dtype=float)) <= 1e-6).sum())
                _chk_close(f"{eid}.spread.n_incl_pushes", rep_sp.get("n_matched_incl_pushes"), len(sub_sp), 0, "matched_market_benchmarks")
                _chk_close(f"{eid}.spread.n_pushes", rep_sp.get("n_pushes"), pushes, 0, "matched_market_benchmarks")
                _chk_close(f"{eid}.spread.vegas_mae", rep_sp.get("vegas_mae_incl_pushes"), float(ae_veg.mean()), 2e-4, "matched_market_benchmarks")
                _chk_close(f"{eid}.spread.mae_diff", rep_sp.get("mae_diff_model_minus_vegas"), float((ae_mod - ae_veg).mean()), 2e-4, "paired_market_deltas")

    # --- 5 & 6. Provider Correlations & Market-Relative Correlations (All 5 Sports) ---
    for sp in SPORTS:
        sl = sp.lower()
        pmap = by_sport_dfs.get(sp) or {}
        if not pmap:
            errors.append(f"COMPLETENESS: missing predictions for sport {sp}")
            continue
        for tag in ("current_providers", "challengers"):
            cpath = pkg_dir / "correlation_matrices" / f"{sl}_{tag}.json"
            if not cpath.exists():
                errors.append(f"COMPLETENESS: missing {cpath.name}")
                continue
            cdata = json.loads(cpath.read_text(encoding="utf-8"))
            provs = cdata.get("providers") or []
            if len(provs) < 2:
                continue
            # Independently inner-join on (game_date, home_team, away_team)
            mrg = None
            for pk in provs:
                d0 = pmap[pk].copy()
                d0["_k"] = d0["game_date"].astype(str).str[:10] + "|" + d0["home_team"].astype(str) + "|" + d0["away_team"].astype(str)
                d0 = d0.drop_duplicates(subset=["_k"])
                if mrg is None:
                    keep = ["_k", "home_win"] + (["close_p_home"] if "close_p_home" in d0.columns else [])
                    mrg = d0[keep].copy()
                    mrg[f"p__{pk}"] = d0["p_home"].to_numpy(dtype=np.float64)
                else:
                    mrg = mrg.merge(d0[["_k", "p_home"]].rename(columns={"p_home": f"p__{pk}"}), on="_k", how="inner")
            _chk_close(f"{sp}.{tag}.n_common", cdata.get("n_common_games"), len(mrg), 0, "provider_correlations")
            mats = cdata.get("matrices") or {}
            y_m = mrg["home_win"].to_numpy(dtype=np.float64)
            mk_m = mrg["close_p_home"].to_numpy(dtype=np.float64) if "close_p_home" in mrg.columns else None
            for i in range(len(provs)):
                for j in range(i + 1, len(provs)):
                    a, b = provs[i], provs[j]
                    pa = np.clip(mrg[f"p__{a}"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
                    pb = np.clip(mrg[f"p__{b}"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
                    _chk_close(f"{sp}.{tag}.raw_corr.{a}_{b}", (mats["raw_prob_corr"][a])[b], _indep_pearson(pa, pb), 2e-4, "provider_correlations")
                    _chk_close(f"{sp}.{tag}.logit_corr.{a}_{b}", (mats["log_odds_corr"][a])[b], _indep_pearson(logit(pa), logit(pb)), 2e-4, "provider_correlations")
                    _chk_close(f"{sp}.{tag}.resid_corr.{a}_{b}", (mats["residual_corr"][a])[b], _indep_pearson(pa - y_m, pb - y_m), 2e-4, "provider_correlations")
                    _chk_close(f"{sp}.{tag}.mad_pp.{a}_{b}", (mats["mean_abs_prob_diff_pp"][a])[b], float(np.abs(pa - pb).mean() * 100.0), 5e-3, "provider_correlations")
                    if mk_m is not None and np.isfinite(mk_m).sum() >= 10:
                        okm = np.isfinite(mk_m)
                        mr_c = _indep_pearson((pa - mk_m)[okm], (pb - mk_m)[okm])
                        opp = float(((pa[okm] > mk_m[okm]) != (pb[okm] > mk_m[okm])).mean())
                        _chk_close(f"{sp}.{tag}.mkt_rel_corr.{a}_{b}", (mats["market_relative_corr"][a])[b], mr_c, 2e-4, "market_relative_correlations")
                        _chk_close(f"{sp}.{tag}.opp_side.{a}_{b}", (mats["opposite_side_rate"][a])[b], opp, 5e-4, "provider_correlations")

        # --- 7 & 8. Ensemble, LOMO, & Post-Warmup Matched Stacking ---
        lpath = pkg_dir / "statistical_tests" / f"{sl}_lomo_ensemble.json"
        if not lpath.exists():
            errors.append(f"COMPLETENESS: missing {lpath.name}")
        else:
            ldata = json.loads(lpath.read_text(encoding="utf-8"))
            for grp_name in ("current_providers", "differentiated_challengers"):
                lg = ldata.get(grp_name) or {}
                m_list = lg.get("models") or []
                if len(m_list) < 2 or int(lg.get("n_common_games") or 0) < 60:
                    continue
                # Reconstruct exact common table (matching market_col filter used in audit)
                mrg = None
                for pk in m_list:
                    d0 = pmap[pk].copy()
                    d0["_k"] = d0["game_date"].astype(str).str[:10] + "|" + d0["home_team"].astype(str) + "|" + d0["away_team"].astype(str)
                    d0 = d0.drop_duplicates(subset=["_k"])
                    if mrg is None:
                        keep = ["_k", "game_date", "home_win"] + [c for c in ("open_p_home", "close_p_home") if c in d0.columns]
                        mrg = d0[keep].copy()
                        mrg[f"p__{pk}"] = np.clip(d0["p_home"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
                    else:
                        mrg = mrg.merge(d0[["_k", "p_home"]].rename(columns={"p_home": f"p__{pk}"}), on="_k", how="inner")
                        mrg[f"p__{pk}"] = np.clip(mrg[f"p__{pk}"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
                mkt_c = "open_p_home" if ("open_p_home" in mrg.columns and mrg["open_p_home"].notna().sum() >= 100) else ("close_p_home" if ("close_p_home" in mrg.columns and mrg["close_p_home"].notna().sum() >= 100) else None)
                if mkt_c:
                    mrg = mrg.dropna(subset=[mkt_c]).copy()
                mrg = mrg.sort_values("game_date", kind="mergesort").reset_index(drop=True)
                y_l = mrg["home_win"].to_numpy(dtype=int)
                P_l = {k: mrg[f"p__{k}"].to_numpy(dtype=np.float64) for k in m_list}
                eq_p = expit(np.mean([logit(P_l[k]) for k in m_list], axis=0))
                _chk_close(f"{sp}.{grp_name}.equal_all.ll", (lg.get("equal_all") or {}).get("log_loss"), float(_indep_logloss_vec(y_l, eq_p, eps=1e-4).mean()), 2e-4, "ensemble_and_stacking")
                # Verify every LOMO variant
                for k in m_list:
                    wo_p = expit(np.mean([logit(P_l[x]) for x in m_list if x != k], axis=0))
                    rep_wo = (lg.get("leave_one_out") or {}).get(f"without_{k}") or {}
                    _chk_close(f"{sp}.{grp_name}.lomo.without_{k}.ll", rep_wo.get("log_loss"), float(_indep_logloss_vec(y_l, wo_p, eps=1e-4).mean()), 2e-4, "lomo_experiments")
                # Verify OOF stacking & EXACT SAME-OOF individual comparisons
                X_all = np.column_stack([logit(P_l[k]) for k in m_list])
                u_dates = sorted(mrg["game_date"].unique())
                eval_u = u_dates[max(1, int(len(u_dates) * 0.30)) :]
                edges = np.linspace(0, len(eval_u), min(8, len(eval_u)) + 1, dtype=int)
                p_st = np.full(len(mrg), np.nan)
                for f in range(len(edges) - 1):
                    d0 = eval_u[edges[f]]
                    d1 = eval_u[edges[f + 1]] if f + 1 < len(edges) - 1 else None
                    tr_m = mrg["game_date"] < d0
                    va_m = (mrg["game_date"] >= d0) & (mrg["game_date"] < d1) if d1 else (mrg["game_date"] >= d0)
                    if int(tr_m.sum()) < 40 or int(va_m.sum()) == 0:
                        continue
                    clf = LogisticRegression(C=0.25, max_iter=500).fit(X_all[tr_m], y_l[tr_m])
                    p_st[va_m] = clf.predict_proba(X_all[va_m])[:, 1]
                ok_s = np.isfinite(p_st)
                rep_st = lg.get("oof_stacked") or {}
                if ok_s.sum() >= 30:
                    _chk_close(f"{sp}.{grp_name}.oof_stacked.n", rep_st.get("n_oof_games"), int(ok_s.sum()), 0, "ensemble_and_stacking")
                    _chk_close(f"{sp}.{grp_name}.oof_stacked.ll", rep_st.get("stacked_log_loss"), float(_indep_logloss_vec(y_l[ok_s], p_st[ok_s], eps=1e-4).mean()), 3e-4, "ensemble_and_stacking")
                    indiv_same = rep_st.get("individual_same_oof")
                    if not isinstance(indiv_same, dict) or not indiv_same:
                        errors.append(f"{sp}.{grp_name}.oof_stacked: missing individual_same_oof matched post-warmup comparisons")
                    else:
                        for k in m_list:
                            ll_k_oof = float(_indep_logloss_vec(y_l[ok_s], P_l[k][ok_s], eps=1e-4).mean())
                            _chk_close(f"{sp}.{grp_name}.oof_same.{k}.ll", (indiv_same.get(k) or {}).get("log_loss"), ll_k_oof, 2e-4, "ensemble_and_stacking")

        # --- 10, 11, 12, 13. Modeled Execution, Sensitivity (+0/+1/+2/+3c), Fill Rates & CLV ---
        epath = pkg_dir / "execution_results" / f"{sl}_execution.json"
        if not epath.exists():
            errors.append(f"COMPLETENESS: missing {epath.name}")
        else:
            edata = json.loads(epath.read_text(encoding="utf-8"))
            ag_ex = edata.get("prod_antigravity") or {}
            ag_df = pmap.get("prod_antigravity")
            if ag_df is not None and ag_ex:
                ref_key = "vs_opening_odds" if "vs_opening_odds" in ag_ex else "vs_closing_odds"
                entry_c = "open_p_home" if ref_key == "vs_opening_odds" else "close_p_home"
                ref_block = ag_ex.get(ref_key) or {}
                if ref_block.get("is_verified_historical_execution") is not False:
                    errors.append(f"{sp}.exec: sportsbook price simulation must declare is_verified_historical_execution=False")
                if (ref_block.get("verified_fills") or {}).get("status") != "UNAVAILABLE":
                    errors.append(f"{sp}.exec: verified_fills must be UNAVAILABLE")
                for mode in ("prob_point_edge", "ev_pct_edge"):
                    for thr in (1.0, 2.0, 3.0, 5.0, 7.5, 10.0):
                        tk = f"{thr:g}%"
                        rep_t = ((ref_block.get("thresholds") or {}).get(mode) or {}).get(tk)
                        if not isinstance(rep_t, dict):
                            errors.append(f"{sp}.exec.{mode}.{tk}: missing threshold block")
                            continue
                        ind = _indep_exec_sim(ag_df, entry_c, "close_p_home", mode, thr)
                        for bname in ("hypothetical_maker_100pct", "conservative_simulated_maker", "executable_taker"):
                            rb = rep_t.get(bname) or {}
                            ib = ind[bname]
                            _chk_close(f"{sp}.exec.{mode}.{tk}.{bname}.n_pos", rb.get("n_positions"), ib["n_positions"], 0, "modeled_execution_and_fills")
                            _chk_close(f"{sp}.exec.{mode}.{tk}.{bname}.fill_rate", rb.get("fill_rate"), ib["fill_rate"], 5e-4, "modeled_execution_and_fills")
                            _chk_close(f"{sp}.exec.{mode}.{tk}.{bname}.roi", rb.get("roi_pct"), ib["roi_pct"], 0.05, "modeled_execution_and_fills")
                            _chk_close(f"{sp}.exec.{mode}.{tk}.{bname}.clv", rb.get("clv_cents"), ib["clv_cents"], 0.05, "clv_and_timing_contamination")
                        # Adverse stress +0c/+1c/+2c/+3c exact check + monotonicity
                        st_rep = rep_t.get("adverse_stress_taker") or {}
                        prev_roi = None
                        for adv in ("+0c", "+1c", "+2c", "+3c"):
                            r_roi = (st_rep.get(adv) or {}).get("roi_pct")
                            i_roi = ind["taker_stress"][adv]["roi_pct"]
                            _chk_close(f"{sp}.exec.{mode}.{tk}.stress.{adv}", r_roi, i_roi, 0.05, "execution_sensitivity")
                            if prev_roi is not None and r_roi is not None and float(r_roi) > float(prev_roi) + 0.05:
                                errors.append(f"{sp}.exec.{mode}.{tk}.stress.{adv}: non-monotonic adverse cost ({prev_roi} -> {r_roi})")
                            if r_roi is not None:
                                prev_roi = float(r_roi)

        # --- 14. Bias Segmentation (Independent Recomputation from CSV) ---
        ag_df = pmap.get("prod_antigravity")
        rep_b = ((bias_rep.get(sp) or {}).get("prod_antigravity") or {})
        if ag_df is not None and rep_b:
            y_b = ag_df["home_win"].to_numpy(dtype=np.float64)
            p_b = np.clip(ag_df["p_home"].to_numpy(dtype=np.float64), 1e-4, 1.0 - 1e-4)
            _chk_close(f"{sp}.bias.overall_pp", (rep_b.get("overall") or {}).get("bias_pred_minus_actual_pp"), float((p_b.mean() - y_b.mean()) * 100.0), 0.05, "bias_segmentation")
            if "close_p_home" in ag_df.columns and ag_df["close_p_home"].notna().sum() >= 30:
                mk = ag_df["close_p_home"].to_numpy(dtype=np.float64)
                ok = np.isfinite(mk)
                pe = p_b[ok] - mk[ok]
                spref = rep_b.get("systematic_preference_vs_market") or {}
                _chk_close(f"{sp}.bias.home_vs_mkt_pp", spref.get("mean_home_bias_vs_market_pp"), float(pe.mean() * 100.0), 0.02, "bias_segmentation")
                _chk_close(f"{sp}.bias.picks_away_pct", spref.get("pct_picks_away_over_market"), float((pe < -0.02).mean() * 100.0), 0.05, "bias_segmentation")
                _chk_close(f"{sp}.bias.picks_home_pct", spref.get("pct_picks_home_over_market"), float((pe > 0.02).mean() * 100.0), 0.05, "bias_segmentation")
                udog = (((mk[ok] < 0.5) & (pe > 0.02)) | ((mk[ok] > 0.5) & (pe < -0.02))).mean() * 100.0
                _chk_close(f"{sp}.bias.picks_udog_pct", spref.get("pct_picks_underdog_over_market"), float(udog), 0.05, "bias_segmentation")
            if {"close_total", "pred_total", "actual_total"}.issubset(ag_df.columns):
                tok = ag_df["close_total"].notna() & ag_df["pred_total"].notna() & ag_df["actual_total"].notna()
                if tok.sum() >= 30:
                    lo_pct = float((ag_df.loc[tok, "pred_total"] > ag_df.loc[tok, "close_total"]).mean() * 100.0)
                    _chk_close(f"{sp}.bias.totals_lean_over_pct", (rep_b.get("totals_bias") or {}).get("pct_lean_over"), lo_pct, 0.05, "bias_segmentation")

        # --- 9. Feature Ablations Arithmetic & Completeness Check ---
        sp_ab = ablat.get(sp)
        if not isinstance(sp_ab, dict):
            errors.append(f"ABLATIONS: missing sport {sp}")
        else:
            full_ll = (sp_ab.get("full_model") or {}).get("log_loss")
            ab_map = sp_ab.get("ablations") or {}
            for ak in REQUIRED_ABLATION_KEYS:
                if ak not in ab_map:
                    errors.append(f"ABLATIONS.{sp}: missing required ablation key {ak}")
                    continue
                ad = ab_map[ak]
                if ad.get("status") == "NOT_APPLICABLE_OR_NO_MATCHING_FEATURES":
                    checks_passed["feature_ablations"] += 1
                    continue
                if ak == "no_mc_blend_pure_analytical":
                    _chk_close(f"ABLATIONS.{sp}.{ak}", ad.get("ll_worsening_when_dropped"), float(ad["no_mc_analytical_ll"]) - float(full_ll), 2e-5, "feature_ablations")
                else:
                    delta_exp = float(ad["log_loss_without"]) - float(full_ll)
                    _chk_close(f"ABLATIONS.{sp}.{ak}.delta", ad.get("ll_worsening_when_dropped"), delta_exp, 2e-5, "feature_ablations")
                    exp_v = "HELPS" if delta_exp > 0.0005 else ("HURTS" if delta_exp < -0.0005 else "NEUTRAL")
                    if ad.get("verdict") != exp_v:
                        errors.append(f"ABLATIONS.{sp}.{ak}: verdict={ad.get('verdict')} != expected {exp_v}")

    # --- 13b & 14b. Timing Contamination & Arena CLV Verification ---
    if arena_rep:
        ps0 = int(arena_rep.get("post_start_settled_ge_0m") or 0)
        ps15 = int(arena_rep.get("post_start_settled_ge_15m") or 0)
        ps60 = int(arena_rep.get("post_start_settled_ge_60m") or 0)
        if not (ps0 >= ps15 >= ps60 >= 0):
            errors.append(f"ARENA_TIMING: invalid monotonic post-start counts ({ps0}, {ps15}, {ps60})")
        else:
            checks_passed["clv_and_timing_contamination"] += 1
        sum_sp = sum(int(v) for v in (arena_rep.get("post_start_by_sport") or {}).values())
        _chk_close("ARENA_TIMING.sum_by_sport", sum_sp, ps0, 0, "clv_and_timing_contamination")
        settled = int(arena_rep.get("settled_rows") or 0)
        gen_clv = int(arena_rep.get("genuine_distinct_pregame_clv_settled") or 0)
        if settled > 0:
            _chk_close("ARENA_CLV.coverage_pct", arena_rep.get("genuine_clv_coverage_pct"), round(100.0 * gen_clv / settled, 2), 0.02, "clv_and_timing_contamination")
        # If raw archive JSONL is accessible on this host, independently recount directly from JSONL!
        arch_path = Path(str(arena_rep.get("archive_path") or ""))
        if arch_path.exists():
            raw_recs = [json.loads(line) for line in arch_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            raw_settled = [r for r in raw_recs if r.get("status") in {"WON", "LOST"}]
            re_ps0, re_ps15, re_gen = 0, 0, 0
            for r in raw_settled:
                sn, st, cl = _indep_parse_utc(r.get("snapshot_utc")), _indep_parse_utc(r.get("start_time")), _indep_parse_utc(r.get("closing_captured_utc"))
                if sn and st and sn >= st:
                    re_ps0 += 1
                    if (sn - st).total_seconds() >= 900.0:
                        re_ps15 += 1
                if sn and st and cl and sn < st and sn < cl < st:
                    re_gen += 1
            _chk_close("ARENA_RAW.settled", settled, len(raw_settled), 0, "clv_and_timing_contamination")
            _chk_close("ARENA_RAW.post_start_0m", ps0, re_ps0, 0, "clv_and_timing_contamination")
            _chk_close("ARENA_RAW.post_start_15m", ps15, re_ps15, 0, "clv_and_timing_contamination")
            _chk_close("ARENA_RAW.genuine_clv", gen_clv, re_gen, 0, "clv_and_timing_contamination")

    total_checks = sum(checks_passed.values())
    return {
        "passed": len(errors) == 0 and total_checks > 0,
        "n_experiments_verified": len(experiments),
        "total_independent_checks_passed": total_checks,
        "checks_by_category": checks_passed,
        "n_errors": len(errors),
        "errors": errors[:50],
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: verify_audit_package.py <audit_package_dir>", file=sys.stderr)
        return 2
    res = verify_package(Path(sys.argv[1]))
    print(json.dumps(res, indent=2))
    print(f"Verified {res.get('n_experiments_verified', 0)} experiments | {res.get('total_independent_checks_passed', 0)} independent checks | PASSED={res.get('passed')}")
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
