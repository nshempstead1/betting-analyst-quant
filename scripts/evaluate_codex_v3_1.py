#!/usr/bin/env python3
"""Independent Evaluator for Codex V3.1 Submission vs Frozen Incumbents.

Strictly first-principles implementation (no shared metric imports from model or
audit pipelines). Evaluates:
  1. Direct verification of all 13 private Codex V3.1 prediction CSVs + SHA256
     + point-in-time cutoff checks + exact match against Codex's reported metrics
     and 90% interval coverage + NCAAB sequential Kalman benchmark.
  2. Exact matched-game-ID head-to-head comparison of Codex fundamental
     (`codex_full`), market-informed (`codex_informed`), and market-residual
     (`codex_residual_open`) models against all frozen incumbent models and
     opening/closing markets.
  3. Incremental predictive value beyond opening market prices:
     - Fixed 80% opening market / 20% fundamental log-odds blend (and fixed grid)
     - Strictly chronological out-of-fold (OOF) learned blend weights & L2 stacking
       on exact same post-warmup OOF game IDs.
  4. Pairwise prediction correlations, log-odds correlations, market-relative
     correlations, disagreement rates, and strictly OOF incremental ensemble /
     LOMO contribution (fundamental-only and market-anchored).

Read-only evaluation only. Never modifies model files, production state, or
protected prospective holdouts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPS = 1e-6
SPORTS = ("NHL", "NBA", "NCAAB", "NCAAF", "NFL")
CODEX_VARIANTS = ("codex_full", "codex_informed", "codex_residual_open")
INCUMBENT_KEYS = (
    "prod_antigravity",
    "baseline_elo",
    "baseline_logistic",
    "baseline_home_rate",
    "challenger_claude_bayes",
    "challenger_openai_statespace",
    "challenger_gemini_stat",
    "challenger_gemini_mkt",
)
INCUMBENT_LABELS = {
    "prod_antigravity": "prod_antigravity",
    "baseline_elo": "baseline_elo",
    "baseline_logistic": "baseline_logistic",
    "baseline_home_rate": "baseline_home_rate",
    "challenger_claude_bayes": "ag_baseline_bayes",
    "challenger_openai_statespace": "ag_baseline_statespace",
    "challenger_gemini_stat": "ag_baseline_stat",
    "challenger_gemini_mkt": "ag_baseline_mkt",
}


def _clip_p(p: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _ll_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = _clip_p(p)
    yf = np.asarray(y, dtype=float)
    return -(yf * np.log(pc) + (1.0 - yf) * np.log(1.0 - pc))


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    pc = _clip_p(p)
    yf = np.asarray(y, dtype=float)
    return float(np.mean((pc - yf) ** 2))


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    pc = _clip_p(p)
    yf = np.asarray(y, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    n = len(yf)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (pc >= lo) & (pc <= hi if i == n_bins - 1 else pc < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece_val += (cnt / n) * abs(float(np.mean(pc[mask])) - float(np.mean(yf[mask])))
    return float(ece_val)


def _roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    yf = np.asarray(y, dtype=float)
    pf = np.asarray(p, dtype=float)
    pos = yf == 1.0
    neg = yf == 0.0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(pf)
    ranks = np.empty(len(pf), dtype=float)
    # Average ranks for ties
    sorted_p = pf[order]
    i = 0
    while i < len(sorted_p):
        j = i
        while j + 1 < len(sorted_p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _iso_week_labels(dates: np.ndarray) -> np.ndarray:
    out = []
    for d in dates:
        s = str(d)[:10]
        dt = datetime.strptime(s, "%Y-%m-%d")
        iso = dt.isocalendar()
        out.append(f"{iso[0]}-W{iso[1]:02d}")
    return np.array(out, dtype=object)


def _paired_cluster_bootstrap(
    diffs: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 3000,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Paired cluster bootstrap on observation-level loss differences (model - ref)."""
    arr = np.asarray(diffs, dtype=float)
    cl = np.asarray(cluster_ids, dtype=object)
    valid = np.isfinite(arr)
    arr = arr[valid]
    cl = cl[valid]
    n = len(arr)
    if n == 0:
        return {"n": 0, "n_clusters": 0, "mean": None, "ci_lo": None, "ci_hi": None, "p_two_sided": None}

    uniq, inv = np.unique(cl, return_inverse=True)
    k = len(uniq)
    cluster_sums = np.bincount(inv, weights=arr, minlength=k)
    cluster_cnts = np.bincount(inv, minlength=k).astype(float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot_sums = cluster_sums[idx].sum(axis=1)
    boot_cnts = cluster_cnts[idx].sum(axis=1)
    boot_means = boot_sums / np.maximum(boot_cnts, 1.0)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    mean_val = float(np.mean(arr))
    p_le = float(np.mean(boot_means <= 0.0))
    p_ge = float(np.mean(boot_means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "n": int(n),
        "n_clusters": int(k),
        "mean": round(mean_val, 6),
        "ci_lo": round(float(ci_lo), 6),
        "ci_hi": round(float(ci_hi), 6),
        "p_two_sided": round(p_two, 4),
    }


def _core_metrics(df: pd.DataFrame, p_col: str = "p_home") -> dict[str, Any]:
    y = df["home_win"].astype(float).to_numpy()
    p = _clip_p(df[p_col].astype(float).to_numpy())
    ll = float(np.mean(_ll_vec(y, p)))
    br = _brier(y, p)
    base_rate = float(np.mean(y))
    base_br = base_rate * (1.0 - base_rate)
    bss = 1.0 - br / base_br if base_br > 0 else float("nan")
    acc = float(np.mean((p >= 0.5) == (y == 1.0)))
    out: dict[str, Any] = {
        "n_games": int(len(df)),
        "date_min": str(df["game_date"].min())[:10],
        "date_max": str(df["game_date"].max())[:10],
        "log_loss": round(ll, 6),
        "brier": round(br, 6),
        "brier_skill_score": round(bss, 6),
        "accuracy": round(acc, 6),
        "ece": round(_ece(y, p), 6),
        "roc_auc": round(_roc_auc(y, p), 6),
    }
    if "pred_margin" in df.columns and "actual_margin" in df.columns:
        vm = df["pred_margin"].notna() & df["actual_margin"].notna()
        if int(vm.sum()) > 0:
            out["margin_mae"] = round(float(np.mean(np.abs(df.loc[vm, "pred_margin"] - df.loc[vm, "actual_margin"]))), 6)
    if "pred_total" in df.columns and "actual_total" in df.columns:
        vt = df["pred_total"].notna() & df["actual_total"].notna()
        if int(vt.sum()) > 0:
            out["total_mae"] = round(float(np.mean(np.abs(df.loc[vt, "pred_total"] - df.loc[vt, "actual_total"]))), 6)
    if {"margin_low", "margin_high", "actual_margin"}.issubset(df.columns):
        vmi = df["margin_low"].notna() & df["margin_high"].notna() & df["actual_margin"].notna()
        if int(vmi.sum()) > 0:
            cov_m = ((df.loc[vmi, "actual_margin"] >= df.loc[vmi, "margin_low"]) &
                     (df.loc[vmi, "actual_margin"] <= df.loc[vmi, "margin_high"])).mean()
            out["margin_pi90_coverage"] = round(float(cov_m), 6)
    if {"total_low", "total_high", "actual_total"}.issubset(df.columns):
        vti = df["total_low"].notna() & df["total_high"].notna() & df["actual_total"].notna()
        if int(vti.sum()) > 0:
            cov_t = ((df.loc[vti, "actual_total"] >= df.loc[vti, "total_low"]) &
                     (df.loc[vti, "actual_total"] <= df.loc[vti, "total_high"])).mean()
            out["total_pi90_coverage"] = round(float(cov_t), 6)
    return out


def _fit_oof_simplex_blend(
    dates: np.ndarray,
    y: np.ndarray,
    p_mkt: np.ndarray,
    p_fund: np.ndarray,
    *,
    warmup_frac: float = 0.30,
    min_warmup_games: int = 200,
    retrain_every_dates: int = 7,
) -> dict[str, Any]:
    """Strictly chronological OOF optimization of log-odds weight w in [0, 1]:
    logit(p_blend) = w * logit(p_mkt) + (1 - w) * logit(p_fund).
    Also evaluates strictly OOF L2-regularized logistic stacking [1, logit(p_mkt), logit(p_fund)].
    """
    order = np.argsort(dates, kind="mergesort")
    d_s = dates[order]
    y_s = y[order]
    zm = _logit(p_mkt[order])
    zf = _logit(p_fund[order])

    uniq_dates = np.unique(d_s)
    # Choose warmup date index so at least warmup_frac of dates AND min_warmup_games are strictly prior
    warmup_idx = max(1, int(len(uniq_dates) * warmup_frac))
    while warmup_idx < len(uniq_dates) - 5 and int(np.sum(d_s < uniq_dates[warmup_idx])) < min_warmup_games:
        warmup_idx += 1

    oof_mask = np.zeros(len(y_s), dtype=bool)
    p_oof_simplex = np.full(len(y_s), np.nan)
    p_oof_l2 = np.full(len(y_s), np.nan)
    learned_w_history: list[float] = []
    learned_l2_history: list[list[float]] = []

    grid_w = np.linspace(0.0, 1.0, 201)
    cached_w = 0.80
    cached_beta = np.array([0.0, 0.80, 0.20])

    for i_idx in range(warmup_idx, len(uniq_dates)):
        cur_d = uniq_dates[i_idx]
        tr = d_s < cur_d
        te = d_s == cur_d
        if (i_idx - warmup_idx) % retrain_every_dates == 0:
            # 1D exact grid search on strictly prior dates for simplex weight w
            z_grid = np.outer(grid_w, zm[tr]) + np.outer(1.0 - grid_w, zf[tr])
            p_grid = _sigmoid(z_grid)
            y_tr = y_s[tr]
            losses = -np.mean(y_tr * np.log(np.clip(p_grid, EPS, 1.0 - EPS)) +
                              (1.0 - y_tr) * np.log(np.clip(1.0 - p_grid, EPS, 1.0 - EPS)), axis=1)
            cached_w = float(grid_w[int(np.argmin(losses))])
            learned_w_history.append(cached_w)

            # L2-regularized logistic regression anchored around [0, 1, 0] (shrinks toward pure market!)
            X_tr = np.column_stack([np.ones(int(np.sum(tr))), zm[tr], zf[tr]])
            prior = np.array([0.0, 1.0, 0.0])
            lam = 5.0 / max(1.0, float(len(y_tr)))

            def _obj(beta: np.ndarray) -> float:
                p_hat = _sigmoid(X_tr @ beta)
                ll = float(np.mean(_ll_vec(y_tr, p_hat)))
                pen = 0.5 * lam * float(np.sum((beta - prior) ** 2))
                return ll + pen

            res = minimize(_obj, cached_beta, method="BFGS")
            if res.success and np.all(np.isfinite(res.x)):
                cached_beta = res.x
            learned_l2_history.append([round(float(x), 4) for x in cached_beta])

        p_oof_simplex[te] = _sigmoid(cached_w * zm[te] + (1.0 - cached_w) * zf[te])
        X_te = np.column_stack([np.ones(int(np.sum(te))), zm[te], zf[te]])
        p_oof_l2[te] = _sigmoid(X_te @ cached_beta)
        oof_mask[te] = True

    # Map back to original order
    inv_order = np.argsort(order)
    return {
        "oof_mask": oof_mask[inv_order],
        "p_oof_simplex": p_oof_simplex[inv_order],
        "p_oof_l2": p_oof_l2[inv_order],
        "warmup_date": str(uniq_dates[warmup_idx]),
        "n_oof": int(np.sum(oof_mask)),
        "learned_w_mkt_mean": round(float(np.mean(learned_w_history)), 4) if learned_w_history else None,
        "learned_w_mkt_min": round(float(np.min(learned_w_history)), 4) if learned_w_history else None,
        "learned_w_mkt_max": round(float(np.max(learned_w_history)), 4) if learned_w_history else None,
        "learned_w_mkt_final": round(float(learned_w_history[-1]), 4) if learned_w_history else None,
        "learned_l2_final_beta": learned_l2_history[-1] if learned_l2_history else None,
    }


def _fit_oof_multimodel_stack(
    dates: np.ndarray,
    y: np.ndarray,
    model_probs: dict[str, np.ndarray],
    *,
    warmup_date: str,
    retrain_every_dates: int = 7,
    l2_strength: float = 10.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Strictly chronological OOF non-negative convex + L2 logit stack across multiple models."""
    names = list(model_probs.keys())
    m = len(names)
    order = np.argsort(dates, kind="mergesort")
    d_s = dates[order]
    y_s = y[order]
    Z = np.column_stack([_logit(model_probs[k][order]) for k in names])

    uniq_dates = np.unique(d_s)
    p_oof = np.full(len(y_s), np.nan)
    w_cur = np.ones(m, dtype=float) / m
    b_cur = 0.0
    last_fit_i = -999

    for i_idx, cur_d in enumerate(uniq_dates):
        if str(cur_d) < warmup_date:
            continue
        tr = d_s < cur_d
        te = d_s == cur_d
        if int(np.sum(tr)) < 100:
            continue
        if (i_idx - last_fit_i) >= retrain_every_dates:
            last_fit_i = i_idx
            Z_tr = Z[tr]
            y_tr = y_s[tr]
            n_tr = float(len(y_tr))
            # Softmax-parameterized non-negative weights summing to 1 + intercept + L2 toward uniform
            def _obj(theta: np.ndarray) -> float:
                b0 = theta[0]
                raw = theta[1:]
                ex = np.exp(raw - np.max(raw))
                w = ex / np.sum(ex)
                z_hat = b0 + Z_tr @ w
                ll = float(np.mean(_ll_vec(y_tr, _sigmoid(z_hat))))
                pen = 0.5 * (l2_strength / n_tr) * (b0 ** 2 + float(np.sum((w - 1.0 / m) ** 2)))
                return ll + pen

            init = np.zeros(m + 1, dtype=float)
            res = minimize(_obj, init, method="BFGS")
            if res.success and np.all(np.isfinite(res.x)):
                b_cur = float(res.x[0])
                raw = res.x[1:]
                ex = np.exp(raw - np.max(raw))
                w_cur = ex / np.sum(ex)
        p_oof[te] = _sigmoid(b_cur + Z[te] @ w_cur)

    inv_order = np.argsort(order)
    final_weights = {names[i]: round(float(w_cur[i]), 4) for i in range(m)}
    final_weights["_intercept"] = round(float(b_cur), 4)
    return p_oof[inv_order], final_weights


def _pairwise_corr_stats(p_a: np.ndarray, p_b: np.ndarray, p_ref: np.ndarray | None = None) -> dict[str, Any]:
    pa = _clip_p(p_a)
    pb = _clip_p(p_b)
    za = _logit(pa)
    zb = _logit(pb)
    out: dict[str, Any] = {
        "n": int(len(pa)),
        "prob_corr": round(float(np.corrcoef(pa, pb)[0, 1]), 6),
        "logit_corr": round(float(np.corrcoef(za, zb)[0, 1]), 6),
        "mean_abs_prob_diff": round(float(np.mean(np.abs(pa - pb))), 6),
        "pct_within_1pct": round(float(np.mean(np.abs(pa - pb) <= 0.01)), 4),
        "pct_within_2pct": round(float(np.mean(np.abs(pa - pb) <= 0.02)), 4),
        "pct_within_5pct": round(float(np.mean(np.abs(pa - pb) <= 0.05)), 4),
        "opposite_side_rate": round(float(np.mean((pa >= 0.5) != (pb >= 0.5))), 4),
    }
    if p_ref is not None:
        valid = np.isfinite(p_ref) & (p_ref > 0.0) & (p_ref < 1.0)
        if int(np.sum(valid)) >= 10:
            pr = _clip_p(p_ref[valid])
            zr = _logit(pr)
            da = pa[valid] - pr
            db = pb[valid] - pr
            dza = za[valid] - zr
            dzb = zb[valid] - zr
            out["mkt_rel_prob_corr"] = round(float(np.corrcoef(da, db)[0, 1]), 6) if np.std(da) > 0 and np.std(db) > 0 else None
            out["mkt_rel_logit_corr"] = round(float(np.corrcoef(dza, dzb)[0, 1]), 6) if np.std(dza) > 0 and np.std(dzb) > 0 else None
    return out


def evaluate_all(codex_dir: Path, audit_dir: Path, out_json: Path, out_md: Path) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = json.loads((codex_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
    codex_reported = json.loads((codex_dir / "statistical_tests" / "corrected_backtest_summary.json").read_text(encoding="utf-8"))

    results: dict[str, Any] = {
        "evaluated_utc": now_utc,
        "codex_submission_dir": str(codex_dir),
        "codex_release": manifest.get("release"),
        "codex_source_commit": manifest.get("source_commit"),
        "verification_tier": "HISTORICALLY_RECONSTRUCTED",
        "execution_tier": "NO_EXECUTION",
        "integrity_checks": [],
        "direct_verification": {},
        "ncaab_sequential_kalman_benchmark": {},
        "by_sport": {},
    }

    # ------------------------------------------------------------------
    # 1. Direct Integrity & Reported Metric Verification of all 13 CSVs
    # ------------------------------------------------------------------
    total_checks = 0
    failed_checks = 0
    for exp in manifest["experiments"]:
        sp = str(exp["sport"]).upper()
        pkey = str(exp["provider_key"])
        fpath = codex_dir / exp["predictions_file"]
        sha_actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        sha_ok = sha_actual == exp["sha256"]
        df = pd.read_csv(fpath)

        dup_ids = int(df["game_id"].duplicated().sum())
        bad_probs = int(((df["p_home"] <= 0.0) | (df["p_home"] >= 1.0) | df["p_home"].isna()).sum())
        pit_violations = int((df["train_cutoff_date"].astype(str) >= df["game_date"].astype(str)).sum())
        tier_ok = bool((df["verification_tier"] == "HISTORICALLY_RECONSTRUCTED").all())
        exec_ok = bool((df["execution_tier"] == "NO_EXECUTION").all())
        indep_ok = bool((df["is_independent_provider_submission"].astype(str).str.lower() == "true").all())

        m = _core_metrics(df)
        rep = ((codex_reported.get(sp) or {}).get("models") or {}).get(pkey) or {}
        diffs_vs_reported: dict[str, float] = {}
        max_abs_diff = 0.0
        for field in ("n_games", "log_loss", "brier", "accuracy", "ece", "roc_auc", "margin_mae", "total_mae"):
            if field in rep and field in m:
                d = abs(float(m[field]) - float(rep[field]))
                diffs_vs_reported[field] = round(d, 8)
                max_abs_diff = max(max_abs_diff, d)

        # Verify matched open & close market metrics directly from Codex export
        y = df["home_win"].astype(float).to_numpy()
        p = _clip_p(df["p_home"].astype(float).to_numpy())
        dates_day = df["game_date"].astype(str).str[:10].to_numpy()
        dates_wk = _iso_week_labels(dates_day)

        open_stats = None
        if "open_p_home" in df.columns and df["open_p_home"].notna().any():
            vm = df["open_p_home"].notna() & (df["open_p_home"] > 0) & (df["open_p_home"] < 1)
            if int(vm.sum()) > 0:
                po = _clip_p(df.loc[vm, "open_p_home"].astype(float).to_numpy())
                ll_m = _ll_vec(y[vm], p[vm])
                ll_o = _ll_vec(y[vm], po)
                open_stats = {
                    "n_matched": int(vm.sum()),
                    "open_market_ll": round(float(np.mean(ll_o)), 6),
                    "model_ll": round(float(np.mean(ll_m)), 6),
                    "diff_model_minus_open": round(float(np.mean(ll_m - ll_o)), 6),
                    "ci_week": _paired_cluster_bootstrap(ll_m - ll_o, dates_wk[vm]),
                    "ci_day": _paired_cluster_bootstrap(ll_m - ll_o, dates_day[vm]),
                }
                if "matched_open_market_ml" in rep:
                    d_om = abs(open_stats["open_market_ll"] - float(rep["matched_open_market_ml"]["market_log_loss"]))
                    diffs_vs_reported["open_market_ll"] = round(d_om, 8)
                    max_abs_diff = max(max_abs_diff, d_om)

        close_stats = None
        if "close_p_home" in df.columns and df["close_p_home"].notna().any():
            vc = df["close_p_home"].notna() & (df["close_p_home"] > 0) & (df["close_p_home"] < 1)
            if int(vc.sum()) > 0:
                pc = _clip_p(df.loc[vc, "close_p_home"].astype(float).to_numpy())
                ll_m = _ll_vec(y[vc], p[vc])
                ll_c = _ll_vec(y[vc], pc)
                close_stats = {
                    "n_matched": int(vc.sum()),
                    "close_market_ll": round(float(np.mean(ll_c)), 6),
                    "model_ll": round(float(np.mean(ll_m)), 6),
                    "diff_model_minus_close": round(float(np.mean(ll_m - ll_c)), 6),
                    "ci_week": _paired_cluster_bootstrap(ll_m - ll_c, dates_wk[vc]),
                    "ci_day": _paired_cluster_bootstrap(ll_m - ll_c, dates_day[vc]),
                }
                if "matched_market_ml" in rep:
                    d_cm = abs(close_stats["close_market_ll"] - float(rep["matched_market_ml"]["market_log_loss"]))
                    diffs_vs_reported["close_market_ll"] = round(d_cm, 8)
                    max_abs_diff = max(max_abs_diff, d_cm)

        passed = (
            sha_ok and dup_ids == 0 and bad_probs == 0 and pit_violations == 0
            and tier_ok and exec_ok and indep_ok and max_abs_diff <= 1e-4
        )
        total_checks += 1
        if not passed:
            failed_checks += 1

        results["direct_verification"][f"{sp}_{pkey}"] = {
            "passed": passed,
            "sha256_match": sha_ok,
            "dup_ids": dup_ids,
            "bad_probs": bad_probs,
            "pit_cutoff_violations": pit_violations,
            "max_abs_diff_vs_reported": round(max_abs_diff, 8),
            "diffs_vs_reported": diffs_vs_reported,
            "metrics": m,
            "vs_open_market": open_stats,
            "vs_close_market": close_stats,
        }

    results["integrity_summary"] = {
        "exports_checked": total_checks,
        "exports_passed": total_checks - failed_checks,
        "exports_failed": failed_checks,
        "all_passed": failed_checks == 0,
    }

    # ------------------------------------------------------------------
    # 2. NCAAB Sequential Kalman Benchmark Verification (7,412 games)
    # ------------------------------------------------------------------
    seq_path = codex_dir / "benchmarks" / "ncaab_codex_sequential_kalman.csv"
    ncaab_full_path = codex_dir / "predictions" / "ncaab_codex_full.csv"
    if seq_path.exists() and ncaab_full_path.exists():
        df_seq = pd.read_csv(seq_path)
        df_cf = pd.read_csv(ncaab_full_path)
        merged_seq = df_cf.merge(df_seq, on="game_id", how="inner")
        y_s = merged_seq["home_win"].astype(float).to_numpy()
        p_seq = _clip_p(merged_seq["sequential"].astype(float).to_numpy())
        p_cf = _clip_p(merged_seq["p_home"].astype(float).to_numpy())
        wk_s = _iso_week_labels(merged_seq["game_date"].astype(str).str[:10].to_numpy())
        day_s = merged_seq["game_date"].astype(str).str[:10].to_numpy()
        ll_seq = _ll_vec(y_s, p_seq)
        ll_cf = _ll_vec(y_s, p_cf)
        seq_res: dict[str, Any] = {
            "n_matched": int(len(merged_seq)),
            "sequential_kalman_ll": round(float(np.mean(ll_seq)), 6),
            "sequential_kalman_brier": round(_brier(y_s, p_seq), 6),
            "codex_full_ll": round(float(np.mean(ll_cf)), 6),
            "diff_full_minus_sequential": round(float(np.mean(ll_cf - ll_seq)), 6),
            "ci_week_full_minus_seq": _paired_cluster_bootstrap(ll_cf - ll_seq, wk_s),
            "ci_day_full_minus_seq": _paired_cluster_bootstrap(ll_cf - ll_seq, day_s),
            "reported_sequential_ll": 0.51638,
            "reported_codex_full_ll": 0.52284,
        }
        # Also compare sequential Kalman vs prod_antigravity & open market on exact overlap!
        ag_ncaab_path = audit_dir / "predictions" / "ncaab_prod_antigravity.csv"
        if ag_ncaab_path.exists():
            df_ag = pd.read_csv(ag_ncaab_path)[["game_id", "p_home", "open_p_home", "close_p_home"]].rename(
                columns={"p_home": "p_ag", "open_p_home": "ag_open", "close_p_home": "ag_close"}
            )
            m3 = merged_seq.merge(df_ag, on="game_id", how="inner")
            m3_open = m3[m3["open_p_home"].notna() & (m3["open_p_home"] > 0) & (m3["open_p_home"] < 1)].copy()
            y3 = m3["home_win"].astype(float).to_numpy()
            wk3 = _iso_week_labels(m3["game_date"].astype(str).str[:10].to_numpy())
            ll_seq3 = _ll_vec(y3, m3["sequential"].to_numpy())
            ll_ag3 = _ll_vec(y3, m3["p_ag"].to_numpy())
            ll_cf3 = _ll_vec(y3, m3["p_home"].to_numpy())
            seq_res["vs_prod_antigravity_matched"] = {
                "n_matched": int(len(m3)),
                "sequential_kalman_ll": round(float(np.mean(ll_seq3)), 6),
                "prod_antigravity_ll": round(float(np.mean(ll_ag3)), 6),
                "codex_full_ll": round(float(np.mean(ll_cf3)), 6),
                "diff_seq_minus_ag": round(float(np.mean(ll_seq3 - ll_ag3)), 6),
                "ci_week_seq_minus_ag": _paired_cluster_bootstrap(ll_seq3 - ll_ag3, wk3),
            }
            if len(m3_open) > 0:
                yo = m3_open["home_win"].astype(float).to_numpy()
                wko = _iso_week_labels(m3_open["game_date"].astype(str).str[:10].to_numpy())
                po = _clip_p(m3_open["open_p_home"].to_numpy())
                p_sq = _clip_p(m3_open["sequential"].to_numpy())
                p_b80 = _sigmoid(0.80 * _logit(po) + 0.20 * _logit(p_sq))
                ll_o = _ll_vec(yo, po)
                ll_sq = _ll_vec(yo, p_sq)
                ll_b80 = _ll_vec(yo, p_b80)
                seq_res["vs_open_market_and_80_20_blend"] = {
                    "n_matched_open": int(len(m3_open)),
                    "open_market_ll": round(float(np.mean(ll_o)), 6),
                    "sequential_kalman_ll": round(float(np.mean(ll_sq)), 6),
                    "blend_80_open_20_seq_ll": round(float(np.mean(ll_b80)), 6),
                    "diff_blend80_minus_open": round(float(np.mean(ll_b80 - ll_o)), 6),
                    "ci_week_blend80_minus_open": _paired_cluster_bootstrap(ll_b80 - ll_o, wko),
                }
        results["ncaab_sequential_kalman_benchmark"] = seq_res

    # ------------------------------------------------------------------
    # 3. Per-Sport Exact-Matched Comparisons, Blends, Correlations, Ensembles
    # ------------------------------------------------------------------
    for sp in SPORTS:
        sp_l = sp.lower()
        # Load Codex variants available for this sport
        codex_dfs: dict[str, pd.DataFrame] = {}
        for cv in CODEX_VARIANTS:
            p_csv = codex_dir / "predictions" / f"{sp_l}_{cv}.csv"
            if p_csv.exists():
                codex_dfs[cv] = pd.read_csv(p_csv)
        if not codex_dfs:
            continue

        # Load all frozen incumbent CSVs for this sport
        inc_dfs: dict[str, pd.DataFrame] = {}
        for ik in INCUMBENT_KEYS:
            p_inc = audit_dir / "predictions" / f"{sp_l}_{ik}.csv"
            if p_inc.exists():
                inc_dfs[INCUMBENT_LABELS[ik]] = pd.read_csv(p_inc)

        # Build master matched panel on exact game_id intersection of codex_full + all loaded incumbents
        base_df = codex_dfs["codex_full"][
            [
                "game_id", "game_date", "season", "home_team", "away_team",
                "actual_margin", "actual_total", "home_win", "train_cutoff_date",
                "open_p_home", "open_spread_home", "open_total",
                "close_p_home", "close_spread_home", "close_total",
                "p_home", "pred_margin", "pred_total",
            ]
        ].copy().rename(columns={
            "p_home": "p__codex_full",
            "pred_margin": "m__codex_full",
            "pred_total": "t__codex_full",
        })

        base_df["game_id"] = base_df["game_id"].astype(str)
        for cv in ("codex_informed", "codex_residual_open"):
            if cv in codex_dfs:
                sub = codex_dfs[cv][["game_id", "p_home", "pred_margin", "pred_total"]].copy()
                sub["game_id"] = sub["game_id"].astype(str)
                sub = sub.rename(
                    columns={"p_home": f"p__{cv}", "pred_margin": f"m__{cv}", "pred_total": f"t__{cv}"}
                )
                base_df = base_df.merge(sub, on="game_id", how="left")

        # Include sequential Kalman in NCAAB master table
        if sp == "NCAAB" and seq_path.exists():
            df_seq = pd.read_csv(seq_path).rename(columns={"sequential": "p__codex_seq_kalman"})
            df_seq["game_id"] = df_seq["game_id"].astype(str)
            base_df = base_df.merge(df_seq, on="game_id", how="left")

        # Merge incumbents on exact game_id (or canonical date+teams for game_idx-indexed AG baselines)
        inc_loaded_names: list[str] = []
        ag_market_check: dict[str, Any] = {}
        base_df["_gd"] = base_df["game_date"].astype(str).str[:10]
        base_df["_ht"] = base_df["home_team"].astype(str).str.strip()
        base_df["_at"] = base_df["away_team"].astype(str).str.strip()
        for lbl, idf in inc_dfs.items():
            val_cols = [c for c in ("p_home", "pred_margin", "pred_total") if c in idf.columns]
            if lbl == "prod_antigravity":
                val_cols += [c for c in ("open_p_home", "close_p_home") if c in idf.columns]
            ren = {
                "p_home": f"p__{lbl}",
                "pred_margin": f"m__{lbl}",
                "pred_total": f"t__{lbl}",
                "open_p_home": "ag_open_p_home",
                "close_p_home": "ag_close_p_home",
            }
            if "game_id" in idf.columns:
                sub = idf[["game_id"] + val_cols].copy()
                sub["game_id"] = sub["game_id"].astype(str)
                sub = sub.drop_duplicates(subset=["game_id"]).rename(columns=ren)
                base_df = base_df.merge(sub, on="game_id", how="inner")
            else:
                sub = idf[["game_date", "home_team", "away_team"] + val_cols].copy()
                sub["_gd"] = sub["game_date"].astype(str).str[:10]
                sub["_ht"] = sub["home_team"].astype(str).str.strip()
                sub["_at"] = sub["away_team"].astype(str).str.strip()
                sub = sub[["_gd", "_ht", "_at"] + val_cols].drop_duplicates(subset=["_gd", "_ht", "_at"]).rename(columns=ren)
                base_df = base_df.merge(sub, on=["_gd", "_ht", "_at"], how="inner")
            inc_loaded_names.append(lbl)
        base_df = base_df.drop(columns=["_gd", "_ht", "_at"])

        base_df = base_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

        # Check market price consistency between Codex CSVs and Audit Incumbent CSVs
        if "ag_open_p_home" in base_df.columns:
            both_open = base_df["open_p_home"].notna() & base_df["ag_open_p_home"].notna()
            if int(both_open.sum()) > 0:
                ag_market_check["open_p_max_abs_diff"] = round(
                    float(np.max(np.abs(base_df.loc[both_open, "open_p_home"] - base_df.loc[both_open, "ag_open_p_home"]))), 6
                )
                ag_market_check["open_p_mean_abs_diff"] = round(
                    float(np.mean(np.abs(base_df.loc[both_open, "open_p_home"] - base_df.loc[both_open, "ag_open_p_home"]))), 6
                )
            both_close = base_df["close_p_home"].notna() & base_df["ag_close_p_home"].notna()
            if int(both_close.sum()) > 0:
                ag_market_check["close_p_max_abs_diff"] = round(
                    float(np.max(np.abs(base_df.loc[both_close, "close_p_home"] - base_df.loc[both_close, "ag_close_p_home"]))), 6
                )
                ag_market_check["close_p_mean_abs_diff"] = round(
                    float(np.mean(np.abs(base_df.loc[both_close, "close_p_home"] - base_df.loc[both_close, "ag_close_p_home"]))), 6
                )

        # Define two exact matched cohorts:
        #   Cohort A (full_matched): all games present in codex_full AND all frozen incumbents
        #   Cohort B (open_matched): subset with valid open_p_home AND codex_informed/residual_open (for NHL/NBA/NCAAB/NCAAF)
        cohort_full = base_df.copy()
        has_open = (
            "p__codex_informed" in base_df.columns
            and "p__codex_residual_open" in base_df.columns
            and base_df["open_p_home"].notna().any()
        )
        cohort_open = (
            base_df[
                base_df["open_p_home"].notna()
                & (base_df["open_p_home"] > 0)
                & (base_df["open_p_home"] < 1)
                & base_df["p__codex_informed"].notna()
                & base_df["p__codex_residual_open"].notna()
            ].copy().reset_index(drop=True)
            if has_open
            else pd.DataFrame()
        )

        # ---- Head-to-head table on Cohort A (Fundamental vs All Frozen Incumbents) ----
        y_a = cohort_full["home_win"].astype(float).to_numpy()
        wk_a = _iso_week_labels(cohort_full["game_date"].astype(str).str[:10].to_numpy())
        day_a = cohort_full["game_date"].astype(str).str[:10].to_numpy()
        ll_ag_a = _ll_vec(y_a, cohort_full["p__prod_antigravity"].to_numpy())
        has_close_a = cohort_full["close_p_home"].notna() & (cohort_full["close_p_home"] > 0) & (cohort_full["close_p_home"] < 1)

        all_full_models = ["codex_full"] + (["codex_seq_kalman"] if "p__codex_seq_kalman" in cohort_full.columns else []) + inc_loaded_names
        h2h_full: dict[str, Any] = {}
        for mk in all_full_models:
            col = f"p__{mk}"
            if col not in cohort_full.columns or cohort_full[col].isna().any():
                continue
            pm = _clip_p(cohort_full[col].to_numpy())
            llm = _ll_vec(y_a, pm)
            entry: dict[str, Any] = {
                "n_games": int(len(cohort_full)),
                "log_loss": round(float(np.mean(llm)), 6),
                "brier": round(_brier(y_a, pm), 6),
                "accuracy": round(float(np.mean((pm >= 0.5) == (y_a == 1.0))), 6),
                "ece": round(_ece(y_a, pm), 6),
                "diff_vs_prod_ag": round(float(np.mean(llm - ll_ag_a)), 6),
                "ci_week_vs_prod_ag": _paired_cluster_bootstrap(llm - ll_ag_a, wk_a) if mk != "prod_antigravity" else None,
            }
            mcol = f"m__{mk}"
            tcol = f"t__{mk}"
            if mcol in cohort_full.columns and cohort_full[mcol].notna().all():
                entry["margin_mae"] = round(float(np.mean(np.abs(cohort_full[mcol] - cohort_full["actual_margin"]))), 6)
            if tcol in cohort_full.columns and cohort_full[tcol].notna().all():
                entry["total_mae"] = round(float(np.mean(np.abs(cohort_full[tcol] - cohort_full["actual_total"]))), 6)
            if int(has_close_a.sum()) > 0:
                llc = _ll_vec(y_a[has_close_a], cohort_full.loc[has_close_a, "close_p_home"].to_numpy())
                entry["close_market_ll_matched"] = round(float(np.mean(llc)), 6)
                entry["diff_vs_close"] = round(float(np.mean(llm[has_close_a] - llc)), 6)
                entry["ci_week_vs_close"] = _paired_cluster_bootstrap(llm[has_close_a] - llc, wk_a[has_close_a])
            h2h_full[mk] = entry

        # ---- Head-to-head table on Cohort B (Opening-Market Matched: Full, Informed, Residual, Incumbents, 80/20 Blend, OOF Blends) ----
        h2h_open: dict[str, Any] = {}
        opening_blends: dict[str, Any] = {}
        if len(cohort_open) > 0:
            y_b = cohort_open["home_win"].astype(float).to_numpy()
            d_b = cohort_open["game_date"].astype(str).str[:10].to_numpy()
            wk_b = _iso_week_labels(d_b)
            po_b = _clip_p(cohort_open["open_p_home"].to_numpy())
            pc_b = _clip_p(cohort_open["close_p_home"].to_numpy()) if cohort_open["close_p_home"].notna().all() else None
            ll_open_b = _ll_vec(y_b, po_b)
            ll_ag_b = _ll_vec(y_b, cohort_open["p__prod_antigravity"].to_numpy())

            open_models = (
                ["codex_full", "codex_informed", "codex_residual_open"]
                + (["codex_seq_kalman"] if "p__codex_seq_kalman" in cohort_open.columns and cohort_open["p__codex_seq_kalman"].notna().all() else [])
                + inc_loaded_names
            )
            h2h_open["open_market"] = {
                "n_games": int(len(cohort_open)),
                "log_loss": round(float(np.mean(ll_open_b)), 6),
                "brier": round(_brier(y_b, po_b), 6),
                "ece": round(_ece(y_b, po_b), 6),
                "diff_vs_open": 0.0,
            }
            if pc_b is not None:
                ll_close_b = _ll_vec(y_b, pc_b)
                h2h_open["close_market"] = {
                    "n_games": int(len(cohort_open)),
                    "log_loss": round(float(np.mean(ll_close_b)), 6),
                    "brier": round(_brier(y_b, pc_b), 6),
                    "ece": round(_ece(y_b, pc_b), 6),
                    "diff_vs_open": round(float(np.mean(ll_close_b - ll_open_b)), 6),
                    "ci_week_vs_open": _paired_cluster_bootstrap(ll_close_b - ll_open_b, wk_b),
                }

            for mk in open_models:
                col = f"p__{mk}"
                if col not in cohort_open.columns or cohort_open[col].isna().any():
                    continue
                pm = _clip_p(cohort_open[col].to_numpy())
                llm = _ll_vec(y_b, pm)
                h2h_open[mk] = {
                    "n_games": int(len(cohort_open)),
                    "log_loss": round(float(np.mean(llm)), 6),
                    "brier": round(_brier(y_b, pm), 6),
                    "accuracy": round(float(np.mean((pm >= 0.5) == (y_b == 1.0))), 6),
                    "ece": round(_ece(y_b, pm), 6),
                    "diff_vs_open": round(float(np.mean(llm - ll_open_b)), 6),
                    "ci_week_vs_open": _paired_cluster_bootstrap(llm - ll_open_b, wk_b),
                    "ci_day_vs_open": _paired_cluster_bootstrap(llm - ll_open_b, d_b),
                    "diff_vs_prod_ag": round(float(np.mean(llm - ll_ag_b)), 6),
                    "ci_week_vs_prod_ag": _paired_cluster_bootstrap(llm - ll_ag_b, wk_b) if mk != "prod_antigravity" else None,
                }

            # Fixed 80% Open Market / 20% Fundamental Log-Odds Blend + Fixed Grid Sensitivity
            for fund_name in (["codex_full", "prod_antigravity"] + (["codex_seq_kalman"] if "p__codex_seq_kalman" in cohort_open.columns and cohort_open["p__codex_seq_kalman"].notna().all() else [])):
                pf = _clip_p(cohort_open[f"p__{fund_name}"].to_numpy())
                grid_res: dict[str, Any] = {}
                for w_mkt in (0.95, 0.90, 0.85, 0.80, 0.70, 0.50):
                    pb = _sigmoid(w_mkt * _logit(po_b) + (1.0 - w_mkt) * _logit(pf))
                    llb = _ll_vec(y_b, pb)
                    label = f"mkt_{int(round(w_mkt * 100))}_fund_{int(round((1 - w_mkt) * 100))}"
                    grid_res[label] = {
                        "log_loss": round(float(np.mean(llb)), 6),
                        "brier": round(_brier(y_b, pb), 6),
                        "diff_vs_open": round(float(np.mean(llb - ll_open_b)), 6),
                        "ci_week_vs_open": _paired_cluster_bootstrap(llb - ll_open_b, wk_b),
                    }

                # Strictly chronological OOF blend weights (learned ONLY on prior dates!)
                oof = _fit_oof_simplex_blend(d_b, y_b, po_b, pf)
                om = oof["oof_mask"]
                y_o = y_b[om]
                wk_o = wk_b[om]
                d_o = d_b[om]
                ll_open_o = _ll_vec(y_o, po_b[om])
                ll_simp_o = _ll_vec(y_o, oof["p_oof_simplex"][om])
                ll_l2_o = _ll_vec(y_o, oof["p_oof_l2"][om])
                p_80_o = _sigmoid(0.80 * _logit(po_b[om]) + 0.20 * _logit(pf[om]))
                ll_80_o = _ll_vec(y_o, p_80_o)
                ll_inf_o = _ll_vec(y_o, cohort_open.loc[om, "p__codex_informed"].to_numpy())
                ll_res_o = _ll_vec(y_o, cohort_open.loc[om, "p__codex_residual_open"].to_numpy())
                ll_ag_o = _ll_vec(y_o, cohort_open.loc[om, "p__prod_antigravity"].to_numpy())

                opening_blends[fund_name] = {
                    "full_cohort_n": int(len(cohort_open)),
                    "fixed_log_odds_grid": grid_res,
                    "strict_oof_post_warmup": {
                        "warmup_date": oof["warmup_date"],
                        "n_oof": oof["n_oof"],
                        "learned_w_mkt_mean": oof["learned_w_mkt_mean"],
                        "learned_w_mkt_range": [oof["learned_w_mkt_min"], oof["learned_w_mkt_max"]],
                        "learned_w_mkt_final": oof["learned_w_mkt_final"],
                        "learned_l2_final_beta": oof["learned_l2_final_beta"],
                        "open_market_ll": round(float(np.mean(ll_open_o)), 6),
                        "fixed_80_20_ll": round(float(np.mean(ll_80_o)), 6),
                        "oof_simplex_ll": round(float(np.mean(ll_simp_o)), 6),
                        "oof_l2_stack_ll": round(float(np.mean(ll_l2_o)), 6),
                        "codex_informed_ll": round(float(np.mean(ll_inf_o)), 6),
                        "codex_residual_open_ll": round(float(np.mean(ll_res_o)), 6),
                        "prod_antigravity_ll": round(float(np.mean(ll_ag_o)), 6),
                        "diff_fixed80_minus_open": round(float(np.mean(ll_80_o - ll_open_o)), 6),
                        "ci_week_fixed80_minus_open": _paired_cluster_bootstrap(ll_80_o - ll_open_o, wk_o),
                        "diff_oof_simplex_minus_open": round(float(np.mean(ll_simp_o - ll_open_o)), 6),
                        "ci_week_oof_simplex_minus_open": _paired_cluster_bootstrap(ll_simp_o - ll_open_o, wk_o),
                        "ci_day_oof_simplex_minus_open": _paired_cluster_bootstrap(ll_simp_o - ll_open_o, d_o),
                        "diff_oof_l2_minus_open": round(float(np.mean(ll_l2_o - ll_open_o)), 6),
                        "ci_week_oof_l2_minus_open": _paired_cluster_bootstrap(ll_l2_o - ll_open_o, wk_o),
                    },
                }

        # ---- Correlations & Market-Relative Correlations ----
        corr_df = cohort_open if len(cohort_open) > 0 else cohort_full
        p_ref = corr_df["open_p_home"].to_numpy() if len(cohort_open) > 0 else corr_df["close_p_home"].to_numpy()
        p_ref_name = "open_p_home" if len(cohort_open) > 0 else "close_p_home"
        corr_models = [
            m for m in (
                "codex_full", "codex_informed", "codex_residual_open",
                "codex_seq_kalman", "prod_antigravity",
                "ag_baseline_bayes", "ag_baseline_statespace", "ag_baseline_stat",
                "baseline_elo",
            )
            if f"p__{m}" in corr_df.columns and corr_df[f"p__{m}"].notna().all()
        ]
        pairwise_corrs: dict[str, Any] = {}
        for i_m, ma in enumerate(corr_models):
            for mb in corr_models[i_m + 1 :]:
                if "codex" in ma or "codex" in mb or (ma == "prod_antigravity" and mb.startswith("ag_")):
                    pairwise_corrs[f"{ma}__vs__{mb}"] = _pairwise_corr_stats(
                        corr_df[f"p__{ma}"].to_numpy(),
                        corr_df[f"p__{mb}"].to_numpy(),
                        p_ref=p_ref,
                    )

        # ---- Strictly Chronological OOF Ensemble & LOMO Contribution ----
        # Compare on EXACT SAME post-warmup OOF dates across fundamental-only AND market-anchored stacks
        ens_df = cohort_open if len(cohort_open) > 0 else cohort_full
        d_e = ens_df["game_date"].astype(str).str[:10].to_numpy()
        y_e = ens_df["home_win"].astype(float).to_numpy()
        wk_e = _iso_week_labels(d_e)
        uniq_e = np.unique(d_e)
        w_idx = max(1, int(len(uniq_e) * 0.30))
        while w_idx < len(uniq_e) - 5 and int(np.sum(d_e < uniq_e[w_idx])) < 200:
            w_idx += 1
        w_date = str(uniq_e[w_idx])
        om_e = d_e >= w_date

        # Fundamental-only stacks
        fund_pool = {
            k: ens_df[f"p__{k}"].to_numpy()
            for k in ("prod_antigravity", "codex_full", "ag_baseline_bayes", "ag_baseline_statespace", "ag_baseline_stat")
            if f"p__{k}" in ens_df.columns and ens_df[f"p__{k}"].notna().all()
        }
        p_stack_ag_codex, w_ag_codex = _fit_oof_multimodel_stack(
            d_e, y_e,
            {"prod_antigravity": fund_pool["prod_antigravity"], "codex_full": fund_pool["codex_full"]},
            warmup_date=w_date,
        )
        p_eq_ag_codex = _sigmoid(0.5 * _logit(fund_pool["prod_antigravity"]) + 0.5 * _logit(fund_pool["codex_full"]))
        p_stack_all_fund, w_all_fund = _fit_oof_multimodel_stack(d_e, y_e, fund_pool, warmup_date=w_date)
        pool_no_codex = {k: v for k, v in fund_pool.items() if k != "codex_full"}
        p_stack_no_codex, _ = _fit_oof_multimodel_stack(d_e, y_e, pool_no_codex, warmup_date=w_date)

        ll_ag_e = _ll_vec(y_e[om_e], fund_pool["prod_antigravity"][om_e])
        ll_cf_e = _ll_vec(y_e[om_e], fund_pool["codex_full"][om_e])
        ll_st2_e = _ll_vec(y_e[om_e], p_stack_ag_codex[om_e])
        ll_eq2_e = _ll_vec(y_e[om_e], p_eq_ag_codex[om_e])
        ll_stall_e = _ll_vec(y_e[om_e], p_stack_all_fund[om_e])
        ll_stno_e = _ll_vec(y_e[om_e], p_stack_no_codex[om_e])

        ens_summary: dict[str, Any] = {
            "warmup_date": w_date,
            "n_oof": int(np.sum(om_e)),
            "fundamental_ensemble_same_oof": {
                "prod_antigravity_ll": round(float(np.mean(ll_ag_e)), 6),
                "codex_full_ll": round(float(np.mean(ll_cf_e)), 6),
                "equal_50_50_ag_codex_ll": round(float(np.mean(ll_eq2_e)), 6),
                "oof_stack_ag_codex_ll": round(float(np.mean(ll_st2_e)), 6),
                "oof_stack_ag_codex_weights": w_ag_codex,
                "diff_stack2_minus_ag": round(float(np.mean(ll_st2_e - ll_ag_e)), 6),
                "ci_week_stack2_minus_ag": _paired_cluster_bootstrap(ll_st2_e - ll_ag_e, wk_e[om_e]),
                "diff_stack2_minus_codex": round(float(np.mean(ll_st2_e - ll_cf_e)), 6),
                "ci_week_stack2_minus_codex": _paired_cluster_bootstrap(ll_st2_e - ll_cf_e, wk_e[om_e]),
                "oof_stack_all_fund_ll": round(float(np.mean(ll_stall_e)), 6),
                "oof_stack_all_fund_weights": w_all_fund,
                "oof_stack_without_codex_ll": round(float(np.mean(ll_stno_e)), 6),
                "lomo_codex_delta_all_minus_nocodex": round(float(np.mean(ll_stall_e - ll_stno_e)), 6),
                "ci_week_lomo_codex": _paired_cluster_bootstrap(ll_stall_e - ll_stno_e, wk_e[om_e]),
            },
        }

        # Market-anchored OOF stacks (where opening prices exist)
        if len(cohort_open) > 0:
            po_e = _clip_p(ens_df["open_p_home"].to_numpy())
            ll_op_e = _ll_vec(y_e[om_e], po_e[om_e])

            p_op_ag, w_op_ag = _fit_oof_multimodel_stack(
                d_e, y_e, {"open_market": po_e, "prod_antigravity": fund_pool["prod_antigravity"]}, warmup_date=w_date
            )
            p_op_cf, w_op_cf = _fit_oof_multimodel_stack(
                d_e, y_e, {"open_market": po_e, "codex_full": fund_pool["codex_full"]}, warmup_date=w_date
            )
            p_op_both, w_op_both = _fit_oof_multimodel_stack(
                d_e, y_e,
                {"open_market": po_e, "prod_antigravity": fund_pool["prod_antigravity"], "codex_full": fund_pool["codex_full"]},
                warmup_date=w_date,
            )
            ll_op_ag = _ll_vec(y_e[om_e], p_op_ag[om_e])
            ll_op_cf = _ll_vec(y_e[om_e], p_op_cf[om_e])
            ll_op_both = _ll_vec(y_e[om_e], p_op_both[om_e])
            ens_summary["market_anchored_ensemble_same_oof"] = {
                "open_market_ll": round(float(np.mean(ll_op_e)), 6),
                "oof_stack_open_plus_ag_ll": round(float(np.mean(ll_op_ag)), 6),
                "oof_stack_open_plus_ag_weights": w_op_ag,
                "oof_stack_open_plus_codex_ll": round(float(np.mean(ll_op_cf)), 6),
                "oof_stack_open_plus_codex_weights": w_op_cf,
                "oof_stack_open_plus_ag_plus_codex_ll": round(float(np.mean(ll_op_both)), 6),
                "oof_stack_open_plus_ag_plus_codex_weights": w_op_both,
                "diff_open_both_minus_open": round(float(np.mean(ll_op_both - ll_op_e)), 6),
                "ci_week_open_both_minus_open": _paired_cluster_bootstrap(ll_op_both - ll_op_e, wk_e[om_e]),
                "diff_open_both_minus_open_ag": round(float(np.mean(ll_op_both - ll_op_ag)), 6),
                "ci_week_open_both_minus_open_ag": _paired_cluster_bootstrap(ll_op_both - ll_op_ag, wk_e[om_e]),
            }

        results["by_sport"][sp] = {
            "cohort_full_n": int(len(cohort_full)),
            "cohort_full_dates": [str(cohort_full["game_date"].min())[:10], str(cohort_full["game_date"].max())[:10]],
            "cohort_open_n": int(len(cohort_open)),
            "cohort_open_dates": (
                [str(cohort_open["game_date"].min())[:10], str(cohort_open["game_date"].max())[:10]]
                if len(cohort_open) > 0
                else None
            ),
            "market_alignment_vs_audit_csv": ag_market_check,
            "head_to_head_full_matched": h2h_full,
            "head_to_head_open_matched": h2h_open,
            "opening_market_blends": opening_blends,
            "correlation_reference": p_ref_name,
            "pairwise_correlations": pairwise_corrs,
            "oof_ensemble_and_lomo": ens_summary,
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Build clean human-readable Markdown report
    lines = [
        "# Independent Evaluation of Codex V3.1 (`3.1.0`)",
        "",
        f"- **Evaluated UTC:** `{now_utc}`",
        f"- **Codex Branch / Source Commit:** `research/openai/independent-v3` (`{manifest.get('source_commit') or '5d890dc2b580d20493bb8055b1928817efec812e'}`)",
        f"- **Verification Tier:** `HISTORICALLY_RECONSTRUCTED` | **Execution Tier:** `NO_EXECUTION`",
        f"- **Direct Export Verification:** `{results['integrity_summary']['exports_passed']}/{results['integrity_summary']['exports_checked']}` exports passed SHA-256, PIT cutoff (`train_cutoff_date < game_date`), schema, and metric reproduction checks (`max_abs_diff <= 1e-4`).",
        "",
        "## 1. Direct Verification of All 13 Codex Exports",
        "",
        "| Sport | Model | N | Log Loss | Brier | Open ML LL | Diff vs Open [95% Wk CI] | Close ML LL | Diff vs Close | Max Diff vs Reported | Status |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for k, v in results["direct_verification"].items():
        sp, mk = k.split("_", 1)
        m = v["metrics"]
        om = v["vs_open_market"]
        cm = v["vs_close_market"]
        om_ll = f"{om['open_market_ll']:.6f}" if om else "UNAVAILABLE"
        om_df = f"{om['diff_model_minus_open']:+.6f} [{om['ci_week']['ci_lo']:+.6f}, {om['ci_week']['ci_hi']:+.6f}]" if om else "UNAVAILABLE"
        cm_ll = f"{cm['close_market_ll']:.6f}" if cm else "UNAVAILABLE"
        cm_df = f"{cm['diff_model_minus_close']:+.6f}" if cm else "UNAVAILABLE"
        lines.append(
            f"| {sp} | `{mk}` | {m['n_games']} | {m['log_loss']:.6f} | {m['brier']:.6f} | {om_ll} | {om_df} | {cm_ll} | {cm_df} | {v['max_abs_diff_vs_reported']:.2e} | {'PASS' if v['passed'] else 'FAIL'} |"
        )

    lines += [
        "",
        "## 2. Exact Matched Head-to-Head vs Frozen Incumbents (Opening-Matched / Full Cohort)",
        "",
    ]
    for sp in SPORTS:
        sd = results["by_sport"].get(sp)
        if not sd:
            continue
        use_open = sd["cohort_open_n"] > 0
        tbl = sd["head_to_head_open_matched"] if use_open else sd["head_to_head_full_matched"]
        n_c = sd["cohort_open_n"] if use_open else sd["cohort_full_n"]
        dr = sd["cohort_open_dates"] if use_open else sd["cohort_full_dates"]
        lines.append(f"### {sp} (`N = {n_c}`, `{dr[0]}..{dr[1]}` — {'Opening-Matched' if use_open else 'Full-Matched, No Opens'})")
        lines.append("")
        lines.append("| Model | Log Loss | Brier | ECE | Diff vs Open [95% Wk CI] | Diff vs `prod_antigravity` [95% Wk CI] |")
        lines.append("|---|---:|---:|---:|---|---|")
        for mk, mv in tbl.items():
            d_o = f"{mv['diff_vs_open']:+.6f}" + (
                f" [{mv['ci_week_vs_open']['ci_lo']:+.6f}, {mv['ci_week_vs_open']['ci_hi']:+.6f}]"
                if mv.get("ci_week_vs_open") else ""
            ) if "diff_vs_open" in mv else "N/A"
            d_a = f"{mv['diff_vs_prod_ag']:+.6f}" + (
                f" [{mv['ci_week_vs_prod_ag']['ci_lo']:+.6f}, {mv['ci_week_vs_prod_ag']['ci_hi']:+.6f}]"
                if mv.get("ci_week_vs_prod_ag") else ""
            ) if "diff_vs_prod_ag" in mv else "N/A"
            lines.append(f"| `{mk}` | {mv['log_loss']:.6f} | {mv['brier']:.6f} | {mv['ece']:.6f} | {d_o} | {d_a} |")
        lines.append("")

    lines += [
        "## 3. Opening-Market Incremental Value (Fixed 80/20 Blend & Strictly Chronological OOF Weights)",
        "",
        "| Sport | Fundamental | N_full | Open LL | Fixed 80/20 LL | Diff 80/20−Open [95% Wk CI] | N_oof | OOF Open LL | OOF Simplex LL | Learned `w_mkt` (mean/final) | Diff OOF−Open [95% Wk CI] |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for sp in SPORTS:
        sd = results["by_sport"].get(sp) or {}
        for fn, bv in (sd.get("opening_market_blends") or {}).items():
            f80 = bv["fixed_log_odds_grid"]["mkt_80_fund_20"]
            oof = bv["strict_oof_post_warmup"]
            op_ll = sd["head_to_head_open_matched"]["open_market"]["log_loss"]
            lines.append(
                f"| {sp} | `{fn}` | {bv['full_cohort_n']} | {op_ll:.6f} | {f80['log_loss']:.6f} | "
                f"{f80['diff_vs_open']:+.6f} [{f80['ci_week_vs_open']['ci_lo']:+.6f}, {f80['ci_week_vs_open']['ci_hi']:+.6f}] | "
                f"{oof['n_oof']} | {oof['open_market_ll']:.6f} | {oof['oof_simplex_ll']:.6f} | "
                f"{oof['learned_w_mkt_mean']:.3f} / {oof['learned_w_mkt_final']:.3f} | "
                f"{oof['diff_oof_simplex_minus_open']:+.6f} [{oof['ci_week_oof_simplex_minus_open']['ci_lo']:+.6f}, {oof['ci_week_oof_simplex_minus_open']['ci_hi']:+.6f}] |"
            )

    lines += [
        "",
        "## 4. Independence (Correlations & Market-Relative Correlations: `codex_full` vs `prod_antigravity`)",
        "",
        "| Sport | N | Prob Corr | Logit Corr | Mkt-Rel Prob Corr | Mkt-Rel Logit Corr | Mean |Δp| | Opp-Side Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp in SPORTS:
        sd = results["by_sport"].get(sp) or {}
        pc = (sd.get("pairwise_correlations") or {}).get("codex_full__vs__prod_antigravity")
        if pc:
            lines.append(
                f"| {sp} | {pc['n']} | {pc['prob_corr']:.4f} | {pc['logit_corr']:.4f} | "
                f"{pc.get('mkt_rel_prob_corr') if pc.get('mkt_rel_prob_corr') is not None else 'N/A'} | "
                f"{pc.get('mkt_rel_logit_corr') if pc.get('mkt_rel_logit_corr') is not None else 'N/A'} | "
                f"{pc['mean_abs_prob_diff']:.4f} | {pc['opposite_side_rate']:.4f} |"
            )

    lines += [
        "",
        "## 5. Strictly Chronological OOF Ensemble & LOMO Contribution (Exact Same Post-Warmup Games)",
        "",
        "| Sport | N_oof | `prod_ag` LL | `codex_full` LL | Stack(AG+Codex) LL | Δ(Stack−AG) [95% Wk CI] | Weights(AG/Codex) | Open+AG LL | Open+AG+Codex LL | Δ(Both−Open) [95% Wk CI] |",
        "|---|---:|---:|---:|---:|---|---|---:|---:|---|",
    ]
    for sp in SPORTS:
        sd = results["by_sport"].get(sp) or {}
        es = sd.get("oof_ensemble_and_lomo") or {}
        fe = es.get("fundamental_ensemble_same_oof") or {}
        me = es.get("market_anchored_ensemble_same_oof")
        if not fe:
            continue
        w2 = fe["oof_stack_ag_codex_weights"]
        op_ag = f"{me['oof_stack_open_plus_ag_ll']:.6f}" if me else "N/A"
        op_b = f"{me['oof_stack_open_plus_ag_plus_codex_ll']:.6f}" if me else "N/A"
        d_ob = (
            f"{me['diff_open_both_minus_open']:+.6f} [{me['ci_week_open_both_minus_open']['ci_lo']:+.6f}, {me['ci_week_open_both_minus_open']['ci_hi']:+.6f}]"
            if me else "N/A"
        )
        lines.append(
            f"| {sp} | {es['n_oof']} | {fe['prod_antigravity_ll']:.6f} | {fe['codex_full_ll']:.6f} | "
            f"{fe['oof_stack_ag_codex_ll']:.6f} | {fe['diff_stack2_minus_ag']:+.6f} [{fe['ci_week_stack2_minus_ag']['ci_lo']:+.6f}, {fe['ci_week_stack2_minus_ag']['ci_hi']:+.6f}] | "
            f"{w2.get('prod_antigravity', 0):.2f} / {w2.get('codex_full', 0):.2f} | {op_ag} | {op_b} | {d_ob} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent evaluator for Codex V3.1 vs frozen incumbents")
    ap.add_argument("--codex-dir", type=Path, default=Path("/opt/quant-lab-v2/eval_submissions/codex_v3_1"))
    ap.add_argument("--audit-dir", type=Path, default=Path("/opt/quant-v2-independent-audit/quant-v2-independent-audit"))
    ap.add_argument("--out-json", type=Path, default=Path("/opt/quant-lab-v2/eval_submissions/codex_v3_1/independent_evaluation.json"))
    ap.add_argument("--out-md", type=Path, default=Path("/opt/quant-lab-v2/eval_submissions/codex_v3_1/INDEPENDENT_EVALUATION_CODEX_V3_1.md"))
    args = ap.parse_args()
    res = evaluate_all(args.codex_dir, args.audit_dir, args.out_json, args.out_md)
    print(json.dumps({
        "evaluated_utc": res["evaluated_utc"],
        "integrity_summary": res["integrity_summary"],
        "ncaab_sequential_kalman_benchmark": res["ncaab_sequential_kalman_benchmark"],
        "out_json": str(args.out_json),
        "out_md": str(args.out_md),
    }, indent=2))
    return 0 if res["integrity_summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
