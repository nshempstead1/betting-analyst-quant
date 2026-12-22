"""Permanent Independent Verification & Statistical Audit Framework (Phase 8).

Provides:
1. Strict experiment integrity validator that automatically rejects:
   - Future information leakage (train_cutoff_date > game_date, post-start quotes)
   - Post-start prediction contamination (prediction_utc >= scheduled_start_utc)
   - Duplicate evaluation rows
   - Mismatched benchmark game IDs
   - Missing provider identity or untraceable model versions
   - Invalid UTC timestamps or out-of-bounds probabilities
   - Unlabeled / unsupported profitability claims
2. Independent metric reconstruction directly from exported prediction CSV/Parquet files
   without rerunning model training:
   - Log loss, Brier score, Brier skill score, ECE, calibration intercept & slope,
     reliability curves, accuracy, ROC-AUC, margin MAE/RMSE (with pushes!), total MAE/RMSE
     (with pushes!), ATS/OU accuracy, prediction interval coverage.
   - Calendar-date block-bootstrap 95% confidence intervals (game-cluster aware).
   - 5-tier execution simulator (theoretical, hypothetical 100% maker, conservative adverse-selection
     maker, fee-inclusive executable taker, verified fills=unavailable) across 1/2/3/5/7.5/10%
     probability-point & EV% thresholds plus +1c/+2c/+3c adverse-price stress tests.
   - Pairwise model independence matrices (raw prob, log-odds, margin, total, residual,
     market-relative, disagreement bands, opposite-side rate).
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score


VALID_VERIFICATION_TIERS = {
    "HISTORICALLY_RECONSTRUCTED",
    "TIMESTAMP_VERIFIED_PROSPECTIVE",
}

VALID_EXECUTION_TIERS = {
    "theoretical_fair_value",
    "hypothetical_maker_100pct",
    "modeled_maker_100pct_fill",
    "conservative_simulated_maker",
    "modeled_maker_adverse_selection_100_35_0",
    "executable_taker",
    "modeled_sportsbook_price_taker",
    "historical_exchange_orderbook_replay",
    "verified_fills",
}

REQUIRED_MANIFEST_FIELDS = (
    "experiment_id",
    "utc_run_timestamp",
    "provider",
    "model_version",
    "git_commit",
    "config_sha256",
    "dataset_sha256",
    "training_period",
    "evaluation_period",
    "random_seeds",
)

EDGE_THRESHOLDS_PCT = (1.0, 2.0, 3.0, 5.0, 7.5, 10.0)
ADVERSE_CENTS_STRESS = (0.0, 1.0, 2.0, 3.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def parse_utc(ts: Any) -> datetime | None:
    if ts is None or (isinstance(ts, float) and math.isnan(ts)):
        return None
    s = str(ts).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def polymarket_taker_fee_dollars(price: float, theta: float = 0.01) -> float:
    """Polymarket US taker fee per contract: theta * min(p, 1 - p)."""
    p = float(np.clip(price, 0.001, 0.999))
    return float(theta * min(p, 1.0 - p))


def validate_experiment_artifact(
    manifest: dict[str, Any],
    preds_df: pd.DataFrame,
    *,
    benchmark_df: pd.DataFrame | None = None,
    require_pregame_timestamps: bool = False,
) -> dict[str, Any]:
    """Run all Phase 8 automatic rejection gates on an experiment manifest + predictions table.

    Separates `HISTORICALLY_RECONSTRUCTED` experiments from `TIMESTAMP_VERIFIED_PROSPECTIVE`
    experiments. Any experiment claiming `TIMESTAMP_VERIFIED_PROSPECTIVE` (or validated with
    `require_pregame_timestamps=True`) MUST supply valid UTC `prediction_utc`, `scheduled_start_utc`,
    and `feature_availability_utc` (or `data_cutoff_utc`) on every row, and is automatically
    rejected on any missing/invalid scheduled start timestamp or post-start/post-prediction leakage.
    """
    rejections: list[str] = []
    warnings: list[str] = []

    # 1. Manifest completeness, verification tier, & traceable version
    for field in REQUIRED_MANIFEST_FIELDS:
        val = manifest.get(field)
        if val is None or (isinstance(val, str) and not val.strip()):
            rejections.append(f"MISSING_MANIFEST_FIELD:{field}")

    v_tier = str(manifest.get("verification_tier") or "HISTORICALLY_RECONSTRUCTED").strip().upper()
    if v_tier not in VALID_VERIFICATION_TIERS:
        rejections.append(f"INVALID_VERIFICATION_TIER:{v_tier}")
    strict_ts = bool(require_pregame_timestamps or v_tier == "TIMESTAMP_VERIFIED_PROSPECTIVE")

    if manifest.get("provider") in (None, "", "unknown"):
        rejections.append("MISSING_PROVIDER_IDENTITY")
    if manifest.get("model_version") in (None, "", "unknown"):
        rejections.append("UNTRACEABLE_MODEL_VERSION")

    if manifest.get("utc_run_timestamp") and parse_utc(manifest["utc_run_timestamp"]) is None:
        rejections.append("INVALID_RUN_TIMESTAMP")

    # 2. Execution assumptions / profitability claim check
    exec_res = manifest.get("execution_results")
    if isinstance(exec_res, dict):
        for k, v in exec_res.items():
            if isinstance(v, dict) and "roi_pct" in v:
                tier = v.get("execution_tier")
                if tier not in VALID_EXECUTION_TIERS:
                    rejections.append(f"UNSUPPORTED_PROFITABILITY_CLAIM:{k}:missing_valid_execution_tier")
                if tier == "verified_fills" and not v.get("verified_fill_evidence"):
                    rejections.append(f"UNSUPPORTED_PROFITABILITY_CLAIM:{k}:verified_fills_without_evidence")
                if v.get("is_verified_historical_execution") and tier != "verified_fills":
                    rejections.append(f"MISLABELED_VERIFIED_EXECUTION:{k}:{tier}")

    # 3. Prediction table validation
    if preds_df is None or len(preds_df) == 0:
        rejections.append("EMPTY_PREDICTIONS")
        return {
            "passed": False,
            "verification_tier": v_tier,
            "rejections": rejections,
            "warnings": warnings,
            "stats": {"n_rows": 0},
        }

    n_rows = len(preds_df)

    # Probability bounds & finiteness
    for col in ("p_home", "p_home_cover", "p_over", "model_prob"):
        if col in preds_df.columns:
            s = pd.to_numeric(preds_df[col], errors="coerce")
            non_null = s[preds_df[col].notna()]
            if len(non_null) > 0:
                bad = (~np.isfinite(non_null)) | (non_null < 0.0) | (non_null > 1.0)
                if bool(bad.any()):
                    rejections.append(f"INVALID_PROBABILITY_VALUES:{col}:{int(bad.sum())}")

    # Duplicate evaluation rows
    key_cols = [c for c in ("game_date", "home_team", "away_team", "provider", "market_type", "side") if c in preds_df.columns]
    if {"game_date", "home_team", "away_team"}.issubset(preds_df.columns):
        dups = int(preds_df.duplicated(subset=key_cols).sum())
        if dups > 0:
            rejections.append(f"DUPLICATE_EVALUATION_ROWS:{dups}")

    # Future information leakage check: train_cutoff_date must NEVER exceed game_date
    if {"train_cutoff_date", "game_date"}.issubset(preds_df.columns):
        gd = preds_df["game_date"].astype(str).str.slice(0, 10)
        tc = preds_df["train_cutoff_date"].astype(str).str.slice(0, 10)
        leaked = int((tc > gd).sum())
        if leaked > 0:
            rejections.append(f"FUTURE_INFORMATION_LEAKAGE:train_cutoff_gt_game_date:{leaked}")

    # Post-start & availability timestamp verification
    post_start_n = 0
    invalid_ts_n = 0
    missing_start_n = 0
    avail_leak_n = 0
    missing_avail_n = 0

    if {"prediction_utc", "scheduled_start_utc"}.issubset(preds_df.columns):
        avail_col = (
            "feature_availability_utc"
            if "feature_availability_utc" in preds_df.columns
            else ("data_cutoff_utc" if "data_cutoff_utc" in preds_df.columns else None)
        )
        if strict_ts and avail_col is None:
            rejections.append("MISSING_FEATURE_AVAILABILITY_TIMESTAMP_COLUMN")
        avail_iter = preds_df[avail_col] if avail_col is not None else [None] * len(preds_df)
        for p_raw, s_raw, a_raw in zip(preds_df["prediction_utc"], preds_df["scheduled_start_utc"], avail_iter):
            p_dt = parse_utc(p_raw)
            s_dt = parse_utc(s_raw)
            a_dt = parse_utc(a_raw) if avail_col is not None else None
            if s_dt is None:
                missing_start_n += 1
                invalid_ts_n += 1
            elif p_dt is None:
                invalid_ts_n += 1
            elif p_dt >= s_dt:
                post_start_n += 1
            if avail_col is not None:
                if a_dt is None:
                    missing_avail_n += 1
                elif p_dt is not None and a_dt > p_dt:
                    avail_leak_n += 1
        if missing_start_n > 0 and strict_ts:
            rejections.append(f"MISSING_OR_INVALID_SCHEDULED_START:{missing_start_n}")
        if invalid_ts_n > 0 and strict_ts:
            rejections.append(f"INVALID_TIMESTAMPS:{invalid_ts_n}")
        if missing_avail_n > 0 and strict_ts:
            rejections.append(f"MISSING_OR_INVALID_AVAILABILITY_TIMESTAMP:{missing_avail_n}")
        if avail_leak_n > 0:
            rejections.append(f"FEATURE_AVAILABILITY_AFTER_PREDICTION:{avail_leak_n}")
        if post_start_n > 0:
            rejections.append(f"POST_START_CONTAMINATION:{post_start_n}")
    elif strict_ts:
        rejections.append("MISSING_PREGAME_TIMESTAMP_COLUMNS")

    # Closing quote after start check
    if {"closing_captured_utc", "scheduled_start_utc"}.issubset(preds_df.columns):
        bad_close = 0
        for c_raw, s_raw in zip(preds_df["closing_captured_utc"], preds_df["scheduled_start_utc"]):
            if pd.isna(c_raw):
                continue
            c_dt = parse_utc(c_raw)
            s_dt = parse_utc(s_raw)
            if c_dt is not None and s_dt is not None and c_dt >= s_dt:
                bad_close += 1
        if bad_close > 0:
            rejections.append(f"POST_START_CLOSING_QUOTE:{bad_close}")

    # Mismatched benchmark sample check
    if benchmark_df is not None and {"game_date", "home_team", "away_team"}.issubset(preds_df.columns) and {"game_date", "home_team", "away_team"}.issubset(benchmark_df.columns):
        p_keys = set(zip(preds_df["game_date"].astype(str), preds_df["home_team"].astype(str), preds_df["away_team"].astype(str)))
        b_keys = set(zip(benchmark_df["game_date"].astype(str), benchmark_df["home_team"].astype(str), benchmark_df["away_team"].astype(str)))
        if p_keys != b_keys:
            rejections.append(f"MISMATCHED_BENCHMARK_SAMPLES:only_in_model={len(p_keys - b_keys)}:only_in_bench={len(b_keys - p_keys)}")

    return {
        "passed": len(rejections) == 0,
        "verification_tier": v_tier,
        "rejections": rejections,
        "warnings": warnings,
        "stats": {
            "n_rows": n_rows,
            "post_start_n": post_start_n,
            "missing_start_n": missing_start_n,
            "invalid_ts_n": invalid_ts_n,
            "avail_leak_n": avail_leak_n,
            "missing_avail_n": missing_avail_n,
        },
    }


def compute_calibration_stats(y: np.ndarray, p: np.ndarray, *, n_bins: int = 10) -> dict[str, Any]:
    """ECE, calibration intercept & slope (logistic), and reliability curve bins."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    n = len(y)
    if n == 0:
        return {"ece": None, "cal_intercept": None, "cal_slope": None, "reliability_bins": []}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mp = float(p[mask].mean())
        my = float(y[mask].mean())
        ece += (cnt / n) * abs(mp - my)
        bins_out.append({
            "bin_lo": round(lo, 2),
            "bin_hi": round(hi, 2),
            "n": cnt,
            "mean_pred": round(mp, 5),
            "mean_actual": round(my, 5),
            "gap": round(mp - my, 5),
        })

    cal_intercept: float | None = None
    cal_slope: float | None = None
    if len(np.unique(y)) == 2 and n >= 20:
        try:
            lp = logit(p).reshape(-1, 1)
            lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(lp, y.astype(int))
            cal_intercept = round(float(lr.intercept_[0]), 5)
            cal_slope = round(float(lr.coef_[0][0]), 5)
        except Exception:
            pass

    return {
        "ece": round(float(ece), 6),
        "cal_intercept": cal_intercept,
        "cal_slope": cal_slope,
        "reliability_bins": bins_out,
    }


def calendar_block_bootstrap_ci(
    dates: Sequence[str],
    values: np.ndarray,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Calendar-date block bootstrap 95% CI (clusters correlated games on the same date)."""
    arr = np.asarray(values, dtype=float)
    ok = np.isfinite(arr)
    arr = arr[ok]
    d_arr = np.asarray([str(d)[:10] for d in dates])[ok]
    if len(arr) < 5:
        return {"mean": float(arr.mean()) if len(arr) else None, "ci_lo": None, "ci_hi": None, "n": int(len(arr)), "n_clusters": 0}

    # Group sums and counts by calendar date for O(n_boot * n_dates) speed
    df_tmp = pd.DataFrame({"d": d_arr, "v": arr})
    grp = df_tmp.groupby("d", sort=True)["v"].agg(["sum", "count"])
    sums = grp["sum"].to_numpy(dtype=float)
    cnts = grp["count"].to_numpy(dtype=float)
    n_c = len(sums)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    se = float(np.std(boot_means, ddof=1))
    mean_v = float(arr.mean())
    # Two-sided bootstrap p-value against null mean = 0
    p_val = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
    return {
        "mean": round(mean_v, 6),
        "se": round(se, 6),
        "ci_lo": round(lo, 6),
        "ci_hi": round(hi, 6),
        "p_value": round(min(1.0, p_val), 5),
        "n": int(len(arr)),
        "n_clusters": int(n_c),
    }


def compute_predictive_metrics(
    df: pd.DataFrame,
    *,
    prob_col: str = "p_home",
    y_col: str = "home_win",
    margin_pred_col: str = "pred_margin",
    margin_act_col: str = "actual_margin",
    total_pred_col: str = "pred_total",
    total_act_col: str = "actual_total",
    spread_col: str = "close_spread_home",
    total_line_col: str = "close_total",
    market_prob_col: str = "close_p_home",
    margin_sd_col: str = "pred_margin_sd",
    total_sd_col: str = "pred_total_sd",
    n_boot: int = 800,
) -> dict[str, Any]:
    """Compute complete Phase 6 predictive metrics with strict matched-sample benchmarks including pushes."""
    if df is None or len(df) == 0:
        return {"n_games": 0}

    y = df[y_col].to_numpy(dtype=int)
    p = np.clip(df[prob_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    dates = df["game_date"].astype(str).tolist()

    ll_vec = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    brier_vec = (p - y) ** 2
    base_rate = float(y.mean())
    base_brier = float(np.mean((base_rate - y) ** 2))
    bss = 1.0 - float(brier_vec.mean()) / max(base_brier, 1e-9)

    acc = float(((p >= 0.5).astype(int) == y).mean())
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    cal = compute_calibration_stats(y, p)

    out: dict[str, Any] = {
        "n_games": int(len(df)),
        "log_loss": round(float(ll_vec.mean()), 6),
        "log_loss_ci": calendar_block_bootstrap_ci(dates, ll_vec, n_boot=n_boot),
        "brier": round(float(brier_vec.mean()), 6),
        "brier_ci": calendar_block_bootstrap_ci(dates, brier_vec, n_boot=n_boot),
        "brier_skill_score": round(float(bss), 6),
        "accuracy": round(acc, 5),
        "roc_auc": round(auc, 5) if auc is not None else None,
        "ece": cal["ece"],
        "cal_intercept": cal["cal_intercept"],
        "cal_slope": cal["cal_slope"],
        "reliability_bins": cal["reliability_bins"],
    }

    # Margin MAE / RMSE & 50%/80%/95% Prediction Interval Coverage
    if {margin_pred_col, margin_act_col}.issubset(df.columns):
        sub_m = df.dropna(subset=[margin_pred_col, margin_act_col])
        if len(sub_m) > 0:
            err_m = sub_m[margin_pred_col].to_numpy(dtype=float) - sub_m[margin_act_col].to_numpy(dtype=float)
            out["margin_mae"] = round(float(np.abs(err_m).mean()), 4)
            out["margin_rmse"] = round(float(np.sqrt(np.mean(err_m ** 2))), 4)
            out["margin_bias"] = round(float(err_m.mean()), 4)
            if margin_sd_col in sub_m.columns and sub_m[margin_sd_col].notna().all():
                sd_m = np.maximum(sub_m[margin_sd_col].to_numpy(dtype=float), 0.1)
                z = np.abs(err_m) / sd_m
                out["margin_pi50_cov"] = round(float((z <= 0.6745).mean()), 4)
                out["margin_pi80_cov"] = round(float((z <= 1.2816).mean()), 4)
                out["margin_pi95_cov"] = round(float((z <= 1.9600).mean()), 4)

    # Total MAE / RMSE & PI Coverage
    if {total_pred_col, total_act_col}.issubset(df.columns):
        sub_t = df.dropna(subset=[total_pred_col, total_act_col])
        if len(sub_t) > 0:
            err_t = sub_t[total_pred_col].to_numpy(dtype=float) - sub_t[total_act_col].to_numpy(dtype=float)
            out["total_mae"] = round(float(np.abs(err_t).mean()), 4)
            out["total_rmse"] = round(float(np.sqrt(np.mean(err_t ** 2))), 4)
            out["total_bias"] = round(float(err_t.mean()), 4)
            if total_sd_col in sub_t.columns and sub_t[total_sd_col].notna().all():
                sd_t = np.maximum(sub_t[total_sd_col].to_numpy(dtype=float), 0.1)
                z = np.abs(err_t) / sd_t
                out["total_pi50_cov"] = round(float((z <= 0.6745).mean()), 4)
                out["total_pi80_cov"] = round(float((z <= 1.2816).mean()), 4)
                out["total_pi95_cov"] = round(float((z <= 1.9600).mean()), 4)

    # STRICTLY MATCHED market probability comparison (same exact game IDs!)
    if market_prob_col in df.columns:
        sub_mk = df.dropna(subset=[market_prob_col])
        if len(sub_mk) >= 10:
            ym = sub_mk[y_col].to_numpy(dtype=int)
            pm = np.clip(sub_mk[prob_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
            pk = np.clip(sub_mk[market_prob_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
            ll_m = -(ym * np.log(pm) + (1.0 - ym) * np.log(1.0 - pm))
            ll_k = -(ym * np.log(pk) + (1.0 - ym) * np.log(1.0 - pk))
            br_m = (pm - ym) ** 2
            br_k = (pk - ym) ** 2
            d_mk = sub_mk["game_date"].astype(str).tolist()
            out["matched_market_ml"] = {
                "n_matched": int(len(sub_mk)),
                "model_log_loss": round(float(ll_m.mean()), 6),
                "market_log_loss": round(float(ll_k.mean()), 6),
                "ll_diff_model_minus_market": round(float((ll_m - ll_k).mean()), 6),
                "ll_diff_ci": calendar_block_bootstrap_ci(d_mk, ll_m - ll_k, n_boot=n_boot),
                "model_brier": round(float(br_m.mean()), 6),
                "market_brier": round(float(br_k.mean()), 6),
                "brier_diff_model_minus_market": round(float((br_m - br_k).mean()), 6),
                "brier_diff_ci": calendar_block_bootstrap_ci(d_mk, br_m - br_k, n_boot=n_boot),
            }

    # STRICTLY MATCHED Spread MAE INCLUDING PUSHES (Audit 2.1) + ATS accuracy (pushes handled separately!)
    if {spread_col, margin_pred_col, margin_act_col}.issubset(df.columns):
        sub_sp = df.dropna(subset=[spread_col, margin_pred_col, margin_act_col])
        if len(sub_sp) >= 10:
            sp = sub_sp[spread_col].to_numpy(dtype=float)  # home spread (e.g., -3.5 => Vegas expects home by +3.5)
            act_m = sub_sp[margin_act_col].to_numpy(dtype=float)
            prd_m = sub_sp[margin_pred_col].to_numpy(dtype=float)
            vegas_m = -sp
            ae_mod = np.abs(prd_m - act_m)
            ae_veg = np.abs(vegas_m - act_m)
            push_mask = np.abs(act_m + sp) <= 1e-6
            non_push = ~push_mask
            d_sp = sub_sp["game_date"].astype(str).tolist()
            ats_hits = ((prd_m[non_push] + sp[non_push]) > 0) == ((act_m[non_push] + sp[non_push]) > 0)
            out["matched_spread"] = {
                "n_matched_incl_pushes": int(len(sub_sp)),
                "n_pushes": int(push_mask.sum()),
                "model_mae_incl_pushes": round(float(ae_mod.mean()), 4),
                "vegas_mae_incl_pushes": round(float(ae_veg.mean()), 4),
                "mae_diff_model_minus_vegas": round(float((ae_mod - ae_veg).mean()), 4),
                "mae_diff_ci": calendar_block_bootstrap_ci(d_sp, ae_mod - ae_veg, n_boot=n_boot),
                "model_rmse_incl_pushes": round(float(np.sqrt(np.mean((prd_m - act_m) ** 2))), 4),
                "vegas_rmse_incl_pushes": round(float(np.sqrt(np.mean((vegas_m - act_m) ** 2))), 4),
                "legacy_vegas_mae_excl_pushes": round(float(ae_veg[non_push].mean()), 4) if non_push.any() else None,
                "ats_n_decided": int(non_push.sum()),
                "ats_accuracy": round(float(ats_hits.mean()), 5) if non_push.any() else None,
            }

    # STRICTLY MATCHED Total MAE INCLUDING PUSHES + O/U accuracy
    if {total_line_col, total_pred_col, total_act_col}.issubset(df.columns):
        sub_tl = df.dropna(subset=[total_line_col, total_pred_col, total_act_col])
        if len(sub_tl) >= 10:
            tl = sub_tl[total_line_col].to_numpy(dtype=float)
            act_t = sub_tl[total_act_col].to_numpy(dtype=float)
            prd_t = sub_tl[total_pred_col].to_numpy(dtype=float)
            ae_mod = np.abs(prd_t - act_t)
            ae_veg = np.abs(tl - act_t)
            push_mask = np.abs(act_t - tl) <= 1e-6
            non_push = ~push_mask
            d_tl = sub_tl["game_date"].astype(str).tolist()
            ou_hits = (prd_t[non_push] > tl[non_push]) == (act_t[non_push] > tl[non_push])
            out["matched_total"] = {
                "n_matched_incl_pushes": int(len(sub_tl)),
                "n_pushes": int(push_mask.sum()),
                "model_mae_incl_pushes": round(float(ae_mod.mean()), 4),
                "vegas_mae_incl_pushes": round(float(ae_veg.mean()), 4),
                "mae_diff_model_minus_vegas": round(float((ae_mod - ae_veg).mean()), 4),
                "mae_diff_ci": calendar_block_bootstrap_ci(d_tl, ae_mod - ae_veg, n_boot=n_boot),
                "ou_n_decided": int(non_push.sum()),
                "ou_accuracy": round(float(ou_hits.mean()), 5) if non_push.any() else None,
            }

    return out


def simulate_execution_tiers(
    df: pd.DataFrame,
    *,
    model_prob_col: str = "p_home",
    entry_prob_col: str = "open_p_home",
    close_prob_col: str = "close_p_home",
    y_col: str = "home_win",
    half_spread_cents: float = 1.0,
    taker_fee_theta: float = 0.01,
    thresholds_pct: Sequence[float] = EDGE_THRESHOLDS_PCT,
    adverse_cents_grid: Sequence[float] = ADVERSE_CENTS_STRESS,
    stake_usd: float = 25.0,
    n_boot: int = 600,
) -> dict[str, Any]:
    """5-tier execution realism simulator across all thresholds & adverse-selection stress levels.

    Explicitly separates:
      1. theoretical_fair_value (zero spread, zero fee, mid-price entry)
      2. hypothetical_maker_100pct (assumes 100% fills at bid = mid - half_spread; LABELED HYPOTHETICAL)
      3. conservative_simulated_maker (models adverse selection: fills ONLY when closing price <= maker_bid
         OR partial fill rate 35% when closing price moves away by <= 2c; zero fills when line runs away > 2c!)
      4. executable_taker (crosses ask = mid + half_spread + Polymarket taker fee)
      5. verified_fills (explicitly marked UNAVAILABLE without historical exchange fill receipts)
    """
    sub = df.dropna(subset=[model_prob_col, entry_prob_col, y_col]).copy()
    if len(sub) < 10:
        return {"n_eligible_games": int(len(sub)), "thresholds": {}, "verified_fills": {"status": "UNAVAILABLE"}}

    p_mod = np.clip(sub[model_prob_col].to_numpy(dtype=float), 0.02, 0.98)
    p_ent = np.clip(sub[entry_prob_col].to_numpy(dtype=float), 0.05, 0.95)
    y_h = sub[y_col].to_numpy(dtype=int)
    has_close = close_prob_col in sub.columns
    p_cls = (
        np.clip(sub[close_prob_col].to_numpy(dtype=float), 0.02, 0.98)
        if has_close
        else np.full(len(sub), np.nan)
    )
    dates = sub["game_date"].astype(str).tolist()
    hs = float(half_spread_cents) / 100.0

    # Pick the higher-edge side per game (home if p_mod > p_ent else away) so max 1 position per game
    bet_home = p_mod >= p_ent
    side_p = np.where(bet_home, p_mod, 1.0 - p_mod)
    side_ent = np.where(bet_home, p_ent, 1.0 - p_ent)
    side_cls = np.where(bet_home, p_cls, 1.0 - p_cls)
    side_y = np.where(bet_home, y_h, 1 - y_h)

    # Filter extreme tail prices where exchange books have poor liquidity
    liq_ok = (side_ent >= 0.12) & (side_ent <= 0.88)
    side_p = side_p[liq_ok]
    side_ent = side_ent[liq_ok]
    side_cls = side_cls[liq_ok]
    side_y = side_y[liq_ok]
    dates_ok = [d for d, ok in zip(dates, liq_ok) if ok]

    def _run_bucket(
        mask: np.ndarray,
        exec_price: np.ndarray,
        fill_weight: np.ndarray,
        tier_name: str,
        fill_assumption: str,
        price_source: str,
    ) -> dict[str, Any]:
        n_pos = int(mask.sum())
        if n_pos == 0:
            return {
                "n_positions": 0,
                "execution_tier": tier_name,
                "is_hypothetical": True,
                "is_verified_historical_execution": False,
                "price_source": price_source,
                "fill_model_assumption": fill_assumption,
            }
        px = np.clip(exec_price[mask], 0.02, 0.985)
        fw = fill_weight[mask]
        yy = side_y[mask]
        pp = side_p[mask]
        cc = side_cls[mask]
        dd = [d for d, m in zip(dates_ok, mask) if m]

        filled_mask = fw > 0
        n_filled = int(filled_mask.sum())
        if n_filled == 0:
            return {
                "n_positions": n_pos,
                "n_filled": 0,
                "fill_rate": 0.0,
                "execution_tier": tier_name,
                "is_hypothetical": True,
                "is_verified_historical_execution": False,
                "price_source": price_source,
                "fill_model_assumption": fill_assumption,
            }

        # Dollar PnL per position scaled by fill weight (partial fills scale stake proportionally)
        st = stake_usd * fw
        pnl = np.where(yy == 1, st * (1.0 / px - 1.0), -st)
        tot_st = float(st.sum())
        tot_pnl = float(pnl.sum())
        roi = (tot_pnl / max(tot_st, 1e-9)) * 100.0

        # Cumulative drawdown on filled positions
        cum = np.cumsum(pnl)
        peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
        max_dd = float(np.max(peak - cum)) if len(cum) else 0.0

        # CLV (closing prob minus execution price, in cents)
        clv_valid = np.isfinite(cc) & filled_mask
        mean_clv = float(np.mean((cc[clv_valid] - px[clv_valid]) * 100.0)) if clv_valid.any() else None

        # Per-dollar return vector on filled positions for block bootstrap CI
        ret_pct = np.where(yy[filled_mask] == 1, (1.0 / px[filled_mask] - 1.0) * 100.0, -100.0)
        d_fill = [d for d, fm in zip(dd, filled_mask) if fm]
        ci = calendar_block_bootstrap_ci(d_fill, ret_pct, n_boot=n_boot)

        return {
            "execution_tier": tier_name,
            "is_hypothetical": True,
            "is_verified_historical_execution": False,
            "price_source": price_source,
            "fill_model_assumption": fill_assumption,
            "n_positions": n_pos,
            "n_filled": n_filled,
            "fill_rate": round(float(fw.mean()), 4),
            "win_rate": round(float(yy[filled_mask].mean()), 4),
            "avg_price": round(float(px[filled_mask].mean()), 4),
            "expected_edge_pp": round(float(np.mean((pp[filled_mask] - px[filled_mask]) * 100.0)), 2),
            "realized_edge_pp": round(float(np.mean((yy[filled_mask] - px[filled_mask]) * 100.0)), 2),
            "roi_pct": round(roi, 2),
            "roi_ci_95": [round(ci["ci_lo"], 2), round(ci["ci_hi"], 2)] if ci["ci_lo"] is not None else None,
            "p_value": ci.get("p_value"),
            "net_pnl_usd": round(tot_pnl, 2),
            "turnover_usd": round(tot_st, 2),
            "max_drawdown_usd": round(max_dd, 2),
            "clv_cents": round(mean_clv, 2) if mean_clv is not None else None,
            "clv_coverage": round(float(clv_valid.sum() / max(n_filled, 1)), 4),
        }

    out_by_mode: dict[str, dict[str, Any]] = {"prob_point_edge": {}, "ev_pct_edge": {}}
    fees = np.array([polymarket_taker_fee_dollars(x + hs, theta=taker_fee_theta) for x in side_ent])

    for mode in ("prob_point_edge", "ev_pct_edge"):
        for thr in thresholds_pct:
            t_key = f"{thr:g}%"
            if mode == "prob_point_edge":
                edge_theo = (side_p - side_ent) * 100.0
                edge_mkr = (side_p - np.maximum(0.02, side_ent - hs)) * 100.0
                edge_tkr = (side_p - (side_ent + hs + fees)) * 100.0
            else:
                edge_theo = ((side_p / side_ent) - 1.0) * 100.0
                mkr_px0 = np.maximum(0.02, side_ent - hs)
                edge_mkr = ((side_p / mkr_px0) - 1.0) * 100.0
                edge_tkr = ((side_p / (side_ent + hs + fees)) - 1.0) * 100.0

            m_theo = edge_theo >= thr
            m_mkr = edge_mkr >= thr
            m_tkr = edge_tkr >= thr

            ones = np.ones(len(side_p), dtype=float)
            mkr_px = np.maximum(0.02, side_ent - hs)
            tkr_px = np.minimum(0.985, side_ent + hs + fees)

            # MODELED SCENARIO (NOT historical exchange order-book replay):
            # - Closing <= maker_bid => 100% modeled fill (adverse selection)
            # - maker_bid < closing <= maker_bid + 0.02 => 35% modeled partial fill
            # - closing > maker_bid + 0.02 => 0% modeled fill (market ran away)
            if np.isfinite(side_cls).any():
                cons_fill = np.where(
                    ~np.isfinite(side_cls),
                    0.40,
                    np.where(side_cls <= mkr_px, 1.0, np.where(side_cls <= mkr_px + 0.02, 0.35, 0.0)),
                )
            else:
                cons_fill = np.full(len(side_p), 0.40)

            price_src = "HISTORICAL_SPORTSBOOK_PRICE_SIMULATION"
            stress_taker: dict[str, Any] = {}
            stress_maker: dict[str, Any] = {}
            for adv in adverse_cents_grid:
                adv_d = float(adv) / 100.0
                lbl = f"+{adv:g}c"
                stress_taker[lbl] = _run_bucket(
                    m_tkr, tkr_px + adv_d, ones,
                    "modeled_sportsbook_price_taker",
                    "MODELED_SCENARIO_TAKER_ASK_PLUS_FEE_NO_DEPTH_REPLAY",
                    price_src,
                )
                stress_maker[lbl] = _run_bucket(
                    m_mkr, mkr_px + adv_d, cons_fill,
                    "modeled_maker_adverse_selection_100_35_0",
                    "MODELED_SCENARIO_MAKER_ADVERSE_SELECTION_100_35_0",
                    price_src,
                )

            out_by_mode[mode][t_key] = {
                "theoretical_fair_value": _run_bucket(
                    m_theo, side_ent, ones,
                    "theoretical_fair_value",
                    "THEORETICAL_MID_PRICE_ZERO_COST",
                    price_src,
                ),
                "hypothetical_maker_100pct": _run_bucket(
                    m_mkr, mkr_px, ones,
                    "modeled_maker_100pct_fill",
                    "MODELED_SCENARIO_MAKER_100PCT_FILL",
                    price_src,
                ),
                "conservative_simulated_maker": stress_maker["+0c"],
                "executable_taker": stress_taker["+0c"],
                "adverse_stress_taker": stress_taker,
                "adverse_stress_conservative_maker": stress_maker,
            }

    return {
        "n_eligible_games": int(len(side_p)),
        "execution_source_type": "HISTORICAL_SPORTSBOOK_PRICE_SIMULATION",
        "is_verified_historical_execution": False,
        "half_spread_cents": half_spread_cents,
        "taker_fee_theta": taker_fee_theta,
        "fill_model_disclosure": (
            "All returns in this block are MODELED SCENARIOS derived from historical sportsbook odds "
            "(not exchange order-book replay and not verified live fills). Maker adverse-selection uses "
            "a modeled 100% / 35% / 0% fill assumption based on closing price movement."
        ),
        "thresholds": out_by_mode,
        "verified_fills": {
            "execution_tier": "verified_fills",
            "status": "UNAVAILABLE",
            "is_verified_historical_execution": False,
            "note": "No historical live exchange fill receipts exist for backtested seasons.",
        },
    }


def compute_independence_matrix(
    preds_by_provider: dict[str, pd.DataFrame],
    *,
    market_prob_col: str = "close_p_home",
) -> dict[str, Any]:
    """Compute Phase 3.2 pairwise model independence statistics on exact common game IDs."""
    provs = sorted(preds_by_provider.keys())
    if len(provs) < 2:
        return {"providers": provs, "n_common_games": 0}

    # Build inner join on (game_date, home_team, away_team)
    merged: pd.DataFrame | None = None
    for p in provs:
        dfp = preds_by_provider[p].copy()
        dfp["_key"] = (
            dfp["game_date"].astype(str).str.slice(0, 10)
            + "|"
            + dfp["home_team"].astype(str)
            + "|"
            + dfp["away_team"].astype(str)
        )
        dfp = dfp.drop_duplicates(subset=["_key"])
        cols_keep = ["_key", "p_home", "pred_margin", "pred_total"]
        if merged is None:
            meta_cols = [c for c in ("game_date", "home_team", "away_team", "home_win", "actual_margin", "actual_total", market_prob_col, "open_p_home") if c in dfp.columns]
            base = dfp[["_key"] + meta_cols].copy()
            for c in ("p_home", "pred_margin", "pred_total"):
                if c in dfp.columns:
                    base[f"{p}__{c}"] = dfp[c].to_numpy(dtype=float)
            merged = base
        else:
            ren = {c: f"{p}__{c}" for c in ("p_home", "pred_margin", "pred_total") if c in dfp.columns}
            merged = merged.merge(dfp[["_key"] + list(ren.keys())].rename(columns=ren), on="_key", how="inner")

    if merged is None or len(merged) < 10:
        return {"providers": provs, "n_common_games": int(len(merged) if merged is not None else 0)}

    y = merged["home_win"].to_numpy(dtype=float)
    has_mkt = market_prob_col in merged.columns and merged[market_prob_col].notna().sum() >= 10
    p_mkt = (
        np.clip(merged[market_prob_col].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
        if has_mkt
        else None
    )

    matrices: dict[str, dict[str, dict[str, float | None]]] = {
        "raw_prob_corr": {},
        "log_odds_corr": {},
        "margin_corr": {},
        "total_corr": {},
        "residual_corr": {},
        "market_relative_corr": {},
        "mean_abs_prob_diff_pp": {},
        "mean_abs_margin_diff": {},
        "mean_abs_total_diff": {},
        "opposite_side_rate": {},
        "within_0_5pp": {},
        "within_1pp": {},
        "within_2pp": {},
        "within_3pp": {},
        "within_5pp": {},
    }

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 5 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
            return None
        return round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 6)

    for a in provs:
        for k in matrices:
            matrices[k][a] = {}
        pa = np.clip(merged[f"{a}__p_home"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
        la = logit(pa)
        ra = pa - y
        ma = merged[f"{a}__pred_margin"].to_numpy(dtype=float) if f"{a}__pred_margin" in merged.columns else np.full(len(merged), np.nan)
        ta = merged[f"{a}__pred_total"].to_numpy(dtype=float) if f"{a}__pred_total" in merged.columns else np.full(len(merged), np.nan)
        for b in provs:
            pb = np.clip(merged[f"{b}__p_home"].to_numpy(dtype=float), 1e-4, 1.0 - 1e-4)
            lb = logit(pb)
            rb = pb - y
            mb = merged[f"{b}__pred_margin"].to_numpy(dtype=float) if f"{b}__pred_margin" in merged.columns else np.full(len(merged), np.nan)
            tb = merged[f"{b}__pred_total"].to_numpy(dtype=float) if f"{b}__pred_total" in merged.columns else np.full(len(merged), np.nan)

            diff_pp = np.abs(pa - pb) * 100.0
            matrices["raw_prob_corr"][a][b] = _safe_corr(pa, pb)
            matrices["log_odds_corr"][a][b] = _safe_corr(la, lb)
            matrices["margin_corr"][a][b] = _safe_corr(ma, mb)
            matrices["total_corr"][a][b] = _safe_corr(ta, tb)
            matrices["residual_corr"][a][b] = _safe_corr(ra, rb)
            if p_mkt is not None:
                mk_ok = np.isfinite(p_mkt)
                matrices["market_relative_corr"][a][b] = _safe_corr((pa - p_mkt)[mk_ok], (pb - p_mkt)[mk_ok])
                # Opposite-side recommendation relative to market!
                opp = ((pa[mk_ok] > p_mkt[mk_ok]) != (pb[mk_ok] > p_mkt[mk_ok])).mean()
                matrices["opposite_side_rate"][a][b] = round(float(opp), 4)
            else:
                matrices["market_relative_corr"][a][b] = None
                opp = ((pa >= 0.5) != (pb >= 0.5)).mean()
                matrices["opposite_side_rate"][a][b] = round(float(opp), 4)

            matrices["mean_abs_prob_diff_pp"][a][b] = round(float(diff_pp.mean()), 3)
            matrices["mean_abs_margin_diff"][a][b] = round(float(np.nanmean(np.abs(ma - mb))), 3) if np.isfinite(ma - mb).any() else None
            matrices["mean_abs_total_diff"][a][b] = round(float(np.nanmean(np.abs(ta - tb))), 3) if np.isfinite(ta - tb).any() else None
            matrices["within_0_5pp"][a][b] = round(float((diff_pp <= 0.5).mean()), 4)
            matrices["within_1pp"][a][b] = round(float((diff_pp <= 1.0).mean()), 4)
            matrices["within_2pp"][a][b] = round(float((diff_pp <= 2.0).mean()), 4)
            matrices["within_3pp"][a][b] = round(float((diff_pp <= 3.0).mean()), 4)
            matrices["within_5pp"][a][b] = round(float((diff_pp <= 5.0).mean()), 4)

    return {
        "providers": provs,
        "n_common_games": int(len(merged)),
        "matrices": matrices,
    }
