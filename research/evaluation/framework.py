"""Phase 5 — Independent Chronological Walk-Forward Evaluation & Multi-Benchmark Harness.

Supports:
  - Expanding / rolling chronological walk-forward folds (strictly ordered by `event_ts`)
  - Frozen holdout datasets (`HoldoutFreeze`: immutable date split + SHA-256 game-ID seal)
  - Four standardized benchmarks evaluated on identical common samples:
      1. Simple Elo (`simple_elo_prob_home`)
      2. Existing Production Model (read-only evaluation of `DEFAULT_SPORT_CONFIGS[sport]`)
      3. Contemporaneous No-Vig Market Consensus (strictly `available_at_ts <= cutoff`, NEVER closing!)
      4. Closing Market (explicitly labeled `retrospective_only=True`)
  - All 10+ metrics + paired date-block bootstrap 95% CIs + all 8 bias reports
  - Writes standardized predictions (`model_predictions`) and summary metrics (`model_performance`)
    back to the shared DuckDB/Parquet research lake without touching production serving defaults.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from research.evaluation.bias_reports import generate_bias_reports
from research.evaluation.features import build_point_in_time_game_features
from research.evaluation.metrics import (
    paired_block_bootstrap_ci,
    summarize_predictions,
)
from research.shared.db import DEFAULT_LAKE_ROOT, ResearchDatabase
from research.shared.odds import compute_contemporaneous_consensus
from research.shared.schema import canonical_hash, ensure_utc, make_record_id

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class HoldoutSplit:
    sport: str
    holdout_start_date: str
    dev_game_ids: tuple[str, ...]
    holdout_game_ids: tuple[str, ...]
    manifest_hash: str
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sport": self.sport,
            "holdout_start_date": self.holdout_start_date,
            "dev_count": len(self.dev_game_ids),
            "holdout_count": len(self.holdout_game_ids),
            "dev_ids_hash": canonical_hash(list(self.dev_game_ids), length=24),
            "holdout_ids_hash": canonical_hash(list(self.holdout_game_ids), length=24),
            "manifest_hash": self.manifest_hash,
            "created_utc": self.created_utc,
        }


def create_frozen_holdout_split(
    features_df: pd.DataFrame,
    *,
    sport: str,
    holdout_start_date: str | None = None,
    holdout_fraction: float = 0.20,
    save_path: str | Path | None = None,
) -> HoldoutSplit:
    """Create a deterministic, cryptographically hashed chronological Dev vs Holdout split."""
    final_df = features_df[features_df["is_final"] & features_df["outcome_home_win"].notna()].copy()
    final_df = final_df.sort_values(["event_ts", "game_id"]).reset_index(drop=True)
    if final_df.empty:
        raise ValueError(f"No completed games available to create holdout split for {sport}")

    if holdout_start_date:
        cut_date = str(holdout_start_date)[:10]
    else:
        cut_idx = max(1, int(len(final_df) * (1.0 - holdout_fraction)))
        cut_date = str(final_df.iloc[min(cut_idx, len(final_df) - 1)]["game_date"])[:10]

    dev_ids = tuple(final_df[final_df["game_date"].astype(str) < cut_date]["game_id"].astype(str).tolist())
    holdout_ids = tuple(final_df[final_df["game_date"].astype(str) >= cut_date]["game_id"].astype(str).tolist())
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    mhash = canonical_hash({"sport": sport.upper(), "cut": cut_date, "dev": dev_ids, "holdout": holdout_ids}, length=24)
    split = HoldoutSplit(
        sport=sport.upper(),
        holdout_start_date=cut_date,
        dev_game_ids=dev_ids,
        holdout_game_ids=holdout_ids,
        manifest_hash=mhash,
        created_utc=created,
    )
    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = split.to_dict()
        payload["holdout_game_ids"] = list(holdout_ids)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return split


def chronological_walk_forward_predict(
    df: pd.DataFrame,
    fit_predict_fn: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame],
    *,
    warmup_frac: float = 0.45,
    min_train_rows: int = 80,
    n_folds: int = 6,
    window_mode: str = "expanding",
    rolling_window_size: int | None = None,
) -> pd.DataFrame:
    """Run strictly chronological walk-forward folds (`train_end < test_start` by date).

    `fit_predict_fn(train_df, test_df)` must return a DataFrame aligned to `test_df` containing
    at minimum `game_id`, `raw_prob`, `calibrated_prob`, and optionally `pred_margin_home`,
    `pred_total`, `uncertainty_std`.
    """
    ordered = df.sort_values(["event_ts", "game_id"]).reset_index(drop=True)
    n = len(ordered)
    start_idx = max(min_train_rows, int(n * warmup_frac))
    if start_idx >= n:
        raise ValueError(f"Insufficient rows ({n}) for walk-forward warmup ({start_idx})")

    step = max(1, (n - start_idx) // max(1, n_folds))
    preds: list[pd.DataFrame] = []
    cut = start_idx
    fold_id = 0
    while cut < n:
        end = min(n, cut + step)
        tr_start = 0 if window_mode == "expanding" else max(0, cut - int(rolling_window_size or start_idx))
        train_df = ordered.iloc[tr_start:cut].copy()
        test_df = ordered.iloc[cut:end].copy()

        # Hard chronological boundary invariant: max(train.event_ts) <= min(test.event_ts)
        max_tr_ts = pd.to_datetime(train_df["event_ts"], utc=True).max()
        min_te_ts = pd.to_datetime(test_df["event_ts"], utc=True).min()
        if max_tr_ts > min_te_ts:
            raise AssertionError(f"Chronological fold leak: train max {max_tr_ts} > test min {min_te_ts}")

        # Prevent same-timestamp boundary leakage if a slate straddles the fold cut
        if max_tr_ts == min_te_ts:
            train_df = train_df[pd.to_datetime(train_df["event_ts"], utc=True) < min_te_ts].copy()
        if train_df.empty or test_df.empty:
            cut = end
            continue

        fold_pred = fit_predict_fn(train_df, test_df).copy()
        fold_pred["fold_id"] = fold_id
        preds.append(fold_pred)
        fold_id += 1
        cut = end

    if not preds:
        return pd.DataFrame()
    return pd.concat(preds, ignore_index=True)


def default_logistic_ridge_model(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Clean, fast, leak-free baseline model (Logistic + Ridge margin/total) for reference & testing."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    feat_cols = [
        "elo_diff_home",
        "net_rtg_diff_home",
        "efg_diff_home",
        "tov_diff_home",
        "rest_diff_home",
        "exp_pace",
        "neutral_site",
    ]
    avail_cols = [c for c in feat_cols if c in train_df.columns]
    X_tr = train_df[avail_cols].astype(float).fillna(0.0).to_numpy()
    X_te = test_df[avail_cols].astype(float).fillna(0.0).to_numpy()
    y_tr = train_df["outcome_home_win"].astype(int).to_numpy()

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    clf = LogisticRegression(C=0.25, max_iter=500)
    clf.fit(X_tr_s, y_tr)
    probs = np.clip(clf.predict_proba(X_te_s)[:, 1], 0.01, 0.99)

    pred_margin = np.full(len(test_df), np.nan)
    if "actual_margin_home" in train_df.columns and train_df["actual_margin_home"].notna().sum() >= 30:
        m_mask = train_df["actual_margin_home"].notna().to_numpy()
        reg_m = Ridge(alpha=25.0).fit(X_tr_s[m_mask], train_df.loc[m_mask, "actual_margin_home"].astype(float))
        pred_margin = reg_m.predict(X_te_s)

    pred_total = np.full(len(test_df), np.nan)
    if "actual_total_points" in train_df.columns and train_df["actual_total_points"].notna().sum() >= 30:
        t_mask = train_df["actual_total_points"].notna().to_numpy()
        reg_t = Ridge(alpha=25.0).fit(X_tr_s[t_mask], train_df.loc[t_mask, "actual_total_points"].astype(float))
        pred_total = reg_t.predict(X_te_s)

    return pd.DataFrame(
        {
            "game_id": test_df["game_id"].values,
            "raw_prob": probs,
            "calibrated_prob": probs,
            "pred_margin_home": pred_margin,
            "pred_total": pred_total,
            "uncertainty_std": np.full(len(test_df), 0.04),
        }
    )


def evaluate_model_predictions(
    db: ResearchDatabase,
    *,
    sport: str,
    experiment_id: str,
    provider: str,
    model_version: str,
    config_hash: str,
    predictions_df: pd.DataFrame,
    features_df: pd.DataFrame,
    production_preds_df: pd.DataFrame | None = None,
    horizon_bucket: str = "T-6h",
    split_name: str = "walk_forward_dev",
    is_holdout: bool = False,
    n_bootstrap: int = 500,
    persist_to_db: bool = True,
) -> dict[str, Any]:
    """Evaluate predictions against all 4 benchmarks, 10+ metrics, block-bootstrap CIs & 8 bias slices."""
    sp = sport.upper()
    merged = predictions_df.merge(
        features_df[
            [
                "game_id",
                "season",
                "game_date",
                "event_ts",
                "decision_cutoff_ts",
                "features_available_at_ts",
                "neutral_site",
                "is_conference_game",
                "actual_margin_home",
                "actual_total_points",
                "outcome_home_win",
                "simple_elo_prob_home",
                "simple_elo_margin_home",
            ]
        ],
        on="game_id",
        how="inner",
        suffixes=("", "_feat"),
    )
    merged = merged[merged["outcome_home_win"].notna()].copy()
    if merged.empty:
        return {"sport": sp, "experiment_id": experiment_id, "n_obs": 0, "error": "No settled predictions matched"}

    # Strict anti-lookahead check on every single prediction row
    feat_avail = pd.to_datetime(merged["features_available_at_ts"], utc=True)
    cut_ts = pd.to_datetime(merged["decision_cutoff_ts"], utc=True)
    if bool((feat_avail > cut_ts).any()):
        raise ValueError("Lookahead violation detected: features_available_at_ts > decision_cutoff_ts")

    merged["outcome"] = merged["outcome_home_win"].astype(float)
    merged["market_type"] = merged.get("market_type", "ML")
    merged["side"] = merged.get("side", "HOME")
    merged["horizon_bucket"] = horizon_bucket

    # Attach contemporaneous no-vig consensus (NEVER closing!) AND retrospective closing market separately
    odds_df = db.query_df(
        "SELECT * FROM historical_sportsbook_odds WHERE sport = ? AND market_type = 'ML'",
        [sp],
    )
    contemp_probs: list[float | None] = []
    closing_probs: list[float | None] = []
    for r in merged.to_dict(orient="records"):
        gid = str(r["game_id"])
        cts = r["decision_cutoff_ts"]
        ev_ts = r["event_ts"]
        c_cons = compute_contemporaneous_consensus(
            odds_df,
            game_id=gid,
            market_type="ML",
            as_of_ts=cts,
            horizon_bucket=horizon_bucket if horizon_bucket != "last_valid_pregame_close" else None,
        )
        cl_cons = compute_contemporaneous_consensus(
            odds_df,
            game_id=gid,
            market_type="ML",
            as_of_ts=ev_ts,
            horizon_bucket="last_valid_pregame_close",
        )
        contemp_probs.append(c_cons["consensus_prob_a"] if c_cons else None)
        closing_probs.append(cl_cons["consensus_prob_a"] if cl_cons else None)

    merged["contemp_market_prob"] = contemp_probs
    merged["closing_market_prob"] = closing_probs

    # Attach existing production model predictions when provided
    if production_preds_df is not None and not production_preds_df.empty:
        prod_sub = production_preds_df[["game_id", "calibrated_prob"]].rename(
            columns={"calibrated_prob": "prod_model_prob"}
        )
        merged = merged.merge(prod_sub, on="game_id", how="left")
    else:
        merged["prod_model_prob"] = np.nan

    # 1. Candidate overall summary
    candidate_metrics = summarize_predictions(merged, prob_col="calibrated_prob")

    # 2. All 4 standardized benchmarks (evaluated strictly on common non-null samples!)
    blocks = merged["game_date"].astype(str).tolist()
    benchmarks: dict[str, Any] = {}

    # Benchmark A: Simple Elo
    benchmarks["simple_elo"] = {
        "summary": summarize_predictions(
            merged.assign(pred_margin_home=merged["simple_elo_margin_home"]),
            prob_col="simple_elo_prob_home",
        ),
        "paired_bootstrap_vs_candidate": paired_block_bootstrap_ci(
            merged["outcome"], merged["calibrated_prob"], merged["simple_elo_prob_home"], blocks, n_resamples=n_bootstrap
        ),
    }

    # Benchmark B: Existing Production Model
    prod_mask = merged["prod_model_prob"].notna()
    if bool(prod_mask.any()):
        pm = merged[prod_mask]
        benchmarks["existing_production_model"] = {
            "coverage": f"{len(pm)}/{len(merged)}",
            "summary": summarize_predictions(pm, prob_col="prod_model_prob"),
            "paired_bootstrap_vs_candidate": paired_block_bootstrap_ci(
                pm["outcome"], pm["calibrated_prob"], pm["prod_model_prob"], pm["game_date"].astype(str).tolist(), n_resamples=n_bootstrap
            ),
        }
    else:
        benchmarks["existing_production_model"] = {"coverage": f"0/{len(merged)}", "summary": None, "paired_bootstrap_vs_candidate": None}

    # Benchmark C: Contemporaneous No-Vig Market Consensus (strictly non-closing!)
    cm_mask = merged["contemp_market_prob"].notna()
    if bool(cm_mask.any()):
        cm = merged[cm_mask]
        benchmarks["contemporaneous_novig_market"] = {
            "coverage": f"{len(cm)}/{len(merged)}",
            "horizon_bucket": horizon_bucket,
            "summary": summarize_predictions(cm, prob_col="contemp_market_prob"),
            "paired_bootstrap_vs_candidate": paired_block_bootstrap_ci(
                cm["outcome"], cm["calibrated_prob"], cm["contemp_market_prob"], cm["game_date"].astype(str).tolist(), n_resamples=n_bootstrap
            ),
        }
    else:
        benchmarks["contemporaneous_novig_market"] = {
            "coverage": f"0/{len(merged)}",
            "horizon_bucket": horizon_bucket,
            "note": "No strictly pre-cutoff non-closing historical odds available; closing lines NOT substituted.",
            "summary": None,
            "paired_bootstrap_vs_candidate": None,
        }

    # Benchmark D: Closing Market (Retrospective Only)
    cl_mask = merged["closing_market_prob"].notna()
    if bool(cl_mask.any()):
        clm = merged[cl_mask]
        benchmarks["closing_market_retrospective"] = {
            "retrospective_only": True,
            "coverage": f"{len(clm)}/{len(merged)}",
            "summary": summarize_predictions(clm, prob_col="closing_market_prob"),
            "paired_bootstrap_vs_candidate": paired_block_bootstrap_ci(
                clm["outcome"], clm["calibrated_prob"], clm["closing_market_prob"], clm["game_date"].astype(str).tolist(), n_resamples=n_bootstrap
            ),
        }
    else:
        benchmarks["closing_market_retrospective"] = {
            "retrospective_only": True,
            "coverage": f"0/{len(merged)}",
            "summary": None,
            "paired_bootstrap_vs_candidate": None,
        }

    # 3. All 8 separate bias reports
    bias_reports = generate_bias_reports(merged, prob_col="calibrated_prob")

    # 4. Persist standardized predictions & performance back to DuckDB/Parquet
    snap_hash = db.snapshot_manifest()["data_snapshot_hash"]
    if persist_to_db and not db.read_only:
        now_utc = datetime.now(timezone.utc)
        pred_records = []
        for r in merged.to_dict(orient="records"):
            pred_id = make_record_id("model_predictions", experiment_id, r["game_id"], "ML", "HOME", horizon_bucket)
            pred_records.append(
                {
                    "record_id": pred_id,
                    "sport": sp,
                    "season": int(r["season"]),
                    "source": f"model:{provider}:{model_version}",
                    "event_ts": ensure_utc(r["event_ts"]),
                    "published_ts": ensure_utc(r["decision_cutoff_ts"]),
                    "ingested_ts": now_utc,
                    "available_at_ts": ensure_utc(r["decision_cutoff_ts"]),
                    "data_version": "v1",
                    "quality_flags": ["holdout"] if is_holdout else ["walk_forward_dev"],
                    "prediction_id": pred_id,
                    "experiment_id": experiment_id,
                    "provider": provider,
                    "model_version": model_version,
                    "config_hash": config_hash,
                    "data_snapshot_hash": snap_hash,
                    "game_id": str(r["game_id"]),
                    "market_type": "ML",
                    "side": "HOME",
                    "line": None,
                    "decision_cutoff_ts": ensure_utc(r["decision_cutoff_ts"]),
                    "horizon_bucket": horizon_bucket,
                    "raw_prob": float(r["raw_prob"]),
                    "calibrated_prob": float(r["calibrated_prob"]),
                    "pred_margin_home": float(r["pred_margin_home"]) if pd.notna(r.get("pred_margin_home")) else None,
                    "pred_total": float(r["pred_total"]) if pd.notna(r.get("pred_total")) else None,
                    "uncertainty_std": float(r["uncertainty_std"]) if pd.notna(r.get("uncertainty_std")) else None,
                    "is_holdout": bool(is_holdout),
                    "features_available_at_ts": ensure_utc(r["features_available_at_ts"]),
                }
            )
        db.write_records("model_predictions", pred_records, refresh_catalog=False)

        eval_id = make_record_id("model_performance", experiment_id, split_name, "overall", snap_hash)
        max_season = int(merged["season"].max())
        perf_record = {
            "record_id": eval_id,
            "sport": sp,
            "season": max_season,
            "source": "research_evaluator_v1",
            "event_ts": now_utc,
            "published_ts": now_utc,
            "ingested_ts": now_utc,
            "available_at_ts": now_utc,
            "data_version": "v1",
            "quality_flags": ["holdout"] if is_holdout else ["walk_forward_dev"],
            "evaluation_id": eval_id,
            "experiment_id": experiment_id,
            "provider": provider,
            "model_version": model_version,
            "market_type": "ML",
            "split_name": split_name,
            "slice_name": "overall",
            "n_obs": int(candidate_metrics["n_obs"]),
            "log_loss": candidate_metrics["log_loss"],
            "brier_score": candidate_metrics["brier_score"],
            "ece": candidate_metrics["ece"],
            "margin_mae": candidate_metrics["margin_mae"],
            "total_mae": candidate_metrics["total_mae"],
            "mean_clv": candidate_metrics["clv"]["mean_clv"],
            "paper_roi": candidate_metrics["paper_betting"]["paper_roi"],
            "max_drawdown": candidate_metrics["paper_betting"]["max_drawdown"],
            "metrics_json": json.dumps({"candidate": candidate_metrics, "benchmarks": benchmarks}, default=str),
        }
        db.write_records("model_performance", [perf_record], refresh_catalog=True)

    return {
        "sport": sp,
        "experiment_id": experiment_id,
        "provider": provider,
        "model_version": model_version,
        "config_hash": config_hash,
        "data_snapshot_hash": snap_hash,
        "split_name": split_name,
        "is_holdout": is_holdout,
        "horizon_bucket": horizon_bucket,
        "candidate": candidate_metrics,
        "benchmarks": benchmarks,
        "bias_reports": bias_reports,
    }


def run_flagship_ncaab_benchmark(
    lake_root: str | Path = DEFAULT_LAKE_ROOT,
    *,
    max_games: int = 1200,
    horizon_hours: float = 6.0,
    n_bootstrap: int = 300,
) -> dict[str, Any]:
    """Run an end-to-end flagship NCAAB chronological walk-forward evaluation on the research lake."""
    db = ResearchDatabase(lake_root=lake_root, read_only=False)
    feats = build_point_in_time_game_features(db, "NCAAB", horizon_hours=horizon_hours, max_games=max_games)
    final_df = feats[feats["is_final"] & feats["outcome_home_win"].notna()].copy()
    split = create_frozen_holdout_split(final_df, sport="NCAAB", holdout_fraction=0.20)
    dev_df = final_df[final_df["game_id"].isin(set(split.dev_game_ids))].copy()

    wf_preds = chronological_walk_forward_predict(
        dev_df, default_logistic_ridge_model, warmup_frac=0.45, min_train_rows=100, n_folds=5
    )
    report = evaluate_model_predictions(
        db,
        sport="NCAAB",
        experiment_id="ncaab_flagship_baseline_v1",
        provider="shared",
        model_version="pit_logistic_ridge_v1",
        config_hash=canonical_hash({"model": "pit_logistic_ridge_v1", "horizon_hours": horizon_hours}),
        predictions_df=wf_preds,
        features_df=dev_df,
        horizon_bucket=f"T-{int(horizon_hours)}h",
        split_name="walk_forward_dev",
        is_holdout=False,
        n_bootstrap=n_bootstrap,
        persist_to_db=True,
    )
    report["holdout_split"] = split.to_dict()
    return report
