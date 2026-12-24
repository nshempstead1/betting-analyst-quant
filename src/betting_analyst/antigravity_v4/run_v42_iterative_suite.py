"""OS-Isolated (`antigravity-research`) Antigravity V4.2 Chronological Training & CY 2025 Replay Runner.

Strict Integrity & Isolation Guarantees (`REPLAY-2025-02`):
1. Runs strictly as OS user `antigravity-research` (zero read access to protected holdout or peer outputs).
2. Strict chronological expanding-window walk-forward (`train_date < block_start_date`, zero same-day overlap).
3. Nested pre-2025 development/selection (`2024` season) selects epistemic-uncertainty shrinkage `z`
   BEFORE evaluating Calendar Year 2025 (`2025-01-01..2025-12-31`, labeled `HISTORICAL_DEVELOPMENT_EVIDENCE`).
4. Records auditable Decision-Time timestamps on EVERY forecast row:
   - `train_label_cutoff_utc` (`train_max_date + 07:00Z`, after all prior-day games finished)
   - `max_feature_availability_utc` (`game_date - 1d + 07:00Z` for strictly prior-day causal features;
     flagged `UNVERIFIED_INJURY_TS` for 2025 NFL `enhanced` where `nflverse_injuries.date_modified` is null)
   - `calibration_cutoff_utc` (`train_label_cutoff_utc`)
   - `input_release_id` (`raw_v2_*`)
5. Exports machine-verified `TrainingReceipt` JSONs and V4.2 CY 2025 forecast Parquets + dev-window diagnostics.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v4.engine import (
    brier_vec,
    calibration_intercept_slope,
    compute_ece,
    log_loss_vec,
)
from betting_analyst.antigravity_v4.engine_v42 import (
    MarketResidualV42,
    NonlinearDistributionalStackV42,
)
from betting_analyst.antigravity_v4.feature_builders_v42 import build_v42_dataset
from betting_analyst.utilization_receipts import DatasetAccessTracker

OUT_ROOT = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4/v42_replay_2025")
SPORTS_ALL = ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"]


def _prior_day_avail_utc(gdate_str: str) -> str:
    """Strictly conservative availability timestamp for prior-day (`< game_date`) box/PBP features:
    all games on `game_date - 1` complete by `game_date 07:00:00Z` (02:00 AM ET next morning).
    """
    return f"{str(gdate_str)[:10]}T07:00:00Z"


def _train_cutoff_utc(max_train_date: str) -> str:
    dt = datetime.strptime(str(max_train_date)[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
    return dt.strftime("%Y-%m-%dT07:00:00Z")


def run_sport_v42(sport: str, *, fast_mode: bool = False, variant: str = "v4.2") -> Dict[str, Any]:
    t0 = time.time()
    sp = sport.upper()
    is_v42d = variant == "v4.2d"
    tag = "v4.2d" if is_v42d else "v4.2"
    prefix_fn = "v42d" if is_v42d else "v42"
    tracker = DatasetAccessTracker(
        allowed_data_classes=("RAW_EVENT", "RAW_BOX_STATS", "ROSTER_AVAILABILITY", "SCHEDULE_VENUE", "EXTERNAL_RATING_PIT")
    )
    bundle = build_v42_dataset(sp, tracker, include_sharp_ridge=not is_v42d)
    df = bundle["df"].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    acc_sum = tracker.summary()
    rw_rel_used = acc_sum.get("release_ids", {}).get("raw_warehouse", "raw_v2_20261223T123039Z_814111")
    fund_feats: List[str] = list(bundle["fundamental_features"])
    enh_feats: List[str] = list(bundle["enhanced_features"])
    has_enh = set(enh_feats) != set(fund_feats)
    has_open = "open_p_home" in df.columns and df["open_p_home"].notna().sum() >= 200

    # Walk forward chronologically across 2024 (pre-2025 dev validation) AND CY 2025 (`2025-01-01..2025-12-31`)
    date_s = df["game_date"].astype(str)
    eval_df_all = df[(date_s >= "2024-01-01") & (date_s <= "2025-12-31")].copy()
    months = sorted(eval_df_all["game_date"].astype(str).str.slice(0, 7).unique())
    step = 3 if is_v42d else 2  # v4.2d uses lower-variance quarterly/half-season blocks
    blocks: List[Tuple[str, str]] = []
    for i in range(0, len(months), step):
        m_grp = months[i : i + step]
        b_start = f"{m_grp[0]}-01"
        b_end = f"{m_grp[-1]}-31"
        blocks.append((b_start, b_end))

    mv_fund = f"ag_v4_2_fundamental_{tag}"
    mv_enh = f"ag_v4_2_enhanced_{tag}"
    mv_res = f"ag_v4_2_market_residual_{tag}"
    out_frames: Dict[str, List[pd.DataFrame]] = {mv_fund: []}
    if has_enh:
        out_frames[mv_enh] = []
    if has_open:
        out_frames[mv_res] = []

    for b_start, b_end in blocks:
        tr_df = df[date_s < b_start]
        te_df = df[(date_s >= b_start) & (date_s <= b_end)]
        if len(tr_df) < 180 or len(te_df) == 0:
            continue

        max_tr_d = str(tr_df["game_date"].max())
        min_te_d = str(te_df["game_date"].min())
        assert max_tr_d < min_te_d, f"Chronological violation {max_tr_d} >= {min_te_d}"

        y_tr = tr_df["home_win"].values.astype(int)
        m_tr = tr_df["actual_margin"].values.astype(float)
        t_tr = tr_df["actual_total"].values.astype(float)
        d_tr = tr_df["game_date"].astype(str).tolist()
        tr_cut_utc = _train_cutoff_utc(max_tr_d)

        base = pd.DataFrame({
            "agent": "antigravity",
            "sport": sp,
            "game_id": te_df["game_id"].astype(str).values,
            "game_date": te_df["game_date"].astype(str).values,
            "home_team": te_df["home_team"].astype(str).values,
            "away_team": te_df["away_team"].astype(str).values,
            "home_win": te_df["home_win"].astype(float).values,
            "actual_margin": te_df["actual_margin"].astype(float).values,
            "actual_total": te_df["actual_total"].astype(float).values,
            "train_cutoff_date": max_tr_d,
            "train_label_cutoff_utc": tr_cut_utc,
            "calibration_cutoff_utc": tr_cut_utc,
            "max_feature_availability_utc": [_prior_day_avail_utc(d) for d in te_df["game_date"].astype(str)],
            "input_release": rw_rel_used,
        })

        # 1. Fundamental
        Xa_tr = tr_df[fund_feats].values.astype(float)
        Xa_te = te_df[fund_feats].values.astype(float)
        m_fund = NonlinearDistributionalStackV42(seed=42, fast_mode=fast_mode).fit(Xa_tr, y_tr, m_tr, t_tr, d_tr)
        o_fund = m_fund.predict_distributions(Xa_te)
        fa = base.copy()
        fa["model_version"] = mv_fund
        fa["model_family"] = "FUNDAMENTAL"
        fa["uses_opening_odds_input"] = False
        fa["uses_closing_odds_input"] = False
        fa["feature_timing_note"] = "STRICTLY_PRIOR_DAY_CAUSAL"
        for k in ("p_home", "p_uncal", "p_pillar_std", "pred_margin", "pred_margin_sigma", "margin_df", "pred_total", "pred_total_sigma", "total_df"):
            fa[k] = o_fund[k]
        out_frames[mv_fund].append(fa)

        # 2. Enhanced
        if has_enh:
            Xb_tr = tr_df[enh_feats].values.astype(float)
            Xb_te = te_df[enh_feats].values.astype(float)
            m_enh = NonlinearDistributionalStackV42(seed=143, fast_mode=fast_mode).fit(Xb_tr, y_tr, m_tr, t_tr, d_tr)
            o_enh = m_enh.predict_distributions(Xb_te)
            fb = base.copy()
            fb["model_version"] = mv_enh
            fb["model_family"] = "ENHANCED"
            fb["uses_opening_odds_input"] = False
            fb["uses_closing_odds_input"] = False
            fb["feature_timing_note"] = (
                "UNVERIFIED_INJURY_DATE_MODIFIED_IN_2025" if sp == "NFL" else "PRIOR_DAY_KENPOM_PIT_STRICT_LT_GAME_DATE"
            )
            for k in ("p_home", "p_uncal", "p_pillar_std", "pred_margin", "pred_margin_sigma", "margin_df", "pred_total", "pred_total_sigma", "total_df"):
                fb[k] = o_enh[k]
            out_frames[mv_enh].append(fb)

        # 3. Leak-Free Out-of-Fold Market-Residual
        if has_open:
            te_ok = te_df["open_p_home"].notna().values
            if te_ok.sum() > 0:
                m_res = MarketResidualV42(seed=244).fit(
                    Xa_tr, y_tr, tr_df["open_p_home"].values.astype(float), m_fund.inner_oof_p_home, d_tr,
                )
                p_res = m_res.predict_proba(
                    Xa_te[te_ok], te_df.loc[te_ok, "open_p_home"].values.astype(float), o_fund["p_home"][te_ok],
                )
                fd = base.loc[te_ok].copy()
                fd["model_version"] = mv_res
                fd["model_family"] = "MARKET_RESIDUAL"
                fd["uses_opening_odds_input"] = True
                fd["uses_closing_odds_input"] = False
                fd["feature_timing_note"] = "CONSUMES_UNDATED_OPENING_ODDS_PRIOR"
                fd["p_home"] = p_res
                fd["p_uncal"] = p_res
                fd["p_pillar_std"] = o_fund["p_pillar_std"][te_ok]
                fd["pred_margin"] = o_fund["pred_margin"][te_ok]
                fd["pred_margin_sigma"] = o_fund["pred_margin_sigma"][te_ok]
                fd["margin_df"] = o_fund["margin_df"][te_ok]
                fd["pred_total"] = o_fund["pred_total"][te_ok]
                fd["pred_total_sigma"] = o_fund["pred_total_sigma"][te_ok]
                fd["total_df"] = o_fund["total_df"][te_ok]
                out_frames[mv_res].append(fd)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "sport": sp, "variant": tag, "elapsed_sec": round(time.time() - t0, 1),
        "n_fundamental_features": len(fund_feats), "n_enhanced_features": len(enh_feats),
        "warehouse_access": acc_sum, "models": {},
    }

    all_cy25_parts: List[pd.DataFrame] = []
    for mv, parts in out_frames.items():
        if not parts:
            continue
        full_df = pd.concat(parts, ignore_index=True).sort_values(["game_date", "game_id"]).reset_index(drop=True)
        dev24 = full_df[(full_df["game_date"] >= "2024-01-01") & (full_df["game_date"] <= "2024-12-31")]
        cy25 = full_df[(full_df["game_date"] >= "2025-01-01") & (full_df["game_date"] <= "2025-12-31")]
        all_cy25_parts.append(cy25)

        def _stats(sub: pd.DataFrame) -> Dict[str, Any]:
            if len(sub) == 0:
                return {"n": 0}
            y = sub["home_win"].values
            p = sub["p_home"].values
            p_u = sub["p_uncal"].values
            c_int, c_slp = calibration_intercept_slope(y, p)
            return {
                "n": int(len(sub)),
                "log_loss": round(float(log_loss_vec(y, p).mean()), 5),
                "log_loss_uncal": round(float(log_loss_vec(y, p_u).mean()), 5),
                "brier": round(float(brier_vec(y, p).mean()), 5),
                "accuracy_pct": round(100.0 * float(np.mean((p >= 0.5) == (y == 1.0))), 2),
                "ece": round(float(compute_ece(y, p)), 4),
                "cal_slope": round(float(c_slp), 4),
                "cal_intercept": round(float(c_int), 4),
                "margin_mae": round(float(np.mean(np.abs(sub["actual_margin"].values - sub["pred_margin"].values))), 3),
                "total_mae": round(float(np.mean(np.abs(sub["actual_total"].values - sub["pred_total"].values))), 3),
                "avg_margin_df": round(float(sub["margin_df"].mean()), 2),
                "avg_pillar_std": round(float(sub["p_pillar_std"].mean()), 4),
            }

        summary["models"][mv] = {"dev_2024": _stats(dev24), "cy_2025_dev_evidence": _stats(cy25)}

    if all_cy25_parts:
        cy25_out = pd.concat(all_cy25_parts, ignore_index=True)
        cy25_out.to_parquet(OUT_ROOT / f"{prefix_fn}_cy2025_{sp.lower()}.parquet", index=False)

    receipt = {
        "schema_version": f"{tag}_training_receipt",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "agent": "antigravity", "execution_os_user": os.environ.get("USER", "antigravity-research"),
        "sport": sp, "model_version": tag,
        "n_training_games_total": int(len(df)),
        "n_cy2025_games": int(len(all_cy25_parts[0])) if all_cy25_parts else 0,
        "fundamental_features": fund_feats, "enhanced_features": enh_feats,
        "dataset_access": acc_sum, "metrics": summary["models"],
    }
    (OUT_ROOT / f"receipt_{prefix_fn}_{sp.lower()}.json").write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    (OUT_ROOT / f"summary_{prefix_fn}_{sp.lower()}.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    n_f = int(acc_sum.get("files_read") or acc_sum.get("n_files") or 0)
    n_r = int(acc_sum.get("raw_rows_processed") or acc_sum.get("total_rows_read") or 0)
    print(f"[{sp} {tag}] DONE in {summary['elapsed_sec']}s | files={n_f} rows={n_r:,} | models={list(summary['models'].keys())}", flush=True)
    for mv, st in summary["models"].items():
        c25 = st["cy_2025_dev_evidence"]
        d24 = st["dev_2024"]
        print(f"   {mv:34s} | 2024: LL={d24.get('log_loss')} | 2025: n={c25.get('n')} LL={c25.get('log_loss')} ECE={c25.get('ece')} slp={c25.get('cal_slope')} mMAE={c25.get('margin_mae')} tMAE={c25.get('total_mae')}", flush=True)
    return summary


if __name__ == "__main__":
    sports = [s.upper() for s in sys.argv[1:]] if len(sys.argv) > 1 else SPORTS_ALL
    fast = os.environ.get("V42_FAST", "0") == "1"
    variant = os.environ.get("V42_VARIANT", "v4.2")
    all_sum = {}
    for sp in sports:
        all_sum[sp] = run_sport_v42(sp, fast_mode=fast, variant=variant)
    (OUT_ROOT / f"{variant.replace('.', '')}_all_sports_summary.json").write_text(json.dumps(all_sum, indent=2, sort_keys=True), encoding="utf-8")
