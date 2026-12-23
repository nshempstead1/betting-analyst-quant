"""Antigravity V4.1 — Strictly Chronological 5-Sport Walk-Forward Training & Head-to-Head A/B vs V4.0.

Executes STRICTLY as unprivileged OS-isolated `antigravity-research` (refuses `root`).
Compares V4.1 (`NonlinearDistributionalStackV41` + `MarketResidualV41` + Causal Sparse Ridge Efficiency +
Player-Box Continuity/Impact + Fixed Official KenPom PIT CSV + NHL Own-xG Ridge + NFL Position Injuries)
head-to-head against frozen V4.0 on IDENTICAL chronological OOS games and matched opening/closing markets.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import pathlib
import pickle
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v4.engine import (
    MarketResidualV41,
    NonlinearDistributionalStackV41,
    block_bootstrap_paired_ci,
    brier_vec,
    calibration_intercept_slope,
    compute_ece,
    log_loss_vec,
)
from betting_analyst.antigravity_v4.feature_builders_v41 import build_v41_dataset
from betting_analyst.utilization_receipts import (
    DatasetAccessTracker,
    ModelUtilizationReceipt,
    sha256_file,
    utc_now_iso,
)

DEFAULT_WORKSPACE = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4")


def _run_sport_v41(sport: str, *, workspace: pathlib.Path, fast_mode: bool = False) -> Dict[str, Any]:
    sp = sport.upper()
    sp_l = sp.lower()
    t0 = time.time()
    print(f"\n==================== [{sp}] ANTIGRAVITY V4.1 BUILD & WALK-FORWARD ====================", flush=True)

    tracker = DatasetAccessTracker(
        allowed_data_classes=("RAW_EVENT", "RAW_BOX_STATS", "ROSTER_AVAILABILITY", "SCHEDULE_VENUE", "EXTERNAL_RATING_PIT")
    )
    bundle = build_v41_dataset(sp, tracker)
    df = bundle["df"].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    fund_feats = list(bundle["fundamental_features"])
    enh_feats = list(bundle["enhanced_features"])
    eval_seasons = list(bundle["eval_seasons"])
    has_enh = set(enh_feats) != set(fund_feats)
    has_open = "open_p_home" in df.columns and df["open_p_home"].notna().sum() >= 100

    print(
        f"  [{sp}] Dataset built: N={len(df):,}, fund_feats={len(fund_feats)}, enh_feats={len(enh_feats)}, "
        f"eval_seasons={eval_seasons}, kp_avail={int(df['kp_pit_avail'].sum()) if 'kp_pit_avail' in df.columns else 0}",
        flush=True,
    )

    oof_fund: List[pd.DataFrame] = []
    oof_enh: List[pd.DataFrame] = []
    oof_res: List[pd.DataFrame] = []

    for s in sorted(set(int(x) for x in eval_seasons)):
        s_dates = sorted(df.loc[df["season"] == s, "game_date"].unique())
        if len(s_dates) < 4:
            continue
        mid_d = s_dates[len(s_dates) // 2]
        halves = [
            (df["season"] < s, (df["season"] == s) & (df["game_date"] < mid_d)),
            ((df["season"] < s) | ((df["season"] == s) & (df["game_date"] < mid_d)), (df["season"] == s) & (df["game_date"] >= mid_d)),
        ]
        for tr_m, te_m in halves:
            te_df = df.loc[te_m]
            if len(te_df) < 10:
                continue
            te_min_d = str(te_df["game_date"].min())
            tr_df = df.loc[tr_m & (df["game_date"].astype(str) < te_min_d)]
            if len(tr_df) < 120:
                continue
            assert str(tr_df["game_date"].max()) < str(te_df["game_date"].min()), "CHRONOLOGICAL LEAKAGE VIOLATION"

            # 1. Fundamental V4.1
            m_f = NonlinearDistributionalStackV41(seed=42, fast_mode=fast_mode)
            m_f.fit(
                tr_df[fund_feats].values,
                tr_df["home_win"].values,
                tr_df["actual_margin"].values,
                tr_df["actual_total"].values,
                tr_df["game_date"].tolist(),
            )
            pf = m_f.predict_distributions(te_df[fund_feats].values)
            base_cols = ["game_id", "season", "game_date", "home_team", "away_team", "home_win", "actual_margin", "actual_total"]
            for oc in ("open_p_home", "close_p_home", "open_spread_home", "close_spread_home", "open_total", "close_total"):
                if oc in te_df.columns:
                    base_cols.append(oc)
            out_f = te_df[base_cols].copy()
            out_f["p_home"] = pf["p_home"]
            out_f["pred_margin"] = pf["pred_margin"]
            out_f["pred_margin_sigma"] = pf["pred_margin_sigma"]
            out_f["pred_total"] = pf["pred_total"]
            out_f["pred_total_sigma"] = pf["pred_total_sigma"]
            oof_fund.append(out_f)

            # 2. Enhanced V4.1 (NCAAB + KenPom PIT CSV, NFL + position-weighted injuries)
            if has_enh:
                m_e = NonlinearDistributionalStackV41(seed=53, fast_mode=fast_mode)
                m_e.fit(
                    tr_df[enh_feats].values,
                    tr_df["home_win"].values,
                    tr_df["actual_margin"].values,
                    tr_df["actual_total"].values,
                    tr_df["game_date"].tolist(),
                )
                pe = m_e.predict_distributions(te_df[enh_feats].values)
                out_e = te_df[base_cols].copy()
                out_e["p_home"] = pe["p_home"]
                out_e["pred_margin"] = pe["pred_margin"]
                out_e["pred_margin_sigma"] = pe["pred_margin_sigma"]
                out_e["pred_total"] = pe["pred_total"]
                out_e["pred_total_sigma"] = pe["pred_total_sigma"]
                oof_enh.append(out_e)

            # 3. Market Residual V4.1 (strictly on open_p_home, NEVER close!)
            if has_open:
                tr_om = tr_df["open_p_home"].notna().values
                te_om = te_df["open_p_home"].notna().values
                if tr_om.sum() >= 120 and te_om.sum() >= 5:
                    tr_o = tr_df.loc[tr_om]
                    te_o = te_df.loc[te_om]
                    # Compute in-fold fundamental predictions cleanly for residual shrinkage
                    pf_tr = m_f.predict_distributions(tr_o[fund_feats].values)["p_home"]
                    pf_te = pf["p_home"][te_om]
                    mr = MarketResidualV41(seed=67)
                    mr.fit(
                        tr_o[fund_feats].values,
                        tr_o["home_win"].values,
                        tr_o["open_p_home"].values,
                        pf_tr,
                        tr_o["game_date"].tolist(),
                    )
                    pr = mr.predict_proba(te_o[fund_feats].values, te_o["open_p_home"].values, pf_te)
                    out_r = te_o[base_cols].copy()
                    out_r["p_home"] = pr
                    out_r["pred_margin"] = pf["pred_margin"][te_om]
                    out_r["pred_margin_sigma"] = pf["pred_margin_sigma"][te_om]
                    out_r["pred_total"] = pf["pred_total"][te_om]
                    out_r["pred_total_sigma"] = pf["pred_total_sigma"][te_om]
                    oof_res.append(out_r)

    # Save OOF predictions + run strict head-to-head A/B vs V4.0 & Markets
    pred_dir = workspace / "predictions"
    art_dir = workspace / "artifacts"
    rec_dir = workspace / "receipts"
    pred_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)
    rec_dir.mkdir(parents=True, exist_ok=True)

    summary_acc = tracker.summary()
    families_out: Dict[str, Any] = {}

    def _eval_and_save(fam_key: str, v40_fam: str, fam_cls: str, dfs: List[pd.DataFrame], feats_used: List[str], model_obj: Any) -> None:
        if not dfs:
            return
        odf = pd.concat(dfs, ignore_index=True)
        oof_p = pred_dir / f"{sp_l}_{fam_key}_oof.csv"
        odf.to_csv(oof_p, index=False)

        y = odf["home_win"].values.astype(float)
        p = odf["p_home"].values.astype(float)
        ll_v = log_loss_vec(y, p)
        br_v = brier_vec(y, p)
        m_mae = float(np.mean(np.abs(odf["pred_margin"].values - odf["actual_margin"].values)))
        t_mae = float(np.mean(np.abs(odf["pred_total"].values - odf["actual_total"].values)))
        ece = compute_ece(y, p)
        icpt, slp = calibration_intercept_slope(y, p)

        rec_metrics: Dict[str, Any] = {
            "n_games": int(len(odf)),
            "log_loss": round(float(ll_v.mean()), 5),
            "brier": round(float(br_v.mean()), 5),
            "ece": round(float(ece), 4),
            "cal_intercept": round(float(icpt), 4),
            "cal_slope": round(float(slp), 4),
            "margin_mae": round(m_mae, 4),
            "total_mae": round(t_mae, 4),
        }

        # Exact matched head-to-head vs V4.0 OOF CSV!
        v40_p = pred_dir / f"{sp_l}_{v40_fam}_oof.csv"
        if v40_p.exists():
            v40_df = pd.read_csv(v40_p)
            v40_df["game_id"] = v40_df["game_id"].astype(str)
            odf_m = odf.copy()
            odf_m["game_id"] = odf_m["game_id"].astype(str)
            mg = odf_m.merge(
                v40_df[["game_id", "p_home", "pred_margin", "pred_total"]],
                on="game_id",
                suffixes=("_v41", "_v40"),
            )
            if len(mg) >= 50:
                ym = mg["home_win"].values.astype(float)
                ll41 = log_loss_vec(ym, mg["p_home_v41"].values)
                ll40 = log_loss_vec(ym, mg["p_home_v40"].values)
                br41 = brier_vec(ym, mg["p_home_v41"].values)
                br40 = brier_vec(ym, mg["p_home_v40"].values)
                ci = block_bootstrap_paired_ci(ll41, ll40, mg["game_date"].tolist(), n_boot=500, seed=42)
                mm41 = float(np.mean(np.abs(mg["pred_margin_v41"] - mg["actual_margin"])))
                mm40 = float(np.mean(np.abs(mg["pred_margin_v40"] - mg["actual_margin"])))
                tm41 = float(np.mean(np.abs(mg["pred_total_v41"] - mg["actual_total"])))
                tm40 = float(np.mean(np.abs(mg["pred_total_v40"] - mg["actual_total"])))
                rec_metrics["vs_v40_matched"] = {
                    "n_matched": int(len(mg)),
                    "v41_ll": round(float(ll41.mean()), 5),
                    "v40_ll": round(float(ll40.mean()), 5),
                    "delta_ll": round(float((ll41 - ll40).mean()), 5),
                    "delta_ll_ci95": [round(ci["ci_lo"], 5), round(ci["ci_hi"], 5)],
                    "p_value": round(ci["p_value"], 5),
                    "delta_brier": round(float((br41 - br40).mean()), 5),
                    "v41_margin_mae": round(mm41, 4),
                    "v40_margin_mae": round(mm40, 4),
                    "delta_margin_mae": round(mm41 - mm40, 4),
                    "v41_total_mae": round(tm41, 4),
                    "v40_total_mae": round(tm40, 4),
                    "delta_total_mae": round(tm41 - tm40, 4),
                    "beats_v40_ll": bool((ll41 - ll40).mean() < 0),
                    "beats_v40_margin_mae": bool(mm41 < mm40),
                }

        # Matched vs Open & Close markets
        for mcol, lbl in (("open_p_home", "vs_open_market"), ("close_p_home", "vs_close_market")):
            if mcol in odf.columns:
                mm = odf[mcol].notna().values
                if mm.sum() >= 50:
                    ym = y[mm]
                    ll_m = log_loss_vec(ym, p[mm])
                    ll_bk = log_loss_vec(ym, odf.loc[mm, mcol].values.astype(float))
                    rec_metrics[lbl] = {
                        "n_matched": int(mm.sum()),
                        "model_ll": round(float(ll_m.mean()), 5),
                        "market_ll": round(float(ll_bk.mean()), 5),
                        "delta_ll": round(float((ll_m - ll_bk).mean()), 5),
                    }

        # Save frozen full-history artifact + programmatic receipt
        art_p = art_dir / f"{sp_l}_{fam_key}.pkl"
        with art_p.open("wb") as fh:
            pickle.dump({"features": feats_used, "model": model_obj, "sport": sp, "version": f"{fam_key}_v4.1"}, fh)
        art_sha = sha256_file(art_p)

        acc_events = summary_acc["access_log"]
        if fam_cls == "FUNDAMENTAL":
            acc_events = [
                ev for ev in acc_events
                if str(ev.get("data_class", "")) not in ("MARKET_PRICE_PREGAME", "VENDOR_DERIVED", "VENDOR_DERIVED_UNVERIFIED_PIT", "SETTLEMENT_OUTCOME")
            ]

        rec = ModelUtilizationReceipt(
            model_owner="antigravity",
            sport=sp,
            model_version=f"{fam_key}_v4.1",
            model_architecture=(
                "Antigravity V4.1 5-Pillar Distributional Stack (LGBM + XGB + SplineGAM + L2Logit + RidgeCV/LGBM/XGB Margin-Total + Causal Sparse Ridge)"
                if "residual" not in fam_key
                else "Antigravity V4.1 Inner-CV Shrunk Market-Residual Booster (init=logit(open))"
            ),
            model_family=fam_cls,
            lifecycle_stage="HISTORICALLY_TESTED",
            dataset_release_ids=summary_acc["release_ids"],
            files_consumed_count=summary_acc["files_consumed_count"],
            sources_consumed=summary_acc["sources_consumed"],
            historical_seasons_consumed=summary_acc["seasons_consumed"],
            raw_rows_processed=summary_acc["raw_rows_processed"],
            unique_historical_games_processed=int(len(df)),
            training_examples_generated=int(len(df)),
            oos_games_evaluated=int(len(odf)),
            features_generated=feats_used,
            features_passed_to_training=feats_used,
            model_artifact_path=str(art_p),
            model_artifact_sha256=art_sha,
            code_commit="antigravity_v4_1_isolated",
            last_successful_training_utc=utc_now_iso(),
            execution_os_user=getpass.getuser(),
            test_results=dict(rec_metrics),
            access_log_sample=acc_events[:10],
        )
        rec.save(rec_dir / f"{sp_l}_{fam_key}_receipt.json")
        rec_metrics["artifact_sha256"] = art_sha[:16]
        families_out[fam_key] = rec_metrics

        vs = rec_metrics.get("vs_v40_matched") or {}
        print(
            f"  [{sp}] {fam_key:24s} | N={rec_metrics['n_games']:5d} | LL={rec_metrics['log_loss']:.5f} "
            f"(dV40={vs.get('delta_ll')}) | Brier={rec_metrics['brier']:.5f} | "
            f"MargMAE={rec_metrics['margin_mae']:.3f} (dV40={vs.get('delta_margin_mae')}) | "
            f"TotMAE={rec_metrics['total_mae']:.3f} (dV40={vs.get('delta_total_mae')})",
            flush=True,
        )

    # Fit final frozen full-history models on 100% of completed raw-warehouse history
    full_f = NonlinearDistributionalStackV41(seed=42, fast_mode=fast_mode).fit(
        df[fund_feats].values, df["home_win"].values, df["actual_margin"].values, df["actual_total"].values, df["game_date"].tolist()
    )
    _eval_and_save("ag_v4_1_fundamental", "ag_v4_fundamental", "FUNDAMENTAL", oof_fund, fund_feats, full_f)

    if has_enh:
        full_e = NonlinearDistributionalStackV41(seed=53, fast_mode=fast_mode).fit(
            df[enh_feats].values, df["home_win"].values, df["actual_margin"].values, df["actual_total"].values, df["game_date"].tolist()
        )
        _eval_and_save("ag_v4_1_enhanced", "ag_v4_enhanced", "ENHANCED", oof_enh, enh_feats, full_e)

    if has_open and oof_res:
        om = df["open_p_home"].notna().values
        dfo = df.loc[om]
        pf_all = full_f.predict_distributions(dfo[fund_feats].values)["p_home"]
        full_r = MarketResidualV41(seed=67).fit(
            dfo[fund_feats].values, dfo["home_win"].values, dfo["open_p_home"].values, pf_all, dfo["game_date"].tolist()
        )
        _eval_and_save("ag_v4_1_market_residual", "ag_v4_market_residual", "MARKET_RESIDUAL", oof_res, fund_feats, full_r)

    return {
        "sport": sp,
        "elapsed_sec": round(time.time() - t0, 2),
        "raw_warehouse_release": summary_acc["release_ids"].get("raw_warehouse"),
        "raw_rows_processed": summary_acc["raw_rows_processed"],
        "n_total_games": int(len(df)),
        "families": families_out,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Antigravity V4.1 5-Sport Walk-Forward A/B Suite")
    parser.add_argument("--sports", nargs="+", default=["NCAAB", "NHL", "NBA", "NFL", "NCAAF"])
    parser.add_argument("--workspace", type=pathlib.Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args(argv)

    if os.geteuid() == 0:
        raise PermissionError("Refusing to run Antigravity V4.1 training as root! Run as `antigravity-research`.")

    res: Dict[str, Any] = {
        "run_utc": utc_now_iso(),
        "os_user": getpass.getuser(),
        "sports": {},
    }
    exp_dir = args.workspace / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    for sp in args.sports:
        sp_res = _run_sport_v41(sp, workspace=args.workspace, fast_mode=args.fast)
        res["sports"][sp.upper()] = sp_res
        (exp_dir / f"v41_ab_{sp.lower()}.json").write_text(json.dumps(sp_res, indent=2, sort_keys=True), encoding="utf-8")

    print("\nDONE:", list(res["sports"].keys()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
