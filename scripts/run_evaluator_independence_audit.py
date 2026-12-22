"""Centralized Evaluator Script: Cross-Provider Independence Audit & Model Comparison Matrix (DEC-020).

MUST be executed strictly by Evaluator (`root`), reading sealed OOF predictions from:
  1. Antigravity V4 (`antigravity-research` workspace: predictions/<sport>_<family>_oof.csv)
  2. Legacy Incumbent (`prod_antigravity`: quant-v2-independent-audit/predictions/<sport>_prod_antigravity.csv)
  3. Codex V4 (`openai-independent-v4/out/<SPORT>-gate.csv`)
  4. Claude Code V3 (`claude-independent-v3/submission/predictions/nhl_nhl_fundamental_v3.0.csv`)
  5. Live DEC-011 Official Graded Plays (`issued_plays.jsonl`) for live play overlap & Jaccard audit!

Produces:
  - `/opt/quant-v2-independent-audit/cross_provider_independence_v4.json`
  - `/opt/quant-v2-independent-audit/model_comparison_matrix_v4.csv`
"""

from __future__ import annotations

import json
import pathlib
from itertools import combinations
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v4.engine import brier_vec, compute_ece, log_loss_vec
from betting_analyst.independence_audit import (
    compute_pairwise_independence,
    evaluate_chronological_oof_ensemble,
    norm_team,
)

AG_V4_DIR = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4")
LEGACY_PRED_DIR = pathlib.Path("/opt/quant-v2-independent-audit/quant-v2-independent-audit/predictions")
CODEX_V4_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-independent-v4/out")
CLAUDE_SUB_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/claude-independent-v3/submission/predictions")
PLAYS_PATH = pathlib.Path("/opt/betting-analyst-quant/data/paper_tracking/issued_plays.jsonl")
OUT_JSON = pathlib.Path("/opt/quant-v2-independent-audit/cross_provider_independence_v4.json")
OUT_CSV = pathlib.Path("/opt/quant-v2-independent-audit/model_comparison_matrix_v4.csv")


def _prep_keys(df: pd.DataFrame, *, p_col: str, rename_p: str, keep_mkt: bool = False) -> pd.DataFrame:
    d = df.copy()
    d["gdate"] = d["game_date"].astype(str).str.slice(0, 10)
    d["h_norm"] = d["home_team"].map(norm_team)
    d["a_norm"] = d["away_team"].map(norm_team)
    cols = ["gdate", "h_norm", "a_norm", p_col]
    if "home_win" in d.columns:
        cols.append("home_win")
    elif "y" in d.columns:
        d["home_win"] = d["y"].astype(float)
        cols.append("home_win")
    if keep_mkt:
        for mc in ("open_p_home", "close_p_home"):
            if mc in d.columns:
                cols.append(mc)
    d = d[cols].rename(columns={p_col: rename_p}).dropna(subset=[rename_p])
    return d.drop_duplicates(subset=["gdate", "h_norm", "a_norm"], keep="last")


def audit_live_play_independence() -> Dict[str, Any]:
    """Measure cross-provider play overlap, Jaccard similarity & directional disagreement on LIVE DEC-011 plays."""
    if not PLAYS_PATH.exists():
        return {"status": "NO_LIVE_PLAYS"}
    rows = [json.loads(l) for l in PLAYS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Build per-provider selected (event_slug, market_type, line, side) sets
    by_prov: Dict[str, Dict[tuple, str]] = {}
    for r in rows:
        prov = str(r.get("provider") or "unknown").lower()
        key = (str(r.get("sport")), str(r.get("event_slug") or r.get("game_id")), str(r.get("market_type")), str(r.get("line")))
        side = str(r.get("selection") or r.get("side") or "")
        by_prov.setdefault(prov, {})[key] = side

    provs = sorted(by_prov.keys())
    pairs = {}
    for a, b in combinations(provs, 2):
        ka, kb = set(by_prov[a].keys()), set(by_prov[b].keys())
        inter = ka & kb
        same = sum(1 for k in inter if by_prov[a][k] == by_prov[b][k])
        opp = sum(1 for k in inter if by_prov[a][k] != by_prov[b][k])
        union = len(ka | kb)
        pairs[f"{a}_vs_{b}"] = {
            f"{a}_unique_markets": len(ka),
            f"{b}_unique_markets": len(kb),
            "same_side_overlap": same,
            "opposite_side_disagreement": opp,
            "jaccard_same_side": round(same / max(1, union), 4),
        }
    return {"total_live_plays": len(rows), "providers": provs, "pairwise_live_overlap": pairs}


def main() -> int:
    report: Dict[str, Any] = {
        "evaluated_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sports": {},
        "live_dec011_play_independence": audit_live_play_independence(),
    }
    comp_rows: List[Dict[str, Any]] = []

    for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
        sp_l = sp.lower()
        sp_out: Dict[str, Any] = {"families": {}}

        # Load Antigravity V4 families
        ag_fams: Dict[str, pd.DataFrame] = {}
        for fam in ("ag_v4_baseline_glm", "ag_v4_fundamental", "ag_v4_enhanced", "ag_v4_market_informed", "ag_v4_market_residual"):
            p = AG_V4_DIR / "predictions" / f"{sp_l}_{fam}_oof.csv"
            if p.exists():
                ag_fams[fam] = pd.read_csv(p)
                y = ag_fams[fam]["home_win"].values.astype(float)
                ph = ag_fams[fam]["p_home"].values.astype(float)
                comp_rows.append({
                    "sport": sp, "provider": "antigravity_v4", "model_version": f"{fam}_v4.0",
                    "family": fam.replace("ag_v4_", "").upper(), "n_games": int(len(ag_fams[fam])),
                    "log_loss": round(float(log_loss_vec(y, ph).mean()), 5),
                    "brier": round(float(brier_vec(y, ph).mean()), 5),
                    "ece": round(compute_ece(y, ph), 5),
                    "margin_mae": round(float(np.mean(np.abs(ag_fams[fam]["actual_margin"].values - ag_fams[fam]["pred_margin"].values))), 3),
                    "total_mae": round(float(np.mean(np.abs(ag_fams[fam]["actual_total"].values - ag_fams[fam]["pred_total"].values))), 3),
                })

        # Load Legacy prod_antigravity
        leg_p = LEGACY_PRED_DIR / f"{sp_l}_prod_antigravity.csv"
        leg_df = pd.read_csv(leg_p) if leg_p.exists() else None
        if leg_df is not None:
            y = leg_df["home_win"].values.astype(float)
            ph = leg_df["p_home"].values.astype(float)
            comp_rows.append({
                "sport": sp, "provider": "prod_antigravity_legacy", "model_version": str(leg_df["model_version"].iloc[0]),
                "family": "LEGACY_INCUMBENT", "n_games": int(len(leg_df)),
                "log_loss": round(float(log_loss_vec(y, ph).mean()), 5),
                "brier": round(float(brier_vec(y, ph).mean()), 5),
                "ece": round(compute_ece(y, ph), 5),
                "margin_mae": round(float(np.mean(np.abs(leg_df["actual_margin"].values - leg_df["pred_margin"].values))), 3) if "pred_margin" in leg_df.columns else None,
                "total_mae": round(float(np.mean(np.abs(leg_df["actual_total"].values - leg_df["pred_total"].values))), 3) if "pred_total" in leg_df.columns else None,
            })

        # Load Codex V4 gate CSV
        cx_p = CODEX_V4_DIR / f"{sp}-gate.csv"
        cx_df = pd.read_csv(cx_p) if cx_p.exists() else None
        if cx_df is not None and "full" in cx_df.columns:
            y = cx_df["y"].values.astype(float)
            comp_rows.append({
                "sport": sp, "provider": "codex", "model_version": f"codex_{sp_l}_full_v4",
                "family": "FUNDAMENTAL", "n_games": int(len(cx_df)),
                "log_loss": round(float(log_loss_vec(y, cx_df["full"].values).mean()), 5),
                "brier": round(float(brier_vec(y, cx_df["full"].values).mean()), 5),
                "ece": round(compute_ece(y, cx_df["full"].values), 5),
                "margin_mae": None, "total_mae": None,
            })
            if "online" in cx_df.columns and cx_df["online"].notna().sum() > 50:
                ok = cx_df["online"].notna().values
                comp_rows.append({
                    "sport": sp, "provider": "codex", "model_version": f"codex_{sp_l}_online_v4",
                    "family": "MARKET_INFORMED", "n_games": int(ok.sum()),
                    "log_loss": round(float(log_loss_vec(y[ok], cx_df.loc[ok, "online"].values).mean()), 5),
                    "brier": round(float(brier_vec(y[ok], cx_df.loc[ok, "online"].values).mean()), 5),
                    "ece": round(compute_ece(y[ok], cx_df.loc[ok, "online"].values), 5),
                    "margin_mae": None, "total_mae": None,
                })

        # Load Claude V3 submission (NHL)
        cl_df = None
        if sp == "NHL":
            cl_p = CLAUDE_SUB_DIR / "nhl_nhl_fundamental_v3.0.csv"
            if cl_p.exists():
                cl_df = pd.read_csv(cl_p)
                y = cl_df["home_win"].values.astype(float)
                ph = cl_df["p_home"].values.astype(float)
                comp_rows.append({
                    "sport": "NHL", "provider": "claude_code", "model_version": "nhl_fundamental_v3.0",
                    "family": "FUNDAMENTAL", "n_games": int(len(cl_df)),
                    "log_loss": round(float(log_loss_vec(y, ph).mean()), 5),
                    "brier": round(float(brier_vec(y, ph).mean()), 5),
                    "ece": round(compute_ece(y, ph), 5),
                    "margin_mae": round(float(np.mean(np.abs(cl_df["actual_margin"].values - cl_df["pred_margin"].values))), 3),
                    "total_mae": round(float(np.mean(np.abs(cl_df["actual_total"].values - cl_df["pred_total"].values))), 3),
                })

        # ---- FAMILY 1: FUNDAMENTAL CROSS-PROVIDER INDEPENDENCE ----
        if "ag_v4_fundamental" in ag_fams:
            base_m = _prep_keys(ag_fams["ag_v4_fundamental"], p_col="p_home", rename_p="p_ag_v4", keep_mkt=True)
            base_m = base_m.rename(columns={"gdate": "game_date"})
            models_present = ["p_ag_v4"]
            merged = base_m.copy()

            if leg_df is not None:
                l_k = _prep_keys(leg_df, p_col="p_home", rename_p="p_legacy_ag", keep_mkt=True).rename(columns={"gdate": "game_date"})
                # Backfill market odds if missing in ag_v4
                merged = merged.merge(l_k.drop(columns=["home_win"], errors="ignore"), on=["game_date", "h_norm", "a_norm"], how="inner", suffixes=("", "_leg"))
                for mc in ("open_p_home", "close_p_home"):
                    if f"{mc}_leg" in merged.columns:
                        merged[mc] = merged[mc].fillna(merged[f"{mc}_leg"]) if mc in merged.columns else merged[f"{mc}_leg"]
                        merged = merged.drop(columns=[f"{mc}_leg"])
                models_present.append("p_legacy_ag")

            if cx_df is not None and "full" in cx_df.columns:
                c_k = _prep_keys(cx_df, p_col="full", rename_p="p_codex_full", keep_mkt=True).rename(columns={"gdate": "game_date"})
                m_cx = merged.merge(c_k.drop(columns=["home_win"], errors="ignore"), on=["game_date", "h_norm", "a_norm"], how="inner", suffixes=("", "_cx"))
                if len(m_cx) >= 50:
                    merged = m_cx
                    for mc in ("open_p_home", "close_p_home"):
                        if f"{mc}_cx" in merged.columns:
                            merged[mc] = merged[mc].fillna(merged[f"{mc}_cx"]) if mc in merged.columns else merged[f"{mc}_cx"]
                            merged = merged.drop(columns=[f"{mc}_cx"])
                    models_present.append("p_codex_full")

            if cl_df is not None:
                cl_k = _prep_keys(cl_df, p_col="p_home", rename_p="p_claude_v3", keep_mkt=False).rename(columns={"gdate": "game_date"})
                m_cl = merged.merge(cl_k.drop(columns=["home_win"], errors="ignore"), on=["game_date", "h_norm", "a_norm"], how="inner")
                if len(m_cl) >= 50:
                    merged = m_cl
                    models_present.append("p_claude_v3")

            mkt_col = "open_p_home" if ("open_p_home" in merged.columns and merged["open_p_home"].notna().sum() >= 30) else ("close_p_home" if ("close_p_home" in merged.columns and merged["close_p_home"].notna().sum() >= 30) else None)
            pairs_f = {}
            for a, b in combinations(models_present, 2):
                pairs_f[f"{a}_vs_{b}"] = compute_pairwise_independence(merged, a, b, mkt_col=mkt_col)
            ens_f = evaluate_chronological_oof_ensemble(merged, models_present, mkt_col=mkt_col)
            sp_out["families"]["FUNDAMENTAL"] = {
                "n_matched_common": int(len(merged)),
                "models_compared": models_present,
                "market_benchmark_col": mkt_col,
                "pairwise": pairs_f,
                "oof_ensemble_and_lomo": ens_f,
            }

        # ---- FAMILY 2: MARKET-INFORMED CROSS-PROVIDER INDEPENDENCE ----
        if "ag_v4_market_informed" in ag_fams and cx_df is not None and "online" in cx_df.columns:
            mi_ag = _prep_keys(ag_fams["ag_v4_market_informed"], p_col="p_home", rename_p="p_ag_v4_mkt", keep_mkt=True).rename(columns={"gdate": "game_date"})
            mi_cx = _prep_keys(cx_df, p_col="online", rename_p="p_codex_mkt", keep_mkt=False).rename(columns={"gdate": "game_date"})
            m_mi = mi_ag.merge(mi_cx.drop(columns=["home_win"], errors="ignore"), on=["game_date", "h_norm", "a_norm"], how="inner")
            if len(m_mi) >= 50:
                sp_out["families"]["MARKET_INFORMED"] = {
                    "n_matched_common": int(len(m_mi)),
                    "models_compared": ["p_ag_v4_mkt", "p_codex_mkt"],
                    "pairwise": {"p_ag_v4_mkt_vs_p_codex_mkt": compute_pairwise_independence(m_mi, "p_ag_v4_mkt", "p_codex_mkt", mkt_col="open_p_home")},
                    "oof_ensemble_and_lomo": evaluate_chronological_oof_ensemble(m_mi, ["p_ag_v4_mkt", "p_codex_mkt"], mkt_col="open_p_home"),
                }

        report["sports"][sp] = sp_out
        print(f"[{sp}] Independence audit done: {list(sp_out['families'].keys())}", flush=True)

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(comp_rows).to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_JSON} and {OUT_CSV} ({len(comp_rows)} model rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
