"""Apples-to-Apples 3-Provider NCAAB DuckDB Holdout Benchmark & Log-Odds Ensemble Blender.

Evaluates independent models from all 3 providers on the EXACT SAME frozen chronological
holdout (`2026-02-28+`, `N ~ 2,793` games) and CBBD Closing Market slice (`N ~ 591`):
  1. Gemini  — `gemini_ncaab_kenpom_method_v2` (DuckDB exact possessions + CBBD rosters + Dual Ridge)
  2. Claude  — Claude's independent `challenger_v1.json` (`ConfigurableEnsemble`, walk-forward)
  3. OpenAI  — OpenAI's independent `challenger_v1.json` (`ConfigurableEnsemble`, walk-forward)
  4. 3-Provider Equal-Weight Log-Odds Blend (`research/ensemble/blender.py`, 1/3 each)
  5. 3-Provider Weighted Log-Odds Blend (50% Gemini / 25% Claude / 25% OpenAI)
  6. Benchmarks: Simple Elo + CBBD Closing Market (no-vig consensus) via `evaluate_model_predictions`

Strictly offline & read-only. Zero trading calls, zero API spend, zero look-ahead bias.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from betting_analyst.model_lab import ConfigurableEnsemble, derive_sport_features, load_model_config
from betting_analyst.ncaab_data import build_team_matcher, resolve_ncaab_team
from research.ensemble.blender import blend_provider_predictions
from research.evaluation.framework import (
    create_frozen_holdout_split,
    evaluate_model_predictions,
)
from research.evaluation.metrics import paired_block_bootstrap_ci
from research.gemini.models.ncaab_kenpom_method_v2 import (
    build_kenpom_v2_features,
    gemini_kenpom_v2_fit_predict,
)
from research.shared.db import DEFAULT_LAKE_ROOT, ResearchDatabase
from research.shared.schema import canonical_hash


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fit_dev_predict_holdout_config(
    prod_df: pd.DataFrame,
    cfg_path: Path,
    holdout_cutoff_date: str,
) -> pd.DataFrame:
    """Strictly apples-to-apples frozen holdout: train ONLY on `game_date < holdout_cutoff_date`, predict holdout."""
    cfg = load_model_config(cfg_path)
    df = derive_sport_features(prod_df.sort_values(["game_date", "game_id"]).reset_index(drop=True), "NCAAB")
    train_slice = df[df["game_date"].astype(str) < str(holdout_cutoff_date)].copy()
    test_slice = df[df["game_date"].astype(str) >= str(holdout_cutoff_date)].copy()
    if train_slice.empty or test_slice.empty:
        return pd.DataFrame()
    ens = ConfigurableEnsemble(cfg, random_state=42).fit(train_slice)
    pr = ens.predict_frame(test_slice)
    return pd.DataFrame(
        {
            "game_date": test_slice["game_date"].astype(str).to_numpy(),
            "home_team": test_slice["home_team"].astype(str).to_numpy(),
            "away_team": test_slice["away_team"].astype(str).to_numpy(),
            "raw_prob": np.clip(pr["prob_ensemble"].to_numpy(dtype=float), 0.005, 0.995),
            "calibrated_prob": np.clip(pr["prob_ensemble"].to_numpy(dtype=float), 0.005, 0.995),
            "pred_margin_home": pr["pred_margin_home"].to_numpy(dtype=float),
            "pred_total": pr["pred_total"].to_numpy(dtype=float),
        }
    )


def run_3model_benchmark(
    *,
    lake_root: str | Path = DEFAULT_LAKE_ROOT,
    prod_csv: str | Path = Path("/opt/betting-analyst-quant/data/cache/ncaab_games.csv"),
    claude_cfg: str | Path = Path("/opt/quant-lab-v2/workspaces/claude/research/providers/claude/ncaab/challenger_v1.json"),
    openai_cfg: str | Path = Path("/opt/quant-lab-v2/workspaces/openai/research/providers/openai/ncaab/challenger_v1.json"),
    prod_v9_cfg: str | Path = Path("configs/models/ncaab_v9.json"),
    output_json: str | Path | None = None,
    n_bootstrap: int = 500,
) -> dict[str, Any]:
    db = ResearchDatabase(lake_root, read_only=True)
    print("[1/4] Building point-in-time DuckDB NCAAB v2 features...", flush=True)
    feats_v2 = build_kenpom_v2_features(db, horizon_hours=6.0)
    final_v2 = feats_v2[feats_v2["is_final"] & feats_v2["outcome_home_win"].notna()].copy()

    split = create_frozen_holdout_split(final_v2, sport="NCAAB", holdout_fraction=0.20)
    dev_ids = set(split.dev_game_ids)
    ho_ids = set(split.holdout_game_ids)
    dev_v2 = final_v2[final_v2["game_id"].isin(dev_ids)].copy()
    ho_v2 = final_v2[final_v2["game_id"].isin(ho_ids)].copy()
    holdout_start_date = str(pd.to_datetime(ho_v2["event_ts"], utc=True).min().strftime("%Y-%m-%d"))

    # 1. Gemini v2 trained strictly on dev_v2, predicting ho_v2
    print(f"[2/4] Fitting Gemini v2 on dev ({len(dev_v2)}) -> frozen holdout ({len(ho_v2)}, >= {holdout_start_date})...", flush=True)
    gem_ho = gemini_kenpom_v2_fit_predict(dev_v2, ho_v2)

    # 2. Align production CSV games to DuckDB holdout game_ids via `(game_date, canonical_home, canonical_away)`
    prod_df = pd.read_csv(prod_csv)
    prod_teams = sorted(set(prod_df["home_team"].astype(str)).union(set(prod_df["away_team"].astype(str))))
    matcher = build_team_matcher(prod_teams)

    ho_meta = ho_v2[["game_id", "game_date", "home_team_name", "away_team_name", "features_available_at_ts"]].copy()
    ho_meta["h_canon"] = ho_meta["home_team_name"].astype(str).map(lambda x: resolve_ncaab_team(x, matcher, allow_prefix=False) or x)
    ho_meta["a_canon"] = ho_meta["away_team_name"].astype(str).map(lambda x: resolve_ncaab_team(x, matcher, allow_prefix=False) or x)
    ho_meta["g_day"] = ho_meta["game_date"].astype(str).str.slice(0, 10)
    key_to_gid = {
        (str(r["g_day"]), str(r["h_canon"]), str(r["a_canon"])): str(r["game_id"])
        for r in ho_meta.to_dict(orient="records")
    }

    def _align_prod_preds(raw_preds: pd.DataFrame) -> pd.DataFrame:
        if raw_preds.empty:
            return pd.DataFrame()
        gids = [
            key_to_gid.get((str(r["game_date"])[:10], str(r["home_team"]), str(r["away_team"])))
            for r in raw_preds.to_dict(orient="records")
        ]
        sub = raw_preds.copy()
        sub["game_id"] = gids
        sub = sub.dropna(subset=["game_id"]).drop_duplicates(subset=["game_id"]).copy()
        sub["market_type"] = "ML"
        sub["side"] = "HOME"
        sub["horizon_bucket"] = "T-6h"
        sub = sub.merge(ho_meta[["game_id", "features_available_at_ts"]], on="game_id", how="left")
        return sub

    print("[3/4] Fitting Claude R1, OpenAI R1 & promoted Antigravity ncaab_v9 strictly on dev (< holdout)...", flush=True)
    claude_ho = _align_prod_preds(_fit_dev_predict_holdout_config(prod_df, Path(claude_cfg), holdout_start_date))
    openai_ho = _align_prod_preds(_fit_dev_predict_holdout_config(prod_df, Path(openai_cfg), holdout_start_date))
    prod_v9_ho = _align_prod_preds(_fit_dev_predict_holdout_config(prod_df, Path(prod_v9_cfg), holdout_start_date))

    gem_for_blend = gem_ho[["game_id", "raw_prob", "calibrated_prob", "pred_margin_home", "pred_total"]].copy()
    gem_for_blend["market_type"] = "ML"
    gem_for_blend["side"] = "HOME"
    gem_for_blend["horizon_bucket"] = "T-6h"
    gem_for_blend = gem_for_blend.merge(ho_meta[["game_id", "features_available_at_ts"]], on="game_id", how="left")

    # Exact common holdout intersection across all models!
    common_gids = set(gem_for_blend["game_id"]) & set(claude_ho["game_id"]) & set(openai_ho["game_id"]) & set(prod_v9_ho["game_id"])
    common_feats = ho_v2[ho_v2["game_id"].isin(common_gids)].sort_values(["event_ts", "game_id"]).reset_index(drop=True)

    gem_c = gem_for_blend[gem_for_blend["game_id"].isin(common_gids)].copy()
    cla_c = claude_ho[claude_ho["game_id"].isin(common_gids)].copy()
    oai_c = openai_ho[openai_ho["game_id"].isin(common_gids)].copy()
    v9_c = prod_v9_ho[prod_v9_ho["game_id"].isin(common_gids)].copy()

    # 3-Provider Log-Odds Blends via research/ensemble/blender.py
    blend_eq = blend_provider_predictions(
        {"gemini": gem_c, "claude": cla_c, "openai": oai_c},
        weights={"gemini": 1.0, "claude": 1.0, "openai": 1.0},
        method="log_odds",
        min_providers=3,
    )
    blend_w = blend_provider_predictions(
        {"gemini": gem_c, "claude": cla_c, "openai": oai_c},
        weights={"gemini": 0.50, "claude": 0.25, "openai": 0.25},
        method="log_odds",
        min_providers=3,
    )

    print(f"[4/4] Evaluating all models on {len(common_feats)} exact common holdout games ({n_bootstrap} block-bootstrap)...", flush=True)
    models_map = {
        "gemini_v2": ("gemini", "Gemini v2 (DuckDB KenPom+CBBD)", gem_c),
        "antigravity_ncaab_v9": ("gemini", "Antigravity Prod ncaab_v9", v9_c),
        "claude_r1": ("claude", "Claude R1 (82-feat)", cla_c),
        "openai_r1": ("openai", "OpenAI R1 (72-feat)", oai_c),
        "mesh_equal_logodds": ("ensemble", "3-Model Equal Mesh (1/3 Log-Odds)", blend_eq),
        "mesh_50_25_25_logodds": ("ensemble", "3-Model Weighted Mesh (50/25/25)", blend_w),
    }

    leaderboard: list[dict[str, Any]] = []
    aligned_probs: dict[str, np.ndarray] = {}
    y_ref = common_feats["outcome_home_win"].to_numpy(dtype=float)
    d_ref = common_feats["game_date"].astype(str).to_numpy()

    for key, (prov, label, pdf) in models_map.items():
        cfg_h = canonical_hash({"model_key": key, "split": split.manifest_hash}, length=16)
        rep = evaluate_model_predictions(
            db,
            sport="NCAAB",
            experiment_id=f"3model_bench_{key}",
            provider=prov,
            model_version=key,
            config_hash=cfg_h,
            predictions_df=pdf,
            features_df=common_feats,
            production_preds_df=gem_c if key != "gemini_v2" else None,
            horizon_bucket="T-6h",
            split_name="frozen_holdout_common",
            is_holdout=True,
            n_bootstrap=n_bootstrap,
            persist_to_db=False,
        )
        cm = rep["candidate"]
        bms = rep["benchmarks"]
        elo_bm = bms.get("simple_elo") or {}
        close_bm = bms.get("closing_market_retrospective") or {}
        close_summary = close_bm.get("summary") or {}
        close_pb = close_bm.get("paired_bootstrap_vs_candidate") or {}
        close_dll = close_pb.get("delta_log_loss") or {}
        elo_dll = (elo_bm.get("paired_bootstrap_vs_candidate") or {}).get("delta_log_loss") or {}

        # Align exact vector on common_feats ordering for cross-provider paired CIs
        m_p = common_feats[["game_id"]].merge(pdf[["game_id", "calibrated_prob"]], on="game_id", how="left")
        aligned_probs[key] = m_p["calibrated_prob"].to_numpy(dtype=float)

        leaderboard.append(
            {
                "model_key": key,
                "label": label,
                "n_games": int(cm["n_obs"]),
                "log_loss": round(float(cm["log_loss"]), 5),
                "brier": round(float(cm["brier_score"]), 5),
                "ece": round(float(cm["ece"]), 5),
                "accuracy": round(float(cm.get("accuracy", 0.0)), 4),
                "margin_mae": round(float(cm["margin_mae"]), 3) if cm.get("margin_mae") is not None else None,
                "total_mae": round(float(cm["total_mae"]), 3) if cm.get("total_mae") is not None else None,
                "vs_elo_delta_ll": round(float(elo_dll.get("point", 0.0)), 5) if elo_dll else None,
                "vs_elo_p_better": round(float(elo_dll.get("p_model_better", 0.0)), 4) if elo_dll else None,
                "vs_cbbd_close": {
                    "coverage": str(close_bm.get("coverage", "0/0")),
                    "n": int(str(close_bm.get("coverage", "0")).split("/")[0]),
                    "close_ll": round(float(close_summary.get("log_loss", 0.0)), 5) if close_summary else None,
                    "delta_ll": round(float(close_dll.get("point", 0.0)), 5) if close_dll else None,
                    "ci_95": [round(float(close_dll.get("ci_lo", 0.0)), 5), round(float(close_dll.get("ci_hi", 0.0)), 5)] if close_dll else None,
                    "p_better": round(float(close_dll.get("p_model_better", 0.0)), 4) if close_dll else None,
                }
                if close_summary
                else None,
            }
        )

    leaderboard.sort(key=lambda x: x["log_loss"])

    paired_equal_mesh_vs: dict[str, Any] = {}
    for pk in ("gemini_v2", "antigravity_ncaab_v9", "claude_r1", "openai_r1"):
        ci = paired_block_bootstrap_ci(
            y_ref,
            aligned_probs["mesh_equal_logodds"],
            aligned_probs[pk],
            d_ref,
            n_resamples=n_bootstrap,
        )
        dll = ci.get("delta_log_loss") or {}
        dbr = ci.get("delta_brier") or {}
        paired_equal_mesh_vs[pk] = {
            "delta_ll": round(float(dll.get("point", 0.0)), 5),
            "ci_95": [round(float(dll.get("ci_lo", 0.0)), 5), round(float(dll.get("ci_hi", 0.0)), 5)],
            "p_mesh_better": round(float(dll.get("p_model_better", 0.0)), 4),
            "delta_brier": round(float(dbr.get("point", 0.0)), 5),
        }

    report = {
        "generated_utc": _utc_now(),
        "holdout_split": split.to_dict(),
        "holdout_start_date": holdout_start_date,
        "common_holdout_games": int(len(common_feats)),
        "leaderboard": leaderboard,
        "paired_equal_mesh_vs_providers": paired_equal_mesh_vs,
    }
    if output_json is not None:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Run 3-provider NCAAB DuckDB holdout benchmark + log-odds blend")
    p.add_argument("--lake-root", default=str(DEFAULT_LAKE_ROOT))
    p.add_argument("--prod-csv", default="/opt/betting-analyst-quant/data/cache/ncaab_games.csv")
    p.add_argument("--claude-cfg", default="/opt/quant-lab-v2/workspaces/claude/research/providers/claude/ncaab/challenger_v1.json")
    p.add_argument("--openai-cfg", default="/opt/quant-lab-v2/workspaces/openai/research/providers/openai/ncaab/challenger_v1.json")
    p.add_argument("--output-json", default=None)
    p.add_argument("--bootstrap", type=int, default=500)
    args = p.parse_args()
    rep = run_3model_benchmark(
        lake_root=args.lake_root,
        prod_csv=args.prod_csv,
        claude_cfg=args.claude_cfg,
        openai_cfg=args.openai_cfg,
        output_json=args.output_json,
        n_bootstrap=args.bootstrap,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
