"""Antigravity 2025 Controlled Feature Ablation Runner (DEC-024 — OS-Isolated `antigravity-research`).

Executes strictly as unprivileged `antigravity-research` (refuses `root`).
Evaluates controlled chronological out-of-fold variants on Calendar Year 2025 (`2025-01-01..2025-12-31`)
trained strictly on `game_date < fold_start_date` with frozen V4.1 hyperparameters:
- `ag_v4_1_no_causal_ridge` (all 5 sports: removes all `ridge_*` causal sparse Ridge columns)
- `ag_v4_1_no_player_box` (NBA & NCAAB: removes all `pbox_*` 12-season player-box columns)

Together with already-generated strictly-OOS `ag_v4_baseline_glm`, `ag_v4_fundamental`, `ag_v4_enhanced`,
`ag_v4_1_fundamental`, and `ag_v4_1_enhanced` (NCAAB KenPom PIT & NFL position-weighted injuries),
this completes the full Requirement-7 controlled ablation matrix for Calendar Year 2025.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import pathlib
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from betting_analyst.antigravity_v4.engine import NonlinearDistributionalStackV41
from betting_analyst.antigravity_v4.feature_builders_v41 import build_v41_dataset
from betting_analyst.utilization_receipts import DatasetAccessTracker, utc_now_iso

DEFAULT_WORKSPACE = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4")
CY_START = "2025-01-01"
CY_END = "2025-12-31"


def _run_ablation_variant(
    sport: str,
    df: pd.DataFrame,
    feats: List[str],
    variant_name: str,
    out_dir: pathlib.Path,
) -> Dict[str, Any]:
    sp_l = sport.lower()
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    gdates = df["game_date"].astype(str)
    mask_25 = (gdates >= CY_START) & (gdates <= CY_END)
    if mask_25.sum() == 0:
        return {"variant": variant_name, "n_games": 0}

    # Strict chronological quarterly walk-forward blocks across Calendar Year 2025
    # Training cutoff is ALWAYS strictly < block_start_date (zero leakage!)
    blocks = [
        ("2025-01-01", "2025-03-31"),
        ("2025-04-01", "2025-06-30"),
        ("2025-07-01", "2025-09-30"),
        ("2025-10-01", "2025-12-31"),
    ]
    oof_parts: List[pd.DataFrame] = []
    for b_start, b_end in blocks:
        te_m = (gdates >= b_start) & (gdates <= b_end)
        if te_m.sum() == 0:
            continue
        tr_m = gdates < b_start
        if tr_m.sum() < 200:
            continue
        tr_df = df.loc[tr_m]
        te_df = df.loc[te_m]
        assert str(tr_df["game_date"].max()) < str(te_df["game_date"].min()), "Chronological split violation!"

        mdl = NonlinearDistributionalStackV41(seed=42, fast_mode=True).fit(
            tr_df[feats].values,
            tr_df["home_win"].values,
            tr_df["actual_margin"].values,
            tr_df["actual_total"].values,
            tr_df["game_date"].astype(str).tolist(),
        )
        dist = mdl.predict_distributions(te_df[feats].values)
        part = pd.DataFrame({
            "game_id": te_df["game_id"].astype(str).values,
            "game_date": te_df["game_date"].astype(str).values,
            "season": te_df["season"].values,
            "home_team": te_df["home_team"].values,
            "away_team": te_df["away_team"].values,
            "train_cutoff_date": str(tr_df["game_date"].max()),
            "home_win": te_df["home_win"].values,
            "actual_margin": te_df["actual_margin"].values,
            "actual_total": te_df["actual_total"].values,
            "p_home": dist["p_home"],
            "pred_margin": dist["pred_margin"],
            "pred_margin_sigma": dist["pred_margin_sigma"],
            "pred_total": dist["pred_total"],
            "pred_total_sigma": dist["pred_total_sigma"],
        })
        oof_parts.append(part)

    if not oof_parts:
        return {"variant": variant_name, "n_games": 0}
    odf = pd.concat(oof_parts, ignore_index=True)
    out_p = out_dir / f"{sp_l}_{variant_name}_cy2025_oof.csv"
    odf.to_csv(out_p, index=False)
    y = odf["home_win"].values.astype(float)
    p = np.clip(odf["p_home"].values.astype(float), 1e-6, 1.0 - 1e-6)
    ll = float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean())
    m_mae = float(np.mean(np.abs(odf["pred_margin"].values - odf["actual_margin"].values)))
    t_mae = float(np.mean(np.abs(odf["pred_total"].values - odf["actual_total"].values)))
    print(f"  [{sport}] {variant_name:28s} | N_cy25={len(odf):5d} | feats={len(feats):2d} | LL={ll:.5f} | MargMAE={m_mae:.3f} | TotMAE={t_mae:.3f}", flush=True)
    return {
        "variant": variant_name,
        "n_games": int(len(odf)),
        "n_features": int(len(feats)),
        "log_loss": round(ll, 5),
        "margin_mae": round(m_mae, 4),
        "total_mae": round(t_mae, 4),
        "oof_csv": str(out_p),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Antigravity 2025 controlled ablation suite")
    parser.add_argument("--sports", nargs="+", default=["NFL", "NBA", "NHL", "NCAAB", "NCAAF"])
    parser.add_argument("--workspace", type=pathlib.Path, default=DEFAULT_WORKSPACE)
    args = parser.parse_args(argv)

    if os.geteuid() == 0:
        raise PermissionError("Refusing to run Antigravity 2025 ablations as root! Run as `antigravity-research`.")

    out_dir = args.workspace / "predictions" / "ablations_2025"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"run_utc": utc_now_iso(), "os_user": getpass.getuser(), "sports": {}}

    for sp in args.sports:
        t0 = time.time()
        sp_u = sp.upper()
        tracker = DatasetAccessTracker(
            allowed_data_classes=("RAW_EVENT", "RAW_BOX_STATS", "ROSTER_AVAILABILITY", "SCHEDULE_VENUE", "EXTERNAL_RATING_PIT")
        )
        bundle = build_v41_dataset(sp_u, tracker)
        df = bundle["df"]
        fund_feats = list(bundle["fundamental_features"])
        sp_out: Dict[str, Any] = {}

        # Ablation 1: Remove Causal Sparse Ridge (`ridge_*`)
        no_ridge_feats = [f for f in fund_feats if not f.startswith("ridge_")]
        sp_out["ag_v4_1_no_causal_ridge"] = _run_ablation_variant(sp_u, df, no_ridge_feats, "ag_v4_1_no_causal_ridge", out_dir)

        # Ablation 2: Remove 12-Season Player-Box (`pbox_*`) on NBA & NCAAB
        if sp_u in ("NBA", "NCAAB"):
            no_pbox_feats = [f for f in fund_feats if "pbox_" not in f]
            sp_out["ag_v4_1_no_player_box"] = _run_ablation_variant(sp_u, df, no_pbox_feats, "ag_v4_1_no_player_box", out_dir)

        sp_out["elapsed_sec"] = round(time.time() - t0, 2)
        summary["sports"][sp_u] = sp_out
        (args.workspace / "experiments" / f"ablation_2025_{sp_u.lower()}.json").write_text(
            json.dumps(sp_out, indent=2, sort_keys=True), encoding="utf-8"
        )

    print("ABLATIONS_DONE:", list(summary["sports"].keys()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
