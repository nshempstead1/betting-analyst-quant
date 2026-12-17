"""Phase 6 — Multi-Provider Ensemble Blender (Equal-Weight & Log-Odds Pooling).

Combines independent model predictions from `claude`, `gemini`, and `openai` stored
in the shared `model_predictions` table on identical `(game_id, market_type, side, horizon_bucket)`
keys, preserving strict point-in-time `features_available_at_ts = max(member available_at_ts)`.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def _logit(p: float) -> float:
    c = min(max(float(p), 1e-5), 1.0 - 1e-5)
    return math.log(c / (1.0 - c))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def blend_provider_predictions(
    provider_dfs: Mapping[str, pd.DataFrame],
    *,
    weights: Mapping[str, float] | None = None,
    method: str = "log_odds",
    min_providers: int = 2,
) -> pd.DataFrame:
    """Blend independent provider predictions (`calibrated_prob`, `pred_margin_home`, `pred_total`).

    `method`:
      - `"log_odds"` (default): weighted average in log-odds space (proper scoring optimal pooling)
      - `"linear"`: equal/weighted probability average
    """
    if not provider_dfs:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for prov, df in provider_dfs.items():
        if df is None or df.empty:
            continue
        sub = df.copy()
        sub["_prov"] = prov.lower()
        frames.append(sub)
    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    key_cols = ["game_id", "market_type", "side", "horizon_bucket"]
    for kc in key_cols:
        if kc not in combined.columns:
            combined[kc] = "ML" if kc == "market_type" else ("HOME" if kc == "side" else "T-6h")

    out_rows = []
    for keys, grp in combined.groupby(key_cols, sort=False):
        grp = grp.drop_duplicates(subset=["_prov"])
        if len(grp) < min_providers:
            continue
        provs = grp["_prov"].tolist()
        raw_w = [float(weights.get(p, 1.0)) if weights else 1.0 for p in provs]
        w_sum = sum(raw_w)
        norm_w = [w / w_sum for w in raw_w]
        probs = grp["calibrated_prob"].astype(float).tolist()

        if method == "log_odds":
            blended_p = _sigmoid(sum(w * _logit(p) for w, p in zip(norm_w, probs)))
        else:
            blended_p = sum(w * p for w, p in zip(norm_w, probs))

        m_vals = pd.to_numeric(grp.get("pred_margin_home", pd.Series(dtype=float)), errors="coerce")
        t_vals = pd.to_numeric(grp.get("pred_total", pd.Series(dtype=float)), errors="coerce")
        pred_m = float(np.average(m_vals.dropna(), weights=[w for w, v in zip(norm_w, m_vals) if pd.notna(v)])) if m_vals.notna().any() else None
        pred_t = float(np.average(t_vals.dropna(), weights=[w for w, v in zip(norm_w, t_vals) if pd.notna(v)])) if t_vals.notna().any() else None

        feat_ts = pd.to_datetime(grp["features_available_at_ts"], utc=True).max() if "features_available_at_ts" in grp.columns else None
        out_rows.append(
            {
                "game_id": keys[0],
                "market_type": keys[1],
                "side": keys[2],
                "horizon_bucket": keys[3],
                "n_providers": len(provs),
                "providers": ",".join(sorted(provs)),
                "raw_prob": round(float(blended_p), 6),
                "calibrated_prob": round(float(blended_p), 6),
                "pred_margin_home": round(pred_m, 3) if pred_m is not None else None,
                "pred_total": round(pred_t, 3) if pred_t is not None else None,
                "uncertainty_std": round(float(np.std(probs)), 5),
                "features_available_at_ts": feat_ts,
            }
        )
    return pd.DataFrame(out_rows)
