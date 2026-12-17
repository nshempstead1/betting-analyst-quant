"""Phase 5 — Eight-Axis Systematic Bias Report Generator.

Generates separate calibration, proper-scoring, margin/total bias, CLV, and ROI diagnostics across:
  1. Home and away
  2. Favorites and underdogs
  3. Overs and unders
  4. Neutral sites
  5. Conference games
  6. Spread ranges
  7. Probability ranges
  8. Time before game (horizon bucket)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from research.evaluation.metrics import summarize_predictions


def _bucket_spread(abs_spread: float | None) -> str:
    if abs_spread is None or (isinstance(abs_spread, float) and np.isnan(abs_spread)):
        return "unknown_spread"
    v = abs(float(abs_spread))
    if v <= 3.5:
        return "0.0_to_3.5"
    if v <= 7.5:
        return "4.0_to_7.5"
    if v <= 14.5:
        return "8.0_to_14.5"
    return "15.0_plus"


def _bucket_prob(prob: float | None) -> str:
    if prob is None or (isinstance(prob, float) and np.isnan(prob)):
        return "unknown_prob"
    v = float(prob)
    if v < 0.25:
        return "lt_0.25"
    if v < 0.40:
        return "0.25_to_0.40"
    if v < 0.60:
        return "0.40_to_0.60"
    if v < 0.75:
        return "0.60_to_0.75"
    return "gte_0.75"


def _slice_summary(df: pd.DataFrame, group_col: str, *, prob_col: str = "calibrated_prob") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if df.empty or group_col not in df.columns:
        return out
    for grp, sub in df.groupby(group_col, dropna=False):
        key = "missing" if (grp is None or (isinstance(grp, float) and np.isnan(grp))) else str(grp)
        s = summarize_predictions(sub, prob_col=prob_col)
        # Keep compact per-slice metrics (omit verbose 10-bin reliability table per sub-slice)
        s.pop("calibration_bins", None)
        out[key] = s
    return out


def generate_bias_reports(
    scored_df: pd.DataFrame,
    *,
    prob_col: str = "calibrated_prob",
) -> dict[str, dict[str, Any]]:
    """Build all 8 required bias reports from an evaluated prediction DataFrame."""
    if scored_df is None or scored_df.empty:
        return {
            k: {}
            for k in (
                "home_and_away",
                "favorites_and_underdogs",
                "overs_and_unders",
                "neutral_sites",
                "conference_games",
                "spread_ranges",
                "probability_ranges",
                "time_before_game",
            )
        }

    work = scored_df.copy()

    # 1. Home and Away (for side-based rows: ML/SPREAD)
    if "side" in work.columns:
        side_u = work["side"].astype(str).str.upper()
        work["_home_away"] = np.where(
            side_u.isin(["HOME", "AWAY"]),
            side_u,
            np.where(work.get("market_type", pd.Series("", index=work.index)).astype(str).str.upper() == "TOTAL", "TOTAL_NA", "HOME"),
        )
    else:
        work["_home_away"] = "HOME"

    # 2. Favorites and Underdogs (by contemporaneous market prob if present, else model prob)
    ref_p = (
        pd.to_numeric(work["contemp_market_prob"], errors="coerce")
        if "contemp_market_prob" in work.columns
        else pd.Series(np.nan, index=work.index)
    )
    fallback_p = pd.to_numeric(work[prob_col], errors="coerce")
    eff_p = ref_p.fillna(fallback_p)
    work["_fav_dog"] = np.where(eff_p >= 0.5, "FAVORITE", "UNDERDOG")

    # 3. Overs and Unders (for TOTAL rows; non-totals marked N/A)
    if "market_type" in work.columns and "side" in work.columns:
        mt_u = work["market_type"].astype(str).str.upper()
        sd_u = work["side"].astype(str).str.upper()
        work["_over_under"] = np.where(
            mt_u == "TOTAL",
            np.where(sd_u.isin(["OVER", "YES"]), "OVER", "UNDER"),
            "NON_TOTAL",
        )
    else:
        work["_over_under"] = "NON_TOTAL"

    # 4. Neutral sites
    if "neutral_site" in work.columns:
        work["_neutral"] = np.where(work["neutral_site"].fillna(False).astype(bool), "NEUTRAL_SITE", "HOME_COURT")
    else:
        work["_neutral"] = "UNKNOWN"

    # 5. Conference games
    if "is_conference_game" in work.columns:
        work["_conf"] = work["is_conference_game"].map({True: "CONFERENCE", False: "NON_CONFERENCE"}).fillna("UNKNOWN")
    else:
        work["_conf"] = "UNKNOWN"

    # 6. Spread ranges (using explicit line if SPREAD, else abs(pred_margin_home))
    if "abs_spread" in work.columns:
        sp_vals = pd.to_numeric(work["abs_spread"], errors="coerce")
    elif "line" in work.columns and "market_type" in work.columns:
        is_sp = work["market_type"].astype(str).str.upper() == "SPREAD"
        sp_vals = pd.to_numeric(work["line"], errors="coerce").abs().where(is_sp)
        if "pred_margin_home" in work.columns:
            sp_vals = sp_vals.fillna(pd.to_numeric(work["pred_margin_home"], errors="coerce").abs())
    elif "pred_margin_home" in work.columns:
        sp_vals = pd.to_numeric(work["pred_margin_home"], errors="coerce").abs()
    else:
        sp_vals = pd.Series(np.nan, index=work.index)
    work["_spread_bucket"] = [_bucket_spread(v) for v in sp_vals]

    # 7. Probability ranges
    work["_prob_bucket"] = [_bucket_prob(v) for v in pd.to_numeric(work[prob_col], errors="coerce")]

    # 8. Time before game (horizon_bucket)
    if "horizon_bucket" in work.columns:
        work["_horizon"] = work["horizon_bucket"].fillna("unknown").astype(str)
    else:
        work["_horizon"] = "unknown"

    return {
        "home_and_away": _slice_summary(work[work["_home_away"].isin(["HOME", "AWAY"])], "_home_away", prob_col=prob_col),
        "favorites_and_underdogs": _slice_summary(work, "_fav_dog", prob_col=prob_col),
        "overs_and_unders": _slice_summary(work[work["_over_under"].isin(["OVER", "UNDER"])], "_over_under", prob_col=prob_col),
        "neutral_sites": _slice_summary(work, "_neutral", prob_col=prob_col),
        "conference_games": _slice_summary(work, "_conf", prob_col=prob_col),
        "spread_ranges": _slice_summary(work, "_spread_bucket", prob_col=prob_col),
        "probability_ranges": _slice_summary(work, "_prob_bucket", prob_col=prob_col),
        "time_before_game": _slice_summary(work, "_horizon", prob_col=prob_col),
    }
