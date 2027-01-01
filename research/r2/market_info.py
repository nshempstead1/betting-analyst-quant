"""Does the model know anything the closing line does not? Where does it lose to the market? (offline)

Inputs are the evaluator's own out-of-sample predictions joined to closing lines (local data, benchmarking only).
Everything that is *chosen* (blend weight, scale factor) is chosen on the FIRST half of the OOS period by date and
scored on the SECOND half, with paired bootstrap intervals, so a positive result cannot come from selection.

1. blend_test      logit(p) = a*logit(model) + (1-a)*logit(close).   a=0 -> closing line only, a=1 -> model only.
                   Held-out LL(best a) - LL(close): negative means the model adds information beyond the market.
2. scale_test      margin/total: y - close = k*(model - close).     Held-out MAE improvement of close + k*(model-close).
3. segment_gaps    per-game LL(model) - LL(close) by pregame segment (favourite strength, season stage, rest,
                   injury-impact proxy, line size, neutral site): where the gap to the market is concentrated.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

A_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _boot(d: np.ndarray, n_boot: int = 4000, seed: int = 3) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    b = d[idx].mean(axis=1)
    return {"mean": round(float(d.mean()), 5), "ci95": [round(float(np.percentile(b, 2.5)), 5), round(float(np.percentile(b, 97.5)), 5)],
            "p_neg": round(float((b < 0).mean()), 3)}


def _halves(n: int) -> tuple[slice, slice]:
    return slice(0, n // 2), slice(n // 2, n)


def blend_test(oos: pd.DataFrame) -> dict[str, Any]:
    d = oos[oos["market_fair_prob_home"].notna()].sort_values(["game_date", "game_id"]).reset_index(drop=True)
    y = (d["home_win"].to_numpy()).astype(float)
    lm, lc = _logit(d["prob_final_hybrid"].to_numpy(dtype=float)), _logit(d["market_fair_prob_home"].to_numpy(dtype=float))
    first, second = _halves(len(d))
    ll_a = {a: _ll(1 / (1 + np.exp(-(a * lm + (1 - a) * lc))), y) for a in A_GRID}
    sel = {a: float(ll_a[a][first].mean()) for a in A_GRID}
    a_star = min(sel, key=sel.get)
    diff = (ll_a[a_star] - ll_a[0.0])[second]
    model_vs_close = (ll_a[1.0] - ll_a[0.0])[second]
    return {
        "n": int(len(d)), "n_first": int(first.stop), "n_second": int(len(d) - first.stop),
        "a_selected_first_half": float(a_star), "first_half_ll_close_only": round(sel[0.0], 5), "first_half_ll_model_only": round(sel[1.0], 5),
        "first_half_ll_best_blend": round(sel[a_star], 5),
        "heldout_ll_close_only": round(float(ll_a[0.0][second].mean()), 5),
        "heldout_ll_model_only": round(float(ll_a[1.0][second].mean()), 5),
        "heldout_ll_blend": round(float(ll_a[a_star][second].mean()), 5),
        "heldout_blend_minus_close": _boot(diff), "heldout_model_minus_close": _boot(model_vs_close),
    }


def _scale(y: np.ndarray, close: np.ndarray, model: np.ndarray) -> dict[str, Any]:
    first, second = _halves(len(y))
    x = (model - close)[first]
    r = (y - close)[first]
    k = float(np.dot(x, r) / max(1e-9, np.dot(x, x)))
    adj = close + k * (model - close)
    d = (np.abs(y - adj) - np.abs(y - close))[second]  # negative = model information helps
    return {"k_first_half": round(k, 4), "heldout_mae_close": round(float(np.abs(y - close)[second].mean()), 3),
            "heldout_mae_adjusted": round(float(np.abs(y - adj)[second].mean()), 3),
            "heldout_mae_model_only": round(float(np.abs(y - model)[second].mean()), 3), "heldout_adjusted_minus_close": _boot(d)}


def scale_test(oos: pd.DataFrame) -> dict[str, Any]:
    d = oos.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    out: dict[str, Any] = {}
    if d["market_spread_home"].notna().sum() > 200:
        v = d[d["market_spread_home"].notna()]
        out["margin"] = {"n": int(len(v)), **_scale(v["margin_home"].to_numpy(float), (-v["market_spread_home"]).to_numpy(float), v["pred_margin_home"].to_numpy(float))}
    if d["market_total"].notna().sum() > 200:
        v = d[d["market_total"].notna()]
        out["total"] = {"n": int(len(v)), **_scale(v["total_points"].to_numpy(float), v["market_total"].to_numpy(float), v["pred_total"].to_numpy(float))}
    return out


def _terciles(s: pd.Series, labels: tuple[str, str, str]) -> pd.Series:
    try:
        return pd.qcut(s, 3, labels=list(labels), duplicates="drop").astype(object)
    except ValueError:
        return pd.Series(np.nan, index=s.index, dtype=object)


def segment_gaps(oos: pd.DataFrame, min_n: int = 150) -> list[dict[str, Any]]:
    d = oos[oos["market_fair_prob_home"].notna()].reset_index(drop=True).copy()
    y = d["home_win"].to_numpy(float)
    d["gap"] = _ll(d["prob_final_hybrid"].to_numpy(float), y) - _ll(d["market_fair_prob_home"].to_numpy(float), y)  # >0: model worse than the close
    seg: dict[str, pd.Series] = {}
    fav = (d["market_fair_prob_home"] - 0.5).abs()
    seg["favourite strength"] = _terciles(fav, ("toss-up", "moderate", "strong favourite"))
    seg["home side"] = np.where(d["market_fair_prob_home"] >= 0.5, "home favoured", "home underdog")
    if {"home_prior_games", "away_prior_games"}.issubset(d.columns):
        g = np.minimum(d["home_prior_games"], d["away_prior_games"])
        q1, q2 = g.quantile([1 / 3, 2 / 3])
        # NOTE: prior-game counts accumulate over every season in the dataset, so this is history length, not within-season progress.
        seg["history length (min prior games in dataset)"] = np.where(g <= q1, f"short (<={q1:.0f})", np.where(g <= q2, f"medium (<={q2:.0f})", f"long (>{q2:.0f})"))
    if {"home_is_b2b", "away_is_b2b"}.issubset(d.columns):
        seg["back-to-back"] = np.where((d["home_is_b2b"] + d["away_is_b2b"]) > 0, "either team on a back-to-back", "neither")
    if {"home_rot_missed_pts_pre", "away_rot_missed_pts_pre"}.issubset(d.columns):
        seg["missing-player impact (rotation proxy)"] = _terciles(d["home_rot_missed_pts_pre"] + d["away_rot_missed_pts_pre"], ("low", "medium", "high"))
    if "market_total" in d.columns:
        seg["total line"] = _terciles(d["market_total"], ("low total", "mid total", "high total"))
    if "neutral_site" in d.columns and d["neutral_site"].nunique() > 1:
        seg["neutral site"] = np.where(d["neutral_site"] == 1, "neutral", "home venue")
    rows: list[dict[str, Any]] = []
    for name, s in seg.items():
        s = pd.Series(s, index=d.index)
        for lab in sorted(s.dropna().unique(), key=str):
            m = (s == lab).to_numpy()
            if m.sum() < min_n:
                continue
            b = _boot(d.loc[m, "gap"].to_numpy(float), n_boot=2000)
            rows.append({"segment": name, "bucket": str(lab), "n": int(m.sum()), "mean_gap_ll": b["mean"], "ci95": b["ci95"],
                         "significant": bool(b["ci95"][0] > 0 or b["ci95"][1] < 0)})
    return rows


def full_report(oos: pd.DataFrame) -> dict[str, Any]:
    return {"oos_games": int(len(oos)), "blend": blend_test(oos), "scale": scale_test(oos), "segments": segment_gaps(oos)}
