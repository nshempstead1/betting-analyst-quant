"""Do per-game scoring-variance features improve TAIL calibration? (offline, read-only)

The base model's out-of-sample point predictions are turned into probabilities with a normal tail:

    P(home win)    = Phi( pred_margin / sigma_m )
    P(home covers) = Phi( (pred_margin + market_spread_home) / sigma_m )
    P(over)        = 1 - Phi( (market_total - pred_total) / sigma_t )

`sigma_*` is the evaluator's fold-level residual std (constant within a fold). The variance feature
r2_sigma_{margin,total}_hat is turned into a per-game multiplier

    s_g = (sigma_hat_g / expanding_mean_of_sigma_hat_over_PRIOR_games) ** gamma

so sigma_eff = sigma_fold * s_g. gamma=0 is the unchanged baseline. gamma is chosen on the FIRST half of the
out-of-sample period (by date) and scored on the SECOND half, so there is no selection leakage; a paired
bootstrap gives the interval on the held-out difference. Spread/total need closing lines (market_*).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from betting_analyst import model_lab

GAMMAS = (0.0, 0.5, 1.0, 1.5)


def run_with_oos(df: pd.DataFrame, cfg: dict[str, Any], mc_sims: int = 500) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run the unchanged evaluator and also return its out-of-sample frame (captured, not recomputed)."""
    real_concat, box = pd.concat, {}

    def spy(objs, *a, **k):
        out = real_concat(objs, *a, **k)
        if isinstance(out, pd.DataFrame) and k.get("axis", 0) in (0, "index") and {"pred_margin_home", "prob_final_hybrid"}.issubset(out.columns):
            box["oos"] = out.copy()
        return out

    pd.concat = spy
    try:
        res = model_lab.evaluate_config_walk_forward(df, cfg, mc_sims_per_game=mc_sims)
    finally:
        pd.concat = real_concat
    oos = box["oos"]
    # the evaluator drops warm-up rows from its metrics; do the same
    elig = (oos["home_prior_games"] >= 4) & (oos["away_prior_games"] >= 4) if {"home_prior_games", "away_prior_games"}.issubset(oos.columns) else pd.Series(True, index=oos.index)
    return res, oos[elig].sort_values(["game_date", "game_id"]).reset_index(drop=True)


def _expanding_prior_mean(x: pd.Series, min_n: int = 200) -> pd.Series:
    prior = x.expanding().mean().shift(1)
    prior[x.expanding().count().shift(1) < min_n] = np.nan
    return prior


def multiplier(sigma_hat: pd.Series, gamma: float) -> pd.Series:
    ratio = sigma_hat / _expanding_prior_mean(sigma_hat)
    return ratio.clip(0.5, 2.0).pow(gamma).fillna(1.0)


def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _targets(oos: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """For each tail probability: (y, centre, sigma column, sign, sigma_hat column)."""
    out: dict[str, dict[str, Any]] = {
        "ml_win": {"y": (oos["margin_home"] > 0).astype(int).to_numpy(), "z_num": oos["pred_margin_home"].to_numpy(), "sig": "fold_margin_std", "hat": "r2_sigma_margin_hat", "valid": np.ones(len(oos), bool)},
    }
    if "market_spread_home" in oos.columns and oos["market_spread_home"].notna().sum() >= 200:
        v = oos["market_spread_home"].notna().to_numpy() & ((oos["margin_home"] + oos["market_spread_home"]).abs() > 1e-6).to_numpy()
        out["spread_cover"] = {"y": ((oos["margin_home"] + oos["market_spread_home"]) > 0).astype(int).to_numpy(),
                               "z_num": (oos["pred_margin_home"] + oos["market_spread_home"]).to_numpy(), "sig": "fold_margin_std", "hat": "r2_sigma_margin_hat", "valid": v}
    if "market_total" in oos.columns and oos["market_total"].notna().sum() >= 200:
        v = oos["market_total"].notna().to_numpy() & ((oos["total_points"] - oos["market_total"]).abs() > 1e-6).to_numpy()
        out["total_over"] = {"y": (oos["total_points"] > oos["market_total"]).astype(int).to_numpy(),
                             "z_num": (oos["pred_total"] - oos["market_total"]).to_numpy(), "sig": "fold_total_std", "hat": "r2_sigma_total_hat", "valid": v}
    return out


def sigma_scaling_report(oos: pd.DataFrame, n_boot: int = 4000, seed: int = 11) -> dict[str, Any]:
    """gamma picked on the first half of the OOS period, evaluated on the second half."""
    n = len(oos)
    half = n // 2
    rng = np.random.default_rng(seed)
    report: dict[str, Any] = {"oos_games": int(n), "gammas": list(GAMMAS)}
    for name, t in _targets(oos).items():
        hat = oos[t["hat"]].astype(float)
        sig0 = oos[t["sig"]].to_numpy(dtype=float)
        valid = t["valid"] & np.isfinite(hat.to_numpy())
        y, num = t["y"], t["z_num"]
        ll_by_gamma = {}
        for g in GAMMAS:
            s = multiplier(hat, g).to_numpy()
            ll_by_gamma[g] = _ll(norm.cdf(num / np.maximum(0.5, sig0 * s)), y)
        first, second = valid.copy(), valid.copy()
        first[half:], second[:half] = False, False
        if first.sum() < 100 or second.sum() < 100:
            report[name] = {"note": "too few valid games"}
            continue
        sel = {g: float(ll_by_gamma[g][first].mean()) for g in GAMMAS}
        g_star = min(sel, key=sel.get)
        d = (ll_by_gamma[g_star] - ll_by_gamma[0.0])[second]
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        bs = d[idx].mean(axis=1)
        report[name] = {
            "n_first": int(first.sum()), "n_second": int(second.sum()),
            "first_half_ll_by_gamma": {str(g): round(v, 5) for g, v in sel.items()},
            "gamma_selected": g_star,
            "heldout_ll_baseline": round(float(ll_by_gamma[0.0][second].mean()), 5),
            "heldout_ll_scaled": round(float(ll_by_gamma[g_star][second].mean()), 5),
            "heldout_d_ll": round(float(d.mean()), 5),
            "heldout_d_ll_ci95": [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)],
            "p_better": round(float((bs < 0).mean()), 3),
        }
    return report
