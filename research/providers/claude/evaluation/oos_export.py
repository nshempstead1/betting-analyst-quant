"""Per-game out-of-sample predictions from the shared walk-forward lab.

`model_lab.evaluate_config_walk_forward` returns only aggregate metrics, so paired tests,
clustering and market comparisons are not possible from its output. This module runs that
same function unchanged, records the probability vectors it scores, and re-attaches them to
the games they belong to.

The attachment is checked, not assumed: the outcome vector the lab scored must equal the
outcomes of the rebuilt cohort, and the re-scored log loss must match the lab's own number.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import betting_analyst.model_lab as model_lab

# Order in which the lab scores its models (see `models_eval` in model_lab).
SCORED_MODELS: tuple[str, ...] = (
    "public_win_rate_baseline",
    "public_simple_avg_baseline",
    "structural_elo_ridge",
    "linear_model",
    "xgboost_model",
    "stacked_calibrated_ensemble",
    "final_ml_plus_mc_hybrid",
)
FINAL = "final_ml_plus_mc_hybrid"
WARMUP_FRAC = 0.45
EPS = 1e-6


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log_loss_vec(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return -(y * np.log(q) + (1 - y) * np.log(1.0 - q))


def brier_vec(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(p, dtype=float) - y) ** 2


def _scored_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the rows the lab scores: chronological order, after warm-up, 4+ prior games each."""
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    start = max(300, int(len(work) * WARMUP_FRAC))
    oos = work.iloc[start:]
    if {"home_prior_games", "away_prior_games"}.issubset(oos.columns):
        oos = oos[(oos["home_prior_games"] >= 4) & (oos["away_prior_games"] >= 4)]
    return oos


def export_oos(
    df: pd.DataFrame, config: dict[str, Any], *, mc_sims: int = 2000
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return `(one row per scored game with every model's probability, the lab's own result)`."""
    calls: list[tuple[np.ndarray, np.ndarray]] = []
    original = model_lab._eval_prob_metrics

    def recording(p, y, sport):
        calls.append((np.array(p, dtype=float), np.array(y)))
        return original(p, y, sport)

    model_lab._eval_prob_metrics = recording
    try:
        result = model_lab.evaluate_config_walk_forward(
            df, config, warmup_frac=WARMUP_FRAC, mc_sims_per_game=mc_sims
        )
    finally:
        model_lab._eval_prob_metrics = original

    cohort = _scored_cohort(df)
    y = cohort["home_win"].to_numpy(dtype=np.int64)
    keep = [c for c in ("game_id", "game_date", "season", "home_team", "away_team", "market_fair_prob_home") if c in cohort]
    out = cohort[keep].copy()
    out["home_win"] = y
    for name, (p, y_scored) in zip(SCORED_MODELS, calls):
        if len(y_scored) != len(y) or not np.array_equal(y_scored, y):
            raise RuntimeError(f"Scored cohort for '{name}' does not match the rebuilt cohort")
        out[name] = p
    ours = float(log_loss_vec(out[FINAL].to_numpy(), y).mean())
    if abs(ours - result["models"][FINAL]["log_loss"]) > 2e-5:
        raise RuntimeError(f"Re-scored log loss {ours:.6f} disagrees with the lab's {result['models'][FINAL]['log_loss']}")
    return out.reset_index(drop=True), result


def week_clusters(dates: pd.Series) -> np.ndarray:
    """ISO year-week labels. Games in one week share form, injuries and news."""
    iso = pd.to_datetime(dates).dt.isocalendar()
    return (iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)).to_numpy()


def load_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
