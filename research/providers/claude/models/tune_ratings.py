"""Choose rating parameters by predictive likelihood, on the first 45% of games only.

The remaining 55% is the shared scoring cohort and is never read here.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from research.providers.claude.models.lines import attach
from research.providers.claude.models.ratings import RatingParams, rating_nll, run_ratings

SIGNALS = {
    "NFL": {"score": ("home_score", "away_score"), "eff": ("raw_game_epa_home", "raw_game_epa_away"), "line": ("line_home", "line_away")},
    "NBA": {"score": ("home_score", "away_score"), "eff": ("raw_game_ortg_home", "raw_game_ortg_away"), "line": ("line_home", "line_away")},
    "NHL": {"score": ("home_score", "away_score"), "eff": ("raw_game_shots_home", "raw_game_shots_away"), "line": ("line_home", "line_away")},
    "NCAAB": {"score": ("home_score", "away_score"), "eff": ("ortg_h", "ortg_a"), "line": ("line_home", "line_away")},
}
OUT = Path(__file__).with_name("rating_params.json")


def load_games(sport: str, cache: Path = Path("data/cache")) -> pd.DataFrame:
    df = pd.read_csv(cache / f"{sport.lower()}_games.csv").sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if sport == "NCAAB":
        pace = df["actual_pace"].where(df["actual_pace"] > 40)
        df["ortg_h"], df["ortg_a"] = 100 * df["home_score"] / pace, 100 * df["away_score"] / pace
    if sport == "NFL":
        # Closing-line implied scores. Each game's line only informs LATER games' ratings.
        df["line_home"] = (df["market_total"] - df["market_spread_home"]) / 2
        df["line_away"] = (df["market_total"] + df["market_spread_home"]) / 2
        return df
    return attach(sport, df)


def tune(sport: str, signal: str) -> dict:
    cols = SIGNALS[sport][signal]
    full = load_games(sport)
    dev = full.iloc[: max(300, int(0.45 * len(full)))]
    y = dev[list(cols)].to_numpy(float)
    base, sd = float(np.nanmean(y)), float(np.nanstd(y))
    edge = float(np.nanmean(y[:, 0] - y[:, 1]))
    rows = slice(int(0.25 * len(dev)), len(dev))
    college = sport == "NCAAB"

    def unpack(v: np.ndarray) -> RatingParams:
        v = np.clip(v, -8, 8)
        return RatingParams(
            noise=sd * np.exp(v[0]),
            corr=float(np.tanh(v[1])),
            sd_team=sd * 0.35 * np.exp(v[2]),
            drift=sd * 0.01 * np.exp(v[3]),
            keep=float(1 / (1 + np.exp(-v[4]))),
            sd_conf=sd * 0.3 * np.exp(v[5]) if college else 0.0,
            home_edge=edge,
        )

    def loss(v: np.ndarray) -> float:
        pred, _ = run_ratings(dev, unpack(v), cols, base=base)
        # A weak prior keeps parameters the data barely identify near sensible values.
        return rating_nll(pred, dev, cols, rows) + 0.0005 * float(np.sum(np.square(v)))

    x0 = np.array([-0.1, 0.1, 0.0, 0.0, 0.8] + ([0.0] if college else []))
    res = minimize(loss, x0, method="Nelder-Mead", options={"maxfev": 45 if college else 160, "xatol": 0.03, "fatol": 1e-5,
                   "initial_simplex": np.vstack([x0, x0 + 0.5 * np.eye(len(x0))])})
    return {"params": asdict(unpack(res.x)), "base": base, "dev_games": len(dev), "dev_nll": float(res.fun), "evals": int(res.nfev)}


if __name__ == "__main__":
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for arg in sys.argv[1:] or SIGNALS:
        sport, _, only = arg.partition(":")
        for signal in [only] if only else SIGNALS[sport]:
            r = tune(sport, signal)
            print(sport, signal, json.dumps(r), flush=True)
            out = json.loads(OUT.read_text()) if OUT.exists() else {}
            out.setdefault(sport, {})[signal] = r
            OUT.write_text(json.dumps(out, indent=2) + "\n")
