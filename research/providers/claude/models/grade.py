"""Grade saved claude_v1 forecasts against results and Pinnacle. Forward test only.

For each game it keeps the LAST forecast saved before the start, so nothing is graded with
hindsight. Both sides are scored on the same games.

    PYTHONPATH=.:src python -m research.providers.claude.models.grade --forecasts <dir> --cache <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from research.providers.claude.evaluation.oos_export import brier_vec, log_loss_vec
from research.providers.claude.models.tune_ratings import load_games


def load_forecasts(folder: Path) -> pd.DataFrame:
    rows = [json.loads(line) for f in sorted(folder.rglob("prices_*.jsonl")) for line in f.read_text().splitlines()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    start = pd.to_datetime(df["start_utc"], utc=True)
    df = df[pd.to_datetime(df["prices_utc"], utc=True) < start].copy()
    df["game_date"] = start.dt.tz_convert(ZoneInfo("America/New_York")).dt.date.astype(str)
    return df.sort_values("prices_utc").drop_duplicates(["sport", "game_date", "home", "away"], keep="last")


def grade(forecasts: pd.DataFrame, results: pd.DataFrame) -> dict:
    g = forecasts.merge(results, left_on=["game_date", "home", "away"], right_on=["game_date", "home_team", "away_team"])
    out: dict = {"finished_games": len(g)}
    ml = g[g["pinnacle_p_home"].notna()] if "pinnacle_p_home" in g else g.iloc[:0]
    if len(ml):
        y = ml["home_win"].to_numpy()
        for who, col in (("claude_v1", "p_home"), ("pinnacle", "pinnacle_p_home")):
            p = ml[col].to_numpy(float)
            out[f"moneyline_{who}"] = {"n": len(ml), "log_loss": round(float(log_loss_vec(p, y).mean()), 4), "brier": round(float(brier_vec(p, y).mean()), 4)}
    for name, actual, ours, line in (("margin", "margin_home", "margin", "pinnacle_spread"), ("total", "total_points", "total", "pinnacle_total")):
        sub = g[g[line].notna()] if line in g else g.iloc[:0]
        if len(sub):
            ref = -sub[line] if name == "margin" else sub[line]
            out[f"{name}_error"] = {"n": len(sub), "claude_v1": round(float(np.abs(sub[actual] - sub[ours]).mean()), 3),
                                    "pinnacle": round(float(np.abs(sub[actual] - ref).mean()), 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forecasts", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    a = ap.parse_args()
    fc = load_forecasts(a.forecasts)
    for sport in sorted(fc["sport"].unique()) if len(fc) else []:
        print(sport, json.dumps(grade(fc[fc["sport"] == sport], load_games(sport, a.cache))))


if __name__ == "__main__":
    main()
