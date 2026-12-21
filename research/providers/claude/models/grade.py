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


def won(m: dict, margin_home: float, total: float) -> float | None:
    """1 for a win, 0 for a loss, None for a push. YES is the away side or the over."""
    value = {"ML": -margin_home, "SPREAD": -margin_home + (m["line"] or 0), "TOTAL": total - (m["line"] or 0)}[m["type"]]
    if value == 0:
        return None
    return float((value > 0) == (m["side"] == "YES"))


def grade_board(games: list[dict], sport: str, cache: Path, results: pd.DataFrame | None = None, hours_back: float | None = None) -> dict:
    """Grade the live board: probabilities against Pinnacle, and paper results of each verdict.

    `results` replaces the platform's results file; `hours_back` is how that table dates a game (start minus so many hours)."""
    if not games:
        return {"finished_games": 0}
    df = pd.DataFrame(games)
    start = pd.to_datetime(df["start_utc"], utc=True)
    df["game_date"] = ((start - pd.Timedelta(hours=hours_back)).dt.date if hours_back is not None else start.dt.tz_convert(ZoneInfo("America/New_York")).dt.date).astype(str)
    g = df.merge((load_games(sport, cache) if results is None else results)[["game_date", "home_team", "away_team", "home_win", "margin_home", "total_points"]],
                 left_on=["game_date", "home", "away"], right_on=["game_date", "home_team", "away_team"])
    ours, pin, y, paper = [], [], [], {}
    for r in g.itertuples():
        first_ml = next((m for m in r.markets if m["type"] == "ML"), None)  # both sides may be listed
        for m in r.markets:
            result = won(m, r.margin_home, r.total_points)
            if m is first_ml and m["pinnacle"] is not None:
                ours.append(m["model"])
                pin.append(m["pinnacle"])
                y.append(int(result or 0))
            if result is not None and m["edge"] > 0:
                cost = m["ask"] + m["fee"]
                b = paper.setdefault(m["verdict"], {"bets": 0, "wins": 0, "staked": 0.0, "profit": 0.0})
                b["bets"] += 1
                b["wins"] += int(result)
                b["staked"] += cost
                b["profit"] += result - cost
    out: dict = {"finished_games": len(g)}
    if y:
        out["moneyline"] = {"n": len(y), "claude_v1": round(float(log_loss_vec(np.array(ours), np.array(y)).mean()), 4),
                            "pinnacle": round(float(log_loss_vec(np.array(pin), np.array(y)).mean()), 4)}
    out["paper"] = {k: {"bets": b["bets"], "wins": b["wins"], "roi_pct": round(100 * b["profit"] / b["staked"], 1)} for k, b in paper.items()}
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
