"""Closing lines of finished games, used as an input for LATER games only.

Kept as one small CSV per sport in LINES_DIR, on this server only: the repository is public and
the odds are ESPN's. `refresh` adds newly finished games from ESPN's public API; it needs no key.
To rebuild the history, run `evaluation/espn_odds.py`, then `build`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

from research.providers.claude.evaluation.espn_odds import PATHS, espn_ids, trim

LINES_DIR = Path(os.environ.get("CLAUDE_LINES_DIR", "/root/quant-lab-claude-env/lines"))
BOOKS = ("espn bet", "draft", "caesars", "bet365")
# Some 2022-23 files hold prices in the line fields, so a value outside these ranges is not a line.
SPREAD_MAX = {"NBA": 30, "NHL": 4, "NCAAB": 60}
TOTAL_RANGE = {"NBA": (180, 280), "NHL": (4, 9), "NCAAB": (90, 210)}
NHL_MARGIN_SD = 2.4  # the puck line is always 1.5, so the moneyline supplies the expected margin
FIELDS = ["game_id", "close_p", "close_spread", "close_total"]


def _price(a: object) -> bool:
    return isinstance(a, (int, float)) and abs(a) >= 100


def no_vig(a: float, b: float) -> float:
    """Fair probability of the first side from two American prices (power method)."""
    raw = np.array([(-p / (100 - p)) if p < 0 else 100 / (100 + p) for p in (a, b)], dtype=float)
    lo, hi = 0.5, 3.0
    for _ in range(60):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if (raw**k).sum() > 1 else (lo, k)
    return float(raw[0] ** k)


def closing_line(sport: str, odds: list[dict]) -> dict:
    """One book's closing numbers: the first preferred book that has a moneyline, else any book."""
    blank = {"close_p": np.nan, "close_spread": np.nan, "close_total": np.nan}
    if not odds:
        return blank
    get = lambda o, k: o["close"].get(k) if o["close"].get(k) is not None else o.get(k)  # noqa: E731
    usable = [o for o in odds if _price(get(o, "ml_home")) and _price(get(o, "ml_away"))] or odds
    o = min(usable, key=lambda o: next((i for i, n in enumerate(BOOKS) if n in o["book"].lower()), len(BOOKS)))
    h, a = get(o, "ml_home"), get(o, "ml_away")
    if _price(h) and _price(a):
        raw = sum(-x / (100 - x) if x < 0 else 100 / (100 + x) for x in (h, a))
        blank["close_p"] = no_vig(h, a) if 1.0 < raw < 1.2 else np.nan
    lo, hi = TOTAL_RANGE[sport]
    for key, ok in (("spread", lambda v: abs(v) <= SPREAD_MAX[sport]), ("total", lambda v: lo <= v <= hi)):
        blank[f"close_{key}"] = next((float(v) for v in (o["close"].get(key), o.get(key)) if isinstance(v, (int, float)) and ok(v)), np.nan)
    return blank


def lines_path(sport: str) -> Path:
    return LINES_DIR / f"claude_lines_{sport.lower()}.csv"


def build(sport: str, raw: Path) -> None:
    """Turn a full `espn_odds` download into the small file."""
    rows = [json.loads(x) for x in raw.read_text().splitlines()]
    pd.DataFrame([{"game_id": r["game_id"], **closing_line(sport, r["odds"])} for r in rows])[FIELDS].round(5).to_csv(lines_path(sport), index=False)


def attach(sport: str, games: pd.DataFrame) -> pd.DataFrame:
    """Add the market columns. Each game's line may only inform LATER games' ratings."""
    path = lines_path(sport)
    if not path.exists():
        return games
    li = pd.read_csv(path, dtype={"game_id": str}).drop_duplicates("game_id", keep="last").set_index("game_id")
    at = li.reindex(games["game_id"].astype(str))
    total = at["close_total"].to_numpy()
    spread = -norm.ppf(at["close_p"].to_numpy()) * NHL_MARGIN_SD if sport == "NHL" else at["close_spread"].to_numpy()
    return games.assign(market_fair_prob_home=at["close_p"].to_numpy(), market_total=total, market_spread_home=spread,
                        line_home=(total - spread) / 2, line_away=(total + spread) / 2)


def coverage(games: pd.DataFrame, last: int = 60) -> float:
    """Share of the latest finished games that have a line."""
    return float(games["line_home"].tail(last).notna().mean()) if "line_home" in games else 0.0


def write(path: Path, rows: pd.DataFrame) -> None:
    tmp = path.with_suffix(".tmp")
    rows[FIELDS].round(5).to_csv(tmp, index=False)
    tmp.replace(path)


def quick_get(url: str, **params) -> dict:
    """One short try. The live board must not wait on a slow source."""
    r = requests.get(url, params=params, timeout=8)
    if r.status_code == 404:
        return {}
    r.raise_for_status()
    return r.json()


def refresh(sport: str, cache: Path, *, days: int = 21, seconds: float = 45, fetch=quick_get) -> int:
    """Add lines for recently finished games. Stops at the first failure and keeps what it has."""
    path = lines_path(sport)
    if not path.exists():
        return 0
    games = pd.read_csv(Path(cache) / f"{sport.lower()}_games.csv", usecols=["game_id", "game_date", "home_team", "away_team"], dtype=str).sort_values("game_date")
    have = pd.read_csv(path, dtype={"game_id": str})
    newest = pd.Timestamp(games["game_date"].iloc[-1])
    since, retry = ((newest - pd.Timedelta(days=d)).date().isoformat() for d in (days, 3))
    filled = set(have.dropna(subset=FIELDS[1:], how="all")["game_id"])
    # A game that still has no line after three days is not asked about again.
    skip = set(have["game_id"]) - set(games.loc[games["game_date"] >= retry, "game_id"])
    todo = games[(games["game_date"] >= since) & ~games["game_id"].isin(filled | skip)]
    if todo.empty:
        return 0
    stop, (sp, lg), rows = time.monotonic() + seconds, PATHS[sport], []
    try:
        for gid, eid in espn_ids(sport, todo, fetch).items():
            if time.monotonic() > stop:
                break
            url = f"https://sports.core.api.espn.com/v2/sports/{sp}/leagues/{lg}/events/{eid}/competitions/{eid}/odds"
            rows.append({"game_id": gid, **closing_line(sport, trim(fetch(url)))})
            time.sleep(0.1)
    except (requests.RequestException, ValueError, KeyError) as exc:
        print(f"{sport} past lines: stopped early ({type(exc).__name__})")
    if rows:
        new = pd.DataFrame(rows)
        write(path, pd.concat([have[~have["game_id"].isin(new["game_id"])], new]))
    return sum(any(np.isfinite(r[k]) for k in FIELDS[1:]) for r in rows)
