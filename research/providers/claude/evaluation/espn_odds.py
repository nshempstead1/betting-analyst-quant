"""Download past opening and closing odds from ESPN's public API. Resumable and rate-limited.

Writes one JSON line per game to <out>/<sport>.jsonl. Live (in-game) prices are dropped.

    PYTHONPATH=.:src python -m research.providers.claude.evaluation.espn_odds --out <dir> NBA NHL NCAAB
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

PATHS = {"NBA": ("basketball", "nba"), "NHL": ("hockey", "nhl"), "NCAAB": ("basketball", "mens-college-basketball")}
NHL_CODES = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "UTAH": "UTA"}
S = requests.Session()


def get(url: str, **params) -> dict:
    for wait in (1, 5, 20, 60):
        try:
            r = S.get(url, params=params, timeout=25)
            if r.status_code == 404:
                return {}
            if r.ok:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(wait)
    raise RuntimeError(f"ESPN kept failing: {url}")


def american(node: dict | None) -> float | None:
    raw = str((node or {}).get("american") or "").replace("+", "")
    if raw.upper() in {"EVEN", "EV"}:
        return 100.0
    try:
        return float(raw)
    except ValueError:
        return None


def snapshot(item: dict, when: str) -> dict:
    home, away = ((item.get(k) or {}).get(when) or {} for k in ("homeTeamOdds", "awayTeamOdds"))
    top = item.get(when) or {}
    return {
        "spread": american(home.get("pointSpread")), "spread_home": american(home.get("spread")), "spread_away": american(away.get("spread")),
        "ml_home": american(home.get("moneyLine")), "ml_away": american(away.get("moneyLine")),
        "total": american(top.get("total")), "over": american(top.get("over")), "under": american(top.get("under")),
    }


def trim(payload: dict) -> list[dict]:
    out = []
    for it in payload.get("items", []):
        name = (it.get("provider") or {}).get("name", "")
        if "live" in name.lower():
            continue
        home, away = it.get("homeTeamOdds") or {}, it.get("awayTeamOdds") or {}
        out.append({"book": name, "spread": it.get("spread"), "total": it.get("overUnder"), "over": it.get("overOdds"), "under": it.get("underOdds"),
                    "ml_home": home.get("moneyLine"), "ml_away": away.get("moneyLine"), "spread_home": home.get("spreadOdds"),
                    "spread_away": away.get("spreadOdds"), "open": snapshot(it, "open"), "close": snapshot(it, "close")})
    return out


def espn_ids(sport: str, games: pd.DataFrame, fetch=get) -> dict[str, str]:
    if sport != "NHL":
        return {str(g): str(g).rsplit("_", 1)[-1] for g in games["game_id"]}
    league = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
    by_key = {}
    for day in sorted(games["game_date"].unique()):
        for e in fetch(league, dates=day.replace("-", ""), limit=50).get("events", []):
            t = {c["homeAway"]: c["team"]["abbreviation"] for c in e["competitions"][0]["competitors"]}
            by_key[(day, NHL_CODES.get(t["home"], t["home"]), NHL_CODES.get(t["away"], t["away"]))] = e["id"]
        time.sleep(0.15)
    return {str(g): by_key[k] for g, k in zip(games["game_id"], zip(games["game_date"], games["home_team"], games["away_team"])) if k in by_key}


def download(sport: str, out: Path, workers: int) -> None:
    games = pd.read_csv(f"data/cache/{sport.lower()}_games.csv", usecols=["game_id", "game_date", "home_team", "away_team"], dtype={"game_id": str})
    path = out / f"{sport.lower()}.jsonl"
    done = {json.loads(x)["game_id"] for x in path.read_text().splitlines()} if path.exists() else set()
    ids = espn_ids(sport, games)
    # The scored games first, so the benchmark is usable before the older history finishes.
    order = games.iloc[int(len(games) * 0.45):]["game_id"].tolist() + games.iloc[: int(len(games) * 0.45)]["game_id"].tolist()
    todo = [g for g in order if g in ids and g not in done]
    print(f"{sport}: {len(ids)} of {len(games)} games have an ESPN id, {len(todo)} to fetch", flush=True)
    sp, lg = PATHS[sport]

    def one(gid: str) -> str:
        eid = ids[gid]
        row = {"game_id": gid, "espn_id": eid, "odds": trim(get(f"https://sports.core.api.espn.com/v2/sports/{sp}/leagues/{lg}/events/{eid}/competitions/{eid}/odds"))}
        time.sleep(0.25)
        return json.dumps(row)

    with ThreadPoolExecutor(workers) as pool, path.open("a") as f:
        for i, line in enumerate(pool.map(one, todo), 1):
            f.write(line + "\n")
            if i % 1000 == 0:
                f.flush()
                print(f"{sport}: {i}", flush=True)
    print(f"{sport}: done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("sports", nargs="+")
    a = ap.parse_args()
    for s in a.sports:
        download(s, a.out, a.workers)
