"""Take a deterministic ladder subsample before reading quotes or grades."""

import json
from pathlib import Path

import pandas as pd

from exchange import events
from public import fetch


def fetch_alt(league, family):
    sport = {"NCAAMB": "NCAAB"}.get(league, league)
    series = "KX" + league + family
    pairs = events()
    cache = Path("alt") / (series + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    acc = []
    cur = ""
    for page in range(100):
        records = fetch(
            "markets",
            series_ticker=series,
            status="settled",
            limit=1000,
            **({"cursor": cur} if cur else {}),
        )
        for o in records["markets"]:
            key = o["event_ticker"].split("-")[-1]
            if (sport, key) not in pairs or o["result"] not in ["yes", "no"]:
                continue
            game, (away, home) = pairs[sport, key]
            start = int(pd.Timestamp(game.start).timestamp())
            if pd.Timestamp(o["created_time"]).timestamp() > start - 7200:
                continue
            line = o["floor_strike"]
            if line is None or line % 1 != 0.5:
                continue
            if family == "SPREAD":
                name = o["ticker"].split("-")[-1].rstrip("0123456789")
                if name not in [away, home]:
                    continue
                win = (game.home_score - game.away_score) * (
                    1 if name == home else -1
                ) > line
                sign = 1 if name == home else -1
            else:
                win = game.home_score + game.away_score > line
                sign = 1
            if win != (o["result"] == "yes"):
                continue
            acc.append(
                {
                    "ticker": o["ticker"],
                    "key": game.key,
                    "start": start,
                    "won": int(win),
                    "line": line * sign,
                }
            )
        cur = records.get("cursor")
        if not cur:
            break
        if records["markets"] and records["markets"][-1]["close_time"] < "2026-10-10":
            break
    cache.write_text(json.dumps(acc))
    return acc


if __name__ == "__main__":
    Path("alt").mkdir(exist_ok=True)
    for lg in ["NBA", "NHL", "NFL", "NCAAF", "NCAAMB"]:
        for kind in ["SPREAD", "TOTAL"]:
            a = fetch_alt(lg, kind)
            print(lg, kind, len(a), flush=True)
