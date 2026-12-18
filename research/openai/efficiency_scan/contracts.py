import json
from pathlib import Path

from public import fetch

Path("exchange").mkdir(exist_ok=True)
for series, threshold in [
    ("NFLPASSYDS", "225"),
    ("NBAGAME", None),
    ("NHLGAME", None),
    ("NFLGAME", None),
    ("NCAAFGAME", None),
    ("NCAAMBGAME", None),
    ("NBAPTS", "20"),
    ("NHLGOAL", "1"),
]:
    path = Path("exchange/" + series + ".json")
    if path.exists():
        continue
    cur = ""
    rows = []
    for page in range(60):
        result = fetch(
            "markets",
            series_ticker="KX" + series,
            status="settled",
            limit=1000,
            **({"cursor": cur} if cur else {}),
        )
        for r in result["markets"]:
            if threshold and not r["ticker"].endswith("-" + threshold):
                continue
            if r["result"] not in ["yes", "no"]:
                continue
            rows.append(
                {
                    k: r.get(k)
                    for k in (
                        "ticker",
                        "event_ticker",
                        "result",
                        "created_time",
                        "close_time",
                        "title",
                        "floor_strike",
                    )
                }
            )
        cur = result.get("cursor")
        if not cur:
            break
    path.write_text(json.dumps(rows))
    print(series, len(rows), page + 1, flush=True)
