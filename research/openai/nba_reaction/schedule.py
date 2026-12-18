import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

aliases = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "PHO": "PHX",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}
rows = []
for lo in [
    *pd.date_range("2025-04-15", "2025-06-22"),
    *pd.date_range("2025-10-21", "2025-10-31"),
]:
    if Path("/opt/quant-lab-v2/state/STOP").exists():
        raise SystemExit
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={lo:%Y%m%d}&limit=100"
    time.sleep(0.5)
    data = json.load(urllib.request.urlopen(url, timeout=20))["events"]
    print(lo, len(data), flush=True)
    for event in data:
        if not event["status"]["type"]["completed"]:
            continue
        d = {
            "start": event["date"],
            "day": str(
                pd.Timestamp(event["date"]).tz_convert("America/New_York").date()
            ),
            "sport": "NBA",
        }
        for t in event["competitions"][0]["competitors"]:
            v = t["team"]["abbreviation"]
            d[t["homeAway"] + "_team"] = aliases.get(v, v)
            d[t["homeAway"] + "_score"] = int(t["score"])
        rows.append(d)
pd.DataFrame(rows).drop_duplicates().to_csv("schedule.csv", index=False)
