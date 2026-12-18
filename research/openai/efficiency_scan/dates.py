import json
import time
import urllib.request as ur
from pathlib import Path

import pandas as pd

Path("cfb").mkdir(exist_ok=True)
d = pd.read_csv("../r3/results/NCAAF/data.csv")
for day in sorted(d[d.season == 2026].game_date.unique()):
    p = Path("cfb/" + day + ".json")
    if p.exists():
        continue
    if Path("/opt/quant-lab-v2/state/STOP").exists():
        break
    try:
        u = (
            "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?groups=80&limit=400&dates="
            + day.replace("-", "")
        )
        a = json.load(ur.urlopen(u, timeout=12))["events"]
        p.write_text(
            json.dumps(
                [
                    [
                        e["id"],
                        e["date"],
                        *[
                            t["team"].get("abbreviation")
                            for t in sorted(
                                e["competitions"][0]["competitors"],
                                key=lambda t: t["homeAway"] != "home",
                            )
                        ],
                    ]
                    for e in a
                ]
            )
        )
    except (OSError, KeyError, ValueError) as exc:
        print(day, str(exc)[:60])
    time.sleep(0.45)
