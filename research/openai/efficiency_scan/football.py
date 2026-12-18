import json
import time
import urllib.request as ur
from pathlib import Path

import pandas as pd

from games import C

g = pd.read_csv("games.csv")
sc = pd.read_csv(C / "start_times.csv").query("sport=='NFL'")
for v in ["away", "home"]:
    sc[v + "_team"] = sc[v].replace({"LAR": "LA", "WSH": "WAS"})
nfl = g[g.sport == "NFL"].merge(sc, on=["day", "home_team", "away_team"])
cfb = g[g.sport == "NCAAF"].copy()
cfb["espn_id"] = cfb.game_id.str.split("_").str[-1]
Path("openers").mkdir(exist_ok=True)
for sport, league, d in [("NFL", "nfl", nfl), ("NCAAF", "college-football", cfb)]:
    for r in d.sample(100, random_state=401).itertuples():
        i = r.espn_id
        dst = Path("openers") / (sport + "-" + r.game_id + ".json")
        if dst.exists():
            continue
        if Path("/opt/quant-lab-v2/state/STOP").exists():
            raise SystemExit
        time.sleep(0.45)
        try:
            base = "https://sports.core.api.espn.com/v2/sports/football/leagues/"
            items = json.load(
                ur.urlopen(
                    f"{base}{league}/events/{i}/competitions/{i}/odds", timeout=10
                )
            )["items"]
            pairs = []
            for item in items:
                entry = []
                for s in ["home", "away"]:
                    ml = item[s + "TeamOdds"].get("open", {}).get("moneyLine", {})
                    entry.append(ml.get("american"))
                if all(entry):
                    pairs.append(entry)
            dst.write_text(json.dumps(pairs))
        except (OSError, KeyError, ValueError) as e:
            print(type(e).__name__)
