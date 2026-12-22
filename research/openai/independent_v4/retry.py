from base import *
import csv
from nfl import fetch

if __name__ == "__main__":
    allowed = {
        x["game_id"]
        for x in csv.DictReader(
            open(T / "out/submission/predictions/nfl_codex_full.csv")
        )
    }
    for x in csv.DictReader(open(I / "ids.csv")):
        stop()
        target = O / "nfl" / (x["game_id"] + ".json")
        if x["game_id"] in allowed and not target.exists():
            time.sleep(0.55)
            try:
                write(target, fetch(x["espn"]))
            except OSError as e:
                print(e)
                if getattr(e, "code", 0) in (403, 429):
                    break
