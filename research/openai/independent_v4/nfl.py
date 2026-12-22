"""Archive only designated pregame opening pairs. No fallback to current prices."""

from base import *
import csv, urllib.request as ur, urllib.error


def fetch(e):
    assert e.isdigit()
    url = f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{e}/competitions/{e}/odds?limit=20"
    with ur.urlopen(
        ur.Request(url, headers={"User-Agent": "OpenAI-Quant-Research/4.0"}), timeout=10
    ) as r:
        items = json.load(r)["items"]
    pairs = []
    for x in items:
        name = x["provider"]["name"]
        if "live" in name.lower():
            continue
        try:
            h, a = [
                float(x[k + "TeamOdds"]["open"]["moneyLine"]["decimal"])
                for k in ["home", "away"]
            ]
        except (TypeError, ValueError, KeyError):
            continue
        if min(h, a) > 1 and 0.98 <= 1 / h + 1 / a <= 1.20:
            pairs.append([name, h, a, a / (h + a)])
    return dict(espn=e, archive_time=now(), pairs=pairs)


if __name__ == "__main__":
    folder = O / "nfl"
    folder.mkdir(exist_ok=True)
    allowed = {
        x["game_id"]
        for x in csv.DictReader(
            open(T / "out/submission/predictions/nfl_codex_full.csv")
        )
    }
    errors = 0
    for i, x in enumerate(csv.DictReader(open(I / "ids.csv"))):
        stop()
        file = folder / (x["game_id"] + ".json")
        if file.exists() or x["game_id"] not in allowed or not x["espn"]:
            continue
        try:
            time.sleep(0.26)
            write(file, fetch(x["espn"]))
            errors = 0
        except (OSError, ValueError, KeyError) as exc:
            errors += 1
            print(i, str(exc)[:80])
            if getattr(exc, "code", 0) in (403, 429) or errors >= 5:
                break
        if i % 100 == 0:
            print(now(), i)
