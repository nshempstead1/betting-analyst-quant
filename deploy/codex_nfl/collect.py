import csv
import datetime as dt
import json
import time
import urllib.parse as up
import urllib.request as ur
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = "https://external-api.kalshi.com/trade-api/v2/"


def read(route, **params):
    for attempt in range(4):
        if Path("/opt/quant-lab-v2/state/STOP").exists():
            raise SystemExit
        time.sleep(0.28 * 2**attempt)
        try:
            with ur.urlopen(ROOT + route + "?" + up.urlencode(params), timeout=12) as r:
                return json.load(r)
        except OSError:
            if attempt == 3:
                raise


def fetch(row):
    ticker, start, source, _gid = row
    dest = Path("bars", ticker + ".json")
    if dest.exists():
        return
    route = (
        "historical/markets/" if source == "history" else "series/KXNFLGAME/markets/"
    )
    try:
        r = read(
            route + ticker + "/candlesticks",
            start_ts=start - 90 * 60,
            end_ts=start - 10 * 60,
            period_interval=1,
        )
        assert r["candlesticks"]
        dest.write_text(json.dumps(r["candlesticks"]))
    except (AssertionError, ValueError, OSError, KeyError) as e:
        print(ticker, str(e)[:60])


if __name__ == "__main__":
    markets = {}
    for name, route in [("history", "historical/markets"), ("recent", "markets")]:
        data = read(
            route,
            series_ticker="KXNFLGAME",
            limit=1000,
            **({"status": "settled"} if name == "recent" else {}),
        )
        assert not data.get("cursor")
        for m in data["markets"]:
            if m["result"] in ("yes", "no"):
                markets[m["ticker"]] = (name, m["result"])
    rows = []
    for g in csv.DictReader(Path("schedule.csv").read_text().splitlines()):
        if (
            not "2025-09-01" <= g["gameday"] <= "2026-12-14"
            or not g["home_score"]
            or g["home_score"] == g["away_score"]
        ):
            continue
        d = dt.datetime.fromisoformat(g["gameday"] + "T" + g["gametime"]).replace(
            tzinfo=ZoneInfo("America/New_York")
        )
        for a, h in [
            (
                g["away_team"].replace("JAX", "JAC"),
                g["home_team"].replace("JAX", "JAC"),
            ),
            (g["away_team"], g["home_team"]),
            tuple(
                {"JAX": "JAC", "LA": "LAR"}.get(g[k], g[k])
                for k in ("away_team", "home_team")
            ),
        ]:
            ticker = "KXNFLGAME-" + d.strftime("%y%b%d").upper() + a + h + "-" + h
            if ticker in markets:
                name, y = markets[ticker]
                assert (y == "yes") == (int(g["home_score"]) > int(g["away_score"]))
                rows.append((ticker, int(d.timestamp()), name, g["game_id"]))
                break
    print(len(rows), flush=True)
    Path("links.json").write_text(json.dumps(rows))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, rows))
