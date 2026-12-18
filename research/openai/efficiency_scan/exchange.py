import json
import sys
from pathlib import Path

import pandas as pd

from games import C
from public import fetch


def events():
    g = pd.read_csv("games.csv")
    ids = (
        pd.read_csv(C / "start_times.csv", dtype={"espn_id": str})
        .query("sport=='NCAAB'")
        .set_index("espn_id")
    )
    pairs = {}
    for r in g.itertuples():
        if r.day < "2026-10-10":
            continue
        dt = pd.Timestamp(r.day).strftime("%y%b%d").upper()
        a, h = r.away_team, r.home_team
        if r.sport == "NCAAB":
            m = ids.loc[r.game_id.split("_")[-1]]
            a, h = m.away, m.home
        for names in [
            (a, h),
            tuple(r.key.split("-")[1:3][i].upper() for i in range(2)),
        ]:
            pairs[r.sport, dt + "".join(names)] = (r, names)
    return pairs


def batch(series):
    pairs = events()
    sport = next(
        (s for s in ["NFL", "NBA", "NHL", "NCAAF"] if series.startswith(s)), "NCAAB"
    )
    rows = []
    for item in json.loads(Path("exchange/" + series + ".json").read_text()):
        k = item["event_ticker"].split("-")[1]
        if (sport, k) not in pairs:
            continue
        game, (_away, home) = pairs[sport, k]
        yes = item["ticker"].split("-")[-1]
        if series.endswith("GAME"):
            if yes != home:
                continue
            assert int(item["result"] == "yes") == int(
                game.home_score > game.away_score
            ), (game.key, k)
        start = int(pd.Timestamp(game.start).timestamp())
        if pd.Timestamp(item["created_time"]).timestamp() > start - 3600:
            continue
        rows.append(
            {
                "ticker": item["ticker"],
                "key": game.key,
                "start": start,
                "won": int(item["result"] == "yes"),
            }
        )
    rows = sorted(rows, key=lambda d: d["start"])
    print(series, len(rows), flush=True)
    out = []
    while rows:
        begin = rows[0]["start"]
        n = sum(1 for r in rows[:70] if r["start"] - begin < 3 * 86400)
        pack = rows[:n]
        rows = rows[n:]
        response = fetch(
            "markets/candlesticks",
            market_tickers=",".join(r["ticker"] for r in pack),
            start_ts=begin - 86400,
            end_ts=pack[-1]["start"] - 3600,
            period_interval=60,
        )
        candles = {i["market_ticker"]: i["candlesticks"] for i in response["markets"]}
        for r in pack:
            for bar in candles.get(r["ticker"], []):
                if not 3600 <= r["start"] - bar["end_period_ts"] <= 86400:
                    continue
                bid = bar["yes_bid"].get("close_dollars")
                ask = bar["yes_ask"].get("close_dollars")
                if bid and ask and 0 < float(bid) < float(ask) < 1:
                    out.append(
                        dict(
                            **r,
                            end=bar["end_period_ts"],
                            bid=float(bid),
                            ask=float(ask),
                            volume=float(bar["volume_fp"]),
                        )
                    )
    pd.DataFrame(out).to_csv("exchange/" + series + ".csv", index=False)
    print(len(out), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        batch(s)
