import json
import time
from pathlib import Path

import pandas as pd

from public import fetch


def download(lg, kind, targets):
    path = Path("alt") / ("KX" + lg + kind + ".json")
    target = path.with_suffix(".csv")
    if target.exists():
        return
    if not path.exists():
        return
    data = pd.DataFrame(json.loads(path.read_text()))
    if data.empty:
        return
    if kind == "SPREAD":
        data["order"] = data.line.abs()
        data = data.sort_values(["order", "ticker"]).drop_duplicates("key")
        extra = pd.DataFrame(json.loads(path.read_text()))
        extra = extra[extra.line.abs() >= targets[0]]
        extra = extra.loc[extra.line.abs().groupby(extra.key).idxmin()]
        data = pd.concat([data, extra]).drop_duplicates("ticker")
    else:
        data = pd.concat(
            [
                data.loc[(data.line - k).abs().groupby(data.key).idxmin()]
                for k in targets
            ]
        ).drop_duplicates("ticker")
    rows = data.sort_values("start").to_dict("records")
    print(lg, kind, len(rows), flush=True)
    out = []
    while rows:
        begin = rows[0]["start"]
        n = sum(1 for r in rows[:80] if r["start"] - begin < 4 * 86400)
        pack = rows[:n]
        rows = rows[n:]
        response = fetch(
            "markets/candlesticks",
            market_tickers=",".join(r["ticker"] for r in pack),
            start_ts=begin - 7200,
            end_ts=pack[-1]["start"] - 3600,
            period_interval=60,
        )
        candles = {i["market_ticker"]: i["candlesticks"] for i in response["markets"]}
        for r in pack:
            for bar in candles.get(r["ticker"], []):
                if not 3600 <= r["start"] - bar["end_period_ts"] < 7200:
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
    pd.DataFrame(out).to_csv(target, index=False)
    print("quoted", len(out), flush=True)


if __name__ == "__main__":
    for _ in range(150):
        for league, (k, a, b) in {
            "NBA": (7, 218, 238),
            "NHL": (2, 5, 7),
            "NFL": (7, 39, 51),
            "NCAAF": (10, 42, 62),
            "NCAAMB": (8, 135, 155),
        }.items():
            for kind, tgt in [("SPREAD", [k]), ("TOTAL", [a, b])]:
                download(league, kind, tgt)
        if len(list(Path("alt").glob("*.csv"))) >= 10:
            break
        time.sleep(2)
