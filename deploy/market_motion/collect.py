"""Public historical quotes, no trading client."""

import json
import time
import urllib.parse as up
import urllib.request as ur
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd


def get(path, **params):
    for i in range(4):
        if Path("/opt/quant-lab-v2/state/STOP").exists():
            raise SystemExit
        time.sleep(0.36 * 2**i)
        try:
            with ur.urlopen(
                "https://external-api.kalshi.com/trade-api/v2/"
                + path
                + "?"
                + up.urlencode(params),
                timeout=18,
            ) as resp:
                return json.load(resp)
        except OSError:
            if i == 3:
                raise


def fetch(pack):
    try:
        t0 = pack[0][1]
        t1 = pack[-1][1]
        params = {
            "start_ts": t0 - 91 * 60,
            "end_ts": t1 - 14 * 60,
            "period_interval": 1,
        }
        if t0 < cut:
            ticker = pack[0][0]
            res = {
                ticker: get("historical/markets/" + ticker + "/candlesticks", **params)[
                    "candlesticks"
                ]
            }
        else:
            res = {
                r["market_ticker"]: r["candlesticks"]
                for r in get(
                    "markets/candlesticks",
                    market_tickers=",".join(t for t, s in pack),
                    **params,
                )["markets"]
            }
        for t, s in pack:
            bars = {}
            for b in res.get(t, []):
                lag = (s - b["end_period_ts"]) / 60
                if 14 <= lag <= 90:

                    def c(side, b=b):
                        return b[side].get("close_dollars") or b[side].get("close")

                    bars[str(int(lag))] = [
                        c("yes_bid"),
                        c("yes_ask"),
                        b.get("volume_fp", b.get("volume")),
                    ]
            if bars:
                Path("bars/" + t + ".json").write_text(json.dumps(bars))
    except (OSError, KeyError, ValueError) as e:
        print(str(e)[:65], len(pack), flush=True)


if __name__ == "__main__":
    x = (
        pd.read_parquet("../core/refreshed.parquet")
        .query('venue=="Kalshi quotes"')
        .sort_values("start")
    )
    cut = int(pd.Timestamp(get("historical/cutoff")["market_settled_ts"]).timestamp())
    newer = []
    older = []
    for r in x.itertuples():
        if Path("bars/" + r.ticker + ".json").exists():
            continue
        t = int(r.start.timestamp())
        if t < cut:
            older.append([(r.ticker, t)])
            continue
        if not newer or len(newer[-1]) >= 47 or t - newer[-1][0][1] > 3600:
            newer.append([])
        newer[-1].append((r.ticker, t))
    print(len(newer), len(older), flush=True)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, newer + older))
