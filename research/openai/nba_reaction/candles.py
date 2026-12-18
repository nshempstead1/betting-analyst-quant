import concurrent.futures
import json
from pathlib import Path

import pandas as pd

from public import fetch


def download(item):
    t, x = item
    f = Path("bars") / (t + ".json")
    if f.exists():
        return
    start = int(x.start.iloc[0].timestamp())
    a = int(x.report_time.min().timestamp()) - 3660
    b = min(start - 60, int(x.report_time.max().timestamp()) + 7260)
    old = t in archive
    endpoint = (
        ("historical/markets/" if old else "series/KXNBAGAME/markets/")
        + t
        + "/candlesticks"
    )
    try:
        result = []
        for lo in range(a, b, 60000):
            bars = fetch(
                endpoint, start_ts=lo, end_ts=min(b, lo + 60000), period_interval=1
            )["candlesticks"]
            for r in bars:
                suffix = "" if old else "_dollars"
                result.append(
                    [
                        r["end_period_ts"],
                        r["yes_bid"].get("close" + suffix),
                        r["yes_ask"].get("close" + suffix),
                        r.get("volume" if old else "volume_fp"),
                    ]
                )
        f.write_text(json.dumps(result))
    except (OSError, ValueError, KeyError) as e:
        print(t, str(e)[:90], flush=True)


if __name__ == "__main__":
    Path("bars").mkdir(exist_ok=True)
    archive = {r["ticker"] for r in json.loads(Path("extended.json").read_text())}
    g = pd.read_csv("news.csv", parse_dates=["start", "report_time"])
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for i, _ in enumerate(pool.map(download, g.groupby("ticker"))):
            if i % 50 == 0:
                print(i, flush=True)
