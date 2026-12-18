import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


def prepare():
    x = (
        pd.read_csv("../news.csv", dtype=str, parse_dates=["start", "report_time"])
        .query("season=='2027'")
        .copy()
    )
    e = pd.read_parquet("../../espn27.parquet").query("status=='out'").copy()
    e = e[
        e.short_comment.str.contains(
            r"ruled out|will not play|won.t play|will miss|out for",
            case=False,
            na=False,
        )
        & ~e.short_comment.str.contains("return to|remainder", case=False, na=False)
    ]
    e["day"] = e.updated_at.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    cols = ["day", "team_id", "player_id"]
    e = e[e.updated_at <= e.fetched_at].sort_values("fetched_at").drop_duplicates(cols)
    x = x.merge(e[cols + ["updated_at", "fetched_at"]], how="left", on=cols)
    x["seen"] = x[["report_time", "fetched_at"]].min(axis=1)
    x["team"] = x.home_team.where(x.team_id == x.home_team_id, x.away_team)
    print(
        "news",
        len(x),
        "ESPN",
        x.fetched_at.notna().sum(),
        "earlier updates",
        (x.updated_at < x.report_time).sum(),
        "earlier observed",
        (x.seen < x.report_time).sum(),
    )
    x.to_csv("timing.csv", index=False)
    x = x.sort_values("seen").drop_duplicates(["key", "team"])
    props = pd.read_csv("../../exchange/NBAPTS.csv")[
        ["ticker", "key", "won"]
    ].drop_duplicates()
    props["team"] = props.ticker.str.split("-").str[2].str[:3]
    names = {
        r["ticker"]: r["title"].split(":")[0]
        for r in json.loads(Path("../../exchange/NBAPTS.json").read_text())
    }
    p = pd.read_parquet("player_seasons.parquet")
    props["name"] = props.ticker.map(names)
    props = props.merge(p[~p.name.duplicated(False)][["name", "player_id"]], on="name")
    z = props.merge(
        x.rename(columns={"ticker": "ml", "player_id": "absent"}), on=["key", "team"]
    )
    z = z[z.absent != z.player_id].copy()
    z["ts"] = z.seen.map(lambda v: int(v.timestamp()))
    z.to_csv("targets.csv", index=False)
    print("target", len(z), z.key.nunique(), flush=True)
    return z


def collect(z):
    Path("bars").mkdir(exist_ok=True)
    for i, (k, g) in enumerate(z.groupby(["key", "ts"])):
        dest = Path("bars") / (k[0] + "-" + str(k[1]) + ".json")
        if dest.exists():
            continue
        a = k[1] // 60 * 60
        end = min(a + 3720, int(g.start.iloc[0].timestamp()) - 300)
        if end <= a:
            continue
        params = urllib.parse.urlencode(
            {
                "market_tickers": ",".join(g.ticker),
                "start_ts": a - 120,
                "end_ts": end,
                "period_interval": 1,
            }
        )
        for attempt in range(5):
            if Path("/opt/quant-lab-v2/state/STOP").exists():
                raise SystemExit
            time.sleep(0.5 * 2**attempt)
            try:
                data = json.load(
                    urllib.request.urlopen(
                        "https://external-api.kalshi.com/trade-api/v2/markets/candlesticks?"
                        + params,
                        timeout=20,
                    )
                )
                rows = [
                    [
                        m["market_ticker"],
                        b["end_period_ts"],
                        b["yes_bid"].get("close_dollars"),
                        b["yes_ask"].get("close_dollars"),
                        b["volume_fp"],
                    ]
                    for m in data["markets"]
                    for b in m["candlesticks"]
                ]
                dest.write_text(json.dumps(rows))
                break
            except OSError:
                if attempt == 4:
                    raise
        if i % 25 == 0:
            print(i, flush=True)


if __name__ == "__main__":
    collect(prepare())
