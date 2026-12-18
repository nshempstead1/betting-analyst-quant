import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from model import forecast


def evaluate():
    logs = pd.read_parquet("player_game_logs.parquet")
    rot = pd.read_parquet("game_rotations.parquet")
    x = pd.read_csv(
        "targets.csv",
        dtype={"player_id": str, "absent": str, "team_id": str, "game_id": str},
        parse_dates=["start", "seen"],
    )
    news = pd.read_csv("timing.csv", dtype=str, parse_dates=["seen"])
    reports = pd.read_parquet("../../nba2027.parquet")
    bets = []
    for (key, ts), g in x.groupby(["key", "ts"]):
        if Path("/opt/quant-lab-v2/state/STOP").exists():
            raise SystemExit
        quotes = Path("bars") / (key + "-" + str(ts) + ".json")
        if not quotes.exists():
            continue
        lookup = {}
        for ticker, t, b, a, v in json.loads(quotes.read_text()):
            if not b or not a:
                continue
            lookup[ticker, t] = float(b), float(a), float(v)
        for team, u in g.groupby("team_id"):
            r = u.iloc[0]
            prev = (
                reports[
                    (reports.game_id == r.game_id)
                    & (reports.team_id == team)
                    & (reports.report_time <= r.seen)
                ]
                .sort_values("report_time")
                .drop_duplicates("player_id", keep="last")
            )
            absent = set(prev[prev.status == "Out"].player_id) | set(
                news[
                    (news.key == key) & (news.team_id == team) & (news.seen <= r.seen)
                ].player_id
            )
            pred = {p["player"]: p for p in forecast(logs, rot, team, r.day, absent)}
            for a in u.itertuples():
                if a.player_id not in pred:
                    continue
                p = pred[a.player_id]
                for delay in [1, 5, 15, 30, 60]:
                    t = math.ceil(ts / 60) * 60 + delay * 60
                    if (a.ticker, t) not in lookup or t > a.start.timestamp() - 300:
                        continue
                    bid, ask, volume = lookup[a.ticker, t]
                    if not (0.02 <= bid < ask <= 0.98 and ask - bid <= 0.100001):
                        continue
                    bets.append(
                        dict(
                            **p,
                            key=key,
                            day=r.day,
                            won=a.won,
                            delay=delay,
                            utc=t,
                            volume=volume,
                            bid=bid,
                            ask=ask,
                        )
                    )
    d = pd.DataFrame(bets)
    assert not d.duplicated(["key", "player", "delay"]).any()
    d.to_csv("private.csv", index=False)
    print(
        len(d),
        d.key.nunique(),
        pd.to_datetime(d.utc.agg(["min", "max"]), unit="s", utc=True),
    )
    return d


def summarize(d):
    rows = []
    for delay, g in d.groupby("delay"):
        for model in ["baseline", "sub", "lineup", "active_lineup"]:
            p = g[model.replace("active_", "")]
            yes = p > (g.ask + g.bid) / 2
            price = np.where(yes, g.ask, 1 - g.bid)

            def cost(extra, price=price):
                a = np.minimum(1, price + extra)
                return a + np.ceil(7 * a * (1 - a) - 1e-10) / 100

            b = g.assign(
                cost=cost(0.01),
                stress=cost(0.03),
                pay=np.where(yes, g.won, 1 - g.won),
                raw=price,
            )
            keep = np.where(yes, p, 1 - p) - b.cost >= 0.05
            if model == "active_lineup":
                keep &= g.volume > 0
            for phase, test in [
                ("early", g.day < "2026-11-20"),
                ("later", g.day >= "2026-11-20"),
            ]:
                v = b[keep & test]
                if v.empty:
                    continue
                by = (
                    v.groupby(["day", "key"])[["pay", "raw", "cost", "stress"]]
                    .mean()
                    .reset_index()
                )
                per = by.groupby("day")[["pay", "cost"]].sum().to_numpy()
                sample = np.random.default_rng(401).integers(
                    len(per), size=(5000, len(per))
                )
                y, c = per[sample].sum(axis=1).T
                lo, hi = np.quantile(y / c - 1, [0.025, 0.975])
                rows.append(
                    dict(
                        model=model,
                        delay=delay,
                        phase=phase,
                        contracts=len(v),
                        games=len(by),
                        dates=len(per),
                        lo=lo,
                        hi=hi,
                        brier=((p[test] - g.won[test]) ** 2).mean(),
                        market_brier=(
                            ((g.ask[test] + g.bid[test]) / 2 - g.won[test]) ** 2
                        ).mean(),
                        **{
                            k: by.pay.sum() / by[k].sum() - 1
                            for k in ["raw", "cost", "stress"]
                        },
                    )
                )
    pd.DataFrame(rows).to_csv("results.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    summarize(evaluate())
