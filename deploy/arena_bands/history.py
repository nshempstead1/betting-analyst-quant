"""Replay disjoint forecast gaps on archived game lines, using the Arena budget."""

import numpy as np
import pandas as pd

from pricing import D, buy


def run():
    d = pd.read_parquet("../../edge-audit/core/refreshed.parquet")
    assert not d.duplicated(["venue", "key", "kind"]).any()
    assert d.day.max() < "2026-12-17"
    out = []
    for venue, v in d.groupby("venue"):
        pm = venue == "PM prints"
        x = v[v.ask - v.bid <= 0.08000001].copy()
        yes = x.worker > x.mid
        price = np.where(yes, x.ask, 1 - x.bid).round(6)
        x["edge"] = (np.where(yes, x.worker, 1 - x.worker) - price).round(7)
        x["won"] = np.where(yes, x.win, 1 - x.win)
        x["entry"] = np.where(yes, x.exec_ask, 1 - x.exec_bid).round(6)
        x = x[(price >= 0.12) & (price <= 0.88) & (x.edge >= 0)].copy()
        for slip in (0, 1, 3):
            vals = [
                buy(D(str(p)) + D(slip) / 100, w, kalshi=not pm)
                if np.isfinite(p)
                else None
                for p, w in zip(x.entry, x.won)
            ]
            x["cost" + str(slip)] = [float(f["spent"]) if f else np.nan for f in vals]
            x["net" + str(slip)] = [float(f["net"]) if f else np.nan for f in vals]
        for sport in ["All", "NFL", "NBA", "NCAAB", "NCAAF", "NHL"]:
            y = x if sport == "All" else x[x.sport == sport]
            for low, high in [(0, 2), (2, 5), (5, 10), (10, 15), (15, 101), (10, 101)]:
                z = y[(y.edge >= low / 100) & (y.edge < high / 100)]
                b = z.dropna(subset=["cost1"])
                if b.empty:
                    continue
                weeks = (
                    b.groupby(pd.to_datetime(b.day).dt.to_period("W"))[
                        ["net1", "cost1"]
                    ]
                    .sum()
                    .to_numpy()
                )
                lo = hi = None
                if len(weeks) >= 5:
                    net, paid = (
                        weeks[
                            np.random.default_rng(82).integers(
                                0, len(weeks), (3000, len(weeks))
                            )
                        ]
                        .sum(axis=1)
                        .T
                    )
                    lo, hi = np.quantile(net / paid, [0.025, 0.975])
                # At the stress price retain every original pick, with a full-dollar cap.
                stress = b.cost3.fillna(25)
                stressed_net = b.net3.fillna((b.won - 1) * 25)
                out.append(
                    {
                        "venue": venue,
                        "sport": sport,
                        "band": f"{low}–<{high}" if high < 101 else f"{low}+",
                        "signals": len(z),
                        "priced": len(b),
                        "games": b.key.nunique(),
                        "wins": int(b.won.sum()),
                        "raw": b.net0.sum() / b.cost0.sum(),
                        "roi": b.net1.sum() / b.cost1.sum(),
                        "stress": stressed_net.sum() / stress.sum(),
                        "lo": lo,
                        "hi": hi,
                        "first": b.day.min(),
                        "last": b.day.max(),
                    }
                )
    r = pd.DataFrame(out)
    r.to_csv("history.csv", index=False, float_format="%.7f")
    r.to_json("history.json", orient="records", double_precision=7)
    print(r.query("sport=='All' or band=='10+'").round(3).to_string(index=False))


if __name__ == "__main__":
    run()
