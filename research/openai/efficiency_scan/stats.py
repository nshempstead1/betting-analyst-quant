"""Group contract P/L by event, split by calendar and infer with week clusters."""

import numpy as np
import pandas as pd
from scipy.stats import t


def analyze(ledger):
    assert np.isfinite(ledger[["cost", "won", "stress"]]).all().all()
    assert ledger.won.isin([0, 1]).all() and (ledger.stress >= ledger.cost - 1e-9).all()
    data = ledger.groupby(["venue", "sport", "rule", "day", "key"], as_index=False).agg(
        cost=("cost", "mean"),
        won=("won", "mean"),
        stress=("stress", "mean"),
        contracts=("won", "size"),
    )
    data["week"] = pd.to_datetime(data.day).dt.to_period("W")

    def split(day):
        days = sorted(set(day))
        return days[int(0.6 * len(days))]

    data["cut"] = data.groupby(["venue", "sport"]).day.transform(split)
    rows = []
    for (venue, sport, rule), d in data.groupby(["venue", "sport", "rule"]):
        x = {
            "venue": venue,
            "sport": sport,
            "rule": rule,
            "cut": d.cut.iloc[0],
            "contracts": d.contracts.sum(),
        }
        for key, b in [
            ("early", d[d.day < d.cut]),
            ("late", d[d.day >= d.cut]),
            ("all", d),
        ]:
            cost = b.cost.sum()
            x[key + "_n"] = len(b)
            if not len(b):
                continue
            roi = b.won.sum() / cost - 1
            x[key] = roi
            x[key + "_stress"] = b.won.sum() / b.stress.sum() - 1
            if key == "late":
                group = b.groupby("week")[["cost", "won"]].sum()
                k = len(group)
                x["weeks"] = k
                x["net"] = b.won.sum() - cost
                if len(b) > 1:
                    x["worst_leave_one_out"] = (
                        (b.won.sum() - b.won) / (cost - b.cost) - 1
                    ).min()
                if k >= 3:
                    se = (
                        (group.won - (1 + roi) * group.cost).std() * np.sqrt(k)
                    ) / cost
                    if se > 1e-10:
                        x.update(
                            lo=roi - t.ppf(0.975, k - 1) * se,
                            hi=roi + t.ppf(0.975, k - 1) * se,
                            p=t.sf(roi / se, k - 1),
                        )
        rows.append(x)
    r = pd.DataFrame(rows)
    for col in ("early", "early_stress", "p", "weeks"):
        if col not in r:
            r[col] = np.nan
    r["adjusted"] = (r.p * len(r)).clip(upper=1)
    r["repeat"] = (r.early > 0) & (r.late > 0)
    r["robust"] = (
        (r.venue == "quote")
        & r["repeat"]
        & (r.late_stress > 0)
        & (r.early_stress > 0)
        & (r.late_n >= 50)
        & (r.early_n >= 50)
        & (r.weeks >= 8)
        & (r.adjusted < 0.05)
    )
    return r


if __name__ == "__main__":
    r = analyze(pd.read_csv("ledger.csv"))
    r.to_csv("screen.csv", index=False, float_format="%.7f")
    print(len(r), r["repeat"].sum(), r.robust.sum())
    cols = [
        "venue",
        "sport",
        "rule",
        "early_n",
        "early",
        "late_n",
        "late",
        "late_stress",
        "lo",
        "hi",
        "adjusted",
    ]
    print(
        r[r["repeat"]]
        .sort_values("late_n", ascending=False)[cols]
        .round(3)
        .to_string(index=False)
    )
    print(r[r.late_n >= 50].nsmallest(5, "p")[cols].round(3).to_string(index=False))
