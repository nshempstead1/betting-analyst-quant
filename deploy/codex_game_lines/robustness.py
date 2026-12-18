import numpy as np
import pandas as pd

from study import costs, evaluate


def audit(d):
    d = d[(d.sport == "NFL") & (d.kind == "ml") & (d.venue == "PM prints")].copy()
    rows = []
    for label in ["standard", "six_hours"]:
        x = d.copy()
        if label == "six_hours":
            x = x[(x.q360 >= 1) & x.p360.between(0.02, 0.98)].copy()
            assert (x.start - x.t360).dt.total_seconds().between(21600, 23399).all()
            x["mid"] = x["ask"] = x["bid"] = x.p360
            x["exec_ask"] = x["exec_bid"] = x.p60
            x["agreement"] = np.median(x[["worker", "hybrid", "mid"]], axis=1)
        for method in ["worker", "ridge", "hybrid", "agreement"]:
            for period in ["2025", "2026", "all"]:
                z = x if period == "all" else x[x.day.str.startswith(period)]
                r = evaluate(z, method, period, "NFL", "ml")
                yes = z[method] > z.mid
                price = np.where(yes, z.mid, 1 - z.mid)
                later = np.where(yes, z.exec_ask, 1 - z.exec_bid)
                paid = costs(later, 0.0695, 0.01)
                use = (
                    np.where(yes, z[method], 1 - z[method]) - costs(price, 0.0695, 0)
                    >= 0.02 - 1e-10
                ) & (paid < 1)
                b = pd.DataFrame(
                    {
                        "week": pd.to_datetime(z.day).dt.to_period("W"),
                        "net": np.where(yes, z.win, 1 - z.win) - paid,
                        "paid": paid,
                        "move": later - price,
                    }
                )[use]
                assert len(b) == r["n"] and np.isclose(b.net.sum(), r["net"])
                byweek = b.groupby("week")[["net", "paid"]].sum()
                rest = byweek.drop(byweek.net.idxmax()).sum()
                r.update(
                    window=label,
                    without_best_week=rest.net / rest.paid,
                    move=b.move.mean(),
                )
                rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    r = audit(pd.read_parquet("predictions.parquet"))
    r.to_csv("nfl_checks.csv", index=False, float_format="%.7f")
    print(
        r.query("method in ['worker','agreement','hybrid']")[
            [
                "method",
                "window",
                "phase",
                "n",
                "roi",
                "stress",
                "without_best_week",
                "move",
                "lo",
                "hi",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
