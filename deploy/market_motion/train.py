"""Once-per-period market-relative fits. No tuning on evaluation dates."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingRegressor

from features import SPORTS
from pricing import D, buy

BASE = ["fav", "tail", "width", "quote_age"]
TAPE = [
    "move90",
    "move75",
    "move65",
    "range90",
    "range65",
    "n90",
    "changes90",
    "volume90",
    "volume65",
    "pressure",
    "traded",
    "reversal",
    "widthmove",
]
TEAMS = [
    "hybrid_gap",
    "disagree",
    "strength",
    "experience",
    "absent",
    "goalie",
    "qb",
    "matchup",
    "rest",
    "neutral_site",
]
CROSS = ["external", "trend", "age", "known", "liquidity"]
METHODS = ["worker", "motion", "matchups", "combined", "trees", "cross", "conservative"]


def design(a, b, cols):
    scale = a[cols].std().replace(0, 1)
    mean = a[cols].mean()

    def design_one(x):
        features = ((x[cols] - mean) / scale).clip(-3, 3).fillna(0).to_numpy(float)
        groups = np.array([(x.sport == s).astype(float) for s in SPORTS]).T
        return np.column_stack(
            [
                np.ones(len(x)),
                features,
                groups,
                groups * (x.mid60.to_numpy()[:, None] - 0.5) * 4,
            ]
        )

    return design_one(a), design_one(b)


def forecast(a, b):
    assert max(a.day) < min(b.day)
    y = a.win.to_numpy()
    mid = a.mid60.to_numpy()
    out = b.copy()
    for name, cols in [
        ("motion", BASE + TAPE + CROSS),
        ("matchups", BASE + TEAMS),
        ("combined", BASE + TAPE + CROSS + TEAMS),
    ]:
        u, v = design(a, b, cols)

        def loss(beta, u=u):
            l = logit(mid) + u @ beta
            return (np.logaddexp(0, l) - y * l).mean() + 0.20 * (beta @ beta), u.T @ (
                expit(l) - y
            ) / len(y) + 0.40 * beta

        fit = minimize(loss, np.zeros(u.shape[1]), jac=True, method="L-BFGS-B")
        assert fit.success
        out[name] = expit(logit(b.mid60) + v @ fit.x)
    tree = HistGradientBoostingRegressor(
        max_leaf_nodes=4,
        max_iter=35,
        learning_rate=0.035,
        min_samples_leaf=70,
        l2_regularization=25,
        early_stopping=False,
        random_state=91,
    )
    out["trees"] = (b.mid60 + tree.fit(u, y - mid).predict(v)).clip(0.005, 0.995)
    out["cross"] = b.p60.fillna(b.mid60)
    out["conservative"] = np.median(
        np.column_stack([out.combined, out.trees, b.mid60]), axis=1
    )
    return out


def grade(x, m):
    yes = x[m] > x.mid60
    fair = np.where(yes, x[m], 1 - x[m])
    price = np.where(yes, x.ask60, 1 - x.bid60).round(6)
    # 2 cents after gross fee at the decision quote. Do not select using later data.
    fee = np.array(
        [
            float(
                buy(p, True, kalshi=True)["fee"] / buy(p, True, kalshi=True)["quantity"]
            )
            for p in price
        ]
    )
    flag = (fair - price - fee >= 0.02 - 1e-9) & (price >= 0.12) & (price <= 0.88)
    y = np.where(yes, x.win, 1 - x.win)
    v = x[["sport", "kind", "day", "game_id", "period"]].copy()
    v["error"] = (x[m] - x.win) ** 2 - (x.mid60 - x.win) ** 2
    v["signal"] = flag
    later = np.where(yes, x.ask59, 1 - x.bid59).round(6)
    v["observed"] = flag & np.isfinite(later)
    v["priced"] = v.observed & (later <= price + 0.010001)
    v["close_move"] = (
        np.where(yes, (x.bid15 + x.ask15) / 2, 1 - (x.bid15 + x.ask15) / 2) - later
    )
    for label, delta in [("base", 0), ("stress", 0.02)]:
        entries = [
            buy(D(str(round(p + delta, 6))), w, kalshi=True) if ok else None
            for p, w, ok in zip(later, y, v.priced)
        ]
        v[label + "cost"] = [float(t["spent"]) if t else 0 for t in entries]
        v[label + "net"] = [float(t["net"]) if t else 0 for t in entries]
    v["method"] = m
    return v


def summarize(g):
    b = g[g.priced]
    r = {
        "lines": len(g),
        "signals": int(g.signal.sum()),
        "observed": int(g.observed.sum()),
        "priced": len(b),
        "games": b.game_id.nunique(),
        "brier_gap": g.error.mean(),
        "movement": b.close_move.mean(),
        "moves": b.close_move.count(),
    }
    if b.empty:
        return r
    r.update(
        net=b.basenet.sum(),
        roi=b.basenet.sum() / b.basecost.sum(),
        stress=b.stressnet.sum() / b.stresscost.sum(),
    )
    blocks = b.groupby("day")[["basenet", "basecost"]].sum().to_numpy()
    if len(blocks) >= 5:
        net, c = (
            blocks[
                np.random.default_rng(31).integers(0, len(blocks), (3000, len(blocks)))
            ]
            .sum(1)
            .T
        )
        r["lo"], r["hi"] = np.quantile(net / c, [0.025, 0.975])
    return r


def main():
    x = pd.read_parquet("inputs.parquet")
    forecasts = []
    for period, first, end in [
        ("November", "2026-11-15", "2026-12-01"),
        ("December", "2026-12-01", "2026-12-15"),
    ]:
        for k, g in x.groupby("kind"):
            train = g[
                pd.to_datetime(g.day) < pd.Timestamp(first) - pd.Timedelta(days=2)
            ]
            test = g[(g.day >= first) & (g.day < end)]
            print(period, k, len(train), len(test), flush=True)
            assert len(train) >= 100
            forecasts.append(forecast(train, test).assign(period=period))
    f = pd.concat(forecasts, ignore_index=True)
    assert not f.duplicated(["game_id", "kind"]).any()
    f.to_parquet("forecast.parquet")
    grades = pd.concat([grade(f, m) for m in METHODS])
    grades.to_parquet("graded.parquet")
    rows = []
    for (period, method), g in grades.groupby(["period", "method"]):
        for sport in ["All", *SPORTS]:
            for kind in ["all", "ml", "spread", "total"]:
                sub = g if sport == "All" else g[g.sport == sport]
                if kind != "all":
                    sub = sub[sub.kind == kind]
                if len(sub):
                    rows.append(
                        dict(
                            period=period,
                            method=method,
                            sport=sport,
                            kind=kind,
                            **summarize(sub),
                        )
                    )
    r = pd.DataFrame(rows)
    r.to_csv("scores.csv", index=False, float_format="%.7f")
    r.to_json("scores.json", orient="records", double_precision=7)
    print(r.query('sport=="All" and kind=="all"').round(4).to_string(index=False))


if __name__ == "__main__":
    main()
