"""Minute-aligned event study with one prospective selection per game per rule."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DELAYS = [1, 5, 15, 30, 60]


def panel():
    d = pd.read_csv("events.csv").sort_values("ts").drop_duplicates("ticker")
    rows = []
    for r in d.itertuples():
        f = Path("bars") / (r.ticker + ".json")
        if not f.exists():
            raise ValueError(r.ticker)
        for stamp, bid, ask, vol in json.loads(f.read_text()):
            k = (stamp - r.ts) / 60
            if (
                not bid
                or not ask
                or k not in [-60, -30, -15, -5, -1, 0, *DELAYS]
                or stamp > r.start - 300
            ):
                continue
            b, a = float(bid), float(ask)
            if 0 < b < a < 1 and a - b <= 0.100001:
                rows.append(
                    {
                        "ticker": r.ticker,
                        "k": int(k),
                        "bid": b,
                        "ask": a,
                        "mid": (b + a) / 2,
                        "vol": float(vol),
                        "utc": stamp,
                    }
                )
    q = pd.DataFrame(rows).drop_duplicates(["ticker", "k"])
    print(
        "quotes",
        q.ticker.nunique(),
        pd.to_datetime(q.utc.agg(["min", "max"]), unit="s", utc=True),
    )
    m = q.pivot(index="ticker", columns="k", values="mid")
    return d.set_index("ticker").join(m), q


def costs(price, slip):
    p = np.minimum(1, price + slip)
    return p + np.ceil(7 * p * (1 - p) - 1e-10) / 100


def measure(x, side):
    s = side > 0
    price = np.where(s, x.ask, 1 - x.bid)
    w = np.where(s, x.won, 1 - x.won)
    c = costs(price, 0.01)
    ok = (c < 1) & (side != 0) & np.isfinite(side)
    z = pd.DataFrame(
        {"day": x.day, "pay": w, "cost": c, "raw": price, "stress": costs(price, 0.03)}
    )[ok]
    if not len(z):
        return {"n": 0}
    assert z.index.is_unique
    a = {"n": len(z), "wins": z.pay.sum(), "net": (z.pay - z.cost).sum()}
    for field in ("raw", "cost", "stress"):
        a[field] = z.pay.sum() / z[field].sum() - 1
    b = z.groupby(pd.to_datetime(z.day).dt.to_period("W"))[["pay", "cost"]].sum()
    n = len(b)
    a["weeks"] = n
    a["positive_weeks"] = (b.pay > b.cost).sum()
    if n > 2:
        se = (b.pay - (1 + a["cost"]) * b.cost).std() * np.sqrt(n) / z.cost.sum()
        if se > 0:
            gap = t.ppf(0.975, n - 1) * se
            a.update(
                lo=a["cost"] - gap, hi=a["cost"] + gap, p=t.sf(a["cost"] / se, n - 1)
            )
    return a


def win_model(d, features):
    from scipy.optimize import minimize
    from scipy.special import expit, logit

    train = d[d.complete & (d.phase == "early")].dropna(subset=[-1])
    scale = StandardScaler(with_mean=False).fit(train[features])
    x = scale.transform(train[features])

    def objective(beta):
        logits = logit(train[-1].to_numpy()) + x @ beta
        return np.sum(np.logaddexp(0, logits) - train.won.to_numpy() * logits) + 100 * (
            beta @ beta
        )

    fit = minimize(objective, np.zeros(len(features)))
    assert fit.success or np.linalg.norm(fit.jac) < 0.001
    return expit(logit(d[-1]) + scale.transform(d[features]) @ fit.x)


def study():
    d, q = panel()
    d["phase"] = np.where(d.season < 2027, "early", "later")
    print(d.groupby("phase").complete.agg(["size", "sum"]))
    # Signed home price response to a net away absence. Freeze on earlier seasons.
    features = ["count", "regular", "minutes", "loss"]
    u = d[d.complete].dropna(subset=[-1, 15])
    train = u[u.phase == "early"]
    model = make_pipeline(
        StandardScaler(with_mean=False), Ridge(alpha=40, fit_intercept=False)
    )
    model.fit(train[features], train[15] - train[-1])
    d["forecast"] = d[-1] + model.predict(d[features])
    print("train", len(train), model[-1].coef_)
    d["fair"] = win_model(d, features)
    results = []
    moves = []
    accuracy = []
    paired = []
    for phase, g in d.groupby("phase"):
        v = g[g.complete].dropna(subset=[-1, 15])
        accuracy.append(
            {
                "phase": phase,
                "n": len(v),
                "flat_mae": abs(v[15] - v[-1]).mean(),
                "model_mae": abs(v[15] - v.forecast).mean(),
            }
        )
        for cohort, subset in [
            ("available", g),
            ("same_games", g.dropna(subset=[-60, -30, -15, -5, -1, 0, *DELAYS])),
        ]:
            for k in [-60, -30, -15, -5, 0, *DELAYS]:
                a = subset[subset["count"] != 0].dropna(subset=[-1, k])
                change = (a[k] - a[-1]) * np.sign(a["count"])
                if cohort == "same_games" and k > 0:
                    matched = a.join(q[q.k == k].set_index("ticker"), how="inner")
                    paired.append(
                        dict(
                            phase=phase, minute=k, **measure(matched, matched["count"])
                        )
                    )
                moves.append(
                    {
                        "positive": (change > 1e-9).mean(),
                        "negative": (change < -1e-9).mean(),
                        "flat": (abs(change) <= 1e-9).mean(),
                        "phase": phase,
                        "cohort": cohort,
                        "minute": k,
                        "n": len(a),
                        "move_cents": 100 * change.mean(),
                        "se_cents": 100 * change.sem(),
                        "median_cents": 100 * change.median(),
                    }
                )
        for k in DELAYS:
            a = g.join(q[q.k == k].set_index("ticker"), how="inner")
            raw = a.forecast - a.mid
            # Admit only forecast advantage over the purchase side including fees.
            signal = np.where(
                raw > 0,
                a.forecast - costs(a.ask, 0.01),
                1 - a.forecast - costs(1 - a.bid, 0.01),
            )
            expected = d.fair.reindex(a.index)
            edge = np.where(
                expected > a.mid,
                expected - costs(a.ask, 0.01),
                1 - expected - costs(1 - a.bid, 0.01),
            )
            for name, side in [
                ("outcome", (expected - a.mid).where(a.complete & (edge > 0))),
                ("count", a["count"]),
                ("regular", a.regular.where(a.complete)),
                ("replacement", a.loss.where(a.complete)),
                ("reaction", raw.where(a.complete & (signal > 0))),
                ("active_count", a["count"].where(a.vol > 0)),
            ]:
                results.append(
                    dict(phase=phase, minute=k, rule=name, **measure(a, side))
                )
    pd.DataFrame(paired).to_csv("paired.csv", index=False, float_format="%.7f")
    out = pd.DataFrame(results)
    out["adjusted"] = (len(out) * out.p).clip(upper=1)
    out.to_csv("returns.csv", index=False, float_format="%.7f")
    pd.DataFrame(moves).to_csv("response.csv", index=False, float_format="%.7f")
    pd.DataFrame(accuracy).to_csv("accuracy.csv", index=False, float_format="%.7f")
    p = (
        pd.read_csv("players.csv")
        .sort_values("ts")
        .drop_duplicates(["ticker", "team", "player"])
    )
    errors = []
    for phase, g in p.groupby(np.where(p.season < 2027, "early", "later")):
        for metric in ["min", "pts", "reb", "ast"]:
            y = g[metric + "_actual"]
            errors.append(
                dict(
                    phase=phase,
                    metric=metric,
                    n=len(g),
                    games=g.ticker.nunique(),
                    **{
                        k: abs(y - g[metric + "_" + k]).mean()
                        for k in ["naive", "replacement"]
                    },
                )
            )
    pd.DataFrame(errors).to_csv("errors.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    study()
