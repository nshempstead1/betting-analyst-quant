"""Separate indicative sportsbook odds from exchange quotes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit


def implied(m):
    return np.where(m > 0, 100 / (100 + m), -m / (100 - m))


def books(d):
    x = d.dropna(subset=["away_moneyline", "home_moneyline"]).copy()
    x["ask"] = implied(x.away_moneyline)
    x["home"] = implied(x.home_moneyline)
    x["mid"] = x.ask / (x.ask + x.home)
    x["later"] = x.ask
    x["later_home"] = x.home
    return x


def quote(bar):
    a, b = [
        float(
            bar["yes_" + side].get("close_dollars")
            or bar["yes_" + side].get("close")
            or 0
        )
        for side in ("ask", "bid")
    ]
    return (1 - b, a) if 0.01 <= b < a <= 0.99 else None


def market(d):
    rows = []
    for ticker, start, source, gid in json.loads(Path("links.json").read_text()):
        path = Path("bars", ticker + ".json")
        if not path.exists():
            continue
        bars = {
            start - int(b["end_period_ts"]): b for b in json.loads(path.read_text())
        }
        if 3600 not in bars:
            continue
        q = quote(bars[3600])
        if not q or sum(q) > 1.100001:
            continue
        after = quote(bars[3540]) if 3540 in bars else None
        rows.append((gid, *q, *(after or (np.nan, np.nan))))
    x = pd.DataFrame(
        rows, columns=["game_id", "ask", "home", "later", "later_home"]
    ).merge(d, validate="1:1", on="game_id")
    x["mid"] = (1 + x.ask - x.home) / 2
    return x


def offset(x, prior):
    # Prior seasons only. Market log odds are the baseline.
    def features(d):
        return np.column_stack(
            [
                np.ones(len(d)),
                logit(d.mid),
                logit(d.form) - logit(d.mid),
                logit(d.elo) - logit(d.mid),
            ]
        )

    a = features(prior)

    def loss(w):
        p = logit(prior.mid.to_numpy()) + a @ w
        return np.sum(np.logaddexp(0, p) - prior.win.to_numpy() * p) + 20 * (w @ w)

    fit = minimize(loss, np.zeros(4), method="L-BFGS-B")
    assert fit.success
    return expit(logit(x.mid) + features(x) @ fit.x)


def cost(p, rate=7):
    return p + np.ceil(rate * p * (1 - p) - 1e-9) / 100


def score(x, col, exchange, pm=False):
    x = x.dropna(subset=[col]).copy()
    p = x[col].to_numpy()
    yes = p > x.mid.to_numpy()
    paid = np.where(yes, x.ask, x.home)
    fair = np.where(yes, p, 1 - p)
    y = np.where(yes, x.win, 1 - x.win)
    price = np.where(yes, x.later, x.later_home)
    decision = cost(paid, 6.95 if pm else 7) if exchange else paid
    signal = fair - decision >= 0.02 - 1e-9
    base = (
        cost(np.minimum(price + 0.01, 1), 6.95)
        if pm
        else cost(price)
        if exchange
        else price
    )
    stress = (
        cost(np.minimum(1, price + 0.03), 6.95 if pm else 7)
        if exchange
        else np.minimum(1, price + 0.03)
    )
    use = signal & (base < 1)
    b = pd.DataFrame(
        {
            "day": x.gameday.to_numpy()[use],
            "paid": base[use],
            "stress": stress[use],
            "win": y[use],
        }
    )
    r = {
        "model": col,
        "lines": len(x),
        "signals": signal.sum(),
        "priced": use.sum(),
        "brier_gap": np.mean((p - x.win) ** 2 - (x.mid - x.win) ** 2),
    }
    if len(b):
        r.update(
            roi=b.win.sum() / b.paid.sum() - 1, stress=b.win.sum() / b.stress.sum() - 1
        )
        weeks = (
            b.groupby(pd.to_datetime(b.day).dt.to_period("W"))[["paid", "win"]]
            .sum()
            .to_numpy()
        )
        if len(weeks) > 4:
            sample = np.random.default_rng(42).integers(
                0, len(weeks), (3000, len(weeks))
            )
            c, v = weeks[sample].sum(axis=1).T
            r["lo"], r["hi"] = np.quantile(v / c - 1, [0.025, 0.975])
    return r


def main():
    d = pd.read_csv("games.csv")
    b = books(d)
    m = market(d)
    out = []
    for venue, x in [("Sportsbook", b), ("Kalshi", m)]:
        for season, g in x.groupby("season"):
            if season >= 2011:
                x.loc[g.index, "correction"] = offset(g, b[b.season < season])
        x["agreement"] = np.median(x[["mid", "codex", "form"]].to_numpy(), axis=1)
        for yr, v in [("all", x), *list(x.groupby("season"))]:
            for col in ["codex", "form", "elo", "ensemble", "agreement", "correction"]:
                if v[col].notna().any():
                    out.append(
                        dict(venue=venue, season=yr, **score(v, col, venue == "Kalshi"))
                    )
    r = pd.DataFrame(out)
    r.to_csv("nfl.csv", index=False, float_format="%.7f")
    print(
        r[(r.season == "all") | ((r.venue == "Kalshi") & (r.model == "codex"))]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
