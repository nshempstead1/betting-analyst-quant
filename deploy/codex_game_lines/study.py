"""Walk-forward game-line study. Private inputs, aggregate outputs only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

SPORTS = ["NFL", "NCAAF", "NBA", "NHL", "NCAAB"]
METHODS = ["worker", "blend", "learned", "archived"]
UPDATED = {"NBA", "NFL"}


def games(refresh=False):
    d = pd.read_csv("../games.csv", dtype={"game_id": str}).drop(columns="p")
    d.start = pd.to_datetime(d.start, utc=True)
    out = []
    for s in SPORTS:
        odds = pd.read_csv(
            "current/" + s + ".csv"
            if refresh and s in UPDATED
            else "../../r3/results/" + s + "/openai.csv",
            dtype={"game_id": str},
        )
        g = d[d.sport == s].merge(
            odds[["game_id", "prob_final_hybrid"]], validate="1:1"
        )
        g["away"] = 1 - g.prob_final_hybrid
        out.append(g)
    return pd.concat(out, ignore_index=True)


def closest(x):
    # Choose one line per game at decision time, before examining later quotes.
    x = x.copy()
    x["distance"] = abs(x.mid - 0.5)
    return x.sort_values(["distance", "slug"]).drop_duplicates(["key", "kind"])


def trades(g):
    d = pd.concat(
        [pd.read_parquet("../" + name + ".parquet") for name in ["quotes", "totals"]]
    )
    d = d.drop(columns="start").merge(g, on=["sport", "key"], validate="m:1")
    d = d[d.p60.between(0.02, 0.98) & (d.q60 >= 1)].copy()
    assert (
        (d.start - d.t60).dt.total_seconds().between(3600, 5400, inclusive="left").all()
    )
    d["mid"] = d.p60
    d = closest(d)
    d["venue"] = "PM prints"
    d["bid"] = d["ask"] = d.mid
    d["entry"] = d.p15.where((d.q15 >= 1) & d.p15.between(0.01, 0.99))
    assert (
        (d.start - d.t15)[d.entry.notna()]
        .dt.total_seconds()
        .between(900, 2700, inclusive="left")
        .all()
    )
    d["exec_bid"] = d["exec_ask"] = d.entry
    d["volume"] = d.q60
    d["win"] = np.select(
        [d.kind == "ml", d.kind == "spread"],
        [d.away_score > d.home_score, d.away_score + d.line > d.home_score],
        default=d.away_score + d.home_score > d.line,
    ).astype(int)
    return d


def quotes(g):
    out = []
    for kind in ["ml", "spread", "total"]:
        fs = (
            Path("../exchange").glob("*GAME.csv")
            if kind == "ml"
            else Path("../alt").glob("*" + kind.upper() + ".csv")
        )
        for f in sorted(fs):
            x = pd.read_csv(f)
            x = x[
                (x.start - x.end).between(3600, 7199)
                & (x.ask - x.bid <= 0.100001)
                & (x.bid >= 0.02)
                & (x.ask <= 0.98)
                & (x.ask > x.bid)
            ].copy()
            x["kind"] = kind
            x["slug"] = x.ticker
            x["mid"] = (x.ask + x.bid) / 2
            if kind == "ml":
                x["line"] = 0.0
            x = closest(x)
            x = x.drop(columns="start").merge(g, on="key", validate="1:1")
            assert (
                (x.start - pd.to_datetime(x.end, unit="s", utc=True))
                .dt.total_seconds()
                .between(3600, 7199)
            ).all()
            # Normalize home-win and home-favorite contracts to the away side.
            invert = (kind == "ml") | ((kind == "spread") & (x.line > 0))
            x["win"] = np.where(invert, 1 - x.won, x.won)
            x["bid"], x["ask"] = (
                np.where(invert, 1 - x.ask, x.bid),
                np.where(invert, 1 - x.bid, x.ask),
            )
            x["mid"] = (x.ask + x.bid) / 2
            x["exec_bid"] = x.bid
            x["exec_ask"] = x.ask
            assert (
                x.win
                == np.select(
                    [x.kind == "ml", x.kind == "spread"],
                    [x.away_score > x.home_score, x.away_score + x.line > x.home_score],
                    default=x.away_score + x.home_score > x.line,
                )
            ).all()
            out.append(x)
    d = pd.concat(out, ignore_index=True)
    d["venue"] = "Kalshi quotes"
    return d


def attach(d, refresh=False):
    pred = pd.concat(
        [
            pd.read_parquet(
                ("current/" if refresh and s in UPDATED else "") + s + ".parquet"
            )
            for s in SPORTS
        ],
        ignore_index=True,
    )
    pred.loc[pred.kind == "spread", "line"] *= -1
    assert not pred.duplicated(["game_id", "kind", "line"]).any()
    x = d.merge(
        pred.drop(columns="idx"),
        on=["game_id", "line", "kind"],
        how="left",
        validate="m:1",
    )
    # The frozen training data excludes market lines, so cover temperatures stay at config defaults.
    x["worker"] = x.away
    for sport in SPORTS:
        config = json.loads(
            Path(
                f"current/{sport}.json"
                if refresh and sport in UPDATED
                else f"../../r3/configs/{sport}-openai.json"
            ).read_text()
        ).get("simulation", {})
        for kind in ("spread", "total"):
            mask = (x.sport == sport) & (x.kind == kind)
            temp = config.get(kind + "_cal_temp", 0.85)
            x.loc[mask, "worker"] = np.round(
                expit(temp * logit(x.loc[mask, "forecast"].clip(0.000001, 0.999999))), 5
            )
    assert x.worker.between(0, 1).all(), (
        x[x.worker.isna()].groupby(["sport", "kind", "line"]).size()
    )
    x["blend"] = 0.8 * x.mid + 0.2 * x.worker
    return x


def rolling(d):
    # Refit using only earlier dates, with a two-day safety gap. No intercept or sport search.
    y = d.win.to_numpy()
    offset = logit(d.mid.to_numpy())
    diff = logit(d.worker.clip(0.02, 0.98).to_numpy()) - offset
    features = np.column_stack(
        [diff, offset, np.sign(offset) * np.minimum(abs(offset), 0.4)]
    )
    out = offset.copy()
    days = pd.to_datetime(d.day)
    for month in sorted(days.dt.to_period("M").unique()):
        train = (days < month.start_time - pd.Timedelta(days=2)).to_numpy()
        test = (days.dt.to_period("M") == month).to_numpy()
        if train.sum() < 120:
            continue

        def loss(beta, train=train):
            z = offset[train] + features[train] @ beta
            return (np.logaddexp(0, z) - y[train] * z).sum() + 40 * (beta @ beta)

        fit = minimize(
            loss,
            np.zeros(3),
            method="L-BFGS-B",
            bounds=[(0, 0.5), (-0.25, 0.25), (-0.5, 0.5)],
        )
        assert fit.success
        out[test] += features[test] @ fit.x
    return expit(out)


def costs(price, theta, slip):
    p = np.minimum(price + slip, 1)
    return p + np.ceil(100 * theta * p * (1 - p) - 1e-10) / 100


def evaluate(rows, method, phase, sport, kind):
    pm = rows.venue.iloc[0] == "PM prints"
    theta = 0.0695 if pm else 0.07
    slip = 0.01
    p = rows[method].to_numpy()
    yes = p > rows.mid.to_numpy()
    fair = np.where(yes, p, 1 - p)
    y = np.where(yes, rows.win, 1 - rows.win)
    price = np.where(yes, rows.ask, 1 - rows.bid)
    signal = fair - costs(price, theta, 0) >= 0.02 - 1e-10
    later = np.where(yes, rows.exec_ask, 1 - rows.exec_bid)
    c = costs(later, theta, slip)
    stress = costs(later, theta, 0.03)
    # No peeking at later prices when selecting signals. Record missing coverage.
    filled = signal & np.isfinite(c) & (c < 1)
    delta = (p - rows.win) ** 2 - (rows.mid - rows.win) ** 2
    result = {
        "venue": rows.venue.iloc[0],
        "sport": sport,
        "kind": kind,
        "method": method,
        "phase": phase,
        "games": len(rows),
        "signals": int(signal.sum()),
        "n": int(filled.sum()),
        "wins": int(y[filled].sum()),
        "brier": float(np.mean((p - rows.win) ** 2)),
        "market": float(np.mean((rows.mid - rows.win) ** 2)),
        "difference": delta.mean(),
    }
    if not filled.any():
        return result
    b = pd.DataFrame(
        {
            "day": rows.day.to_numpy()[filled],
            "paid": c[filled],
            "stress": stress[filled],
            "pay": y[filled],
        }
    )
    result.update(
        cost=b.paid.sum(),
        net=(b.pay - b.paid).sum(),
        roi=b.pay.sum() / b.paid.sum() - 1,
        stress=b.pay.sum() / b.stress.sum() - 1,
    )
    block = (
        b.groupby(pd.to_datetime(b.day).dt.to_period("W"))[["paid", "pay"]]
        .sum()
        .to_numpy()
    )
    result["weeks"] = len(block)
    if len(block) >= 4:
        sample = np.random.default_rng(808).integers(
            0, len(block), size=(3000, len(block))
        )
        paid, pay = block[sample].sum(axis=1).T
        result["lo"], result["hi"] = np.quantile(pay / paid - 1, [0.025, 0.975])
        result["positive_weeks"] = sum(block[:, 1] > block[:, 0])
    return result


def run(d):
    assert not d.duplicated(["venue", "key", "kind"]).any()
    d["learned"] = np.nan
    for _, group in d.groupby(["venue", "kind"]):
        d.loc[group.index, "learned"] = rolling(group)
    assert d.learned.between(0, 1).all()
    d["phase"] = "early"
    for _, group in d.groupby(["venue", "sport"]):
        days = sorted(group.day.unique())
        cut = days[int(0.6 * len(days))]
        d.loc[group[group.day >= cut].index, "phase"] = "later"
    out = []
    for venue, group in d.groupby("venue"):
        for s in [*SPORTS, "ALL"]:
            x = group if s == "ALL" else group[group.sport == s]
            for kind in ["ml", "spread", "total", "all"]:
                for phase in ["early", "later", "all"]:
                    sub = x if kind == "all" else x[x.kind == kind]
                    if phase != "all":
                        sub = sub[sub.phase == phase]
                    if len(sub):
                        for m in METHODS:
                            out.append(evaluate(sub, m, phase, s, kind))
    d.to_parquet("private.parquet", index=False)
    r = pd.DataFrame(out)
    r.to_csv("scores.csv", index=False, float_format="%.7f")
    print(
        r.query("sport=='ALL' and kind=='all'")[
            [
                "venue",
                "method",
                "phase",
                "games",
                "signals",
                "n",
                "roi",
                "stress",
                "difference",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    g = games()
    x = pd.concat([trades(g), quotes(g)], ignore_index=True)
    print(x.groupby(["venue", "sport", "kind"]).size().unstack())
    original = attach(x)
    g = games(True)
    y = attach(pd.concat([trades(g), quotes(g)], ignore_index=True), True)
    pd.testing.assert_frame_equal(
        original[["venue", "key", "kind", "line", "win", "mid"]],
        y[["venue", "key", "kind", "line", "win", "mid"]],
    )
    y["archived"] = original.worker
    run(y)
