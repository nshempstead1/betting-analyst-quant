from pathlib import Path

"""Fixed horizons, matched probability comparisons. Never infer fills."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from research.openai.validation import blocks, loss, scores


def residual(x):
    # Distinguish price calibration from incremental sports-model information.
    y = x.home_win.values
    z = logit(x.trade.values)
    s = logit(x.efficiency.clip(0.001, 0.999).values)
    days = x.game_date.values
    times = np.unique(days)
    for name, A in [
        ("price_only", np.c_[np.ones(len(z)), z]),
        ("assisted", np.c_[np.ones(len(z)), z, s - z]),
    ]:
        p = np.full(len(y), np.nan)
        for part in np.array_split(times[len(times) // 3 :], 6):
            a = days < part[0]
            b = np.isin(days, part)

            def obj(beta, a=a, A=A):
                h = z[a] + A[a] @ beta
                return (np.logaddexp(0, h) - h * y[a]).sum() + 5 * (beta @ beta)

            result = minimize(
                obj,
                np.zeros(A.shape[1]),
                method="L-BFGS-B",
                bounds=[(-1.0, 1.0), (-0.5, 0.5)]
                + ([(0.0, 1.0)] if name == "assisted" else []),
            )
            if not result.success:
                raise ValueError("fit")
            p[b] = expit(z[b] + A[b] @ result.x)
        x[name] = p
    return x.dropna(subset=["assisted"])


def run():
    base = Path("development")
    d = pd.read_csv("independent.csv").merge(
        pd.read_csv("efficiency.csv"), validate="1:1"
    )
    d["id"] = d.game_id.str.split("_").str[-1].astype(int)
    d = d.merge(
        pd.read_csv(base / "data.csv")[
            ["game_id", "home_win", "margin_home", "total_points"]
        ],
        validate="1:1",
    )
    d = d.merge(
        pd.read_csv(base / "incumbent.csv")[["game_id", "prob_final_hybrid"]],
        validate="1:1",
    ).rename(columns={"prob_final_hybrid": "v8"})
    assert len(d) == 7353 and d.game_date.is_monotonic_increasing
    rows = []

    def report(scope, f, ref, models):
        y = f.home_win.values
        for name in models:
            p = f[name].values
            delta = loss(p, y) - loss(f[ref].values, y)
            lo, hi = blocks(f.game_date.values, delta)
            metrics, _ = scores(p, y)
            rows.append(
                dict(
                    scope=scope,
                    model=name,
                    **metrics,
                    ref=ref,
                    delta=delta.mean(),
                    lo=lo,
                    hi=hi,
                )
            )

    report("full", d, "control", ["control", "pace", "rotation", "efficiency", "v8"])
    for name in ["control", "pace", "rotation", "efficiency"]:
        print(
            name,
            "mae",
            abs(d[name + "_margin"] - d.margin_home).mean(),
            abs(d[name + "_total"] - d.total_points).mean(),
        )
    archive = pd.read_csv("closing.csv")
    close = d.merge(archive, validate="1:1").dropna(subset=["close_p"])
    report("close", close, "close_p", ["efficiency", "rotation", "control", "close_p"])
    odds = []
    for line in Path("odds.jsonl").read_text().splitlines():
        r = json.loads(line)
        for book in r["odds"]:
            probs = []
            for k in ["open", "close"]:
                z = book.get(k) or {}
                pair = np.array([z.get("ml_home"), z.get("ml_away")], float)
                if not (abs(pair) >= 100).all():
                    break
                im = 100 / (100 + abs(pair))
                im = np.where(pair < 0, 1 - im, im)
                if not 0.99 <= im.sum() <= 1.20:
                    break
                probs.append(im[0] / im.sum())
            if len(probs) == 2:
                odds.append([r["game_id"], *probs])
                break
    paired = d.merge(
        pd.DataFrame(odds, columns=["game_id", "open", "last"]), validate="1:1"
    )
    report("paired", paired, "open", ["efficiency", "rotation", "open", "last"])
    ticks = pd.read_csv("ticks.csv")
    for h, g in ticks.groupby("horizon"):
        m = d.merge(g, validate="1:1").merge(pd.read_csv("links.csv"), validate="1:1")
        lead = (
            pd.to_datetime(m.start, utc=True) - pd.to_datetime(m.time, utc=True)
        ).dt.total_seconds()
        assert lead.between(h * 60, h * 60 + 1801).all()
        m["trade"] = 1 - m.yes
        m["vwap"] = 1 - m.value / m["size"]
        m["trade"] = m.trade.clip(0.001, 0.999)
        report(
            str(h),
            m,
            "trade",
            ["efficiency", "rotation", "control", "v8", "trade", "vwap"],
        )
        late = residual(m)
        report(
            str(h) + "_late",
            late,
            "price_only",
            ["efficiency", "rotation", "trade", "price_only", "assisted"],
        )
        late.to_csv(f"private-{h}.csv", index=False)
    a = pd.DataFrame(rows)
    a.to_csv("results.csv", index=False, float_format="%.7f")
    print(
        a[["scope", "model", "n", "log_loss", "delta", "lo", "hi"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
