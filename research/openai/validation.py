"""Common binary scoring, date-cluster inference, and walk-forward stacking."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax


def clip(p):
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("bad probability")
    return np.clip(p, 1e-5, 1 - 1e-5)


def loss(p, y):
    p = clip(p)
    return -np.log(np.where(y == 1, p, 1 - p))


def blocks(dates, diff):
    # All games, and any contracts for a game, resample together by calendar week.
    z = pd.DataFrame({"week": pd.to_datetime(dates).to_period("W"), "delta": diff})
    g = z.groupby("week").delta.agg(["sum", "size"]).values
    draws = np.random.default_rng(716).integers(len(g), size=(3000, len(g)))
    s, n = g[draws].sum(1).T
    return np.quantile(s / n, [0.025, 0.975])


def scores(p, y):
    z = logit(clip(p))

    def fn(v):
        a = v[0] + v[1] * z
        return np.mean(np.logaddexp(0, a) - y * a)

    fit = minimize(fn, [0.0, 1.0])
    bins = pd.DataFrame(
        {"p": p, "y": y, "bin": np.minimum((p * 10).astype(int), 9)}
    ).groupby("bin")
    reliability = bins[["p", "y"]].mean().assign(n=bins.size())
    return {
        "n": len(p),
        "log_loss": loss(p, y).mean(),
        "brier": np.mean((p - y) ** 2),
        "bias": np.mean(p - y),
        "intercept": fit.x[0],
        "slope": fit.x[1],
        "ece": np.average(abs(reliability.p - reliability.y), weights=reliability.n),
    }, reliability


def stack(x, y, dates):
    """Fit within one sport and contract only, using prior OOF probabilities."""
    x = clip(x)
    days = np.unique(dates)
    if len(days) < 10 or np.any(dates[:-1] > dates[1:]):
        raise ValueError("bad sequence")
    output = pd.DataFrame(
        index=np.arange(len(x)),
        columns=["equal", "simplex", "logistic", "bma", "recent"],
        dtype=float,
    )
    weights = []
    for test in np.array_split(days[len(days) // 3 :], 6):
        a = dates < test[0]
        b = np.isin(dates, test)
        train = x[a]
        target = y[a]

        def linear(w, train=train, target=target):
            return loss(train @ w, target).mean()

        def logistic(v, train=train, target=target):
            z = logit(train) @ v[1:] + v[0]
            return np.mean(np.logaddexp(0, z) - target * z) + 0.002 * np.sum(v * v)

        uniform = np.ones(x.shape[1]) / x.shape[1]
        lin = minimize(
            linear,
            uniform,
            method="SLSQP",
            bounds=[(0, 1)] * len(uniform),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            options={"ftol": 1e-11},
        )
        reg = minimize(logistic, np.r_[0.0, uniform])
        if not (lin.success and reg.success):
            raise RuntimeError("fit failed")
        ll = loss(train, target[:, None])
        age = (pd.Timestamp(test[0]) - pd.to_datetime(dates[a])).days.to_numpy()
        posterior = softmax(-ll.sum(0))
        recent = softmax(-(ll * 2 ** (-age[:, None] / 60)).sum(0))
        output.loc[b] = np.column_stack(
            [
                x[b] @ uniform,
                x[b] @ lin.x,
                expit(logit(x[b]) @ reg.x[1:] + reg.x[0]),
                x[b] @ posterior,
                x[b] @ recent,
            ]
        )
        weights.append([test[0], *lin.x])
    return output, weights


def discrete(pmf, observed):
    keys = np.array(sorted(map(int, pmf)))
    weights = np.array([pmf[str(k)] for k in keys])
    if not np.isclose(weights.sum(), 1) or weights.min() < 0:
        raise ValueError("invalid pmf")
    # E|X-y| - E|X-X'|/2
    crps = weights @ abs(keys - observed) - weights @ (
        keys * (2 * weights.cumsum() - 1 - weights)
    )
    return keys, weights, crps


def asof(start, predicted, cutoff, quote):
    ts = [pd.Timestamp(x) for x in (start, predicted, cutoff, quote)]
    if any(t.tzinfo is None for t in ts) or not (
        ts[2] <= ts[1] < ts[0] and ts[3] <= ts[1]
    ):
        raise ValueError("missing timezone or future information")


def execution(frame):
    """Scenario only. One side per event, unit contracts, explicit executable cost."""
    if frame.game_id.duplicated().any():
        raise ValueError("duplicate exposure")
    pnl = []
    clv = []
    for r in frame.sort_values("start").itertuples():
        asof(r.start, r.predicted, r.cutoff, r.quoted)
        cost = r.ask + r.fee + r.slippage
        if not (
            0 < r.ask < 1
            and r.depth >= 1
            and r.fee >= 0
            and r.slippage >= 0
            and 0 <= r.close <= 1
            and r.outcome in (0, 1)
        ):
            raise ValueError("invalid scenario")
        pnl.append([r.outcome - cost, cost])
        clv.append(r.close - cost)
    p, c = np.array(pnl).T
    wealth = np.r_[0, p.cumsum()]
    return {
        "scenario_roi": p.sum() / c.sum(),
        "max_drawdown": max(np.maximum.accumulate(wealth) - wealth),
        "clv": np.mean(clv),
    }
