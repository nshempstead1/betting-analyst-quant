"""Separate timed consensus experiment. No network, orders or late price fallback."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from .validation import asof, clip, loss


def consensus(rows, start, predicted, cutoff, age_seconds=300, min_books=2):
    """Rows must be complete paired sides for one contract. Filter stale and future revisions."""
    if (
        rows.empty
        or rows[["game_id", "market", "line", "rules"]].drop_duplicates().shape[0] != 1
    ):
        raise ValueError("mixed contracts or empty")
    asof(start, predicted, cutoff, cutoff)
    x = rows.copy()
    for col in ("observed", "published"):
        times = [pd.Timestamp(t) for t in x[col]]
        if any(t.tzinfo is None for t in times):
            raise ValueError("naive quote")
        x[col] = pd.to_datetime(times, utc=True)
    elapsed = (pd.Timestamp(predicted) - x.observed).dt.total_seconds()
    x = x[
        (x.observed <= pd.Timestamp(cutoff))
        & (x.published <= x.observed)
        & elapsed.between(0, age_seconds)
    ]
    if x.duplicated(["book", "observed"]).any():
        raise ValueError("ambiguous revision")
    x = x.sort_values("observed").drop_duplicates("book", keep="last")
    if x.book.nunique() < min_books:
        raise ValueError("no contemporaneous quorum")
    prices = x[["decimal_yes", "decimal_no"]].to_numpy(float)
    if not np.isfinite(prices).all() or (prices <= 1).any():
        raise ValueError("bad odds")
    inv = 1 / prices
    yes = inv[:, 0] / inv.sum(1)
    return float(np.median(yes)), float(np.ptp(yes)), len(x)


def residual(frame):
    """One contract per game, aligned timed forecast and consensus, earlier settled labels only."""
    if (
        frame.game_id.duplicated().any()
        or len(frame[["sport", "market", "rules"]].drop_duplicates()) != 1
    ):
        raise ValueError("require one sport and market family")
    for r in frame.itertuples():
        asof(r.start, r.predicted, r.cutoff, r.quoted)
        if pd.Timestamp(r.settled) <= pd.Timestamp(r.start):
            raise ValueError("invalid settlement")
    d = frame.copy()
    for c in ["predicted", "settled"]:
        d[c] = pd.to_datetime(d[c], utc=True)
    days = d.predicted.dt.floor("D")
    p = clip(d.forecast.values)
    q = clip(d.consensus.values)
    y = d.outcome.values
    if not np.isin(y, [0, 1]).all():
        raise ValueError("binary grades only")
    result = np.full(len(d), np.nan)
    for day in sorted(days.unique()):
        train = ((days < day) & (d.settled < day)).values
        if train.sum() < 100:
            continue

        def objective(w, train=train):
            mixed = expit(logit(q[train]) + w * (logit(p[train]) - logit(q[train])))
            return loss(mixed, y[train]).mean() + 0.002 * w * w

        candidate = minimize_scalar(objective, bounds=(0, 1), method="bounded")
        w = min([0.0, candidate.x, 1.0], key=objective)
        use = (days == day).values
        result[use] = expit(logit(q[use]) + w * (logit(p[use]) - logit(q[use])))
    return d.assign(assisted=result)
