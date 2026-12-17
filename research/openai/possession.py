"""NCAAB v1. Vectorized absorbing possession chains, shared game pace."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Team:
    ppp: float = 1.05
    turnover: float = 0.17
    three_share: float = 0.39
    three: float = 0.34
    ft_rate: float = 0.36
    ft: float = 0.72
    rebound: float = 0.30

    def __post_init__(self):
        if not (
            0.55 <= self.ppp <= 1.65
            and 0.04 <= self.turnover <= 0.36
            and 0.1 <= self.three_share <= 0.70
            and 0.15 <= self.three <= 0.6
            and 0 <= self.ft_rate <= 1
            and 0.4 <= self.ft <= 0.95
            and 0.05 <= self.rebound <= 0.55
        ):
            raise ValueError("Outside NCAAB simulation support")


def rates(t):
    # FT trips per non-turnover attempt, assuming two shots per trip.
    ft = t.ft_rate / (2 + t.ft_rate)
    shot = (1 - t.turnover) * (1 - ft)
    a, b = shot * (1 - t.three_share), shot * t.three_share
    # Target E[points] = E[one step reward] / (1 - P(restart)).
    two = (
        t.ppp * (1 - t.rebound * (a + b * (1 - t.three)))
        - 3 * b * t.three
        - 2 * t.ft * (1 - t.turnover) * ft
    ) / (a * (2 - t.ppp * t.rebound))
    return ft, float(np.clip(two, 0.22, 0.82))


def draw(rng, n, t, uncertainty):
    ft, two = rates(t)
    # Independent parameter and game effects on shooting. Shared within periods.
    skill = rng.normal(0, uncertainty, n)
    return (
        np.clip(two + skill + rng.normal(0, 0.014, n), 0.05, 0.95),
        np.clip(t.three + skill + rng.normal(0, 0.018, n), 0.05, 0.90),
        ft,
    )


def period(rng, count, t, profile):
    two, three, ft = profile
    points = np.zeros_like(count)
    # Group all live possessions. Only offensive rebounds return to this state.
    while count.any():
        live = count - rng.binomial(count, t.turnover)
        trips = rng.binomial(live, ft)
        deep = rng.binomial(live - trips, t.three_share)
        inside = live - trips - deep
        m2 = rng.binomial(inside, two)
        m3 = rng.binomial(deep, three)
        points += 2 * m2 + 3 * m3 + rng.binomial(2 * trips, t.ft)
        count = rng.binomial(inside + deep - m2 - m3, t.rebound)
    return points


def simulate(home, away, pace=68.0, n=1500, seed=42, pace_sd=4.5, uncertainty=0.012):
    if not (
        1000 <= n <= 100000
        and 45 <= pace <= 100
        and 0 <= pace_sd <= 15
        and 0 <= uncertainty <= 0.1
    ):
        raise ValueError("Invalid simulation parameters")
    rng = np.random.default_rng(seed)
    count = np.clip(np.rint(rng.normal(pace, pace_sd, n)), 40, 110).astype(int)
    teams = (home, away)
    profiles = [draw(rng, n, t, uncertainty) for t in teams]
    h, a = [period(rng, count - 1, t, p) for t, p in zip(teams, profiles)]
    # Replace the leader's last possession with an intentional foul in close games.
    delta = h - a
    foul = (np.abs(delta) <= 6) & (delta != 0) & (rng.random(n) < 0.65)
    for sign, score, t, p in zip((1, -1), (h, a), teams, profiles):
        last = period(rng, np.ones(n, int), t, p)
        score += np.where(foul & (sign * delta > 0), rng.binomial(2, t.ft, n), last)
    while (h == a).any():
        ix = np.flatnonzero(h == a)
        extra = np.maximum(1, np.rint(count[ix] / 8).astype(int))
        for score, t, (two, three, ft) in zip((h, a), teams, profiles):
            score[ix] += period(rng, extra, t, (two[ix], three[ix], ft))
    return h, a


def market(diff):
    w, l = int((diff > 0).sum()), int((diff < 0).sum())
    n = len(diff)
    return {
        "win": w / n,
        "loss": l / n,
        "push": (n - w - l) / n,
        "no_push": w / (w + l) if w + l else None,
        "se": float(np.sqrt(w * (n - w) / n**3)),
    }


def summary(h, a, spreads=(0,), totals=()):
    if (
        h.shape != a.shape
        or h.ndim != 1
        or not len(h)
        or (h == a).any()
        or not np.isfinite(h + a).all()
    ):
        raise ValueError("Require paired final basketball scores")
    m, t = h - a, h + a

    def dist(x):
        k, v = np.unique(x, return_counts=True)
        return {
            "mean": float(x.mean()),
            "median": float(np.median(x)),
            "interval90": np.quantile(x, [0.05, 0.95]).tolist(),
            "mean_se": float(x.std() / np.sqrt(len(x))),
            "pmf": dict(zip(k.tolist(), (v / len(x)).tolist())),
        }

    if not np.isfinite([*spreads, *totals]).all():
        raise ValueError("Nonfinite line")
    return {
        "home": dist(h),
        "away": dist(a),
        "margin": dist(m),
        "total": dist(t),
        "ml": market(m),
        "spreads": {s: market(m + s) for s in spreads},
        "totals": {s: market(t - s) for s in totals},
    }
