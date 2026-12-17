"""Opt-in synthetic sensitivity kernels. No fitted ratings or financial decisions."""

from dataclasses import replace

import numpy as np
from scipy.special import expit

from .possession import simulate
from .validation import asof


def ncaab_context(
    home, away, pace, *, start, prediction, as_of, availability, impact, travel, seed, n
):
    """Travel and absence costs supplied in points/100 possessions, home then away."""
    asof(start, prediction, as_of, as_of)
    rng = np.random.default_rng(seed)
    active = rng.random((2, n)) < np.asarray(availability)[:, None]
    h, a = np.empty((2, n), int)
    for code in range(4):
        mask = (active[0] + 2 * active[1]) == code
        k = mask.sum()
        if not k:
            continue
        teams = [
            replace(
                t, ppp=t.ppp - (travel[i] + (0 if code & (1 << i) else impact[i])) / 100
            )
            for i, t in enumerate([home, away])
        ]
        x, y = simulate(*teams, pace, n=max(1000, k), seed=seed + 1 + code)
        h[mask], a[mask] = x[:k], y[:k]
    return h, a


def football(strength, success, qb, trench, wind, seed, n=1000):
    """Two-team vectors of EPA/play, success fraction, QB and line logit shifts."""
    rng = np.random.default_rng(seed)
    weather = np.maximum(0, rng.normal(wind, 4, n) - 10)
    drives = rng.poisson(6, n) + 5
    scores = np.zeros((2, n), int)
    field = np.full(n, 25.0)
    for j in range(int(drives.max()) + 1):
        overtime = j == drives.max()
        active = (scores[0] == scores[1]) if overtime else j < drives
        for i in range(2):
            diff = scores[i] - scores[1 - i]
            late = j >= drives - 2
            rating = (
                2 * strength[i]
                + success[i]
                - 0.43
                + qb[i]
                + trench[i]
                + 0.017 * (field - 25)
                - 0.02 * weather
            )
            chase = late & (diff < 0)
            turnover = rng.random(n) < expit(-2 + 0.35 * chase - 0.2 * rating)
            td = rng.random(n) < expit(-1.1 + rating + 0.14 * chase)
            fg = rng.random(n) < expit(-0.95 + 0.5 * rating - 0.025 * weather)
            points = np.where(
                turnover, 0, np.where(td, 6 + rng.binomial(1, 0.94, n), 3 * fg)
            )
            if not overtime:
                points = np.where(late & (diff > 7) & (rng.random(n) < 0.3), 0, points)
            scores[i] += active * points
            field = np.where(turnover, 42, np.where(points > 0, 25, 30))
    return scores  # one paired OT approximation, ties possible


def hockey(shots, quality, goalie_prob, save_delta, power, kill, seed, n=1000):
    rng = np.random.default_rng(seed)
    scores = np.zeros((2, n), int)
    pace = rng.gamma(30, 1 / 30, n)
    goalie = [rng.random(n) < q for q in goalie_prob]
    for phase in range(3):
        old = scores.copy()
        for i in range(2):
            j = 1 - i
            behind = old[i] < old[j]
            attempts = rng.poisson(pace * shots[i] / 3 * (1 + 0.06 * behind))
            p = np.clip(quality[i] - goalie[j] * save_delta[j], 0, 1)
            scores[i] += rng.binomial(attempts, p) + rng.binomial(
                rng.poisson(1, n), (power[i] + 1 - kill[j]) / 2
            )
    pull = abs(scores[0] - scores[1]) == 1
    lead = scores[0] > scores[1]
    goal = pull & (rng.random(n) < 0.4)
    winner = np.where(rng.random(n) < 0.72, lead, ~lead)
    scores[0] += goal & winner
    scores[1] += goal & ~winner
    tied = scores[0] == scores[1]
    ot = rng.random(n) < 0.65
    rates = np.multiply(shots, quality)
    home = rng.random(n) < np.where(ot, rates[0] / rates.sum(), 0.5)
    scores[0] += tied & home
    scores[1] += tied & ~home
    return scores, tied & ~ot


def rotations(minutes, availability, impact, usage, pace, seed, n=1000):
    """Joint NBA roster scenarios. Allocate 240 minutes and shared FGA budget."""
    rng = np.random.default_rng(seed)
    minutes = np.asarray(minutes, float)
    available = rng.random((n, len(minutes))) < availability
    if np.any((available & (minutes > 0)).sum(1) < 5):
        raise ValueError("Need five active players")
    weights = available * minutes * rng.lognormal(0, 0.12, available.shape)
    mins = np.zeros_like(weights)
    for _ in range(len(minutes)):
        left = np.maximum(0, 240 - mins.sum(1))
        active = weights * (mins < 48)
        mins = np.minimum(
            48,
            mins
            + active * left[:, None] / np.maximum(active.sum(1, keepdims=True), 1e-12),
        )
    probs = mins * usage
    if np.any(probs.sum(1) <= 0):
        raise ValueError("missing usage")
    budget = rng.poisson(0.89 * pace, n)
    attempts = rng.multinomial(budget, probs / probs.sum(1, keepdims=True))
    return mins, attempts, mins @ impact / 48


def nba(home, away, fatigue, pace, seed, n=1000):
    """Sample shared game pace and lineup effects, with reduced late scoring for large leads."""
    rng = np.random.default_rng(seed)
    rate = np.clip(rng.normal(pace, 4, n), 85, 115)
    teams = [
        rotations(**side, pace=rate, seed=seed + i + 1, n=n)
        for i, side in enumerate([home, away])
    ]
    result = np.zeros((2, n), int)
    for i, (mins, attempts, rating) in enumerate(teams):
        deep = rng.binomial(attempts.sum(1), 0.4)
        p2 = np.clip(0.54 + (rating - fatigue[i]) / 180, 0.3, 0.8)
        result[i] = (
            2 * rng.binomial(attempts.sum(1) - deep, p2)
            + 3 * rng.binomial(deep, 0.36)
            + rng.binomial(rng.poisson(rate * 0.23), 0.78)
        )
    margin = result[0] - result[1]
    for i in (0, 1):
        lead = margin * (1 - 2 * i)
        result[i] += rng.binomial(2, 0.78, n) * ((lead > 0) & (lead < 6))
        result[i] -= np.minimum(result[i], rng.binomial(3, 0.5, n) * (lead > 20))
    while (result[0] == result[1]).any():
        tied = result[0] == result[1]
        result[:, tied] += rng.poisson(rate[tied] * 0.12, (2, tied.sum()))
    return result, teams


def settle_count(value, line, *, appeared, void_dnp, includes_ot, regulation):
    """Over contract only. Caller supplies verified settlement flags."""
    if not appeared and void_dnp:
        return "void"
    x = value if includes_ot else regulation
    if x is None or not np.isfinite([x, line]).all():
        raise ValueError("ungraded")
    return "push" if x == line else "win" if x > line else "loss"
