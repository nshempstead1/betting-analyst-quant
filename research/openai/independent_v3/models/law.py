"""Empirical integer final score law, including OT. All lines are thresholds."""

import numpy as np
from scipy.special import softmax


def support(train, sport):
    a = train[["m", "t"]].to_numpy()
    if sport == "NFL":
        a = np.vstack([a, [20, 40], [-20, 40], [0, 40]])
    u, n = np.unique(a, axis=0, return_counts=True)
    return u, n / n.sum()


def anchor(w, m, p):
    # change conditional win probability only. Preserve push mass.
    won = m > 0
    lost = m < 0
    assert w[won].sum() > 0 and w[lost].sum() > 0 and 0 < p < 1
    v = w.copy()
    active = w[m != 0].sum()
    v[won] *= p * active / w[won].sum()
    v[lost] *= (1 - p) * active / w[lost].sum()
    return v


def law(u, prior, center, cov, mu, scale, p):
    z = u - center
    precision = np.linalg.inv(cov)
    tilt = z @ precision @ (mu - center) / (scale**2) + 0.5 * (1 - scale**-2) * np.sum(
        (z @ precision) * z, axis=1
    )
    return anchor(softmax(np.log(prior) + np.clip(tilt, -15, 15)), u[:, 0], p)


def settle(x, line, w, void=False):
    if void:
        return dict(win=0.0, push=0.0, loss=0.0, void=1.0)
    return dict(
        win=w[x > line].sum(), push=w[x == line].sum(), loss=w[x < line].sum(), void=0.0
    )


def summarize(u, w):
    m, t = u.T
    em, et = w @ u
    r = dict(
        margin=em,
        total=et,
        home=(et + em) / 2,
        away=(et - em) / 2,
        tie=w[m == 0].sum(),
        win=w[m > 0].sum(),
    )
    for x, key in [(m, "m"), (t, "t")]:
        idx = x.argsort()
        r[key + "lo"], r[key + "hi"] = x[
            idx[np.searchsorted(np.cumsum(w[idx]), [0.05, 0.95])]
        ]
        r[key + "sd"] = np.sqrt(w @ (x - w @ x) ** 2)
    return r
