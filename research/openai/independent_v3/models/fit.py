import numpy as np
from scipy.special import ndtr, expit, logit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def adjust(X, y, offset, prior, penalty):
    b = np.array(prior, dtype=float)
    for _ in range(15):
        p = expit(offset + X @ b)
        H = (X.T * (p * (1 - p))) @ X + np.diag(penalty)
        step = np.linalg.solve(H, X.T @ (y - p) - penalty * (b - prior))
        b += step
        if np.linalg.norm(step) < 1e-8:
            break
    return b, np.linalg.inv(H)


def forecast(x, Y, dates, a, b, sd, vol, early):
    # The first 65/80% boundaries are snapped back to start of date.
    i, j = [dates.searchsorted(dates[int(a * f)]) for f in [0.65, 0.80]]

    def fit(end, until, alpha, rolling):
        lo = dates.searchsorted(dates[end] - 540) if rolling else 0
        scaler = StandardScaler().fit(x[lo:end])
        z = scaler.transform(x[lo:until])
        model = Ridge(alpha=alpha).fit(z[: end - lo], Y[lo:end])
        G = z[: end - lo].T @ z[: end - lo] + np.eye(z.shape[1]) * alpha
        v = z[end - lo :]
        return model.predict(v), np.sum((v @ np.linalg.inv(G)) * v, axis=1) + 1 / (
            end - lo
        )

    def objective(config):
        pred, _ = fit(i, j, *config)
        return np.mean(((pred - Y[i:j]) / [sd, sd * 1.3]) ** 2)

    grid = [(alpha, roll) for alpha in (20, 250) for roll in (False, True)]
    best = min(grid, key=objective)
    mu, lev = fit(j, b, *best)
    e = Y[j:a] - mu[: a - j]
    var = np.mean(e**2, axis=0)
    scale = np.clip(
        1
        + 0.10 * (vol[j:b] - np.mean(vol[j:a]))
        + 0.1 * (early[j:b] - np.mean(early[j:a])),
        0.82,
        1.32,
    ) * np.sqrt(1 + lev)
    raw = np.clip(ndtr(mu[:, 0] / (np.sqrt(var[0]) * scale)), 0.003, 0.997)
    X = np.column_stack([np.ones(len(raw)), logit(raw)])
    active = Y[j:a, 0] != 0
    coef, cov = adjust(
        X[: a - j][active],
        (Y[j:a, 0][active] > 0) * 1.0,
        0,
        [0, 1],
        np.array([12.0, 18.0]),
    )
    p = expit(X @ coef).clip(0.001, 0.999)
    calibration_se = p * (1 - p) * np.sqrt(np.sum((X @ cov) * X, axis=1))
    config = dict(
        alpha=best[0],
        rolling=best[1],
        inner_start=int(i),
        cal_start=int(j),
        cal_coef=coef.tolist(),
        noise=np.sqrt(var).tolist(),
        grid_scores=[objective(k) for k in grid],
    )
    return (
        p[a - j :],
        mu[a - j :],
        scale[a - j :],
        calibration_se[a - j :],
        np.sqrt(lev[a - j :] * var[0]),
        config,
    )


def market(day, y, f, q, move):
    # Predict home conditional on no tie. One row per matchup, ML only.
    out = []
    for t in np.unique(day):
        past = (day < t - 1) & np.isfinite(y)
        now = day == t
        X = np.column_stack([logit(f) - logit(q), move])
        beta, cov = adjust(
            X[past], y[past], logit(q[past]), [0, 0], np.array([18.0, 25.0])
        )
        res = expit(logit(q[now]) + X[now] @ beta)
        fixed = expit(0.8 * logit(q[now]) + 0.2 * logit(f[now]))
        out.extend(
            zip(
                fixed,
                res,
                np.repeat(past.sum(), now.sum()),
                np.repeat(beta[0], now.sum()),
                np.repeat(beta[1], now.sum()),
            )
        )
    return np.array(out)
