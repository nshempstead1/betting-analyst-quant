"""Date-batched discounted schedule graphs. Only lagged postgame observations."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import spsolve
from scipy.special import expit

SPEC = {
    "NHL": (6.1, 0.25, 2.5, 90),
    "NBA": (225, 2.5, 14, 80),
    "NCAAB": (145, 3, 12, 95),
    "NFL": (45, 1.7, 14, 150),
    "NCAAF": (54, 2.6, 17, 180),
}


def stop():
    if Path("/opt/quant-lab-v2/state/STOP").exists():
        raise SystemExit("STOP")


def prepare(d, s):
    d = d.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    assert d.game_id.is_unique and d[["home_score", "away_score"]].notna().all().all()
    m = d.home_score - d.away_score
    tied = m == 0
    if s == "NHL":
        assert d.loc[tied, "went_ot"].eq(1).all()
        d.loc[tied, "home_score"] += d.home_win[tied]
        d.loc[tied, "away_score"] += 1 - d.home_win[tied]
    elif s != "NFL":
        assert not tied.any()
    d["m"] = d.home_score - d.away_score
    d["t"] = d.home_score + d.away_score
    assert ((d.m > 0) == d.home_win.astype(bool))[d.m != 0].all()
    return d


def channels(d, s):
    t0, hca, sd, _ = SPEC[s]
    m = d.m - hca * (1 - d.neutral_site)
    t = d.t - t0
    if s == "NHL":
        f = d.raw_game_xg_home - d.raw_game_xg_away
        g = d.raw_game_xg_home + d.raw_game_xg_away - t0
        style = (d.raw_game_shots_home - d.raw_game_shots_away) / 10
    elif s in ["NCAAB", "NBA"]:
        pace = 68 if s == "NCAAB" else 101
        factor = pace / d.actual_pace.clip(pace * 0.7, pace * 1.4)
        f = m * factor
        g = d.t * factor - t0
        style = (d.actual_pace - pace) / 6
    elif s == "NFL":
        f = 60 * (d.raw_game_epa_home - d.raw_game_epa_away)
        g = 60 * (d.raw_game_epa_home + d.raw_game_epa_away)
        style = m.clip(-14, 14) / 14
    else:
        f = m.clip(-24, 24)
        g = t.clip(-25, 25)
        style = np.sign(m)
    return np.nan_to_num(
        np.column_stack([m, t, f, g, style]), nan=0, posinf=0, neginf=0
    )


def graph(d, s):
    stop()
    base, hca, sd, half = SPEC[s]
    n = len(d)
    names = pd.Index(pd.unique(pd.concat([d.home_team, d.away_team])))
    h, a = [names.get_indexer(v) for v in [d.home_team, d.away_team]]
    days = pd.to_datetime(d.game_date).values.astype("datetime64[D]").astype(int)
    y = channels(d, s)
    out = np.zeros((n, 3, 5))
    for sign, cols in [
        (1, [1, 3] + ([4] if s in ["NBA", "NCAAB"] else [])),
        (-1, [0, 2] + ([] if s in ["NBA", "NCAAB"] else [4])),
    ]:
        X = csr_matrix(
            (
                np.tile([1.0, sign], n),
                (np.repeat(np.arange(n), 2), np.column_stack([h, a]).ravel()),
            ),
            shape=(n, len(names)),
        )
        if s == "NCAAB" and sign < 0:
            from scipy.sparse import hstack

            conf, ci = pd.factorize(pd.concat([d.home_conf, d.away_conf]).fillna("UNK"))
            C = csr_matrix(
                (
                    np.tile([0.5, -0.5], n),
                    (
                        np.repeat(np.arange(n), 2),
                        np.column_stack([conf[:n], conf[n:]]).ravel(),
                    ),
                ),
                shape=(n, len(ci)),
            )
            X = hstack([X, C], format="csr")
        for group in np.unique(days // 7):
            stop()
            day = group * 7
            hi = days.searchsorted(day)
            end = days.searchsorted(day + 7)
            if not hi:
                continue
            for k, length in enumerate([half * 3, half, half / 3]):
                lo = days.searchsorted(day - int(6 * length))
                z = X[lo:hi]
                w = 2.0 ** ((days[lo:hi] - day) / length)
                b = z.T.multiply(w).tocsr()
                theta = spsolve(
                    (b @ z + eye(X.shape[1]) * 3).tocsc(), b @ y[lo:hi][:, cols]
                )
                out[hi:end, k][:, cols] = X[hi:end] @ theta
    # innovation, effective history, rest, direction of recent changes
    state = np.zeros((len(names), 6))
    last = np.full(len(names), -100000)
    side = np.zeros((n, 10))
    elo = np.zeros(n)
    for day in np.unique(days):
        ii = np.arange(days.searchsorted(day), days.searchsorted(day + 1))
        teams = np.unique(np.r_[h[ii], a[ii]])
        state[teams] *= np.exp2(-((day - last[teams]) / 365)[:, None])
        for i in ii:
            x, z = state[h[i]], state[a[i]]
            elo[i] = expit(x[0] - z[0] + 1.6 * hca * (1 - d.neutral_site.iat[i]) / sd)
            rh, ra = np.minimum(day - last[[h[i], a[i]]], 10)
            side[i] = [
                x[1] - z[1],
                x[2] + z[2],
                x[3] + z[3],
                x[4] + z[4],
                x[5] - z[5],
                rh - ra,
                rh + ra,
                1 / (1 + x[4]) + 1 / (1 + z[4]),
                abs(x[1] - z[1]),
                abs(x[5] - z[5]),
            ]
        for i in ii:
            err = (y[i, :2] - out[i, 1, :2]) / sd
            for tm, sg in [(h[i], 1), (a[i], -1)]:
                v = state[tm]
                v[0] += (
                    0.16
                    * sg
                    * (
                        (1 if d.m.iat[i] > 0 else 0.5 if d.m.iat[i] == 0 else 0)
                        - elo[i]
                    )
                )
                rate = 0.12 + 0.16 * min(1, abs(v[1]))
                v[1:4] = (1 - rate) * v[1:4] + rate * np.array(
                    [sg * np.tanh(err[0]), np.tanh(err[1]), min(4, err[0] ** 2)]
                )
                v[4] += 1
                v[5] = 0.6 * v[5] + 0.4 * sg * np.tanh((y[i, 2] - out[i, 1, 2]) / sd)
        last[teams] = day
    slow = np.column_stack([1 - d.neutral_site, out[:, 0, :2]])
    multi = np.column_stack([slow, out[:, 1:, :2].reshape(n, -1)])
    full = np.column_stack(
        [
            multi,
            out[:, :, 2:].reshape(n, -1),
            side,
            side[:, 7] * out[:, 1, 0],
            side[:, 2] * out[:, 1, 0],
        ]
    )
    return dict(
        slow=slow, multi=multi, full=full, elo=elo, vol=side[:, 2], early=side[:, 7]
    )
