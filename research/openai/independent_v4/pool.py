"""Only label dates strictly before D-1 may influence a forecast for D."""

from base import *
import numpy as np, pandas as pd
from scipy.special import logit, expit, softmax
from collections import defaultdict

SPORTS = ["NHL", "NCAAB", "NBA", "NCAAF", "NFL"]


def loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def read(p, **kw):
    return pd.read_csv(p, dtype={"game_id": str}, **kw)


def dataset(s):
    d = read(
        T / f"out/{s}.csv",
        usecols=[
            "game_id",
            "game_date",
            "season",
            "y",
            "full",
            "disagreement",
            "se",
            "early",
            "vol",
            "mid",
            "move90",
            "scale",
        ],
    )
    ref = read(
        T / f"out/submission/predictions/{s.lower()}_codex_full.csv",
        usecols=["game_id", "game_date", "open_p_home", "home_team", "away_team"],
    )
    d = d.merge(ref, on=["game_id", "game_date"], validate="1:1")
    d["quality"] = 0.0
    if s == "NFL":
        ids = read(I / "ids.csv").set_index("game_id")
        rows = []
        for x in d.itertuples():
            f = O / "nfl" / (x.game_id + ".json")
            if not f.exists():
                continue
            g = json.loads(f.read_text())
            v = ids.loc[x.game_id]
            assert (
                str(v.espn) == g["espn"]
                and v.gameday == x.game_date
                and v.home_team == x.home_team
                and v.away_team == x.away_team
            )
            books = defaultdict(list)
            for name, h, a, p in g["pairs"]:
                if name.lower() in ["accuscore", "teamrankings"]:
                    continue
                books[name.split(" (")[0]].append(p)
            pairs = [np.median(x) for x in books.values()]
            if pairs:
                rows.append([x.game_id, np.median(pairs), np.std(pairs), len(pairs)])
        d = d.drop(columns=["quality", "open_p_home"]).merge(
            pd.DataFrame(rows, columns=["game_id", "open_p_home", "quality", "books"]),
            on="game_id",
            validate="1:1",
        )
    if s == "NCAAB":
        for p in [T / "out/sequential.csv"] + [
            O / (k + ".csv") for k in ["reset", "fast", "stable", "shrink"]
        ]:
            d = d.merge(read(p), on="game_id", validate="1:1")
        d["graph"] = d.full
        d["full"] = d.sequential
    d = (
        d[d.open_p_home.between(0.001, 0.999)]
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    assert d.y.notna().all() and d.game_id.is_unique
    return d


def adjust(x, y, off, pen=60.0):
    b = np.zeros(x.shape[1])
    for _ in range(7):
        p = expit(off + x @ b)
        g = x.T @ (p - y) + pen * b
        H = (x.T * (p * (1 - p))) @ x + pen * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return b


def days(d):
    t = pd.to_datetime(d.game_date).values.astype("datetime64[D]").astype(int)
    assert (np.diff(t) >= 0).all()
    for day in np.unique(t):
        yield (
            np.searchsorted(t, day - 1),
            slice(np.searchsorted(t, day), np.searchsorted(t, day + 1)),
            day,
        )


def gate(d):
    stop()
    assert len(d)
    f = logit(d.full.to_numpy())
    o = logit(d.open_p_home.to_numpy())
    y = d.y.to_numpy()
    delta = f - o
    grid = np.arange(0, 1.01, 0.05)
    date = pd.to_datetime(d.game_date).values.astype("datetime64[D]").astype(int)
    # Fixed scales avoid future distribution statistics. Interactions vanish at agreement.
    features = np.column_stack(
        [
            np.ones(len(d)),
            np.clip(d.early, 0, 1),
            np.clip(d.se * 20, 0, 2),
            np.clip(d.disagreement * 10, 0, 2),
            np.clip(d.vol - 1, -1, 2),
            np.clip(abs(delta), 0, 2),
            np.clip(d.quality * 10, 0, 2),
        ]
    )
    experts = loss(y[:, None], expit(o[:, None] + delta[:, None] * grid))
    diff = experts - experts[:, [0]]
    weight = np.zeros((len(d), 3))
    for end, now_ix, day in days(d):
        coef = adjust(features[:end] * delta[:end, None], y[:end], o[:end], 18)
        weight[now_ix, 0] = np.clip(features[now_ix] @ coef, 0, 1)
        for k, decay in [(1, np.ones(end)), (2, np.exp2((date[:end] - day) / 150))]:
            weight[now_ix, k] = softmax(-0.6 * (decay @ diff[:end]) - 4 * grid) @ grid
    out = dict(
        open=d.open_p_home.values, full=d.full.values, fixed=expit(o + 0.20 * delta)
    )
    for i, name in enumerate(["adaptive", "online", "forget"]):
        out[name] = expit(o + weight[:, i] * delta)
        d[name + "_weight"] = weight[:, i]
    return out


def correct(d, baseline, columns):
    x = d[columns].to_numpy(float)
    y = d.y.to_numpy()
    off = logit(d[baseline].to_numpy())
    assert np.isfinite(x).all()
    res = off.copy()
    for end, ix, _ in days(d):
        if end < 70:
            continue
        mean = x[:end].mean(0)
        sd = x[:end].std(0)
        z = np.clip((x[: ix.stop] - mean) / np.where(sd < 1e-7, 1, sd), -3, 3)
        b = adjust(z[:end], y[:end], off[:end], 250.0)
        res[ix] += z[ix] @ b
    return expit(res)


def score(d, base, x):
    y = d.y.to_numpy()
    p = np.asarray(x)
    ref = np.asarray(base)
    assert len(p) == len(d) and np.isfinite(p).all()
    v = loss(y, p) - loss(y, ref)
    weeks = pd.to_datetime(d.game_date).dt.to_period("W")
    grp = (
        pd.DataFrame({"v": v, "week": weeks.to_numpy()})
        .groupby("week")
        .v.agg(["sum", "size"])
        .values
    )
    l = len(grp)
    idx = np.random.default_rng(407).integers(l, size=(3000, l))
    vals = grp[idx].sum(1)
    lo, hi = np.quantile(vals[:, 0] / vals[:, 1], [0.025, 0.975])
    return dict(
        n=len(y),
        weeks=l,
        start=d.game_date.min(),
        end=d.game_date.max(),
        log_loss=loss(y, p).mean(),
        brier=np.mean((p - y) ** 2),
        base_loss=loss(y, ref).mean(),
        delta=v.mean(),
        lo=lo,
        hi=hi,
    )
