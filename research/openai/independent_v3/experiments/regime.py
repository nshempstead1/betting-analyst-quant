"""Two-speed score-driven local ratings with a discounted predictive likelihood gate."""

from experiments.cache import *
from experiments.evaluate import scores
from models.fit import forecast
from collections import defaultdict
from scipy.special import expit


def state(d, s):
    total, h, sd, _ = SPEC[s]
    ratings = defaultdict(lambda: np.zeros((2, 2)))
    belief = defaultdict(float)
    last = {}
    out = []
    for day, g in d.groupby("game_date"):
        stop()
        for t in set(g.home_team) | set(g.away_team):
            if last.get(t, g.season.iat[0]) != g.season.iat[0]:
                ratings[t] *= np.array([[0.65], [0.20]])
                belief[t] = 0
            last[t] = g.season.iat[0]
        updates = []
        for r in g.itertuples():
            a, b = r.home_team, r.away_team
            mu = ratings[a] + ratings[b] * [-1, 1]
            prob = expit(0.5 * (belief[a] + belief[b]))
            mix = mu[0] + prob * (mu[1] - mu[0])
            out.append(np.r_[mu.ravel(), mix, prob, abs(mu[0] - mu[1])])
            target = np.array([r.m - h * (1 - r.neutral_site), r.t - total])
            if (
                s in ["NCAAB", "NBA"]
                and np.isfinite(r.actual_pace)
                and r.actual_pace > 0
            ):
                target[0] *= np.clip(
                    (68 if s == "NCAAB" else 101) / r.actual_pace, 0.8, 1.2
                )
            if s == "NHL":
                target[0] = 0.5 * target[0] + 0.5 * (
                    r.raw_game_xg_home - r.raw_game_xg_away
                )
            err = (target - mu) / sd
            evidence = -2 * np.log1p((err**2) / 4).sum(axis=1)
            update = sd * np.tanh(err) * np.array([[0.075], [0.26]])
            for tm, sg in [(a, 1), (b, -1)]:
                updates.append((tm, update * [sg, 1], evidence[1] - evidence[0]))
        for tm, step, ll in updates:
            ratings[tm] += step
            belief[tm] = np.clip(0.85 * belief[tm] + ll, -6, 6)
    return np.array(out)


if __name__ == "__main__":
    rows = []
    for s in SPEC:
        start = time.monotonic()
        d, _ = data(s)
        f = np.load(O / (s + ".npz"))
        x = state(d, s)
        dates = pd.to_datetime(d.game_date).values.astype("datetime64[D]").astype(int)
        g = pd.read_csv(O / f"{s}.csv")
        pred = []
        for k, a, b, *_ in json.loads((D / s / "folds.json").read_text()):
            if k != "outer":
                continue
            p, *_ = forecast(
                np.column_stack([f["full"], x]),
                d[["m", "t"]].values,
                dates,
                a,
                b,
                SPEC[s][2],
                f["vol"],
                f["early"],
            )
            pred.extend(p)
        g["regime"] = pred
        g.to_csv(O / f"{s}-switch.csv", index=False)
        g = g.dropna(subset=["y"])
        rows.append(
            dict(
                sport=s,
                seconds=time.monotonic() - start,
                **scores(g.game_date, g.regime, g.y, g.full),
            )
        )
        print(s, rows[-1]["delta"])
    pd.DataFrame(rows).to_csv(O / "regime.csv", index=False)
