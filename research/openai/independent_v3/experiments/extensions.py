"""Lagged NHL goalie mixture and five on five, plus NFL clean passing and NBA/NCAAB style."""

from experiments.cache import *
from experiments.evaluate import scores
from models.fit import forecast
from collections import defaultdict, deque


def goalie(d):
    gs = {}
    for p in sorted((O.parent / "goalie").glob("goalie*.json")):
        for g in json.loads(p.read_text()):
            gs.setdefault((str(g["gameId"]), g["homeRoad"]), []).append(g)
    hist = defaultdict(lambda: deque(maxlen=10))
    stat = defaultdict(lambda: np.zeros(2))
    result = []
    for _, day in d.groupby("game_date"):

        def pre(tm):
            prior = list(hist[tm])
            w = 0.8 ** np.arange(len(prior))
            p = np.array([(stat[k][0] + 90) / (stat[k][1] + 100) for k in prior[::-1]])
            if not prior:
                return np.array([0.90, 0.0, 1.0])
            return np.array(
                [w @ p / w.sum(), np.std(p), 1 - prior.count(prior[-1]) / len(prior)]
            )

        for r in day.itertuples():
            x, y = pre(r.home_team), pre(r.away_team)
            result.append(np.r_[x - y, x + y])
        for r in day.itertuples():
            for side, team in [("H", r.home_team), ("R", r.away_team)]:
                for g in gs.get((r.game_id, side), []):
                    k = g["playerId"]
                    if g["gamesStarted"]:
                        hist[team].append(k)
                    stat[k] = stat[k] * 0.97 + [g["saves"] or 0, g["shotsAgainst"] or 0]
    return np.array(result)


def extra(d, s):
    if s == "NHL":

        def get(k):
            return np.array(
                [
                    d["raw_game_xg5_" + k],
                    d["raw_game_xg_" + k] - d["raw_game_xg5_" + k],
                    d["raw_ext_" + k + "_hdxg"],
                    d["raw_game_shots_" + k],
                ]
            ).T

        h, a = get("home"), get("away")
    elif s == "NFL":

        def get(k):
            return d[
                [
                    "raw_ext_" + k + "_clean_" + n
                    for n in ["pass_epa", "off_epa", "cpoe"]
                ]
            ].values

        h, a = get("home"), get("away")
    elif s == "NCAAB":
        h, a = [
            d[[f"{n}_{k}" for n in ["efg", "orb_pct", "tov_pct", "ftr"]]].values
            for k in ["h", "a"]
        ]
    else:
        h, a = [
            np.column_stack([d["raw_game_ortg_" + k], d.actual_pace])
            for k in ["home", "away"]
        ]
    prior = defaultdict(lambda: deque(maxlen=12))
    out = []
    for _, day in d.groupby("game_date"):

        def pre(t):
            if not prior[t]:
                return np.zeros(h.shape[1] * 4)
            x = np.nan_to_num(np.array(prior[t]))
            return np.r_[x.mean(axis=0), x.std(axis=0)]

        for r in day.itertuples():
            x, y = pre(r.home_team), pre(r.away_team)
            out.append(np.r_[x - y, x + y])
        for r in day.itertuples():
            prior[r.home_team].append(np.r_[h[r.Index], a[r.Index]])
            prior[r.away_team].append(np.r_[a[r.Index], h[r.Index]])
    return np.array(out)


if __name__ == "__main__":
    rows = []
    for s in ["NHL", "NCAAB", "NFL", "NBA"]:
        start = time.monotonic()
        d, digest = data(s)
        features = np.load(O / (s + ".npz"))
        r = pd.read_csv(O / f"{s}.csv", dtype={"game_id": str})
        dates = pd.to_datetime(d.game_date).values.astype("datetime64[D]").astype(int)
        extras = {"style": extra(d, s)}
        if s == "NHL":
            extras["goalies"] = goalie(d)
            extras["both"] = np.column_stack(list(extras.values()))
        for name, z in extras.items():
            stop()
            all_p = []
            for k, a, b, *_ in json.loads((D / s / "folds.json").read_text()):
                if k == "outer":
                    p, *_ = forecast(
                        np.column_stack([features["full"], z]),
                        d[["m", "t"]].values,
                        dates,
                        a,
                        b,
                        SPEC[s][2],
                        features["vol"],
                        features["early"],
                    )
                    all_p.extend(p)
            r[name] = all_p
            g = r.dropna(subset=["y"])
            rows.append(
                dict(
                    sport=s,
                    variant=name,
                    seconds=time.monotonic() - start,
                    **scores(g.game_date, g[name], g.y, g.full),
                )
            )
            print(s, name, rows[-1]["delta"])
        r.to_csv(O / f"{s}-ext.csv", index=False)
    pd.DataFrame(rows).to_csv(O / "extensions.csv", index=False)
