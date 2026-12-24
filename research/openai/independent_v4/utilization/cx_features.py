"""Independent CX event innovations, player continuity and dated NCAAB inputs."""

from history import History
from inventory import *
from u02 import norm, ROOT
import numpy as np, pandas as pd, csv, time
from collections import defaultdict, deque
from bisect import bisect_right


def workloads(i, y):
    s = i.s
    if s in ["NBA", "NCAAB"]:
        src = "sdv_espn_player_box"
        fields = "game_id team_id athlete_id minutes"
        sql = "select game_id,team_id,athlete_id,sum(try_cast(minutes as double)) as workload from t group by all"
    elif s == "NHL":
        src = "moneypuck_shots"
        fields = "game_id homeTeamCode awayTeamCode isHomeTeam goalieIdForShot"
        sql = f"select {y}*1000000+game_id,case when isHomeTeam=1 then awayTeamCode else homeTeamCode end,goalieIdForShot,count(*) from t group by all"
    elif s == "NFL":
        src = "nflverse_snap_counts"
        fields = "game_id team pfr_player_id offense_snaps defense_snaps"
        sql = "select game_id,team,pfr_player_id,sum(offense_snaps+defense_snaps) from t group by all"
    else:
        src = "sdv_espn_pbp"
        fields = "game_id start.team.id passer_player_id rusher_player_id"
        sql = 'select game_id,"start.team.id",coalesce(passer_player_id,rusher_player_id),count(*) from t group by all'
    z = i.read(src, y, fields, sql).dropna()
    z.columns = ["game", "team", "player", "mass"]
    for c in ["game", "team", "player"]:
        z[c] = z[c].astype(str).str.replace(r"\.0$", "", regex=True)
    return z[z.mass > 0]


def rotation(i, g):
    res = {}
    history = {}
    total = 0
    for yr in i.years:
        z = workloads(i, yr)
        total += len(z)
        teams = defaultdict(dict)
        for game, t, p, mass in z.itertuples(index=False, name=None):
            teams[game, t][p] = float(mass)
        for r in g[g.season == yr].itertuples():
            for t in [r.h, r.a]:
                load = teams.get((r.game_id, t))
                if not load:
                    continue
                totalmass = sum(load.values())
                probs = {p: v / totalmass for p, v in load.items()}
                old = history.get(t, {})
                res[r.game_id, t] = (
                    sum(min(old.get(p, 0), v) for p, v in probs.items()),
                    sum(v * v for v in probs.values()),
                )
                history[t] = probs
    print(i.s, "workload groups", total, "team games", len(res))
    return res


def kenpom(g, log):
    teams = defaultdict(set)
    archive = defaultdict(list)
    for c, t in [("home_location", "h"), ("away_location", "a")]:
        for name, k in g[[c, t]].drop_duplicates().values:
            if isinstance(name, str):
                teams[norm(name)].add(k)
    for f in sorted([*ROOT.glob("preseason_*.json"), *ROOT.glob("kenpom_pit_*.csv")]):
        check()
        ispre = f.suffix == ".json"
        if not ispre and f.stem[-10:] > "2026-12-19":
            continue
        rows = (
            json.loads(f.read_text())
            if ispre
            else list(csv.DictReader(f.read_text(encoding="utf-8-sig").splitlines()))
        )
        fields = (
            ["TeamName", "AdjOE", "AdjDE", "AdjTempo"]
            if ispre
            else ["Team", "AdjO", "AdjD", "AdjT"]
        )
        log[f.name] = dict(
            sha256=sha(f),
            rows=len(rows),
            fields=fields + ["ArchiveDate", "Preseason", "Provenance"],
            release_id=f.stem,
        )
        for r in rows:
            day = r["ArchiveDate"]
            season = int(day[:4]) + (day[5:7] >= "07")
            assert r["Provenance"] == "OFFICIAL_KENPOM_API" and (
                r["Preseason"] is True and r["Season"] == season
                if ispre
                else r["Preseason"] == "False" and day == f.stem[-10:]
            )
            ids = teams[norm(r[fields[0]])]
            if len(ids) == 1:
                archive[next(iter(ids)), season, ispre].append(
                    (day, [float(r[k]) for k in fields[1:]])
                )

    def val(t, y, day, pre):
        a = archive[t, y, pre]
        idx = bisect_right(a, (day, [float("inf")])) - 1
        if idx < 0 or (idx and a[idx][0] == a[idx - 1][0]):
            return None
        if (
            not pre
            and (dt.date.fromisoformat(day) - dt.date.fromisoformat(a[idx][0])).days > 6
        ):
            return None
        return a[idx][1]

    def pair(r, limit):
        for pre in [False, True]:
            h, a = [val(t, r.season, limit, pre) for t in (r.h, r.a)]
            if h and a:
                ho, hd, ht = h
                ao, ad, at = a
                return [
                    ho - ao,
                    ad - hd,
                    ht + at - 140,
                    (ho - ao + ad - hd) * (ht + at - 140) / 20,
                    1.0,
                    float(pre),
                ]
        return [0.0] * 6

    return pair


def features(g, loads, kp):
    st = defaultdict(lambda: np.zeros(10))
    last = {}
    pending = deque()

    def team(k, t):
        age = t - last.get(k, t)
        return st[k] * np.exp2(-age / 200)

    out = []
    for r in g.itertuples():
        day = dt.date.fromisoformat(r.day).toordinal()
        while pending and pending[0][0] < day - 1:
            t, u = pending.popleft()
            h, a = u.h, u.a
            for k in (h, a):
                st[k] = team(k, t)
                last[k] = t
            err = u.home_score - u.away_score - (st[h][0] - st[a][0])
            e = u.eh - u.ea - (st[h][3] - st[a][3])
            for k, sg in [(h, 1), (a, -1)]:
                v = st[k]
                v[0] += 0.10 * sg * err
                v[1:3] = 0.8 * v[1:3] + 0.2 * np.array([u.home_score + u.away_score, 1])
                if np.isfinite(e):
                    v[3] += 0.10 * sg * e
                    v[4] = 0.82 * v[4] + 0.18
                v[5:7] = 0.72 * v[5:7] + 0.28 * np.array([sg * err, abs(err)])
                if (u.game_id, k) in loads:
                    v[7:] = 0.65 * v[7:] + 0.35 * np.array([*loads[u.game_id, k], 1.0])
        x, y = team(r.h, day), team(r.a, day)
        z = [
            x[0] - y[0],
            x[1] + y[1],
            x[2] + y[2],
            abs(x[0] - y[0]),
            x[3] - y[3],
            x[4] + y[4],
            x[5] - y[5],
            x[6] + y[6],
            x[7] - y[7],
            x[8] - y[8],
            x[7] + y[7],
            x[9] + y[9],
        ]
        if kp:
            z += kp(r, dt.date.fromordinal(day - 2).isoformat())
        out.append(z)
        if not r.query and r.home_score != r.away_score:
            pending.append((day, r))
    return np.asarray(out)


def prepare(s):
    t = time.monotonic()
    d = O / s
    g = pd.read_parquet(d / "history.parquet")
    assert (
        sha(d / "history.parquet")
        == json.loads((d / "source.json").read_text())["sha256"]
    )
    i = History(s, "2026-12-22")
    if s == "NHL":
        i.curve()
    g = i.enhanced(g)
    ev = i.log.copy()
    i.log = {}
    load = rotation(i, g)
    rot = i.log.copy()
    klog = {}
    kp = kenpom(g, klog) if s == "NCAAB" else None
    g["query"] = False
    g["lead"] = 0
    parts = [g]
    for n in [1, 2]:
        z = g[g.day >= "2025-01-01"].copy()
        z.day = (pd.to_datetime(z.day) - pd.Timedelta(days=n)).dt.strftime("%Y-%m-%d")
        z["query"] = True
        z["lead"] = n
        z[["home_score", "away_score", "eh", "ea"]] = np.nan
        parts.append(z)
    f = pd.concat(parts, ignore_index=True).sort_values(
        ["day", "game_id"], kind="stable"
    )
    X = features(f, load, kp)
    a = np.argsort(f.index)
    arr = X[a]
    assert np.isfinite(arr).all()
    dest = d / "features.npy"
    with dest.open("xb") as o:
        np.save(o, arr)
    names = "rating_gap volume_sum volume_mass absolute_gap play_gap play_mass short_form volatility continuity_gap concentration_gap continuity_sum rotation_mass".split()
    if kp:
        names += "kp_offense kp_defense kp_tempo kp_interaction kp_present kp_preseason".split()
    dump(
        d / "features.json",
        dict(
            sport=s,
            utc=now(),
            elapsed=time.monotonic() - t,
            names=names,
            sha256=sha(dest),
            event_sources=ev,
            rotation_sources=rot,
            kp_sources=klog,
            valid_event_games=int((g.eh - g.ea).notna().sum()),
            paired_rotation_games=sum(
                (r.game_id, r.h) in load and (r.game_id, r.a) in load
                for r in g.itertuples()
            ),
            shot=i.shot,
            rows=len(g),
        ),
    )
    print(s, arr.shape, round(time.monotonic() - t, 1))


if __name__ == "__main__":
    prepare(sys.argv[1])
