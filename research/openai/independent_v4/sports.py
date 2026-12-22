"""Player states update after a whole date. No current participants are used as forecasts."""

from base import *
import numpy as np, pandas as pd
from collections import defaultdict, deque, Counter


def games(s):
    return pd.read_csv(T / f"dev/{s}/data.csv", dtype={"game_id": str}).sort_values(
        ["game_date", "game_id"]
    )


def nhl():
    goalie = defaultdict(lambda: np.zeros(2))
    teams = defaultdict(lambda: deque(maxlen=12))
    shape = defaultdict(lambda: np.zeros(3))
    gs = defaultdict(list)
    for p in sorted((T / "goalie").glob("goalie*.json")):
        for x in json.loads(p.read_text()):
            gs[str(x["gameId"]), x["homeRoad"]].append(x)

    def pre(t):
        hist = list(teams[t])
        w = 0.82 ** np.arange(len(hist))
        if not hist:
            return np.r_[0.0, 0.03, 0.0, shape[t]]
        mix = Counter()
        for key, mass in zip(reversed(hist), w / w.sum()):
            mix[key] += mass
        quality = second = 0.0
        for key, weight in mix.items():
            sv, n = goalie[key]
            p = (sv + 180) / (n + 200)
            quality += weight * p
            second += weight * (p * p + p * (1 - p) / (n + 201))
        return np.r_[
            quality - 0.90,
            np.sqrt(max(0, second - quality**2)),
            sum(v * v for v in mix.values()),
            shape[t],
        ]

    rows = []
    for _, day in games("NHL").groupby("game_date"):
        for r in day.itertuples():
            a, b = pre(r.home_team), pre(r.away_team)
            rows.append(
                [r.game_id, a[0] - b[0], a[1] + b[1], a[2] - b[2], *(a[3:] - b[3:])]
            )
        for r in day.itertuples():
            for team, k, sg in [(r.home_team, "H", 1), (r.away_team, "R", -1)]:
                for x in gs[r.game_id, k]:
                    key = x["playerId"]
                    if x["gamesStarted"]:
                        teams[team].append(key)
                    goalie[key] = 0.96 * goalie[key] + [
                        x["saves"] or 0,
                        x["shotsAgainst"] or 0,
                    ]
                delta = r.raw_game_xg_home - r.raw_game_xg_away
                info = np.nan_to_num(
                    [
                        delta,
                        r.raw_game_xg5_home - r.raw_game_xg5_away,
                        r.raw_ext_home_hdxg - r.raw_ext_away_hdxg,
                    ]
                )
                shape[team] = 0.88 * shape[team] + 0.12 * (
                    sg * info
                    - 0.35
                    * (shape[team] - shape[r.away_team if sg == 1 else r.home_team])
                )
    return pd.DataFrame(
        rows,
        columns=[
            "game_id",
            "save",
            "uncertainty",
            "concentration",
            "xg",
            "five",
            "danger",
        ],
    )


def nfl():
    import pyarrow.parquet as pq

    stats = defaultdict(list)
    for p in sorted(I.glob("202?.parquet")):
        stop()
        for batch in pq.ParquetFile(p).iter_batches(
            batch_size=20000,
            columns=["game_id", "posteam", "passer_player_id", "epa", "qb_dropback"],
            use_threads=False,
        ):
            x = batch.to_pandas().dropna()
            for (game, t, qb), g in x[x.qb_dropback == 1].groupby(
                ["game_id", "posteam", "passer_player_id"]
            ):
                stats[game, t].append((qb, g.epa.clip(-2, 2).sum(), len(g)))
    state = defaultdict(lambda: np.zeros(2))
    hist = defaultdict(lambda: deque(maxlen=5))

    def pre(t):
        mass = Counter()
        for i, starts in enumerate(reversed(hist[t])):
            for key, _, n in starts:
                mass[key] += n * 0.58**i
        if not mass:
            return np.array([0.0, 0.0, 0.0])
        w = np.array(list(mass.values()))
        w = w / w.sum()
        z = np.array([state[k][0] / (state[k][1] + 160) for k in mass])
        return np.array([w @ z, w.max(), np.sqrt(w @ (z - w @ z) ** 2)])

    rows = []
    for _, day in games("NFL").groupby("game_date"):
        for r in day.itertuples():
            x, y = pre(r.home_team), pre(r.away_team)
            rows.append([r.game_id, x[0] - y[0], x[1] - y[1], x[2] + y[2]])
        for r in day.itertuples():
            for tm in [r.home_team, r.away_team]:
                group = stats[r.game_id, tm]
                hist[tm].append(group)
                for k, v, n in group:
                    state[k] = 0.91 * state[k] + [v, n]
    return pd.DataFrame(rows, columns=["game_id", "latent", "certainty", "mixture"])


def read(name):
    old = "injury_report" if name == "nba" else name
    return pd.concat(
        [pd.read_parquet(I / "reaction" / f"{old}2025.parquet")]
        + [pd.read_parquet(I / f"{name}{y}.parquet") for y in (2026, 2027)],
        ignore_index=True,
    )


def nba():
    # Toronto, Charlotte and Brooklyn have non-geographic team IDs.
    ids = "ATL BOS CLE NOP CHI DAL DEN GSW HOU LAC LAL MIA MIL MIN BKN NYK ORL IND PHI PHX POR SAC SAS OKC TOR UTA MEM WAS DET CHA".split()
    team = {str(1610612737 + i): name for i, name in enumerate(ids)}
    clubs = read("games")
    clubs["day"] = clubs.game_date.astype(str)
    for side in ["home", "away"]:
        clubs[side + "_team"] = clubs[side + "_team_id"].map(team)
    cal = games("NBA")[["game_id", "game_date", "home_team", "away_team"]].rename(
        columns={"game_id": "key", "game_date": "day"}
    )
    keys = ["day", "home_team", "away_team"]
    d = cal.merge(clubs.dropna(subset=keys), on=keys, validate="1:1")
    sch = pd.concat(
        [
            pd.read_csv(I / "games.csv").query("sport=='NBA'"),
            pd.read_csv(I / "reaction/schedule.csv"),
        ]
    )[keys + ["start"]].drop_duplicates(keys)
    d = d.merge(sch, on=keys, how="left", validate="1:1")
    d.start = pd.to_datetime(d.start, utc=True, format="mixed")
    box = read("player_game_logs")
    box = box[~box.game_id.str.startswith("001")].copy()
    box["usage"] = box.fga + 0.44 * box.fta + box.tov
    box["impact"] = (
        box.pts - 1.08 * box.usage + 0.5 * box.ast + 0.2 * box.reb + 0.7 * box.stl
    )
    box = box.groupby(["game_id", "team_id"])
    news = (
        read("nba")
        .dropna(subset=["player_id"])
        .sort_values("report_time")
        .groupby("game_id")
    )
    roster = defaultdict(lambda: deque(maxlen=12))

    def prediction(tm, absent):
        hist = roster[tm]
        if len(hist) < 5:
            return None
        w = 0.82 ** np.arange(len(hist))
        x = defaultdict(lambda: np.zeros(3))
        for weight, g in zip(w / w.sum(), reversed(hist)):
            for pid, vals in g.items():
                x[pid] += weight * vals
        z = np.array(list(x.values()))
        mins, usage, impact = z.T
        known = np.array([k not in absent for k in x])
        base = mins * 240 / max(1, mins.sum())
        alloc = base * known
        for _ in range(10):
            room = np.maximum(0, 42 - alloc) * known
            weights = room * np.sqrt(1 + mins)
            if weights.sum() == 0:
                break
            alloc += np.minimum(
                room, weights / weights.sum() * max(0, 240 - alloc.sum())
            )
        touches = alloc * (usage + 2) / (mins + 5)
        redistributed = touches / max(1, touches.sum())
        return np.array(
            [
                base[~known].sum(),
                (alloc - base) @ (impact / (mins + 12)),
                redistributed @ redistributed,
                base[[k not in hist[-1] for k in x]].sum(),
            ]
        )

    rows = []
    for day, g in d.groupby("day"):
        stop()
        for r in g.itertuples():
            if pd.isna(r.start) or r.game_id not in news.groups:
                continue
            reports = news.get_group(r.game_id)
            for lead in [360, 60]:
                prior = reports[
                    reports.report_time <= r.start - pd.Timedelta(minutes=lead)
                ].drop_duplicates(["team_id", "player_id"], keep="last")
                if prior.team_id.nunique() != 2:
                    continue
                out = set(prior[prior.status == "Out"].player_id)
                a, b = prediction(r.home_team_id, out), prediction(r.away_team_id, out)
                if a is not None and b is not None:
                    rows.append([r.key, lead, *(a - b)])
        for r in g.itertuples():
            for tm in [r.home_team_id, r.away_team_id]:
                if (r.game_id, tm) not in box.groups:
                    continue
                b = box.get_group((r.game_id, tm))
                roster[tm].append(
                    {
                        i.player_id: np.nan_to_num([i.min, i.usage, i.impact])
                        for i in b.itertuples()
                        if i.min > 0
                    }
                )
    return pd.DataFrame(
        rows, columns=["game_id", "lead", "lost", "impact", "redistribution", "change"]
    )


if __name__ == "__main__":
    for f in [nhl, nfl, nba]:
        if (O / (f.__name__ + "-state.csv")).exists():
            continue
        stop()
        start = time.monotonic()
        rows = f()
        print(
            f.__name__,
            len(rows),
            rows.iloc[:, 1:].std().round(5).tolist(),
            round(time.monotonic() - start, 1),
        )
        rows.to_csv(O / (f.__name__ + "-state.csv"), index=False)
