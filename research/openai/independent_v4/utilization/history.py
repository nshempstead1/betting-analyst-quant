"""U02 historical and daily event extraction. No market or provider ratings here."""

import sources
from sources import *


class History(Inputs):
    def __init__(self, s, day, live=False):
        super().__init__(s)
        self.day = day
        self.years = (
            [self.last + 1]
            if live
            else list(range(2022 if s == "NHL" else 2016, self.last + 2))
        )
        if live:
            manifest = L / "raw_warehouse/manifests/active_manifest.json"
            rid = json.loads(manifest.read_text())["release_id"]
            sources.M = manifest.parent / "releases" / (rid + ".json")
        self.release = sha(sources.M)
        self.shot = None

    def curve(self):
        blocks = []
        for y in range(2015, 2022):
            a, X = self.design(y)
            blocks.append((X, a.goal.to_numpy(float), a.game_id.nunique()))
        X = np.vstack([u for u, v, n in blocks])
        Y = np.concatenate([v for u, v, n in blocks])
        b = np.zeros(X.shape[1])
        for _ in range(15):
            p = expit(X @ b)
            step = np.linalg.solve(
                X.T @ ((p * (1 - p))[:, None] * X) + 2 * np.eye(len(b)),
                X.T @ (p - Y) + 2 * b,
            )
            b -= step
            if abs(step).max() < 1e-8:
                break
        assert abs(step).max() < 1e-7
        self.shot = dict(
            coefficients=b.tolist(),
            examples=len(X),
            games=sum(n for u, v, n in blocks),
            seasons=list(range(2015, 2022)),
            features=["constant", "distance", "angle", "skater_advantage", "empty_net"],
        )

    def design(self, y):
        a = self.read(
            "moneypuck_shots",
            y,
            "game_id isHomeTeam xCord yCord period homeSkatersOnIce awaySkatersOnIce homeEmptyNet awayEmptyNet"
            + (" goal" if y < 2022 else ""),
        ).dropna()
        a = a[(a.period <= 4) & (a.xCord.abs() <= 100) & (a.yCord.abs() <= 43)]
        x = 89 - a.xCord.abs()
        z = a.yCord.abs()
        home = a.isHomeTeam.astype(bool)
        adv = (a.homeSkatersOnIce.astype(float) - a.awaySkatersOnIce) * np.where(
            home, 1, -1
        )
        return a, np.column_stack(
            [
                np.ones(len(a)),
                np.hypot(x, z) / 30,
                np.arctan2(z, x),
                adv,
                np.where(home, a.awayEmptyNet, a.homeEmptyNet),
            ]
        ).astype(float)

    def shots(self, y):
        a, X = self.design(y)
        a["quality"] = expit(X @ self.shot["coefficients"])
        a["game_id"] = (y * 1000000 + a.game_id).astype(str)
        return (
            a.groupby(["game_id", "isHomeTeam"])
            .quality.sum()
            .unstack()
            .rename(columns={1: "eh", 0: "ea"})
            .reset_index()
        )

    def games(self):
        s = self.s
        if s in ["NHL", "NFL"]:
            day = "game_date" if s == "NHL" else "gameday"
            g = self.read(
                "cache" if s == "NHL" else "nflverse_schedules",
                "all",
                f"game_id season {day} home_team away_team home_score away_score"
                + (" home_win went_ot" if s == "NHL" else ""),
            )
            g = g.rename(columns={day: "day", "home_team": "h", "away_team": "a"})
            if s == "NHL":
                tie = g.home_score.eq(g.away_score) & g.went_ot.eq(1)
                g.loc[tie, "home_score"] += g.loc[tie, "home_win"]
                g.loc[tie, "away_score"] += 1 - g.loc[tie, "home_win"]
            g["hn"] = g.h
            g["an"] = g.a
        else:
            name = {"NBA": "abbreviation", "NCAAB": "display_name", "NCAAF": "team"}[s]
            ok = "status" if s == "NCAAF" else "status_type_completed"
            g = pd.concat(
                [
                    self.read(
                        "sdv_espn_schedules",
                        y,
                        f"game_id season game_date home_id away_id home_{name} away_{name} home_score away_score {ok}"
                        + (" home_location away_location" if s == "NCAAB" else ""),
                    )
                    for y in self.years
                ],
                ignore_index=True,
            )
            g = g[g[ok].isin(["STATUS_FINAL", True])].rename(
                columns={
                    "home_id": "h",
                    "away_id": "a",
                    "game_date": "day",
                    "home_" + name: "hn",
                    "away_" + name: "an",
                }
            )
            if s == "NCAAF":
                g.day = (
                    pd.to_datetime(g.day, utc=True, format="mixed")
                    .dt.tz_convert("America/New_York")
                    .dt.date
                )
        g = g[g.season.isin(self.years)].dropna().copy()
        g.day = g.day.astype(str).str[:10]
        g.game_id = g.game_id.astype(str).str.replace(r"\.0$", "", regex=True)
        for k in ["h", "a"]:
            g[k] = g[k].astype(str).str.replace(r"\.0$", "", regex=True)
        g = g[
            (g.home_score != g.away_score)
            & (g.day < self.day)
            & ~g.game_id.duplicated(False)
            & (g.h != g.a)
        ]
        return g.sort_values(["day", "game_id"]).reset_index(drop=True)

    def enhanced(self, g):
        if self.s == "NHL":
            assert self.shot
        f = pd.concat([self.events(y) for y in self.years])
        g = g.merge(f, on="game_id", how="left", validate="1:1")
        if self.s in ["NBA", "NCAAB"]:
            pace = (g.eh + g.ea) / 2
            good = pace.between(42, 155) & ((g.eh - g.ea).abs() <= 6)
            g.eh = (100 * g.home_score / pace).where(good)
            g.ea = (100 * g.away_score / pace).where(good)
        assert g.eh.notna().any()
        return g
