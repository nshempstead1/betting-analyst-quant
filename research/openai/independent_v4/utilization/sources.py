from inventory import *
import pandas as pd, numpy as np, duckdb
from scipy.special import expit
from scipy.optimize import minimize

D = (
    L
    / "data/sportsdataio_discovery/manifests/releases/dlab_v2_20261222T230020Z_944889.json"
)
db = duckdb.connect(
    config={"threads": 1, "memory_limit": "420MB", "enable_external_access": True}
)
db.execute("set temp_directory='" + str(O) + "/spill'")


class Inputs:
    def __init__(self, s):
        self.s = s
        self.last = 2026 if s in ["NBA", "NCAAB"] else 2025
        self.years = list(range(self.last - 2, self.last + 1))
        self.log = {}

    def read(self, source, year, cols, sql="select * from t"):
        check()
        if source == "cache":
            p = Path("/opt/betting-analyst-quant/data/cache/nhl_games.csv")
            h = sha(p)
            k = p.name
            z = pd.read_csv(p, usecols=cols.split())
            assert h == sha(p)
            self.log[k] = dict(
                sha256=h, release_id="cache-" + h, rows=len(z), fields=cols.split()
            )
            return z
        market = source == "pregame_odds"
        m = json.loads((D if market else M).read_text())
        (r,) = [
            r
            for r in m["datasets"]
            if r["sport"] == self.s
            and r["season"] == year
            and (
                r["dataset"] == source
                if market
                else r["source"] == source
                and r["data_class"] in ("RAW_EVENT", "RAW_BOX_STATS", "SCHEDULE_VENUE")
            )
        ]
        if market:
            p = Path(r["object_path"])
            assert (
                r["pit_status"] == "VERIFIED_PREGAME"
                and r["confirmatory_backtest_eligible"]
                and r["unscrambled_verified"]
                and sha(p) == r["sha256"]
            )
            q = pq.ParquetFile(p)
        else:
            q = verify(r)
        assert set(cols.split()) <= set(q.schema_arrow.names), (
            self.s,
            year,
            set(cols.split()) - set(q.schema_arrow.names),
        )
        k = r["dataset_key"]
        self.log[k] = dict(
            sha256=r["sha256"],
            release_id=m["release_id"],
            rows=r["rows"],
            fields=cols.split(),
        )
        fields = ",".join('"' + x + '"' for x in cols.split())
        return db.execute(
            f"with t as (select {fields} from read_parquet(?)) " + sql,
            [r["object_path"]],
        ).df()

    def games(self):
        s = self.s
        if s in ["NHL", "NFL"]:
            day = "game_date" if s == "NHL" else "gameday"
            g = self.read(
                "cache" if s == "NHL" else "nflverse_schedules",
                "all",
                f"game_id season {day} home_team away_team home_score away_score",
            )
            g = g.rename(columns={day: "day", "home_team": "h", "away_team": "a"})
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
                        f"game_id season game_date home_id away_id home_{name} away_{name} home_score away_score {ok}",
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
        g.game_id = g.game_id.astype(str)
        g = g[
            (g.home_score != g.away_score)
            & (g.day < "2026-07-01")
            & ~g.game_id.duplicated(False)
            & (g.h != g.a)
        ]
        return g.sort_values(["day", "game_id"]).reset_index(drop=True)

    def shots(self, y):
        a = self.read(
            "moneypuck_shots", y, "game_id isHomeTeam xCord yCord goal period"
        )
        a = a.dropna().copy()
        a = a[(a.period <= 4) & (a.xCord.abs() <= 100) & (a.yCord.abs() <= 43)]
        x = 89 - a.xCord.abs()
        z = a.yCord.abs()
        X = np.column_stack([np.ones(len(a)), np.hypot(x, z) / 30, np.arctan2(z, x)])
        if y == 2022:
            Y = a.goal.to_numpy(float)
            res = minimize(
                lambda b: np.logaddexp(0, X @ b).sum() - Y @ (X @ b) + b @ b,
                np.zeros(3),
                jac=lambda b: X.T @ (expit(X @ b) - Y) + 2 * b,
                method="BFGS",
                tol=1e-3,
            )
            assert res.success, (res.message, res.jac)
            self.shot = dict(
                coefficients=res.x.tolist(),
                training_examples=len(a),
                games=a.game_id.nunique(),
                season=y,
                features=["constant", "distance_30ft", "angle_radians"],
            )
            return
        a["xg"] = expit(X @ self.shot["coefficients"])
        a["game_id"] = (y * 1000000 + a.game_id).astype(str)
        return (
            a.groupby(["game_id", "isHomeTeam"])
            .xg.sum()
            .unstack()
            .rename(columns={1: "eh", 0: "ea"})
            .reset_index()
        )

    def events(self, y):
        s = self.s
        if s == "NHL":
            return self.shots(y)
        if s in ["NBA", "NCAAB"]:
            # Segment consecutive offensive actions, keeping OREBs and FT sequences together.
            cols = "game_id game_play_number period_number team_id home_team_id away_team_id type_text"
            sql = """select game_id,count(*) filter(where tm=h) eh,count(*) filter(where tm=a) ea from (
   select game_id,team_id tm,home_team_id h,away_team_id a,lag(team_id) over(partition by game_id,period_number order by game_play_number) prev
   from t where team_id in (home_team_id,away_team_id) and regexp_matches(lower(type_text),'shot|layup|dunk|turnover|free *throw|tipin|offensive rebound') and lower(type_text) not like '%block%')
   where prev is distinct from tm group by game_id"""
        else:
            if s == "NFL":
                cols = "game_id posteam home_team away_team yards_gained down ydstogo play_type"
                a = "select game_id,posteam tm,home_team h,away_team a,yards_gained gain,down d,ydstogo need from t where play_type in ('run','pass')"
            else:
                cols = "game_id start.team.id homeTeamId awayTeamId statYardage start.down start.distance type.text"
                a = """select game_id,"start.team.id" tm, homeTeamId h,awayTeamId a,statYardage gain,"start.down" d,"start.distance" need from t where "type.text" in ('Rush','Pass Reception','Pass Incompletion','Sack','Rushing Touchdown','Passing Touchdown','Interception Return')"""
            sql = f"""select game_id,avg(u) filter(where tm=h) eh,avg(u) filter(where tm=a) ea from
   (select *,case when gain>=need*(case d when 1 then 0.45 when 2 then 0.65 else 1 end) then 1 else 0 end u from ({a}) where d between 1 and 4 and need>0 and gain is not null)
   group by game_id having count(*) filter(where tm=h)>=20 and count(*) filter(where tm=a)>=20"""
        z = self.read("nflverse_pbp" if s == "NFL" else "sdv_espn_pbp", y, cols, sql)
        z.game_id = z.game_id.astype(str)
        return z

    def enhanced(self, g):
        if self.s == "NHL":
            self.shots(2022)
        f = pd.concat([self.events(y) for y in self.years])
        g = g.merge(f, on="game_id", how="left", validate="1:1")
        if self.s in ["NBA", "NCAAB"]:
            pace = (g.eh + g.ea) / 2
            good = pace.between(42, 155) & ((g.eh - g.ea).abs() <= 6)
            g.eh = (100 * g.home_score / pace).where(good)
            g.ea = (100 * g.away_score / pace).where(good)
        assert g.eh.notna().any()
        return g

    def prices(self, g):
        z = self.read(
            "pregame_odds",
            self.last + int(self.s == "NHL"),
            "home_team away_team date_time_utc updated_utc created_utc home_moneyline away_moneyline sportsbook",
        )
        t = pd.to_datetime(z.date_time_utc, utc=True)
        z["day"] = t.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        ok = (
            (pd.to_datetime(z.updated_utc, utc=True) < t)
            & (pd.to_datetime(z.created_utc, utc=True) < t)
            & (z.sportsbook == "Consensus")
        )

        def odds(x):
            x = x.astype(float)
            return np.where(x > 0, 100 / (100 + x.abs()), x.abs() / (100 + x.abs()))

        h, a = odds(z.home_moneyline), odds(z.away_moneyline)
        z["q"] = h / (h + a)
        z = z[
            ok & (z.home_moneyline.abs() >= 100) & (z.away_moneyline.abs() >= 100)
        ].rename(columns={"home_team": "hn", "away_team": "an"})
        k = ["day", "hn", "an"]
        z = z[~z.duplicated(k, False)]
        return g.merge(z[k + ["q"]], on=k, how="left", validate="m:1")
