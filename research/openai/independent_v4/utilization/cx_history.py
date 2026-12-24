"""CX independent research. Project schedules by date before selecting labels."""

from history import History
from inventory import *
import refit_2026 as base
import pandas as pd
import time

END = "2026-12-21"


def schedule(i):
    s = i.s
    if s == "NHL":
        v = json.loads(Path("versions.json").read_text())[s]
        path = (
            L
            / "data/artifacts/openai-utilization/u02/out"
            / v["directory"]
            / "history.parquet"
        )
        assert sha(path) == v["hashes"][path.name]
        fields = base.u02.COLUMNS + ["season"]
        g = pd.read_parquet(path, columns=fields, filters=[("day", "<=", END)])
        i.log["NHL-history.parquet"] = dict(
            sha256=sha(path), rows=len(g), fields=fields, release_id=v["directory"]
        )
        return g.assign(hn=g.h, an=g.a)
    if s == "NFL":
        g = i.read(
            "nflverse_schedules",
            "all",
            "game_id season gameday home_team away_team home_score away_score",
            "select * from t where cast(gameday as date)<=date '2026-12-21'",
        ).rename(columns={"home_team": "h", "away_team": "a", "gameday": "day"})
        g = g[g.season >= 2016].dropna().copy()
        g["hn"] = g.h
        g["an"] = g.a
    else:
        name = dict(NBA="abbreviation", NCAAB="display_name", NCAAF="team")[s]
        status = "status" if s == "NCAAF" else "status_type_completed"
        pred = "status='STATUS_FINAL'" if s == "NCAAF" else "status_type_completed"
        cols = (
            f"game_id season game_date home_id away_id home_{name} away_{name} home_score away_score {status}"
            + (" home_location away_location" if s == "NCAAB" else "")
        )
        g = pd.concat(
            [
                i.read(
                    "sdv_espn_schedules",
                    yr,
                    cols,
                    "select * from t where left(cast(game_date as varchar),10)<='2026-12-21' and "
                    + pred,
                )
                for yr in i.years
            ],
            ignore_index=True,
        ).rename(
            columns={
                "game_date": "day",
                "home_id": "h",
                "away_id": "a",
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
        g = g.dropna(subset=base.u02.COLUMNS).copy()
    g.day = g.day.astype(str).str[:10]
    for k in ["game_id", "h", "a"]:
        g[k] = g[k].astype(str).str.replace(r"\.0$", "", regex=True)
    assert g.day.max() <= END
    return g.sort_values(["day", "game_id"]).reset_index(drop=True)


def build(s):
    t = time.monotonic()
    i = History(s, "2026-12-22")
    g = schedule(i)
    dup = (
        g.duplicated(["day", "h", "a"], False)
        | g.game_id.duplicated(False)
        | (g.h == g.a)
    )
    invalid = (g.home_score == g.away_score) & (s != "NFL")
    z = g[~(dup | invalid)].reset_index(drop=True)
    base.ordered(z, s, END)
    d = O / s
    d.mkdir()
    z.to_parquet(d / "history.parquet", index=False)
    h = sha(d / "history.parquet")
    report = dict(
        sport=s,
        extracted=now(),
        release=M.stem,
        inputs=i.log,
        rows=len(z),
        duplicate_or_invalid=int(dup.sum()),
        nonfootball_ties=int(invalid.sum()),
        first=z.day.min(),
        last=z.day.max(),
        sha256=h,
    )
    dump(d / "source.json", report)
    print(s, len(z), report["last"], int(dup.sum()), int(invalid.sum()))
    rec = base.run(s, d / "history.parquet", M.stem, d / "baseline", END, h)
    print(s, rec["yearly_counts"], round(time.monotonic() - t, 2))


if __name__ == "__main__":
    build(sys.argv[1])
