import json
from pathlib import Path

import pandas as pd


def read(name):
    old = "injury_report" if name == "nba" else name
    return pd.concat(
        [pd.read_parquet(f"{old}2025.parquet")]
        + [pd.read_parquet(f"../{name}{y}.parquet") for y in (2026, 2027)],
        ignore_index=True,
    )


def events():
    ids = [
        "ATL",
        "BOS",
        "CLE",
        "NOP",
        "CHI",
        "DAL",
        "DEN",
        "GSW",
        "HOU",
        "LAC",
        "LAL",
        "MIA",
        "MIL",
        "MIN",
        "BKN",
        "NYK",
        "ORL",
        "IND",
        "PHI",
        "PHX",
        "POR",
        "SAC",
        "SAS",
        "OKC",
        "TOR",
        "UTA",
        "MEM",
        "WAS",
        "DET",
        "CHA",
    ]
    team = {str(1610612737 + i): name for i, name in enumerate(ids)}
    clubs = read("games")
    clubs["day"] = clubs.game_date.astype(str)
    for side in ["home", "away"]:
        clubs[side + "_team"] = clubs[side + "_team_id"].map(team)
    g = (
        pd.read_csv("../games.csv")
        .query("sport=='NBA' and day<'2026-12-15'")
        .drop(columns=["game_id", "p"])
    )
    if Path("schedule.csv").exists():
        g = pd.concat([g, pd.read_csv("schedule.csv")], ignore_index=True)
    base = g.merge(
        clubs.dropna(subset=["home_team", "away_team"]),
        on=["day", "home_team", "away_team"],
        validate="1:1",
    )
    base["start"] = pd.to_datetime(base.start, utc=True, format="mixed")
    base["ticker"] = (
        "KXNBAGAME-"
        + base.start.dt.tz_convert("America/New_York").dt.strftime("%y%b%d").str.upper()
        + base.away_team
        + base.home_team
        + "-"
        + base.home_team
    )
    x = read("nba").merge(base.drop(columns=["game_date", "season"]), on="game_id")
    x = x[x.player_id.notna()].sort_values("report_time")
    x["prev"] = x.groupby(["game_id", "player_id"]).status.shift()
    x = x[
        (x.status == "Out")
        & x.prev.isin(["Probable", "Questionable", "Doubtful", "Available"])
        & (x.reason == "Injury/Illness")
    ].copy()
    x["lead"] = (x.start - x.report_time).dt.total_seconds() / 60
    x = x[x.lead.between(10, 1440)]
    known = {
        i["ticker"]: i
        for path in ("extended.json", "../exchange/NBAGAME.json")
        for i in json.loads(Path(path).read_text())
        if i["result"] in ["yes", "no"]
    }
    print("before matching", len(x), x.game_id.nunique())
    x = x[x.ticker.isin(known)].copy()
    assert (
        (x.home_score > x.away_score)
        == x.ticker.map(lambda t: known[t]["result"] == "yes")
    ).all()
    print(x.groupby("season").lead.describe())
    x.to_csv("news.csv", index=False)


if __name__ == "__main__":
    events()
