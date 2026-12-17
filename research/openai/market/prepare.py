"""Reconcile provider IDs and final scores. Never expose same-day player outcomes."""

from hashlib import sha256
from pathlib import Path

import pandas as pd
import polars as pl

D = Path("development/data.csv")
assert (
    sha256(D.read_bytes()).hexdigest()
    == "35357de575f4c6104108b4521c9f4fded2ba54c8beaf9ccb1226feb522018438"
)
d = pd.read_csv(D)
d["id"] = d.game_id.str.split("_").str[-1].astype(int)
assert d.id.is_unique
allg = []
allb = []
for y in (2025, 2026, 2027):
    c = pl.col
    p = pl.scan_parquet(f"play_by_play_{y}.parquet").filter(
        c("game_id").is_in(d.id.tolist())
    )
    g = (
        p.group_by("game_id")
        .agg(
            *[
                c(k).first()
                for k in [
                    "game_date_time",
                    "home_team_id",
                    "away_team_id",
                    "home_team_abbrev",
                    "away_team_abbrev",
                ]
            ],
            c("home_score").sort_by("game_play_number").last(),
            c("away_score").sort_by("game_play_number").last(),
            c("period_number").max().alias("periods"),
            c("possession_number").filter(c("period_number") <= 2).max().alias("poss"),
            *[
                c(k).filter(c("period_number") <= 2).last().alias(k + "_reg")
                for k in ["home_score", "away_score"]
            ],
        )
        .collect()
        .to_pandas()
    )
    allg.append(g)
    b = (
        pl.scan_parquet(f"player_box_{y}.parquet")
        .filter(c("game_id").is_in(d.id.tolist()) & (c("minutes") > 0))
        .select(
            "game_id",
            "team_id",
            "athlete_id",
            "minutes",
            "points",
            "free_throws_made",
            "free_throws_attempted",
            "three_point_field_goals_attempted",
            "field_goals_attempted",
        )
        .collect()
        .to_pandas()
    )
    allb.append(b)
g = pd.concat(allg).rename(columns={"game_id": "id"}).set_index("id")
d = d.set_index("id")
assert g.index.is_unique
g = g.loc[
    (g.home_score == d.loc[g.index, "home_score"])
    & (g.away_score == d.loc[g.index, "away_score"])
].copy()
g["pace"] = (g.poss / 2).where(g.poss.between(90, 200))
g["start"] = g.game_date_time.dt.tz_convert("UTC")
g.to_csv("games.csv")
b = pd.concat(allb).drop_duplicates(["game_id", "team_id", "athlete_id"])
b = b[b.game_id.isin(g.index)]
b.to_parquet("minutes.parquet")
print(
    "schedule matches",
    len(g),
    "possessions",
    g.pace.count(),
    "player games",
    b.game_id.nunique(),
    "athlete rows",
    len(b),
)
print(g.groupby("periods").size(), g.pace.describe())
