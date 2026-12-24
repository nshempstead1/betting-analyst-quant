"""Convert SportsDataverse NHL season-ending years 2015–2024 to training rows.

Data: SportsDataverse (sportsdataverse.org), CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
https://github.com/sportsdataverse/fastRhockey-nhl-raw/tree/7daefd019f601f57dfb2716e84c458d84034df5d/nhl/schedules/parquet
Changes: select regular season and playoff final scores only, normalize team
names, derive Eastern game dates, and leave all price columns empty. Arizona
is kept independent of the later Utah team. No vendor ratings or odds used.
"""
import argparse
from pathlib import Path

import pandas as pd

OUTPUT = [
    "sport", "game_id", "game_date", "home_team", "away_team", "home_score",
    "away_score", "ml_home", "ml_away", "spread_home", "spread_home_odds",
    "spread_away_odds", "total_line", "over_odds", "under_odds", "price_regime",
    "odds_format",
]
ALIASES = {
    "Montréal Canadiens": "Montreal Canadiens",
    "NY Rangers Rangers": "New York Rangers",
    "NY Islanders Islanders": "New York Islanders",
}
COLUMNS = [
    "game_id", "game_type", "game_state", "game_time", "home_team_name",
    "away_team_name", "home_score", "away_score", "season",
]


def convert(source_dir):
    seasons = []
    for year in range(2015, 2025):
        g = pd.read_parquet(source_dir / f"nhl_schedule_{year}.parquet", columns=COLUMNS)
        if g.isna().any().any() or not g.season.eq(year).all():
            raise ValueError(f"Missing data or wrong year in {year}")
        if not g.game_state.eq("OFF").all() or not g.game_type.isin(["R", "P"]).all():
            raise ValueError(f"Unexpected game type or status in {year}")
        if g[["home_score", "away_score"]].drop_duplicates().shape[0] < 2:
            raise ValueError(f"Degenerate scorelines in {year}")
        seasons.append(g)
    frame = pd.concat(seasons, ignore_index=True)
    # Some historical playoff game_date values are UTC dates. The season's
    # UTC game_time is converted to match the Eastern date of the priced set.
    dt = pd.to_datetime(frame.game_time, utc=True, errors="raise")
    frame["game_date"] = dt.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    if not frame.game_date.between("2014-07-01", "2024-06-30").all():
        raise ValueError("Training dates out of bounds")
    for side in ("home", "away"):
        frame[f"{side}_team"] = frame[f"{side}_team_name"].replace(ALIASES)
    if frame.game_id.duplicated().any() or frame.duplicated(["game_date", "home_team", "away_team"]).any():
        raise ValueError("Duplicate game")
    if (frame.home_team == frame.away_team).any() or (frame.home_score == frame.away_score).any():
        raise ValueError("Ambiguous NHL result")
    if len(frame) != 13023 or (frame[["home_score", "away_score"]] < 0).any().any():
        raise ValueError("Unexpected coverage or scores")
    frame["sport"] = "NHL"
    frame["price_regime"] = "NO_PRICES"
    return frame.reindex(columns=OUTPUT).sort_values(["game_date", "game_id"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source_dir", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = convert(args.source_dir)
    rows.to_csv(args.output, mode="x", index=False)
    print(len(rows), "unique NHL games", rows.game_date.min(), "to", rows.game_date.max())
