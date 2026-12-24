"""Prepare supplementary final scores with no prices, through 2025-12-31 ET.

NBA data: SportsDataverse (sportsdataverse.org), CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
https://github.com/sportsdataverse/hoopR-nba-data/tree/82b5cf01bff6820a4e71b7b3dda627d385c613a1/nba/schedules/parquet
Use nba_schedule_2025.parquet and nba_schedule_2026.parquet in the same
directory as nba.csv from prepare_public_pro.py. Changes: normalize names,
derive Eastern dates, remove games already in the published odds file.
Keep the same scope as the opening season including cup finals and play-in.
Skip all-star exhibitions and postponed games. Report the neutral 2024 Cup
Final's home/away discrepancy and never add it as a second game.
"""
import pandas as pd

if __package__:
    from .prepare_nhl_fill import local_games, run, unpriced
else:
    from prepare_nhl_fill import local_games, run, unpriced

NBA_FIELDS = [
    "game_id", "date", "game_date", "home_display_name", "away_display_name",
    "home_score", "away_score", "home_winner", "away_winner", "season", "season_type",
    "neutral_site", "type_abbreviation", "status_type_completed", "status_type_name",
]


def convert(source_dir):
    schedules = []
    for year in (2025, 2026):
        g = pd.read_parquet(source_dir / f"nba_schedule_{year}.parquet", columns=NBA_FIELDS)
        g = local_games(g.rename(columns={"game_date": "source_date"}), "date")
        if not g.source_date.astype(str).eq(g.game_date).all():
            raise ValueError(f"Conflicting schedule dates in {year}")
        g = g.loc[g.season_type.isin([2, 3, 5]) & g.type_abbreviation.ne("ALLSTAR")
                  & g.status_type_completed.eq(True) & g.status_type_name.eq("STATUS_FINAL")].copy()
        if not g.season.eq(year).all() or not g.type_abbreviation.isin(["CC", "STD", "FINAL", "RD16", "QTR", "SEMI"]).all():
            raise ValueError(f"Unexpected game class in {year}")
        for side, other in (("home", "away"), ("away", "home")):
            g[side + "_team"] = g[side + "_display_name"].replace({"LA Clippers": "Los Angeles Clippers"})
            winner = (g[side + "_score"] > g[other + "_score"]).astype(str)
            if not g[side + "_winner"].astype(str).eq(winner).all():
                raise ValueError(f"Winner mismatch in {year}")
        schedules.append(g)
    return unpriced(pd.concat(schedules, ignore_index=True), source_dir / "nba.csv", "NBA", 497,
                    known_neutral={("401734908", "Ign4B2eL")})


if __name__ == "__main__":
    run(convert, __doc__)
