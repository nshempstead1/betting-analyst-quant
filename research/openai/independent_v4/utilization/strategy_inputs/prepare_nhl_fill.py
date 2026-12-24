"""Prepare supplementary final scores with no prices, through 2025-12-31 ET.

NHL data: SportsDataverse (sportsdataverse.org), CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
https://github.com/sportsdataverse/fastRhockey-nhl-raw/tree/7daefd019f601f57dfb2716e84c458d84034df5d/nhl/schedules/parquet
Use nhl_schedule_2025.parquet and nhl_schedule_2026.parquet in the same
directory as nhl.csv from prepare_public_pro.py. Changes: normalize names,
derive Eastern dates, remove games already in the published odds file.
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
CORE = OUTPUT[:7]
NHL_FIELDS = [
    "game_id", "game_time", "home_team_abbr", "away_team_abbr", "home_score",
    "away_score", "season", "game_type", "game_state", "home_team_name", "away_team_name",
]


def local_games(frame, utc_col):
    clock = pd.to_datetime(frame[utc_col], utc=True, errors="raise")
    if clock.isna().any():
        raise ValueError("Missing schedule time")
    frame["game_date"] = clock.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    return frame.loc[frame.game_date.between("2024-07-01", "2025-12-31")].copy()


def unpriced(frame, prices, sport, expected, known_neutral=None):
    """Match by date and unordered teams. Fail on mismatched results or orientation."""
    frame = frame.copy()
    frame["sport"] = sport
    frame["game_id"] = frame.game_id.astype(str)
    quotes = pd.read_csv(prices, dtype={"game_id": str}, keep_default_na=False)
    if not quotes.sport.eq(sport).all() or quotes.duplicated(["game_id", "price_regime"]).any():
        raise ValueError("Wrong league or duplicate quote")
    priced = quotes[CORE].drop_duplicates().copy()
    for group in (frame, priced):
        if group[CORE].isna().any().any() or group.game_id.duplicated().any():
            raise ValueError("Missing values or duplicate games")
        if (group.home_score == group.away_score).any() or (group.home_team == group.away_team).any():
            raise ValueError("Ambiguous game")
        if (group[["home_score", "away_score"]] < 0).any().any():
            raise ValueError("Negative score")
        group["teams"] = [tuple(sorted(pair)) for pair in zip(group.home_team, group.away_team)]
    joined = frame.merge(priced, on=["game_date", "teams"], how="outer",
                         suffixes=("", "_priced"), validate="one_to_one", indicator=True)
    if joined._merge.eq("right_only").any():
        raise ValueError("Unmatched priced game, check dates and names")
    matched = joined.loc[joined._merge.eq("both")]
    reversed_ids = set()
    for row in matched.itertuples():
        actual = {row.home_team: row.home_score, row.away_team: row.away_score}
        published = {row.home_team_priced: row.home_score_priced,
                     row.away_team_priced: row.away_score_priced}
        if actual != published:
            raise ValueError(f"Score mismatch {row.game_id} / {row.game_id_priced}")
        if row.home_team != row.home_team_priced:
            if not getattr(row, "neutral_site", False):
                raise ValueError(f"Unexpected home/away reversal {row.game_id}")
            reversed_ids.add((row.game_id, row.game_id_priced))
    if reversed_ids != (known_neutral or set()):
        raise ValueError(f"Neutral site reversal list changed: {reversed_ids}")
    out = joined.loc[joined._merge.eq("left_only"), CORE].copy()
    if len(out) != expected or out.game_id.isin(priced.game_id).any() or not out.game_date.str.startswith("2025-").all():
        raise ValueError("Unexpected score-only coverage")
    out["price_regime"] = "NO_PRICES"
    print(f"{sport}: {len(matched)} priced games, {len(reversed_ids)} neutral orientation differences {sorted(reversed_ids)}, "
          f"zero score mismatches, {len(out)} additional games")
    return out.reindex(columns=OUTPUT).sort_values(["game_date", "game_id"])


def convert(source_dir):
    schedules = []
    for year in (2025, 2026):
        g = local_games(pd.read_parquet(source_dir / f"nhl_schedule_{year}.parquet", columns=NHL_FIELDS), "game_time")
        if not g.season.eq(year).all() or not g.game_type.isin(["R", "P"]).all() or not g.game_state.eq("OFF").all():
            raise ValueError(f"Unexpected game type, season or status in {year}")
        if year == 2025:
            # Subsequent data identifies both NY teams as "New York". Resolve
            # using unique NHL abbreviations, never by city alone.
            teams = pd.concat([g[[s + "_team_abbr", s + "_team_name"]].set_axis(["code", "name"], axis=1)
                               for s in ("home", "away")]).drop_duplicates()
            if len(teams) != 32 or teams.code.duplicated().any() or teams.name.duplicated().any():
                raise ValueError("Ambiguous NHL teams")
            team_map = teams.set_index("code").name.replace({
                "Montréal Canadiens": "Montreal Canadiens",
                "Utah Utah Hockey Club": "Utah Mammoth",
            })
        for side in ("home", "away"):
            g[side + "_team"] = g[side + "_team_abbr"].map(team_map)
        schedules.append(g)
    return unpriced(pd.concat(schedules, ignore_index=True), source_dir / "nhl.csv", "NHL", 633)


def run(func, description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("source_dir", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    func(args.source_dir).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    run(convert, __doc__)
