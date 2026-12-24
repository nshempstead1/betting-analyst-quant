"""Convert a supplied public nflverse/nfldata data/games.csv into replay inputs.

Source pin: https://github.com/nflverse/nfldata/blob/ca6c26561f246f288a75b605a2fed4f163b8d78c/data/games.csv
Git blob: e9bddbdd625b7e0c075e7c5ffed7759be0641cfb
Sign convention: https://nflreadr.nflverse.com/articles/dictionary_schedules.html

Never use the game result or the undated book columns to build pregame features.
Exclude postsample games and preserve missing prices. Calendar dates alone
cannot establish executable quotes, feature publication or intraday order.
"""

import argparse
from pathlib import Path

import pandas as pd


RENAME = {
    "gameday": "game_date",
    "home_moneyline": "ml_home",
    "away_moneyline": "ml_away",
    "home_spread_odds": "spread_home_odds",
    "away_spread_odds": "spread_away_odds",
}
OUTPUT = [
    "sport", "game_id", "game_date", "home_team", "away_team", "home_score",
    "away_score", "ml_home", "ml_away", "spread_home", "spread_home_odds",
    "spread_away_odds", "total_line", "over_odds", "under_odds", "price_regime",
]


def convert(source):
    g = pd.read_csv(source, low_memory=False).rename(columns=RENAME)
    game_date = pd.to_datetime(g.game_date, format="%Y-%m-%d", errors="raise")
    if game_date.isna().any():
        raise ValueError("undated game")
    g = g.loc[(game_date < "2026-01-01") & g.game_type.isin(["REG", "WC", "DIV", "CON", "SB"])].copy()
    g = g.dropna(subset=["home_score", "away_score"])
    if g.game_id.duplicated().any() or g[["game_id", "home_team", "away_team"]].isna().any().any():
        raise ValueError("ambiguous game or team")
    # nflverse stores expected home margin. This evaluator adds the handicap
    # to the final home score, so a home favorite of 3 carries a line of -3.
    g["spread_home"] = -pd.to_numeric(g.spread_line, errors="raise")
    g["sport"] = "NFL"
    g["price_regime"] = "UNDATED_BOOK"
    return g.loc[:, OUTPUT].sort_values(["game_date", "game_id"]).reset_index(drop=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    converted = convert(args.source)
    converted.to_csv(args.output, mode="x", index=False)
    print(f"{len(converted)} completed games, {converted.game_date.str.startswith('2025-').sum()} in CY 2025")
