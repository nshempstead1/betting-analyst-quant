"""Convert 2024–25 NBA/NHL public Pinnacle data into two moneyline simulations.

Data credit: minmaxxxer, Pinnacle Historical Odds, CC BY 4.0
https://creativecommons.org/licenses/by/4.0/
https://github.com/minmaxxxer/pinnacle-historical-odds/blob/b258978927f8bab0b6b6b2998f27a33f0b4c50c0/data/pinnacle_closing_odds_2024_25.csv
Git blob 7cff527f6a2bbcf5ba7ecf56fa4202e45185dd01. The original file or
lines 1–1322 and 4066–5461 of it are accepted. Changes: filter leagues,
reshape the open and close columns, preserve decimal prices as published.
The source README specifies two-way US results including overtime. Quote
times are unverified. Keep these simulations separate and count each
game only once for training. No spread or total prices are available.
"""
import argparse
import csv
from datetime import date
from decimal import Decimal
from pathlib import Path

OUTPUT = (
    "sport", "game_id", "game_date", "home_team", "away_team", "home_score",
    "away_score", "ml_home", "ml_away", "spread_home", "spread_home_odds",
    "spread_away_odds", "total_line", "over_odds", "under_odds", "price_regime",
    "odds_format",
)


def convert(source):
    converted = {"NBA": [], "NHL": []}
    ids, games = set(), set()
    with source.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            league, gid = row["league"], row["match_id"]
            if league not in converted:
                continue
            day = date.fromisoformat(row["date"]).isoformat()
            teams = row["home"], row["away"]
            key = (league, day, *sorted(teams))
            if not gid or (league, gid) in ids or key in games:
                raise ValueError(f"Missing or duplicate ID or game: {key}")
            ids.add((league, gid))
            games.add(key)
            if row["season"] != "2024-2025" or not all(teams) or teams[0] == teams[1]:
                raise ValueError(f"Unexpected season or team: {key}")
            h, a = int(row["home_score"]), int(row["away_score"])
            if min(h, a) < 0 or h == a or row["result"] != ("home" if h > a else "away"):
                raise ValueError(f"Inconsistent result: {key}")
            for kind in ("open", "close"):
                prices = row[kind + "_home"], row[kind + "_away"]
                if row[kind + "_draw"] or not all(Decimal(x).is_finite() and Decimal(x) > 1 for x in prices):
                    raise ValueError(f"Bad two-way prices: {key}")
                converted[league].append(dict(
                    sport=league, game_id=gid, game_date=day,
                    home_team=teams[0], away_team=teams[1], home_score=h, away_score=a,
                    ml_home=prices[0], ml_away=prices[1], odds_format="decimal",
                    price_regime=f"SPORTSBOOK_{kind.upper()}_SIM",
                ))
    for league, count in (("NBA", 1321), ("NHL", 1396)):
        if len(converted[league]) != 2 * count:
            raise ValueError(f"Source coverage changed for {league}")
        converted[league].sort(key=lambda x: (x["game_date"], x["game_id"]))
    return converted


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out_dir", type=Path)
    args = cli.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    for league, rows in convert(args.source).items():
        with (args.out_dir / f"{league.lower()}.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT)
            writer.writeheader()
            writer.writerows(rows)
        print(league, len(rows) // 2, "games,", sum(r["game_date"][:4] == "2025" for r in rows) // 2, "in CY 2025")
