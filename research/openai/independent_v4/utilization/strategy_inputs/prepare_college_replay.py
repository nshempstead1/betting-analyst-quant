"""Normalize public college schedules, leaving missing book payouts missing.

Data: SportsDataverse (sportsdataverse.org), CC BY 4.0.
https://github.com/sportsdataverse/hoopR-mbb-data/tree/c129f3869f912cdc1e86b8ee7f68c5c6b109e1f7/mbb/schedules/parquet
https://github.com/sportsdataverse/cfbfastR-cfb-data/tree/124782b997360604fd6130e9687f4a9a8130bf95/cfb
Use schedule files from seasons 2016–2026 for basketball, 2016–2025 for
football, plus betting_2023..2025.parquet under cfb/betting/parquet.
Keep only finals through 2025, normalize dates and select only real lines.
"""

import argparse
from pathlib import Path
import pandas as pd

PRICE = "ml_home ml_away spread_home spread_home_odds spread_away_odds total_line over_odds under_odds".split()


def build(root, sport):
    cfb = sport == "NCAAF"
    stem = "cfb" if cfb else "mbb"
    d = pd.concat([pd.read_parquet(root / f"{stem}_schedule_{yr}.parquet")
                   for yr in range(2016, 2026 if cfb else 2027)], ignore_index=True)
    if cfb:
        d = d[d.status.eq("STATUS_FINAL")].copy()
        d["game_date"] = pd.to_datetime(d.game_date, utc=True, format="mixed").dt.tz_convert(
            "America/New_York").dt.strftime("%Y-%m-%d")
    else:
        d = d[d.status_type_completed.eq(True)].copy()
        d["game_date"] = d.game_date.astype(str)
    d = d[d.game_date < "2026-01-01"].copy()
    # A 2-0 admin result and two ESPN IDs for the same matchup on one date
    # cannot safely update team strength. Exclude both sides of any collision.
    if not cfb:
        d = d[d.home_score.add(d.away_score).gt(2)]
    d = d[~d.duplicated(["game_date", "home_id", "away_id"], keep=False)]
    keys = ["game_id", "game_date", "home_id", "away_id", "home_score", "away_score"]
    d = d[keys].rename(columns={"home_id": "home_team", "away_id": "away_team"})
    d["sport"] = sport
    if d.isna().any().any() or d.game_id.duplicated().any() or d.home_team.eq(d.away_team).any():
        raise ValueError(f"Invalid schedule for {sport}")
    parts = []
    if cfb:
        b = pd.concat([pd.read_parquet(root / f"betting_{yr}.parquet")
                       for yr in (2023, 2024, 2025)], ignore_index=True)
        good = b.game_spread_available.eq(True) & b.odds_source.isin(["core_odds_api", "summary_pickcenter"])
        b = b.loc[good, ["game_id", "home_team_spread", "over_under"]].rename(
            columns={"home_team_spread": "spread_home", "over_under": "total_line"})
        b["price_regime"] = "LINES_ONLY"
        parts.append(b)
    if (root / f"{stem}_odds.csv").exists():
        other = pd.read_csv(root / f"{stem}_odds.csv")
        other["game_id"] = pd.to_numeric(other.game_id, errors="raise").astype("int64")
        if other.duplicated(["game_id", "price_regime"]).any():
            raise ValueError("Ambiguous odds")
        if "odds_format" not in other:
            other["odds_format"] = "american"
        parts.append(other[["game_id", "price_regime", "odds_format"] + PRICE])
    if parts:
        d = d.merge(pd.concat(parts, ignore_index=True), how="left", on="game_id", validate="one_to_many")
        d["price_regime"] = d.price_regime.fillna("NO_PRICES")
    else:
        d["price_regime"] = "NO_PRICES"
    for k in PRICE:
        if k not in d:
            d[k] = float("nan")
    return d.sort_values(["game_date", "game_id", "price_regime"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    folder = cli.parse_args().folder
    for sport in ["NCAAB", "NCAAF"]:
        frame = build(folder, sport)
        frame.to_csv(folder / (sport.lower() + ".csv"), mode="x", index=False)
        print(sport, frame.game_id.nunique(), frame[frame.game_date.str.startswith("2025")].game_id.nunique())
