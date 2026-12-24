"""Extract one book's historical two-sided American ML prices for local research.

CFBD records archived at github.com/gavker06/cfb-forecast/tree/
f83b93ceda2b9ef7aa3e1701331f6b083c882d7b/data. Supply original six
JSON files, SportsDataverse schedules (CC BY 4.0, sportsdataverse.org),
and a local output path. No quote times, spread payouts or total payouts
are present. This output only supports undated, descriptive simulations.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq


HASHES = {
    "lines_2024_regular.json": "61a6d8795647d4ac61cbbad983cdd83cd8cdb52c3fa04094b9b266f8bdceedd8",
    "lines_2024_postseason.json": "9634d53db2e4fb915e8eabef64ebcf29f8326e5f6f18543aee5fd31d0a53fe19",
    "lines_2025_regular.json": "8e2b5005fc323c3c8a604b1811fb9d0a613eacc739a9948a293544f5d9d7cf4f",
    "lines_2023_regular.json": "27ba01ecd8c923e22230493083c3e27c771e7a0acd98ccb46ca6affbb927f266",
    "lines_2023_postseason.json": "8a30a91776c0c74005726545cc4877f9e872f86277044132b296eede2da30b22",
    "lines_2025_postseason.json": "41d011a6d577c5217c126770da69390916f593e5f67bfd111f743677c4427599",
}
FIELDS = ("game_id ml_home ml_away spread_home spread_home_odds spread_away_odds "
          "total_line over_odds under_odds price_regime").split()


def day(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not dt.tzinfo:
        raise ValueError(value)
    return dt.astimezone(ZoneInfo("America/New_York")).date()


def prepare(files, schedules, output):
    games = {}
    for year in range(2023, 2026):
        t = pq.read_table(schedules / f"cfb_schedule_{year}.parquet",
                          columns=["game_id", "home_id", "away_id", "game_date"])
        for r in t.to_pylist():
            gid = int(r["game_id"])
            if gid in games:
                raise ValueError(f"Duplicate ESPN game {gid}")
            games[gid] = (r["home_id"], r["away_id"], day(r["game_date"]))

    prices, coverage, skips = defaultdict(dict), Counter(), Counter()
    for name, sha in HASHES.items():
        if hashlib.sha256(files[name]).hexdigest() != sha:
            raise ValueError(f"Source changed {name}")
        for r in json.loads(files[name]):
            gid = r["id"]
            if gid not in games:
                skips["off_schedule"] += 1
                continue
            home, away, dt = games[gid]
            if dt.year > 2025:
                skips["past_cutoff"] += 1
                continue
            if (home, away, dt) != (r["homeTeamId"], r["awayTeamId"], day(r["startDate"])):
                skips["team_or_date"] += 1
                continue
            for line in r["lines"]:
                book = line["provider"]
                ml = (line["homeMoneyline"], line["awayMoneyline"])
                if not all(isinstance(v, int) and abs(v) >= 100 for v in ml):
                    continue
                if gid in prices[book]:
                    raise ValueError(f"Duplicate {book} lines for {gid}")
                prices[book][gid] = (gid, *ml, line["spread"], None, None, line["overUnder"],
                                     None, None, "UNDATED_BOOK")
                if dt.year < 2025:
                    coverage[book] += 1

    # Price availability alone sets the book. Retain the same one every year.
    book = min(coverage, key=lambda b: (-coverage[b], b))
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(sorted(prices[book].values()))
    print(book, "pre-2025 coverage", coverage, "removed", skips,
          "selected by year", Counter(games[k][2].year for k in prices[book]),
          "sha256", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("schedules", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare({k: (args.source / k).read_bytes() for k in HASHES}, args.schedules, args.output)
