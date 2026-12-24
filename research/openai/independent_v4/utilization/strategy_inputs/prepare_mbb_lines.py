"""Descriptive ESPN college basketball line comparison. Requires Python 3.11+ and polars.

Input odds/normalized/odds_consolidated_canonical.csv at
https://github.com/JDSB123/ncaam-historical-data/blob/b8c207c4a663c7a4378ebd4b6f2a245549f05198/odds/normalized/odds_consolidated_canonical.csv
Original Git blob 02e1e25dd469ad3d293d1024c3f25c4fe329470d.
The local file contains the original header and seasons 2024-2026 only.
Schedules from https://github.com/sportsdataverse/hoopR-mbb-data
Use the ESPN schedule's UTC date, local Eastern calendar years 2024 and 2025.
No numbers other than the listed handicap and total are emitted. Never estimate payouts.
"""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import polars as pl

EAST = ZoneInfo("America/New_York")
OUT = "game_id,ml_home,ml_away,spread_home,spread_home_odds,spread_away_odds,total_line,over_odds,under_odds,price_regime".split(",")
ALIAS = {
    "Loyola (Chi) Ramblers": "Loyola Chicago Ramblers",
    "Mt. St. Mary's Mountaineers": "Mount St. Mary's Mountaineers",
    "Seattle Redhawks": "Seattle U Redhawks",
    "Grand Canyon Antelopes": "Grand Canyon Lopes",
    "Fort Wayne Mastodons": "Purdue Fort Wayne Mastodons",
    "Arkansas-Little Rock Trojans": "Little Rock Trojans",
    "Long Beach St 49ers": "Long Beach State Beach",
    "CSU Northridge Matadors": "Cal State Northridge Matadors",
    "Grambling St Tigers": "Grambling Tigers",
    "Cal Baptist Lancers": "California Baptist Lancers",
    "Boston Univ. Terriers": "Boston University Terriers",
    "American Eagles": "American University Eagles",
    "CSU Bakersfield Roadrunners": "Cal State Bakersfield Roadrunners",
    "Nicholls St Colonels": "Nicholls Colonels",
    "Florida Int'l Golden Panthers": "Florida International Panthers",
    "Miss Valley St Delta Devils": "Mississippi Valley State Delta Devils",
    "CSU Fullerton Titans": "Cal State Fullerton Titans",
    "LIU Sharks": "Long Island University Sharks",
    "Gardner-Webb Bulldogs": "Gardner-Webb Runnin' Bulldogs",
    "N Colorado Bears": "Northern Colorado Bears",
    "Army Knights": "Army Black Knights",
    "Loyola (MD) Greyhounds": "Loyola Maryland Greyhounds",
    "St. Thomas (MN) Tommies": "St. Thomas-Minnesota Tommies",
    "Albany Great Danes": "UAlbany Great Danes",
    "Sam Houston St Bearkats": "Sam Houston Bearkats",
    "Prairie View Panthers": "Prairie View A&M Panthers",
    "Central Connecticut St Blue Devils": "Central Connecticut Blue Devils",
    "Tenn-Martin Skyhawks": "UT Martin Skyhawks",
    "UMKC Kangaroos": "Kansas City Roos",
    "SE Missouri St Redhawks": "Southeast Missouri State Redhawks",
    "Texas A&M-CC Islanders": "Texas A&M-Corpus Christi Islanders",
    "GW Revolutionaries": "George Washington Revolutionaries",
    "George Washington Colonials": "George Washington Revolutionaries",
    "Houston Baptist Huskies": "Houston Christian Huskies",
}


def key(name):
    return re.sub("[^a-z0-9]", "", re.sub(r"\bstate\b", "st", name.lower()))


def utc(t):
    x = datetime.fromisoformat(t)
    if x.utcoffset() is None:
        raise ValueError("Timezone is required")
    return x.astimezone(timezone.utc)


def line(s, low, high):
    if not s:
        return ""
    v = float(s)
    if not math.isfinite(v) or not low <= v <= high or v == 0 or not (v * 2).is_integer():
        return ""
    return s


def main(folder, source):
    ids = defaultdict(set)
    schedule = defaultdict(list)
    fields = "id game_id date start_date time_valid home_id away_id home_display_name away_display_name".split()
    for year in [2024, 2025, 2026]:
        df = pl.read_parquet(folder / f"mbb_schedule_{year}.parquet", columns=fields)
        for g in df.iter_rows(named=True):
            t = utc(g["date"])
            if t.astimezone(EAST).year > 2025 or not g["time_valid"] or t != utc(g["start_date"]):
                continue
            if g["id"] != g["game_id"] or not g["home_id"] or not g["away_id"]:
                continue
            for side in ["home", "away"]:
                ids[key(g[side + "_display_name"])].add(g[side + "_id"])
            if t.astimezone(EAST).year >= 2024:
                schedule[g["home_id"], g["away_id"], t.astimezone(EAST).date()].append((g["game_id"], t))

    rows, coverage = [], Counter()
    with source.open(encoding="utf-8-sig") as src:
        for r in csv.DictReader(src):
            if r["season"] not in ("2024", "2025", "2026"):
                continue
            start, snapshot = utc(r["commence_time"]), utc(r["timestamp"])
            year = start.astimezone(EAST).year
            if year not in (2024, 2025) or snapshot >= start:
                continue
            if year == 2024:
                coverage[r["bookmaker"]] += 1
            rows.append((r, start, snapshot))
    print("2024 pregame records by book", coverage)
    book = coverage.most_common(1)[0][0]
    if book != "draftkings":
        raise ValueError("Unexpected source or designated book")
    events = Counter(r["event_id"] for r, _, _ in rows if r["bookmaker"] == book)
    result = defaultdict(list)
    audit = Counter()
    for r, start, snapshot in rows:
        if r["bookmaker"] != book:
            continue
        if not r["event_id"] or events[r["event_id"]] != 1:
            audit["ambiguous_event"] += 1
            continue
        team_ids = [ids[key(ALIAS.get(name, name))] for name in [r["home_team"], r["away_team"]]]
        if any(len(s) != 1 for s in team_ids):
            audit["ambiguous_team"] += 1
            continue
        h, a = [next(iter(s)) for s in team_ids]
        matches = schedule[h, a, start.astimezone(EAST).date()]
        if len(matches) != 1 or abs(matches[0][1] - start) > timedelta(minutes=15):
            audit["event_mismatch"] += 1
            continue
        game_id, espn = matches[0]
        if snapshot >= min(espn, start) or (r["bookmaker_last_update"] and utc(r["bookmaker_last_update"]) > snapshot):
            audit["late"] += 1
            continue
        spread = line(r["spread"], -60, 60)
        total = line(r["total"], 80, 260)
        if not spread and not total:
            audit["missing_both"] += 1
            continue
        row = dict(game_id=game_id, spread_home=spread, total_line=total, price_regime="LINES_ONLY")
        meta = dict(game_id=game_id, event_id=r["event_id"], bookmaker=book, espn_home_id=h,
                    espn_away_id=a, source_time_utc=r["timestamp"], source_start_utc=r["commence_time"],
                    espn_start_utc=espn.isoformat(), eastern_day=espn.astimezone(EAST).date().isoformat())
        result[game_id].append((row, meta))
    audit["multiple_events"] = sum(len(v) for v in result.values() if len(v) != 1)
    unique = [v[0] for _, v in sorted(result.items()) if len(v) == 1]
    print("excluded selected book", audit)
    print("matches", len(unique), "by ET year, spread available, total available",
          Counter((m["eastern_day"][:4], bool(r["spread_home"]), bool(r["total_line"])) for r, m in unique))
    for i, filename, fields in [(0, "mbb_odds.csv", OUT), (1, "mbb_lines_provenance.csv", list(unique[0][1]))]:
        with (folder / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(v[i] for v in unique)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path(__file__).parent)
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    main(args.folder, args.source or args.folder / "mbb_public_lines_2024_2026.csv")
