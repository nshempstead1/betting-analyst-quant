"""Prepare score-only historical NBA training games from two public totals CSVs.

Source https://github.com/NocturneBear/NBA-Data-2010-2024/tree/a5f108b5b1f08074d78b9e8e901926a9ce4c06c5
Run python scripts/prepare_nba_history.py SOURCE_DIRECTORY OUTPUT.csv
Use the original files. They include no reliable publication or quote times.
Game dates are calendar dates. Neutral sites retain official home designations.
"""

import argparse
import csv
import hashlib
import io
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path


SOURCES = {
    "regular_season_totals_2010_2024.csv": "b63367be8c58155f978c841bb966f5b19e334cec833a37ddae2915a29cd352d9",
    "play_off_totals_2010_2024.csv": "d4e1c5717d1419d9f7dc060c762554a7a6bb4a4a52a0aaece165a897aa84ef07",
}
ALIASES = {
    "LA Clippers": "Los Angeles Clippers",
    "New Jersey Nets": "Brooklyn Nets",
    "New Orleans Hornets": "New Orleans Pelicans",
    "Charlotte Bobcats": "Charlotte Hornets",
}
FIELDS = ("sport game_id game_date home_team away_team home_score away_score "
          "ml_home ml_away spread_home spread_home_odds spread_away_odds "
          "total_line over_odds under_odds price_regime").split()


def prepare(files, output):
    games = defaultdict(dict)
    duplicate_rows = 0
    for name, sha in SOURCES.items():
        data = files[name]
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"{name} differs from pinned public data")
        prefix = "002" if name.startswith("regular") else "004"
        for r in csv.DictReader(io.StringIO(data.decode("utf-8"))):
            gid = r["GAME_ID"]
            day = date.fromisoformat(r["GAME_DATE"].split("T")[0])
            if day > date(2024, 7, 31) or not gid.startswith(prefix):
                raise ValueError(f"Out of scope game {gid}")
            team, marker, opponent = r["MATCHUP"].split()
            if team != r["TEAM_ABBREVIATION"] or marker not in ("vs.", "@"):
                raise ValueError(f"Bad matchup {gid}")
            franchise = ALIASES.get(r["TEAM_NAME"], r["TEAM_NAME"])
            row = (day, team, opponent, franchise, int(r["PTS"]), r["WL"], float(r["PLUS_MINUS"]))
            if marker in games[gid]:
                if games[gid][marker] != row:
                    raise ValueError(f"Conflicting score records {gid}")
                duplicate_rows += 1
            games[gid][marker] = row

    rows = []
    team_days = set()
    for gid, teams in games.items():
        home, away = teams["vs."], teams["@"]
        if home[0] != away[0] or home[1] != away[2] or away[1] != home[2]:
            raise ValueError(f"Matchup mismatch {gid}")
        for t, opp in [(home, away), (away, home)]:
            key = (t[0], t[3])
            if key in team_days:
                raise ValueError(f"Duplicate team and date {key}")
            team_days.add(key)
            diff = t[4] - opp[4]
            if not diff or diff != t[6] or t[5] != ("W" if diff > 0 else "L"):
                raise ValueError(f"Score mismatch {gid}")
        rows.append(dict(sport="NBA", game_id="NBA_" + gid, game_date=home[0].isoformat(),
                         home_team=home[3], away_team=away[3], home_score=home[4],
                         away_score=away[4], price_regime="NO_PRICES"))
    rows.sort(key=lambda x: (x["game_date"], x["game_id"]))
    counts = Counter(gid[:3] for gid in games)
    if counts != {"002": 16658, "004": 1170} or duplicate_rows != 22:
        raise ValueError(f"Unexpected coverage {counts} with {duplicate_rows} duplicates")
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), rows[0]["game_date"], rows[-1]["game_date"], counts,
          "duplicate team rows removed", duplicate_rows,
          "sha256", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare({name: (args.source_directory / name).read_bytes() for name in SOURCES}, args.output)
