"""Availability validation and forward-only pregame price inventory. No grading."""

import json
import sys
from pathlib import Path

import pandas as pd


def availability(g, b, news):
    rows = []
    for r in news.itertuples():
        for x in g.itertuples():
            if r.team_id not in (x.home_team_id, x.away_team_id):
                continue
            if x.start <= r.effective_after or x.start >= r.ends_before:
                continue
            rows.append((x.id, r.team_id, r.athlete_id, r.effective_after, x.start))
    covered = pd.DataFrame(
        rows, columns=["id", "team_id", "athlete_id", "effective_after", "start"]
    )
    # Subsequent participation is a quality check only, never an inferred status.
    played = b.rename(columns={"game_id": "id"})
    return covered, len(covered.merge(played, on=["id", "team_id", "athlete_id"]))


def tape(root):
    rows = []
    for path in sorted(root.glob("*/ncaab.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            ts = pd.Timestamp(r["captured_utc"])
            match = {
                x["id"]: pd.Timestamp(x["startTime"])
                for x in r["matchups"]
                if x["isLive"] is False
            }
            for m in r["markets_p0"]:
                i = m["matchupId"]
                if (
                    i not in match
                    or m["type"] != "moneyline"
                    or m["status"] != "open"
                    or m["isAlternate"]
                    or m["period"] != 0
                ):
                    continue
                if not m.get("cutoffAt") or ts >= min(
                    match[i], pd.Timestamp(m["cutoffAt"])
                ):
                    continue
                odds = {q["designation"]: q["price"] for q in m["prices"]}
                if set(odds) != {"home", "away"} or any(
                    abs(v) < 100 for v in odds.values()
                ):
                    continue

                def implied(x):
                    return 100 / (100 + x) if x > 0 else -x / (100 - x)

                p, q = implied(odds["home"]), implied(odds["away"])
                if 0.99 <= p + q <= 1.2:
                    rows.append([i, ts, match[i], p / (p + q), m["version"]])
    return pd.DataFrame(
        rows, columns=["id", "ts", "start", "fair_home", "version"]
    ).drop_duplicates()


if __name__ == "__main__":
    g = pd.read_csv("games.csv")
    g.start = pd.to_datetime(g.start, utc=True)
    b = pd.read_parquet("minutes.parquet")
    news = pd.read_csv("announcements.csv")
    for key in ("effective_after", "ends_before"):
        news[key] = pd.to_datetime(news[key], utc=True)
    a, bad = availability(g, b, news)
    print("known unavailable", len(a), a.id.nunique(), bad)
    a.to_csv("out.csv", index=False)
    q = tape(Path(sys.argv[1]))
    print("pregame tape", len(q), q.id.nunique(), q.ts.min(), q.ts.max())
    q.to_csv("tape.csv", index=False)
