"""Build matched dates without using prices or outcomes for team aliases."""

import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path("../r3/results")
C = Path(os.getenv("SPORTS_ARCHIVE", "archive"))
LAKE = Path(os.getenv("SPORTS_LAKE", "lake"))


def fix(s, v):
    return {
        "NBA": {
            "GS": "GSW",
            "NO": "NOP",
            "NY": "NYK",
            "PHO": "PHX",
            "SA": "SAS",
            "UTAH": "UTA",
            "WSH": "WAS",
        },
        "NHL": {
            "CAL": "CGY",
            "NAS": "NSH",
            "LAS": "VGK",
            "VEG": "VGK",
            "MON": "MTL",
            "LA": "LAK",
            "NJ": "NJD",
            "SJ": "SJS",
            "TB": "TBL",
            "WAS": "WSH",
            "UTAH": "UTA",
        },
        "NFL": {"LAR": "LA", "WSH": "WAS"},
    }[s].get(v, v)


def load(s):
    def read(n):
        return pd.read_csv(ROOT / s / (n + ".csv"), dtype={"game_id": str})

    d = read("data")
    x = (
        read("openai")
        if s != "NCAAB"
        else pd.read_csv("../market/efficiency.csv").rename(
            columns={"efficiency": "prob_final_hybrid"}
        )
    )
    d = d.merge(x[["game_id", "prob_final_hybrid"]], on="game_id", validate="1:1")
    d = d[d.home_score != d.away_score].copy()
    d["id"] = d.game_id.str.split("_").str[-1]
    d["sport"] = s
    d["day"] = d.game_date
    d["p"] = d.prob_final_hybrid
    return d


def build():
    starts = pd.read_csv(C / "start_times.csv", dtype={"espn_id": str})
    out = []
    for s in ("NFL", "NBA", "NHL", "NCAAF", "NCAAB"):
        x = load(s)
        if s == "NCAAB":
            x = x.merge(
                pd.read_csv("../market/links.csv", dtype={"id": str}),
                on="id",
                validate="1:1",
            )
            x["key"] = x.slug.str[4:]
        elif s == "NCAAF":
            events = pd.DataFrame(
                [
                    a
                    for path in sorted(Path("cfb").glob("*.json"))
                    for a in json.loads(path.read_text())
                ],
                columns=["id", "start", "h", "a"],
            ).drop_duplicates("id")
            x = x.merge(events, on="id", validate="1:1")
            x["key"] = (
                "cfb-"
                + x.away_team.str.lower()
                + "-"
                + x.home_team.str.lower()
                + "-"
                + x.day
            )
        else:
            sc = starts[starts.sport == s].copy()
            for col in ("home", "away"):
                sc[col + "_team"] = sc[col].map(lambda v, sport=s: fix(sport, v))
            x = x.merge(
                sc[["day", "home_team", "away_team", "start_utc"]],
                on=["day", "home_team", "away_team"],
                validate="1:1",
            )
            x["start"] = x.start_utc
            x["key"] = (
                s.lower()
                + "-"
                + x.away_team.str.lower()
                + "-"
                + x.home_team.str.lower()
                + "-"
                + x.day
            )
        print(s, len(x))
        out.append(
            x[
                [
                    "sport",
                    "key",
                    "game_id",
                    "start",
                    "day",
                    "home_team",
                    "away_team",
                    "home_score",
                    "away_score",
                    "p",
                ]
            ]
        )
    d = pd.concat(out)
    d.start = pd.to_datetime(d.start, utc=True, format="mixed")
    assert d.key.is_unique and d.game_id.is_unique
    d.to_csv("games.csv", index=False)


if __name__ == "__main__":
    build()
