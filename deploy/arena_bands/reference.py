"""Independent, exact pregame line matching against the public odds cache."""

import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

aliases = json.loads(Path(__file__).with_name("teams.json").read_text())


def clean(s):
    s = (
        unicodedata.normalize("NFKD", s)
        .encode("ascii", "ignore")
        .decode()
        .lower()
        .strip()
    )
    return re.sub("[^a-z0-9]", "", re.sub(r"\bstate\b", "st", s))


def code(s, name):
    return clean(aliases.get(s, {}).get(name.lower(), name))


def implied(v):
    return 100 / (v + 100) if v > 0 else v / (v - 100)


def latest(sp, now):
    data = json.loads(
        Path(
            "/opt/betting-analyst-quant/data/cache",
            f"pinnacle_direct_{sp.lower()}.json",
        ).read_text()
    )
    stamp = datetime.fromisoformat(data["fetched_utc"])
    if not 0 <= (now - stamp).total_seconds() <= 2100:
        return {}
    teams = {}
    for m in data["matchups"]:
        if (
            m.get("isLive")
            or m.get("parentId")
            or m.get("type") != "matchup"
            or not m.get("startTime")
        ):
            continue
        parts = {
            r["alignment"]: code(sp, r["name"])
            for r in m["participants"]
            if r.get("alignment") in ("away", "home")
        }
        if len(parts) != 2:
            continue
        start = datetime.fromisoformat(m["startTime"])
        if now < start:
            teams[m["id"]] = (parts["away"], parts["home"], start)
    out = {}
    for m in data["markets"]:
        if (
            m.get("matchupId") not in teams
            or m.get("status") != "open"
            or m.get("period") != 0
            or m.get("side") is not None
        ):
            continue
        kind = {"moneyline": "ML", "total": "TOTAL", "spread": "SPREAD"}.get(
            m.get("type")
        )
        if not kind:
            continue
        p = {v.get("designation"): v for v in m.get("prices", [])}
        a, b = ("over", "under") if kind == "TOTAL" else ("away", "home")
        if set(p) != {a, b} or not p[a].get("price") or not p[b].get("price"):
            continue
        line = p[a].get("points") if kind != "ML" else None
        if kind != "ML" and (
            line is None or p[b].get("points") != (-line if kind == "SPREAD" else line)
        ):
            continue
        away, home, start = teams[m["matchupId"]]
        pa, pb = (implied(p[k]["price"]) for k in (a, b))
        out.setdefault((away, home, kind, line), []).append(
            (start, pa / (pa + pb), data["fetched_utc"])
        )
    return out


def match(cache, r):
    k = (clean(r["away_team"]), clean(r["home_team"]), r["market_type"], r["line"])
    matches = [
        (p, t)
        for dt, p, t in cache.get(k, [])
        if abs((dt - datetime.fromisoformat(r["start_time"])).total_seconds()) <= 900
    ]
    if len(matches) != 1:
        return None
    p, t = matches[0]
    return {"prob": p if r["side"] == "YES" else 1 - p, "stamp": t}
