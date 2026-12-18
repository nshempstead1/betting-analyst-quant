"""Read public NBA event quotes and evaluate exact threshold contracts."""

import concurrent.futures
import gzip
import json
import re
import time
import unicodedata
import urllib.request
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

from model import over

ALIAS = {"GSW": "gs", "NYK": "ny", "PHX": "pho", "SAS": "sa", "NOP": "no"}


def short(team):
    return ALIAS.get(team, team.lower())


def namekey(s):
    return re.sub(
        "[^a-z]",
        "",
        unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower(),
    )


def utc():
    return datetime.now(UTC)


def fetch(slug):
    req = urllib.request.Request(
        "https://gateway.polymarket.us/v1/events/slug/" + slug,
        headers={"Accept-Encoding": "gzip"},
    )
    with urllib.request.urlopen(req, timeout=10) as res:
        src = (
            gzip.GzipFile(fileobj=res)
            if res.headers.get("Content-Encoding") == "gzip"
            else res
        )
        return json.loads(src.read(12000000))["event"]


def fee(px):
    v = Decimal(str(px))
    return float(
        (Decimal("0.0695") * v * (1 - v)).quantize(
            Decimal("0.01"), rounding=ROUND_CEILING
        )
    )


def match(m, slug, teams, start):
    if (
        m.get("sportsMarketType") != "basketball_player_points"
        or m.get("status") != "MARKET_STATUS_OPEN"
        or not m.get("active")
        or m.get("hidden")
        or m.get("closed")
    ):
        return None
    if datetime.fromisoformat(m["gameStartTime"]) != start:
        return None
    title = re.fullmatch(r"(.+) ([1-9][0-9]?)\+ points", m["title"])
    if not title:
        return None
    k = int(title[2])
    if m["line"] != k or not re.fullmatch(
        "astatc-" + slug + r"-pts-[a-z0-9-]+-gte" + str(k), m["slug"]
    ):
        return None
    sides = m["marketSides"]
    if len(sides) != 2 or not all(i.get("tradable") for i in sides):
        return None
    yes = next(i for i in sides if i["long"] and i["description"] == "Yes")
    if not any(not i["long"] and i["description"] == "No" for i in sides):
        return None
    team = yes["team"]["abbreviation"].lower()
    g = teams.get(team)
    if not g:
        return None
    player = [p for p in g["players"] if namekey(p["name"]) == namekey(title[1])]
    if len(player) != 1:
        return None
    p = player[0]
    b, a = [float(m[key]["value"]) for key in ("bestBidQuote", "bestAskQuote")]
    if not 0 < b < a < 1:
        return None
    prob = over(p["points"], k)
    for side, fair, price in [("YES", prob, a), ("NO", 1 - prob, round(1 - b, 6))]:
        cost = price + fee(price)
        if fair - cost > 1e-8:
            flags = []
            if p.get("uncertain"):
                flags.append("Check status")
            if p.get("appearances", 0) < 7:
                flags.append("Limited games")
            if a - b > 0.100001:
                flags.append("Wide spread")
            if abs(fair - price) > 0.20:
                flags.append("Large gap")
            return {
                "flags": flags,
                "slug": m["slug"],
                "name": p["name"],
                "team": g["team"],
                "game": g["game"],
                "start": g["start"],
                "points": p["points"],
                "line": k,
                "side": side,
                "fair": fair,
                "price": price,
                "cost": cost,
                "edge": fair - cost,
                "bid": b,
                "ask": a,
            }
    return {}


def depth(play):
    try:
        url = "https://gateway.polymarket.us/v1/markets/" + play["slug"] + "/book"
        with urllib.request.urlopen(url, timeout=3) as res:
            book = json.load(res)["marketData"]
        if book["marketSlug"] != play["slug"] or book["state"] != "MARKET_STATE_OPEN":
            return None
        yes = play["side"] == "YES"
        level = book["offers" if yes else "bids"][0]
        px = float(level["px"]["value"])
        size = float(level["qty"])
        if abs((px if yes else 1 - px) - play["price"]) > 1e-7 or not 1 <= size < 1e10:
            return None
        return dict(play, depth=size, checked=utc().isoformat())
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            time.sleep(5)
        return None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def collect(data, reader=fetch):
    games = {}
    day = data["generated"][:10]
    for g in data["groups"]:
        if datetime.fromisoformat(g["start"]) <= utc():
            continue
        a, h = g["game"].split(" @ ")
        slug = f"nba-{short(a)}-{short(h)}-{day}"
        games.setdefault(slug, {})[short(g["team"])] = g

    def event(item):
        slug, teams = item
        try:
            e = reader(slug)
            checked = utc()
            start = datetime.fromisoformat(e["startTime"])
            if (
                e["slug"] != slug
                or e.get("closed")
                or not e.get("active")
                or start <= checked
                or any(
                    datetime.fromisoformat(g["start"]) != start for g in teams.values()
                )
            ):
                return None
            found = []
            for m in e["markets"]:
                try:
                    r = match(m, slug, teams, start)
                except (ValueError, TypeError, KeyError, AttributeError, StopIteration):
                    continue
                if r is not None:
                    found.append(r)
            return len(found), [
                dict(r, checked=checked.isoformat()) for r in found if r
            ]
        except (OSError, ValueError, TypeError, KeyError):
            return None

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        items = [r for r in pool.map(event, games.items()) if r is not None]
    plays = sorted([p for _, rows in items for p in rows], key=lambda p: -p["edge"])
    # Limit background book traffic. Keep remaining event quotes visible for on-demand checks.
    candidates = [p for p in plays if p["line"] == 20 and not p["flags"]]
    checked_count = 0
    deadline = time.monotonic() + 55
    for play in candidates:
        if checked_count >= 18 or time.monotonic() >= deadline:
            play["flags"].append("Depth pending")
            continue
        time.sleep(1)
        value = depth(play)
        checked_count += 1
        if value is None:
            play["flags"].append("Depth unconfirmed")
        else:
            play.update(value)
    return {
        "plays": plays,
        "matched": sum(n for n, _ in items),
        "events": len(items),
        "expected": len(games),
        "checked": utc().isoformat(),
        "generated": data["generated"],
    }


if __name__ == "__main__":
    snapshot = json.loads(Path("projections.json").read_text())
    result = collect(snapshot)
    snapshot["quotes"] = result
    tmp = Path("prices.tmp")
    tmp.write_text(json.dumps(snapshot, allow_nan=False))
    tmp.replace("latest.json")
    print(result["events"], result["matched"], len(result["plays"]))
