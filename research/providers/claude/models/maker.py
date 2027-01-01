"""Paper maker bids: would the bid the board shows have filled, and how did the fills do?

Rules, fixed before any result was seen:
- One bid per game and market type: 100 contracts at the first maker price shown with a model edge.
- It rests until the game starts, or until the model no longer sees an edge at that price.
- Every trade on Polymarket US comes from the exchange's public daily Time & Sales file. A trade
  BEYOND the bid's price must have filled it first. A trade AT the price fills it only if the bid was
  first in line; if it joined a queue, the result is "maybe".

No orders, keys or order book calls. A day's file (about 0.7 GB, read as a stream and not stored)
covers 5 PM to 5 PM Eastern and appears about 6:30 PM, so results arrive up to a day after a game.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from research.providers.claude.models.grade import won

SIZE = 100.0
MAX_GAP = 0.12
CLOSE_WINDOW = timedelta(minutes=90)
EASTERN = ZoneInfo("America/New_York")
FILES = "https://www.polymarketexchange.com/files/time-and-sales/"


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def trading_day(t: datetime) -> str:
    """The exchange day runs from 5 PM to 5 PM Eastern and is named for the day it ends."""
    local = t.astimezone(EASTERN)
    return (local.date() + timedelta(days=int(local.hour >= 17))).strftime("%Y%m%d")


def days_needed(b: dict) -> list[str]:
    first, last = (datetime.strptime(trading_day(utc(b[k])), "%Y%m%d") for k in ("posted_utc", "end_utc"))
    return [(first + timedelta(days=i)).strftime("%Y%m%d") for i in range((last - first).days + 1)]


def update(bids: dict[str, dict], games: Iterable[dict], now: datetime) -> None:
    """Post new paper bids, cancel those whose edge is gone, and note Pinnacle's latest price."""
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    for g in games:
        if utc(g["start_utc"]) <= now:
            continue
        for m in g["markets"]:
            key = f"{g['sport']}|{g['start_utc'][:10]}|{g['away']}|{g['home']}|{m['type']}"
            b = bids.get(key)
            if b is None:
                if m["maker_edge"] > 0:
                    pin, pin_edge = m["pinnacle"], m["pinnacle_maker_edge"]
                    bids[key] = {"sport": g["sport"], "away": g["away"], "home": g["home"], "type": m["type"], "pick": m["pick"], "slug": m["slug"], "side": m["side"],
                                 "line": m["line"], "price": m["maker_bid"], "first_in_line": m["first_in_line"], "model": m["model"], "pinnacle": pin,
                                 "agrees": bool(pin is not None and pin_edge > 0 and abs(m["model"] - pin) <= MAX_GAP),
                                 "posted_utc": stamp, "start_utc": g["start_utc"], "end_utc": g["start_utc"], "beyond": 0.0, "at": 0.0}
                continue
            if b["slug"] != m["slug"]:
                continue
            same = b["side"] == m["side"]
            if b["start_utc"] != g["start_utc"]:  # rescheduled
                b["end_utc"] = g["start_utc"] if b["end_utc"] == b["start_utc"] else b["end_utc"]
                b["start_utc"] = g["start_utc"]
            if m["pinnacle"] is not None:
                b["last_pinnacle"], b["last_pinnacle_utc"] = round(m["pinnacle"] if same else 1 - m["pinnacle"], 4), stamp
            if b["end_utc"] == b["start_utc"] and (m["model"] if same else 1 - m["model"]) <= b["price"]:
                b["end_utc"] = stamp


def add_trades(bids: Iterable[dict], lines: Iterable[bytes]) -> int:
    """Count the contracts that traded at, or beyond, each resting bid. Prices are for YES."""
    by_slug: dict[bytes, list[dict]] = {}
    for b in bids:
        by_slug.setdefault(b["slug"].encode(), []).append(b)
    seen = 0
    for raw in lines:
        parts = raw.split(b",")
        if len(parts) != 4 or parts[1] not in by_slug:
            continue
        when, price, qty = datetime.fromisoformat(parts[0].decode()), float(parts[2]), float(parts[3])
        seen += 1
        for b in by_slug[parts[1]]:
            if not utc(b["posted_utc"]) < when < utc(b["end_utc"]):
                continue
            gap = b["price"] - (price if b["side"] == "YES" else 1 - price)
            if gap > 1e-6:
                b["beyond"] += qty
            elif gap > -1e-6:
                b["at"] += qty
    return seen


def stream(day: str, session=requests) -> Iterable[bytes]:
    with session.get(f"{FILES}{day}-time-and-sales.csv", stream=True, timeout=30) as r:
        r.raise_for_status()
        want, got, rest = int(r.headers.get("content-length") or 0), 0, b""
        for chunk in r.iter_content(1 << 20):
            got += len(chunk)
            *full, rest = (rest + chunk).split(b"\n")
            yield from full
        if want and got < want:
            raise ValueError("the trade file was cut short")
        if rest:
            yield rest


def check_fills(state: dict, now: datetime, session=requests) -> str | None:
    """Read at most one new daily file per call. Returns its date, or None if nothing is due."""
    bids, done = state["bids"], state["files"]
    # A file can only be out once its day has ended, at 5 PM Eastern.
    due = sorted({d for b in bids.values() for d in days_needed(b) if d < trading_day(now) and d not in done})
    if not due:
        return None
    manifest = session.get(f"{FILES}manifest.json", timeout=15)
    manifest.raise_for_status()
    out = {f["filename"][:8] for f in manifest.json()["files"]}
    day = next((d for d in due if d in out), None)
    if day is None:
        return None
    fresh = {k: dict(b) for k, b in bids.items() if day in days_needed(b)}  # a broken download changes nothing
    if not add_trades(fresh.values(), stream(day, session)):
        raise ValueError(f"no trade in {day} matched any paper bid")
    bids.update(fresh)
    done.append(day)
    return day


def status(b: dict, done: list[str], now: datetime) -> str:
    sure = b["beyond"] + (b["at"] if b["first_in_line"] else 0.0)
    if sure >= SIZE:
        return "filled"
    if utc(b["end_utc"]) > now or any(d not in done for d in days_needed(b)):
        return "waiting"
    return "maybe" if b["beyond"] + b["at"] > 0 else "missed"


def settle(bids: Iterable[dict], sport: str, results: pd.DataFrame) -> None:
    final = {(str(r.game_date)[:10], r.home_team, r.away_team): (r.margin_home, r.total_points) for r in results.itertuples()}
    for b in bids:
        if b["sport"] == sport and "won" not in b:
            day = utc(b["start_utc"]).astimezone(EASTERN).date().isoformat()
            if (day, b["home"], b["away"]) in final:
                b["won"] = won(b, *map(float, final[(day, b["home"], b["away"])]))  # None is a push


def _returns(rows: list[dict]) -> dict:
    """Profit over stake with no fee, and Pinnacle's last price before the start minus the bid."""
    played = [b for b in rows if b.get("won") is not None]
    stake = sum(b["price"] for b in played)
    close = [b["last_pinnacle"] - b["price"] for b in rows
             if "last_pinnacle" in b and timedelta(0) <= utc(b["start_utc"]) - utc(b["last_pinnacle_utc"]) <= CLOSE_WINDOW]
    return {"settled": len(played), "roi_pct": round(100 * sum(b["won"] - b["price"] for b in played) / stake, 1) if stake else None,
            "close_n": len(close), "close_cents": round(100 * sum(close) / len(close), 2) if close else None}


def report(state: dict, now: datetime) -> dict:
    rows = [b | {"status": status(b, state["files"], now)} for b in state["bids"].values()]
    groups = {}
    for name, keep in (("agrees", True), ("other", False)):
        mine = [b for b in rows if b["agrees"] is keep]
        checked = [b for b in mine if b["status"] != "waiting"]
        groups[name] = {"waiting": len(mine) - len(checked), "checked": len(checked), **{s: sum(b["status"] == s for b in checked) for s in ("filled", "maybe", "missed")},
                        "fills": _returns([b for b in checked if b["status"] == "filled"]), "if_all_filled": _returns(checked)}
    recent = sorted((b for b in rows if b["status"] != "waiting"), key=lambda b: b["start_utc"], reverse=True)[:15]
    keep = ("sport", "away", "home", "type", "pick", "price", "status", "agrees", "start_utc", "won")
    return {"size": SIZE, "since": min((b["posted_utc"] for b in rows), default=None), "last_file": max(state["files"], default=None),
            "groups": groups, "recent": [{k: b.get(k) for k in keep} for b in recent]}
