"""Live 24/7 Betting Model Accuracy, EV, Unit Sizing & Human-Gated Order Hub.

Defaults to STRICTLY READ-ONLY / DRY-RUN mode (zero live orders unless the human explicitly
starts the server with `--with-account` AND exports `POLYMARKET_LIVE_TRADING=1` on their own server).
Every order-writing action routes through `pm_us_trade.execute_single_order_gateway` /
`cancel_single_order_gateway` and requires a live `POST /v1/order/preview` confirmation table first.
Serves an interactive dark-theme quantitative dashboard on http://127.0.0.1:8787 powered by:
  - All paper-trading ledgers (`data/paper_trades/*_paper_ledger.jsonl`)
  - Editable model configs (`configs/models/*.json`)
  - Live self-learning calibration diagnostics (`optimize_blend_weight` from settled trades)
  - 24/7 read-only tracker heartbeat & daily health snapshots (`data/reports/daily_health_*.json`)
  - Sanitized read-only bot audit feed (`data/bot_state/bot_audit.jsonl`, zero secrets)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import numpy as np

from betting_analyst.best_value import rank_best_value_bets, rank_pure_model_plays
from betting_analyst.book_edge import (
    enrich_model_plays_with_cached_pinnacle,
    load_latest_book_edge,
    scan_book_edge_all,
)
from betting_analyst.pm_us_mm import DEFAULT_MM_DIR, load_latest_mm_payload, run_mm_scan
from betting_analyst.stage6_calibrate import optimize_blend_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEDGER_DIR = PROJECT_ROOT / "data" / "paper_trades"
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
BOT_STATE_DIR = PROJECT_ROOT / "data" / "bot_state"
CONFIGS_DIR = PROJECT_ROOT / "configs" / "models"
MM_DIR = DEFAULT_MM_DIR

_MARKET_SEARCH_LOCK = threading.Lock()
_MARKET_SEARCH_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_MARKET_QUERY_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_MARKET_BOOK_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_MARKET_SEARCH_TTL_SEC = 45.0
_MARKET_QUERY_TTL_SEC = 30.0
_MARKET_BOOK_TTL_SEC = 5.0


def _quote_val(q: Any) -> float | None:
    if q is None:
        return None
    if isinstance(q, dict):
        q = q.get("value")
    try:
        return float(q)
    except Exception:
        return None


def _market_obj_to_search_row(
    m: dict[str, Any],
    *,
    sport_hint: str,
    ev_slug: str,
    ev_title: str,
    ev_start: str,
    now_utc: str,
) -> dict[str, Any]:
    mslug = str(m.get("slug") or "")
    question = str(m.get("question") or m.get("title") or mslug)
    outcome = str(m.get("title") or m.get("outcome") or "").strip()
    yes_bid = _quote_val(m.get("bestBidQuote"))
    yes_ask = _quote_val(m.get("bestAskQuote"))
    tick = float(m.get("orderPriceMinTickSize") or 0.01)
    min_qty = float(m.get("minimumTradeQty") or 0.01)
    no_ask = round(1.0 - yes_bid, 4) if yes_bid is not None else None
    no_bid = round(1.0 - yes_ask, 4) if yes_ask is not None else None
    smt = str(m.get("sportsMarketType") or "").lower()
    sp_lbl = sport_hint
    if not sp_lbl:
        low_s = f"{ev_slug} {mslug}".lower()
        if "nfl" in low_s:
            sp_lbl = "NFL_PROPS" if "player" in smt else "NFL"
        elif "nba" in low_s:
            sp_lbl = "NBA"
        elif "nhl" in low_s:
            sp_lbl = "NHL"
        elif "cbb" in low_s or "ncaab" in low_s:
            sp_lbl = "NCAAB"
        else:
            sp_lbl = "MARKET"
    elif sp_lbl == "NFL" and "player" in smt:
        sp_lbl = "NFL_PROPS"
    return {
        "sport": sp_lbl,
        "event_slug": ev_slug,
        "event_date": str(ev_start or "")[:10],
        "start_time": ev_start,
        "matchup": ev_title,
        "market_slug": mslug,
        "question": question,
        "outcome": outcome,
        "line": m.get("line"),
        "sports_market_type": m.get("sportsMarketType") or "",
        "yes_bid": round(yes_bid, 4) if yes_bid is not None else None,
        "yes_ask": round(yes_ask, 4) if yes_ask is not None else None,
        "no_bid": no_bid,
        "no_ask": no_ask,
        "tick": tick,
        "min_qty": min_qty,
        "checked_utc": now_utc,
    }


def _search_live_pm_us_markets(query: str, sport_filter: str = "ALL", limit: int = 24) -> dict[str, Any]:
    """Strictly keyless public search across ALL open Polymarket US markets (games, props, futures, or direct slug)."""
    q_raw = str(query or "").strip()
    q = q_raw.lower()
    sp_req = str(sport_filter or "ALL").strip().upper()
    now_ts = time.time()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if len(q) < 2:
        return {"ok": True, "checked_utc": now_utc, "results": []}

    matches_by_slug: dict[str, dict[str, Any]] = {}

    # 1. Universal Polymarket US public search (covers futures, Super Bowl, NFC Champ, games, props, awards, or exact slug)
    cache_key = f"{q}|{sp_req}"
    with _MARKET_SEARCH_LOCK:
        q_cached = _MARKET_QUERY_CACHE.get(cache_key)
    if q_cached and (now_ts - q_cached[0]) < _MARKET_QUERY_TTL_SEC:
        for row in q_cached[1]:
            matches_by_slug[row["market_slug"]] = row
    else:
        uni_rows: list[dict[str, Any]] = []
        try:
            from polymarket_us import PolymarketUS

            pub = PolymarketUS()
            # Direct exact market slug lookup if user pasted a slug (e.g. aec-nfl-chi-buf-2026-12-19)
            if " " not in q and "-" in q and len(q) >= 8:
                try:
                    m_resp = pub.markets.retrieve_by_slug(q)
                    m_obj = (m_resp or {}).get("market") or m_resp or {}
                    if isinstance(m_obj, dict) and m_obj.get("slug") and m_obj.get("status") == "MARKET_STATUS_OPEN":
                        uni_rows.append(
                            _market_obj_to_search_row(
                                m_obj,
                                sport_hint="",
                                ev_slug=str(m_obj.get("eventSlug") or ""),
                                ev_title=str(m_obj.get("eventTitle") or m_obj.get("question") or m_obj.get("slug")),
                                ev_start=str(m_obj.get("gameStartTime") or m_obj.get("endDate") or ""),
                                now_utc=now_utc,
                            )
                        )
                except Exception:
                    pass

            # Universal public search endpoint (filter client-side: active == True and closed == False)
            if not uni_rows:
                sr = pub.search.query({"query": q_raw, "limit": 20}) or {}
                for ev in sr.get("events") or []:
                    if not ev.get("active") or ev.get("closed"):
                        continue
                    ev_slug = str(ev.get("slug") or "")
                    ev_title = str(ev.get("title") or ev_slug)
                    ev_start = str(ev.get("startTime") or ev.get("endDate") or "")
                    for m in ev.get("markets") or []:
                        if m.get("status") != "MARKET_STATUS_OPEN":
                            continue
                        row = _market_obj_to_search_row(
                            m,
                            sport_hint="",
                            ev_slug=ev_slug,
                            ev_title=ev_title,
                            ev_start=ev_start,
                            now_utc=now_utc,
                        )
                        if sp_req not in {"ALL", ""} and not row["sport"].startswith(sp_req):
                            continue
                        hay = f"{row['question']} {row['outcome']} {row['market_slug']} {ev_title} {ev_slug}".lower()
                        if all(tok in hay for tok in q.split()):
                            uni_rows.append(row)
        except Exception:
            uni_rows = []
        with _MARKET_SEARCH_LOCK:
            _MARKET_QUERY_CACHE[cache_key] = (now_ts, uni_rows)
        for row in uni_rows:
            matches_by_slug[row["market_slug"]] = row

    # 2. Merge cached 4-sport game/prop markets when few results came back from universal search
    if len(matches_by_slug) < limit:
        from betting_analyst.pm_us_paper import fetch_live_pm_us_events

        sports = ("NFL", "NBA", "NHL", "NCAAB") if sp_req in {"ALL", ""} else ((sp_req,) if sp_req in {"NFL", "NBA", "NHL", "NCAAB"} else ("NFL",))
        for sp in sports:
            with _MARKET_SEARCH_LOCK:
                cached = _MARKET_SEARCH_CACHE.get(sp)
            if cached and (now_ts - cached[0]) < _MARKET_SEARCH_TTL_SEC:
                events = cached[1]
            else:
                try:
                    events = fetch_live_pm_us_events(sp, max_events=12 if sp != "NCAAB" else 20)
                except Exception:
                    events = []
                with _MARKET_SEARCH_LOCK:
                    _MARKET_SEARCH_CACHE[sp] = (now_ts, events)

            for ev in events:
                ev_slug = str(ev.get("slug") or "")
                ev_title = str(ev.get("title") or ev_slug)
                ev_start = str(ev.get("startTime") or "")
                for m in ev.get("markets") or []:
                    if m.get("status") != "MARKET_STATUS_OPEN":
                        continue
                    mslug = str(m.get("slug") or "")
                    if mslug in matches_by_slug:
                        continue
                    question = str(m.get("question") or mslug)
                    hay = f"{question} {mslug} {ev_title} {ev_slug}".lower()
                    if not all(tok in hay for tok in q.split()):
                        continue
                    matches_by_slug[mslug] = _market_obj_to_search_row(
                        m,
                        sport_hint=sp,
                        ev_slug=ev_slug,
                        ev_title=ev_title,
                        ev_start=ev_start,
                        now_utc=now_utc,
                    )
                    if len(matches_by_slug) >= limit * 3:
                        break

    matches = list(matches_by_slug.values())
    # Prioritize quoted liquid markets & primary ML/futures first
    def _rank_key(x: dict[str, Any]) -> tuple[int, int, float]:
        has_q = 0 if (x["yes_bid"] is not None and x["yes_ask"] is not None) else 1
        ms = str(x["market_slug"]).lower()
        is_main = 0 if (ms.startswith("aec-") or ms.startswith("tec-nfl-")) else (1 if not ("1h-" in ms or "2h-" in ms or "1q-" in ms) else 2)
        sp_w = abs((x["yes_ask"] or 0.5) - (x["yes_bid"] or 0.5))
        return (has_q, is_main, sp_w)

    matches.sort(key=_rank_key)
    return {"ok": True, "checked_utc": now_utc, "results": matches[:limit]}


def _codex_prop_book(slug: str) -> dict:
    """Check public order book prices and sizes for a specific NBA threshold before preview."""
    import re
    import urllib.request

    if not re.fullmatch(r"astatc-nba-[a-z0-9-]{5,130}-pts-[a-z0-9-]+-gte[1-9][0-9]?", slug):
        raise ValueError("Invalid NBA points contract")
    def read(kind):
        url = f"https://gateway.polymarket.us/v1/markets/{slug}/{kind}"
        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.load(response)["marketData"]
        if data["marketSlug"] != slug:
            raise ValueError("Wrong contract")
        return data

    book = read("book")
    if book["state"] != "MARKET_STATE_OPEN":
        raise ValueError("Market closed")
    bid = float(book["bids"][0]["px"]["value"])
    ask = float(book["offers"][0]["px"]["value"])
    if not 0 < bid < ask < 1:
        raise ValueError("Invalid spread")
    return {
        "ok": True, "book_ok": True, "status": "MARKET_STATUS_OPEN", "market_slug": slug,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "yes_ask": ask, "no_ask": round(1 - bid, 6),
        "yes_asks": [{"price": float(book["offers"][0]["px"]["value"]), "contracts": float(book["offers"][0]["qty"])}],
        "no_asks": [{"price": round(1 - float(book["bids"][0]["px"]["value"]), 6), "contracts": float(book["bids"][0]["qty"])}],
    }


def _fetch_live_pm_us_book(slug: str) -> dict[str, Any]:
    """Strictly keyless public live order book + BBO + tick metadata for any Polymarket US market slug (cached 5s)."""
    mslug = str(slug or "").strip()
    now_ts = time.time()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not mslug or len(mslug) < 4:
        return {"ok": False, "error": "Market slug is required.", "checked_utc": now_utc}

    with _MARKET_SEARCH_LOCK:
        cached = _MARKET_BOOK_CACHE.get(mslug)
    if cached and (now_ts - cached[0]) < _MARKET_BOOK_TTL_SEC:
        return dict(cached[1])

    from polymarket_us import PolymarketUS

    pub = PolymarketUS()
    m_meta: dict[str, Any] = {}
    bbo_md: dict[str, Any] = {}
    book_md: dict[str, Any] = {}
    try:
        m_resp = pub.markets.retrieve_by_slug(mslug) or {}
        m_meta = m_resp.get("market") or m_resp or {}
    except Exception as exc:
        return {"ok": False, "error": f"Market lookup failed for {mslug}: {exc}", "checked_utc": now_utc}

    book_ok = False
    for attempt in range(2):
        try:
            bk_resp = pub.markets.book(mslug) or {}
            book_md = bk_resp.get("marketData") or {}
            if isinstance(book_md, dict) and ("bids" in book_md or "offers" in book_md or "state" in book_md):
                book_ok = True
                break
        except Exception:
            book_md = {}
        if attempt == 0:
            time.sleep(0.15)

    try:
        bbo_resp = pub.markets.bbo(mslug) or {}
        bbo_md = bbo_resp.get("marketData") or {}
    except Exception:
        bbo_md = {}

    def _parse_levels(raw: list[dict[str, Any]], invert: bool = False) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        cum = 0.0
        for lvl in (raw or [])[:6]:
            px = _quote_val(lvl.get("px"))
            qty = _quote_val(lvl.get("qty"))
            if px is None or qty is None or qty <= 0:
                continue
            side_px = round(1.0 - px, 4) if invert else round(px, 4)
            usd = round(side_px * qty, 2)
            cum = round(cum + usd, 2)
            out.append({"price": side_px, "yes_price": round(px, 4), "contracts": round(qty, 2), "usd": usd, "cum_usd": cum})
        return out

    raw_bids = book_md.get("bids") or []
    raw_offers = book_md.get("offers") or []
    yes_bids = _parse_levels(raw_bids, invert=False)
    yes_asks = _parse_levels(raw_offers, invert=False)
    # In binary YES/NO books, buying NO at (1 - yes_bid) hits YES bids; resting a NO bid at (1 - yes_ask) pairs with YES asks
    no_asks = _parse_levels(raw_bids, invert=True)
    no_bids = _parse_levels(raw_offers, invert=True)

    yes_bid = _quote_val(bbo_md.get("bestBid"))
    yes_ask = _quote_val(bbo_md.get("bestAsk"))
    if yes_bid is None and yes_bids:
        yes_bid = yes_bids[0]["price"]
    if yes_ask is None and yes_asks:
        yes_ask = yes_asks[0]["price"]
    if yes_bid is None:
        yes_bid = _quote_val(m_meta.get("bestBidQuote"))
    if yes_ask is None:
        yes_ask = _quote_val(m_meta.get("bestAskQuote"))

    no_bid = round(1.0 - yes_ask, 4) if yes_ask is not None else None
    no_ask = round(1.0 - yes_bid, 4) if yes_bid is not None else None
    spread_c = round((yes_ask - yes_bid) * 100.0, 2) if (yes_bid is not None and yes_ask is not None) else None

    tick = float(m_meta.get("orderPriceMinTickSize") or 0.01)
    min_qty = float(m_meta.get("minimumTradeQty") or 0.01)
    shares_traded = _quote_val(bbo_md.get("sharesTraded")) or _quote_val((book_md.get("stats") or {}).get("sharesTraded"))
    open_interest = _quote_val(bbo_md.get("openInterest")) or _quote_val((book_md.get("stats") or {}).get("openInterest"))
    last_trade_px = _quote_val(bbo_md.get("lastTradePx")) or _quote_val((book_md.get("stats") or {}).get("lastTradePx"))

    payload = {
        "ok": True,
        "book_ok": book_ok,
        "checked_utc": now_utc,
        "price_source": "bestBid/bestAsk & book bids/offers",
        "market_slug": str(m_meta.get("slug") or mslug),
        "event_slug": str(m_meta.get("eventSlug") or ""),
        "title": str(m_meta.get("title") or m_meta.get("question") or mslug),
        "question": str(m_meta.get("question") or m_meta.get("title") or mslug),
        "outcome": str(m_meta.get("outcome") or m_meta.get("title") or "YES"),
        "status": str(m_meta.get("status") or ""),
        "tick": tick,
        "min_qty": min_qty,
        "yes_bid": round(yes_bid, 4) if yes_bid is not None else None,
        "yes_ask": round(yes_ask, 4) if yes_ask is not None else None,
        "no_bid": no_bid,
        "no_ask": no_ask,
        "spread_cents": spread_c,
        "shares_traded": round(shares_traded, 2) if shares_traded is not None else None,
        "open_interest": round(open_interest, 2) if open_interest is not None else None,
        "last_trade_px": round(last_trade_px, 4) if last_trade_px is not None else None,
        "yes_bids": yes_bids,
        "yes_asks": yes_asks,
        "no_bids": no_bids,
        "no_asks": no_asks,
    }
    if book_ok:
        with _MARKET_SEARCH_LOCK:
            _MARKET_BOOK_CACHE[mslug] = (now_ts, payload)
    return dict(payload)


DEFAULT_RESET_WATCH_MARKETS: list[dict[str, Any]] = [
    {
        "slug": "aec-nfl-chi-buf-2026-12-19",
        "label": "Bears ML (Sat Dec 19)",
        "default_ask_target": 0.4100,
        "default_bid_target": 0.4100,
    },
    {
        "slug": "tec-nfl-champ-2027-02-14-w-chibea",
        "label": "Bears Super Bowl 2027",
        "default_ask_target": 0.0900,
        "default_bid_target": 0.0900,
    },
    {
        "slug": "tec-nfl-nfcchamp-2027-01-31-w-chi",
        "label": "Bears NFC Champ 2027",
        "default_ask_target": 0.1700,
        "default_bid_target": 0.1700,
    },
]
_DEFAULT_RESET_LABELS: dict[str, str] = {m["slug"]: m["label"] for m in DEFAULT_RESET_WATCH_MARKETS}


def compute_thu_reset_window(now_utc: datetime | None = None) -> dict[str, Any]:
    """Compute Polymarket US Thursday 6:00-8:00 AM ET maintenance reset & 8:00 AM ET reopen countdown."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)

    et_tz = ZoneInfo("America/New_York")
    now_et = now.astimezone(et_tz)

    # Monday=0 ... Thursday=3
    days_to_thu = (3 - now_et.weekday()) % 7
    thu_date = now_et.date() + timedelta(days=days_to_thu)
    win_start = datetime(thu_date.year, thu_date.month, thu_date.day, 6, 0, 0, tzinfo=et_tz)
    win_reopen = datetime(thu_date.year, thu_date.month, thu_date.day, 8, 0, 0, tzinfo=et_tz)
    fresh_end = datetime(thu_date.year, thu_date.month, thu_date.day, 8, 15, 0, tzinfo=et_tz)

    if win_start <= now_et < win_reopen:
        phase = "maintenance"
        next_start = win_start + timedelta(days=7)
        next_reopen = win_reopen
    elif win_reopen <= now_et < fresh_end:
        phase = "fresh_reopen"
        next_start = win_start + timedelta(days=7)
        next_reopen = win_reopen + timedelta(days=7)
    else:
        phase = "normal"
        if now_et >= win_reopen:
            win_start = win_start + timedelta(days=7)
            win_reopen = win_reopen + timedelta(days=7)
        next_start = win_start
        next_reopen = win_reopen

    return {
        "checked_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "now_et": now_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "phase": phase,
        "next_reset_start_utc": next_start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "next_reset_start_et": next_start.strftime("%a %b %d, %I:%M %p %Z"),
        "next_reopen_utc": next_reopen.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "next_reopen_et": next_reopen.strftime("%a %b %d, %I:%M %p %Z"),
        "seconds_to_reset_start": max(0, int((next_start.astimezone(timezone.utc) - now).total_seconds())),
        "seconds_to_reopen": max(0, int((next_reopen.astimezone(timezone.utc) - now).total_seconds())),
    }


def _fetch_reset_watch_snapshot(
    slugs: list[str] | None = None,
    *,
    book_fetcher: Callable[[str], dict[str, Any]] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Read-only order-book snapshot for Reset Queue & Low-Ask Watch Strip."""
    clean_slugs: list[str] = []
    seen: set[str] = set()
    for raw in (slugs or [m["slug"] for m in DEFAULT_RESET_WATCH_MARKETS]):
        s = str(raw or "").strip()
        if len(s) >= 4 and s not in seen:
            seen.add(s)
            clean_slugs.append(s)
        if len(clean_slugs) >= 8:
            break
    if not clean_slugs:
        clean_slugs = [m["slug"] for m in DEFAULT_RESET_WATCH_MARKETS]

    fetcher = book_fetcher or _fetch_live_pm_us_book
    reset_win = compute_thu_reset_window(now_utc)

    def _one(slug: str) -> dict[str, Any]:
        bk = fetcher(slug) or {}
        if not bk.get("ok"):
            return {
                "slug": slug,
                "label": _DEFAULT_RESET_LABELS.get(slug, slug),
                "ok": False,
                "book_ok": False,
                "error": str(bk.get("error") or "Book unavailable"),
                "checked_utc": bk.get("checked_utc") or reset_win["checked_utc"],
            }
        yes_bids = bk.get("yes_bids") or []
        yes_asks = bk.get("yes_asks") or []
        # Treat L2 depth as verified when explicitly flagged book_ok=True or when levels are present
        book_ok = bool(bk.get("book_ok", bool(yes_bids or yes_asks)))
        top_bid = yes_bids[0] if yes_bids else {}
        top_ask = yes_asks[0] if yes_asks else {}
        best_bid = bk.get("yes_bid")
        best_ask = bk.get("yes_ask")
        bid_qty = float(top_bid.get("contracts") or 0.0) if book_ok else None
        bid_usd = float(top_bid.get("usd") or 0.0) if book_ok else None
        ask_qty = float(top_ask.get("contracts") or 0.0) if book_ok else None
        ask_usd = float(top_ask.get("usd") or 0.0) if book_ok else None
        tick = float(bk.get("tick") or 0.01)
        tot_qty = (bid_qty or 0.0) + (ask_qty or 0.0)
        bid_imb_pct = round(((bid_qty or 0.0) / tot_qty) * 100.0, 1) if (book_ok and tot_qty > 0) else None

        gap_tick_bid = None
        if best_bid is not None and best_ask is not None and (best_ask - best_bid) >= (2.0 * tick - 1e-9):
            gap_tick_bid = round(best_bid + tick, 4)

        return {
            "slug": bk.get("market_slug") or slug,
            "label": _DEFAULT_RESET_LABELS.get(slug) or str(bk.get("title") or slug),
            "title": str(bk.get("title") or bk.get("question") or slug),
            "ok": True,
            "book_ok": book_ok,
            "status": str(bk.get("status") or ""),
            "tick": tick,
            "checked_utc": str(bk.get("checked_utc") or reset_win["checked_utc"]),
            "price_source": str(bk.get("price_source") or "bestBid/bestAsk & book bids/offers"),
            "best_bid": best_bid,
            "best_bid_qty": round(bid_qty, 2) if bid_qty is not None else None,
            "best_bid_usd": round(bid_usd, 2) if bid_usd is not None else None,
            "best_ask": best_ask,
            "best_ask_qty": round(ask_qty, 2) if ask_qty is not None else None,
            "best_ask_usd": round(ask_usd, 2) if ask_usd is not None else None,
            "spread_cents": bk.get("spread_cents"),
            "last_trade_px": bk.get("last_trade_px"),
            "bid_imbalance_pct": bid_imb_pct,
            "empty_bid_queue": bool(book_ok and bid_qty is not None and bid_qty < 25.0),
            "gap_tick_bid": gap_tick_bid,
        }

    with ThreadPoolExecutor(max_workers=min(2, len(clean_slugs))) as pool:
        markets = list(pool.map(_one, clean_slugs))

    return {
        "ok": True,
        "checked_utc": reset_win["checked_utc"],
        "reset_window": reset_win,
        "markets": markets,
    }


_LIVE_BBO_LOCK = threading.Lock()
_LIVE_BBO_CACHE: dict[str, dict[str, Any]] = {}
_LIVE_WATCH_SLUGS: list[str] = []
_LIVE_WATCH_SPORTS: set[str] = set()
_LIVE_WAKE_EVENT = threading.Event()
_LIVE_POLLER_STARTED = False
_LIVE_POLLER_META: dict[str, Any] = {
    "running": False,
    "last_sweep_utc": None,
    "last_pinnacle_utc": None,
    "cached_slugs": 0,
    "backoff_until_epoch": 0.0,
}
_LIVE_BBO_TTL_SEC = 45.0
_LIVE_PINNACLE_TTL_SEC = 180.0
_LIVE_BBO_SLEEP_BETWEEN_REQ = 1.25


def _register_live_watch_plays(
    pending_plays: list[dict[str, Any]],
    book_edge_plays: list[dict[str, Any]] | None = None,
) -> None:
    """Register upcoming market slugs & sports in display priority order for live BBO & Pinnacle polling."""
    from betting_analyst.best_value import is_upcoming_play

    new_slugs: list[str] = []
    sports: set[str] = set()
    seen: set[str] = set()
    for coll in (pending_plays or [], book_edge_plays or []):
        for p in coll:
            if not is_upcoming_play(p):
                continue
            slug = str(p.get("market_slug") or "").strip()
            sp = str(p.get("sport") or "").upper()
            if sp in {"NFL", "NBA", "NHL", "NCAAB"}:
                sports.add(sp)
            if len(slug) >= 4 and slug not in seen:
                seen.add(slug)
                new_slugs.append(slug)
                if len(new_slugs) >= 60:
                    break
        if len(new_slugs) >= 60:
            break
    with _LIVE_BBO_LOCK:
        changed = (new_slugs != _LIVE_WATCH_SLUGS) or (sports != _LIVE_WATCH_SPORTS)
        _LIVE_WATCH_SLUGS[:] = new_slugs
        _LIVE_WATCH_SPORTS.clear()
        _LIVE_WATCH_SPORTS.update(sports)
    if changed and new_slugs:
        _LIVE_WAKE_EVENT.set()


def _best_live_quote_for_slug(
    slug: str,
    live_bbo_map: dict[str, dict[str, Any]] | None = None,
    ws_live_books: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Pick the freshest valid YES bestBid/bestAsk quote for a market slug from live API cache or WS L2."""
    cand_api = (live_bbo_map or {}).get(slug)
    cand_ws = (ws_live_books or {}).get(slug)
    best: dict[str, Any] | None = None
    best_ts = ""

    if isinstance(cand_api, dict):
        yb, ya = cand_api.get("yes_bid"), cand_api.get("yes_ask")
        ts = str(cand_api.get("checked_utc") or "")
        if yb is not None and ya is not None and 0.01 <= float(yb) < float(ya) <= 0.99:
            best = {"yes_bid": round(float(yb), 4), "yes_ask": round(float(ya), 4), "checked_utc": ts, "source": "live_api_bbo"}
            best_ts = ts

    if isinstance(cand_ws, dict):
        yb, ya = cand_ws.get("yes_bid"), cand_ws.get("yes_ask")
        ts = str(cand_ws.get("received_utc") or cand_ws.get("ts_utc") or cand_ws.get("checked_utc") or "")
        if yb is not None and ya is not None and 0.01 <= float(yb) < float(ya) <= 0.99 and ts >= best_ts:
            best = {"yes_bid": round(float(yb), 4), "yes_ask": round(float(ya), 4), "checked_utc": ts, "source": "live_ws_l2"}

    return best


def _overlay_live_bbo_on_pending_plays(
    pending_plays: list[dict[str, Any]],
    *,
    live_bbo_map: dict[str, dict[str, Any]] | None = None,
    ws_live_books: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return shallow copies of pending plays overlaid with live Polymarket US BBO (never mutates disk ledger)."""
    if live_bbo_map is None:
        with _LIVE_BBO_LOCK:
            live_bbo_map = dict(_LIVE_BBO_CACHE)
    out: list[dict[str, Any]] = []
    for rec in pending_plays:
        slug = str(rec.get("market_slug") or "")
        q = _best_live_quote_for_slug(slug, live_bbo_map=live_bbo_map, ws_live_books=ws_live_books)
        cur_ts = max(str(rec.get("closing_captured_utc") or ""), str(rec.get("snapshot_utc") or ""))
        if q and q["checked_utc"] >= cur_ts:
            cp = dict(rec)
            cp["closing_yes_bid"] = q["yes_bid"]
            cp["closing_yes_ask"] = q["yes_ask"]
            cp["closing_captured_utc"] = q["checked_utc"]
            cp["live_quote_utc"] = q["checked_utc"]
            cp["live_quote_source"] = q["source"]
            out.append(cp)
        else:
            out.append(rec)
    return out


def _overlay_live_bbo_on_book_edge(
    book_edge_plays: list[dict[str, Any]],
    *,
    live_bbo_map: dict[str, dict[str, Any]] | None = None,
    ws_live_books: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Overlay live Polymarket US BBO onto Book Edge plays and recompute live EV & edges."""
    from betting_analyst.pm_us_paper import DEFAULT_TAKER_FEE_THETA, polymarket_us_fee_adj_ev_pct

    if live_bbo_map is None:
        with _LIVE_BBO_LOCK:
            live_bbo_map = dict(_LIVE_BBO_CACHE)
    out: list[dict[str, Any]] = []
    for row in book_edge_plays:
        slug = str(row.get("market_slug") or "")
        q = _best_live_quote_for_slug(slug, live_bbo_map=live_bbo_map, ws_live_books=ws_live_books)
        cur_ts = str(row.get("live_quote_utc") or row.get("snapshot_utc") or "")
        if not q or q["checked_utc"] < cur_ts:
            out.append(row)
            continue
        cp = dict(row)
        yb, ya = q["yes_bid"], q["yes_ask"]
        side = str(cp.get("side") or "YES").upper()
        tk = float(cp.get("tick") or 0.01)
        if side == "YES":
            side_bid, ask = yb, ya
            mid = round(0.5 * (yb + ya), 4)
        else:
            side_bid, ask = round(1.0 - ya, 4), round(1.0 - yb, 4)
            mid = round(1.0 - 0.5 * (yb + ya), 4)
        mkr = round(side_bid + tk, 4) if (side_bid + tk) < (ask - 1e-6) else round(side_bid, 4)
        fair_p = float(cp.get("book_fair_prob") or cp.get("pinnacle_prob") or cp.get("combined_prob") or mid)
        t_ev, fee_c = polymarket_us_fee_adj_ev_pct(fair_p, ask, theta=DEFAULT_TAKER_FEE_THETA)
        m_ev, _ = polymarket_us_fee_adj_ev_pct(fair_p, mkr, theta=0.0)
        eff_c = round(ask + fee_c, 4)
        cp["yes_bid"] = yb
        cp["yes_ask"] = ya
        cp["side_bid"] = side_bid
        cp["price_paid"] = round(ask, 4)
        cp["maker_bid_price"] = round(mkr, 4)
        cp["effective_cost"] = eff_c
        cp["market_mid_prob"] = mid
        cp["spread_cents"] = round((ya - yb) * 100.0, 2)
        cp["fee_adj_ev_pct"] = round(t_ev, 2)
        cp["maker_ev_pct"] = round(m_ev, 2)
        cp["pinnacle_taker_ev_pct"] = round(t_ev, 2)
        cp["pinnacle_maker_ev_pct"] = round(m_ev, 2)
        cp["taker_edge_cents"] = round((fair_p - eff_c) * 100.0, 2)
        cp["maker_edge_cents"] = round((fair_p - mkr) * 100.0, 2)
        cp["snapshot_utc"] = q["checked_utc"]
        cp["live_quote_utc"] = q["checked_utc"]
        cp["live_quote_source"] = q["source"]
        out.append(cp)
    return out


def _overlay_live_bbo_on_claude_board(board: dict[str, Any]) -> dict[str, Any]:
    """Refresh the Claude board's Polymarket prices from the live quote cache (read-only; no extra API calls).

    Only the price side moves: ask, bid, fee, maker bid and the edges that follow from them. The model and
    Pinnacle probabilities stay as the board built them, and the file on disk is never touched.
    """
    from betting_analyst.pm_us_paper import _compute_maker_bid, polymarket_us_fee_adj_ev_pct

    try:
        from betting_analyst.pm_us_ws_recorder import load_fresh_ws_books

        ws_live_books, _ = load_fresh_ws_books(max_age_seconds=300.0)
    except Exception:
        ws_live_books = {}
    with _LIVE_BBO_LOCK:
        live_bbo_map = dict(_LIVE_BBO_CACHE)
    if not live_bbo_map and not ws_live_books:
        return board

    def _less(p: Any, cost: float) -> float | None:
        return None if p is None else round(float(p) - cost, 4)

    for sv in (board.get("sports") or {}).values():
        if not isinstance(sv, dict):
            continue
        for g in sv.get("games") or []:
            base_ts = str(g.get("quotes_utc") or sv.get("quotes_utc") or "")
            for m in g.get("markets") or []:
                try:
                    q = _best_live_quote_for_slug(str(m.get("slug") or ""), live_bbo_map=live_bbo_map, ws_live_books=ws_live_books)
                    if not q or str(q["checked_utc"]) <= base_ts or m.get("model") is None:
                        continue
                    yb, ya = float(q["yes_bid"]), float(q["yes_ask"])
                    ask, bid = (ya, yb) if str(m.get("side")).upper() == "YES" else (round(1.0 - yb, 4), round(1.0 - ya, 4))
                    tick = round(float(m.get("ask") or 0.0) - float(m.get("maker_bid") or 0.0), 4)
                    tick = tick if 0.001 <= tick <= 0.05 else 0.01
                    prob = float(m["model"])
                    _, fee = polymarket_us_fee_adj_ev_pct(prob, ask)
                    post = _compute_maker_bid(bid, ask, tick)
                    m.update({
                        "ask": round(ask, 4), "bid": round(bid, 4), "fee": round(fee, 4), "maker_bid": post,
                        "first_in_line": post > bid + 1e-9,
                        "edge": round(prob - ask - fee, 4), "maker_edge": round(prob - post, 4),
                        "pinnacle_edge": _less(m.get("pinnacle"), ask + fee), "pinnacle_maker_edge": _less(m.get("pinnacle"), post),
                        "fair_edge": _less(m.get("fair"), ask + fee),
                        "live_quote_utc": str(q["checked_utc"]), "live_quote_source": q.get("source"),
                    })
                except (TypeError, ValueError, KeyError):
                    continue
    return board


def start_live_quote_poller() -> bool:
    """Start a rate-limit-safe background poller keeping upcoming Polymarket US BBO & Pinnacle direct odds live."""
    global _LIVE_POLLER_STARTED
    with _LIVE_BBO_LOCK:
        if _LIVE_POLLER_STARTED:
            return False
        _LIVE_POLLER_STARTED = True
        _LIVE_POLLER_META["running"] = True

    def _loop() -> None:
        from polymarket_us import PolymarketUS

        pub = PolymarketUS()
        last_pin_refresh: dict[str, float] = {}
        last_venue_refresh: dict[str, float] = {}
        venue_cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
        first_iter = True
        while True:
            if not first_iter:
                _LIVE_WAKE_EVENT.wait(timeout=15.0)
                _LIVE_WAKE_EVENT.clear()
            first_iter = False
            now_ep = time.time()

            with _LIVE_BBO_LOCK:
                backoff_until = float(_LIVE_POLLER_META.get("backoff_until_epoch") or 0.0)
                slugs = list(_LIVE_WATCH_SLUGS)
                sports = sorted(_LIVE_WATCH_SPORTS)

            # Skip slugs already streamed fresh via WebSocket L2 (zero REST calls needed for them!)
            ws_covered: set[str] = set()
            try:
                from betting_analyst.pm_us_ws_recorder import load_fresh_ws_books

                ws_books, _ = load_fresh_ws_books(max_age_seconds=300.0)
                ws_covered = set(ws_books.keys())
                with _LIVE_BBO_LOCK:
                    _LIVE_POLLER_META["ws_live_slugs"] = len(ws_covered)
            except Exception:
                pass

            # 1. Refresh REST fallback BBO ONLY for slugs not already covered by WebSocket L2 (paced 1.25s)
            if slugs and now_ep >= backoff_until:
                refreshed = 0
                for slug in slugs:
                    if slug in ws_covered:
                        continue
                    with _LIVE_BBO_LOCK:
                        prev = _LIVE_BBO_CACHE.get(slug)
                    if prev and (time.time() - float(prev.get("epoch") or 0.0)) < _LIVE_BBO_TTL_SEC:
                        continue
                    try:
                        resp = pub.markets.bbo(slug) or {}
                        bmd = resp.get("marketData") or {}
                        yb = _quote_val(bmd.get("bestBid"))
                        ya = _quote_val(bmd.get("bestAsk"))
                        if yb is not None and ya is not None and 0.01 <= yb < ya <= 0.99:
                            ts_u = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                            with _LIVE_BBO_LOCK:
                                _LIVE_BBO_CACHE[slug] = {
                                    "yes_bid": round(yb, 4),
                                    "yes_ask": round(ya, 4),
                                    "checked_utc": ts_u,
                                    "epoch": time.time(),
                                }
                            refreshed += 1
                    except Exception as exc:
                        msg = str(exc).lower()
                        if "429" in msg or "rate" in msg or "1015" in msg:
                            with _LIVE_BBO_LOCK:
                                _LIVE_POLLER_META["backoff_until_epoch"] = time.time() + 120.0
                            break
                    time.sleep(_LIVE_BBO_SLEEP_BETWEEN_REQ)

                with _LIVE_BBO_LOCK:
                    _LIVE_POLLER_META["cached_slugs"] = len(_LIVE_BBO_CACHE)
                    if refreshed > 0:
                        _LIVE_POLLER_META["last_sweep_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            # 2. Refresh free keyless Pinnacle Arcadia direct cache every 3 min for active upcoming sports
            if sports:
                try:
                    from betting_analyst.sharp_consensus import fetch_pinnacle_direct_cached

                    for sp in sports:
                        if (time.time() - last_pin_refresh.get(sp, 0.0)) < _LIVE_PINNACLE_TTL_SEC:
                            continue
                        try:
                            fetch_pinnacle_direct_cached(sp, ttl_seconds=int(_LIVE_PINNACLE_TTL_SEC))
                            last_pin_refresh[sp] = time.time()
                            with _LIVE_BBO_LOCK:
                                _LIVE_POLLER_META["last_pinnacle_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        except Exception:
                            pass
                        time.sleep(0.25)
                except Exception:
                    pass

    def _venue_loop() -> None:
        """Dedicated non-blocking live poller for Kalshi, DraftKings, FanDuel & BetMGM (3-min TTL)."""
        venue_cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
        first_v = True
        while True:
            if not first_v:
                time.sleep(180.0)
            first_v = False
            try:
                from betting_analyst.venue_shopping import SPORT_TO_ODDS_API_KEY, fetch_live_venue_odds_cached

                refreshed_any = False
                for sp in SPORT_TO_ODDS_API_KEY:
                    try:
                        _, st = fetch_live_venue_odds_cached(sp, venue_cache_dir, ttl_seconds=180)
                        if st in ("fetched_live", "cache_hit"):
                            refreshed_any = True
                    except Exception:
                        pass
                    time.sleep(0.25)
                if refreshed_any:
                    with _LIVE_BBO_LOCK:
                        _LIVE_POLLER_META["last_venue_odds_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            except Exception:
                pass

    threading.Thread(target=_loop, name="pm-live-quote-poller", daemon=True).start()
    threading.Thread(target=_venue_loop, name="venue-odds-live-poller", daemon=True).start()
    return True


_INTEGRITY_CACHE: Dict[str, Tuple[float, Any]] = {}


def _cached_integrity_payload(key: str, ttl_sec: float, builder, force: bool = False) -> Any:
    now_m = time.monotonic()
    hit = _INTEGRITY_CACHE.get(key)
    if not force and hit and (now_m - hit[0]) < ttl_sec:
        return hit[1]
    val = builder()
    _INTEGRITY_CACHE[key] = (now_m, val)
    return val


def is_live_trading_armed(include_account: bool) -> bool:
    """True ONLY when server runs with --with-account AND human explicitly set POLYMARKET_LIVE_TRADING=1."""
    return bool(include_account and os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1")


_ACTIVITY_TIER_CACHE: dict[str, Any] = {
    "fetched_epoch": 0.0,
    "taker_vol_30d": None,
    "maker_vol_30d": None,
    "est_app_tier": None,
    "recent_trades": [],
}


def fetch_local_account_readonly(client: Any | None = None) -> dict[str, Any]:
    """Authenticated READ-ONLY Polymarket US account snapshot (Workflow c only, zero order code).

    Intended exclusively for local execution on the user's own machine with POLYMARKET_KEY_ID and
    POLYMARKET_SECRET_KEY exported in their shell. Never reads .env, never prints keys, and never
    calls any order-writing endpoint.
    """
    checked_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    use_tier_cache = client is None
    if client is None:
        key_id = os.environ.get("POLYMARKET_KEY_ID", "").strip()
        secret = os.environ.get("POLYMARKET_SECRET_KEY", "").strip()
        if not key_id or not secret:
            return {
                "connected": False,
                "checked_utc": checked_utc,
                "error": "POLYMARKET_KEY_ID / POLYMARKET_SECRET_KEY not set in local shell.",
            }
        from polymarket_us import PolymarketUS

        client = PolymarketUS(key_id=key_id, secret_key=secret)

    try:
        bal_resp = client.account.balances() or {}
        balances = bal_resp.get("balances") or []
        primary = balances[0] if balances else {}
        current_balance = round(float(primary.get("currentBalance", 0.0) or 0.0), 2)
        buying_power = round(float(primary.get("buyingPower", 0.0) or 0.0), 2)
        open_orders_usd = round(float(primary.get("openOrders", 0.0) or 0.0), 2)
        unsettled_usd = round(float(primary.get("unsettledFunds", 0.0) or 0.0), 2)

        raw_positions: dict[str, Any] = {}
        cursor: str | None = None
        for _ in range(20):
            pos_resp = client.portfolio.positions({"cursor": cursor} if cursor else {}) or {}
            chunk = pos_resp.get("positions") or {}
            if isinstance(chunk, dict):
                raw_positions.update(chunk)
            if pos_resp.get("eof", True) or not pos_resp.get("nextCursor"):
                break
            cursor = str(pos_resp["nextCursor"])

        active_positions: list[dict[str, Any]] = []
        for slug, info in sorted(raw_positions.items()):
            if not isinstance(info, dict):
                continue
            net_s = str(info.get("netPositionDecimal", info.get("netPosition", "0")) or "0")
            try:
                net_v = float(net_s)
            except ValueError:
                net_v = 0.0
            if abs(net_v) <= 1e-9:
                continue
            cost_val = info.get("cost")
            if isinstance(cost_val, dict):
                cost_val = cost_val.get("value")
            active_positions.append(
                {
                    "market_slug": slug,
                    "side": "YES" if net_v > 0 else "NO",
                    "contracts": round(abs(net_v), 4),
                    "net_position_decimal": net_s,
                    "cost_usd": round(float(cost_val), 2) if cost_val not in (None, "") else None,
                }
            )

        raw_orders = (client.orders.list() or {}).get("orders") or []
        open_orders: list[dict[str, Any]] = []
        for o in raw_orders:
            if not isinstance(o, dict):
                continue
            px = o.get("price")
            px_val = px.get("value") if isinstance(px, dict) else px
            open_orders.append(
                {
                    "id": o.get("id"),
                    "market_slug": o.get("marketSlug") or o.get("market_slug"),
                    "intent": o.get("intent"),
                    "price_yes": px_val,
                    "quantity": o.get("quantity"),
                    "leaves_quantity": o.get("leavesQuantity", o.get("leaves_quantity")),
                    "state": o.get("state"),
                }
            )

        taker_vol_30d: float | None = None
        maker_vol_30d: float | None = None
        est_app_tier: str | None = None
        recent_trades: list[dict[str, Any]] = []
        now_ep = time.time()
        if use_tier_cache and _ACTIVITY_TIER_CACHE["fetched_epoch"] and (now_ep - float(_ACTIVITY_TIER_CACHE["fetched_epoch"])) < 600.0:
            taker_vol_30d = _ACTIVITY_TIER_CACHE["taker_vol_30d"]
            maker_vol_30d = _ACTIVITY_TIER_CACHE["maker_vol_30d"]
            est_app_tier = _ACTIVITY_TIER_CACHE["est_app_tier"]
            recent_trades = list(_ACTIVITY_TIER_CACHE.get("recent_trades") or [])
        elif hasattr(client.portfolio, "activities"):
            try:
                cutoff = datetime.now(timezone.utc) - timedelta(days=30)
                tv, mv = 0.0, 0.0
                act_cursor: str | None = None
                for _ in range(15):
                    act_resp = client.portfolio.activities({"limit": 100, **({"cursor": act_cursor} if act_cursor else {})}) or {}
                    for a in act_resp.get("activities") or []:
                        if a.get("type") != "ACTIVITY_TYPE_TRADE":
                            continue
                        t = a.get("trade") or {}
                        ts_iso = str(t.get("createTime") or "")
                        ts_raw = ts_iso.replace("Z", "+00:00")
                        if ts_raw:
                            try:
                                if datetime.fromisoformat(ts_raw) < cutoff:
                                    continue
                            except ValueError:
                                pass
                        px_v = float(((t.get("price") or {}).get("value")) or 0.0)
                        qty_v = float(t.get("qtyDecimal") or t.get("qty") or 0.0)
                        notional = px_v * qty_v
                        is_agg = bool(t.get("isAggressor"))
                        if is_agg:
                            tv += notional
                        else:
                            mv += notional
                        if len(recent_trades) < 30:
                            raw_side = str(t.get("side") or t.get("orderSide") or "").upper()
                            raw_intent = str(t.get("intent") or t.get("orderIntent") or "").upper()
                            raw_out = str(t.get("outcome") or "").upper()
                            side_clean = ""
                            if "SELL_LONG" in raw_intent:
                                side_clean = "SELL YES"
                            elif "SELL_SHORT" in raw_intent:
                                side_clean = "SELL NO"
                            elif "BUY_LONG" in raw_intent:
                                side_clean = "BUY YES"
                            elif "BUY_SHORT" in raw_intent:
                                side_clean = "BUY NO"
                            elif raw_side or raw_out:
                                act = "BUY" if ("BUY" in raw_side or t.get("isBuy") is True) else ("SELL" if ("SELL" in raw_side or t.get("isBuy") is False) else "")
                                out_lbl = "NO" if ("NO" in raw_out or "SHORT" in raw_side) else ("YES" if ("YES" in raw_out or "LONG" in raw_side) else raw_side.replace("ORDER_SIDE_", ""))
                                side_clean = f"{act} {out_lbl}".strip()
                            elif t.get("isBuy") is not None:
                                side_clean = "BUY" if bool(t.get("isBuy")) else "SELL"
                            recent_trades.append(
                                {
                                    "time_utc": ts_iso[:19].replace("T", " "),
                                    "market_slug": str(t.get("marketSlug") or t.get("market_slug") or ""),
                                    "side": side_clean,
                                    "intent": raw_intent,
                                    "price": round(px_v, 4),
                                    "qty": round(qty_v, 2),
                                    "cost_usd": round(notional, 2),
                                    "role": "Taker" if is_agg else "Maker ($0)",
                                }
                            )
                    if act_resp.get("eof", True) or not act_resp.get("nextCursor"):
                        break
                    act_cursor = str(act_resp["nextCursor"])
                taker_vol_30d = round(tv, 2)
                maker_vol_30d = round(mv, 2)
                est_app_tier = (
                    "Tier 4 (0.0695)"
                    if tv >= 250_000
                    else ("Tier 3 (0.09)" if tv >= 50_000 else ("Tier 2 (0.10)" if tv >= 10_000 else "Tier 1 (0.11)"))
                )
                if use_tier_cache:
                    _ACTIVITY_TIER_CACHE.update(
                        {
                            "fetched_epoch": now_ep,
                            "taker_vol_30d": taker_vol_30d,
                            "maker_vol_30d": maker_vol_30d,
                            "est_app_tier": est_app_tier,
                            "recent_trades": recent_trades,
                        }
                    )
            except Exception:
                pass

        return {
            "connected": True,
            "checked_utc": checked_utc,
            "current_balance": current_balance,
            "buying_power": buying_power,
            "open_orders_usd": open_orders_usd,
            "unsettled_funds_usd": unsettled_usd,
            "taker_vol_30d": taker_vol_30d,
            "maker_vol_30d": maker_vol_30d,
            "est_app_tier": est_app_tier,
            "positions": active_positions,
            "open_orders": open_orders,
            "recent_trades": recent_trades,
        }
    except Exception as exc:
        return {
            "connected": False,
            "checked_utc": checked_utc,
            "error": f"Account read failed ({type(exc).__name__})",
        }

TIER_UNITS: dict[str, float] = {
    "A+ (Strong)": 1.5,
    "A (Solid)": 1.0,
    "B (Lean)": 0.5,
    "CHECK INJURY": 0.0,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _safe_mean(vals: list[float], ndigits: int = 4) -> float | None:
    return round(statistics.mean(vals), ndigits) if vals else None


def _count_upcoming_slate_projections() -> int:
    try:
        from betting_analyst.projections_explorer import build_full_game_projections

        return int(build_full_game_projections(include_sharp_cache=False).get("total_games") or 0)
    except Exception:
        return 0


def _trade_unit_size(trade: dict[str, Any]) -> float:
    """Assign canonical unit size (0.0u / 0.5u / 1.0u / 1.5u) from tier & Kelly sizing."""
    tier = str(trade.get("confidence_tier") or "")
    if tier == "CHECK INJURY":
        return 0.0
    if tier in TIER_UNITS:
        return TIER_UNITS[tier]
    ev = float(trade.get("fee_adj_ev_pct", 0.0))
    return 1.5 if ev >= 6.0 else (1.0 if ev >= 3.5 else (0.5 if ev >= 1.5 else 0.0))


def _summarize_bucket(items: list[dict[str, Any]]) -> dict[str, Any]:
    settled = [x for x in items if x.get("status") in {"WON", "LOST"}]
    pending = [x for x in items if x.get("status") == "PENDING"]
    with_clv = [x for x in items if x.get("clv_cents") is not None]

    staked = sum(float(x.get("paper_stake_usd", 0.0)) for x in settled)
    taker_pnl = sum(float(x.get("paper_pnl_usd", 0.0)) for x in settled)
    maker_pnl = sum(float(x.get("maker_paper_pnl_usd", x.get("paper_pnl_usd", 0.0))) for x in settled)
    wins = sum(1 for x in settled if x.get("status") == "WON")
    n_s = len(settled)

    # EV% averages (all items & settled items)
    evs_all = [float(x["fee_adj_ev_pct"]) for x in items if x.get("fee_adj_ev_pct") is not None]
    evs_settled = [float(x["fee_adj_ev_pct"]) for x in settled if x.get("fee_adj_ev_pct") is not None]
    mkr_evs = [float(x["maker_ev_pct"]) for x in items if x.get("maker_ev_pct") is not None]

    # Standardized units risked & net units won/lost (1.0u = $20 baseline on $1,000 paper bankroll)
    units_risked = 0.0
    units_net = 0.0
    for x in settled:
        u = _trade_unit_size(x)
        if u <= 0:
            continue
        eff_cost = float(x.get("effective_cost") or x.get("price_paid") or 0.5)
        units_risked += u
        if x.get("status") == "WON":
            units_net += u * ((1.0 / max(0.02, eff_cost)) - 1.0)
        else:
            units_net -= u

    win_rate = round(100.0 * wins / n_s, 2) if n_s else None
    exp_win_rate = round(100.0 * statistics.mean(float(x.get("blended_prob", 0.5)) for x in settled), 2) if n_s else None
    briers = [float(x["brier"]) for x in settled if x.get("brier") is not None]
    lls = [float(x["log_loss"]) for x in settled if x.get("log_loss") is not None]
    clvs = [float(x["clv_cents"]) for x in with_clv]
    beat_close = round(100.0 * sum(1 for c in clvs if c > 0) / len(clvs), 1) if clvs else None
    maker_clvs: list[float] = []
    for x in items:
        mc = x.get("maker_clv_cents")
        if mc is not None:
            try:
                maker_clvs.append(float(mc))
                continue
            except (TypeError, ValueError):
                pass
        if x.get("clv_cents") is not None and x.get("closing_market_prob") is not None and x.get("maker_bid_price") is not None:
            try:
                cm = float(x["closing_market_prob"])
                mb = float(x["maker_bid_price"])
                if 0.0 < cm < 1.0 and 0.0 < mb < 1.0:
                    maker_clvs.append(round((cm - mb) * 100.0, 2))
            except (TypeError, ValueError):
                pass
    maker_beat_close = round(100.0 * sum(1 for c in maker_clvs if c > 0) / len(maker_clvs), 1) if maker_clvs else None

    return {
        "total": len(items),
        "pending": len(pending),
        "settled": n_s,
        "wins": wins,
        "losses": n_s - wins,
        "win_rate_pct": win_rate,
        "exp_win_rate_pct": exp_win_rate,
        "calibration_gap_pct": round(win_rate - exp_win_rate, 2) if (win_rate is not None and exp_win_rate is not None) else None,
        "avg_ev_pct": _safe_mean(evs_all, 2),
        "settled_avg_ev_pct": _safe_mean(evs_settled, 2),
        "avg_maker_ev_pct": _safe_mean(mkr_evs, 2),
        "units_risked": round(units_risked, 2),
        "units_net": round(units_net, 2),
        "staked_usd": round(staked, 2),
        "taker_pnl_usd": round(taker_pnl, 2),
        "taker_roi_pct": round(100.0 * taker_pnl / staked, 2) if staked > 0 else 0.0,
        "maker_pnl_usd": round(maker_pnl, 2),
        "maker_roi_pct": round(100.0 * maker_pnl / staked, 2) if staked > 0 else 0.0,
        "brier": _safe_mean(briers),
        "log_loss": _safe_mean(lls),
        "clv_count": len(clvs),
        "mean_clv_cents": round(statistics.mean(clvs), 2) if clvs else None,
        "beat_close_pct": beat_close,
        "maker_clv_count": len(maker_clvs),
        "mean_maker_clv_cents": round(statistics.mean(maker_clvs), 2) if maker_clvs else None,
        "maker_beat_close_pct": maker_beat_close,
    }


def _compute_self_learning_metrics(settled: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit empirical optimal model-vs-market blend weight & Brier skill score from settled paper trades."""
    usable = [
        t
        for t in settled
        if t.get("raw_model_prob") is not None
        and t.get("market_mid_prob") is not None
        and t.get("actual_outcome") is not None
    ]
    if len(usable) < 10:
        return {
            "ready": False,
            "n_usable": len(usable),
            "optimal_blend_weight": None,
            "model_brier": None,
            "market_brier": None,
            "brier_skill_vs_market": None,
        }

    p_raw = np.array([float(t["raw_model_prob"]) for t in usable], dtype=np.float64)
    p_mkt = np.array([float(t["market_mid_prob"]) for t in usable], dtype=np.float64)
    p_bld = np.array([float(t["blended_prob"]) for t in usable], dtype=np.float64)
    y = np.array([int(t["actual_outcome"]) for t in usable], dtype=np.int64)

    opt_w, opt_ll = optimize_blend_weight(p_raw, p_mkt, y)
    brier_bld = float(np.mean((p_bld - y) ** 2))
    brier_mkt = float(np.mean((p_mkt - y) ** 2))
    brier_skill = round(brier_mkt - brier_bld, 5)  # Positive = our blended model beat market mid!

    return {
        "ready": True,
        "n_usable": len(usable),
        "optimal_blend_weight": round(float(opt_w), 3),
        "optimal_log_loss": round(float(opt_ll), 5),
        "model_brier": round(brier_bld, 5),
        "market_brier": round(brier_mkt, 5),
        "brier_skill_vs_market": brier_skill,
    }


def _attach_original_forecasts(board, tracked, pure, pending):
    """Compare only identical contracts and sides actually listed in Model Plays."""
    by_side = {}
    for play in [*pure, *tracked]:
        slug, side = play.get("market_slug"), play.get("side")
        prob = play.get("raw_model_prob")
        if not slug or side not in ("YES", "NO") or prob is None:
            continue
        entry = pending.get((slug, side)) or {}
        by_side[slug, side] = {
            "prob": prob,
            "version": play.get("model_version"),
            "forecast_utc": play.get("entry_snapshot_utc") or entry.get("snapshot_utc"),
        }
    for row in board:
        row["original"] = by_side.get((row.get("market_slug"), row.get("side")))


def build_dashboard_payload(
    ledger_dir: Path = LEDGER_DIR,
    reports_dir: Path = REPORTS_DIR,
    bot_state_dir: Path = BOT_STATE_DIR,
    configs_dir: Path = CONFIGS_DIR,
    *,
    include_account: bool = False,
    account_client: Any | None = None,
) -> dict[str, Any]:
    """Aggregate all paper ledgers, EV & unit metrics, equity curves, learning diagnostics & heartbeat."""
    all_trades: list[dict[str, Any]] = []
    if ledger_dir.exists():
        for lp in sorted(ledger_dir.glob("*_paper_ledger.jsonl")):
            for r in _read_jsonl(lp):
                r.setdefault("sport", lp.stem.replace("_paper_ledger", "").upper())
                r["unit_size"] = _trade_unit_size(r)
                all_trades.append(r)

    all_trades.sort(key=lambda x: str(x.get("snapshot_utc") or x.get("event_date") or ""))

    raw_clean_trades = [t for t in all_trades if t.get("confidence_tier") != "CHECK INJURY"]
    dedup_clean: dict[tuple[str, str], dict[str, Any]] = {}
    for t in raw_clean_trades:
        k = (str(t.get("market_slug") or t.get("trade_id") or ""), str(t.get("side") or ""))
        prev = dedup_clean.get(k)
        # Prefer settled rows over pending, otherwise keep most recent snapshot
        if prev is None:
            dedup_clean[k] = t
        else:
            prev_s = prev.get("status") in {"WON", "LOST"}
            cur_s = t.get("status") in {"WON", "LOST"}
            if (cur_s and not prev_s) or (cur_s == prev_s and str(t.get("snapshot_utc") or "") >= str(prev.get("snapshot_utc") or "")):
                dedup_clean[k] = t
    clean_trades = sorted(dedup_clean.values(), key=lambda x: str(x.get("snapshot_utc") or x.get("event_date") or ""))
    quarantined = [t for t in all_trades if t.get("confidence_tier") == "CHECK INJURY"]

    overall = _summarize_bucket(all_trades)
    clean_summary = _summarize_bucket(clean_trades)
    quarantine_summary = _summarize_bucket(quarantined)

    by_sport = {
        sp: _summarize_bucket([t for t in all_trades if str(t.get("sport", "UNK")).upper() == sp])
        for sp in sorted({str(t.get("sport", "UNK")).upper() for t in all_trades})
    }
    by_model = {
        mv: _summarize_bucket([t for t in all_trades if str(t.get("model_version", "UNK")) == mv])
        for mv in sorted({str(t.get("model_version", "UNK")) for t in all_trades})
    }
    by_market = {
        mt: _summarize_bucket([t for t in all_trades if str(t.get("market_type", "UNK")) == mt])
        for mt in sorted({str(t.get("market_type", "UNK")) for t in all_trades})
    }
    by_tier = {
        tier: _summarize_bucket([t for t in all_trades if str(t.get("confidence_tier", "UNK")) == tier])
        for tier in ("A+ (Strong)", "A (Solid)", "B (Lean)", "CHECK INJURY")
        if any(t.get("confidence_tier") == tier for t in all_trades)
    }

    settled_chrono = [t for t in all_trades if t.get("status") in {"WON", "LOST"}]
    learning = _compute_self_learning_metrics(settled_chrono)
    learning_clean = _compute_self_learning_metrics([t for t in settled_chrono if t.get("confidence_tier") != "CHECK INJURY"])

    eq_curve: list[dict[str, Any]] = []
    cum_taker = 0.0
    cum_maker = 0.0
    cum_clean_taker = 0.0
    cum_clean_maker = 0.0
    cum_units = 0.0
    for idx, t in enumerate(settled_chrono, 1):
        tp = float(t.get("paper_pnl_usd", 0.0))
        mp = float(t.get("maker_paper_pnl_usd", tp))
        cum_taker += tp
        cum_maker += mp
        if t.get("confidence_tier") != "CHECK INJURY":
            cum_clean_taker += tp
            cum_clean_maker += mp
            u = float(t.get("unit_size", 0.0))
            eff_cost = float(t.get("effective_cost") or t.get("price_paid") or 0.5)
            cum_units += (u * ((1.0 / max(0.02, eff_cost)) - 1.0)) if t.get("status") == "WON" else (-u)
        eq_curve.append(
            {
                "n": idx,
                "date": str(t.get("event_date") or ""),
                "label": f"{t.get('sport')} {t.get('selection', '')[:22]}",
                "taker_cum": round(cum_taker, 2),
                "maker_cum": round(cum_maker, 2),
                "clean_taker_cum": round(cum_clean_taker, 2),
                "clean_maker_cum": round(cum_clean_maker, 2),
                "clean_units_cum": round(cum_units, 2),
            }
        )

    recommendations: list[dict[str, str]] = []
    lr_active = learning_clean if learning_clean.get("ready") else learning
    if lr_active["ready"]:
        opt_w = lr_active["optimal_blend_weight"]
        bsk = lr_active["brier_skill_vs_market"]
        sev = "good" if (bsk is not None and bsk >= 0) else "warn"
        recommendations.append(
            {
                "severity": sev,
                "title": f"Optimal Model Blend Weight = {opt_w:.2f} (N={lr_active['n_usable']} graded)",
                "detail": (
                    f"Model Brier {lr_active['model_brier']:.4f} vs Market Mid {lr_active['market_brier']:.4f} "
                    f"(Skill {bsk:+.4f})."
                ),
            }
        )
    if clean_summary["settled"] < 50:
        recommendations.append(
            {
                "severity": "info",
                "title": f"Sample Size Building ({clean_summary['settled']}/50 graded plays)",
                "detail": "Calibration metrics tighten automatically as more games finish each night.",
            }
        )
    for sp, stat in by_sport.items():
        if stat["settled"] >= 10 and stat["calibration_gap_pct"] is not None:
            if stat["calibration_gap_pct"] < -3.5:
                recommendations.append(
                    {
                        "severity": "warn",
                        "title": f"{sp} Overconfident ({stat['calibration_gap_pct']:+.1f}% Win vs Exp)",
                        "detail": f"Lower `market_blend_weight` by 0.05 in configs/models/{sp.lower()}*.json and run `model_lab --compare`.",
                    }
                )
            elif stat["calibration_gap_pct"] > 3.5:
                recommendations.append(
                    {
                        "severity": "good",
                        "title": f"{sp} Outperforming Expected Win Rate ({stat['calibration_gap_pct']:+.1f}%)",
                        "detail": f"Keep tracking CLV across 30+ more {sp} games before scaling up.",
                    }
                )
        if stat["clv_count"] >= 10 and stat["mean_clv_cents"] is not None and stat["mean_clv_cents"] < -0.5:
            recommendations.append(
                {
                    "severity": "warn",
                    "title": f"{sp} Negative Mean CLV ({stat['mean_clv_cents']:+.2f}c)",
                    "detail": f"Tighten `main_line_min_price`/`max_spread_cents` or test passive Maker bids on {sp}.",
                }
            )

    from betting_analyst.pm_us_paper import DEFAULT_SPORT_CONFIGS, _parse_utc_iso

    active_model_set: set[str] = {p.stem for p in DEFAULT_SPORT_CONFIGS.values()}
    if (configs_dir / "nfl_props_v4.json").exists():
        active_model_set.add("nfl_props_v4")
    elif (configs_dir / "nfl_props_v3.json").exists():
        active_model_set.add("nfl_props_v3")

    model_configs: list[dict[str, Any]] = []
    if configs_dir.exists():
        for cp in sorted(configs_dir.glob("*.json")):
            if cp.name == "INCUMBENT_FREEZE.json":
                continue
            try:
                c = json.loads(cp.read_text(encoding="utf-8"))
                pt = c.get("paper_trading", {})
                mv = str(c.get("model_version", cp.stem))
                model_configs.append(
                    {
                        "file": cp.name,
                        "model_version": mv,
                        "sport": c.get("sport", ""),
                        "is_active": mv in active_model_set,
                        "description": c.get("description", ""),
                        "n_features": len(c.get("features", [])),
                        "market_blend_weight": pt.get("market_blend_weight"),
                        "min_ev_pct": pt.get("min_fee_adj_ev_pct"),
                        "min_depth_usd": pt.get("min_book_depth_usd"),
                        "stake_check_injury": pt.get("stake_check_injury"),
                    }
                )
            except Exception:
                continue
    model_configs.sort(key=lambda x: (not bool(x.get("is_active")), str(x.get("sport") or ""), str(x.get("model_version") or "")))

    daemon_status: dict[str, Any] = {"running": False, "status": "NOT_STARTED_YET"}
    status_file = reports_dir / "daemon_status.json"
    if status_file.exists():
        try:
            daemon_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    bot_audit_tail: list[dict[str, Any]] = []
    audit_file = bot_state_dir / "bot_audit.jsonl"
    for row in _read_jsonl(audit_file)[-20:]:
        bot_audit_tail.append(
            {
                "timestamp_utc": row.get("timestamp_utc"),
                "event": row.get("event"),
                "slug": row.get("slug") or (row.get("order_payload") or {}).get("marketSlug"),
                "mode": row.get("mode"),
                "status": row.get("status"),
                "order_id": row.get("order_id"),
                "max_order_cost_usd": row.get("max_order_cost_usd"),
            }
        )
    bot_audit_tail.reverse()

    bot_spend: dict[str, Any] = {}
    spend_file = bot_state_dir / "spend_state.json"
    if spend_file.exists():
        try:
            bot_spend = json.loads(spend_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    account_snap: dict[str, Any] | None = (
        fetch_local_account_readonly(client=account_client) if include_account else None
    )
    sizing_balance = (
        float(account_snap["buying_power"])
        if (account_snap and account_snap.get("connected") and account_snap.get("buying_power") is not None)
        else 500.0
    )

    raw_pending = [t for t in all_trades if t.get("status") == "PENDING"]
    # Keep the most recent snapshot per (market_slug, side) so stale older model runs don't duplicate
    dedup_pending: dict[tuple[str, str], dict[str, Any]] = {}
    for t in raw_pending:
        k = (str(t.get("market_slug") or t.get("trade_id") or ""), str(t.get("side") or ""))
        prev = dedup_pending.get(k)
        if prev is None or str(t.get("snapshot_utc") or "") >= str(prev.get("snapshot_utc") or ""):
            dedup_pending[k] = t
    pending_plays = list(dedup_pending.values())
    try:
        from betting_analyst.pm_us_props import enforce_monotonic_prop_ladder

        pending_plays = enforce_monotonic_prop_ladder(pending_plays)
    except Exception:
        pass
    pending_plays.sort(key=lambda x: (0 if x.get("confidence_tier") != "CHECK INJURY" else 1, -float(x.get("fee_adj_ev_pct", 0.0))))

    # Load fresh WebSocket L2 books early so live API + WS BBO overlay applies BEFORE ranking
    try:
        from betting_analyst.pm_us_paper import recommend_execution_style
        from betting_analyst.pm_us_ws_recorder import load_fresh_ws_books

        ws_live_books, _ = load_fresh_ws_books(max_age_seconds=300.0)
    except Exception:
        ws_live_books = {}
        recommend_execution_style = None

    live_pending = _overlay_live_bbo_on_pending_plays(pending_plays, ws_live_books=ws_live_books)

    raw_ranked = rank_best_value_bets(
        live_pending,
        balance_usd=sizing_balance,
        sizing_mode="units",
        unit_pct=2.0,
        min_ev_pct=0.5,
        include_quarantined=False,
        exclude_started=True,
        top_n=120,
    )
    # Keep at most 1 best line per (event_slug, market_type) on team games (no duplicate alt-totals/spreads)
    best_value_bets: list[dict[str, Any]] = []
    seen_game_mkt: set[tuple[str, str]] = set()
    for b in raw_ranked:
        sp = str(b.get("sport") or "").upper()
        if sp != "NFL_PROPS":
            gk = (str(b.get("event_slug") or b.get("matchup") or ""), str(b.get("market_type") or ""))
            if gk[0] and gk[1] and gk in seen_game_mkt:
                continue
            seen_game_mkt.add(gk)
        best_value_bets.append(b)
    for i, b in enumerate(best_value_bets, start=1):
        b["rank"] = i

    model_plays = rank_pure_model_plays(
        live_pending,
        min_taker_ev_pct=1.0,
        max_pm_gap_pct=12.0,
        exclude_injury_flagged=True,
        exclude_started=True,
        dedupe_per_game_market=True,
        top_n=80,
    )
    enrich_model_plays_with_cached_pinnacle(model_plays)
    enrich_model_plays_with_cached_pinnacle(best_value_bets)
    pure_slugs = {str(x.get("market_slug") or "") for x in model_plays}
    for b in best_value_bets:
        b["is_pure_model_ev"] = str(b.get("market_slug") or "") in pure_slugs
    book_edge_data = load_latest_book_edge(reports_dir=reports_dir, exclude_started=True)
    book_edge_plays: list[dict[str, Any]] = _overlay_live_bbo_on_book_edge(
        list(book_edge_data.get("plays") or []),
        ws_live_books=ws_live_books,
    )
    # Prioritize displayed Best Value & Model plays FIRST so every visible row gets <60s live BBO
    _register_live_watch_plays(best_value_bets + model_plays, book_edge_plays)
    book_edge_meta: dict[str, Any] = {
        "generated_utc": book_edge_data.get("generated_utc"),
        "total_plays": len(book_edge_plays),
        "by_sport": book_edge_data.get("by_sport") or {},
    }

    if account_snap and account_snap.get("connected"):
        pos_by_slug = {p["market_slug"]: p for p in account_snap.get("positions", [])}
        open_order_slugs = {o["market_slug"] for o in account_snap.get("open_orders", []) if o.get("market_slug")}
        for coll in (best_value_bets, model_plays, book_edge_plays):
            for b in coll:
                slug = b.get("market_slug")
                b["held_position"] = pos_by_slug.get(slug)
                b["has_open_order"] = slug in open_order_slugs

    if recommend_execution_style is not None:
        from betting_analyst.best_value import _hours_to_start

        for mode_kind, coll in (("combined", best_value_bets), ("model", model_plays), ("books", book_edge_plays)):
            for b in coll:
                slug = str(b.get("market_slug") or "")
                side_u = str(b.get("side") or "YES").upper()
                ask_px = float(b.get("price_paid") or 0.5)
                mkr_px = float(b.get("maker_bid_price") or ask_px)
                sp_c = float(b.get("spread_cents") or max(0.0, (ask_px - mkr_px) * 100.0))
                if mode_kind == "books":
                    fp = float(b.get("book_fair_prob") or b.get("combined_prob") or 0.5)
                else:
                    fp = float(b.get("raw_model_prob") or b.get("model_prob") or b.get("combined_prob") or 0.5)
                ws_bm = ws_live_books.get(slug) or {}
                obi_val = ws_bm.get("obi") if ws_bm.get("obi") is not None else b.get("book_obi")
                qa_ws = ws_bm.get("yes_top_bid_usd") if side_u == "YES" else ws_bm.get("no_top_bid_usd")
                qa_val = qa_ws if qa_ws is not None else b.get("queue_ahead_usd")
                top_ask_ws = ws_bm.get("yes_top_ask_usd") if side_u == "YES" else ws_bm.get("no_top_ask_usd")
                top_ask_val = top_ask_ws if top_ask_ws is not None else b.get("top_ask_usd")
                adv = recommend_execution_style(
                    fair_prob=fp,
                    ask_price=ask_px,
                    maker_price=mkr_px,
                    spread_cents=sp_c,
                    side=side_u,
                    obi=obi_val,
                    queue_ahead_usd=qa_val,
                    market_volume_usd=b.get("market_volume_usd"),
                    open_interest_usd=b.get("open_interest_usd"),
                    top3_book_depth_usd=b.get("top3_book_depth_usd"),
                    top_ask_usd=top_ask_val,
                    side_bid=b.get("side_bid"),
                    hours_to_start=_hours_to_start(b),
                )
                b.update(adv)

    quarantined_plays = [
        x
        for x in rank_best_value_bets(
            pending_plays,
            balance_usd=sizing_balance,
            sizing_mode="units",
            unit_pct=2.0,
            min_ev_pct=0.0,
            include_quarantined=True,
            exclude_started=True,
            top_n=120,
        )
        if x.get("signal") == "CHECK INJURY"
    ][:30]
    dedup_settled: dict[tuple[str, str], dict[str, Any]] = {}
    for t in settled_chrono:
        k = (str(t.get("market_slug") or t.get("trade_id") or ""), str(t.get("side") or ""))
        dedup_settled[k] = t
    from betting_analyst.best_value import compute_projection_vs_line

    def _enrich_settled(rec: dict[str, Any]) -> dict[str, Any]:
        row = dict(rec)
        pc = compute_projection_vs_line(row)
        row.update(pc)
        mt = str(row.get("market_type") or row.get("prop_type") or "").upper()
        sp = str(row.get("sport") or "").upper()
        row["bet_type"] = "PROPS" if (sp == "NFL_PROPS" or mt not in {"ML", "SPREAD", "TOTAL"}) else mt
        row["is_active_model"] = str(row.get("model_version") or "").strip() in active_model_set

        # Guard against legacy post-tipoff CLV captures (in-game quotes captured after start_time)
        start_dt = _parse_utc_iso(row.get("start_time"))
        close_dt = _parse_utc_iso(row.get("closing_captured_utc"))
        post_start_close = (start_dt is not None and close_dt is not None and close_dt > start_dt)
        if post_start_close:
            row["closing_side_price"] = None
            row["closing_mid_prob"] = None
            row["clv_cents"] = None
            row["maker_clv_cents"] = None
            row["clv_post_start_excluded"] = True
            return row

        # Canonical closing price on the picked side (None if closing BBO wasn't recorded)
        cb, ca = row.get("closing_yes_bid"), row.get("closing_yes_ask")
        c_side = None
        try:
            if str(row.get("side") or "YES").upper() == "YES":
                c_side = float(ca) if ca is not None else (float(cb) if cb is not None else None)
            else:
                c_side = round(1.0 - float(cb), 4) if cb is not None else (round(1.0 - float(ca), 4) if ca is not None else None)
        except Exception:
            c_side = None
        row["closing_side_price"] = round(c_side, 4) if c_side is not None else None
        return row

    all_settled_unique = [_enrich_settled(t) for t in reversed(list(dedup_settled.values()))]
    recent_settled = all_settled_unique[:150]
    clean_settled_unique = [t for t in all_settled_unique if t.get("confidence_tier") != "CHECK INJURY"]
    by_sport_clean = {
        sp: _summarize_bucket([t for t in clean_trades if str(t.get("sport", "UNK")).upper() == sp])
        for sp in sorted({str(t.get("sport", "UNK")).upper() for t in clean_trades})
    }
    by_market_clean = {
        mt: _summarize_bucket([t for t in clean_trades if str(t.get("market_type", "UNK")).upper() == mt])
        for mt in sorted({str(t.get("market_type", "UNK")).upper() for t in clean_trades})
    }
    by_model_clean = {
        mv: _summarize_bucket([t for t in clean_trades if str(t.get("model_version", "UNK")) == mv])
        for mv in sorted({str(t.get("model_version", "UNK")) for t in clean_trades})
    }

    market_maker_data = load_latest_mm_payload(
        mm_dir=MM_DIR,
        account_positions=(account_snap or {}).get("positions") if (account_snap and account_snap.get("connected")) else None,
    )

    try:
        from betting_analyst.model_arena import build_arena_dashboard_payload

        arena_payload = build_arena_dashboard_payload(ws_live_books=ws_live_books)
    except Exception:
        arena_payload = {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "oos_leaderboard": {"available": False, "by_sport": {}, "provider_summary": {}},
            "live_leaderboard": {"by_provider": {}, "by_provider_sport": {}, "by_provider_market": {}, "total_records": 0},
            "consensus_board": [],
            "consensus_by_slug": {},
        }

    _attach_original_forecasts(arena_payload.get("consensus_board") or [], best_value_bets, model_plays, dedup_pending)
    cons_by_slug = arena_payload.get("consensus_by_slug") or {}
    for coll in (best_value_bets, model_plays):
        for b in coll:
            slug = str(b.get("market_slug") or "")
            c_info = cons_by_slug.get(slug)
            if c_info and str(c_info.get("side") or "").upper() == str(b.get("side") or "").upper():
                b["arena_consensus"] = {
                    "consensus_tag": c_info.get("consensus_tag"),
                    "agree_count": c_info.get("agree_count"),
                    "total_llms": c_info.get("total_llms"),
                    "claude_prob": c_info.get("claude_prob"),
                    "openai_prob": c_info.get("openai_prob"),
                    "gemini_prob": c_info.get("gemini_prob"),
                    "ensemble_prob": c_info.get("ensemble_prob"),
                    "disagreement_pct": c_info.get("disagreement_pct"),
                }

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "account": account_snap,
        "trading_armed": is_live_trading_armed(include_account),
        "overall": overall,
        "clean_tiers": clean_summary,
        "quarantined": quarantine_summary,
        "learning": learning,
        "learning_clean": learning_clean,
        "by_sport": by_sport,
        "by_model": by_model,
        "by_market": by_market,
        "by_tier": by_tier,
        "by_sport_clean": by_sport_clean,
        "by_market_clean": by_market_clean,
        "by_model_clean": by_model_clean,
        "equity_curve": eq_curve,
        "recommendations": recommendations,
        "active_models": sorted(active_model_set),
        "model_configs": model_configs,
        "daemon_status": daemon_status,
        "best_value_bets": best_value_bets,
        "model_plays": model_plays,
        "book_edge_plays": book_edge_plays,
        "book_edge_meta": book_edge_meta,
        "live_quotes_meta": dict(_LIVE_POLLER_META),
        "market_maker": market_maker_data,
        "model_arena": arena_payload,
        "projections_count": _count_upcoming_slate_projections(),
        "quarantined_plays": quarantined_plays,
        "pending_plays": pending_plays[:60],
        "recent_settled": recent_settled,
        "graded_plays": clean_settled_unique,
        "all_graded_plays": all_settled_unique,
        "bot_spend": bot_spend,
        "bot_audit_tail": bot_audit_tail,
    }


PWA_ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1224"/>
      <stop offset="100%" stop-color="#15233d"/>
    </linearGradient>
    <linearGradient id="bar" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0%" stop-color="#2563eb"/>
      <stop offset="55%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#22c55e"/>
    </linearGradient>
  </defs>
  <rect width="512" height="512" rx="112" fill="url(#bg)"/>
  <rect x="24" y="24" width="464" height="464" rx="92" fill="none" stroke="#23314d" stroke-width="10"/>
  <rect x="114" y="294" width="60" height="106" rx="16" fill="#2563eb"/>
  <rect x="206" y="218" width="60" height="182" rx="16" fill="#38bdf8"/>
  <rect x="298" y="138" width="60" height="262" rx="16" fill="url(#bar)"/>
  <path d="M126 244 L236 168 L374 106" fill="none" stroke="#22c55e" stroke-width="20" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="378" cy="106" r="24" fill="#22c55e"/>
</svg>
"""

_PWA_PNG_CACHE: dict[int, bytes] = {}


def _render_pwa_png_icon(size: int) -> bytes:
    """Generate a crisp dark-navy + emerald Edge Model PNG icon using stdlib zlib/struct (zero extra deps)."""
    sz = int(size)
    if sz in _PWA_PNG_CACHE:
        return _PWA_PNG_CACHE[sz]
    import struct
    import zlib

    # Render three ascending edge bars + green pulse dot on dark navy rounded-card background
    rows = bytearray()
    cx_dot, cy_dot, r_dot = 0.74 * sz, 0.22 * sz, 0.065 * sz
    r_dot2 = r_dot * r_dot
    for y in range(sz):
        rows.append(0)  # PNG filter type 0
        ny = y / float(sz)
        for x in range(sz):
            nx = x / float(sz)
            # Subtle dark navy gradient background (#0b1224 -> #162440)
            r = int(11 + 11 * (nx + ny) * 0.5)
            g = int(18 + 18 * (nx + ny) * 0.5)
            b = int(36 + 28 * (nx + ny) * 0.5)
            # Border frame
            if 0.045 <= nx <= 0.955 and 0.045 <= ny <= 0.955 and (
                nx < 0.068 or nx > 0.932 or ny < 0.068 or ny > 0.932
            ):
                r, g, b = 35, 49, 77
            # Bar 1 (blue)
            if 0.21 <= nx <= 0.34 and 0.58 <= ny <= 0.80:
                r, g, b = 37, 99, 235
            # Bar 2 (sky)
            elif 0.41 <= nx <= 0.54 and 0.43 <= ny <= 0.80:
                r, g, b = 56, 189, 248
            # Bar 3 (emerald)
            elif 0.61 <= nx <= 0.74 and 0.28 <= ny <= 0.80:
                r, g, b = 34, 197, 94
            # Green live pulse dot top-right
            dx, dy = x - cx_dot, y - cy_dot
            if dx * dx + dy * dy <= r_dot2:
                r, g, b = 74, 222, 128
            rows.extend((r, g, b, 255))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", sz, sz, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    _PWA_PNG_CACHE[sz] = png
    return png


PWA_MANIFEST_JSON = json.dumps(
    {
        "name": "Edge Model • Polymarket US",
        "short_name": "Edge Model",
        "description": "Multi-sport quantitative edge scanner, live Polymarket US API trade desk, and model tracking.",
        "start_url": "/",
        "scope": "/",
        "display": "standalone",
        "orientation": "portrait-primary",
        "theme_color": "#090e1a",
        "background_color": "#090e1a",
        "icons": [
            {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
            {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
            {"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any"},
        ],
    }
)

_HIST_6YR_CACHE: dict[str, Any] = {"mtime": 0.0, "path": "", "data": None}


def load_historical_backtest_view(
    cache_dir: Path,
    *,
    sport: str = "ALL",
    year: str = "ALL",
    market: str = "ALL",
    q: str = "",
    limit: int = 150,
    offset: int = 0,
) -> dict[str, Any]:
    """Read-only filter & slice view over cached verified 2021-2026 historical backtest plays."""
    path = cache_dir / "historical_6yr_backtest.json"
    if not path.exists():
        return {"ok": False, "error": "Historical 6-year backtest cache not found.", "years": [], "matrix": [], "plays": [], "filtered_summary": {"n": 0, "w": 0, "l": 0, "p": 0, "units": 0.0, "roi": 0.0, "win_pct": 0.0}, "total_filtered": 0}
    st = path.stat()
    if _HIST_6YR_CACHE.get("data") is None or _HIST_6YR_CACHE.get("mtime") != st.st_mtime or _HIST_6YR_CACHE.get("path") != str(path):
        raw = json.loads(path.read_text(encoding="utf-8"))
        _HIST_6YR_CACHE.update({"mtime": st.st_mtime, "path": str(path), "data": raw})
    data = _HIST_6YR_CACHE["data"]

    sp_f = str(sport or "ALL").strip().upper()
    yr_f = str(year or "ALL").strip().upper()
    mk_f = str(market or "ALL").strip().upper()
    q_f = str(q or "").strip().lower()
    lim = max(1, min(500, int(limit or 150)))
    off = max(0, int(offset or 0))

    plays_all = data.get("plays") or []
    filtered: list[dict[str, Any]] = []
    w_n = l_n = p_n = 0
    units_sum = 0.0
    for r in plays_all:
        if sp_f != "ALL" and str(r.get("sport") or "").upper() != sp_f:
            continue
        if yr_f != "ALL" and str(r.get("year") or "") != yr_f:
            continue
        if mk_f != "ALL" and str(r.get("market") or "").upper() != mk_f:
            continue
        if q_f and q_f not in f"{r.get('matchup', '')} {r.get('selection', '')} {r.get('date', '')}".lower():
            continue
        filtered.append(r)
        res = str(r.get("result") or "").upper()
        if res == "WON":
            w_n += 1
        elif res == "LOST":
            l_n += 1
        elif res == "PUSH":
            p_n += 1
        units_sum += float(r.get("units_pnl") or 0.0)

    n_f = len(filtered)
    roi_f = round((units_sum / n_f) * 100.0, 2) if n_f > 0 else 0.0
    wp_f = round((100.0 * w_n / (w_n + l_n)), 1) if (w_n + l_n) > 0 else 0.0
    return {
        "ok": True,
        "generated_utc": data.get("generated_utc"),
        "benchmark": data.get("benchmark"),
        "years": data.get("years") or [2021, 2022, 2023, 2024, 2025, 2026],
        "summary": data.get("summary") or {},
        "matrix": data.get("matrix") or [],
        "filtered_summary": {
            "n": n_f,
            "w": w_n,
            "l": l_n,
            "p": p_n,
            "units": round(units_sum, 2),
            "roi": roi_f,
            "win_pct": wp_f,
        },
        "total_filtered": n_f,
        "offset": off,
        "limit": lim,
        "plays": filtered[off : off + lim],
    }


PWA_SERVICE_WORKER_JS = """const CACHE = 'edge-pwa-v36';
const STATIC = ['/manifest.webmanifest', '/icon.svg', '/icon-192.png', '/icon-512.png', '/apple-touch-icon.png'];
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(STATIC)).catch(() => {}));
  self.skipWaiting();
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.pathname.startsWith('/api/')) return;
  if (STATIC.includes(url.pathname)) {
    e.respondWith(caches.match(e.request).then((hit) => hit || fetch(e.request)));
    return;
  }
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
"""


from betting_analyst.dashboard_ui import DASHBOARD_HTML  # noqa: E402


def make_handler(
    ledger_dir: Path = LEDGER_DIR,
    reports_dir: Path = REPORTS_DIR,
    bot_state_dir: Path = BOT_STATE_DIR,
    configs_dir: Path = CONFIGS_DIR,
    *,
    include_account: bool = False,
    client_factory: Callable[[], Any] | None = None,
    combo_pace_seconds: float = 1.15,
    combo_poll_seconds: float = 3.2,
    combo_stale_after_seconds: float = 10.0,
    combo_max_slippage_pct: float = 0.15,
) -> type[BaseHTTPRequestHandler]:
    preview_lock = threading.Lock()
    preview_store: dict[str, dict[str, Any]] = {}
    combo_store: dict[str, dict[str, Any]] = {}
    combo_id_cache: dict[tuple[tuple[str, str], ...], str] = {}
    refresh_lock = threading.Lock()
    refresh_state: dict[str, Any] = {"running": False, "last_started_ts": 0.0, "last_finished_utc": None, "last_error": None}
    book_scan_state: dict[str, Any] = {"running": False, "last_started_ts": 0.0, "last_finished_utc": None, "last_error": None}
    mm_scan_state: dict[str, Any] = {"running": False, "last_started_ts": 0.0, "last_finished_utc": None, "last_error": None}
    arena_scan_state: dict[str, Any] = {"running": False, "last_started_ts": 0.0, "last_finished_utc": None, "last_error": None}
    PREVIEW_TTL_SECONDS = 120.0
    COMBO_TTL_SECONDS = 90.0
    REFRESH_COOLDOWN_SECONDS = 60.0
    BOOK_SCAN_COOLDOWN_SECONDS = 25.0
    MM_SCAN_COOLDOWN_SECONDS = 45.0
    ARENA_SCAN_COOLDOWN_SECONDS = 60.0

    def _run_readonly_snapshot_bg() -> None:
        import subprocess
        import sys

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "betting_analyst.daemon_24x7", "--once", "--job", "snapshot"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=240,
            )
            err = None if proc.returncode == 0 else (proc.stderr.strip()[-300:] or f"exit {proc.returncode}")
        except Exception as exc:
            err = str(exc)
        with refresh_lock:
            refresh_state["running"] = False
            refresh_state["last_finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            refresh_state["last_error"] = err

    def _run_book_edge_scan_bg() -> None:
        err: str | None = None
        try:
            scan_book_edge_all(save_path=reports_dir / "book_edge_latest.json", force_refresh_odds=True)
        except Exception as exc:
            err = str(exc)
        with refresh_lock:
            book_scan_state["running"] = False
            book_scan_state["last_finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            book_scan_state["last_error"] = err

    def _run_mm_scan_bg() -> None:
        err: str | None = None
        try:
            acct_pos = None
            if include_account:
                try:
                    snap = fetch_local_account_readonly()
                    if snap.get("connected"):
                        acct_pos = snap.get("positions")
                except Exception:
                    acct_pos = None
            run_mm_scan(
                account_positions=acct_pos,
                max_book_checks=24,
                book_pause_s=0.30,
                ledger_dir=ledger_dir,
                reports_dir=reports_dir,
                mm_dir=MM_DIR,
                update_shadow=True,
                save=True,
            )
        except Exception as exc:
            err = str(exc)
        with refresh_lock:
            mm_scan_state["running"] = False
            mm_scan_state["last_finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            mm_scan_state["last_error"] = err

    def _run_arena_scan_bg() -> None:
        err: str | None = None
        try:
            from betting_analyst.model_arena import run_arena_snapshot

            run_arena_snapshot(
                ledger_path=ledger_dir / "model_arena_ledger.jsonl",
                report_path=reports_dir / "model_arena_latest.json",
            )
        except Exception as exc:
            err = str(exc)
        with refresh_lock:
            arena_scan_state["running"] = False
            arena_scan_state["last_finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            arena_scan_state["last_error"] = err

    def _get_client() -> Any:
        if client_factory is not None:
            return client_factory()
        from betting_analyst.pm_us_trade import build_authenticated_client

        return build_authenticated_client()

    def _prune_previews(now_ts: float) -> None:
        expired = [k for k, v in preview_store.items() if (now_ts - float(v.get("created_ts", 0.0))) > PREVIEW_TTL_SECONDS]
        for k in expired:
            preview_store.pop(k, None)
        expired_c = [k for k, v in combo_store.items() if (now_ts - float(v.get("created_ts", 0.0))) > COMBO_TTL_SECONDS]
        for k in expired_c:
            combo_store.pop(k, None)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0 or length > 262_144:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/manifest.webmanifest":
                body = PWA_MANIFEST_JSON.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/manifest+json; charset=utf-8")
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/sw.js":
                body = PWA_SERVICE_WORKER_JS.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Service-Worker-Allowed", "/")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/icon.svg":
                body = PWA_ICON_SVG.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path in {"/apple-touch-icon.png", "/icon-192.png", "/icon-512.png"}:
                sz = 180 if "apple" in parsed.path else (512 if "512" in parsed.path else 192)
                body = _render_pwa_png_icon(sz)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/overview":
                payload = build_dashboard_payload(
                    ledger_dir,
                    reports_dir,
                    bot_state_dir,
                    configs_dir,
                    include_account=include_account,
                )
                self._send_json(200, payload)
            elif parsed.path == "/api/codex-nba/book":
                slug = parse_qs(parsed.query).get("slug", [""])[0]
                try:
                    quote = _codex_prop_book(slug)
                except (ValueError, KeyError, IndexError, TypeError, OSError):
                    self._send_json(503, {"ok": False})
                else:
                    self._send_json(200, quote)
            elif parsed.path == "/api/codex-nba":
                try:
                    snapshot = json.loads(Path("/var/lib/edge-codex-nba/latest.json").read_text())
                except (OSError, ValueError):
                    self._send_json(503, {"ok": False})
                else:
                    self._send_json(200, snapshot)
            elif parsed.path == "/api/codex-nfl":
                try:
                    path = Path(__file__).resolve().parents[2] / "deploy/codex_nfl/summary.json"
                    rows = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    self._send_json(503, {"ok": False})
                else:
                    try:
                        forward = json.loads(Path("/var/lib/edge-nfl-books/report.json").read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        forward = None
                    self._send_json(200, {"rows": rows, "forward": forward})
            elif parsed.path == "/api/codex-history":
                try:
                    path = Path(__file__).resolve().parents[2] / "deploy/codex_game_lines/scores.json"
                    rows = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    self._send_json(503, {"ok": False})
                else:
                    self._send_json(200, rows)
            elif parsed.path == "/api/comparison":
                try:
                    qs = parse_qs(parsed.query)
                    agent_view = (qs.get("agent") or ["antigravity"])[0].strip().lower()
                    if agent_view not in ("antigravity", "claude", "codex", "combined"):
                        agent_view = "antigravity"
                    from betting_analyst.agent_views import build_four_agent_games_board
                    cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
                    snapshot = _cached_integrity_payload(
                        f"winning_games_board_{agent_view}",
                        15.0,
                        lambda av=agent_view: build_four_agent_games_board(
                            agent=av,
                            comparison_path=Path("/var/lib/edge-comparison/latest.json"),
                            cache_dir=cache_dir,
                        ),
                    )
                except Exception:
                    self._send_json(503, {"ok": False})
                else:
                    self._send_json(200, snapshot)
            elif parsed.path == "/api/claude-v1":
                board = reports_dir / "claude_v1_board.json"
                try:
                    payload = json.loads(board.read_text(encoding="utf-8"))
                    try:
                        payload = _overlay_live_bbo_on_claude_board(payload)
                    except Exception:
                        pass
                    self._send_json(200, payload)
                except (OSError, ValueError):
                    self._send_json(404, {"ok": False, "error": "claude_v1 board not built yet"})
            elif parsed.path == "/api/model-registry":
                try:
                    qs = parse_qs(parsed.query)
                    force = (qs.get("refresh") or ["0"])[0] in ("1", "true", "yes")
                    from betting_analyst.model_registry_v2 import load_enriched_model_registry
                    payload = _cached_integrity_payload("model_registry", 30.0, load_enriched_model_registry, force=force)
                    self._send_json(200, payload)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/official-plays":
                try:
                    qs = parse_qs(parsed.query)
                    force = (qs.get("refresh") or ["0"])[0] in ("1", "true", "yes")
                    from betting_analyst.official_plays_engine import build_official_plays_payload
                    payload = _cached_integrity_payload("official_plays", 30.0, build_official_plays_payload, force=force)
                    self._send_json(200, payload)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/paper-tracking":
                try:
                    qs = parse_qs(parsed.query)
                    agent_filter = (qs.get("agent") or ["all"])[0].strip().lower()
                    data_root = Path(__file__).resolve().parents[2] / "data"
                    pt_dir = data_root / "paper_tracking"
                    sb_file = pt_dir / "scoreboard_latest.json"
                    if sb_file.exists():
                        payload = json.loads(sb_file.read_text(encoding="utf-8"))
                    else:
                        from betting_analyst.paper_tracking import compute_paper_scoreboard
                        payload = compute_paper_scoreboard(
                            paper_dir=pt_dir,
                            prod_data_dir=data_root,
                            winning_models_only=False,
                        )
                    if isinstance(payload, dict):
                        payload = dict(payload)
                        qs_pt = parse_qs(parsed.query)
                        pt_offset = max(0, int((qs_pt.get("offset") or ["0"])[0] or 0))
                        pt_limit = max(1, min(2000, int((qs_pt.get("limit") or ["500"])[0] or 500)))
                        from betting_analyst.agent_views import (
                            build_six_category_records,
                            load_full_enriched_plays_with_status,
                        )
                        payload["six_categories"] = build_six_category_records(
                            paper_payload=payload,
                            data_root=data_root,
                            agent_filter=agent_filter,
                            offset=pt_offset,
                            limit=pt_limit,
                        )
                        payload["agent_filter"] = agent_filter
                        full_rows, ledger_status = load_full_enriched_plays_with_status(
                            data_root=data_root,
                            paper_payload=payload,
                        )
                        payload["ledger_accounting"] = payload["six_categories"].get("ledger_accounting") or ledger_status
                        payload["ledger_complete"] = bool(ledger_status.get("ledger_complete", False))
                        if agent_filter in ("antigravity", "claude", "codex"):
                            scoped_rows = [
                                r for r in full_rows
                                if str(r.get("provider") or r.get("agent") or "").lower() == agent_filter
                            ]
                            payload["recently_graded"] = [
                                r for r in (payload.get("recently_graded") or [])
                                if str(r.get("provider") or r.get("agent") or "").lower() == agent_filter
                            ]
                        elif agent_filter == "combined":
                            scoped_rows = []
                            payload["recently_graded"] = []
                        else:
                            scoped_rows = full_rows
                        scoped_rows.sort(
                            key=lambda r: str(r.get("scheduled_start_utc") or r.get("issue_utc") or ""),
                            reverse=True,
                        )
                        payload["plays_total_available"] = len(scoped_rows)
                        payload["plays_pagination"] = {"offset": pt_offset, "limit": pt_limit}
                        payload["plays"] = scoped_rows[pt_offset : pt_offset + pt_limit]
                        # Separate prospective comparison, never part of the order or primary grade feed.
                        try:
                            pair_file = Path("/var/lib/edge-kp-pair/dashboard.json")
                            payload["kenpom_pair"] = json.loads(pair_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            payload["kenpom_pair"] = None
                        if isinstance(payload.get("plays"), list):
                            try:
                                from betting_analyst.venue_shopping import enrich_paper_plays_with_venues
                                with _LIVE_BBO_LOCK:
                                    live_bbo_snap = dict(_LIVE_BBO_CACHE)
                                payload["plays"] = enrich_paper_plays_with_venues(
                                    payload["plays"],
                                    cache_dir=data_root / "cache",
                                    live_pm_quotes=live_bbo_snap,
                                    allow_live_fetch_on_miss=False,
                                )
                            except Exception:
                                pass
                    self._send_json(200, payload)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/paper-tracking.csv":
                try:
                    import csv as _csv
                    import io as _io
                    from betting_analyst.agent_views import load_full_enriched_plays_with_status
                    qs = parse_qs(parsed.query)
                    agent_filter = (qs.get("agent") or ["all"])[0].strip().lower()
                    data_root = Path(__file__).resolve().parents[2] / "data"
                    pt_dir = data_root / "paper_tracking"
                    sb_file = pt_dir / "scoreboard_latest.json"
                    sb_obj = json.loads(sb_file.read_text(encoding="utf-8")) if sb_file.exists() else {}
                    plays_rows, ledger_status = load_full_enriched_plays_with_status(
                        data_root=data_root,
                        paper_payload=sb_obj,
                    )
                    if (not ledger_status.get("ledger_complete")) and ("issued_plays.jsonl" in (ledger_status.get("missing_ledger_files") or [])):
                        self._send_json(
                            503,
                            {
                                "ok": False,
                                "error": "Immutable paper ledger file(s) missing; refusing to export incomplete all-time CSV as complete.",
                                "ledger_accounting": ledger_status,
                            },
                        )
                        return
                    if agent_filter in ("antigravity", "claude", "codex"):
                        plays_rows = [
                            r for r in plays_rows
                            if str(r.get("provider") or r.get("agent") or "").lower() == agent_filter
                        ]
                    elif agent_filter == "combined":
                        plays_rows = []
                    plays_rows.sort(
                        key=lambda r: str(r.get("scheduled_start_utc") or r.get("issue_utc") or ""),
                        reverse=True,
                    )
                    buf = _io.StringIO()
                    cols = [
                        "scheduled_start_utc", "issue_utc", "durable_write_utc", "quote_utc", "provider", "sport",
                        "model_version", "matchup", "market", "selection", "line",
                        "probability", "displayed_price", "fee", "edge", "clv_cents",
                        "current_status", "units_pnl", "pregame_valid", "qualification_status", "flags",
                    ]
                    w = _csv.DictWriter(buf, fieldnames=cols)
                    w.writeheader()
                    for r in plays_rows:
                        w.writerow({
                            "scheduled_start_utc": r.get("scheduled_start_utc") or "",
                            "issue_utc": r.get("issue_utc") or "",
                            "durable_write_utc": r.get("durable_write_utc") or r.get("first_persisted_utc") or "",
                            "quote_utc": r.get("quote_utc") or "",
                            "provider": r.get("provider") or r.get("agent") or "",
                            "sport": r.get("sport") or "",
                            "model_version": r.get("model_version") or "",
                            "matchup": r.get("matchup") or "",
                            "market": r.get("market") or "",
                            "selection": r.get("selection") or "",
                            "line": r.get("line") if r.get("line") is not None else "",
                            "probability": r.get("probability") if r.get("probability") is not None else "",
                            "displayed_price": r.get("displayed_price") if r.get("displayed_price") is not None else "",
                            "fee": r.get("fee") if r.get("fee") is not None else "",
                            "edge": r.get("edge") if r.get("edge") is not None else "",
                            "clv_cents": r.get("clv_cents") if r.get("clv_cents") is not None else "",
                            "current_status": r.get("current_status") or "OPEN",
                            "units_pnl": r.get("units_pnl") if r.get("units_pnl") is not None else "",
                            "pregame_valid": r.get("pregame_valid"),
                            "qualification_status": r.get("qualification_status") or "",
                            "flags": ";".join(r.get("flags") or []),
                        })
                    raw = buf.getvalue().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="live_forward_picks_{agent_filter}.csv"')
                    self.send_header("X-Ledger-Complete", "true" if ledger_status.get("ledger_complete") else "false")
                    self.send_header("X-Ledger-Status", str(ledger_status.get("completeness_status") or ""))
                    self.send_header("X-Ledger-Total-Rows", str(len(plays_rows)))
                    self.send_header("X-Ledger-Missing-Files", ",".join(ledger_status.get("missing_ledger_files") or []))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/historical-backtest":
                try:
                    qs = parse_qs(parsed.query)
                    cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
                    res = load_historical_backtest_view(
                        cache_dir,
                        sport=(qs.get("sport") or ["ALL"])[0],
                        year=(qs.get("year") or ["ALL"])[0],
                        market=(qs.get("market") or ["ALL"])[0],
                        q=(qs.get("q") or [""])[0],
                        limit=int((qs.get("limit") or ["150"])[0] or 150),
                        offset=int((qs.get("offset") or ["0"])[0] or 0),
                    )
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/historical-backtest.csv":
                try:
                    csv_path = Path(__file__).resolve().parents[2] / "data" / "cache" / "historical_6yr_backtest.csv"
                    if not csv_path.exists():
                        self._send_json(404, {"ok": False, "error": "Historical CSV not found."})
                        return
                    raw = csv_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="verified_6yr_2021_2026_backtest.csv"')
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/market/search":
                qs = parse_qs(parsed.query)
                q = (qs.get("q") or [""])[0]
                sp = (qs.get("sport") or ["ALL"])[0]
                try:
                    res = _search_live_pm_us_markets(q, sport_filter=sp, limit=24)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/arena/game":
                from betting_analyst.arena_game import lookup
                slug = (parse_qs(parsed.query).get("event") or [""])[0]
                try:
                    detail = lookup(slug)
                except ValueError:
                    self._send_json(400, {"error": "Invalid or closed game"})
                except Exception:
                    self._send_json(503, {"error": "Game data unavailable"})
                else:
                    self._send_json(200, detail)
            elif parsed.path == "/api/market/book":
                qs = parse_qs(parsed.query)
                slug = (qs.get("slug") or [""])[0].strip()
                try:
                    res = _fetch_live_pm_us_book(slug)
                    self._send_json(200 if res.get("ok") else 400, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/futures/compare":
                qs = parse_qs(parsed.query)
                team = (qs.get("team") or ["Chicago Bears"])[0].strip() or "Chicago Bears"
                try:
                    from decimal import Decimal

                    from betting_analyst.futures_compare import TEAM_PM_SLUGS, build_comparison
                    from betting_analyst.pm_us_trade import compute_gross_fee_usd

                    slugs = TEAM_PM_SLUGS.get(team.lower(), {})
                    if not slugs:
                        self._send_json(400, {"ok": False, "error": f"No Polymarket US futures slugs configured for '{team}'."})
                        return
                    pm_books = {sl: _fetch_live_pm_us_book(sl) for sl in slugs.values()}

                    def _fee(ask: float) -> float:
                        return float(compute_gross_fee_usd(100, Decimal(str(ask)))) / 100.0

                    self._send_json(200, build_comparison(team, pm_books, fee_per_contract=_fee))
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": type(exc).__name__ + ": " + str(exc)[:200]})
            elif parsed.path == "/api/market/reset_watch":
                qs = parse_qs(parsed.query)
                raw_slugs = (qs.get("slugs") or [""])[0]
                slugs = [s.strip() for s in raw_slugs.split(",") if s.strip()] if raw_slugs else None
                try:
                    res = _fetch_reset_watch_snapshot(slugs)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/refresh-venues":
                try:
                    from betting_analyst.venue_shopping import SPORT_TO_ODDS_API_KEY, fetch_live_venue_odds_cached
                    cache_dir = Path(__file__).resolve().parents[2] / "data" / "cache"
                    statuses: Dict[str, str] = {}
                    for sp in SPORT_TO_ODDS_API_KEY:
                        _, st = fetch_live_venue_odds_cached(sp, cache_dir, ttl_seconds=30)
                        statuses[sp] = st
                    _INTEGRITY_CACHE.pop("winning_games_board", None)
                    _INTEGRITY_CACHE.pop("paper_tracking", None)
                    ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    with _LIVE_BBO_LOCK:
                        _LIVE_POLLER_META["last_venue_odds_utc"] = ts_now
                    self._send_json(200, {"ok": True, "refreshed_utc": ts_now, "sports": statuses})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/refresh-status":
                with refresh_lock:
                    st = dict(refresh_state)
                self._send_json(200, {"ok": True, **st})
            elif parsed.path == "/api/book-edge/status":
                with refresh_lock:
                    st = dict(book_scan_state)
                self._send_json(200, {"ok": True, **st})
            elif parsed.path == "/api/mm/status":
                with refresh_lock:
                    st = dict(mm_scan_state)
                self._send_json(200, {"ok": True, **st})
            elif parsed.path == "/api/arena/motion":
                try:
                    file = Path(__file__).resolve().parents[2] / "deploy/market_motion/results.json"
                    self._send_json(200, json.loads(file.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    self._send_json(503, {"ok": False})
            elif parsed.path == "/api/arena/bands":
                try:
                    folder = Path(__file__).resolve().parents[2] / "deploy/arena_bands"
                    history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    self._send_json(503, {"ok": False})
                else:
                    try:
                        forward = json.loads(Path("/var/lib/edge-arena-books/summary.json").read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        forward = None
                    self._send_json(200, {"history": history, "forward": forward})
            elif parsed.path == "/api/arena/replay":
                try:
                    path = Path(__file__).resolve().parents[2] / "deploy/arena_replay/summary.json"
                    self._send_json(200, json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    self._send_json(503, {"ok": False})
            elif parsed.path == "/api/arena/status":
                with refresh_lock:
                    st = dict(arena_scan_state)
                self._send_json(200, {"ok": True, **st})
            elif parsed.path == "/api/projections":
                try:
                    from betting_analyst.pm_us_ws_recorder import load_fresh_ws_books
                    from betting_analyst.projections_explorer import build_full_game_projections

                    ws_books, _ = load_fresh_ws_books(max_age_seconds=600.0)
                    res = build_full_game_projections(
                        arena_ledger_path=ledger_dir / "model_arena_ledger.jsonl",
                        ws_live_books=ws_books,
                    )
                    self._send_json(200, {"ok": True, **res})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/projections/line":
                qs = parse_qs(parsed.query)
                ev_slug = (qs.get("event_slug") or [""])[0].strip()
                mtype = (qs.get("market_type") or ["SPREAD"])[0].strip().upper()
                raw_ln = (qs.get("line") or [""])[0].strip()
                try:
                    ln_val = float(raw_ln)
                    from betting_analyst.projections_explorer import (
                        build_full_game_projections,
                        price_custom_game_line,
                    )

                    proj_all = build_full_game_projections(
                        arena_ledger_path=ledger_dir / "model_arena_ledger.jsonl",
                        include_sharp_cache=False,
                    )
                    game = next((g for g in (proj_all.get("games") or []) if g.get("event_slug") == ev_slug), None)
                    if not game:
                        self._send_json(404, {"ok": False, "error": f"Game not found in projections: {ev_slug}"})
                    else:
                        priced = price_custom_game_line(
                            sport=game["sport"],
                            exp_away=float(game["exp_away"]),
                            exp_home=float(game["exp_home"]),
                            market_type=mtype,
                            line=ln_val,
                            margin_std=game.get("margin_std"),
                            total_std=game.get("total_std"),
                        )
                        self._send_json(200, {"ok": True, "event_slug": ev_slug, **priced})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/projections/nfl-props":
                qs = parse_qs(parsed.query)
                ev_slug = (qs.get("event_slug") or [""])[0].strip() or None
                player_q = (qs.get("player") or [""])[0].strip() or None
                ptype_q = (qs.get("prop_type") or [""])[0].strip().upper() or None
                raw_ln = (qs.get("line") or [""])[0].strip()
                ln_val = float(raw_ln) if raw_ln else None
                try:
                    from betting_analyst.projections_explorer import (
                        build_full_game_projections,
                        build_nfl_player_prop_projections,
                    )

                    proj_all = build_full_game_projections(
                        arena_ledger_path=ledger_dir / "model_arena_ledger.jsonl",
                        include_sharp_cache=False,
                    )
                    res = build_nfl_player_prop_projections(
                        games=proj_all.get("games") or [],
                        event_slug=ev_slug,
                        player_query=player_q,
                        custom_prop_type=ptype_q,
                        custom_line=ln_val,
                    )
                    self._send_json(200, {"ok": True, **res})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/gameday-props":
                qs = parse_qs(parsed.query)
                ev_slug = (qs.get("event_slug") or [""])[0].strip() or None
                force_flag = (qs.get("force") or ["0"])[0].strip() in {"1", "true", "yes"}
                try:
                    from betting_analyst.gameday_props import build_gameday_nfl_hub

                    res = build_gameday_nfl_hub(
                        event_slug=ev_slug,
                        cache_ttl_s=0.0 if force_flag else 15.0,
                    )
                    self._send_json(200, {"ok": True, **res})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/refresh-scan":
                now_ts = time.time()
                with refresh_lock:
                    if refresh_state["running"]:
                        self._send_json(200, {"ok": True, "status": "running"})
                        return
                    elapsed = now_ts - float(refresh_state.get("last_started_ts") or 0.0)
                    if elapsed < REFRESH_COOLDOWN_SECONDS:
                        rem = max(1, int(REFRESH_COOLDOWN_SECONDS - elapsed))
                        self._send_json(429, {"ok": False, "error": f"Refresh cooldown active ({rem}s).", "cooldown_sec": rem})
                        return
                    refresh_state["running"] = True
                    refresh_state["last_started_ts"] = now_ts
                    refresh_state["last_error"] = None
                threading.Thread(target=_run_readonly_snapshot_bg, daemon=True).start()
                self._send_json(200, {"ok": True, "status": "started"})
                return

            if parsed.path == "/api/book-edge/scan":
                now_ts = time.time()
                with refresh_lock:
                    if book_scan_state["running"]:
                        self._send_json(200, {"ok": True, "status": "running"})
                        return
                    elapsed = now_ts - float(book_scan_state.get("last_started_ts") or 0.0)
                    if elapsed < BOOK_SCAN_COOLDOWN_SECONDS:
                        rem = max(1, int(BOOK_SCAN_COOLDOWN_SECONDS - elapsed))
                        self._send_json(429, {"ok": False, "error": f"Book scan cooldown active ({rem}s).", "cooldown_sec": rem})
                        return
                    book_scan_state["running"] = True
                    book_scan_state["last_started_ts"] = now_ts
                    book_scan_state["last_error"] = None
                threading.Thread(target=_run_book_edge_scan_bg, daemon=True).start()
                self._send_json(200, {"ok": True, "status": "started"})
                return

            if parsed.path == "/api/mm/scan":
                now_ts = time.time()
                with refresh_lock:
                    if mm_scan_state["running"]:
                        self._send_json(200, {"ok": True, "status": "running"})
                        return
                    elapsed = now_ts - float(mm_scan_state.get("last_started_ts") or 0.0)
                    if elapsed < MM_SCAN_COOLDOWN_SECONDS:
                        rem = max(1, int(MM_SCAN_COOLDOWN_SECONDS - elapsed))
                        self._send_json(429, {"ok": False, "error": f"Market Maker scan cooldown active ({rem}s).", "cooldown_sec": rem})
                        return
                    mm_scan_state["running"] = True
                    mm_scan_state["last_started_ts"] = now_ts
                    mm_scan_state["last_error"] = None
                threading.Thread(target=_run_mm_scan_bg, daemon=True).start()
                self._send_json(200, {"ok": True, "status": "started"})
                return

            if parsed.path == "/api/arena/scan":
                now_ts = time.time()
                with refresh_lock:
                    if arena_scan_state["running"]:
                        self._send_json(200, {"ok": True, "status": "running"})
                        return
                    elapsed = now_ts - float(arena_scan_state.get("last_started_ts") or 0.0)
                    if elapsed < ARENA_SCAN_COOLDOWN_SECONDS:
                        rem = max(1, int(ARENA_SCAN_COOLDOWN_SECONDS - elapsed))
                        self._send_json(429, {"ok": False, "error": f"Arena scan cooldown active ({rem}s).", "cooldown_sec": rem})
                        return
                    arena_scan_state["running"] = True
                    arena_scan_state["last_started_ts"] = now_ts
                    arena_scan_state["last_error"] = None
                threading.Thread(target=_run_arena_scan_bg, daemon=True).start()
                self._send_json(200, {"ok": True, "status": "started"})
                return

            if not include_account:
                self._send_json(403, {"ok": False, "error": "Order preview/submit endpoints require --with-account mode."})
                return

            try:
                req = self._read_json_body()
            except Exception:
                self._send_json(400, {"ok": False, "error": "Invalid JSON request body."})
                return

            from betting_analyst.pm_us_trade import (
                accept_combo_rfq_quote_gateway,
                cancel_single_order_gateway,
                execute_single_order_gateway,
                prepare_and_preview_custom_orders,
                prepare_and_preview_order,
                prepare_and_preview_price_ladder,
                prepare_and_preview_slate_orders,
                read_account_snapshot,
                refresh_combo_rfq_quote_by_id,
                request_combo_rfq_quote,
                retrieve_order_status,
            )

            audit_path = ledger_dir / "pm_us_order_audit.jsonl"

            if parsed.path == "/api/order/preview":
                try:
                    slug = str(req.get("market_slug") or "").strip()
                    side = str(req.get("side") or "YES").strip().upper()
                    price_paid_str = str(req.get("price_paid") or "").strip()
                    qty_val = req.get("quantity")
                    style = str(req.get("order_style") or "maker").strip().lower()
                    post_only = style == "maker"
                    tif_code = "GTC" if post_only else "IOC"
                    if not slug or not price_paid_str or qty_val is None:
                        self._send_json(400, {"ok": False, "error": "market_slug, side, price_paid, and quantity are required."})
                        return
                    client = _get_client()
                    prev = prepare_and_preview_order(
                        client=client,
                        market_slug=slug,
                        side=side,
                        action="BUY",
                        price_paid_str=price_paid_str,
                        quantity=float(qty_val),
                        tif_code=tif_code,
                        post_only=post_only,
                        manual_indicator="MANUAL",
                        audit_path=audit_path,
                    )
                    prev["selection"] = str(req.get("selection") or slug)
                    prev["sport"] = str(req.get("sport") or "")
                    prev["matchup"] = str(req.get("matchup") or "")
                    token = uuid.uuid4().hex
                    now_ts = time.time()
                    with preview_lock:
                        _prune_previews(now_ts)
                        preview_store[token] = {"created_ts": now_ts, "orders": [prev]}
                    from betting_analyst.pm_us_paper import polymarket_us_net_api_taker_theta

                    _, reb_rate = polymarket_us_net_api_taker_theta()
                    gross_fee_f = float(prev.get("max_gross_fee") or 0.0)
                    est_net_fee = round(gross_fee_f * (1.0 - float(reb_rate)), 2)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "preview_token": token,
                            "expires_in_sec": int(PREVIEW_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            "order_style": style,
                            "buying_power": prev["buying_power"],
                            "total_max_cost_before_fees": prev["max_cost_before_fees"],
                            "total_max_gross_fee": gross_fee_f,
                            "api_rebate_pct": round(float(reb_rate) * 100.0, 1),
                            "est_net_fee_after_rebate": est_net_fee,
                            "total_max_cost": prev["max_total_cost"],
                            "orders": [prev],
                            "skipped": [],
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/preview-custom":
                try:
                    items_raw = req.get("items")
                    if not isinstance(items_raw, list) or not items_raw:
                        self._send_json(400, {"ok": False, "error": "items must be a non-empty list of bets."})
                        return
                    if len(items_raw) > 25:
                        self._send_json(400, {"ok": False, "error": "Maximum 25 custom orders per preview batch."})
                        return
                    style = str(req.get("order_style") or "maker").strip().lower()
                    sweep_ticks_req = int(req.get("sweep_ticks", 2)) if req.get("sweep_ticks") not in (None, "") else 2
                    client = _get_client()
                    batch = prepare_and_preview_custom_orders(
                        client=client,
                        items=items_raw,
                        order_style=style,
                        manual_indicator="MANUAL",
                        audit_path=audit_path,
                        sweep_ticks=sweep_ticks_req,
                    )
                    token = uuid.uuid4().hex if batch.get("orders") else None
                    if token:
                        now_ts = time.time()
                        with preview_lock:
                            _prune_previews(now_ts)
                            preview_store[token] = {"created_ts": now_ts, "orders": batch["orders"]}
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "preview_token": token,
                            "expires_in_sec": int(PREVIEW_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            **batch,
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/preview-ladder":
                try:
                    slug = str(req.get("market_slug") or "").strip()
                    side = str(req.get("side") or "YES").strip().upper()
                    budget_usd = float(req.get("budget_usd") or 0.0)
                    rungs = int(req.get("rungs") or 4)
                    step_ticks = int(req.get("step_ticks") or 1)
                    weight_curve = str(req.get("weight_curve") or "front").strip().lower()
                    if not slug or budget_usd < 2.0:
                        self._send_json(400, {"ok": False, "error": "market_slug and budget_usd >= $2.00 are required."})
                        return
                    client = _get_client()
                    ladder = prepare_and_preview_price_ladder(
                        client=client,
                        market_slug=slug,
                        side=side,
                        budget_usd=budget_usd,
                        rungs=rungs,
                        step_ticks=step_ticks,
                        weight_curve=weight_curve,
                        selection=str(req.get("selection") or slug),
                        sport=str(req.get("sport") or ""),
                        matchup=str(req.get("matchup") or ""),
                        manual_indicator="MANUAL",
                        audit_path=audit_path,
                    )
                    token = uuid.uuid4().hex if ladder.get("orders") else None
                    if token:
                        now_ts = time.time()
                        with preview_lock:
                            _prune_previews(now_ts)
                            preview_store[token] = {"created_ts": now_ts, "orders": ladder["orders"]}
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "preview_token": token,
                            "expires_in_sec": int(PREVIEW_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            **ladder,
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/combo/quote":
                try:
                    tickets_raw = req.get("tickets")
                    if tickets_raw is None and isinstance(req.get("legs"), list):
                        tickets_raw = [
                            {
                                "label": str(req.get("label") or f"{len(req['legs'])}-Leg Parlay"),
                                "legs": req["legs"],
                                "stake_usd": req.get("stake_usd"),
                            }
                        ]
                    if not isinstance(tickets_raw, list) or not tickets_raw:
                        self._send_json(400, {"ok": False, "error": "Provide tickets (or legs + stake_usd) to request Polymarket US Combo RFQ quotes."})
                        return
                    if len(tickets_raw) > 20:
                        self._send_json(400, {"ok": False, "error": "Maximum 20 combo/round-robin tickets per RFQ batch (1 req/sec Polymarket US combo rate limit)."})
                        return

                    client = _get_client()
                    acct = read_account_snapshot(client)
                    buying_power = float(acct.get("buying_power", 0.0) or 0.0)
                    total_req_stake = sum(float(t.get("stake_usd") or 0.0) for t in tickets_raw)
                    if total_req_stake <= 0:
                        self._send_json(400, {"ok": False, "error": "Total combo stake must be > $0."})
                        return
                    if total_req_stake > buying_power + 1e-6:
                        self._send_json(
                            400,
                            {
                                "ok": False,
                                "error": f"Total combo stake (${total_req_stake:.2f}) exceeds available buying power (${buying_power:.2f}).",
                            },
                        )
                        return

                    eff_poll_s = min(float(combo_poll_seconds), 1.6) if len(tickets_raw) > 5 else float(combo_poll_seconds)
                    quoted: list[dict[str, Any]] = []
                    unquoted: list[dict[str, Any]] = []
                    for idx, t in enumerate(tickets_raw):
                        lbl = str(t.get("label") or f"Combo #{idx + 1}")
                        legs = t.get("legs") or []
                        stk = round(float(t.get("stake_usd") or 0.0), 2)
                        if idx > 0 and combo_pace_seconds > 0:
                            time.sleep(combo_pace_seconds)
                        try:
                            try:
                                q = request_combo_rfq_quote(
                                    client=client,
                                    legs=legs,
                                    stake_usd=stk,
                                    poll_seconds=eff_poll_s,
                                    pace_seconds=combo_pace_seconds,
                                    audit_path=audit_path,
                                    combo_id_cache=combo_id_cache,
                                )
                            except Exception as first_exc:
                                low_err = str(first_exc).lower()
                                if ("429" in low_err or "rate limit" in low_err or "1015" in low_err) and combo_pace_seconds > 0:
                                    time.sleep(2.5)
                                    q = request_combo_rfq_quote(
                                        client=client,
                                        legs=legs,
                                        stake_usd=stk,
                                        poll_seconds=eff_poll_s,
                                        pace_seconds=combo_pace_seconds,
                                        audit_path=audit_path,
                                        combo_id_cache=combo_id_cache,
                                    )
                                else:
                                    raise
                            q["label"] = lbl
                            if q.get("quoted"):
                                quoted.append(q)
                            else:
                                unquoted.append(q)
                        except Exception as exc:
                            unquoted.append(
                                {
                                    "label": lbl,
                                    "quoted": False,
                                    "stake_usd": stk,
                                    "legs": legs,
                                    "reason": str(exc),
                                }
                            )

                    token = uuid.uuid4().hex if quoted else None
                    if token:
                        now_ts = time.time()
                        with preview_lock:
                            _prune_previews(now_ts)
                            combo_store[token] = {"created_ts": now_ts, "quoted": quoted}

                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "combo_token": token,
                            "expires_in_sec": int(COMBO_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            "buying_power": buying_power,
                            "total_stake_usd": round(sum(float(q.get("stake_usd") or 0.0) for q in quoted), 2),
                            "total_est_payout_usd": round(sum(float(q.get("payout_usd") or 0.0) for q in quoted), 2),
                            "quoted": quoted,
                            "unquoted": unquoted,
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/combo/accept":
                token = str(req.get("combo_token") or "").strip()
                confirm_live = bool(req.get("confirm_live", False))
                if not token:
                    self._send_json(400, {"ok": False, "error": "combo_token is required. Request a live Combo RFQ quote first."})
                    return
                now_ts = time.time()
                with preview_lock:
                    _prune_previews(now_ts)
                    batch = combo_store.pop(token, None)
                if not batch:
                    self._send_json(409, {"ok": False, "error": f"Combo quote expired (>{int(COMBO_TTL_SECONDS)}s) or already submitted. Request a fresh live quote."})
                    return

                try:
                    client = _get_client()
                    live_armed = is_live_trading_armed(include_account) and confirm_live
                    quoted_list = list(batch.get("quoted") or [])
                    results: list[dict[str, Any]] = []
                    refreshed_count = 0
                    last_rfq_ts = 0.0
                    eff_refresh_poll = min(float(combo_poll_seconds), 2.8)

                    for idx, q in enumerate(quoted_list):
                        lbl = q.get("label") or q.get("combo_id")
                        cid = str(q.get("combo_id") or "").strip()
                        stk = float(q.get("stake_usd") or 0.0)
                        use_rfq_id = str(q.get("rfq_id") or "")
                        use_quote_id = str(q.get("quote_id") or "")
                        use_px_str = q.get("buy_price_str")
                        use_contracts = q.get("contracts")
                        use_payout = q.get("payout_usd")
                        refreshed = False

                        # Polymarket US RFQ quotes expire in ~15-25s.
                        # Before accepting a live quote older than `combo_stale_after_seconds`,
                        # pull a 1-second-fresh quote for the already-resolved `combo_id`
                        # and enforce a strict bounded slippage cap before accepting.
                        q_ts = float(q.get("quoted_ts") or batch.get("created_ts") or 0.0)
                        quote_age = time.time() - q_ts if q_ts > 0 else 999.0
                        if live_armed and cid and quote_age > float(combo_stale_after_seconds):
                            if combo_pace_seconds > 0 and last_rfq_ts > 0:
                                wait_rfq = float(combo_pace_seconds) - (time.time() - last_rfq_ts)
                                if wait_rfq > 0:
                                    time.sleep(wait_rfq)
                            try:
                                try:
                                    fresh = refresh_combo_rfq_quote_by_id(
                                        client=client,
                                        combo_id=cid,
                                        stake_usd=stk,
                                        poll_seconds=eff_refresh_poll,
                                        legs=q.get("legs"),
                                        audit_path=audit_path,
                                    )
                                except Exception as rfq_exc:
                                    low_rfq_err = str(rfq_exc).lower()
                                    if ("429" in low_rfq_err or "rate limit" in low_rfq_err or "1015" in low_rfq_err) and combo_pace_seconds > 0:
                                        time.sleep(2.5)
                                        fresh = refresh_combo_rfq_quote_by_id(
                                            client=client,
                                            combo_id=cid,
                                            stake_usd=stk,
                                            poll_seconds=eff_refresh_poll,
                                            legs=q.get("legs"),
                                            audit_path=audit_path,
                                        )
                                    else:
                                        raise
                                last_rfq_ts = time.time()
                            except Exception as rfq_exc:
                                last_rfq_ts = time.time()
                                results.append(
                                    {
                                        "label": lbl,
                                        "combo_id": cid,
                                        "rfq_id": use_rfq_id,
                                        "quote_id": use_quote_id,
                                        "buy_price_str": use_px_str,
                                        "contracts": use_contracts,
                                        "stake_usd": stk,
                                        "payout_usd": use_payout,
                                        "refreshed": False,
                                        "mode": "QUOTE_REFRESH_FAILED",
                                        "submitted": False,
                                        "quote_status": None,
                                        "order_id": None,
                                        "reason": f"Could not refresh live quote: {rfq_exc}",
                                        "action_required": None,
                                    }
                                )
                                if idx < len(quoted_list) - 1 and combo_pace_seconds > 0:
                                    time.sleep(0.45)
                                continue

                            if not fresh.get("quoted"):
                                results.append(
                                    {
                                        "label": lbl,
                                        "combo_id": cid,
                                        "rfq_id": fresh.get("rfq_id"),
                                        "quote_id": None,
                                        "buy_price_str": use_px_str,
                                        "contracts": use_contracts,
                                        "stake_usd": stk,
                                        "payout_usd": use_payout,
                                        "refreshed": False,
                                        "mode": "NO_FRESH_QUOTE",
                                        "submitted": False,
                                        "quote_status": None,
                                        "order_id": None,
                                        "reason": fresh.get("reason") or "No fresh active Market-Maker quote available right now.",
                                        "action_required": None,
                                    }
                                )
                                if idx < len(quoted_list) - 1 and combo_pace_seconds > 0:
                                    time.sleep(0.45)
                                continue

                            orig_px = float(q.get("buy_price") or 0.0)
                            fresh_px = float(fresh.get("buy_price") or 0.0)
                            max_allowed_px = (
                                max(orig_px * (1.0 + float(combo_max_slippage_pct)), orig_px + 0.02)
                                if orig_px > 0
                                else 0.99
                            )
                            if fresh_px > max_allowed_px + 1e-9:
                                results.append(
                                    {
                                        "label": lbl,
                                        "combo_id": cid,
                                        "rfq_id": fresh.get("rfq_id"),
                                        "quote_id": fresh.get("quote_id"),
                                        "buy_price_str": fresh.get("buy_price_str"),
                                        "contracts": fresh.get("contracts"),
                                        "stake_usd": stk,
                                        "payout_usd": fresh.get("payout_usd"),
                                        "refreshed": True,
                                        "mode": "PRICE_MOVED",
                                        "submitted": False,
                                        "quote_status": None,
                                        "order_id": None,
                                        "reason": f"Live quote moved ${orig_px:.4f} -> ${fresh_px:.4f} (above +{int(round(float(combo_max_slippage_pct) * 100))}% protection cap; skipped).",
                                        "action_required": None,
                                    }
                                )
                                if idx < len(quoted_list) - 1 and combo_pace_seconds > 0:
                                    time.sleep(0.45)
                                continue

                            use_rfq_id = str(fresh.get("rfq_id") or "")
                            use_quote_id = str(fresh.get("quote_id") or "")
                            use_px_str = fresh.get("buy_price_str")
                            use_contracts = fresh.get("contracts")
                            use_payout = fresh.get("payout_usd")
                            refreshed = True
                            refreshed_count += 1

                        res = accept_combo_rfq_quote_gateway(
                            client=client,
                            rfq_id=use_rfq_id,
                            quote_id=use_quote_id,
                            combo_id=cid,
                            stake_usd=stk,
                            confirm_live=confirm_live,
                            audit_path=audit_path,
                        )
                        results.append(
                            {
                                "label": lbl,
                                "combo_id": cid,
                                "rfq_id": use_rfq_id,
                                "quote_id": use_quote_id,
                                "buy_price_str": use_px_str,
                                "contracts": use_contracts,
                                "stake_usd": stk,
                                "payout_usd": use_payout,
                                "refreshed": refreshed,
                                "mode": res.get("mode"),
                                "submitted": bool(res.get("submitted", False)),
                                "quote_status": res.get("quote_status"),
                                "order_id": res.get("order_id"),
                                "reason": res.get("reason") or res.get("error"),
                                "action_required": res.get("action_required"),
                            }
                        )
                        # Always pace between accepts (success OR error) to avoid HTTP 429 bursts
                        if idx < len(quoted_list) - 1 and combo_pace_seconds > 0:
                            err_txt = str(res.get("error") or res.get("reason") or "").lower()
                            time.sleep(2.0 if ("429" in err_txt or "rate limit" in err_txt or "1015" in err_txt) else 0.45)

                    placed_rows = [r for r in results if r.get("submitted")]
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "trading_armed": is_live_trading_armed(include_account),
                            "placed_count": len(placed_rows),
                            "failed_count": len(results) - len(placed_rows),
                            "refreshed_count": refreshed_count,
                            "total_placed_stake": round(sum(float(r.get("stake_usd") or 0.0) for r in placed_rows), 2),
                            "total_placed_payout": round(sum(float(r.get("payout_usd") or 0.0) for r in placed_rows), 2),
                            "results": results,
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/preview-slate":
                try:
                    budget_raw = req.get("budget_usd")
                    budget_usd = float(budget_raw) if budget_raw not in (None, "") else None
                    style = str(req.get("order_style") or "maker").strip().lower()
                    sig_filter = str(req.get("signal_filter") or "ALL").strip().upper()
                    sport_filter = str(req.get("sport_filter") or "ALL").strip().upper()
                    date_filter = str(req.get("date_filter") or "ALL").strip()
                    min_maker_ev = float(req.get("min_maker_ev") or 0.0)
                    sizing_strategy = str(req.get("sizing_strategy") or "ev_weighted").strip().lower()
                    selected_slugs_raw = req.get("selected_slugs")
                    selected_slugs = [str(s).strip() for s in selected_slugs_raw if str(s).strip()] if isinstance(selected_slugs_raw, list) else []
                    max_single_pct = float(req.get("max_single_pct") or 25.0)
                    max_per_game_pct = float(req.get("max_per_game_pct") or 35.0)
                    top_n = int(req.get("top_n") or 8)
                    min_play_usd = float(req.get("min_play_usd") or 50.0)
                    skip_existing = bool(req.get("skip_existing", True))

                    overview = build_dashboard_payload(
                        ledger_dir,
                        reports_dir,
                        bot_state_dir,
                        configs_dir,
                        include_account=False,
                    )
                    plays = list(overview.get("best_value_bets") or [])
                    if selected_slugs:
                        # Exact user-selected Bet Slip plays (preserve user selection order)
                        by_slug = {str(p.get("market_slug") or ""): p for p in plays}
                        plays = [by_slug[sl] for sl in selected_slugs if sl in by_slug]
                    else:
                        if sig_filter == "GOLD":
                            plays = [p for p in plays if int(p.get("signal_rank") or 0) == 3]
                        elif sig_filter == "SHARP":
                            plays = [p for p in plays if int(p.get("signal_rank") or 0) >= 2]
                        elif sig_filter == "NFL_ALL":
                            plays = [p for p in plays if p.get("sport") in {"NFL", "NFL_PROPS"}]
                        if sport_filter != "ALL":
                            if sport_filter == "NFL":
                                plays = [p for p in plays if p.get("sport") in {"NFL", "NFL_PROPS"}]
                            elif sport_filter == "NFL_GAMES":
                                plays = [p for p in plays if p.get("sport") == "NFL"]
                            else:
                                plays = [p for p in plays if p.get("sport") == sport_filter]
                        if date_filter and date_filter != "ALL":
                            plays = [p for p in plays if str(p.get("event_date") or "").startswith(date_filter)]
                        if min_maker_ev > 0:
                            plays = [p for p in plays if float(p.get("maker_ev_pct") or 0.0) >= min_maker_ev]

                    client = _get_client()
                    slate = prepare_and_preview_slate_orders(
                        client=client,
                        plays=plays,
                        budget_usd=budget_usd,
                        order_style=style,
                        manual_indicator="MANUAL",
                        max_single_pct=max_single_pct,
                        max_per_game_pct=max_per_game_pct,
                        top_n=max(top_n, len(selected_slugs)) if selected_slugs else top_n,
                        min_play_usd=min_play_usd,
                        skip_existing=skip_existing,
                        sizing_strategy=sizing_strategy,
                        audit_path=audit_path,
                    )
                    token = uuid.uuid4().hex if slate.get("orders") else None
                    if token:
                        now_ts = time.time()
                        with preview_lock:
                            _prune_previews(now_ts)
                            preview_store[token] = {"created_ts": now_ts, "orders": slate["orders"]}
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "preview_token": token,
                            "expires_in_sec": int(PREVIEW_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            **slate,
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/submit":
                token = str(req.get("preview_token") or "").strip()
                confirm_live = bool(req.get("confirm_live", False))
                if not token:
                    self._send_json(400, {"ok": False, "error": "preview_token is required. Preview orders first."})
                    return
                now_ts = time.time()
                with preview_lock:
                    _prune_previews(now_ts)
                    batch = preview_store.pop(token, None)
                if not batch:
                    self._send_json(409, {"ok": False, "error": "Preview expired or already submitted. Run a fresh preview before submitting."})
                    return

                try:
                    client = _get_client()
                    results: list[dict[str, Any]] = []
                    for prev in batch.get("orders") or []:
                        sub = execute_single_order_gateway(
                            client=client,
                            preview_result=prev,
                            confirm_live=confirm_live,
                            audit_path=audit_path,
                        )
                        status_obj = None
                        if sub.get("submitted") and sub.get("order_id"):
                            try:
                                status_obj = retrieve_order_status(client, str(sub["order_id"]), audit_path=audit_path)
                            except Exception as st_exc:
                                status_obj = {"error": str(st_exc)}
                        results.append(
                            {
                                "market_slug": prev.get("market_slug"),
                                "selection": prev.get("selection") or prev.get("market_slug"),
                                "side": prev.get("side"),
                                "price_paid_str": prev.get("price_paid_str"),
                                "quantity": prev.get("quantity"),
                                "mode": sub.get("mode"),
                                "submitted": bool(sub.get("submitted", False)),
                                "order_id": sub.get("order_id"),
                                "reason": sub.get("reason") or sub.get("error"),
                                "action_required": sub.get("action_required"),
                                "status": status_obj,
                            }
                        )
                        if sub.get("submitted"):
                            time.sleep(0.30)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "trading_armed": is_live_trading_armed(include_account),
                            "results": results,
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/cancel":
                try:
                    oid = str(req.get("order_id") or "").strip()
                    slug = str(req.get("market_slug") or "").strip()
                    confirm_live = bool(req.get("confirm_live", False))
                    client = _get_client()
                    res = cancel_single_order_gateway(
                        client=client,
                        order_id=oid,
                        market_slug=slug,
                        confirm_live=confirm_live,
                        audit_path=audit_path,
                    )
                    self._send_json(200, {"ok": True, "trading_armed": is_live_trading_armed(include_account), **res})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"ok": False, "error": "Unknown endpoint."})

    return _Handler


def export_static_dashboard(
    output_path: str | Path = PROJECT_ROOT / "docs" / "index.html",
    ledger_dir: Path = LEDGER_DIR,
    reports_dir: Path = REPORTS_DIR,
    bot_state_dir: Path = BOT_STATE_DIR,
    configs_dir: Path = CONFIGS_DIR,
) -> Path:
    """Export a self-contained static HTML dashboard (for GitHub Pages / mobile viewing with PC off).

    Strictly read-only: strips local account & bot audit details and embeds only paper-ledger analytics,
    Best Value Bets, and self-learning calibration metrics (zero secrets, zero order code).
    """
    payload = build_dashboard_payload(ledger_dir, reports_dir, bot_state_dir, configs_dir, include_account=False)
    # Never leak local live account or bot audit history into a cloud-hosted static page
    payload["account"] = None
    payload["trading_armed"] = False
    payload["bot_audit_tail"] = []
    payload["bot_spend"] = {}
    safe_json = json.dumps(payload).replace("</", "<\\/")
    inject = f"<script>window.__STATIC_OVERVIEW__ = {safe_json};</script>\n<script>"
    html = DASHBOARD_HTML.replace("<script>", inject, 1)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def serve_dashboard(
    host: str = "127.0.0.1",
    port: int = 8787,
    open_browser: bool = False,
    include_account: bool = False,
) -> None:
    if include_account:
        try:
            from betting_analyst.pm_us_ws_recorder import start_ws_recorder_thread

            if start_ws_recorder_thread():
                print("[Dashboard] Started read-only Polymarket US WebSocket L2 & Trade Tape recorder.", flush=True)
        except Exception as exc:
            print(f"[Dashboard] WebSocket L2 recorder standby ({type(exc).__name__})", flush=True)
    try:
        init_pending: list[dict[str, Any]] = []
        if LEDGER_DIR.exists():
            for lp in sorted(LEDGER_DIR.glob("*_paper_ledger.jsonl")):
                sp = lp.stem.replace("_paper_ledger", "").upper()
                for r in _read_jsonl(lp):
                    if r.get("status") == "PENDING":
                        r.setdefault("sport", sp)
                        init_pending.append(r)
        init_be = list((load_latest_book_edge(reports_dir=REPORTS_DIR, exclude_started=True) or {}).get("plays") or [])
        _register_live_watch_plays(init_pending, init_be)
        if start_live_quote_poller():
            print("[Dashboard] Started live Polymarket US BBO & Pinnacle direct quote poller.", flush=True)
    except Exception as exc:
        print(f"[Dashboard] Live quote poller standby ({type(exc).__name__}: {exc})", flush=True)
    server = ThreadingHTTPServer((host, port), make_handler(include_account=include_account))
    url = f"http://{host}:{port}"
    mode_lbl = "with local read-only Polymarket US account" if include_account else "public market data only"
    print(f"[Dashboard] Serving live read-only Quant Lab dashboard ({mode_lbl}) at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Dashboard] Stopped cleanly.")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live Read-Only Betting Model Accuracy, EV & Unit Sizing Dashboard")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--open", action="store_true", help="Open dashboard in default browser")
    parser.add_argument(
        "--with-account",
        action="store_true",
        help="Local machine only: read live Polymarket US balances, open positions & open orders from shell env vars (strictly read-only, zero orders)",
    )
    parser.add_argument("--export-static", type=str, default=None, help="Export static HTML snapshot (e.g. docs/index.html) and exit")
    args = parser.parse_args(argv)
    if args.export_static:
        out = export_static_dashboard(args.export_static)
        print(f"[Dashboard] Exported static read-only snapshot -> {out}")
        return
    serve_dashboard(host=args.host, port=args.port, open_browser=args.open, include_account=args.with_account)


if __name__ == "__main__":
    main()
