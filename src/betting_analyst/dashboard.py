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
        while True:
            _LIVE_WAKE_EVENT.wait(timeout=15.0)
            _LIVE_WAKE_EVENT.clear()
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

    threading.Thread(target=_loop, name="pm-live-quote-poller", daemon=True).start()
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

PWA_SERVICE_WORKER_JS = """const CACHE = 'edge-pwa-v13';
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


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"/>
<meta name="theme-color" content="#090e1a"/>
<meta name="apple-mobile-web-app-capable" content="yes"/>
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent"/>
<meta name="apple-mobile-web-app-title" content="Edge Model"/>
<link rel="manifest" href="/manifest.webmanifest"/>
<link rel="apple-touch-icon" href="/apple-touch-icon.png"/>
<link rel="icon" type="image/svg+xml" href="/icon.svg"/>
<title>Edge Model &bull; Polymarket US</title>
<style>
  :root {
    --bg:#090e1a; --surface:#111827; --card:#151f32; --hover:#1a2740;
    --border:#23314d; --border-soft:#1b263d;
    --txt:#f1f5f9; --muted:#94a3b8; --dim:#64748b;
    --green:#22c55e; --green-bg:rgba(34,197,94,0.12);
    --red:#ef4444; --amber:#f59e0b; --blue:#38bdf8; --accent:#2563eb;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif; background:var(--bg); color:var(--txt); line-height:1.45; font-size:14px; -webkit-font-smoothing:antialiased; }

  /* Clean 2-Row Sticky Top Bar (zero clipped tabs at any desktop width) */
  .topbar { position:sticky; top:0; z-index:40; background:rgba(9,14,26,0.95); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); }
  .topbar-in { max-width:1420px; margin:0 auto; padding:0 18px; height:46px; display:flex; align-items:center; justify-content:space-between; gap:14px; }
  .topbar-nav { border-top:1px solid rgba(30,41,59,0.65); background:rgba(15,23,42,0.55); }
  .topbar-nav-in { max-width:1420px; margin:0 auto; padding:5px 18px; display:flex; align-items:center; justify-content:space-between; gap:8px; }
  .brand { display:flex; align-items:center; gap:10px; font-weight:800; font-size:15px; letter-spacing:-0.3px; white-space:nowrap; }
  .brand-dot { width:9px; height:9px; border-radius:50%; background:var(--green); box-shadow:0 0 10px rgba(34,197,94,0.75); }
  .nav-tabs { display:flex; gap:4px; align-items:center; flex-wrap:wrap; min-width:0; }
  #pr-body .scroll { max-height:64vh !important; }
  .cv-loading { padding:34px; text-align:center; color:var(--muted); font-size:14px; }
  .ntab { cursor:pointer; background:transparent; border:1px solid transparent; color:var(--muted); padding:5px 11px; border-radius:8px; font-size:12.5px; font-weight:600; transition:all .12s; white-space:nowrap; flex-shrink:0; }
  .ntab:hover { color:var(--txt); background:rgba(255,255,255,0.06); }
  .top-right .qbtn { white-space:nowrap; }
  .ntab.active { background:var(--card); border-color:var(--border); color:#fff; }
  .top-right { display:flex; align-items:center; gap:8px; flex-shrink:0; }
  .bal-pill { cursor:pointer; display:inline-flex; align-items:center; gap:7px; background:var(--card); border:1px solid var(--border); color:var(--txt); padding:6px 12px; border-radius:999px; font-size:12.5px; font-weight:700; font-variant-numeric:tabular-nums; }
  .bal-pill:hover { border-color:var(--blue); }
  .pill { font-size:11.5px; padding:4px 9px; border-radius:999px; border:1px solid var(--border); color:var(--muted); background:var(--surface); white-space:nowrap; }
  .pill.live { border-color:rgba(34,197,94,0.45); color:#86efac; background:rgba(5,46,22,0.7); }
  .pill.warn { border-color:rgba(245,158,11,0.45); color:#fcd34d; background:rgba(69,26,3,0.7); }

  .wrap { max-width:1420px; margin:0 auto; padding:18px 18px 64px; display:grid; gap:16px; }
  .hidden { display:none !important; }
  .pos { color:var(--green); } .neg { color:var(--red); } .warn { color:var(--amber); } .blue { color:var(--blue); }

  /* 2-Column Trading Desk */
  .desk-grid { display:grid; grid-template-columns:minmax(0,1fr) 390px; gap:18px; align-items:start; }
  @media (max-width:1080px) { .desk-grid { grid-template-columns:1fr; } }
  .desk-left { display:grid; gap:12px; min-width:0; }

  /* Clean Filter Bar (Single Row) */
  .bar { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; }
  .sport-pills { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  .sp-btn { cursor:pointer; background:var(--surface); border:1px solid var(--border); color:var(--muted); padding:6px 12px; border-radius:999px; font-size:12.5px; font-weight:600; transition:all .12s; }
  .sp-btn:hover { color:var(--txt); border-color:var(--blue); }
  .sp-btn.active { background:var(--accent); border-color:var(--accent); color:#fff; }
  .ctrl-row { display:flex; gap:7px; align-items:center; flex-wrap:wrap; }
  input[type=text], input[type=number], select { background:var(--surface); border:1px solid var(--border); color:var(--txt); padding:6px 9px; border-radius:8px; font-size:12.5px; font-variant-numeric:tabular-nums; }
  input:focus, select:focus { outline:none; border-color:var(--blue); }
  .qbtn { cursor:pointer; background:var(--surface); border:1px solid var(--border); color:var(--muted); padding:5px 10px; border-radius:8px; font-size:12px; font-weight:600; }
  .qbtn:hover { color:var(--txt); border-color:var(--blue); }
  .qbtn.active { background:rgba(56,189,248,0.18); border-color:var(--blue); color:#e0f2fe; }

  /* Clean Ranked Picks Table (Projection + Exact Reconciling Edge + Sortable Columns) */
  .board-card { background:var(--surface); border:1px solid var(--border); border-radius:14px; overflow:hidden; }
  .pick-head { display:grid; grid-template-columns:minmax(185px,1.4fr) 144px 70px 68px 92px 72px 86px 68px; gap:8px; padding:10px 14px; border-bottom:1px solid var(--border); font-size:10.5px; text-transform:uppercase; letter-spacing:0.5px; color:var(--dim); font-weight:700; align-items:center; }
  .pick-row { display:grid; grid-template-columns:minmax(185px,1.4fr) 144px 70px 68px 92px 72px 86px 68px; gap:8px; padding:12px 14px; border-bottom:1px solid var(--border-soft); align-items:center; cursor:pointer; transition:background .12s; }
  .pick-row:last-child { border-bottom:none; }
  .pick-row:hover { background:var(--hover); }
  .pick-row.selected { background:rgba(37,99,235,0.14); box-shadow:inset 3px 0 0 var(--blue); }
  th { cursor:pointer; user-select:none; }
  th:hover { color:var(--blue); }
  th[data-dir=up]::after { content:' ▲'; font-size:9px; color:var(--blue); }
  th[data-dir=down]::after { content:' ▼'; font-size:9px; color:var(--blue); }
  td { cursor:pointer; }
  .modal td { cursor:default; }
  tr:hover > td { background:rgba(56,189,248,0.05); }
  .kpi, svg.chart, #updated-pill, #trade-mode-pill, #trd-bp-pill { cursor:pointer; }
  .kpi:hover { border-color:var(--blue); }
  .sort-th { cursor:pointer; user-select:none; display:inline-flex; align-items:center; gap:3px; transition:color .12s; }
  .sort-th:hover { color:var(--txt); }
  .sort-th.active { color:var(--blue); }
  .sort-th.r { justify-content:flex-end; width:100%; }
  .group-hdr { padding:7px 14px; background:rgba(56,189,248,0.07); border-bottom:1px solid var(--border-soft); border-top:1px solid var(--border-soft); font-size:11.5px; font-weight:800; color:var(--blue); letter-spacing:0.4px; display:flex; justify-content:space-between; align-items:center; }
  .seg-toggle { display:inline-flex; background:var(--bg); border:1px solid var(--border); border-radius:9px; padding:2px; gap:2px; }
  .seg-btn { cursor:pointer; border:none; background:transparent; color:var(--muted); padding:5px 10px; border-radius:7px; font-size:12px; font-weight:700; transition:all .12s; white-space:nowrap; }
  .seg-btn:hover { color:var(--txt); }
  .seg-btn.active { background:var(--accent); color:#fff; }
  .min-edge-wrap { display:inline-flex; align-items:center; gap:6px; background:var(--surface); border:1px solid var(--border); border-radius:8px; padding:4px 9px; font-size:12px; color:var(--muted); }
  .min-edge-wrap input[type=range] { width:78px; accent-color:var(--blue); cursor:pointer; }
  .pk-main { min-width:0; }
  .pk-title { font-size:14px; font-weight:700; color:#fff; display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
  .pk-sub { font-size:11.5px; color:var(--muted); margin-top:2px; }
  .pk-intel { font-size:11px; color:#7dd3fc; margin-top:3px; }
  .pk-proj { text-align:right; font-variant-numeric:tabular-nums; }
  .pk-proj-main { font-size:12.5px; font-weight:700; color:#e2e8f0; white-space:nowrap; }
  .pk-proj-gap { font-size:11.5px; font-weight:800; margin-top:1px; }
  .pk-cell { text-align:right; font-variant-numeric:tabular-nums; }
  .pk-big { font-size:15px; font-weight:800; }
  .pk-tiny { font-size:11px; color:var(--muted); margin-top:1px; }
  .cv-lbl { display:none; }
  @media (max-width:960px) {
    .pick-head { display:none; }
    .pick-row { grid-template-columns:1fr auto; gap:8px; }
    .pk-cell, .pk-proj { text-align:left; }
  }
  .bet-btn { cursor:pointer; width:100%; background:var(--card); border:1px solid var(--border); color:#e2e8f0; padding:7px 10px; border-radius:8px; font-size:12px; font-weight:700; transition:all .12s; }
  .bet-btn:hover { border-color:var(--blue); color:#fff; }
  .bet-btn.added { background:var(--accent); border-color:var(--accent); color:#fff; }

  .badge { font-size:10.5px; padding:2px 7px; border-radius:6px; font-weight:700; display:inline-block; vertical-align:middle; }
  .b-gold { background:rgba(234,179,8,0.15); color:#facc15; border:1px solid rgba(234,179,8,0.4); }
  .b-sharp { background:rgba(16,185,129,0.15); color:#34d399; border:1px solid rgba(16,185,129,0.4); }
  .b-mod { background:rgba(99,102,241,0.15); color:#c4b5fd; border:1px solid rgba(99,102,241,0.4); }
  .b-inj { background:rgba(245,158,11,0.15); color:#fbbf24; border:1px solid rgba(245,158,11,0.4); }
  .b-ap { background:rgba(34,197,94,0.15); color:#4ade80; border:1px solid rgba(34,197,94,0.4); }
  .b-a { background:rgba(56,189,248,0.15); color:#38bdf8; border:1px solid rgba(56,189,248,0.35); }
  .b-spt { background:rgba(148,163,184,0.12); color:var(--muted); border:1px solid var(--border); }

  .show-more-bar { padding:11px 16px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; font-size:12.5px; color:var(--muted); background:rgba(255,255,255,0.02); border-top:1px solid var(--border-soft); }

  /* Sticky Right Bet Slip */
  .slip-panel { position:sticky; top:98px; background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:14px; display:grid; gap:11px; max-height:calc(100vh - 114px); overflow-y:auto; }
  @media (max-width:1080px) { .slip-panel { position:static; max-height:none; } }
  .slip-tabs { display:grid; grid-template-columns:repeat(4,1fr); gap:4px; background:var(--bg); padding:4px; border-radius:10px; border:1px solid var(--border-soft); }
  .slip-tab { cursor:pointer; background:transparent; border:none; color:var(--muted); padding:6px 4px; border-radius:7px; font-size:11.5px; font-weight:700; text-align:center; white-space:nowrap; }
  .slip-tab:hover { color:var(--txt); }
  .slip-tab.active { background:var(--accent); color:#fff; }
  .slip-item { background:var(--card); border:1px solid var(--border-soft); border-radius:10px; padding:9px 10px; display:grid; gap:6px; }
  .slip-item-top { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
  .slip-item-bot { display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:11.5px; color:var(--muted); }
  .slip-rm { background:none; border:none; color:var(--dim); cursor:pointer; font-size:16px; line-height:1; padding:0 2px; }
  .slip-rm:hover { color:#fca5a5; }
  .m-box { background:var(--card); border:1px solid var(--border-soft); border-radius:10px; padding:10px 11px; font-size:12px; }
  .m-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  .bar-row { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  #tab-arena,#ar-body { grid-template-columns:minmax(0,1fr) }
  #tab-arena>*,#ar-body>*,#ar-body .qbtns { min-width:0 }
  #quant-event { max-width:min(65vw,310px) }
  #independent-table td.num { white-space:nowrap }
  #independent-table td:first-child { min-width:160px }
  #quant-table td,#quant-table th { white-space:nowrap }
  .qbtns { display:flex; gap:5px; flex-wrap:wrap; }

  .btn-primary { background:var(--green); color:#052e16; border:none; border-radius:10px; padding:10px 14px; font-weight:800; font-size:13px; cursor:pointer; transition:filter .12s; }
  .btn-primary:hover { filter:brightness(1.07); }
  .btn-primary:disabled { opacity:0.4; cursor:not-allowed; }
  .btn-secondary { background:var(--card); color:var(--txt); border:1px solid var(--border); border-radius:9px; padding:8px 12px; font-weight:600; font-size:12px; cursor:pointer; }
  .btn-secondary:hover { border-color:var(--blue); }
  .btn-secondary:disabled { opacity:0.4; cursor:not-allowed; }
  .btn-live { background:#16a34a; color:#fff; border:none; border-radius:9px; padding:10px 16px; font-weight:800; font-size:13px; cursor:pointer; }
  .btn-live:hover { background:#15803d; }
  .btn-live:disabled { opacity:0.45; cursor:not-allowed; }
  .btn-dry { background:#b45309; color:#fff; border:none; border-radius:9px; padding:10px 16px; font-weight:800; font-size:13px; cursor:pointer; }
  .btn-danger { background:rgba(239,68,68,0.14); color:#fca5a5; border:1px solid rgba(239,68,68,0.35); border-radius:7px; padding:4px 9px; font-size:11px; font-weight:700; cursor:pointer; }

  /* Cards & Tables for Account / Record Tabs */
  .card { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:16px 18px; }
  .card h2 { margin:0 0 12px; font-size:14.5px; font-weight:700; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; }
  .kpi { background:var(--card); border:1px solid var(--border-soft); border-radius:12px; padding:12px 14px; }
  .kpi-l { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:0.6px; }
  .kpi-v { font-size:21px; font-weight:800; margin-top:4px; font-variant-numeric:tabular-nums; }
  .kpi-s { font-size:11.5px; color:var(--muted); margin-top:2px; }
  .two-col { display:grid; grid-template-columns:1.15fr 1fr; gap:16px; }
  @media (max-width:920px) { .two-col { grid-template-columns:1fr; } }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:8px 8px; border-bottom:1px solid var(--border-soft); }
  th { color:var(--dim); font-size:11px; text-transform:uppercase; font-weight:700; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .scroll { max-height:420px; overflow:auto; }
  svg.chart { width:100%; height:220px; background:var(--card); border-radius:10px; border:1px solid var(--border-soft); }
  .rec { padding:10px 12px; border-radius:9px; border-left:3px solid var(--blue); background:var(--card); margin-bottom:8px; }
  .rec.good { border-left-color:var(--green); } .rec.warn { border-left-color:var(--amber); }
  .rec-t { font-weight:700; font-size:13px; } .rec-d { font-size:12px; color:var(--muted); margin-top:2px; }

  /* Collapsible Under-the-Hood Drawer inside Record */
  details.hood { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:14px 18px; }
  details.hood summary { cursor:pointer; font-weight:700; font-size:13.5px; color:var(--muted); list-style:none; display:flex; justify-content:space-between; align-items:center; }
  details.hood[open] summary { color:var(--txt); margin-bottom:14px; }
  .steps4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:10px; margin-bottom:14px; }
  .step-box { background:var(--card); border:1px solid var(--border-soft); border-radius:10px; padding:11px 13px; font-size:12px; color:var(--muted); }
  .step-box b { color:var(--blue); display:block; margin-bottom:4px; }
  .calc-grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media (max-width:860px) { .calc-grid { grid-template-columns:1fr; } }
  .slider-row { display:grid; gap:4px; margin-bottom:11px; }
  .slider-row input[type=range] { width:100%; accent-color:var(--blue); }

  /* Modals */
  .modal-bg { position:fixed; inset:0; background:rgba(2,6,23,0.78); z-index:60; display:flex; align-items:center; justify-content:center; padding:16px; }
  .modal { background:var(--surface); border:1px solid var(--border); border-radius:16px; max-width:620px; width:100%; max-height:90vh; overflow-y:auto; padding:18px 20px; display:grid; gap:13px; }
  .modal-wide { max-width:900px; }
  .sub { font-size:12px; color:var(--muted); }

  /* Mobile-First PWA App Shell (Native Bottom Navigation & Safe-Area Support) */
  .mob-nav { display:none; }
  .mob-desk-switch { display:none; }
  @media (max-width:860px) {
    .topbar { padding-top:env(safe-area-inset-top); }
    .topbar-in { padding:0 12px; height:52px; gap:8px; }
    .topbar-nav, .nav-tabs { display:none; }
    #updated-pill, #trade-mode-pill { display:none !important; }
    .wrap { padding:12px 12px calc(86px + env(safe-area-inset-bottom)); gap:12px; }
    .mob-desk-switch { display:flex; gap:6px; }
    .mob-desk-switch .sp-btn { flex:1 1 0; min-width:0; text-align:center; padding:8px 4px; font-size:12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .pick-head { display:none; }
    .pick-row { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:8px 10px; padding:13px 12px; }
    .pick-row > .pk-main { grid-column:1 / -1; }
    .pick-row > .pk-proj { grid-column:1 / -1; text-align:left; display:flex; align-items:center; gap:8px; background:rgba(56,189,248,0.06); border:1px solid var(--border-soft); border-radius:8px; padding:5px 9px; }
    .pick-row > .pk-cell { text-align:left; }
    .cv-lbl { display:inline; }
    .pick-row > div:last-child { grid-column:1 / -1; }
    .pick-row .bet-btn { padding:10px 12px; font-size:13px; }
    .card { padding:13px 13px; }
    .wrap > *, #tab-claude > * { min-width:0; }
    #tab-claude { grid-template-columns:minmax(0, 1fr); }
    input[type=text], input[type=number], select { font-size:14px; min-height:36px; }
    .mob-nav {
      display:grid; grid-template-columns:repeat(7, 1fr);
      position:fixed; left:0; right:0; bottom:0; z-index:55;
      background:rgba(9,14,26,0.96); backdrop-filter:blur(14px);
      border-top:1px solid var(--border);
      padding:6px 4px calc(6px + env(safe-area-inset-bottom));
    }
    .mn-btn {
      cursor:pointer; background:transparent; border:none; color:var(--muted);
      display:flex; flex-direction:column; align-items:center; justify-content:center;
      gap:3px; padding:4px 2px; font-size:10px; font-weight:700; border-radius:9px;
      -webkit-tap-highlight-color:transparent;
    }
    .mn-btn svg { width:20px; height:20px; stroke:currentColor; fill:none; stroke-width:2; stroke-linecap:round; stroke-linejoin:round; }
    .mn-btn.active { color:var(--blue); background:rgba(56,189,248,0.10); }
  }
  /* Reset Queue & Low-Ask Watch Strip (Trade API tab) */
  .rw-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(265px, 1fr)); gap:10px; }
  .rw-card { background:rgba(15,23,42,0.58); border:1px solid var(--border); border-radius:10px; padding:10px 12px; display:grid; gap:8px; transition:border-color 0.2s, box-shadow 0.2s; }
  .rw-card.rw-hit { border-color:rgba(16,185,129,0.85); box-shadow:0 0 0 1px rgba(16,185,129,0.35), 0 0 16px rgba(16,185,129,0.16); background:rgba(6,78,59,0.18); }
  .rw-card.rw-empty { border-color:rgba(56,189,248,0.85); box-shadow:0 0 0 1px rgba(56,189,248,0.3); background:rgba(14,116,144,0.16); }
  .rw-card.rw-gap { border-color:rgba(245,158,11,0.7); }
  .rw-nums { display:grid; grid-template-columns:1fr 1fr; gap:8px; background:rgba(2,6,23,0.45); border:1px solid rgba(148,163,184,0.14); border-radius:8px; padding:7px 9px; }
  .rw-bar { height:5px; border-radius:999px; background:rgba(239,68,68,0.38); overflow:hidden; }
  .rw-bar > span { display:block; height:100%; background:var(--green); transition:width 0.25s; }
  .rw-tgt-row { display:grid; grid-template-columns:1fr 1fr; gap:6px; font-size:11px; }
  .rw-tgt-row label { display:grid; gap:3px; color:var(--muted); font-weight:600; }
  .rw-tgt-row input { padding:4px 6px; font-size:12px; font-weight:700; width:100%; }
  .rw-btns { display:grid; grid-template-columns:1fr 1fr; gap:6px; }
  .rw-flash { box-shadow:0 0 0 2px var(--green), 0 0 18px rgba(16,185,129,0.4) !important; }
  /* Unified Edge Trading Terminal Theme (consistent palette across Plays, Games, Projections, Trade, Tracking, Account) */
  :root {
    --mint:#63e6c0;--sheet:#111b2a;--rule:#263447;--ink:#eaf1f9;--soft:#a7b8ca;--navh:60px;--fixture:minmax(252px,1.22fr);
    --bg:#0a101b;--surface:#111b2a;--card:#142033;--border:#263447;--border-soft:#1d2b40;--txt:#eaf1f9;--muted:#9fb1c6;--accent:#10b981;
  }
  html {scroll-padding-top:calc(var(--navh) + 12px)}
  body {background:var(--bg);color:var(--ink)}
  button,summary,select {cursor:pointer}
  button:focus-visible,summary:focus-visible,select:focus-visible,input:focus-visible {outline:2px solid var(--mint);outline-offset:2px}
  .topbar {background:rgba(14,22,36,0.96);border-bottom:1px solid var(--rule)}
  .topbar-in {height:var(--navh);gap:20px}
  .brand {border:none;background:none;padding:0;color:white;font-size:22px;letter-spacing:-0.8px;gap:8px}
  .brand svg {color:var(--mint)}
  .nav-tabs {margin-right:auto;height:100%;gap:4px;flex-wrap:nowrap}
  .nav-tabs .ntab {height:100%;display:flex;align-items:center;gap:6px;border:0;border-bottom:2.5px solid transparent;padding:2px 12px 0;border-radius:0;font-size:13.5px;font-weight:600;color:var(--soft)}
  .nav-tabs .ntab:hover {color:#fff;background:rgba(255,255,255,0.03)}
  .nav-tabs .ntab.active {background:none;border-color:var(--mint);color:var(--mint)}
  .ntab-cnt {font-size:11px;font-weight:700;padding:1px 6px;border-radius:999px;background:#1c2b40;color:#b8c8db}
  .nav-tabs .ntab.active .ntab-cnt {background:rgba(99,230,192,0.18);color:var(--mint)}
  .top-right {gap:9px}
  .sp-btn.active, .seg-btn.active, .slip-tab.active {background:var(--mint);border-color:var(--mint);color:#0c2822;font-weight:700}
  .qbtn.active {background:rgba(99,230,192,0.16);border-color:rgba(99,230,192,0.55);color:var(--mint);font-weight:700}
  .slip-panel {top:76px;max-height:calc(100vh - 92px)}
  #tab-picks .ctrl-row {gap:6px}
  #tab-picks .ctrl-row select, #tab-picks .ctrl-row input[type=text] {padding:5px 8px;font-size:12px}
  #tab-picks #bv-search {width:128px !important}
  #edge-menu {position:relative}
  #edge-menu summary {list-style:none;color:#c6d6e8;display:grid;place-items:center;width:36px;height:36px;border-radius:8px;border:1px solid transparent}
  #edge-menu summary::-webkit-details-marker {display:none}
  #edge-menu summary:hover,#edge-menu[open] summary {background:#1e2e44;border-color:var(--rule)}
  #edge-links {position:absolute;right:0;top:44px;width:min(264px,90vw);padding:8px;background:#142034;border:1px solid #344760;border-radius:12px;box-shadow:0 14px 40px #0009;display:grid;gap:2px;max-height:70vh;overflow:auto}
  #edge-links small {color:var(--soft);padding:6px 10px 4px;text-transform:uppercase;letter-spacing:1.2px;font-size:10.5px}
  #edge-links button,.gm-btn {background:none;text-align:left;color:white;font-size:13.5px;font-weight:600;border:0;border-radius:8px;padding:9px 11px}
  #edge-links button:hover,.gm-btn:hover {background:#243752;color:var(--mint)}
  #edge-links .pill {margin:5px 10px;width:fit-content}
  #desk-links {display:flex;flex-wrap:wrap;align-items:center;gap:5px;padding:5px;background:var(--sheet);border:1px solid var(--rule);border-radius:11px;width:fit-content}
  #desk-links button {background:transparent;color:var(--soft);font-size:13px;font-weight:600;border:0;border-radius:7px;padding:7px 13px;transition:all .12s}
  #desk-links button:hover {background:#1c2c42;color:#fff}
  #desk-links button.active {background:var(--mint);color:#0c2822;font-weight:700}
  .sub-pills {display:flex;flex-wrap:wrap;align-items:center;gap:5px;padding:4px;background:var(--bg);border:1px solid var(--rule);border-radius:10px}
  .sub-pills button {background:transparent;border:0;color:var(--soft);font-size:12.5px;font-weight:600;padding:6px 12px;border-radius:7px;transition:all .12s}
  .sub-pills button:hover {color:#fff;background:rgba(255,255,255,0.05)}
  .sub-pills button.active {background:var(--mint);color:#0c2822;font-weight:700}
  .mx-tbl {width:100%;border-collapse:separate;border-spacing:6px}
  .mx-tbl th {text-align:left;padding:6px 10px;font-size:11.5px;color:var(--soft);text-transform:uppercase;letter-spacing:.6px;border:0}
  .mx-tbl td {padding:0;border:0;vertical-align:top}
  .mx-sport {font-weight:800;font-size:13px;padding:10px 10px !important;white-space:nowrap;cursor:pointer;border-radius:8px}
  .mx-sport:hover {background:rgba(255,255,255,0.04);color:var(--mint)}
  .mx-cell {width:100%;text-align:left;background:rgba(10,16,27,0.65);border:1px solid var(--rule);border-radius:10px;padding:9px 11px;color:var(--ink);display:grid;gap:3px;transition:all .12s}
  .mx-cell:hover {border-color:rgba(99,230,192,0.6);background:#16253b}
  .mx-cell.active {border-color:var(--mint);background:rgba(99,230,192,0.12);box-shadow:0 0 0 1px rgba(99,230,192,0.3)}
  .mx-top {display:flex;justify-content:space-between;align-items:center;gap:6px;font-size:13px;font-weight:700;font-variant-numeric:tabular-nums}
  .mx-sub {font-size:11px;color:var(--soft);font-variant-numeric:tabular-nums}
  .mx-crown {font-size:10px;font-weight:800;padding:1px 6px;border-radius:999px;background:rgba(99,230,192,0.18);color:var(--mint);border:1px solid rgba(99,230,192,0.45)}
  .wrap {grid-template-columns:minmax(0,1fr);padding-top:18px}
  .wrap>*,.desk-grid>*,.two-col>*,.ctrl-row,.bar>* {min-width:0}
  #tab-proj,#tab-trade,#tab-mm,#tab-account,#tab-record,#tab-paper,#tab-results,#tab-positions,#tab-gamenight {grid-template-columns:minmax(0,1fr)}
  #tab-gamenight {display:grid;gap:14px}
  .gn-top {display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;background:linear-gradient(135deg,rgba(20,34,54,0.96),rgba(14,24,38,0.98));border:1px solid #2b4263;border-radius:14px;padding:12px 14px}
  .gn-games {display:flex;gap:8px;flex-wrap:wrap;align-items:center}
  .gn-gpill {padding:7px 12px;border-radius:10px;border:1px solid #314563;background:#121e30;color:#d6e3f5;font-size:12.5px;font-weight:700;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
  .gn-gpill.active {background:rgba(99,230,192,0.16);border-color:var(--mint);color:var(--mint)}
  .gn-hero-btn {padding:8px 13px;border-radius:10px;border:1px solid rgba(250,204,21,0.55);background:rgba(250,204,21,0.13);color:#fde047;font-size:12.5px;font-weight:800;cursor:pointer}
  .gn-hero-btn:hover {background:rgba(250,204,21,0.22)}
  .gn-main {display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:14px;align-items:start}
  .gn-ticket {position:sticky;top:76px;background:var(--surface);border:1px solid #2c4364;border-radius:14px;padding:13px;display:grid;gap:10px;max-height:calc(100vh - 94px);overflow:auto}
  .gn-subtabs {display:flex;gap:6px;flex-wrap:wrap}
  .gn-stab {padding:7px 13px;border-radius:9px;border:1px solid var(--border);background:var(--card);color:#c7d7eb;font-size:12.5px;font-weight:700;cursor:pointer}
  .gn-stab.active {background:var(--mint);border-color:var(--mint);color:#0b2620}
  .gn-chips {display:flex;gap:6px;flex-wrap:wrap}
  .gn-chip {padding:5px 10px;border-radius:999px;border:1px solid #2e425e;background:#101b2b;color:#c8d8ee;font-size:11.5px;font-weight:600;cursor:pointer}
  .gn-chip.active,.gn-chip.feat {border-color:rgba(99,230,192,0.55);background:rgba(99,230,192,0.12);color:var(--mint)}
  .gn-rung-row {display:grid;grid-template-columns:28px 1.25fr 0.85fr 0.85fr 0.85fr 0.85fr;gap:8px;align-items:center;padding:8px 10px;border:1px solid var(--border);border-radius:10px;background:#0e1726;font-size:12.5px;font-variant-numeric:tabular-nums}
  .gn-rung-row.on {border-color:rgba(99,230,192,0.5);background:rgba(99,230,192,0.06)}
  .gn-payout-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:8px}
  .gn-pbox {padding:9px 10px;border-radius:10px;border:1px solid var(--border);background:#0d1624;font-variant-numeric:tabular-nums}
  .gn-script-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px}
  .gn-script-card {padding:12px;border-radius:12px;border:1px solid #2a3f5d;background:#0e1828;display:grid;gap:8px}
  .gn-side-btn {padding:5px 9px;border-radius:8px;border:1px solid #304562;background:#132135;color:#dce8f8;font-size:11.5px;font-weight:700;cursor:pointer;font-variant-numeric:tabular-nums;white-space:nowrap}
  .gn-side-btn.on {background:rgba(99,230,192,0.2);border-color:var(--mint);color:var(--mint)}
  .gn-leg-item {padding:8px 10px;border:1px solid var(--border);border-radius:10px;background:#0d1624;display:grid;gap:5px;font-size:12px}
  @media (max-width: 980px) {
    .gn-main {grid-template-columns:minmax(0,1fr)}
    .gn-ticket {position:static;max-height:none}
    .gn-rung-row {grid-template-columns:24px 1fr 1fr;gap:6px}
  }
  #tab-results,#tab-positions {display:grid;gap:18px}
  .gm-btn {border:1px solid var(--rule);background:var(--sheet)}
  .wrap h1 {font-size:26px;font-weight:700;letter-spacing:-0.8px;line-height:1.2;margin:0}
  #gm-count {font-size:15px;letter-spacing:0;vertical-align:middle;padding:4px 10px;border-radius:8px;background:#1d2b40;color:#c8d5e6}
  .gm-title,.gm-controls,.gm-inputs,.gm-right,.gm-types,#gm-sports,.gm-switch {display:flex;align-items:center;gap:10px}
  .gm-title,.gm-controls {justify-content:space-between;flex-wrap:wrap}
  .gm-controls {margin:16px 0}
  #gm-tools[hidden],#gm-detail[hidden] {display:none}
  #tab-games {font-variant-numeric:tabular-nums;min-width:0}
  #tab-games button,#tab-games select,#tab-games input {font-family:inherit}
  #tab-games select,.gm-search {display:flex;align-items:center;gap:9px;background:var(--sheet);border:1px solid #314057;border-radius:9px;color:#dde7f5;height:40px;padding:0 11px;font-size:14px}
  .gm-search {color:var(--soft)}
  .gm-search input {width:190px;min-width:0;padding:0;border:0;font-size:14px;color:white;background:none}
  .gm-search input::placeholder {color:var(--soft)}
  .gm-search:focus-within {border-color:var(--mint)}
  #gm-sports,.gm-types {gap:5px}
  #gm-sports button,.gm-types button,.gm-switch button {border:none;background:none;color:#afc0d3;padding:0 16px;min-height:39px;border-radius:8px;font-size:14px;font-weight:600}
  #gm-sports button:hover,.gm-types button:hover {background:#1a283b;color:white}
  #gm-sports button[aria-pressed=true],.gm-types button[aria-pressed=true] {background:var(--mint);color:#0c2822}
  .gm-switch {background:#111b2a;padding:3px;border:1px solid var(--rule);border-radius:10px;gap:0}
  .gm-switch button {min-height:32px;border-radius:6px;color:var(--soft)}
  .gm-switch button[aria-pressed=true] {background:#2c405b;color:#fff}
  #gm-message:not(:empty) {padding:12px 0;color:#f8cc80}
  #gm-board {background:var(--sheet);border-radius:13px;border:1px solid var(--rule);--columns:minmax(102px,1.16fr) .72fr .85fr 1.05fr .86fr 1.1fr .84fr 76px}
  .gm-columns,.gm-row {display:grid;grid-template-columns:minmax(248px,25%) minmax(0,1fr)}
  .gm-columns,.gm-head {background:#192638;font-size:13px;color:#b6c6d9;font-weight:600}
  .gm-columns,.gm-single>.gm-head {position:sticky;top:var(--navh);z-index:4;border-radius:12px 12px 0 0}
  .gm-columns>span {padding:12px 18px}
  .gm-head,.gm-line {display:grid;grid-template-columns:var(--columns);align-items:center;text-align:right;padding-right:12px}
  .gm-head {min-height:43px;border-top-right-radius:12px}
  .gm-head small {font-weight:400;font-size:12px}
  .gm-lines .gm-head {display:none}
  .gm-row,.gm-single .gm-line {border-top:1px solid #324055}
  .gm-row:hover {background:#152337}
  .gm-open {display:flex;flex-direction:column;align-items:flex-start;justify-content:center;gap:4px;text-align:left;border:0;border-right:1px solid var(--rule);background:none;padding:11px 16px;color:white}
  .gm-open:hover,.gm-line:hover {background:#1a2a40}
  .gm-meta,.gm-bottom {font-size:12px;color:var(--soft);display:flex;align-items:center;gap:9px;flex-wrap:wrap}
  .league {color:#79c6ff;font-size:12px;letter-spacing:.5px}
  .l-NFL {color:#b9a5ff}.l-NHL {color:#68ddde}.l-NCAAB {color:#ffbd84}
  .gm-team {font-size:15px;line-height:1.35}
  .gm-team span {color:#c2cfe0}
  .gm-bottom b,.gm-back {color:var(--mint)}
  .gm-lines {display:grid;grid-auto-rows:1fr}
  .gm-line {font-size:15px;min-height:49px}
  .gm-line+.gm-line {border-top:1px solid var(--rule)}
  .gm-line>span:first-child,.gm-head>span:first-child {text-align:left;padding-left:16px}
  .gm-market {font-weight:600}
  .gm-price {color:#c3d1df}
  .gm-avg {color:#91cdff}
  .gm-gap.up {color:var(--mint)}.gm-gap.down {color:#f3a2a0}
  .gm-book {background:#1a2c41;color:#d5e7fb;border:1px solid #344961;border-radius:8px;font-weight:600;font-size:13px;min-height:33px;padding:0 11px}
  .gm-book:hover {border-color:var(--mint);color:var(--mint)}
  .gm-note,.gm-empty {color:var(--soft);font-size:14px;padding:18px 0;max-width:850px}
  .gm-empty {padding:24px}
  .gm-back {padding:0;background:none;border:0;min-height:38px;margin:0 0 8px;font-size:15px;font-weight:600}
  .gm-single {--columns:2.1fr .75fr .9fr 1fr .9fr 1.1fr .84fr 85px}
  @media(max-width:1120px){
    .nav-tabs .ntab {font-size:13px;padding:3px 7px 0}
    .topbar-in,.top-right {gap:9px}
    .gm-head,.gm-line {padding-right:8px}
    .gm-line {font-size:14px}.gm-head {font-size:12px}
    #gm-board {--columns:95px .78fr .85fr 1.18fr .9fr 1.15fr .88fr 66px}
    .gm-open {padding:10px}
    .gm-columns,.gm-row {grid-template-columns:22% minmax(0,1fr)}
    .gm-line>span:first-child,.gm-head>span:first-child {padding-left:10px}
  }
  @media(max-width:960px){#hdr-bal-btn {display:none}}
  @media(max-width:860px){
    :root {--navh:54px}
    .topbar-in {height:var(--navh)}.brand {font-size:21px}
    #trade-mode-pill:not(.hidden) {display:inline-flex!important}
    #hdr-bal-btn:not(.hidden) {display:flex;padding:5px 8px}
    #hdr-bal-btn span:first-child {display:none}
    #mob-nav {grid-template-columns:repeat(6,minmax(0,1fr))}
    #mob-nav .mn-btn {font-size:11px;min-height:46px}
    #mob-nav .mn-btn.active {background:#15322f;color:var(--mint)}
    .wrap {padding:16px 12px calc(86px + env(safe-area-inset-bottom))}
    .wrap h1 {font-size:24px}
    .gm-inputs,.gm-right {width:100%;justify-content:space-between}
    .gm-search {flex:1;min-width:0}
    .gm-search input {width:100%;font-size:16px}
    .gm-controls {margin:10px 0}
    #gm-sports {width:100%;justify-content:space-between;gap:2px}
    #gm-sports button,.gm-types button {flex:1;padding:0 8px;font-size:13px;min-height:40px}
    .gm-switch button {min-height:34px}
    .gm-columns {display:none}
    #gm-board {background:none;border:none}
    .gm-row,.gm-single {display:block;background:var(--sheet);border:1px solid var(--rule);margin-bottom:12px;border-radius:13px}
    .gm-open {border:none;width:100%;padding:12px 13px;gap:4px;border-radius:12px 12px 0 0}
    .gm-team {font-size:16px}
    .gm-bottom {width:100%;justify-content:space-between}
    .gm-bottom b {font-size:14px}
    .gm-lines {display:block}
    .gm-head,.gm-lines .gm-head {display:none}
    .gm-line {display:grid;grid-template-columns:.92fr 1.21fr 1fr 1.18fr .85fr;grid-template-rows:auto auto;gap:8px 2px;padding:9px 12px 13px;border-top:1px solid var(--rule);text-align:center;font-size:14px}
    .gm-line>span:first-child {grid-column:1/3;padding:0;font-size:15px;overflow-wrap:anywhere}
    .gm-price {grid-column:3/5;text-align:right;padding-right:8px}
    .gm-price:before {content:'Ask ';color:var(--soft);font-size:12px}
    .gm-action {grid-column:5;grid-row:1;text-align:right}
    .gm-book {min-height:38px;padding:0 9px}
    .gm-line>:nth-child(3),.gm-line>:nth-child(4),.gm-line>:nth-child(5),.gm-avg,.gm-gap {grid-row:2}
    .gm-line>:nth-child(3):before {content:'Codex'}
    .gm-line>:nth-child(4):before {content:'Antigravity'}
    .gm-line>:nth-child(5):before {content:'Claude'}
    .gm-avg:before {content:'Combined'}
    .gm-gap:before {content:'Edge pp'}
    .gm-line>:nth-child(n+3):before {display:block;font-weight:500;color:#adbed2;font-size:12px;margin-bottom:3px}
    .gm-line>:nth-child(3) {text-align:left}
    .gm-gap {text-align:right}
    .gm-types {width:100%}
    #gm-detail .gm-switch {width:100%}
    #gm-detail .gm-switch button {flex:1}
    .desk-grid,.two-col,.desk-left {grid-template-columns:minmax(0,1fr)}
    .slip-panel,.ctrl-row,.bar,.card,.qbtns {min-width:0;max-width:100%}
    .ctrl-row input,.ctrl-row select,.bar input,.bar select {max-width:100%}
    .slip-tabs {flex-wrap:wrap}
    #desk-links button {font-size:13px;padding:8px}
  }
  @media(max-width:440px){
    #hdr-bal-btn:not(.hidden) {display:none}
    .slip-panel .bar-row {flex-wrap:wrap}
    .topbar-in,.top-right {gap:5px}
  }
  @media(max-width:370px){
    .gm-line {padding:9px 6px;font-size:13px}
    .gm-line>:nth-child(n+3):before {font-size:10px}
    #gm-sports button {padding:0 4px}
    #mob-nav .mn-btn {font-size:10px}
  }

</style>
</head>
<body>


<header class="topbar">
  <div class="topbar-in">
    <button class="brand" onclick="showTab('picks')" aria-label="Edge home"><svg width="26" height="26" viewBox="0 0 28 28" fill="currentColor" aria-hidden="true"><path d="M6 3h21l-4 6H2zm-2 9h17l-4 5H1zm1 8h20l-4 6H1z"/></svg>Edge</button>
    <nav class="nav-tabs" aria-label="Main">
      <button id="nt-picks" class="ntab active" onclick="showTab('picks')"><span>Plays</span><span id="bv-cnt" class="ntab-cnt">0</span></button>
      <button id="nt-games" class="ntab" onclick="showTab('games')"><span>Games</span></button>
      <button id="nt-gamenight" class="ntab" onclick="showTab('gamenight')"><span>Props &amp; SGP</span></button>
      <button id="nt-proj" class="ntab" onclick="showTab('proj')"><span>Projections</span><span id="pr-cnt" class="ntab-cnt">0</span></button>
      <button id="nt-trade" class="ntab" onclick="showTab('trade')"><span>Trade</span></button>
      <button id="nt-paper" class="ntab" onclick="showTab('paper')"><span>Model Records</span><span id="pt-cnt" class="ntab-cnt">0</span></button>
      <button id="nt-record" class="ntab" onclick="showTab('record')"><span>Tracking</span></button>
      <button id="nt-account" class="ntab" onclick="showTab('account')"><span>Account</span><span id="acct-pos-cnt" class="ntab-cnt">0</span></button>
    </nav>
    <div class="top-right">
      <button id="btn-refresh-scan" class="qbtn" onclick="triggerRefreshScan()" title="Run live read-only scan across all 4 sports + NFL props">&#8635; Refresh</button>
      <span id="trade-mode-pill" class="pill hidden">DRY-RUN</span>
      <button id="hdr-bal-btn" class="bal-pill hidden" onclick="showTab('account')">
        <span style="color:var(--muted);font-weight:500;">Avail</span>
        <span id="hdr-bal-val" class="pos">$0.00</span>
      </button>
      <details id="edge-menu">
        <summary aria-label="More tools"><svg width="20" height="20" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="2"><circle cx="12" cy="5" r="1.5"/><circle cx="12" cy="12" r="1.5"/><circle cx="12" cy="19" r="1.5"/></svg></summary>
        <div id="edge-links">
          <small>Other Desks</small>
          <button id="nt-books" onclick="showTab('books')">Pinnacle Edge (No API Credits) (<span id="be-cnt">0</span>)</button>
          <button id="menu-claude" onclick="showTab('claude')">Claude (<span id="cv-cnt">0</span>)</button>
          <button id="nt-mm" onclick="showTab('mm')">Market Maker (<span id="mm-cnt">0</span>)</button>
          <small>Research &amp; App</small>
          <button onclick="showTab('paper')">Model Plays &amp; Records</button>
          <button onclick="showTab('record')">Model Tracking &amp; Results</button>
          <button id="nt-arena" onclick="showTab('arena')">Model Arena / Research Archive (<span id="ar-cnt">0</span>)</button>
          <button id="btn-install-pwa" class="hidden" onclick="installPwaApp()">Install Edge App</button>
          <span id="updated-pill" class="pill">Live</span>
        </div>
      </details>
    </div>
  </div>
</header>

<div class="wrap">
<section id="tab-games" class="hidden">
  <div id="gm-tools">
    <div class="gm-title"><h1>Games <span id="gm-count"></span></h1>
      <div class="gm-inputs">
        <label class="gm-search"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="10" cy="10" r="7"/><path d="M15 15l6 6"/></svg><input id="gm-find" type="search" placeholder="Find a team" aria-label="Find a team" oninput="drawGames()"></label>
        <select id="gm-date" aria-label="Game date" onchange="drawGames()"><option value="">All dates</option></select>
      </div>
    </div>
    <div class="gm-controls">
      <div id="gm-sports" role="group" aria-label="Sport"></div>
      <div class="gm-right"><select id="gm-sort" aria-label="Sort games" onchange="drawGames()"><option value="time">Start time</option><option value="edge">Highest edge</option></select>
      <div id="gm-toggle"></div></div>
    </div>
  </div>
  <div id="gm-detail" hidden></div>
  <div id="gm-message" role="status">Loading games…</div>
  <div id="gm-board"></div>
  <details class="gm-note"><summary>How prices and forecasts work</summary>
    <p>Codex, Antigravity and standalone Claude each forecast the same lines before filtering plays. The combined forecast is their simple average. New runs can differ from saved forecasts. A missing model leaves the average blank.</p>
    <p>Price is the snapshot ask. Edge is the combined probability minus that ask, in percentage points before fees. A dash means unavailable. The book shows current prices before preview. An asterisk marks the spread or total priced closest to even when the feed has no main-line label.</p>
    <p>Times use your device’s time zone. The board refreshes about every 10 minutes. Spreads and totals exclude pushes.</p>
  </details>
</section>
<section id="tab-results" class="hidden">
  <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:10px 14px;">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <b style="font-size:15px;">3-Model Forward Results</b>
      <span class="pill">Matched Forecast Brier</span>
    </div>
    <div class="sub-pills">
      <button onclick="showTab('record')">Model Tracking</button>
      <button class="active" onclick="showTab('results')">3-Model Results</button>
      <button onclick="showTab('arena')">Model Arena</button>
    </div>
  </div>
  <div class="card">
    <h2>Matched Forecasts (Codex · Antigravity · Claude)</h2>
    <div id="gm-scores"></div>
    <p class="gm-note" style="padding:10px 0 0;">The Brier score measures probability error (lower is better). Only the last complete pregame forecast counts. Ties and pushes are excluded.</p>
  </div>
</section>
<nav id="desk-links" aria-label="Trading desks">
  <button id="dl-combined" onclick="showTab('combined')">Combined (3 Models)</button>
  <button id="dl-picks" class="active" onclick="showTab('picks')">Antigravity</button>
  <button id="dl-claude" onclick="showTab('claude')">Claude</button>
  <button id="dl-codex" onclick="showTab('codex')">Codex</button>
  <button id="dl-mm" onclick="showTab('mm')">Market Maker</button>
</nav>

  <!-- TAB 1: TRADING DESK (UNIFIED MODEL PLAYS / CLAUDE / PINNACLE EDGE + SHARED BET SLIP) -->
  <section id="tab-picks">
    <section id="cx-paper" hidden>
      <style>
        #cx-paper{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:16px;margin:0 0 18px;font-variant-numeric:tabular-nums}
        #cx-paper .cxbar{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
        #cx-paper h2{margin:0;font-size:20px}
        #cx-paper .cxfilters{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}
        #cx-paper select,#cx-paper button{min-height:34px;font-size:13px}
        #cx-record{font-size:16px;font-weight:650;margin:12px 0}
        #cx-list{max-height:62vh;overflow:auto}
        #cx-list article{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1.5fr) 1fr 1fr 1fr 1fr;align-items:center;gap:10px;border-top:1px solid var(--border);padding:12px 4px;font-size:14px}
        #cx-list small{display:block;font-size:12px;margin-top:3px;opacity:.78}
        #cx-list article div{overflow-wrap:anywhere}
        @media(max-width:720px){#cx-paper{padding:10px}#cx-list article{grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;font-size:13px}#cx-list article div:nth-child(-n+2){grid-column:span 2}}
      </style>
      <div class="cxbar"><h2>Codex · Official paper plays</h2><button class="qbtn" onclick="loadPaperTracking(true)">Refresh results</button></div>
      <div class="cxfilters">
        <select aria-label="Play group" id="cx-group" onchange="drawCxPaper()"><option value="all">All issued plays</option><option value="first">Original 69</option></select>
        <select aria-label="Record quality" id="cx-quality" onchange="drawCxPaper()"><option value="">All records</option><option value="verified">Verified pregame</option><option value="flagged">Flagged</option></select>
        <select aria-label="Paper sport" id="cx-sport" onchange="drawCxPaper()"><option value="">All sports</option><option>NHL</option><option>NBA</option><option>NCAAB</option></select>
        <select aria-label="Paper result" id="cx-status" onchange="drawCxPaper()"><option value="">All results</option><option>Pending</option><option>Settled</option><option>Won</option><option>Lost</option><option>Push</option><option>Void</option><option>Withdrawn</option></select>
        <select aria-label="Paper market" id="cx-market" onchange="drawCxPaper()"><option value="">All markets</option><option>ML</option><option>SPREAD</option><option>TOTAL</option></select>
      </div>
      <div id="cx-record" aria-live="polite">Loading recorded plays…</div>
      <div id="cx-asof" class="sub"></div>
      <div id="cx-list"></div>
      <p class="sub">Original prices and estimated edge after fees · $10 paper stake per play · All times UTC. All records includes flagged plays. Choose Verified pregame for the strict scorecard. Withdrawals remain tracked through settlement. No real orders.</p>
    </section>

    <div class="desk-grid">
      <!-- LEFT: CLEAN RANKED PLAYS -->
      <div class="desk-left">
        <section id="cx-focus" hidden style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:12px;margin-bottom:10px">
          <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px">
            <b>Codex vs. market</b>
            <select id="cx-kind" aria-label="Game market" onchange="renderBestValue()">
              <option value="">All main lines</option><option value="ML">Moneylines</option><option value="SPREAD">Spreads</option><option value="TOTAL">Totals</option>
            </select>
          </div>
          <div id="cx-performance" style="margin-top:8px"></div>
          <details id="cx-nfl" style="margin-top:10px" ontoggle="if(this.open)cxNFL()">
            <summary style="cursor:pointer;font-size:14px;font-weight:600">NFL moneylines · season results</summary>
            <div style="display:flex;gap:5px;flex-wrap:wrap;margin:10px 0">
              <select aria-label="NFL price source" id="cx-nfl-source" onchange="cxNFL(true)"><option value="Kalshi">Kalshi quotes</option><option value="PM prints">Polymarket trades</option><option value="Sportsbook">Sportsbook odds</option></select>
              <select aria-label="NFL model" id="cx-nfl-model" onchange="cxNFL()"><option value="ensemble">60% Codex + 40% form</option><option value="codex">Codex</option><option value="form">Team form</option><option value="elo">Elo</option><option value="agreement">Agreement</option><option value="correction">Market correction</option></select>
            </div>
            <div id="cx-nfl-out" role="status"></div>
            <div class="sub" id="cx-nfl-info"></div>
            <div style="margin-top:8px;font-weight:600">Forward test · Polymarket US</div>
            <div class="sub" id="cx-nfl-live"></div>
          </details>
          <details id="cx-history" style="margin-top:10px" ontoggle="if(this.open)cxHistory()">
            <summary style="cursor:pointer;font-size:14px;font-weight:600">Historical backtests · 5 sports · 10 models</summary>
            <div style="display:flex;flex-wrap:wrap;gap:6px;margin:10px 0">
              <select id="cx-h-sport" aria-label="Backtest sport" onchange="cxHistory()">
                <option value="ALL">All sports</option><option selected>NFL</option><option>NCAAF</option><option>NBA</option><option>NHL</option><option>NCAAB</option>
              </select>
              <select id="cx-h-source" aria-label="Backtest venue" onchange="cxHistory()"><option>PM prints</option><option>Kalshi quotes</option></select>
              <select id="cx-h-method" aria-label="Backtest method" onchange="cxHistory()"><option value="worker">Codex</option><option value="hybrid">Score hybrid</option><option value="ridge">Score ridge</option><option value="agreement">Agreement</option><option value="anchor">30% hybrid</option><option value="adaptive">Fitted blend</option><option value="residual">Market correction</option><option value="blend">20% Codex blend</option><option value="learned">Rolling calibration</option><option value="archived">Archived Codex</option></select>
              <select id="cx-h-phase" aria-label="Backtest period" onchange="cxHistory()"><option value="later">Later dates</option><option value="early">Earlier dates</option><option value="all">All dates</option></select>
            </div>
            <div id="cx-h-output" role="status"></div>
            <div class="sub" id="cx-h-note"></div>
            <details style="margin-top:10px" ontoggle="if(this.open)cxHistory()">
              <summary style="cursor:pointer">Compare models by market</summary>
              <select style="margin:8px 0" id="cx-h-kind" aria-label="Market to compare" onchange="cxHistory()"><option value="ml">Moneyline</option><option value="spread">Spread</option><option value="total">Total</option></select>
              <div id="cx-h-compare"></div>
              <div class="sub">Both periods shown for the selected sport and source. Counts and 3¢ stress use later dates. A dash means no priced picks. Models share games. Positive returns can reflect chance.</div>
            </details>
          </details>
          <details class="sub" style="margin-top:6px"><summary>How to read these results</summary>
            Lower Brier scores mean better probabilities. Each game uses the last matched pregame forecast and the midpoint of its two-sided quote. ROI assumes one contract at the ask plus the rounded gross API fee when the estimated gap is at least two percentage points. No rebates or guaranteed fills. Ties, pushes and unusable quotes are excluded. Early results can change quickly.
          </details>
        </section>
        <!-- OFFICIAL SINGLE-SOURCE PLAYS BOARD (DASHBOARD-INTEGRITY-01) -->
        <section id="official-plays-card" class="card" style="padding:12px 14px;display:grid;gap:10px;border:1px solid #2b4263;">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <b style="font-size:15px;">Official Model Plays &amp; 1-Agent-1-Vote Consensus</b>
              <span class="pill live">SINGLE SOURCE OF TRUTH</span>
              <span class="pill" style="border-color:#3fb950;color:#3fb950;">AUTO-TRADING OFF (0 BOTS)</span>
              <span id="op-updated-pill" class="sub" style="font-size:11.5px;">Loading registered primary models&hellip;</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
              <button class="qbtn" onclick="loadOfficialPlays(true)">&#8635; Refresh Official Plays</button>
              <button class="qbtn" onclick="showTab('paper')">View All-Time Records &rarr;</button>
            </div>
          </div>

          <div class="sub" style="background:rgba(16,30,48,0.72);border:1px solid #263c5a;border-radius:8px;padding:7px 10px;font-size:11.5px;line-height:1.45;">
            <b>Honest Pricing &amp; Model Integrity:</b> Default Net EV uses immediate executable <code>bestAsk</code> (<code>1 &minus; bestBid</code> for NO) plus <b>full gross official API fees</b> (<code>ceil(6.95 &times; p &times; (1&minus;p))/100</code>). The 70% API promotional rebate expires <b>Dec 31, 2026</b>, applies to API taker fills only (not mobile app or maker bids), and is <b>excluded</b> from default Net EV. Unfilled resting bids are displayed separately and never treated as immediately executable. Only registered <code>PRIMARY_ACTIVE</code> models vote (max 1 vote per agent; zero silent fallback to legacy clones).
          </div>

          <div class="ctrl-row" style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
            <select id="op-agent" onchange="renderOfficialPlays()" aria-label="Filter by agent">
              <option value="ALL">All Agents / Consensus</option>
              <option value="CONSENSUS2">Multi-Agent Consensus (2+ Votes)</option>
              <option value="antigravity">Antigravity Active</option>
              <option value="claude">Claude Active</option>
              <option value="codex">Codex Active</option>
            </select>
            <select id="op-sport" onchange="renderOfficialPlays()" aria-label="Filter by sport">
              <option value="ALL">All Sports</option>
              <option value="NFL">NFL</option>
              <option value="NBA">NBA</option>
              <option value="NHL">NHL</option>
              <option value="NCAAB">NCAAB</option>
              <option value="NCAAF">NCAAF</option>
            </select>
            <select id="op-market" onchange="renderOfficialPlays()" aria-label="Filter by market">
              <option value="ALL">All Markets</option>
              <option value="ML">Moneyline (ML)</option>
              <option value="SPREAD">Spread</option>
              <option value="TOTAL">Total</option>
            </select>
            <select id="op-model" onchange="renderOfficialPlays()" aria-label="Filter by model version">
              <option value="ALL">All Registered Versions</option>
            </select>
            <select id="op-min-ev" onchange="renderOfficialPlays()" aria-label="Minimum net EV">
              <option value="-999">Min Net EV: Any</option>
              <option value="0" selected>Min Net EV: &ge; 0.0%</option>
              <option value="0.02">Min Net EV: &ge; +2.0%</option>
              <option value="0.05">Min Net EV: &ge; +5.0%</option>
              <option value="0.10">Min Net EV: &ge; +10.0%</option>
            </select>
            <select id="op-val" onchange="renderOfficialPlays()" aria-label="Validation status">
              <option value="ALL">All Validation Tiers</option>
              <option value="EXPERIMENTAL">Experimental</option>
              <option value="VALIDATED">Validated Only</option>
              <option value="UNAVAILABLE">Unavailable Models</option>
            </select>
            <input id="op-search" type="text" placeholder="Search team / matchup..." oninput="renderOfficialPlays()" style="width:155px;"/>
            <span id="op-shown-cnt" class="sub" style="font-size:11.5px;margin-left:auto;"></span>
          </div>

          <div id="op-summary-kpis" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;"></div>

          <div class="scroll" style="max-height:620px;overflow:auto;">
            <table id="op-tbl-plays" style="width:100%;font-size:12px;"></table>
          </div>
        </section>

        <details id="legacy-desk-drawer" style="margin-top:6px;">
          <summary style="cursor:pointer;font-size:12.5px;font-weight:700;color:var(--muted);padding:6px 10px;background:var(--surface);border:1px solid var(--border);border-radius:8px;">
            Legacy Comparison Desk &amp; Historical Archive (Deprecated Clones &mdash; Not Used for Official Plays)
          </summary>
          <div style="margin-top:8px;display:grid;gap:8px;">
        <div id="mode-banner" class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:8px 12px;font-size:12px;">
          <span id="mode-banner-txt"><b>Model Plays</b> &mdash; Edge = Model Win % &minus; Price you pay. Click any column header to sort or any row for full math.</span>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <div class="seg-toggle" title="Switch displayed price & edge between resting Maker bid ($0 fee) and instant Fill Now (Ask + net API fee)">
              <button id="pm-btn-bid" class="seg-btn active" onclick="setPriceMode('bid')">At my bid</button>
              <button id="pm-btn-now" class="seg-btn" onclick="setPriceMode('now')">Fill now</button>
            </div>
            <button id="btn-scan-books" class="qbtn active hidden" onclick="triggerBookScan()" title="Fast live Pinnacle / Book Scanner sweep (zero model)">&#8635; Scan Pinnacle</button>
          </div>
        </div>

        <div class="bar">
          <div id="sport-hub-tabs" class="sport-pills"></div>
          <div class="ctrl-row">
            <select id="bv-scope" onchange="setBvScope(this.value)">
              <option value="ALL">All Tracked Plays</option>
              <option value="GOLD">&#9733; Gold Only (Model + Sharp)</option>
              <option value="PURE">Pure Model +EV Only</option>
            </select>
            <button id="btn-best-only" class="qbtn hidden" onclick="toggleBestOnly()">+ Include Other Books</button>
            <select id="bv-date" onchange="renderBestValue()">
              <option value="ALL">All Days</option>
            </select>
            <select id="bv-group" onchange="setGroupBy(this.value)" title="Group rows by sport or game day">
              <option value="none">No Grouping</option>
              <option value="sport">Group by Sport</option>
              <option value="day">Group by Day</option>
            </select>
            <div class="min-edge-wrap" title="Filter plays by minimum edge in active pricing mode">
              <span>Min Edge</span>
              <input id="bv-min-edge" type="range" min="0" max="15" step="0.5" value="0" oninput="setMinEdge(this.value)"/>
              <b id="bv-min-edge-v" style="color:var(--txt);min-width:34px;text-align:right;">0.0%</b>
            </div>
            <input id="bv-search" type="text" placeholder="Search team or player..." oninput="renderBestValue()" style="width:140px;"/>
            <select id="bv-limit" onchange="setBoardLimit(this.value)">
              <option value="8">Show Top 8</option>
              <option value="20" selected>Show Top 20</option>
              <option value="50">Show Top 50</option>
              <option value="999">Show All</option>
            </select>
          </div>
        </div>

        <div class="board-card">
          <div class="pick-head">
            <div id="col-title-hdr" class="sort-th" onclick="toggleSort('start')" title="Sort by game start time">Play / Start <span class="s-arr" data-col="start"></span></div>
            <div id="col-proj-hdr" class="sort-th r" onclick="toggleSort('proj_gap')" title="Sort by projection gap vs market line">Projection <span class="s-arr" data-col="proj_gap"></span></div>
            <div id="col-px-hdr" class="sort-th r" onclick="toggleSort('price')" title="Sort by price you pay">Bid <span class="s-arr" data-col="price"></span></div>
            <div id="col-fair-hdr" class="sort-th r" onclick="toggleSort('fair')" title="Sort by model win probability">Model % <span class="s-arr" data-col="fair"></span></div>
            <div id="col-edge-hdr" class="sort-th r active" onclick="toggleSort('edge')" title="Sort by edge = Model % minus Price">Edge (at my bid) <span class="s-arr" data-col="edge">▼</span></div>
            <div id="col-pin-hdr" class="sort-th r" onclick="toggleSort('pin_edge')" title="Sort by Pinnacle edge vs active price">Pin Edge <span class="s-arr" data-col="pin_edge"></span></div>
            <div id="col-liq-hdr" class="sort-th r" onclick="toggleSort('liquidity')" title="Sort by market traded volume / liquidity">Liquidity <span class="s-arr" data-col="liquidity"></span></div>
            <div style="text-align:center;">Action</div>
          </div>
          <div id="picks-list"><div class="cv-loading" id="board-loading">Loading live prices and plays&hellip; this takes a few seconds.</div></div>
          <div id="show-more-bar" class="show-more-bar hidden"></div>
        </div>

        <div class="bar" style="font-size:11.5px;color:var(--dim);">
          <span>Legacy desk reference only. Live Polymarket US BBO (<code>bestAsk</code> YES / <code>1 &minus; bestBid</code> NO). Official gross API taker fee: <code>ceil(6.95 &times; p &times; (1&minus;p))/100</code>; Maker bids: $0 fee only when passively filled (not immediately executable).</span>
        </div>
          </div>
        </details>
      </div>

      <!-- RIGHT: STICKY INTERACTIVE BET SLIP -->
      <aside class="slip-panel">
        <div class="bar-row">
          <div>
            <div style="font-size:15px;font-weight:800;">Bet Slip</div>
            <div id="slip-bp-note" class="sub" style="font-size:11.5px;">Click + Bet on plays to build tickets</div>
          </div>
          <div class="qbtns">
            <button class="qbtn" onclick="quickPickTop(4)">Top 4</button>
            <button class="qbtn" onclick="clearSlip()">Clear (<span id="slip-cnt">0</span>)</button>
          </div>
        </div>

        <details id="mkt-lookup-box" style="background:var(--bg);border:1px solid var(--border);border-radius:9px;padding:7px 9px;">
          <summary style="cursor:pointer;font-size:11.5px;font-weight:700;color:var(--blue);list-style:none;">+ Find Any Polymarket Player / Market</summary>
          <div style="display:grid;gap:6px;margin-top:7px;">
            <div style="display:flex;gap:5px;">
              <input id="mkt-q" type="text" placeholder="e.g. Tuten, PPR, Chiefs..." style="flex:1;min-width:0;" onkeydown="if(event.key==='Enter') searchLiveMarkets()"/>
              <button class="qbtn active" onclick="searchLiveMarkets()">Go</button>
            </div>
            <div id="mkt-q-res" style="display:grid;gap:5px;max-height:175px;overflow-y:auto;font-size:11.5px;color:var(--muted);"></div>
          </div>
        </details>

        <div class="slip-tabs">
          <button id="st-straight" class="slip-tab active" onclick="switchSlipTab('straight')">Straight (<span id="st-straight-cnt">0</span>)</button>
          <button id="st-parlay" class="slip-tab" onclick="switchSlipTab('parlay')">Parlay</button>
          <button id="st-rr" class="slip-tab" onclick="switchSlipTab('rr')">Round Robin</button>
          <button id="st-ladder" class="slip-tab" onclick="switchSlipTab('ladder')">Ladder</button>
        </div>

        <!-- STRAIGHT -->
        <div id="slip-straight-body" style="display:grid;gap:9px;">
          <div class="m-box" style="display:grid;gap:7px;">
            <div class="bar-row" style="font-size:11.5px;">
              <label style="display:flex;align-items:center;gap:4px;color:var(--muted);">Budget $
                <input id="slate-budget" type="number" min="25" step="25" style="width:74px;" placeholder="Avail" oninput="renderBetSlip()"/>
              </label>
              <label style="display:flex;align-items:center;gap:4px;color:var(--muted);">Min/Bet $
                <input id="slate-min-bet" type="number" value="50" min="5" step="10" style="width:56px;" oninput="renderBestValue()"/>
              </label>
            </div>
            <div class="bar-row">
              <div class="qbtns">
                <button class="qbtn" onclick="setAllStakes(50)">$50</button>
                <button class="qbtn" onclick="setAllStakes(75)">$75</button>
                <button class="qbtn" onclick="setAllStakes(100)">$100</button>
              </div>
              <div class="qbtns">
                <button class="qbtn" onclick="autoSplitCustomStakes('ev')">EV Split</button>
                <button class="qbtn" onclick="autoSplitCustomStakes('equal')">Equal</button>
              </div>
            </div>
            <select id="slate-style" style="width:100%;" onchange="setPriceMode(this.value==='ioc'?'now':'bid', true)">
              <option value="split">Split 50/50 (50% IOC + 50% $0 Maker)</option>
              <option value="maker" selected>At my bid — Maker Limit (GTC &bull; $0 Fee)</option>
              <option value="ioc">Fill now — Instant Fill (IOC &bull; 70% API Rebate)</option>
            </select>
          </div>
          <div id="straight-items" style="display:grid;gap:7px;"></div>
          <div id="straight-summary" class="m-box"></div>
          <button id="btn-preview-straight" class="btn-primary" style="width:100%;" onclick="previewStraightSlip()">Preview &amp; Place Bets &rarr;</button>
        </div>

        <!-- PARLAY -->
        <div id="slip-parlay-body" class="hidden" style="display:grid;gap:9px;">
          <div class="bar-row">
            <b style="font-size:12.5px;">Parlay / Combo Builder</b>
            <div class="qbtns">
              <button class="qbtn" onclick="quickPickTop(2)">Top 2</button>
              <button class="qbtn" onclick="quickPickTop(3)">Top 3</button>
              <button class="qbtn" onclick="quickPickTop(4)">Top 4</button>
            </div>
          </div>
          <div id="parlay-legs-list" style="display:grid;gap:5px;"></div>
          <div class="bar-row" style="font-size:12px;">
            <label style="display:flex;align-items:center;gap:6px;color:var(--muted);">Stake $
              <input id="parlay-stake" type="number" value="50" min="1" step="10" style="width:84px;" oninput="renderBetSlip()"/>
            </label>
            <span id="parlay-leg-badge" class="badge b-a">0 Legs</span>
          </div>
          <div id="parlay-metrics" class="m-grid"></div>
          <div id="parlay-corr-warn" class="m-box hidden" style="border-color:rgba(245,158,11,0.45);color:#fcd34d;font-size:11.5px;"></div>
          <button id="btn-parlay-rfq" class="btn-primary" style="width:100%;" onclick="requestParlayQuote()">Get Live Polymarket Combo Quote &rarr;</button>
          <button id="btn-parlay-straight" class="btn-secondary" style="width:100%;" onclick="previewParlayAsStraight()">Or Place Legs as $0-Fee Straight Makers &rarr;</button>
        </div>

        <!-- ROUND ROBIN -->
        <div id="slip-rr-body" class="hidden" style="display:grid;gap:9px;">
          <div class="bar-row">
            <b style="font-size:12.5px;">Round Robin</b>
            <div class="qbtns">
              <button class="qbtn" onclick="quickPickTop(3)">Top 3</button>
              <button class="qbtn" onclick="quickPickTop(4)">Top 4</button>
              <button class="qbtn" onclick="quickPickTop(5)">Top 5</button>
            </div>
          </div>
          <div class="bar-row" style="font-size:12px;">
            <div class="qbtns">
              <button id="rr-m-2" class="qbtn active" onclick="setRRMode('2')">By 2s</button>
              <button id="rr-m-3" class="qbtn" onclick="setRRMode('3')">By 3s</button>
              <button id="rr-m-23" class="qbtn" onclick="setRRMode('23')">2s &amp; 3s</button>
            </div>
            <label style="display:flex;align-items:center;gap:4px;color:var(--muted);">$/Combo
              <input id="rr-stake" type="number" value="25" min="1" step="5" style="width:66px;" oninput="renderBetSlip()"/>
            </label>
          </div>
          <div id="rr-summary" class="m-grid"></div>
          <div id="rr-scenarios" class="m-box" style="font-size:11.5px;"></div>
          <div id="rr-combos-list" class="m-box" style="max-height:160px;overflow-y:auto;font-size:11.5px;"></div>
          <button id="btn-rr-rfq" class="btn-primary" style="width:100%;" onclick="requestRoundRobinQuotes()">Get Live Quotes for Combos &rarr;</button>
          <button id="btn-rr-straight" class="btn-secondary" style="width:100%;" onclick="previewRRAsStraight()">Or Place Legs as $0-Fee Straight Makers &rarr;</button>
        </div>

        <!-- LADDER -->
        <div id="slip-ladder-body" class="hidden" style="display:grid;gap:9px;">
          <div class="bar-row">
            <b style="font-size:12.5px;">Ladder Tool</b>
            <div class="qbtns">
              <button id="lad-m-price" class="qbtn active" onclick="setLadderMode('price')">Price Entry</button>
              <button id="lad-m-prop" class="qbtn" onclick="setLadderMode('prop')">NFL Prop Alt-Lines</button>
            </div>
          </div>
          <div id="ladder-price-pane" style="display:grid;gap:8px;">
            <select id="lad-play" style="width:100%;" onchange="renderLadderTool()"></select>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;font-size:11.5px;">
              <label style="display:grid;gap:3px;color:var(--muted);">Budget ($)
                <input id="lad-budget" type="number" value="150" min="10" step="25" oninput="renderLadderTool()"/>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Rungs
                <select id="lad-rungs" onchange="renderLadderTool()">
                  <option value="2">2 Rungs</option>
                  <option value="3">3 Rungs</option>
                  <option value="4" selected>4 Rungs</option>
                  <option value="5">5 Rungs</option>
                  <option value="6">6 Rungs</option>
                </select>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Step
                <select id="lad-step" onchange="renderLadderTool()">
                  <option value="1" selected>1c step</option>
                  <option value="2">2c step</option>
                  <option value="3">3c step</option>
                </select>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Weight
                <select id="lad-curve" onchange="renderLadderTool()">
                  <option value="front" selected>Front-Loaded</option>
                  <option value="equal">Equal</option>
                  <option value="back">Dip-Weighted</option>
                </select>
              </label>
            </div>
            <div id="lad-price-preview" class="m-box" style="font-size:11.5px;"></div>
            <button id="btn-lad-price" class="btn-primary" style="width:100%;" onclick="previewPriceLadder()">Preview &amp; Place Maker Rungs &rarr;</button>
          </div>
          <div id="ladder-prop-pane" class="hidden" style="display:grid;gap:8px;">
            <select id="lad-prop-group" style="width:100%;" onchange="renderPropLadderPane()"></select>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;font-size:11.5px;">
              <label style="display:grid;gap:3px;color:var(--muted);">Budget ($)
                <input id="lad-prop-budget" type="number" value="150" min="10" step="25" oninput="renderPropLadderPane()"/>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Curve
                <select id="lad-prop-curve" onchange="renderPropLadderPane()">
                  <option value="front" selected>Safe-Heavy</option>
                  <option value="equal">Equal</option>
                  <option value="back">Longshot-Heavy</option>
                </select>
              </label>
            </div>
            <div id="lad-prop-preview" class="m-box" style="font-size:11.5px;"></div>
            <button id="btn-lad-prop" class="btn-primary" style="width:100%;" onclick="previewPropLadder()">Preview &amp; Place Prop Ladder &rarr;</button>
          </div>
        </div>
      </aside>
    </div>
  </section>

  <!-- TAB MM: QUANT MARKET MAKER V2 (CORRELATED FACTOR RISK + 2-LEVEL LADDER + FUTURES COHERENCE + HOSTILE STRESS) -->
  <section id="tab-mm" class="hidden" style="display:grid;gap:14px;">
    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:10px 14px;font-size:12px;">
      <span>
        <b>Quant Market Maker v2 ($0 Maker Fee &bull; Post-Only GTC)</b> &mdash;
        <span class="pos">2-Sided Spread</span> + <span class="blue">Directional Maker</span> with correlated factor skew (<code>r = p &minus; &lambda;<sub>I</sub>I &minus; &lambda;<sub>C</sub>C</code>), 2-level liquidity ladders, cross-book dispersion &amp; Sum-to-1 futures coherence.
        <span id="mm-meta-txt" style="color:var(--muted);margin-left:6px;"></span>
      </span>
      <button id="btn-scan-mm" class="qbtn active" onclick="triggerMmScan()" title="Run read-only multi-universe Market-Maker scan & shadow simulator tick">&#8635; Scan Maker Books</button>
    </div>

    <div id="mm-shadow-kpis" class="kpi-grid"></div>
    <div id="mm-factor-bar" class="card hidden" style="padding:10px 14px;"></div>

    <div class="bar">
      <div class="sport-pills" id="mm-univ-tabs">
        <button class="sp-btn active" onclick="setMmUniverse('ALL', this)">All Universes</button>
        <button class="sp-btn" onclick="setMmUniverse('GAMES_ALTS', this)">Games &amp; Alts</button>
        <button class="sp-btn" onclick="setMmUniverse('NFL_PROPS', this)">NFL Props</button>
        <button class="sp-btn" onclick="setMmUniverse('FUTURES_AWARDS', this)">Futures &amp; Awards</button>
      </div>
      <div class="ctrl-row">
        <select id="mm-mode" onchange="renderMarketMaker()">
          <option value="ALL">All Strategies</option>
          <option value="TWO_SIDED_SPREAD">2-Sided Spread Capture</option>
          <option value="DIRECTIONAL_MAKER">Directional +EV Maker</option>
        </select>
        <select id="mm-tox" onchange="renderMarketMaker()">
          <option value="50" selected>Safe Only (Tox &lt; 50)</option>
          <option value="69">Include Caution (&lt; 70)</option>
        </select>
        <select id="mm-book-filter" onchange="renderMarketMaker()" title="Hide unverified/unanchored or paper-thin ghost books">
          <option value="REAL" selected>Real Books Only (Hide Ghost)</option>
          <option value="ALL">Show All (Incl. Unverified)</option>
        </select>
        <select id="mm-ladder-mode" onchange="renderMarketMaker()" title="1-Level quotes full leg at touch; 2-Level splits 25% L1 (touch) + 75% L2 (1–2 ticks deeper)">
          <option value="1level" selected>1-Level Touch (Equal Qty)</option>
          <option value="2level">2-Level Ladder (25/75%)</option>
        </select>
        <label style="display:flex;align-items:center;gap:4px;font-size:12px;color:var(--muted);" title="Total budget for a 2-sided pair (sized in equal contracts across YES & NO) or single directional leg">Budget $
          <input id="mm-leg-usd" type="number" value="100" min="10" step="10" style="width:68px;" oninput="renderMarketMaker()"/>
        </label>
        <input id="mm-search" type="text" placeholder="Search team, player, award..." oninput="renderMarketMaker()" style="width:160px;"/>
      </div>
    </div>

    <div class="card" style="padding:0;overflow:hidden;">
      <div class="scroll" style="max-height:560px;">
        <table id="mm-quotes-tbl"></table>
      </div>
    </div>

    <details class="hood">
      <summary><span>Shadow MM Multi-Horizon Markouts, Hostile Stress Test &amp; Fill Log</span><span id="mm-shadow-badge" class="pill">0 fills</span></summary>
      <div id="mm-horizons-bar" style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;font-size:12px;"></div>
      <div class="sub" style="margin-bottom:10px;">
        Conservative fill model with queue hysteresis (never churns resting quotes for &lt;0.5c moves). Rewards eligibility is tagged separately and excluded from raw quoting PnL &amp; the Hostile Go/No-Go Stress Test ($0 rewards, 2x adverse markout, &minus;0.5c queue haircut).
      </div>
      <div class="scroll" style="max-height:340px;">
        <table id="mm-shadow-tbl"></table>
      </div>
    </details>
  </section>

  <!-- CLAUDE V1: READ-ONLY MODEL BOARD (no order controls) -->
  <section id="tab-claude" class="hidden" style="display:grid;gap:14px;">
    <div id="cv-note" class="card" style="padding:10px 14px;font-size:12.5px;"></div>
    <details class="board-card" id="cv-d-test"><summary style="padding:12px 16px;cursor:pointer;font-weight:700;">How this model has done in past tests</summary>
      <div style="padding:0 14px 14px;display:grid;gap:10px;"><div id="cv-test" class="kpi-grid"></div><div id="cv-foot" class="sub"></div></div></details>
    <details class="board-card" id="cv-d-maker"><summary style="padding:12px 16px;cursor:pointer;font-weight:700;">Paper maker bids: would they have filled?</summary>
      <div id="cv-maker" style="padding:0 16px 14px;"></div></details>
  </section>

  <!-- TAB TRADE: DIRECT API ORDER DESK (ANY POLYMARKET US MARKET + LIVE ORDER BOOK + 70% REBATE MATH) -->
  <section id="tab-trade" class="hidden" style="display:grid;gap:14px;">
    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:10px 14px;font-size:12px;">
      <span>
        <b>Trade Any Polymarket US Market via API</b> &mdash;
        Flat <span class="pos">0.0695</span> taker fee + <b>70% daily API rebate</b> thru Dec 31, 2026 (<b>~81% cheaper</b> than App Tier 1) &bull; <b>$0 fee</b> Post-Only GTC makers &bull; exact exchange ticks.
      </span>
      <span id="trd-bp-pill" class="pill live">Avail: $0.00</span>
    </div>

    <!-- RESET QUEUE & LOW-ASK WATCH STRIP (HUMAN-CONFIRMED PREFILL ONLY) -->
    <details id="watch-tools"><summary>Reset queue &amp; low-ask watch</summary>
    <div id="rw-panel" class="card" style="display:grid;gap:10px;border-color:rgba(56,189,248,0.35);">
      <div class="bar-row" style="gap:8px;flex-wrap:wrap;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <b style="font-size:14px;">Reset Queue &amp; Low-Ask Watch Strip</b>
          <span id="rw-clock-pill" class="pill">Thu 8:00 AM ET Reopen: &mdash;</span>
          <span id="rw-alert-pill" class="pill hidden"></span>
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <label class="sub" style="display:flex;align-items:center;gap:4px;font-size:11.5px;">
            Auto:
            <select id="rw-poll-sec" onchange="onResetWatchPollChange()" style="padding:3px 6px;font-size:11.5px;">
              <option value="0">Off</option>
              <option value="15" selected>15s</option>
              <option value="5">5s (Reset Live)</option>
            </select>
          </label>
          <label class="sub" style="display:flex;align-items:center;gap:4px;font-size:11.5px;cursor:pointer;" title="Play a short chime when a Low-Ask target hits or a bid queue empties">
            <input id="rw-sound" type="checkbox" onchange="onResetWatchSoundChange()"/> Chime
          </label>
          <button class="qbtn" onclick="addCurrentMarketToResetWatch()" title="Pin whichever market is currently loaded below into this watch strip">+ Watch Loaded</button>
          <button class="qbtn active" onclick="loadResetWatch(true)">&#8635; Refresh</button>
        </div>
      </div>
      <div id="rw-sub" class="sub" style="font-size:11.5px;">
        Monitors live <code>bestBid</code> queue depth &amp; <code>bestAsk</code> offers across your watched Bears markets. Every <b>Thu 6:00&ndash;8:00 AM ET</b> GTC orders clear &mdash; 1-click buttons prefill the ticket below for your review (never auto-submits).
      </div>
      <div id="rw-cards" class="rw-grid">
        <div class="sub">Loading live watched books...</div>
      </div>
    </div>

    </details>
    <div class="desk-grid">
      <!-- LEFT: UNIVERSAL MARKET FINDER + LIVE ORDER BOOK -->
      <div class="desk-left">
        <div class="card" style="display:grid;gap:10px;">
          <div class="bar-row">
            <b>Find a market</b>
            <button class="gm-btn" onclick="document.querySelector('#tab-trade .slip-panel').scrollIntoView()">Go to ticket ↓</button>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <input id="trd-q" type="text" placeholder="Search Bears, Bills, Super Bowl, NBA, NHL, props, or paste exact slug..." style="flex:1;min-width:220px;" onkeydown="if(event.key==='Enter') searchTradeMarkets()"/>
            <select id="trd-sport">
              <option value="ALL">All Markets</option>
              <option value="NFL">NFL</option>
              <option value="NBA">NBA</option>
              <option value="NHL">NHL</option>
              <option value="NCAAB">NCAAB</option>
            </select>
            <button class="btn-primary" style="padding:7px 14px;" onclick="searchTradeMarkets()">Search</button>
          </div>
          <div id="trd-search-res" class="scroll" style="max-height:220px;display:grid;gap:6px;">
            <div class="sub">Search by team, player, future or market slug.</div>
          </div>
        </div>

        <div class="card" style="display:grid;gap:10px;">
          <div class="bar-row">
            <div>
              <b id="trd-book-title" style="font-size:14px;">Live order book</b>
              <div id="trd-book-sub" class="sub">Select a market above to inspect live bids, asks, queue ahead, and tick size.</div>
            </div>
            <button id="btn-trd-refresh" class="qbtn hidden" onclick="refreshTradeBook()">&#8635; Refresh Book</button>
          </div>
          <div id="trd-book-meta" style="display:flex;gap:8px;flex-wrap:wrap;"></div>
          <div id="trd-book-grid" class="two-col">
            <div class="sub">No market loaded yet.</div>
          </div>
          <div style="font-size:11.5px;color:var(--amber);background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.3);border-radius:8px;padding:7px 10px;">
            <b>Queue Tip (Thu Maintenance):</b> Polymarket US cancels all open GTC orders every <b>Thursday 6:00&ndash;8:00 AM ET</b> and reopens books empty at 8:00 AM ET. Re-posting maker bids right after 8:00 AM ET puts you near the front of the queue.
          </div>
        </div>
      </div>

      <!-- RIGHT: DIRECT API ORDER TICKET -->
      <aside class="slip-panel">
        <div class="bar-row">
          <div>
            <div style="font-size:15px;font-weight:800;">API Order Ticket</div>
            <div id="trd-ticket-slug" class="sub" style="font-size:11.5px;">No market selected</div>
          </div>
          <span id="trd-tick-pill" class="pill">Tick: &mdash;</span>
        </div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
          <button id="trd-side-yes" class="qbtn active" style="padding:8px;font-size:13px;" onclick="setTradeSide('YES')">Buy YES</button>
          <button id="trd-side-no" class="qbtn" style="padding:8px;font-size:13px;" onclick="setTradeSide('NO')">Buy NO</button>
        </div>

        <div style="display:grid;gap:6px;">
          <label class="sub" style="font-weight:700;color:var(--txt);">Execution Style</label>
          <select id="trd-style" onchange="onTradeStyleChange()">
            <option value="maker" selected>Post-Only Maker (GTC &bull; $0 Fee)</option>
            <option value="ioc">Fill Now (IOC Limit &bull; 70% API Rebate)</option>
            <option value="split">Split 50/50 (50% IOC Ask + 50% $0 Maker Bid)</option>
          </select>
        </div>

        <div style="display:grid;gap:6px;">
          <div class="bar-row">
            <label class="sub" style="font-weight:700;color:var(--txt);">Limit Price ($ per contract)</label>
            <span id="trd-yes-sent" class="sub" style="font-size:11px;"></span>
          </div>
          <div style="display:flex;gap:6px;align-items:center;">
            <input id="trd-px" type="number" step="0.01" min="0.01" max="0.99" placeholder="0.4125" style="flex:1;font-weight:700;font-size:14px;" oninput="recalcTradeTicket()"/>
            <button class="qbtn" onclick="snapTradePrice('bid')" title="Join current Best Bid (Maker)">Bid</button>
            <button class="qbtn" onclick="snapTradePrice('jump')" title="Improve Best Bid by +1 tick (Front of Queue)">+1 Tick</button>
            <button class="qbtn" onclick="snapTradePrice('ask')" title="Match current Best Ask (Fill Now)">Ask</button>
          </div>
        </div>

        <div style="display:grid;gap:6px;">
          <div class="bar-row">
            <label class="sub" style="font-weight:700;color:var(--txt);">Dollar Stake ($)</label>
            <span id="trd-qty-lbl" class="sub" style="font-weight:700;color:var(--blue);">0 contracts</span>
          </div>
          <input id="trd-usd" type="number" step="5" min="1" value="" placeholder="Enter stake $" style="width:100%;font-weight:700;font-size:14px;" oninput="recalcTradeTicket()"/>
          <div class="qbtns">
            <button class="qbtn" onclick="setTradeUsd(50)">$50</button>
            <button class="qbtn" onclick="setTradeUsd(100)">$100</button>
            <button class="qbtn" onclick="setTradeUsd(250)">$250</button>
            <button class="qbtn" onclick="setTradeUsd(500)">$500</button>
            <button class="qbtn" onclick="setTradeUsd('max')">Max Avail</button>
          </div>
        </div>

        <div id="trd-fee-box" class="m-box" style="display:grid;gap:5px;font-size:12px;">
          <div class="sub">Select a market to see exact API fee, 70% rebate, and savings vs App Tier 1.</div>
        </div>

        <button id="btn-trd-preview" class="btn-primary" style="width:100%;" disabled onclick="previewTradeTicket()">Preview API Order &rarr;</button>
        <div class="sub" style="font-size:11px;text-align:center;">
          Always previews live via <code>POST /v1/order/preview</code> first. Nothing submits until you confirm. <a href="https://docs.polymarket.us/fees.md" target="_blank" style="color:var(--blue);">Fee schedule</a>.
        </div>
      </aside>
    </div>

    <details class="hood">
      <summary><span>API Execution Playbook &mdash; How to Get the Best Price on Size</span><span class="pill">4 Rules</span></summary>
      <div class="steps4" style="margin-bottom:0;">
        <div class="step-box"><b>1. Tight Spread (0.25c&ndash;1c) + Deep Bid Queue</b>When the spread is tiny (e.g. Bears ML at 41.00c / 41.25c with $21k ahead on the bid), <b>Fill Now (IOC)</b> via API costs only ~0.51c net after the 70% daily rebate &mdash; guaranteed fill with zero slippage past your limit.</div>
        <div class="step-box"><b>2. Wide Spread or Thin Ask (Futures / Props)</b>When the top ask is thin (e.g. Super Bowl 10c has $163 before jumping to 11c), never market-sweep: cap an <b>IOC limit</b> at 10c for the cheap contracts and rest a <b>Post-Only GTC Maker ($0 fee)</b> at 9c.</div>
        <div class="step-box"><b>3. Click Any Price Row in the Book</b>Click a Bid level to join/improve maker queue, or click an Ask level to cap your IOC fill price. Prices automatically snap to the market&rsquo;s exact tick (<code>0.25c</code> on NFL ML, <code>1c</code> on futures).</div>
        <div class="step-box"><b>4. Thursday 8:00 AM ET Queue Reset</b>All open GTC orders cancel during Thu 6&ndash;8 AM ET maintenance. Re-entering resting maker bids right after 8:00 AM ET jumps you to the front of an empty queue before weekend volume hits.</div>
      </div>
    </details>
  </section>

  <!-- TAB ACCOUNT: UNIFIED BALANCES, OPEN POSITIONS, RESTING ORDERS & RECENT FILLS -->
  <section id="tab-account" class="hidden" style="display:grid;gap:14px;">
    <div class="bar-row">
      <h1>Account &amp; Positions</h1>
      <div class="gm-right">
        <button class="gm-btn" onclick="showTab('picks')">Model Plays</button>
        <button class="gm-btn" onclick="showTab('trade')">Order Book</button>
      </div>
    </div>
    <div class="connection-msg" hidden>Account disconnected</div>
    <div id="acct-kpis" class="kpi-grid"></div>
    <div id="positions-grid" class="two-col">
      <div class="card">
        <h2>Open Positions <span id="acct-pill" class="pill live"></span></h2>
        <div class="scroll"><table id="acct-pos-tbl"></table></div>
      </div>
      <div class="card">
        <h2>Open Resting Orders</h2>
        <div class="scroll"><table id="acct-ord-tbl"></table></div>
      </div>
    </div>
    <div class="card">
      <h2>Recent Executed Bets <span class="sub">Real Polymarket US fills (last 30d)</span></h2>
      <div class="scroll" style="max-height:340px;"><table id="acct-trades-tbl"></table></div>
    </div>
  </section>

  <!-- TAB ARENA: 4-WAY LIVE MODEL ARENA & RESEARCH ARCHIVE -->
  <section id="tab-arena" class="hidden" style="display:grid;gap:14px;">
    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:10px 14px;">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <b style="font-size:15px;">Model Arena &mdash; Legacy Research Archive (Deprecated Clones, Excluded from Official Plays)</b>
        <span id="ar-meta-pill" class="pill live">4-Way Live</span>
      </div>
      <div class="sub-pills">
        <button onclick="showTab('record')">Model Tracking</button>
        <button onclick="showTab('results')">3-Model Results</button>
        <button class="active" onclick="showTab('arena')">Model Arena</button>
      </div>
    </div>
    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:10px 14px;">
      <span id="ar-old-claude-note" class="sub">Legacy consensus uses OpenAI, Claude Quant and Gemini. Games uses Codex, Antigravity and standalone Claude before market adjustment.</span>
      <div class="ctrl-row">
        <div class="qbtns">
          <button id="nt-claude" class="qbtn" onclick="showTab('claude')">Claude Desk</button>
          <button id="ar-mode-saved" class="qbtn" onclick="setArenaView('saved')">Saved forecasts</button>
          <button id="ar-mode-consensus" class="qbtn active" onclick="setArenaView('consensus')">Legacy consensus</button>
          <button id="ar-mode-openai" class="qbtn" onclick="setArenaView('openai')">OpenAI</button>
          <button id="ar-mode-claude" class="qbtn hidden" onclick="setArenaView('claude')">Claude Quant</button>
          <button id="ar-mode-gemini" class="qbtn" onclick="setArenaView('gemini')">Gemini</button>
          <button id="ar-mode-incumbent" class="qbtn" onclick="setArenaView('incumbent')">Baseline rerun</button>
          <button id="ar-original" class="qbtn" onclick="showTab('picks')">Model Plays &#8599;</button>
          <button id="ar-mode-game" class="qbtn" onclick="setArenaView('game')">Game Breakdown</button>
          <button id="ar-mode-oos" class="qbtn" onclick="setArenaView('oos')">Historical OOS</button>
          <button id="ar-mode-live" class="qbtn" onclick="setArenaView('live')">Live Graded</button>
        </div>
        <select id="ar-sport" onchange="renderArena()">
          <option value="ALL">All Sports</option>
          <option value="NBA">NBA</option>
          <option value="NCAAB">NCAAB</option>
          <option value="NHL">NHL</option>
          <option value="NFL">NFL</option>
          <option value="NCAAF">NCAAF</option>
        </select>
        <button id="btn-ar-scan" class="qbtn active" onclick="triggerArenaScan()">&#8635; Run 4-Way Scan</button>
      </div>
    </div>
    <div id="ar-kpis" class="kpi-grid"></div>
    <div id="ar-body" class="card" style="display:grid;gap:10px;">
      <div class="sub">Loading Model Arena leaderboard...</div>
    </div>
  </section>

  <!-- TAB PROJECTIONS: FULL SLATE MODEL PROJECTIONS & ANY-LINE CALCULATOR (ALL GAMES + NFL PLAYER PROPS) -->
  <section id="tab-proj" class="hidden" style="display:grid;gap:14px;">
    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:10px 14px;">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <b style="font-size:14px;">Full Model Projections &amp; Any-Line Explorer</b>
        <span id="pr-meta-pill" class="pill live">Loading slate...</span>
      </div>
      <div class="ctrl-row">
        <div class="qbtns">
          <button id="pr-mode-games" class="qbtn active" onclick="setProjView('games')">All Games</button>
          <button id="pr-mode-props" class="qbtn" onclick="setProjView('props')">NFL Player Props</button>
        </div>
        <select id="pr-sport" onchange="renderProjections()">
          <option value="ALL">All Sports</option>
          <option value="NFL">NFL</option>
          <option value="NCAAF">NCAAF</option>
          <option value="NBA">NBA</option>
          <option value="NHL">NHL</option>
          <option value="NCAAB">NCAAB</option>
        </select>
        <select id="pr-date" onchange="renderProjections()">
          <option value="ALL">All Days</option>
        </select>
        <select id="pr-nfl-game" class="hidden" onchange="loadNflPropsProjections(true)">
          <option value="">All Upcoming NFL Games</option>
        </select>
        <input id="pr-search" type="text" placeholder="Search team or player..." oninput="renderProjections()" style="width:170px;"/>
        <button class="qbtn" onclick="reloadProjections()">&#8635; Reload</button>
      </div>
    </div>

    <!-- INLINE ANY-LINE GAME CALCULATOR (opens when clicking any game row) -->
    <div id="pr-calc-box" class="card hidden" style="border-color:rgba(56,189,248,0.45);display:grid;gap:12px;"></div>

    <!-- INLINE ANY-LINE NFL PLAYER PROP CALCULATOR (shown in NFL Player Props mode) -->
    <div id="pr-props-calc" class="card hidden" style="border-color:rgba(56,189,248,0.45);display:grid;gap:10px;">
      <div class="bar-row" style="margin:0;">
        <div>
          <b style="font-size:13.5px;">Price Any Custom NFL Player Prop Line</b>
          <div class="sub">Enter any active player, prop type, and custom yardage/catch/TD line to see exact upgraded model probability, Mean vs. Parametric Median, and live ESPN injury modifiers.</div>
        </div>
      </div>
      <div class="ctrl-row" style="gap:8px;flex-wrap:wrap;">
        <input id="pr-cp-player" type="text" placeholder="Player (e.g. George Kittle, Justin Herbert)..." style="min-width:210px;flex:1;"/>
        <select id="pr-cp-type">
          <option value="REC_YDS">Receiving Yards (REC_YDS)</option>
          <option value="RUSH_YDS">Rushing Yards (RUSH_YDS)</option>
          <option value="PASS_YDS">Passing Yards (PASS_YDS)</option>
          <option value="REC">Receptions (REC)</option>
          <option value="ANYTIME_TD">Anytime TD (ANYTIME_TD)</option>
          <option value="RUSH_ATT">Rush Attempts (RUSH_ATT)</option>
          <option value="PASS_COMP">Pass Completions (PASS_COMP)</option>
          <option value="PASS_TD">Pass TDs (PASS_TD)</option>
          <option value="INT">Interceptions (INT)</option>
          <option value="SCRIM_YDS">Scrimmage Yards (SCRIM_YDS)</option>
          <option value="PPR_FPTS">PPR Fantasy Pts (PPR_FPTS)</option>
        </select>
        <input id="pr-cp-line" type="number" step="0.5" value="54.5" style="width:92px;" placeholder="Line"/>
        <button class="qbtn active" onclick="calcCustomNflProp()">Calculate Line</button>
      </div>
      <div id="pr-cp-out" class="sub"></div>
    </div>

    <div id="pr-body" class="card" style="display:grid;gap:10px;">
      <div class="sub">Loading full model projections across NFL, NBA, NHL, and NCAAB...</div>
    </div>
  </section>

  <!-- TAB GAMEDAY PROPS, LADDERS & SGP HUB -->
  <section id="tab-gamenight" class="hidden">
    <div class="gn-top">
      <div style="display:grid;gap:6px;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <b style="font-size:17px;">NFL Gameday Props, Ladders &amp; SGP</b>
          <span id="gn-rebate-pill" class="badge b-ap">70% API Taker Rebate Active</span>
          <span id="gn-checked-pill" class="pill">Live Polymarket US</span>
        </div>
        <div id="gn-game-pills" class="gn-games">
          <span class="sub">Loading today&rsquo;s live NFL games...</span>
        </div>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
        <button id="gn-btn-devonta" class="gn-hero-btn" onclick="loadDevontaStarterLadder()">&#9889; DeVonta Smith 60&rarr;100 Ladder</button>
        <button class="qbtn" onclick="loadGamedayHub(GN_CUR_SLUG, true)">&#8635; Refresh Odds</button>
      </div>
    </div>

    <div class="gn-main">
      <!-- LEFT: WORKSPACE (LADDER BUILDER / ALL PLAYER PROPS / SAME-GAME SGP) -->
      <div style="display:grid;gap:12px;min-width:0;">
        <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:10px 12px;">
          <div class="gn-subtabs">
            <button id="gn-st-ladder" class="gn-stab active" onclick="switchGnSubtab('ladder')">Ladder Builder</button>
            <button id="gn-st-props" class="gn-stab" onclick="switchGnSubtab('props')">All Player Props (<span id="gn-prop-cnt">0</span>)</button>
            <button id="gn-st-sgp" class="gn-stab" onclick="switchGnSubtab('sgp')">Same Game / SGP</button>
          </div>
          <span id="gn-ev-meta" class="sub" style="font-size:12px;">Select a game above</span>
        </div>

        <!-- SUB-VIEW 1: LADDER BUILDER -->
        <div id="gn-pane-ladder" class="card" style="display:grid;gap:12px;">
          <div style="display:grid;gap:6px;">
            <div class="sub" style="font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.5px;">One-Tap Star Ladders</div>
            <div id="gn-quick-ladders" class="gn-chips"></div>
          </div>

          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px;padding:10px;border:1px solid var(--border);border-radius:10px;background:#0d1624;">
            <label style="display:grid;gap:4px;font-size:11.5px;color:var(--muted);">Player
              <select id="gn-lad-player" onchange="onGnLadderPlayerChange()"></select>
            </label>
            <label style="display:grid;gap:4px;font-size:11.5px;color:var(--muted);">Stat Category
              <select id="gn-lad-stat" onchange="onGnLadderStatChange()"></select>
            </label>
            <label style="display:grid;gap:4px;font-size:11.5px;color:var(--muted);">Total Ladder Stake ($)
              <input id="gn-lad-budget" type="number" min="5" step="5" value="100" oninput="renderGamedayLadder()"/>
            </label>
            <label style="display:grid;gap:4px;font-size:11.5px;color:var(--muted);">Stake Curve
              <select id="gn-lad-curve" onchange="renderGamedayLadder()">
                <option value="front" selected>Front-Loaded (Safer Base)</option>
                <option value="equal">Equal $ Per Rung</option>
                <option value="payout">Equal Payout Per Rung</option>
                <option value="edge">Model Edge Weighted</option>
              </select>
            </label>
            <label style="display:grid;gap:4px;font-size:11.5px;color:var(--muted);">Execution &amp; Rebate Mode
              <select id="gn-lad-style" onchange="renderGamedayLadder()">
                <option value="ioc" selected>Instant IOC (70% API Rebate)</option>
                <option value="maker">Resting Maker ($0 Fee)</option>
                <option value="split">50/50 Split (IOC + $0 Maker)</option>
              </select>
            </label>
            <label style="display:grid;gap:4px;font-size:11.5px;color:var(--muted);">IOC Dust-Skip Sweep
              <select id="gn-lad-sweep">
                <option value="2" selected>Auto-Skip Dust (up to +2&cent;)</option>
                <option value="3">Sweep Deeper (up to +3&cent;)</option>
                <option value="0">Exact Top Ask Only (0&cent;)</option>
              </select>
            </label>
          </div>

          <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
            <span class="sub" style="font-size:11.5px;">Quick Budget:</span>
            <button class="qbtn" onclick="setGnLadderBudget(25)">$25</button>
            <button class="qbtn" onclick="setGnLadderBudget(50)">$50</button>
            <button class="qbtn" onclick="setGnLadderBudget(100)">$100</button>
            <button class="qbtn" onclick="setGnLadderBudget(250)">$250</button>
            <span id="gn-lad-proj-badge" class="badge b-mod" style="margin-left:auto;"></span>
          </div>

          <div id="gn-lad-rungs" style="display:grid;gap:6px;"></div>

          <div id="gn-lad-summary" class="m-box" style="border-color:rgba(99,230,192,0.35);display:grid;gap:8px;"></div>

          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            <button id="gn-btn-preview-ladder" class="btn-primary" style="flex:1;min-width:220px;padding:11px 14px;font-size:13.5px;" onclick="previewGamedayLadder()">Preview All Selected Rungs (API Rebate) &rarr;</button>
            <button class="qbtn" style="padding:10px 12px;" onclick="addSelectedLadderToTicket()">+ Send Rungs to Ticket</button>
          </div>
          <div class="sub" style="font-size:11px;">Opens Polymarket US official order preview (exact ticks, gross fees, 70% daily API rebate net cost, and buying power check). Nothing submits until you click Confirm.</div>
        </div>

        <!-- SUB-VIEW 2: ALL PLAYER PROPS -->
        <div id="gn-pane-props" class="card hidden" style="display:grid;gap:10px;">
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            <div id="gn-team-pills" class="gn-chips"></div>
            <input id="gn-prop-search" type="text" placeholder="Search player (Caleb, Swift, Odunze, DeVonta...)" oninput="renderGamedayProps()" style="flex:1;min-width:190px;"/>
            <label style="display:inline-flex;align-items:center;gap:5px;font-size:12px;color:#cbd5e1;cursor:pointer;">
              <input id="gn-ev-only" type="checkbox" onchange="renderGamedayProps()"/> +EV Model Edge Only
            </label>
          </div>
          <div id="gn-stat-pills" class="gn-chips"></div>
          <div id="gn-props-list" style="display:grid;gap:8px;"></div>
        </div>

        <!-- SUB-VIEW 3: SAME GAME / SGP -->
        <div id="gn-pane-sgp" class="card hidden" style="display:grid;gap:12px;">
          <div style="display:grid;gap:6px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <b style="font-size:14px;">Correlated Same-Game Scripts (1-Tap Load)</b>
              <span class="sub" style="font-size:11.5px;">Load into Ticket &rarr; Quote True SGP Combo RFQ or Preview Individual Legs w/ Rebates</span>
            </div>
            <div id="gn-scripts-grid" class="gn-script-grid"></div>
          </div>
          <div style="display:grid;gap:8px;border-top:1px solid var(--border);padding-top:10px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <b style="font-size:14px;">Game, Quarter, Half &amp; Special Markets</b>
              <div id="gn-gmkt-pills" class="gn-chips"></div>
            </div>
            <div id="gn-gmkt-list" style="display:grid;gap:6px;"></div>
          </div>
        </div>
      </div>

      <!-- RIGHT: STICKY GAMEDAY TICKET (SGP COMBO RFQ OR 1-CLICK MULTI-LEG BATCH W/ REBATES) -->
      <aside class="gn-ticket">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <div>
            <b style="font-size:15px;">Gameday Ticket</b>
            <div id="gn-ticket-sub" class="sub" style="font-size:11.5px;">Add props, ladders, or SGP scripts</div>
          </div>
          <button class="qbtn" onclick="clearGnTicket()">Clear (<span id="gn-ticket-cnt">0</span>)</button>
        </div>

        <div id="gn-ticket-legs" style="display:grid;gap:7px;">
          <div class="sub" style="padding:12px;border:1px dashed var(--border);border-radius:10px;text-align:center;">Tap any <b>YES / NO</b> prop, game line, or <b>Load Script</b> to build your ticket.</div>
        </div>

        <div id="gn-rr-box" class="hidden" style="display:grid;gap:7px;padding:9px 10px;border:1px solid rgba(250,204,21,0.35);border-radius:10px;background:rgba(250,204,21,0.05);">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
            <b style="font-size:12px;color:#fde047;">Round Robin &amp; Combos (IOC RFQ)</b>
            <span id="gn-rr-cnt-badge" class="badge b-ap">0 combos</span>
          </div>
          <div id="gn-rr-presets" class="gn-chips"></div>
          <div id="gn-rr-groups" class="gn-chips"></div>
          <details id="gn-rr-details" style="font-size:11.5px;">
            <summary style="cursor:pointer;color:#9cc2f5;font-weight:700;">View generated combo tickets (<span id="gn-rr-list-cnt">0</span>)</summary>
            <div id="gn-rr-list" style="display:grid;gap:4px;margin-top:6px;max-height:180px;overflow:auto;"></div>
          </details>
        </div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
          <label style="display:grid;gap:3px;font-size:11px;color:var(--muted);"><span id="gn-stake-lbl">Total Stake ($)</span>
            <input id="gn-ticket-stake" type="number" min="2" step="5" value="50" oninput="renderGamedayTicket()"/>
          </label>
          <label style="display:grid;gap:3px;font-size:11px;color:var(--muted);">Combo Stake Mode
            <select id="gn-rr-stake-mode" onchange="renderGamedayTicket()">
              <option value="total" selected>Split Total Across Combos</option>
              <option value="per_combo">$ Amount Per Combo</option>
            </select>
          </label>
        </div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
          <label style="display:grid;gap:3px;font-size:11px;color:var(--muted);">Singles Execution Mode
            <select id="gn-ticket-style" onchange="renderGamedayTicket()">
              <option value="ioc" selected>IOC (70% API Rebate)</option>
              <option value="maker">Resting Maker ($0 Fee)</option>
              <option value="split">50/50 Split (IOC + $0 Maker)</option>
            </select>
          </label>
          <label style="display:grid;gap:3px;font-size:11px;color:var(--muted);">IOC Dust-Skip Sweep
            <select id="gn-ticket-sweep">
              <option value="2" selected>Auto-Skip Dust (+2&cent;)</option>
              <option value="3">Sweep Deeper (+3&cent;)</option>
              <option value="0">Top Ask Only (0&cent;)</option>
            </select>
          </label>
        </div>

        <div id="gn-ticket-math" class="m-box" style="font-size:12px;display:grid;gap:4px;"></div>

        <div style="display:grid;gap:7px;">
          <button id="gn-btn-ticket-combo" class="btn-primary" style="width:100%;padding:10px 12px;background:linear-gradient(135deg,#eab308,#ca8a04);color:#0b1220;font-weight:800;" onclick="quoteGamedayTicketCombo()" disabled>Quote Combos (Select 2+ Legs)</button>
          <button id="gn-btn-ticket-preview" class="qbtn" style="width:100%;padding:9px 12px;border-color:rgba(99,230,192,0.45);color:var(--mint);" onclick="previewGamedayTicketLegs()" disabled>Preview Singles (IOC • 70% Rebate) &rarr;</button>
        </div>
        <div class="sub" style="font-size:10.5px;line-height:1.4;">Combos execute as Polymarket US IOC RFQ fills (`restRemainder=false`); Singles execute as IOC/Maker limit orders with 70% API taker rebate. Always previews/quotes first before your Confirm click. Informational only &mdash; not betting advice.</div>
      </aside>
    </div>
  </section>

  <!-- TAB TRACKING: MODEL TRACKING, CALIBRATION & RESULTS -->
  <section id="tab-paper" class="hidden" style="display:grid;gap:14px;">
    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:10px 14px;">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <b style="font-size:15px;">Model Plays &amp; Records</b>
        <span class="pill live">OFFICIAL GRADED MODEL RECORDS &bull; MANUAL EXECUTION ONLY</span>
        <span id="pt-cutover-pill" class="pill">Tracking since Dec 22, 2026</span>
        <span id="pt-updated-pill" class="sub" style="font-size:11.5px;"></span>
      </div>
      <div class="sub-pills">
        <button class="active" onclick="showTab('paper')">Model Plays &amp; Records</button>
        <button onclick="showTab('record')">Model Tracking</button>
        <button onclick="showTab('results')">3-Model Results</button>
        <button onclick="showTab('arena')">Model Arena</button>
      </div>
    </div>

    <div class="sub" style="background:rgba(20,34,54,0.65);border:1px solid #2b4263;border-radius:10px;padding:8px 12px;font-size:12px;">
      <b>Calculated Model Performance vs Actual Personal Returns:</b> Every official model play issued since <b>Dec 22, 2026</b> is permanently recorded and automatically graded on its original terms (1.00u hypothetical risk unit per play), regardless of whether you personally place a wager. Historical losses and withdrawn selections are never deleted. Actual personal wagers and account P/L remain separate on the <b>Account</b> tab. Automated order placement is <b>OFF</b>.
    </div>

    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:8px 14px;">
      <div class="sub-pills" id="pt-window-pills">
        <button id="pt-win-all_time" class="active" onclick="setPaperWindow('all_time')">All-Time (Since Dec 22, 2026)</button>
        <button id="pt-win-daily" onclick="setPaperWindow('daily')">Daily (24h)</button>
        <button id="pt-win-weekly" onclick="setPaperWindow('weekly')">Weekly (7d)</button>
        <button id="pt-win-monthly" onclick="setPaperWindow('monthly')">Monthly (30d)</button>
      </div>
      <div class="ctrl-row">
        <select id="pt-view" onchange="renderPaperTracking()">
          <option value="ALL">All Official Plays</option>
          <option value="TODAY">Today's Official Plays</option>
          <option value="UPCOMING">Upcoming Plays</option>
          <option value="GRADED">Recently Graded Plays</option>
          <option value="WITHDRAWN">Withdrawn (Still Graded)</option>
          <option value="FLAGGED">Flagged Exceptions</option>
        </select>
        <select id="pt-agent" onchange="renderPaperTracking()">
          <option value="ALL">All Agents</option>
          <option value="antigravity">Antigravity</option>
          <option value="claude">Claude</option>
          <option value="codex">Codex</option>
        </select>
        <select id="pt-sport" onchange="renderPaperTracking()">
          <option value="ALL">All Sports</option>
          <option value="NFL">NFL</option>
          <option value="NBA">NBA</option>
          <option value="NHL">NHL</option>
          <option value="NCAAB">NCAAB</option>
          <option value="NCAAF">NCAAF</option>
          <option value="NFL_PROPS">NFL Props</option>
        </select>
        <select id="pt-market" onchange="renderPaperTracking()">
          <option value="ALL">All Markets</option>
          <option value="ML">Moneyline</option>
          <option value="SPREAD">Spread</option>
          <option value="TOTAL">Total</option>
          <option value="PROP">Prop</option>
        </select>
        <select id="pt-tier" onchange="renderPaperTracking()">
          <option value="ALL">All Tiers</option>
          <option value="QUALIFIED_OFFICIAL">Qualified Official Only</option>
          <option value="PROSPECTIVE_EXPERIMENTAL">Experimental Challengers Only</option>
          <option value="LEGACY_PRESERVED">Preserved Legacy</option>
        </select>
        <button class="qbtn" onclick="loadPaperTracking(true)">&#8635; Refresh</button>
      </div>
    </div>

    <div id="pt-kpi-row" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;"></div>

    <div class="card" style="padding:12px 14px;border-color:rgba(88,166,255,0.45);">
      <div class="bar-row" style="margin-bottom:6px;">
        <h3 style="margin:0;">Prospective Experimental Challengers (Claude v3.2 &bull; Antigravity V6 &bull; Codex U03)</h3>
        <span id="pt-chall-summary" class="sub" style="font-size:11.5px;">Strictly pregame forecasts &bull; Tracked separately from Qualified Official plays &bull; Automated trading disabled</span>
      </div>
      <div class="scroll"><table id="pt-tbl-challengers"></table></div>
    </div>

    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;">
      <div class="card" style="padding:12px 14px;">
        <h3 style="margin:0 0 8px 0;">Performance by Qualification Tier</h3>
        <div class="sub" style="font-size:11px;margin-bottom:6px;">Separates Qualified Official model plays from Prospective Experimental challenger selections and Preserved Legacy records.</div>
        <div class="scroll"><table id="pt-tbl-tier"></table></div>
      </div>
      <div class="card" style="padding:12px 14px;">
        <h3 style="margin:0 0 8px 0;">Performance by Agent</h3>
        <div class="scroll"><table id="pt-tbl-agent"></table></div>
      </div>
      <div class="card" style="padding:12px 14px;">
        <h3 style="margin:0 0 8px 0;">Performance by Sport</h3>
        <div class="scroll"><table id="pt-tbl-sport"></table></div>
      </div>
      <div class="card" style="padding:12px 14px;">
        <h3 style="margin:0 0 8px 0;">Performance by Market</h3>
        <div class="scroll"><table id="pt-tbl-market"></table></div>
      </div>
      <div class="card" style="padding:12px 14px;">
        <h3 style="margin:0 0 8px 0;">1-Agent-1-Vote Unique Consensus Record (Primary Models Only)</h3>
        <div class="sub" style="font-size:11px;margin-bottom:6px;">One vote per agent per (event, market, line). Graded separately from individual models; secondary &amp; experimental variants excluded. Consensus profitability is never assumed.</div>
        <div class="scroll"><table id="pt-tbl-unique-consensus"></table></div>
        <details style="margin-top:8px;">
          <summary class="sub" style="cursor:pointer;font-size:11px;">Legacy Multi-Variant Bucket Breakdown (All Issued Variants)</summary>
          <div class="scroll" style="margin-top:6px;"><table id="pt-tbl-consensus"></table></div>
        </details>
      </div>
    </div>

    <div class="card" style="padding:12px 14px;">
      <h3 style="margin:0 0 8px 0;">Performance by Model Version</h3>
      <div class="scroll"><table id="pt-tbl-model"></table></div>
    </div>

    <div class="card" style="padding:12px 14px;">
      <div class="bar-row" style="margin-bottom:6px;">
        <h3 style="margin:0;">Model Independence &amp; Walk-Forward OOS Combiner Audit</h3>
        <span class="sub" style="font-size:11.5px;">Legacy clone overlap vs. independent primary models &bull; Earlier-OOS trained combiners</span>
      </div>
      <div id="pt-ind-audit" class="sub" style="font-size:12px;">Loading independence diagnostics&hellip;</div>
    </div>

    <div class="card" style="padding:12px 14px;">
      <div class="bar-row" style="margin-bottom:6px;">
        <h3 style="margin:0;">Single-Source Model Registry (<code>configs/model_registry_v2.json</code>)</h3>
        <span id="pt-reg-prov" class="sub" style="font-size:11.5px;">Loading live warehouse, KenPom &amp; Discovery Lab provenance&hellip;</span>
      </div>
      <div class="scroll"><table id="pt-tbl-registry"></table></div>
    </div>

    <div class="card" style="padding:12px 14px;">
      <div class="bar-row" style="margin-bottom:6px;">
        <h3 style="margin:0;">Available Model Versions &amp; Last Successful Refresh</h3>
        <span class="sub" style="font-size:11.5px;">Unavailable models explicitly flagged &bull; Forecasts tracked separately from official plays</span>
      </div>
      <div class="scroll"><table id="pt-tbl-avail"></table></div>
    </div>

    <div class="card" style="padding:12px 14px;">
      <div class="bar-row" style="margin-bottom:6px;">
        <h3 style="margin:0;">Official Model Plays Ledger (<span id="pt-plays-shown">0</span>)</h3>
        <span class="sub" style="font-size:11.5px;">Original issued odds vs current &amp; closing odds &bull; Withdrawn &amp; losing plays permanently graded on original terms</span>
      </div>
      <div class="scroll"><table id="pt-tbl-plays"></table></div>
    </div>

    <div class="card" style="padding:12px 14px;">
      <h3 style="margin:0 0 6px 0;">Preserved Pre-Cutover Archive (Before 2026-12-22T20:22:33Z)</h3>
      <div id="pt-precutover" class="sub" style="font-size:12px;">Loading...</div>
    </div>
  </section>

  <section id="tab-record" class="hidden" style="display:grid;gap:14px;">
    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:10px 14px;">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <b style="font-size:15px;">Model Tracking</b>
        <span id="tr-scope-badge" class="pill">Current Production</span>
      </div>
      <div class="sub-pills">
        <button onclick="showTab('paper')">Model Plays &amp; Records</button>
        <button class="active" onclick="showTab('record')">Model Tracking</button>
        <button onclick="showTab('results')">3-Model Results</button>
        <button onclick="showTab('arena')">Model Arena</button>
      </div>
    </div>
    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:8px 14px;">
      <span class="sub" style="font-size:12px;">3 AI Models &times; 5 Sports (15 models) &mdash; click any matrix cell or filter directly:</span>
      <div class="ctrl-row">
        <select id="tr-model" onchange="renderModelTracking()">
          <option value="ALL_3">All 3 Models</option>
          <option value="gemini">Gemini</option>
          <option value="openai">OpenAI</option>
          <option value="claude">Claude</option>
        </select>
        <select id="tr-sport" onchange="renderModelTracking()">
          <option value="ALL">All 5 Sports</option>
          <option value="NFL">NFL</option>
          <option value="NBA">NBA</option>
          <option value="NHL">NHL</option>
          <option value="NCAAB">NCAAB</option>
          <option value="NCAAF">NCAAF</option>
        </select>
        <select id="tr-btype" onchange="renderModelTracking()"><option value="ALL">All Bet Types</option><option value="ML">Moneyline (ML)</option><option value="SPREAD">Spread</option><option value="TOTAL">Total (O/U)</option><option value="PROPS">Player Props</option></select>
        <select id="tr-tier" onchange="renderModelTracking()"><option value="ALL">All Graded</option><option value="CLEAN">Standard Plays (A+/A/B)</option><option value="CHECK_INJURY">Flagged Outliers Only</option></select>
        <select id="tr-date" onchange="renderModelTracking()"><option value="CURRENT">Current Models</option><option value="ALL">All History</option><option value="LATEST">Latest Day</option></select>
        <select id="tr-arena-scope" onchange="renderModelTracking()" title="Compare AI models on identical settled markets (Matched H2H) or full logged coverage">
          <option value="MATCHED" selected>Matched H2H (Fair)</option>
          <option value="ALL">All Logged Coverage</option>
        </select>
        <button class="qbtn" onclick="resetTrackingFilters()">Reset</button>
      </div>
    </div>

    <div id="tr-matrix-card" class="card" style="padding:12px 14px;">
      <div class="bar-row" style="margin-bottom:6px;">
        <h2 style="margin:0;">3 Models &times; 5 Sports Matrix <span class="pill live">15 Models</span></h2>
        <span class="sub" style="font-size:11.5px;">Walk-forward OOS Log-Loss / Brier + Live tracking count &bull; Click any cell to inspect</span>
      </div>
      <div class="scroll"><table id="tr-matrix-tbl" class="mx-tbl"></table></div>
    </div>

    <div id="tr-live-strip" class="kpi-grid"></div>
    <details class="card" id="mmotion" style="margin:12px 0;min-width:0" ontoggle="if(this.open)showMotion()">
      <summary style="cursor:pointer;font-weight:650">Codex · Line movement and matchup tests</summary>
      <p class="sub">Historical Kalshi offers · 2026. Signals at 60 minutes before start, repriced a minute later. No confirmed fills.</p>
      <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px">
        <select id="mm-period" aria-label="Evaluation dates" onchange="showMotion()"><option value="December">Dec 1–14</option><option value="November">Nov 15–30</option></select>
        <select id="mm-sp" aria-label="Test sport" onchange="showMotion()"><option value="All">All sports</option><option>NFL</option><option>NBA</option><option>NHL</option><option>NCAAB</option><option>NCAAF</option></select>
        <select id="mm-kind" aria-label="Test market" onchange="showMotion()"><option value="all">All lines</option><option value="ml">Moneylines</option><option value="spread">Spreads</option><option value="total">Totals</option></select>
      </div>
      <div id="mm-result" role="status"></div>
      <p class="sub">Signals require a 2¢ advantage after gross fees. Priced picks must have a follow-up offer no more than 1¢ worse. Stress adds another 2¢. Estimated returns use up to $25 per pick. A dash means no priced picks. Small samples are unstable.</p>
      <div id="mm-pin" class="sub"></div>
    </details>
    <details class="card" id="edge-bands" style="margin:12px 0;min-width:0" ontoggle="if(this.open)showBands()">
      <summary style="cursor:pointer;font-weight:650">Edge breakdown · history and forward test</summary>
      <div style="display:flex;flex-wrap:wrap;gap:6px;margin:10px 0">
        <select aria-label="Edge sample" id="bands-src" onchange="showBands()"><option value="PM prints">Codex · Polymarket trades</option><option value="Kalshi quotes">Codex · Kalshi quotes</option><option value="Reference blend">Forward · 80% Pinnacle + 20% Codex</option><option value="Codex">Forward · Codex</option><option value="Antigravity (Gemini)">Forward · Antigravity</option><option value="Claude">Forward · Claude</option></select>
        <select aria-label="Edge sport" id="bands-sp" onchange="showBands()"><option value="All">All sports</option><option>NFL</option><option>NBA</option><option>NHL</option><option>NCAAB</option><option>NCAAF</option></select>
      </div>
      <div id="bands-status" class="sub"></div>
      <div id="bands-table" role="status"></div>
      <div id="bands-info" class="sub"></div>
    </details>
    <div class="card" id="arena-replay" style="margin:12px 0;min-width:0">
      <div style="display:flex;align-items:center;flex-wrap:wrap;gap:8px">
        <h2 style="margin:0">After-fee replay · 2¢ vs 5¢</h2>
        <span class="pill">Dec 17–20, 2026 UTC</span>
      </div>
      <p class="sub">Fixed sample of 733 matched market sides. Realized ROI unavailable. The ledger has offers and outcomes, without confirmed fills or size.</p>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px">
        <select style="max-width:100%" id="atrep-scope" aria-label="Replay timing" onchange="arenaReplay()">
          <option value="exact">Original sample · 158 Codex picks at 5¢</option>
          <option value="pregame">Pregame only · 140 Codex picks at 5¢</option>
        </select>
        <select style="max-width:100%" id="atrep-sport" aria-label="Replay sport" onchange="arenaReplay()">
          <option value="All">All sports</option><option>NFL</option><option>NBA</option><option>NHL</option><option>NCAAB</option><option>NCAAF</option>
        </select>
        <select style="max-width:100%" id="atrep-price" aria-label="Replay entry" onchange="arenaReplay()">
          <option value="offer">Recorded offer · gross fees</option>
          <option value="plus1">1¢ worse · gross fees</option>
          <option value="plus3">3¢ worse · gross fees</option>
          <option value="rebate">Offer · 70% API rebate scenario</option>
          <option value="delayed">Later offer · 1¢ price limit</option>
        </select>
      </div>
      <div id="atrep-output" role="status" style="font-variant-numeric:tabular-nums"></div>
      <p id="atrep-context" class="sub"></p>
      <details><summary style="cursor:pointer">Pricing and coverage</summary>
        <p class="sub">These controls apply only to this replay. The original 5¢ Codex sample includes 18 entries at or after scheduled start. NCAAF had no matched results. The Arena labels Gemini as Antigravity here.</p>
        <p class="sub">Select picks using forecast minus offer before fees. YES uses bestAsk, NO uses 1 − bestBid. Each estimate assumes a single fill of whole contracts up to $25 including gross API fees. The rebate scenario credits 70% of fees against the same spend. Bid-based maker returns above assume a passive fill.</p>
        <p class="sub">Later offer uses the last saved pregame quote if available, which can be hours later. Only offers within 1¢ of entry or cheaper count. This subset has incomplete coverage and no size verification.</p>
      </details>
    </div>
    <div id="tr-chart-banner" class="bar" style="background:rgba(20,32,51,0.7);border:1px solid var(--border);border-radius:10px;padding:8px 13px;font-size:12.5px;"></div>
    <div class="kpi-grid hidden" id="kpis"></div>

    <!-- Pending Queue Matching Active Plays (always visible & useful on a fresh 0-0 start) -->
    <div class="card">
      <h2><span>Grading Next (<span id="pend-grade-cnt">0</span> Active Plays)</span> <span class="sub">Grades automatically after final scores</span></h2>
      <div class="scroll" style="max-height:280px;"><table id="pending-grade-tbl"></table></div>
    </div>

    <!-- Graded Analytics (auto-reveals once plays settle — zero empty chart clutter on fresh 0-0 start) -->
    <div id="tr-graded-analytics" class="hidden" style="display:grid;gap:14px;">
      <div class="two-col">
        <div class="card">
          <h2>Calibration Chart <span id="cal-brier-pill" class="pill">Predicted vs Actual Win %</span></h2>
          <svg id="cal-chart" class="chart" viewBox="0 0 700 240"></svg>
        </div>
        <div class="card">
          <h2>Cumulative Return Curve <span style="font-size:11px;font-weight:500;"><span class="pos">&#9632; At my bid ($0)</span> &nbsp; <span class="blue">&#9632; Fill now</span></span></h2>
          <svg id="eq-chart" class="chart" viewBox="0 0 700 240"></svg>
        </div>
      </div>

      <div class="two-col">
        <div class="card">
          <h2>Results by Edge Bucket <span class="sub">Model Win % &minus; Bid Price</span></h2>
          <div class="scroll"><table id="edge-bucket-tbl"></table></div>
        </div>
        <div class="card">
          <h2>Projection Accuracy vs Final Scores <span class="sub">MAE &amp; Bias (Model &minus; Actual)</span></h2>
          <div class="scroll"><table id="proj-acc-tbl"></table></div>
        </div>
      </div>

      <div class="card">
        <h2>Graded Plays <span id="gr-summary" style="display:flex;gap:8px;flex-wrap:wrap;font-size:12px;"></span></h2>
        <div class="scroll" style="max-height:420px;"><table id="graded-hist-tbl"></table></div>
      </div>

      <div class="two-col">
        <div class="card">
          <h2>Breakdown
            <span class="qbtns">
              <button class="qbtn active" onclick="switchBreak('by_sport_clean', this)">By Sport</button>
              <button class="qbtn" onclick="switchBreak('by_market_clean', this)">By Bet Type</button>
              <button class="qbtn" onclick="switchBreak('by_model_clean', this)">By Model</button>
            </span>
          </h2>
          <div class="scroll"><table id="break-tbl"></table></div>
        </div>
        <div class="card">
          <h2>Model Health <span id="daemon-pill" class="pill"></span></h2>
          <div id="recs"></div>
        </div>
      </div>
    </div>

    <!-- Compact How Edge Works & Calculator Drawer -->
    <details class="hood">
      <summary>How Edge Is Calculated &amp; Active Models <span style="font-size:11.5px;color:var(--blue);">Expand &darr;</span></summary>
      <div style="display:grid;gap:14px;">
        <div class="steps4">
          <div class="step-box"><b>1. Model Plays (Pure Model)</b>Uses ONLY our calibrated prediction model win % vs. Polymarket US Ask + official taker fee <code>0.0695 &times; p &times; (1&minus;p)</code> (or Maker bid at $0 fee). Zero sportsbook blend.</div>
          <div class="step-box"><b>2. Book Scanner (Zero Model)</b>Compares power-devigged Pinnacle &amp; sharp sportsbook odds directly against Polymarket US live top-of-book (<code>bestAsk</code> YES / <code>1 &minus; bestBid</code> NO) + taker fee.</div>
          <div class="step-box"><b>3. Official Fee Math</b>Resting Maker bids pay $0 fee. Instant IOC orders pay <code>0.0695 &times; p &times; (1&minus;p)</code>. Every order requires your live Preview &amp; Confirm click.</div>
        </div>

        <div class="calc-grid">
          <div class="m-box">
            <div style="font-weight:700;margin-bottom:8px;">Interactive Edge Calculator</div>
            <div class="slider-row"><div class="bar-row"><span>Model Win %</span><b id="c-mod-v">55.0%</b></div><input id="c-mod" type="range" min="10" max="90" step="0.5" value="55.0" oninput="runCalc()"/></div>
            <div class="slider-row"><div class="bar-row"><span>Sportsbook Fair %</span><b id="c-shp-v">50.5%</b></div><input id="c-shp" type="range" min="10" max="90" step="0.5" value="50.5" oninput="runCalc()"/></div>
            <div class="slider-row"><div class="bar-row"><span>Polymarket Ask</span><b id="c-ask-v">45.0c</b></div><input id="c-ask" type="range" min="10" max="90" step="0.5" value="45.0" oninput="runCalc()"/></div>
            <div id="c-res" style="margin-top:8px;font-size:12px;color:var(--muted);"></div>
          </div>
          <div class="m-box">
            <div style="font-weight:700;margin-bottom:8px;">Live Sizing Simulator &amp; Active Models</div>
            <div class="bar-row" style="margin-bottom:8px;font-size:12px;">
              <label style="color:var(--muted);">Bankroll $ <input id="inp-bal" type="number" value="500" step="50" style="width:84px;" oninput="renderBestValue()"/></label>
              <label style="color:var(--muted);">1.0u = % <input id="inp-upct" type="number" value="2.0" step="0.5" style="width:62px;" oninput="renderBestValue()"/></label>
            </div>
            <div class="scroll" style="max-height:175px;"><table id="cfg-tbl"></table></div>
          </div>
        </div>
      </div>
    </details>
  </section>
</div>

<!-- Pick Detail ("Under the Hood") Modal -->
<div id="modal-bg" class="modal-bg hidden" onclick="if(event.target===this) closeModal()">
  <div class="modal">
    <div class="bar-row">
      <div><div id="m-badges" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:5px;"></div><div id="m-title" style="font-size:16.5px;font-weight:800;"></div><div id="m-sub" class="sub"></div></div>
      <button class="qbtn" onclick="closeModal()">Close</button>
    </div>
    <div id="m-body" style="display:grid;gap:10px;"></div>
  </div>
</div>

<!-- Order / Combo Confirmation Modal -->
<div id="order-modal-bg" class="modal-bg hidden" onclick="if(event.target===this) closeOrderModal()">
  <div class="modal modal-wide">
    <div class="bar-row">
      <div>
        <div id="om-title" style="font-size:17px;font-weight:800;">Order Preview &amp; Confirmation</div>
        <div id="om-sub" class="sub">Live Polymarket US preview (no order placed yet)</div>
      </div>
      <button class="qbtn" onclick="closeOrderModal()">Close</button>
    </div>
    <div id="om-body" style="display:grid;gap:12px;"></div>
  </div>
</div>

<script>
let DATA = null;
let CUR_TAB = 'picks';
let CUR_DESK_MODE = 'model'; // 'model' (Antigravity) | 'combined' (1/3 equal mesh) | 'codex' (Codex) | 'claude' (Claude) | 'books' (Pinnacle)
const SCOPE_BY_MODE = { model: 'EV', claude: 'AUTO', combined: 'EV', codex: 'REVIEW' };
function setBvScope(v) { SCOPE_BY_MODE[CUR_DESK_MODE] = v; renderBestValue(); }
let CUR_BREAK = 'by_sport_clean';
let CUR_BV_SPORT = 'ALL';
let BEST_ONLY = false;
let CUR_SLIP_TAB = 'straight';
let BOARD_LIMIT = 20;
let RR_MODE = '2';
let LADDER_MODE = 'price';
let SELECTED_SLUGS = new Set();
let CUSTOM_STAKES = {};
let CUSTOM_PLAYS = {};
let LAST_SEARCH_RESULTS = [];
let LAST_VISIBLE = [];
let PROP_LADDER_GROUPS = [];
let ACCT_BAL_SYNCED = false;
let CUR_PREVIEW = null;
const TABLE_SORTS = {};  // the column each table is sorted by, kept across refreshes
let CUR_COMBO_QUOTE = null;
let REFRESH_POLL_TIMER = null;
let BOOK_SCAN_POLL_TIMER = null;
let MM_SCAN_POLL_TIMER = null;

// Sticky Plays-table preferences (survive auto-refresh & full page reload)
const _PREFS_KEY = 'edge_dash_prefs_v1';
function _loadPrefs() {
  try { return JSON.parse(localStorage.getItem(_PREFS_KEY) || '{}') || {}; } catch (e) { return {}; }
}
const _INIT_PREFS = _loadPrefs();
let PRICE_MODE = (_INIT_PREFS.priceMode === 'bid') ? 'bid' : 'now'; // default 'now' (Executable Best Ask + Full Gross Official Fee)
let SORT_COL = _INIT_PREFS.sortCol || 'edge';
let SORT_DIR = (_INIT_PREFS.sortDir === 'asc') ? 'asc' : 'desc';
let GROUP_BY = ['none', 'sport', 'day'].includes(_INIT_PREFS.groupBy) ? _INIT_PREFS.groupBy : 'none';
let MIN_EDGE = Number.isFinite(Number(_INIT_PREFS.minEdge)) ? Math.max(0, Math.min(15, Number(_INIT_PREFS.minEdge))) : 0.0;

function _savePrefs() {
  try {
    localStorage.setItem(_PREFS_KEY, JSON.stringify({
      priceMode: PRICE_MODE,
      sortCol: SORT_COL,
      sortDir: SORT_DIR,
      groupBy: GROUP_BY,
      minEdge: MIN_EDGE,
    }));
  } catch (e) {}
}

function setPriceMode(mode, fromSlip) {
  PRICE_MODE = (mode === 'now') ? 'now' : 'bid';
  document.getElementById('pm-btn-bid')?.classList.toggle('active', PRICE_MODE === 'bid');
  document.getElementById('pm-btn-now')?.classList.toggle('active', PRICE_MODE === 'now');
  if (!fromSlip) {
    const sel = document.getElementById('slate-style');
    if (sel) sel.value = (PRICE_MODE === 'now') ? 'ioc' : 'maker';
  }
  _savePrefs();
  if (DATA) renderBestValue();
}

function toggleSort(col) {
  if (SORT_COL === col) {
    SORT_DIR = (SORT_DIR === 'desc') ? 'asc' : 'desc';
  } else {
    SORT_COL = col;
    SORT_DIR = (col === 'start' || col === 'price') ? 'asc' : 'desc';
  }
  _savePrefs();
  if (DATA) renderBestValue();
}

function setGroupBy(val) {
  GROUP_BY = ['none', 'sport', 'day'].includes(val) ? val : 'none';
  _savePrefs();
  if (DATA) renderBestValue();
}

function setMinEdge(val) {
  MIN_EDGE = Math.max(0, Math.min(15, parseFloat(val) || 0));
  const lbl = document.getElementById('bv-min-edge-v');
  if (lbl) lbl.textContent = `${MIN_EDGE.toFixed(1)}%`;
  _savePrefs();
  if (DATA) renderBestValue();
}

function _syncBoardControlsFromPrefs() {
  document.getElementById('pm-btn-bid')?.classList.toggle('active', PRICE_MODE === 'bid');
  document.getElementById('pm-btn-now')?.classList.toggle('active', PRICE_MODE === 'now');
  const styleSel = document.getElementById('slate-style');
  if (styleSel) styleSel.value = (PRICE_MODE === 'now') ? 'ioc' : 'maker';
  const grpSel = document.getElementById('bv-group');
  if (grpSel) grpSel.value = GROUP_BY;
  const meInp = document.getElementById('bv-min-edge');
  if (meInp) meInp.value = String(MIN_EDGE);
  const meLbl = document.getElementById('bv-min-edge-v');
  if (meLbl) meLbl.textContent = `${MIN_EDGE.toFixed(1)}%`;
}
let CUR_MM_UNIV = 'ALL';
let LAST_MM_QUOTES = [];

const cleanSelection = s => String(s || '').replace(/\\s*\\((YES|NO)\\)\\s*$/i, '').replace(/\\bANYTIME_TD\\s*<1\\b/i, 'No Anytime TD').replace(/\\bANYTIME_TD\\s*>=1\\b/i, 'Anytime TD');
const escHtml = s => String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
const fmt$ = v => (v == null ? 'n/a' : (v >= 0 ? '+$' : '-$') + Math.abs(v).toFixed(2));
const fmtPct = v => (v == null ? 'n/a' : (v >= 0 ? '+' : '') + Number(v).toFixed(1) + '%');
const cls = v => (v == null ? '' : (v > 0 ? 'pos' : (v < 0 ? 'neg' : '')));
const probToAmerican = p => (!p || p <= 0 || p >= 1) ? 'n/a' : (p >= 0.5 ? '-' + Math.round((p / (1 - p)) * 100) : '+' + Math.round(((1 - p) / p) * 100));

function humanizeSlug(slug) {
  const s = String(slug || '');
  if (s.startsWith('crossd-')) return 'Polymarket Parlay Combo';
  if (s.includes('nfl-champ-')) return 'NFL Super Bowl Winner (' + s.split('-').pop().toUpperCase() + ')';
  if (s.includes('nfl-nfcchamp-')) return 'NFC Champion (' + s.split('-').pop().toUpperCase() + ')';
  if (s.includes('nfl-coty-')) return 'NFL Coach of the Year (' + s.split('-').pop().toUpperCase() + ')';
  if (s.includes('nfl-droy-')) return 'NFL Defensive Rookie of Year';
  if (s.includes('4000passyds')) return 'Season 4,000+ Passing Yards';
  if (s.includes('nfl-passyds-ou')) return 'Season Passing Yards O/U';
  if (s.includes('champq-')) return 'NFC Playoff / Champ Qualifier';
  const m = s.match(/^(aec|asc|tsc)-([a-z]+)-([a-z]+)-([a-z]+)-(\\d{4}-\\d{2}-\\d{2})(?:-(.*))?$/i);
  if (m) {
    const [, kind, sp, a, h, dt, tail] = m;
    const tag = kind === 'aec' ? 'ML' : (kind === 'asc' ? 'Spread' : 'Total');
    return `${sp.toUpperCase()} ${a.toUpperCase()} @ ${h.toUpperCase()} ${tag}${tail ? ' (' + tail.replace(/pt/g,'.') + ')' : ''}`;
  }
  return s;
}

const sigPill = p => {
  if (p.source === 'book_edge') {
    if (p.has_pinnacle && Number(p.fee_adj_ev_pct || 0) > 0) return '<span class="badge b-gold">&#9733; Pin +EV</span>';
    if (p.has_pinnacle) return '<span class="badge b-sharp">Pin Mkr</span>';
    if (p.signal_rank >= 2) return '<span class="badge b-sharp">Sharp +EV</span>';
    return '<span class="badge b-mod">Book +EV</span>';
  }
  if (p.signal_rank === 3) return '<span class="badge b-gold">&#9733; Strong</span>';
  if (p.signal_rank === 2) return '<span class="badge b-sharp">Model +EV</span>';
  return '<span class="badge b-mod">Maker +EV</span>';
};

function showTab(t) {
  if (t === 'positions') t = 'account';
  const em = document.getElementById('edge-menu');
  if (em) em.open = false;
  if (t === 'games' && CUR_TAB === 'games' && slateGame) slateGame = '';
  CUR_TAB = t;
  document.getElementById('tab-games')?.classList.toggle('hidden', t !== 'games');
  document.getElementById('tab-results')?.classList.toggle('hidden', t !== 'results');
  if (t === 'games') drawGames();
  if (t === 'results') drawResults();
  const isDeskGroup = ['combined', 'picks', 'books', 'claude', 'codex', 'mm'].includes(t);
  document.getElementById('desk-links')?.classList.toggle('hidden', !isDeskGroup);
  ['combined', 'picks', 'claude', 'codex', 'mm'].forEach(k => {
    document.getElementById('dl-' + k)?.classList.toggle('active', k === t);
  });
  const isDesk = (t === 'picks' || t === 'books' || t === 'claude' || t === 'combined' || t === 'codex');
  if (isDesk) {
    CUR_DESK_MODE = (t === 'books') ? 'books' : (t === 'claude' ? 'claude' : (t === 'combined' ? 'combined' : (t === 'codex' ? 'codex' : 'model')));
    BEST_ONLY = false;
    document.getElementById('btn-best-only')?.classList.remove('active');
  }
  document.getElementById('tab-picks')?.classList.toggle('hidden', !isDesk);
  document.getElementById('tab-gamenight')?.classList.toggle('hidden', t !== 'gamenight');
  document.getElementById('tab-proj')?.classList.toggle('hidden', t !== 'proj');
  document.getElementById('tab-mm')?.classList.toggle('hidden', t !== 'mm');
  document.getElementById('tab-claude')?.classList.toggle('hidden', t !== 'claude');
  document.getElementById('tab-trade')?.classList.toggle('hidden', t !== 'trade');
  document.getElementById('tab-account')?.classList.toggle('hidden', t !== 'account');
  document.getElementById('tab-paper')?.classList.toggle('hidden', t !== 'paper');
  document.getElementById('tab-record')?.classList.toggle('hidden', t !== 'record');
  document.getElementById('tab-arena')?.classList.toggle('hidden', t !== 'arena');
  const topActive = isDeskGroup ? 'picks' : (['record', 'results', 'arena'].includes(t) ? 'record' : t);
  ['picks', 'games', 'gamenight', 'proj', 'trade', 'paper', 'record', 'account'].forEach(k => {
    document.getElementById('nt-' + k)?.classList.toggle('active', k === topActive);
    document.getElementById('mn-' + k)?.classList.toggle('active', k === topActive);
  });
  if (isDesk) renderBestValue();
  if (t === 'gamenight') loadGamedayHub(GN_CUR_SLUG, false);
  if (t === 'proj') loadProjections(false);
  if (t === 'mm') renderMarketMaker();
  if (t === 'claude') renderClaude();
  if (t === 'arena') renderArena();
  document.getElementById('cx-paper').hidden = t !== 'codex';
  if (t === 'codex' || t === 'paper') loadPaperTracking(true);
  window.scrollTo(0, 0);
  if (t === 'trade') initTradeTab();
  else stopResetWatchTimers();
}

let PAPER_DATA = null;
let PAPER_WIN = 'all_time';

function setPaperWindow(w) {
  PAPER_WIN = w;
  ['daily', 'weekly', 'monthly', 'all_time'].forEach(k => {
    document.getElementById('pt-win-' + k)?.classList.toggle('active', k === w);
  });
  renderPaperTracking();
}

async function loadPaperTracking(force = false) {
  try {
    if (!PAPER_DATA || force) {
      const r = await fetch('/api/paper-tracking' + (force ? '?_=' + Date.now() : ''), { cache: 'no-store' });
      if (r.ok) PAPER_DATA = await r.json();
    }
    if (PAPER_DATA && PAPER_DATA.counts) {
      const cntEl = document.getElementById('pt-cnt');
      if (cntEl) cntEl.textContent = String(PAPER_DATA.counts.total_dec011_plays || 0);
    }
    if (CUR_TAB === 'paper') renderPaperTracking();
    if (CUR_TAB === 'codex') drawCxPaper();
  } catch (e) {
    console.warn('model plays load error', e);
  }
}

function drawCxPaper(){
  if(!PAPER_DATA)return;
  const d=PAPER_DATA, get=id=>document.getElementById('cx-'+id), esc=_ptEsc;
  const settled=x=>['WON','LOST','PUSH','VOID'].includes(x.current_status);
  const status=get('status').value;
  const rows=(d.codex_ledger||d.plays.filter(x=>x.provider==='codex')).filter(x=>{
    if(get('group').value==='first' && !(x.issue_utc>='2026-12-22T20:36:42Z' && x.issue_utc<'2026-12-22T20:36:59Z'))return false;
    if(get('quality').value && (get('quality').value==='verified')!==!!x.pregame_valid)return false;
    if(get('sport').value && get('sport').value!==x.sport)return false;
    if(get('market').value && get('market').value!==x.market)return false;
    return !status || (status==='Pending'?!settled(x):status==='Settled'?settled(x):status==='Withdrawn'?x.was_withdrawn:status.toUpperCase()===x.current_status);
  }).sort((a,b)=>String(a.scheduled_start_utc).localeCompare(String(b.scheduled_start_utc))||a.matchup.localeCompare(b.matchup));
  const n=k=>rows.filter(x=>x.current_status===k).length;
  const graded=rows.filter(settled), pnl=graded.reduce((s,x)=>s+x.paper_pnl,0);
  const stake=graded.filter(x=>['WON','LOST'].includes(x.current_status)).reduce((s,x)=>s+x.paper_stake,0);
  const dollars=x=>(x<0?'−$':'$')+Math.abs(x).toFixed(2);
  get('record').textContent=rows.length+' plays · '+(rows.length-graded.length)+' pending · '+n('WON')+' W / '+n('LOST')+' L / '+n('PUSH')+' push / '+n('VOID')+' void · P&L '+(graded.length?dollars(pnl):'—')+' · ROI '+(stake?(100*pnl/stake).toFixed(1)+'%':'—');
  const stamp=t=>String(t||'').slice(5,16).replace('T',' ');
  const asof=d.generated_utc;
  get('asof').textContent=rows.filter(x=>x.pregame_valid).length+' verified pregame · '+rows.filter(x=>!x.pregame_valid).length+' flagged · '+rows.filter(x=>x.was_withdrawn).length+' withdrawn · Updated '+stamp(asof)+' UTC · Five-minute schedule'+(Date.now()-Date.parse(asof)>600000?' · Delayed feed':'');
  const cell=(v,k)=>'<div><b>'+esc(v)+'</b><small>'+esc(k)+'</small></div>';
  get('list').innerHTML=rows.map(x=>{
    const ln=x.line==null?'':(' '+(x.market==='SPREAD' && x.line>0?'+':'')+x.line);
    const label=settled(x)?x.current_status+' '+dollars(x.paper_pnl):Date.parse(x.scheduled_start_utc)<=Date.now()?'Awaiting result':'Pending';
    return '<article data-paper-id="'+esc(x.issuance_id)+'">'+cell(x.matchup,x.sport+' · '+stamp(x.scheduled_start_utc))+cell(x.selection+ln,x.market+' · '+String(x.model_version).split('_').pop())+
      cell((100*x.displayed_price).toFixed(1)+'¢','Issue price')+cell((100*x.probability).toFixed(1)+'%','Model')+cell((100*x.edge).toFixed(1)+'¢','Net edge')+
      cell(label,(x.was_withdrawn?'Withdrawn':'Issued '+stamp(x.issue_utc))+(x.pregame_valid?'':' · '+(x.flags||[]).join(', ').replaceAll('_',' ').toLowerCase()))+'</article>';
  }).join('')||'<p>No plays match these filters.</p>';
}
setInterval(()=>{if(CUR_TAB==='codex'||CUR_TAB==='paper')loadPaperTracking(true)},60000);

function _ptEsc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function _ptRenderBreakdownTable(elId, labelHeader, groupMap) {
  const el = document.getElementById(elId);
  if (!el) return;
  const entries = Object.entries(groupMap || {});
  if (!entries.length) {
    el.innerHTML = '<tr><td class="sub">No official plays in this window yet.</td></tr>';
    return;
  }
  const rows = entries.map(([k, v]) => {
    const wr = v.win_rate_pct == null ? '—' : v.win_rate_pct.toFixed(1) + '%';
    const roi = v.paper_roi_pct == null ? '—' : (v.paper_roi_pct >= 0 ? '+' : '') + v.paper_roi_pct.toFixed(1) + '%';
    const uVal = Number(v.units_pnl || 0);
    const uCls = uVal > 0 ? 'pos' : (uVal < 0 ? 'neg' : '');
    const units = (uVal >= 0 ? '+' : '-') + Math.abs(uVal).toFixed(2) + 'u';
    const clv = v.avg_clv_cents == null ? '—' : ((v.avg_clv_cents >= 0 ? '+' : '') + v.avg_clv_cents.toFixed(2) + 'c (' + v.clv_n + ')');
    const rec = `${v.wins}-${v.losses}-${v.pushes || 0}P` + (v.voids ? `/${v.voids}V` : '');
    return `<tr><td><b>${_ptEsc(k)}</b></td><td class="num">${v.issued_plays}</td><td class="num">${v.unique_exposures}</td><td class="num">${v.open_plays}</td><td class="num">${rec}</td><td class="num">${wr}</td><td class="num ${uCls}">${units}</td><td class="num ${uCls}">${roi}</td><td class="num">${clv}</td></tr>`;
  }).join('');
  el.innerHTML = `<thead><tr><th>${labelHeader}</th><th class="num">Plays</th><th class="num">Uniq</th><th class="num">Open</th><th class="num">W-L-P</th><th class="num">Win%</th><th class="num">Units</th><th class="num">ROI</th><th class="num">CLV</th></tr></thead><tbody>${rows}</tbody>`;
}

function renderPaperTracking() {
  if (!PAPER_DATA) return;
  const d = PAPER_DATA;
  const win = (d.windows || {})[PAPER_WIN] || {};
  const tot = win.totals || {};
  const cnts = d.counts || {};
  const winLabels = { daily: 'Daily (24h)', weekly: 'Weekly (7d)', monthly: 'Monthly (30d)', all_time: 'All-Time (Since Dec 22, 2026)' };
  const upd = document.getElementById('pt-updated-pill');
  if (upd) upd.textContent = `${winLabels[PAPER_WIN] || PAPER_WIN} • Showing ${tot.issued_plays || 0} issued (${tot.settled_plays || 0} graded) • All-Time Total: ${cnts.total_dec011_plays || 0} (${cnts.settled_plays || 0} graded) • Updated ${d.generated_utc || ''}`;
  const cntEl = document.getElementById('pt-cnt');
  if (cntEl) cntEl.textContent = String(tot.issued_plays != null ? tot.issued_plays : (cnts.total_dec011_plays || 0));

  const kpiEl = document.getElementById('pt-kpi-row');
  if (kpiEl) {
    const wr = tot.win_rate_pct == null ? '—' : tot.win_rate_pct.toFixed(1) + '%';
    const roi = tot.paper_roi_pct == null ? '—' : (tot.paper_roi_pct >= 0 ? '+' : '') + tot.paper_roi_pct.toFixed(1) + '%';
    const uVal = Number(tot.units_pnl || 0);
    const units = (uVal >= 0 ? '+' : '-') + Math.abs(uVal).toFixed(2) + 'u';
    const clv = tot.avg_clv_cents == null ? '— (0)' : ((tot.avg_clv_cents >= 0 ? '+' : '') + tot.avg_clv_cents.toFixed(2) + 'c (' + tot.clv_n + ')');
    const card = (lbl, val, sub) => `<div class="card" style="padding:10px 12px;"><div class="sub" style="font-size:11px;">${lbl}</div><div style="font-size:19px;font-weight:800;margin-top:2px;">${val}</div><div class="sub" style="font-size:11px;margin-top:2px;">${sub}</div></div>`;
    kpiEl.innerHTML =
      card('Official Plays', tot.issued_plays || 0, `Pregame Valid: ${(win.pregame_valid_totals || {}).issued_plays || 0}`) +
      card('Unique Exposures', tot.unique_exposures || 0, 'Deduped (sport+market+side)') +
      card('Open / Upcoming', tot.open_plays || 0, `Withdrawn (still graded): ${tot.withdrawn_plays || 0}`) +
      card('Graded Record', `${tot.wins || 0}-${tot.losses || 0}-${tot.pushes || 0}P`, `Win Rate: ${wr} • Voids: ${tot.voids || 0}`) +
      card('Model Units & ROI', units, `ROI: ${roi} (calculated model)`) +
      card('Avg CLV & Flags', clv, `Stale: ${tot.stale_quote_flags || 0} • Late: ${tot.late_exceptions || 0}`);
  }

  _ptRenderBreakdownTable('pt-tbl-tier', 'Qualification Tier', win.by_qualification_tier || {});
  _ptRenderBreakdownTable('pt-tbl-agent', 'Agent', win.by_agent);
  _ptRenderBreakdownTable('pt-tbl-sport', 'Sport', win.by_sport);
  _ptRenderBreakdownTable('pt-tbl-market', 'Market', win.by_market);
  _ptRenderBreakdownTable('pt-tbl-unique-consensus', '1-Agent-1-Vote Bucket', win.unique_consensus_record || {});
  _ptRenderBreakdownTable('pt-tbl-consensus', 'Agreement Bucket', win.consensus_disagreement);
  _ptRenderBreakdownTable('pt-tbl-model', 'Model Version', win.by_model_version);
  renderRegistryAndIndependence();

  const challEl = document.getElementById('pt-tbl-challengers');
  const challSum = document.getElementById('pt-chall-summary');
  if (challEl) {
    const chList = d.prospective_challengers || [];
    const activeN = chList.filter(c => c.status === 'ACTIVE_PROSPECTIVE').length;
    const totalFc = chList.reduce((acc, c) => acc + (c.forecasts_recorded || 0), 0);
    const totalExpPl = chList.reduce((acc, c) => acc + (c.issued_plays || 0), 0);
    if (challSum) {
      challSum.textContent = `${activeN}/${chList.length} active • ${totalFc} pregame forecasts recorded • ${totalExpPl} experimental plays (separate from Qualified Official)`;
    }
    const crows = chList.map(c => {
      const isAct = c.status === 'ACTIVE_PROSPECTIVE';
      const stPill = isAct
        ? '<span class="pill live" style="font-size:10px;padding:1px 5px;">ACTIVE</span>'
        : '<span class="pill" style="border-color:#d29922;color:#d29922;font-size:10px;padding:1px 5px;">' + _ptEsc(c.status || 'PENDING') + '</span>';
      const roi = c.paper_roi_pct == null ? '—' : ((c.paper_roi_pct >= 0 ? '+' : '') + Number(c.paper_roi_pct).toFixed(1) + '%');
      const uVal = Number(c.units_pnl || 0);
      const uTxt = (c.wins || c.losses || c.pushes) ? ((uVal >= 0 ? '+' : '-') + Math.abs(uVal).toFixed(2) + 'u') : '0.00u';
      const clv = c.avg_clv_cents == null ? '—' : ((c.avg_clv_cents >= 0 ? '+' : '') + Number(c.avg_clv_cents).toFixed(2) + 'c (' + (c.clv_n || 0) + ')');
      const samp = (c.latest_sample_forecasts || []).slice(0, 2).map(s => {
        const pH = s.p_home == null ? '—' : (Number(s.p_home) * 100).toFixed(1) + '%';
        const mTxt = s.pred_margin == null ? '' : (' m=' + (Number(s.pred_margin) >= 0 ? '+' : '') + Number(s.pred_margin).toFixed(1));
        return `${_ptEsc(s.matchup)} (H ${pH}${mTxt}, ${_ptEsc((s.scheduled_start_utc || '').slice(5, 16))}Z)`;
      }).join('<br>');
      return `<tr>
        <td><b>${_ptEsc(c.agent)}</b></td>
        <td>${_ptEsc(c.sport)}</td>
        <td><b>${_ptEsc(c.model_version)}</b><div class="sub" style="font-size:10px;">${_ptEsc(c.model_family || '')}${c.kenpom_used ? ' &bull; KenPom PIT' : ''}</div></td>
        <td>${stPill}</td>
        <td class="num"><b>${c.forecasts_recorded || 0}</b><div class="sub" style="font-size:10px;">${c.upcoming_forecasts || 0} upc</div></td>
        <td class="sub" style="font-size:10.5px;">${_ptEsc((c.last_inference_utc || '—').slice(0, 19))}</td>
        <td class="num">${c.issued_plays || 0}<div class="sub" style="font-size:10px;">${c.open_plays || 0} open</div></td>
        <td class="num">${c.wins || 0}-${c.losses || 0}-${c.pushes || 0}P</td>
        <td class="num">${uTxt}<div class="sub" style="font-size:10px;">${roi}</div></td>
        <td class="num">${clv}</td>
        <td class="sub" style="font-size:10px;">${samp || _ptEsc((c.notes || '—').slice(0, 90))}</td>
      </tr>`;
    }).join('');
    challEl.innerHTML = `<thead><tr><th>Agent</th><th>Sport</th><th>Model Version</th><th>Status</th><th class="num">Forecasts</th><th>Last Inference (UTC)</th><th class="num">Exp Plays</th><th class="num">W-L-P</th><th class="num">Units / ROI</th><th class="num">CLV</th><th>Sample Saved Pregame Forecasts / Notes</th></tr></thead><tbody>${crows || '<tr><td colspan="11" class="sub">No prospective experimental challengers registered.</td></tr>'}</tbody>`;
  }

  const avEl = document.getElementById('pt-tbl-avail');
  if (avEl) {
    const arows = (d.availability || []).map(a => {
      const badge = a.status === 'ACTIVE' ? '<span class="pill live">ACTIVE</span>' : '<span class="pill" style="border-color:#ff7b72;color:#ff7b72;">UNAVAILABLE</span>';
      return `<tr><td><b>${_ptEsc(a.provider)}</b></td><td>${_ptEsc(a.sport)}</td><td>${badge}</td><td>${_ptEsc((a.model_versions || []).join(', ') || '—')}</td><td class="num">${a.forecasts_recorded || 0}</td><td class="num">${a.issued_plays_dec011 || 0}</td><td class="sub">${_ptEsc(a.last_write_utc || '—')}</td><td class="sub">${_ptEsc(a.note || '')}</td></tr>`;
    }).join('');
    avEl.innerHTML = `<thead><tr><th>Agent</th><th>Sport</th><th>Status</th><th>Model Version(s)</th><th class="num">Forecasts</th><th class="num">Official Plays</th><th>Last Refresh (UTC)</th><th>Notes</th></tr></thead><tbody>${arows}</tbody>`;
  }

  const fView = document.getElementById('pt-view')?.value || 'ALL';
  const fAg = document.getElementById('pt-agent')?.value || 'ALL';
  const fSp = document.getElementById('pt-sport')?.value || 'ALL';
  const fMk = document.getElementById('pt-market')?.value || 'ALL';
  const fTier = document.getElementById('pt-tier')?.value || 'ALL';
  const srcList = (fView === 'GRADED' && d.recently_graded) ? d.recently_graded : (d.plays || []);
  const nowMs = Date.parse(d.generated_utc || '') || Date.now();
  const winCutoffMs = PAPER_WIN === 'daily' ? (nowMs - 86400e3) : (PAPER_WIN === 'weekly' ? (nowMs - 7 * 86400e3) : (PAPER_WIN === 'monthly' ? (nowMs - 30 * 86400e3) : 0));
  const plays = srcList.filter(p => {
    if (winCutoffMs > 0) {
      const pMs = Date.parse(p.issue_utc || '');
      if (Number.isFinite(pMs) && pMs < winCutoffMs) return false;
    }
    if (fAg !== 'ALL' && p.provider !== fAg) return false;
    if (fSp !== 'ALL' && p.sport !== fSp) return false;
    if (fMk !== 'ALL' && p.market !== fMk) return false;
    const pTier = String(p.qualification_tier || 'QUALIFIED_OFFICIAL');
    if (fTier !== 'ALL' && pTier !== fTier) return false;
    const st = String(p.current_status || 'OPEN').toUpperCase();
    if (fView === 'TODAY' && !p.is_today) return false;
    if (fView === 'UPCOMING' && !p.is_upcoming) return false;
    if (fView === 'GRADED' && !['WON', 'LOST', 'PUSH', 'VOID'].includes(st)) return false;
    if (fView === 'WITHDRAWN' && !p.was_withdrawn) return false;
    if (fView === 'FLAGGED' && (!p.flags || !p.flags.length)) return false;
    return true;
  });
  const shownEl = document.getElementById('pt-plays-shown');
  if (shownEl) shownEl.textContent = String(plays.length);
  const plEl = document.getElementById('pt-tbl-plays');
  if (plEl) {
    const fmtPx = x => x == null ? '—' : (Number(x) * 100).toFixed(1) + 'c';
    const prows = plays.slice(0, 250).map(p => {
      const origPx = fmtPx(p.displayed_price);
      const curPx = fmtPx(p.current_price);
      const clsPx = fmtPx(p.closing_price);
      const clv = p.clv_cents == null ? '—' : ((p.clv_cents >= 0 ? '+' : '') + Number(p.clv_cents).toFixed(1) + 'c');
      const prob = p.probability == null ? '—' : (p.probability * 100).toFixed(1) + '%';
      const uTxt = ['WON', 'LOST', 'PUSH', 'VOID'].includes(String(p.current_status || '').toUpperCase())
        ? ((p.units_pnl >= 0 ? '+' : '-') + Math.abs(p.units_pnl || 0).toFixed(2) + 'u')
        : '—';
      const flg = (p.flags && p.flags.length) ? ' [' + p.flags.join(',') + ']' : '';
      const pTier = String(p.qualification_tier || 'QUALIFIED_OFFICIAL');
      const tBadge = pTier === 'PROSPECTIVE_EXPERIMENTAL'
        ? ' <span class="pill" style="border-color:#58a6ff;color:#58a6ff;font-size:9px;padding:0 4px;">EXP</span>'
        : (pTier === 'LEGACY_PRESERVED' ? ' <span class="pill" style="font-size:9px;padding:0 4px;">LEG</span>' : '');
      return `<tr><td><b>${_ptEsc(p.provider)}</b>${tBadge}<div class="sub" style="font-size:10.5px;">${_ptEsc(p.model_version)}</div></td><td>${_ptEsc(p.sport)}</td><td>${_ptEsc(p.market)}</td><td><b>${_ptEsc(p.selection)}</b><div class="sub" style="font-size:10.5px;">${_ptEsc(p.matchup)}</div></td><td class="num">${origPx}</td><td class="num">${curPx}</td><td class="num">${clsPx}</td><td class="num">${clv}</td><td class="num">${prob}</td><td class="num">${uTxt}</td><td>${_ptEsc(p.current_status || 'OPEN')}<div class="sub" style="font-size:10px;">${_ptEsc(flg)}</div></td><td class="sub" style="font-size:10.5px;">${_ptEsc((p.issue_utc || '').slice(5, 16))}<br>${_ptEsc((p.scheduled_start_utc || '').slice(5, 16))}</td></tr>`;
    }).join('');
    plEl.innerHTML = `<thead><tr><th>Agent / Model</th><th>Sport</th><th>Mkt</th><th>Selection / Matchup</th><th class="num">Orig</th><th class="num">Curr</th><th class="num">Close</th><th class="num">CLV</th><th class="num">Prob</th><th class="num">Units</th><th>Status / Flags</th><th>Issued / Start (UTC)</th></tr></thead><tbody>${prows || '<tr><td colspan="12" class="sub">No matching plays.</td></tr>'}</tbody>`;
  }

  const preEl = document.getElementById('pt-precutover');
  if (preEl && d.pre_cutover_preserved) {
    const pre = d.pre_cutover_preserved;
    const items = Object.entries(pre.ledgers || {}).map(([name, info]) =>
      `${name}: ${info.rows} rows (${info.wins}W-${info.losses}L, ${info.pending} pending, ${info.first_utc || '?'} .. ${info.last_utc || '?'})`
    ).join(' &bull; ');
    preEl.innerHTML = `${_ptEsc(pre.note)} Total preserved legacy rows: <b>${pre.total_legacy_rows || 0}</b>.<br>${items}`;
  }
}

setTimeout(() => loadPaperTracking(false), 1200);

let OFFICIAL_PLAYS_DATA = null;
let MODEL_REGISTRY_DATA = null;

async function loadModelRegistry(force = false) {
  try {
    if (!MODEL_REGISTRY_DATA || force) {
      const r = await fetch('/api/model-registry' + (force ? '?_=' + Date.now() : ''), { cache: 'no-store' });
      if (r.ok) MODEL_REGISTRY_DATA = await r.json();
    }
    const mvSel = document.getElementById('op-model');
    if (mvSel && MODEL_REGISTRY_DATA && Array.isArray(MODEL_REGISTRY_DATA.models)) {
      const prev = mvSel.value || 'ALL';
      const primModels = MODEL_REGISTRY_DATA.models.filter(m => ['PRIMARY_ACTIVE', 'PROSPECTIVE_EXPERIMENTAL', 'UNAVAILABLE'].includes(m.model_role));
      const opts = ['<option value="ALL">All Registered Versions</option>'].concat(
        primModels.map(m => `<option value="${_ptEsc(m.model_version)}">${_ptEsc(m.agent)} &bull; ${_ptEsc(m.sport)} &bull; ${_ptEsc(m.model_version)} (${_ptEsc(m.model_role)})</option>`)
      );
      mvSel.innerHTML = opts.join('');
      if ([...mvSel.options].some(o => o.value === prev)) mvSel.value = prev;
    }
    renderRegistryAndIndependence();
  } catch (e) {
    console.warn('model registry load error', e);
  }
}

async function loadOfficialPlays(force = false) {
  try {
    if (!OFFICIAL_PLAYS_DATA || force) {
      const r = await fetch('/api/official-plays' + (force ? '?refresh=1&_=' + Date.now() : ''), { cache: 'no-store' });
      if (r.ok) OFFICIAL_PLAYS_DATA = await r.json();
    }
    renderOfficialPlays();
    renderRegistryAndIndependence();
  } catch (e) {
    console.warn('official plays load error', e);
  }
}

function _opFmtAgentCell(cell) {
  if (!cell || cell.status !== 'ACTIVE' || cell.prob_selection == null) {
    const rsn = (cell && cell.reason) ? cell.reason : 'Model unavailable';
    const lastInf = (cell && cell.last_inference_utc) ? ('Last: ' + cell.last_inference_utc.slice(5, 16) + 'Z') : 'No prior run';
    const mv = (cell && cell.model_version) ? cell.model_version : 'unregistered';
    return `<span class="pill" style="border-color:#ff7b72;color:#ff7b72;font-size:10px;padding:1px 5px;" title="${_ptEsc(rsn)}">UNAVAILABLE</span><div class="sub" style="font-size:10px;" title="${_ptEsc(rsn)}">${_ptEsc(mv)} &bull; ${_ptEsc(lastInf)}</div>`;
  }
  const pTxt = (cell.prob_selection * 100).toFixed(1) + '%';
  const ev = cell.pricing_selection ? cell.pricing_selection.net_ev_after_gross_fees : null;
  const evTxt = ev == null ? '' : ` (${ev >= 0 ? '+' : ''}${(ev * 100).toFixed(1)}c)`;
  const evCls = ev != null && ev > 0 ? 'pos' : 'sub';
  const hr = cell.historical_record || {};
  const recTxt = (hr.wins != null && (hr.wins + hr.losses) > 0) ? `${hr.wins}-${hr.losses}` : '0-0';
  return `<b>${pTxt}</b> <span class="${evCls}" style="font-size:10.5px;">${evTxt}</span><div class="sub" style="font-size:10px;">${_ptEsc(cell.model_version)} &bull; ${recTxt}</div>`;
}

function addOfficialPlayToSlip(mslug, side) {
  if (!OFFICIAL_PLAYS_DATA) return;
  const row = (OFFICIAL_PLAYS_DATA.plays || []).find(r => r.market_slug === mslug && r.side === side);
  if (!row) return;
  const pr = row.pricing || {};
  const synthetic = {
    market_slug: row.market_slug,
    side: row.side,
    sport: row.sport,
    market_type: row.market,
    line: row.line,
    matchup: row.matchup,
    selection: row.selection,
    price_paid: pr.executable_best_ask,
    fee_per_contract: pr.gross_api_fee,
    effective_cost: pr.all_in_executable_cost,
    maker_bid_price: pr.resting_bid_price != null ? pr.resting_bid_price : pr.executable_best_ask,
    raw_model_prob: row.consensus ? row.consensus.prob_selection : 0.5,
    start_time: row.scheduled_start_utc,
  };
  if (typeof SLIP_MAP === 'object' && SLIP_MAP !== null) {
    SLIP_MAP[row.market_slug] = synthetic;
  }
  if (typeof DATA === 'object' && DATA !== null) {
    DATA.best_value_bets = DATA.best_value_bets || [];
    if (!DATA.best_value_bets.some(x => x.market_slug === row.market_slug)) {
      DATA.best_value_bets.push(synthetic);
    }
  }
  if (typeof toggleSlip === 'function') toggleSlip(row.market_slug);
}

function renderOfficialPlays() {
  const tbl = document.getElementById('op-tbl-plays');
  const kpiEl = document.getElementById('op-summary-kpis');
  const updEl = document.getElementById('op-updated-pill');
  const cntEl = document.getElementById('op-shown-cnt');
  if (!tbl || !OFFICIAL_PLAYS_DATA) return;
  const d = OFFICIAL_PLAYS_DATA;
  const c = d.counts || {};
  if (updEl) {
    updEl.textContent = `Updated ${d.generated_utc || ''} • ${c.total_markets_evaluated || 0} live markets • ${c.multi_agent_consensus_count || 0} multi-agent • ${c.positive_net_ev_count || 0} +EV (Gross Fee)`;
  }
  const bvBadge = document.getElementById('bv-cnt');
  if (bvBadge) bvBadge.textContent = String(c.positive_net_ev_count || 0);

  if (kpiEl) {
    const card = (lbl, val, sub) => `<div style="background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:7px 10px;"><div class="sub" style="font-size:10.5px;">${lbl}</div><div style="font-size:16px;font-weight:800;margin-top:2px;">${val}</div><div class="sub" style="font-size:10px;">${sub}</div></div>`;
    kpiEl.innerHTML =
      card('Evaluated Markets', c.total_markets_evaluated || 0, 'Upcoming pregame main lines') +
      card('+Net EV (Gross Fee)', c.positive_net_ev_count || 0, 'Executable bestAsk + gross API fee') +
      card('Multi-Agent (2+ Votes)', c.multi_agent_consensus_count || 0, 'Strictly 1 vote per agent') +
      card('Single-Agent / Unavail', `${c.single_agent_only_count || 0} / ${c.all_unavailable_count || 0}`, 'Zero legacy fallback');
  }

  const fAg = document.getElementById('op-agent')?.value || 'ALL';
  const fSp = document.getElementById('op-sport')?.value || 'ALL';
  const fMk = document.getElementById('op-market')?.value || 'ALL';
  const fMv = document.getElementById('op-model')?.value || 'ALL';
  const fEv = Number(document.getElementById('op-min-ev')?.value || -999);
  const fVal = document.getElementById('op-val')?.value || 'ALL';
  const fQ = (document.getElementById('op-search')?.value || '').trim().toLowerCase();

  const rows = (d.plays || []).filter(r => {
    if (fSp !== 'ALL' && r.sport !== fSp) return false;
    if (fMk !== 'ALL' && r.market !== fMk) return false;
    if (fVal !== 'ALL' && r.validation_status !== fVal) return false;
    if (fAg === 'CONSENSUS2' && (!r.consensus || r.consensus.vote_count < 2)) return false;
    if (['antigravity', 'claude', 'codex'].includes(fAg)) {
      const cell = (r.agents || {})[fAg];
      if (!cell || cell.status !== 'ACTIVE') return false;
    }
    if (fMv !== 'ALL') {
      const hasMv = Object.values(r.agents || {}).some(a => a && a.model_version === fMv);
      if (!hasMv) return false;
    }
    const ev = (r.pricing || {}).net_ev_after_gross_fees;
    if (fEv > -900 && (ev == null || ev < fEv)) return false;
    if (fQ && !(`${r.matchup} ${r.selection} ${r.sport} ${r.market}`).toLowerCase().includes(fQ)) return false;
    return true;
  });

  if (cntEl) cntEl.textContent = `Showing ${rows.length} of ${(d.plays || []).length} markets`;

  const htmlRows = rows.slice(0, 120).map(r => {
    const pr = r.pricing || {};
    const cons = r.consensus || {};
    const ag = r.agents || {};
    const fr = r.data_freshness || {};
    const askTxt = pr.executable_best_ask != null ? (pr.executable_best_ask * 100).toFixed(1) + 'c' : '—';
    const feeTxt = pr.gross_api_fee != null ? '+' + (pr.gross_api_fee * 100).toFixed(1) + 'c fee' : '';
    const bidTxt = pr.resting_bid_price != null ? (pr.resting_bid_price * 100).toFixed(1) + 'c (unfilled)' : '—';
    const consTxt = cons.prob_selection != null ? (cons.prob_selection * 100).toFixed(1) + '%' : 'UNAVAILABLE';
    const ev = pr.net_ev_after_gross_fees;
    const slip = pr.slippage_adjusted_ev;
    const evTxt = ev != null ? `${ev >= 0 ? '+' : ''}${(ev * 100).toFixed(1)}c` : '—';
    const roiTxt = pr.net_ev_roi_pct != null ? `${pr.net_ev_roi_pct >= 0 ? '+' : ''}${pr.net_ev_roi_pct.toFixed(1)}%` : '—';
    const slipTxt = slip != null ? `${slip >= 0 ? '+' : ''}${(slip * 100).toFixed(1)}c` : '—';
    const evCls = ev != null && ev > 0 ? 'pos' : (ev != null && ev < 0 ? 'neg' : '');
    const disTxt = r.model_disagreement_pp != null ? `${r.model_disagreement_pp.toFixed(1)}pp` : '—';
    const qAge = fr.quote_age_seconds != null ? `${Math.round(fr.quote_age_seconds / 60)}m ago` : '—';
    const clvTxt = pr.clv_cents != null ? `${pr.clv_cents >= 0 ? '+' : ''}${Number(pr.clv_cents).toFixed(1)}c` : 'Unavail';
    const origTxt = pr.original_issued_price != null ? `Orig ${(pr.original_issued_price * 100).toFixed(1)}c` : 'Not issued';
    const mktRec = r.historical_market_record || {};
    const mktRecTxt = (mktRec.wins != null && (mktRec.wins + mktRec.losses) > 0)
      ? `${mktRec.wins}-${mktRec.losses} (${mktRec.paper_roi_pct >= 0 ? '+' : ''}${Number(mktRec.paper_roi_pct || 0).toFixed(1)}%)`
      : 'No graded sample';
    const valBadge = r.validation_status === 'VALIDATED'
      ? '<span class="pill live" style="font-size:10px;padding:1px 5px;">VALIDATED</span>'
      : (r.validation_status === 'UNAVAILABLE'
        ? '<span class="pill" style="border-color:#ff7b72;color:#ff7b72;font-size:10px;padding:1px 5px;">UNAVAILABLE</span>'
        : '<span class="pill warn" style="font-size:10px;padding:1px 5px;">EXPERIMENTAL</span>');
    const lnDisp = r.line != null ? ` (${r.line > 0 && r.market === 'SPREAD' ? '+' : ''}${r.line})` : '';
    return `<tr>
      <td><b>${_ptEsc(r.matchup)}</b><div class="sub" style="font-size:10.5px;">${_ptEsc(r.sport)} &bull; ${_ptEsc((r.scheduled_start_utc || '').slice(5, 16))}Z</div></td>
      <td><b>${_ptEsc(r.selection)}</b><div class="sub" style="font-size:10.5px;">${_ptEsc(r.market)}${_ptEsc(lnDisp)} &bull; ${valBadge}</div></td>
      <td class="num"><b>${askTxt}</b><div class="sub" style="font-size:10px;">${feeTxt}</div><div class="sub" style="font-size:10px;color:#8b949e;" title="Unfilled resting bid is NOT immediately executable">Bid: ${bidTxt}</div></td>
      <td>${_opFmtAgentCell(ag.antigravity)}</td>
      <td>${_opFmtAgentCell(ag.claude)}</td>
      <td>${_opFmtAgentCell(ag.codex)}</td>
      <td class="num"><b>${consTxt}</b><div class="sub" style="font-size:10px;">${cons.vote_count || 0} vote${cons.vote_count === 1 ? '' : 's'} &bull; ${_ptEsc(cons.primary_method || '')}</div><div class="sub" style="font-size:10px;">Disagree: ${disTxt}</div></td>
      <td class="num ${evCls}"><b>${evTxt}</b> (${roiTxt})<div class="sub" style="font-size:10px;">+1c slip: ${slipTxt}</div></td>
      <td><span class="sub" style="font-size:10.5px;"><b>${_ptEsc(r.official_play_status)}</b></span><div class="sub" style="font-size:10px;">Quote: ${qAge}${fr.quote_stale ? ' [STALE]' : ''}</div><div class="sub" style="font-size:10px;">${origTxt} &bull; CLV: ${clvTxt}</div><div class="sub" style="font-size:10px;">Mkt hist: ${mktRecTxt}</div></td>
      <td style="text-align:center;"><button class="qbtn" onclick="addOfficialPlayToSlip('${_ptEsc(r.market_slug)}','${_ptEsc(r.side)}')">+ Bet</button></td>
    </tr>`;
  }).join('');

  tbl.innerHTML = `<thead><tr>
    <th>Game &amp; Start (UTC)</th>
    <th>Selection / Market / Tier</th>
    <th class="num">Exec BestAsk / Bid</th>
    <th>Antigravity</th>
    <th>Claude</th>
    <th>Codex</th>
    <th class="num">1-Vote Consensus</th>
    <th class="num">Net EV (Gross Fee)</th>
    <th>Status / Freshness / CLV</th>
    <th>Slip</th>
  </tr></thead><tbody>${htmlRows || '<tr><td colspan="10" class="sub">No markets match the current filters.</td></tr>'}</tbody>`;
}

function renderRegistryAndIndependence() {
  const indEl = document.getElementById('pt-ind-audit');
  if (indEl && OFFICIAL_PLAYS_DATA && OFFICIAL_PLAYS_DATA.independence_diagnostics) {
    const id = OFFICIAL_PLAYS_DATA.independence_diagnostics;
    const primPairs = (id.primary_registered_models || {}).pairs || {};
    const legPairs = (id.legacy_comparison_archive || {}).pairs || {};
    const legCur = (id.legacy_comparison_archive || {}).current_snapshot_overlap || {};
    const cb = id.combiner_benchmark || {};
    const fmt = v => v == null ? '—' : Number(v).toFixed(4);
    const pct = v => v == null ? '—' : Number(v).toFixed(1) + '%';

    const pRows = Object.entries(primPairs).map(([k, v]) =>
      `<tr><td><b>${_ptEsc(k)}</b> (Primary)</td><td class="num">${v.n_matched_forecasts || 0}</td><td class="num">${fmt(v.raw_prob_corr)}</td><td class="num">${pct(v.within_1pp_pct)} (${v.within_1pp_count || 0})</td><td class="num">${fmt(v.market_relative_residual_corr)}</td><td class="num">${fmt(v.forecast_error_corr)}</td><td class="num">${pct(v.identical_selection_pct)}</td></tr>`
    ).join('');
    const lRows = Object.entries(legPairs).map(([k, v]) =>
      `<tr style="opacity:0.8;"><td>${_ptEsc(k)} (Quarantined Legacy)</td><td class="num">${v.n_matched || 0}</td><td class="num">${fmt(v.raw_prob_corr)}</td><td class="num">${pct(v.within_1pp_pct)} (${v.within_1pp_count || 0})</td><td class="num">${fmt(v.market_relative_residual_corr)}</td><td class="num">${fmt(v.forecast_error_corr)}</td><td class="num">${pct(v.identical_selection_pct)}</td></tr>`
    ).join('');

    const cbRows = Object.entries(cb.methods || {}).map(([m, v]) =>
      `<tr><td><b>${_ptEsc(m)}</b></td><td class="num">${v.n || 0}</td><td class="num">${v.brier != null ? Number(v.brier).toFixed(5) : '—'}</td><td class="num">${v.log_loss != null ? Number(v.log_loss).toFixed(5) : '—'}</td></tr>`
    ).join('');

    indEl.innerHTML = `
      <div class="sub" style="margin-bottom:8px;">
        <b>Legacy Clone Root Cause Proven:</b> Deprecated <code>/api/comparison</code> clones (<code>original</code> vs <code>codex</code>) overlapped within 1pp on <b>${legCur.within_1pp_count || 0}/${legCur.n_markets || 0} (${legCur.within_1pp_pct || 0}%)</b> live lines (r=${fmt(legCur.raw_prob_corr)}) because both executed the same legacy <code>ConfigurableEnsemble</code>. Independent registered primary models below eliminate this clone overlap.
      </div>
      <div class="scroll" style="margin-bottom:10px;">
        <table style="width:100%;"><thead><tr><th>Pair</th><th class="num">Matched</th><th class="num">Raw r</th><th class="num">Within 1pp</th><th class="num">Mkt-Rel r</th><th class="num">Error r</th><th class="num">Same Side</th></tr></thead><tbody>${pRows}${lRows}</tbody></table>
      </div>
      <div style="font-weight:700;margin-bottom:4px;">Walk-Forward OOS Combiner Comparison (Strictly Earlier Settled Weights, n=${cb.n_multi_agent_settled_markets || 0} multi-agent markets)</div>
      <div class="scroll">
        <table style="width:100%;"><thead><tr><th>Combiner Method</th><th class="num">Settled N</th><th class="num">Brier (lower better)</th><th class="num">Log-Loss (lower better)</th></tr></thead><tbody>${cbRows || '<tr><td colspan="4" class="sub">Awaiting settled multi-agent primary markets.</td></tr>'}</tbody></table>
      </div>`;
  }

  const regTbl = document.getElementById('pt-tbl-registry');
  const regProv = document.getElementById('pt-reg-prov');
  if (regTbl && MODEL_REGISTRY_DATA) {
    const lp = MODEL_REGISTRY_DATA.live_provenance || {};
    if (regProv) {
      regProv.textContent = `Warehouse: ${lp.warehouse_release || '—'} (${(lp.warehouse_total_rows || 0).toLocaleString()} rows) • Discovery Lab: ${lp.discovery_lab_release || '—'} • KenPom PIT: ${lp.kenpom_snapshot_date || '—'}`;
    }
    const rRows = (MODEL_REGISTRY_DATA.models || []).map(m => {
      const roleCls = m.model_role === 'PRIMARY_ACTIVE' ? 'live' : (m.model_role === 'UNAVAILABLE' ? '' : 'warn');
      const roleStyle = m.model_role === 'UNAVAILABLE' ? 'border-color:#ff7b72;color:#ff7b72;' : '';
      const rec = m.all_time_record || {};
      const recStr = `${rec.wins || 0}-${rec.losses || 0}-${rec.pushes || 0}P`;
      return `<tr>
        <td><b>${_ptEsc(m.agent)}</b></td>
        <td>${_ptEsc(m.sport)}</td>
        <td><span class="pill ${roleCls}" style="font-size:10px;padding:1px 5px;${roleStyle}">${_ptEsc(m.model_role)}</span></td>
        <td><b>${_ptEsc(m.model_version)}</b><div class="sub" style="font-size:10px;">hash: ${_ptEsc(m.artifact_hash || '—')} &bull; mkts: ${_ptEsc((m.markets || []).join(','))}</div></td>
        <td class="sub" style="font-size:10.5px;">Cutoff: ${_ptEsc(m.training_cutoff || '—')}<br>WH: ${_ptEsc(m.warehouse_release || '—')}<br>KP: ${m.kenpom_usage ? _ptEsc(m.kenpom_snapshot_date || 'yes') : 'no'} &bull; DL: ${m.discovery_lab_usage ? 'yes' : 'no'}</td>
        <td class="sub" style="font-size:10.5px;">${_ptEsc(m.eligibility || '—')}${m.unavailable_reason ? '<br><span style="color:#ff7b72;">' + _ptEsc(m.unavailable_reason) + '</span>' : ''}</td>
        <td class="sub" style="font-size:10.5px;">${_ptEsc((m.last_successful_inference_utc || '—').slice(0, 19))}<br>Up: ${m.upcoming_games_forecast || 0}</td>
        <td class="num">${recStr}<div class="sub" style="font-size:10px;">${_ptEsc(m.validation_status || '')}</div></td>
      </tr>`;
    }).join('');
    regTbl.innerHTML = `<thead><tr><th>Agent</th><th>Sport</th><th>Role</th><th>Version / Hash</th><th>Provenance</th><th>Eligibility / Status</th><th>Last Inference</th><th class="num">All-Time / Tier</th></tr></thead><tbody>${rRows}</tbody>`;
  }
}

setTimeout(() => { loadModelRegistry(false); loadOfficialPlays(false); }, 600);
setInterval(() => { if (CUR_TAB === 'picks' || CUR_TAB === 'paper') loadOfficialPlays(true); }, 90000);


// Claude board: its own read-only file and endpoint. Orders use the dashboard's normal preview and confirm steps.
let CLAUDE = null;
// claude_v3: where our model added nothing to the market in testing, the fair price is the market's.
const cvAnchored = s => !!(((CLAUDE || {}).market_test || {})[s] || {}).anchor;
// A sport whose model earned no weight next to the market price is never shown on our model's number alone.
const cvOwnOk = s => (((CLAUDE || {}).market_test || {})[s] || {}).own_view !== false;
const cvPriced = (g, m) => !cvAnchored(g.sport) || m.fair == null ? m : { ...m, anchored: true, raw: m.model, model: m.fair, edge: m.fair_edge, maker_edge: m.fair == null || m.maker_bid == null ? null : m.fair - m.maker_bid };
const cvCheck = m => m.pinnacle == null ? 'NONE' : Math.abs(m.model - m.pinnacle) > 0.12 ? 'NEWS' : m.pinnacle_edge > 0 ? 'TAKER' : m.pinnacle_maker_edge > 0 ? 'MAKER' : 'NO';
const cvAgrees = m => (m.edge > 0 && cvCheck(m) === 'TAKER') || (m.maker_edge > 0 && ['TAKER', 'MAKER'].includes(cvCheck(m)));
const cvPct = v => v == null ? '–' : (100 * v).toFixed(1) + '%';
const cvSigned = v => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(1);
const cvEdge = v => v == null ? '–' : (v >= 0 ? '+' : '−') + Math.abs(100 * v).toFixed(1) + '¢';

// EV: expected profit as a share of what you pay (price plus fee for a taker, the bid alone for a maker).
const cvTakerEv = (m, edge) => edge == null ? null : edge / (m.ask + m.fee);
const cvMakerEv = (m, edge) => edge == null || !m.maker_bid ? null : edge / m.maker_bid;
const cvEv = v => v == null ? '–' : cvSigned(100 * v) + '%';

async function loadClaude() {
  if (window.__STATIC_OVERVIEW__) { document.getElementById('nt-claude')?.classList.add('hidden'); return; }
  try {
    const r = await fetch('/api/claude-v1');
    CLAUDE = r.ok ? await r.json() : null;
  } catch (e) { CLAUDE = null; }
  renderClaude();
  if (ARENA_VIEW==='saved' && CUR_TAB==='arena') renderArena();
}

function renderClaudeMaker() {
  const box = document.getElementById('cv-maker');
  const mk = CLAUDE && CLAUDE.maker;
  if (!mk || !mk.groups) { box.innerHTML = '<b>Paper maker bids</b><div class="sub">Tracking starts at the next refresh.</div>'; return; }
  const pct = (n, d) => d ? `${n} (${Math.round(100 * n / d)}%)` : '–';
  const roi = r => r.roi_pct == null ? '–' : `${cvSigned(r.roi_pct)}% <span class="sub">(${r.settled})</span>`;
  const close = r => r.close_cents == null ? '–' : `${cvSigned(r.close_cents)}¢ <span class="sub">(${r.close_n})</span>`;
  const line = (name, g) => `<tr><td><b>${name}</b><div class="sub">${g.waiting} waiting</div></td><td class="num">${g.checked}</td><td class="num">${pct(g.filled, g.checked)}</td><td class="num">${pct(g.maybe, g.checked)}</td><td class="num">${pct(g.missed, g.checked)}</td>
    <td class="num">${close(g.fills)}</td><td class="num">${roi(g.fills)}</td><td class="num">${roi(g.if_all_filled)}</td></tr>`;
  const badge = { filled: ['b-ap', 'Filled'], maybe: ['b-a', 'Maybe'], missed: ['b-spt', 'Not filled'] };
  const recent = (mk.recent || []).map(b => `<tr><td><b>${escHtml(b.pick)}</b>${b.type === 'ML' ? ' to win' : ''}<div class="sub">${escHtml(b.away)} at ${escHtml(b.home)}</div></td><td class="num">${(100 * b.price).toFixed(1)}¢</td>
    <td><span class="badge ${badge[b.status][0]}">${badge[b.status][1]}</span></td><td>${b.agrees ? 'Agrees' : '–'}</td><td>${b.won == null ? '–' : b.won ? 'Won' : 'Lost'}</td></tr>`).join('');
  const file = mk.last_file ? `${mk.last_file.slice(4, 6)}/${mk.last_file.slice(6)}` : null;
  box.innerHTML = `<b>Paper maker bids: would they have filled?</b>
    <div class="sub" style="margin:4px 0 10px;">No real orders. For each game and market type, a pretend ${mk.size}-contract bid goes in at the first maker price shown. It stays until the game starts or the model's edge is gone, then is checked against every real Polymarket trade. These bids follow our model alone in every sport, so the test stays the same throughout.
      ${file ? `Trades checked through 5 PM ET on ${file}.` : 'No trades checked yet.'} Polymarket posts each day's trades around 6:30 PM ET, so night games show up the next evening.</div>
    <div class="scroll"><table><tr><th>Our picks</th><th class="num">Checked</th><th class="num">Filled</th><th class="num">Maybe</th><th class="num">Not filled</th><th class="num">Fills vs Pinnacle close</th><th class="num">Return on fills</th><th class="num">Return if all filled</th></tr>
      ${line('Pinnacle agrees', mk.groups.agrees)}${line('All other picks', mk.groups.other)}</table></div>
    ${recent ? `<div class="scroll" style="margin-top:12px;"><table><tr><th>Latest checked bids</th><th class="num">Bid</th><th>Result</th><th>Pinnacle</th><th>Game</th></tr>${recent}</table></div>` : ''}
    <div class="sub" style="margin-top:8px;">Filled: trades went below the bid, or hit it while it was first in line. Maybe: trades reached the price, but other bids could have been ahead. If fills return less than "if all filled", the bids are filling when they are wrong. Numbers in brackets are how many bids each figure covers; under a few hundred, returns are mostly luck.</div>`;
}

// Plays right now: only sports priced from Pinnacle, only edges above 1 cent after the fee, only fresh prices.
const CV_MIN_EDGE = 0.01, CV_MAX_AGE_MIN = 40, CV_BIG_EDGE = 0.03;
const cvNet = (fair, p) => fair - p - 0.0695 * p * (1 - p);
function cvMostToPay(fair) {
  let p = Math.floor(fair * 1000) / 1000;
  while (p > 0 && cvNet(fair, p) < CV_MIN_EDGE) p = Math.round(p * 1000 - 1) / 1000;
  return p;
}
// ---- Claude picks on the shared plays board ----
// Each pick becomes a row the Model Plays board can draw, filter, sort and add to the bet slip.
function cvProj(g, m) {
  if (g.margin == null || g.total == null) return {};
  const sg = x => (x >= 0 ? '+' : '') + x.toFixed(1);
  if (m.type === 'TOTAL') return { proj_vs_line: `Proj ${g.total.toFixed(1)} vs ${m.line}`, proj_gap: m.side === 'YES' ? g.total - m.line : m.line - g.total };
  const mine = m.side === 'YES' ? -g.margin : g.margin; // the picked team's projected winning margin (YES is the away team)
  if (m.type === 'SPREAD') { const ln = m.side === 'YES' ? m.line : -m.line; return { proj_vs_line: `Proj ${sg(-mine)} vs ${sg(ln)}`, proj_gap: ln + mine }; }
  return { proj_vs_line: `Proj ${mine >= 0 ? 'win' : 'lose'} by ${Math.abs(mine).toFixed(1)}`, proj_gap: mine };
}
// own = true prices every market from our own projection (the Model picks view), not from Pinnacle.
function cvDeskPlays(own = false) {
  const now = Date.now(), out = [];
  for (const [s, v] of Object.entries((CLAUDE && CLAUDE.sports) || {})) {
    const anchSport = cvAnchored(s), pinOk = /^pinnacle_direct_(live|cache)/.test(v.pinnacle || '');
    for (const g of v.games || []) {
      if (!(Date.parse(g.start_utc) > now)) continue;
      const fairTs = g.quotes_utc || v.quotes_utc, fairAge = Math.max(0, Math.round((now - Date.parse(fairTs)) / 60000));
      for (const raw of g.markets || []) {
        const anch = anchSport && raw.fair != null && !(own && cvOwnOk(s));
        const m = anch ? cvPriced(g, raw) : raw, fair = m.model;
        if (fair == null || !(m.ask > 0)) continue;
        const eff = m.ask + m.fee, mkr = m.maker_bid ?? m.bid ?? m.ask, stale = !(fairAge <= CV_MAX_AGE_MIN);
        const second = anch ? m.raw : m.pinnacle;
        const isPlay = anch && pinOk && !stale && m.pinnacle != null && m.fair_edge > CV_MIN_EDGE;
        out.push({ source: 'claude', market_slug: m.slug, side: m.side, sport: s, market_type: m.type, line: m.line,
          event_date: new Date(Date.parse(g.start_utc) - 5 * 3600 * 1000).toISOString().slice(0, 10), start_time: g.start_utc,
          matchup: `${g.away} @ ${g.home}`, away_team: g.away, home_team: g.home, selection: `${m.pick}${m.type === 'ML' ? ' ML' : ''}`,
          price_paid: m.ask, side_bid: m.bid, fee_per_contract: m.fee, effective_cost: eff, net_effective_cost: eff, maker_bid_price: mkr,
          raw_model_prob: fair, model_prob: fair, combined_prob: fair, pinnacle_prob: m.pinnacle, pinnacle_source: 'Pinnacle',
          fee_adj_ev_pct: 100 * (fair - eff) / eff, maker_ev_pct: mkr > 0 ? 100 * (fair - mkr) / mkr : 0,
          signal_rank: isPlay ? 3 : 0, is_play: isPlay, would_play: anch && pinOk && m.pinnacle != null && m.fair_edge > CV_MIN_EDGE,
          anchored: anch, stale, fair_age_min: fairAge, big_edge: anch && m.fair_edge > CV_BIG_EDGE, news_gap: !anch && Math.abs(fair - (m.ask + (m.bid ?? m.ask)) / 2) > 0.12, first_in_line: !!m.first_in_line,
          second_prob: second, second_label: anch ? 'our model' : 'Pinnacle', max_price: cvMostToPay(fair), pin_agrees: !anch && cvAgrees(m), pin_take_agrees: !anch && m.pinnacle_edge > 0, no_pin: m.pinnacle == null, pin_disagrees: !anch && m.pinnacle != null && !cvAgrees(m), own_view: own,
          value_score: 50, rec_units: 1, tick: Math.max(0.0025, Math.round((m.ask - mkr) * 10000) / 10000 || 0.01),
          snapshot_utc: raw.live_quote_utc || fairTs, live_quote_utc: raw.live_quote_utc || null,
          model_version: anch ? (CLAUDE.market_test[s].anchor_version || 'claude_v3') : (g.version || v.version || 'claude_v1'), ...cvProj(g, m) });
      }
    }
  }
  return out;
}
const CV_SCOPES = {
  OWN: ['Model picks vs Polymarket price (3c+)', (p, bid) => p.raw_model_prob - (bid ? p.maker_bid_price : p.effective_cost) > 0.03, true],
  AGREE: ['Model picks Pinnacle also likes', (p, bid) => p.raw_model_prob - (bid ? p.maker_bid_price : p.effective_cost) > 0.03 && (bid ? p.pin_agrees : p.pin_take_agrees), true],
  OWNALL: ['Every market, our model vs Polymarket', () => true, true],
  PLAYS: ['Pinnacle-priced plays (NBA + college)', p => p.is_play],
  EDGE: ['Any edge vs Pinnacle', (p, bid) => p.anchored && p.raw_model_prob > (bid ? p.maker_bid_price : p.effective_cost)],
  PIN: ['All NBA + college (Pinnacle-priced)', p => p.anchored],
  MODEL: ['Our model only, unproven', (p, bid) => !p.anchored && p.raw_model_prob > (bid ? p.maker_bid_price : p.effective_cost)],
  ALL: ['All markets', () => true],
};
function cvPill(p) {
  const b = (c, t, why) => `<span class="badge ${c}" title="${why}">${t}</span>`;
  const out = [];
  if (p.is_play) out.push(p.market_type === 'ML' ? b('b-gold', '&#9733; Play', 'Beats the Pinnacle fair price by more than 1 cent after the fee') : b('b-sharp', 'Play', 'Beats the Pinnacle fair price by more than 1 cent after the fee'));
  else if (!p.anchored) out.push(b('b-inj', 'Unproven model', 'This fair price is from our own model, which has not beaten the market in this sport'));
  else if (p.would_play) out.push(b('b-inj', 'Old price', `The fair price is ${p.fair_age_min} minutes old, so this is not counted as a play`));
  else if (p.raw_model_prob > p.effective_cost) out.push(b('b-mod', 'Thin edge', 'Under 1 cent of edge after the fee'));
  else if (p.raw_model_prob > p.maker_bid_price) out.push(b('b-mod', 'Maker only', 'Only cheap if a resting bid gets filled'));
  else out.push(b('b-spt', 'No edge', 'Costs more than the fair price'));
  return out.join(' ');
}
function cvTags(p) {
  const b = (c, t, why) => `<span class="badge ${c}" title="${why}">${t}</span>`;
  return [p.is_play && p.market_type !== 'ML' ? b('b-inj', 'UNTESTED TYPE', 'Spreads and totals were not tested with Pinnacle prices') : '',
    p.big_edge ? b('b-inj', 'CHECK PRICE', 'Unusually big edge: one of the two prices may be out of date') : '',
    p.news_gap ? b('b-inj', 'CHECK NEWS', 'Our model is far from the market price. Missing news (injuries, players sitting out) is likelier than a real edge') : '',
    p.pin_agrees ? b('b-ap', 'PIN AGREES', 'Pinnacle also makes this cheap') : '',
    p.pin_disagrees ? b('b-inj', 'PIN DISAGREES', 'Pinnacle does not make this cheap at this price') : '',
    !p.anchored && p.no_pin ? b('b-spt', 'NO PIN LINE', 'No Pinnacle price to check this against') : ''].filter(Boolean).join(' ');
}

// ---- Claude order ticket ----
let CT = null, CT_STAKE = 25;
const cvTickFloor = (p, tick) => Math.floor(p / tick + 1e-6) * tick;
// True while the Claude desk is on a view priced from our own model (not Pinnacle); the ticket and slip follow it.
let CV_OWN = true;
function cvFind(slug, side) {
  for (const [s, v] of Object.entries((CLAUDE && CLAUDE.sports) || {})) for (const g of v.games || []) for (const raw of g.markets)
    if (raw.slug === slug && raw.side === side) return { s, v, g, m: CV_OWN && cvOwnOk(s) ? raw : cvPriced(g, raw) };
  return null;
}

function claudeToSlip(slug, side, ev) {
  if (ev) ev.stopPropagation();
  const p = cvDeskPlays(CV_OWN).find(x => x.market_slug === slug && x.side === side);
  if (!p) return;
  if (_slipHasSide(slug, side)) { SELECTED_SLUGS.delete(slug); delete CUSTOM_PLAYS[slug]; }
  else {
    CUSTOM_PLAYS[slug] = p;
    SELECTED_SLUGS.add(slug);
    if (!CUSTOM_STAKES[slug]) CUSTOM_STAKES[slug] = _defaultStakeForNewPick();
  }
  renderBestValue();
}
// Picks already in the slip follow the board's newest prices.
function cvRefreshSlip() {
  const sets = { true: cvDeskPlays(true), false: cvDeskPlays(false) };
  for (const [slug, old] of Object.entries(CUSTOM_PLAYS)) {
    if (!old || old.source !== 'claude') continue;
    const now = sets[!!old.own_view].find(x => x.market_slug === slug && x.side === old.side);
    if (now) CUSTOM_PLAYS[slug] = now;
  }
}

function openClaudePlay(slug, side) {
  const f = cvFind(slug, side);
  if (!f) return;
  const { s, v, g, m } = f, names = { NBA: 'NBA', NCAAB: 'College', NFL: 'NFL', NHL: 'NHL', NCAAF: 'College FB' };
  const when = new Date(g.start_utc).toLocaleString('en-US', { weekday: 'short', hour: 'numeric', minute: '2-digit', timeZone: 'America/New_York' });
  const age = Math.max(0, Math.round((Date.now() - Date.parse(v.quotes_utc)) / 60000));
  const pct = x => x == null ? '–' : (100 * x).toFixed(1) + '%', fair = m.model;
  CT = { slug, side, s, g, m, fair, age, book: null };
  const dp = cvDeskPlays(CV_OWN).find(x => x.market_slug === slug && x.side === side) || {};
  document.getElementById('m-badges').innerHTML = `${dp.source ? cvPill(dp) : ''} <span class="badge b-spt">${names[s]} &bull; ${m.type}</span> ${m.anchored ? '<span class="badge b-ap">Fair price from Pinnacle</span>' : (dp.source ? '' : '<span class="badge b-inj">Our model, not proven</span>')} ${dp.source ? cvTags(dp) : ''}`;
  const gapTxt = dp.proj_gap == null ? '' : ` &middot; <b class="${dp.proj_gap >= 0 ? 'pos' : 'neg'}">${dp.proj_gap >= 0 ? '+' : ''}${dp.proj_gap.toFixed(1)}</b> ${dp.proj_gap >= 0 ? 'for this pick' : 'against this pick'}`;
  const projBox = dp.proj_vs_line ? `<div class="m-box" style="border-color:rgba(56,189,248,0.35);"><b>Our projection vs the line:</b> <span style="font-weight:800;margin-left:4px;">${escHtml(dp.proj_vs_line)}</span>${gapTxt}
    <div class="kpi-s">${dp.second_prob == null ? '' : `${dp.second_label === 'Pinnacle' ? 'Pinnacle' : 'Our model'} gives this pick ${pct(dp.second_prob)}. `}${g.kenpom_margin == null ? '' : `KenPom: ${g.kenpom_margin >= 0 ? escHtml(g.home) : escHtml(g.away)} by ${Math.abs(g.kenpom_margin).toFixed(1)}.`}</div></div>` : '';
  document.getElementById('m-title').textContent = `${m.pick}${m.type === 'ML' ? ' to win' : ''}`;
  document.getElementById('m-sub').textContent = `${g.away} at ${g.home}, ${when} ET`;
  const ok = Boolean(DATA?.account?.connected), box = (l, val, sub) => `<div class="m-box"><div class="kpi-l">${l}</div><div class="kpi-v" style="font-size:18px;">${val}</div><div class="kpi-s">${sub}</div></div>`;
  const warn = [m.anchored ? '' : 'This fair price is from our model, which has not beaten the market. ' + (m.pinnacle != null ? 'Use the Pinnacle number instead.' : 'There is no Pinnacle price to check it against.'),
    m.anchored && m.type !== 'ML' ? 'Spreads and totals have not been tested with Pinnacle prices.' : '',
    age > CV_MAX_AGE_MIN ? `The fair price is ${age} minutes old. Wait for the next refresh.` : '',
    Math.abs(m.edge || 0) > CV_BIG_EDGE ? 'The edge is unusually big, so one of the prices may be out of date.' : '', fair == null ? 'Pinnacle has no price on this line, so there is no fair price.' : ''].filter(Boolean);
  document.getElementById('m-body').innerHTML = `
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;">
      ${box('Price now', '<span id="ct-live">...</span>', '<span id="ct-depth">Loading the live price</span>')}
      ${box('Most to pay', fair == null ? '–' : (100 * cvMostToPay(fair)).toFixed(1) + '¢', 'For at least a 1¢ edge')}
      ${box('Fair price', pct(fair), `${age} min old`)}
      ${box('EV at your price', '<span id="ct-ev">...</span>', 'After the fee')}
    </div>
    ${projBox}
    ${warn.map(w => `<div class="warn" style="font-size:12.5px;">${w}</div>`).join('')}
    <div class="m-box" style="display:grid;gap:10px;">
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:end;">
        <label style="font-size:11.5px;display:grid;gap:3px;">Order type<select id="ct-style" onchange="ctStyle()"><option value="ioc" selected>Buy now (taker)</option><option value="maker">Post a bid (maker, no fee)</option></select></label>
        <label style="font-size:11.5px;display:grid;gap:3px;">Highest price $<input id="ct-px" type="number" step="0.01" min="0.01" max="0.99" style="width:86px;" oninput="ctCalc()"/></label>
        <label style="font-size:11.5px;display:grid;gap:3px;">Spend $<input id="ct-usd" type="number" step="5" min="1" value="${CT_STAKE}" style="width:86px;" oninput="ctCalc()"/></label>
        ${[10, 25, 50, 100].map(x => `<button class="qbtn" onclick="document.getElementById('ct-usd').value=${x};ctCalc()">$${x}</button>`).join('')}
      </div>
      <div id="ct-sum" class="sub">Loading the live price...</div>
      <button id="ct-btn" class="btn-primary" disabled onclick="previewClaudeOrder()">${ok ? 'Preview order &rarr;' : 'Account not connected'}</button>
      <div class="sub">This only previews. You confirm on the next screen before any money is used.</div>
    </div>
    <div class="sub">Our model ${pct(m.raw ?? m.model)} · Pinnacle ${pct(m.pinnacle)}${g.kenpom_margin == null ? '' : ` · KenPom ${g.kenpom_margin >= 0 ? g.home : g.away} by ${Math.abs(g.kenpom_margin).toFixed(1)}`} · Our score forecast: ${g.margin >= 0 ? g.home : g.away} by ${Math.abs(g.margin).toFixed(1)}, total ${g.total.toFixed(1)}</div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;"><button class="qbtn" onclick="ctLoad()">&#8635; Update price</button><button class="qbtn" onclick="closeModal();showTab('trade');loadTradeBook('${slug}','${side}')">Full order book</button></div>`;
  document.getElementById('modal-bg').classList.remove('hidden');
  ctLoad();
}

const ctSide = () => { const b = CT.book, yes = CT.side === 'YES'; return { bid: yes ? b.yes_bid : b.no_bid, ask: yes ? b.yes_ask : b.no_ask, asks: (yes ? b.yes_asks : b.no_asks) || [] }; };
async function ctLoad() {
  const mine = CT, fail = msg => { if (CT === mine && document.getElementById('ct-sum')) { CT.book = null; document.getElementById('ct-btn').disabled = true; document.getElementById('ct-live').textContent = '–'; document.getElementById('ct-sum').innerHTML = `<span class="neg">${escHtml(msg)}</span>`; } };
  try {
    const r = await fetch(`/api/market/book?slug=${encodeURIComponent(mine.slug)}`), d = await r.json();
    if (CT !== mine || !document.getElementById('ct-px')) return;
    if (!r.ok || !d.ok) return fail(d.error || 'Could not load the live price');
    CT.book = d;
    const { ask, asks } = ctSide();
    document.getElementById('ct-live').textContent = ask == null ? '–' : (100 * ask).toFixed(1) + '¢';
    document.getElementById('ct-depth').textContent = asks.length ? `${Math.floor(asks[0].contracts).toLocaleString()} available` : 'Nobody is selling';
    document.getElementById('ct-px').step = d.tick;
    ctStyle();
  } catch (err) { fail('Could not load the live price'); }
}
function ctStyle() {
  if (!CT?.book) return;
  const { bid, ask } = ctSide(), tick = Number(CT.book.tick || 0.01), cap = CT.fair == null ? null : cvTickFloor(cvMostToPay(CT.fair), tick);
  let px = document.getElementById('ct-style').value === 'ioc' ? ask : (bid != null && ask != null && bid + tick < ask - 1e-9 ? bid + tick : bid);
  if (px != null && cap != null && document.getElementById('ct-style').value === 'ioc') px = Math.min(px, cap); // never start above the most worth paying
  document.getElementById('ct-px').value = px == null ? '' : px.toFixed(_tickDecimals(tick));
  ctCalc();
}
function ctCalc() {
  if (!CT?.book) return;
  const el = id => document.getElementById(id), style = el('ct-style').value, px = parseFloat(el('ct-px').value), usd = parseFloat(el('ct-usd').value), tick = Number(CT.book.tick || 0.01), { ask } = ctSide();
  if (usd >= 1) CT_STAKE = usd;
  const valid = px >= 0.01 && px <= 0.99 && usd >= 1, offTick = valid && Math.abs(px - Math.round(px / tick) * tick) > 1e-6;
  const qty = valid ? _tradeQtyForBudget(usd, px, style) : 0, fee = style === 'ioc' ? 0.0695 * px * (1 - px) : 0, ev = valid && CT.fair != null ? (CT.fair - px - fee) / (px + fee) : null;
  el('ct-ev').innerHTML = `<span class="${cls(ev)}">${cvEv(ev)}</span>`;
  const bad = [];
  if (valid && CT.fair != null && px > cvMostToPay(CT.fair) + 1e-9) bad.push('Your price is above "Most to pay", so the edge is under 1¢ or gone.');
  if (valid && style === 'ioc' && (ask == null || px < ask - 1e-9)) bad.push(ask == null ? 'Nobody is selling right now.' : `The price has moved to ${(100 * ask).toFixed(1)}¢, above your highest price, so this order would not fill. Skip it unless the price drops.`);
  if (valid && style === 'maker' && ask != null && px >= ask - 1e-9) bad.push('A bid must be below the current price, or it will be rejected.');
  if (offTick) bad.push(`The price must be a multiple of ${(100 * tick).toFixed(1)}¢.`);
  if (Date.parse(CT.g.start_utc) < Date.now()) bad.push('This game has started, so the fair price no longer applies.');
  if (CT.book.status !== 'MARKET_STATUS_OPEN') bad.push('This market is not open.');
  const cost = qty * (px + fee);
  el('ct-sum').innerHTML = (valid ? `<b style="color:var(--text);">${qty.toLocaleString()} contracts</b> for about $${cost.toFixed(2)}${style === 'ioc' ? ` including $${(qty * fee).toFixed(2)} fee` : ', no fee'}. Wins $${qty.toLocaleString()} if it hits, a profit of $${(qty - cost).toFixed(2)}.` : 'Enter a price from $0.01 to $0.99 and at least $1.') + bad.map(b => `<div class="warn" style="margin-top:5px;">${b}</div>`).join('');
  const blocked = !valid || qty < 1 || offTick || CT.book.status !== 'MARKET_STATUS_OPEN' || !DATA?.account?.connected || (style === 'ioc' && (ask == null || px < ask - 1e-9)) || (style === 'maker' && ask != null && px >= ask - 1e-9);
  el('ct-btn').disabled = blocked;
}
async function previewClaudeOrder() {
  if (!CT?.book) return;
  const el = id => document.getElementById(id), style = el('ct-style').value, tick = Number(CT.book.tick || 0.01), px = parseFloat(el('ct-px').value), qty = _tradeQtyForBudget(parseFloat(el('ct-usd').value), px, style), btn = el('ct-btn'), { s, g, m, slug, side } = CT;
  btn.disabled = true; btn.textContent = 'Checking the live price...';
  try {
    const r = await fetch('/api/order/preview', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ market_slug: slug, side, price_paid: px.toFixed(_tickDecimals(tick)), quantity: qty, order_style: style, selection: `${m.pick}${m.type === 'ML' ? ' to win' : ''}`, sport: s, matchup: `${g.away} @ ${g.home}` }) });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Preview rejected: ' + (data.error || r.statusText)); return; }
    closeModal(); CUR_PREVIEW = data; renderOrderPreviewModal(data, `${m.pick}${m.type === 'ML' ? ' to win' : ''}: check and confirm`);
  } catch (err) { alert('Preview failed: ' + err); }
  finally { btn.textContent = 'Preview order →'; btn.disabled = false; }
}


function renderClaude() {
  const now = Date.now();
  const all = cvDeskPlays();
  const nPlays = all.filter(p => p.is_play).length;
  document.getElementById('cv-cnt').textContent = nPlays === 1 ? '1 play' : nPlays + ' plays';
  cvRefreshSlip();
  if (CUR_TAB !== 'claude') return;
  renderBestValue();
  renderClaudeMaker();
  const note = document.getElementById('cv-note');
  if (!CLAUDE || !CLAUDE.sports) {
    note.innerHTML = 'The Claude board has not been built yet. It refreshes about every 15 to 30 minutes.';
    return;
  }
  const nm = { NFL: 'NFL', NBA: 'NBA', NHL: 'NHL', NCAAB: 'College', NCAAF: 'College FB' };
  const ages = Object.entries(CLAUDE.sports).map(([s, v]) => { const a = Math.round((now - Date.parse(v.quotes_utc)) / 60000); return `${nm[s] || s} <b class="${a > CV_MAX_AGE_MIN ? 'warn' : ''}">${a} min</b>`; }).join(' &middot; ');
  const pin = Object.keys(CLAUDE.sports).filter(cvAnchored).map(s => nm[s]).join(' and '), own = Object.keys(CLAUDE.sports).filter(s => !cvAnchored(s)).map(s => nm[s]).join(' and ');
  note.innerHTML = `<b>Fair price:</b> ${pin ? `${pin} use Pinnacle&#39;s price. ` : ''}${own ? `${own} use our own model, which is <b class="warn">not proven</b>. ` : ''}
    <b>Play</b> = beats the fair price by more than 1&cent; after the fee. In testing, edges like these only broke even, so keep stakes small.
    <span class="sub">Fair price age: ${ages}. Polymarket prices marked Live are seconds old.</span>`;
  const names = { NFL: 'NFL', NBA: 'NBA', NHL: 'NHL', NCAAB: 'College', NCAAF: 'College FB' };
  document.getElementById('cv-test').innerHTML = Object.entries(CLAUDE.market_test || {}).map(([s, t]) => {
    const rec = ((CLAUDE.record || {})[s] || {}).moneyline;
    return `<div class="kpi"><div class="kpi-l">${names[s] || s}: ${t.polymarket ? 'model alone on Polymarket' : 'past return, model alone'}</div><div class="kpi-v">${t.polymarket ? cvSigned(t.polymarket.roi_pct) + '%' : t.open_bets ? cvSigned(t.open_bets.roi_pct) + '%' : 'Not tested'}</div>
      <div class="kpi-s">${t.polymarket ? `${Number(t.polymarket.n).toLocaleString()} past moneyline taker bets; likely range ${cvSigned(t.polymarket.ci95_pct[0])}% to ${cvSigned(t.polymarket.ci95_pct[1])}%` : t.open_bets ? `${Number(t.open_bets.n).toLocaleString()} sportsbook bets at opening prices; range ${cvSigned(t.open_bets.ci95_pct[0])}% to ${cvSigned(t.open_bets.ci95_pct[1])}%` : 'No past opening prices tested'}</div>
      <div class="kpi-s">${escHtml((((CLAUDE.sports || {})[s] || {}).version || t.version || 'claude_v1').replace('_', ' '))}${(((CLAUDE.sports || {})[s] || {}).version || t.version) !== t.version ? ' <span class="warn">(fallback: past lines missing)</span>' : t.version === 'claude_v2' ? ', learns from past closing lines' : ''}</div>
      ${t.polymarket ? `<div class="kpi-s"><b>${t.anchor ? 'Fair price now: Pinnacle' : 'Fair price: our model, not proven'}</b></div>` : ''}
      <div class="kpi-s">Log loss ${t.model.toFixed(3)} vs ${t.close.toFixed(3)} for the line, ${Number(t.n).toLocaleString()} past games</div>
      <div class="kpi-s">${rec ? `Live: ${rec.claude_v1.toFixed(3)} vs Pinnacle ${rec.pinnacle.toFixed(3)} on ${rec.n} games` : 'Live: no finished games yet'}</div></div>`;
  }).join('');
  const quotes = Object.entries(CLAUDE.sports).map(([s, v]) => `${names[s]} ${String(v.quotes_utc || '').slice(11, 16)}`).join(', ');
  const kpd = (CLAUDE.sports.NCAAB || {}).kenpom_date;
  const errs = Object.keys(CLAUDE.errors || {});
  document.getElementById('cv-foot').innerHTML = `Polymarket prices read at (UTC): ${quotes}. Taker fee: 0.0695 × price × (1 − price), the API rate before its 70% rebate. In the app, small accounts pay 0.11, up to 1¢ more per contract. Maker fee: none. "First in line" means your bid would be the best one; "joins queue" means others are already bidding that price and fill first. Main lines only.${kpd ? ` KenPom ratings are from ${kpd} and are shown for comparison, not used in the model.` : ''}${errs.length ? ` <span class="warn">Not refreshed: ${escHtml(errs.join(', '))}.</span>` : ''}`;
}

// =========================================================================
// 4-WAY LIVE MODEL ARENA (CLAUDE vs OPENAI vs GEMINI vs 3-LLM ENSEMBLE)
// =========================================================================
// The matchup reader can navigate to a book. It never previews or submits.
let agSlug='', agDetail=null, agPending='', agError='', agSearch='', agSeq=0, agLoaded=0;
const agValid = s => /^[a-z0-9-]{1,180}$/.test(s || '');
const agTime = t => t ? String(t).replace('T',' ').slice(0,19)+' UTC' : '—';
function agFresh(){
  return agDetail && Date.now()<Date.parse(agDetail.start) && performance.now()-agLoaded<90000;
}
function agBook(slug,side){
  if (!agFresh() || !agValid(slug) || !agDetail.quotes[slug] || !['YES','NO'].includes(side)) return;
  showTab('trade'); loadTradeBook(slug,side);
}
function agPrice(slug,side,blocked=false){
  const q=agDetail.quotes[slug];
  if (!agValid(slug) || !q || !['YES','NO'].includes(side)) return '<span class="sub">No active quote</span>';
  if (!agFresh()) return '<span class="sub">Refresh required</span>';
  const [b,a]=side==='NO'?[1-q[1],1-q[0]]:q;
  const text=(100*b).toFixed(1)+' / '+(100*a).toFixed(1)+'¢';
  if (blocked || window.__STATIC_OVERVIEW__) return text;
  return `<button class="qbtn" title="Open ${side} book · ${slug}" onclick="agBook('${slug}','${side}')">${text} ↗</button>`;
}
async function agFetch(slug){
  const id=++agSeq;
  agSlug=agPending=slug; agDetail=null; agError='';
  renderArena();
  try {
    const response=await fetch('/api/arena/game?event='+encodeURIComponent(slug),{cache:'no-store',signal:AbortSignal.timeout(20000)});
    const item=await response.json();
    if (!response.ok || item.event!==slug) throw Error();
    if (agSeq===id){
      agDetail=item;
      agLoaded=performance.now()-Math.max(0,(item.age_seconds||0)*1000);
    }
  } catch(e){if(agSeq===id) agError='No verified pregame book available. Refresh to retry.';}
  finally {if (agSeq===id){agPending='';if(ARENA_VIEW==='game')renderArena();}}
}
function agProps(){
  const box=document.getElementById('ag-rows');
  if(!box || !agDetail)return;
  const list=agDetail.props.filter(p=>[p.player,p.team,p.stat,p.line+'+'].join(' ').toLowerCase().includes(agSearch.trim().toLowerCase()));
  box.innerHTML=list.map(p=>`<tr>
    <td><b>${escHtml(p.player)}</b> · ${escHtml(p.team)}<div class="sub">${escHtml(p.status || 'Status unconfirmed')}</div></td>
    <td>${escHtml(p.stat)} ${p.line}+</td><td>${p.mean??'—'}</td><td>${p.blocked?'Withheld':_arFmtProb(p.probability)}</td>
    <td>${p.hits}/${p.games}</td><td>${p.recent.join(' · ')}</td><td>${p.opponent_factor}×</td>
    <td>${agPrice(p.slug,'YES',p.blocked)}</td><td>${agPrice(p.slug,'NO',p.blocked)}</td></tr>`).join('')||'<tr><td colspan="9">No matching contracts.</td></tr>';
}
function agRender(el,ar,sport){
  const pool=Object.values(ar.consensus_by_slug||{}).filter(x=>agValid(x.event_slug) && (sport==='ALL'||x.sport===sport) && Date.parse(x.start_time)>Date.now());
  pool.sort((a,b)=>Date.parse(a.start_time)-Date.parse(b.start_time));
  const games=[...new Map(pool.map(x=>[x.event_slug,x])).values()];
  if (!games.length || window.__STATIC_OVERVIEW__){el.textContent='Game breakdowns need an upcoming matchup in the live Arena.';return;}
  const game=games.find(x=>x.event_slug===agSlug)||games.find(x=>x.sport==='NFL')||games[0];
  if(agSlug!==game.event_slug){agSearch='';agFetch(game.event_slug);return;}
  const chosen=pool.filter(x=>x.event_slug===agSlug);
  el.innerHTML=`<style>
    #ag-content {display:grid;gap:14px;min-width:0}
    #ag-content td {white-space:nowrap} #ag-content .scroll {max-height:450px;overflow:auto}
    #ag-content .ag-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(240px,100%),1fr));gap:10px}
    #ag-content .ag-note{padding:14px;border:1px solid var(--border);border-radius:10px;line-height:1.55;background:var(--surface)}
    #ag-content h3{font-size:15px;margin:0 0 6px} #ag-content a{color:var(--blue)}
    #ag-content .ag-note,#ag-content .sub{overflow-wrap:anywhere}
    #tab-arena,#ar-body,#ag-content{grid-template-columns:minmax(0,1fr)} #tab-arena>*,#ar-body>*,#ag-content>*{min-width:0}
    #ag-content .ag-note{font-size:13px}
  </style><div class="ctrl-row"><select id="ag-select" style="max-width:100%" onchange="agSearch='';agFetch(this.value)">${games.map(x=>`<option value="${x.event_slug}" ${x===game?'selected':''}>${escHtml(x.sport+' · '+x.matchup+' · '+agTime(x.start_time))}</option>`).join('')}</select>
   <button class="qbtn active" id="ag-refresh" onclick="agFetch(agSlug)" ${agPending?'disabled':''}>Refresh book</button></div>
   <div id="ag-content">${agError||'Checking the public book…'}</div>`;
  const d=agDetail;
  if(!d || d.event!==agSlug)return;
  const gameRows=chosen.map(x=>{
    const ps=[x.openai_prob,x.claude_prob,x.gemini_prob].filter(v=>v!=null);
    const gap=ps.length>1?((Math.max(...ps)-Math.min(...ps))*100).toFixed(1)+' pp':'—';
    return `<tr><td>${escHtml(x.selection)}<div class="sub">${escHtml(x.proj_vs_line)}</div></td><td>${_arFmtProb(x.openai_prob)}</td><td>${_arFmtProb(x.claude_prob)}</td><td>${_arFmtProb(x.gemini_prob)}</td><td>${_arFmtProb(x.ensemble_prob)}</td><td>${gap}</td><td>${_arFmtProb(x.pinnacle_prob)}</td><td>${escHtml(x.side)} ${agPrice(x.market_slug,x.side)}</td></tr>`;
  }).join('');
  const table=(cols,body,id='')=>`<div class="scroll"><table><thead><tr>${cols.split('|').map(k=>'<th>'+k+'</th>').join('')}</tr></thead><tbody id="${id}">${body}</tbody></table></div>`;
  let text=`<div><h3>${escHtml(game.matchup)} · ${escHtml(game.sport)}</h3>
    <div class="sub">Book checked ${escHtml(agTime(d.checked))} · Bid / ask in cents before fees. NO ask = 1 − YES bid. Select a price to inspect the order book. Quotes refresh separately from the Arena models.</div></div>
    ${table('Selection|OpenAI|Claude|Gemini|Ensemble|Model range|Pinnacle|Bid / ask',gameRows)}
    <div class="sub">Range is the difference between the highest and lowest available challenger probabilities for this side. Provider projections can come from different scans.</div>`;
  if (game.sport==='NFL' && d.matches_replay!==true){
    text+='<div class="ag-note warn">'+(d.matches_replay===false?'The current OpenAI NFL configuration differs from the archived worker replay.':'OpenAI NFL configuration identity is unverified.')+' Historical scores cannot be assigned to this live forecast.</div>';
  }
  if(d.warning)text+='<div class="warn">'+escHtml(d.warning)+'</div>';
  if(d.usage?.length){
    text+='<div class="ag-grid">'+d.teams.map(team=>{
      const parts=d.usage.filter(x=>x.team===team).map(x=>{
        const names=x.players.map(([name,n])=>escHtml(name)+' '+n+' ('+Math.round(n*100/x.total)+'%)');
        return `<div style="margin-top:7px"><b>${x.total} ${escHtml(x.stat)} · ${x.games} games</b><br>${names.join(' · ')}</div>`;
      });
      return `<div class="ag-note"><h3>${escHtml(team)} · Recent usage</h3>${parts.join('')||'Unavailable'}</div>`;
    }).join('')+'</div><div class="sub">Share of recorded team volume over the latest four team games. A player who missed time can have a lower share. These counts do not assume the same lineup tonight.</div>';
  }
  if(d.report){
    text+=`<div class="ag-grid"><div class="ag-note"><h3>SF leads early</h3>More late carries could shift to Black, but his last four rushing totals were 8, 6, 25 and 54. A lead alone does not establish his workload.</div>
      <div class="ag-note"><h3>Chargers chasing</h3>Extra dropbacks could lift McConkey’s targets or Herbert’s scrambles. Pressure can also end in sacks. Herbert rushed for 51, 32, 14 and 57 yards in his last four starts.</div>
      <div class="ag-note"><h3>Target competition</h3>Evans and Samuel were questionable on the team report. Kittle caught touchdowns in four straight games but logged 34, 55, 58 and 20 receiving yards. The two outcomes require separate estimates.</div></div>
      <div class="sub">Conditional scenarios, not simulated joint probabilities. Player markets share game-script risk. A five-leg probability cannot be inferred from individual hit rates.</div>`;
  }
  if(d.teams){
    const injury=d.injuries||[],priority=injury.filter(i=>i.official);
    const line=i=>escHtml(i.team+' · '+i.name+' — '+(i.official||i.status)+(i.official&&i.status!==i.official?' (feed: '+i.status+')':''));
    text+=`<div class="ag-note"><h3>Availability · ${escHtml(d.teams.join(' at '))}</h3>
      ${d.report?'<a href="https://www.chargers.com/news/49ers-injury-report-derwin-james-week-15" target="_blank" rel="noopener">Official Dec 16 injury report</a> · Selected players<br>'+priority.map(line).join('<br>'):''}
      <details><summary>Other feed entries · ${escHtml(d.injury_time?agTime(d.injury_time):'Unavailable')}</summary>${injury.filter(i=>!i.official).map(line).join('<br>')||'None available'}</details>
      <div class="sub">Confirm final inactives separately. A missing entry does not establish availability. Conflicting designations are shown. Out, IR and doubtful statuses suppress projections.</div></div>`;
  }
  if(d.props.length){
    text+=`<div><h3>Player markets · ${d.props.length} lines</h3><div class="sub">NFL Props v3 · ${escHtml(d.stats_through)} data cutoff · Base mean and probability include opponent adjustment. No game-script, lineup or price adjustment. Hits and last four are current-season team appearances, oldest first. Select the exact threshold.</div></div>
    <input id="ag-filter" type="search" placeholder="Filter player, team, stat or threshold" style="max-width:100%;min-width:0;padding:9px" oninput="agSearch=this.value;agProps()">
    ${table('Player|Stat|Mean|P(Yes)|Hits|Recent|Opponent|YES bid / ask|NO bid / ask','','ag-rows')}`;
  }else{text+='<div class="sub">No supported NFL player lines for this matchup.</div>';}
  document.getElementById('ag-content').innerHTML=text;
  if (agFresh()){
    const id=agSeq;
    setTimeout(()=>{if(agSeq===id && ARENA_VIEW==='game' && !agFresh())renderArena();},
      Math.max(100,Math.min(90100-performance.now()+agLoaded, Date.parse(d.start)-Date.now()+100)));
  }
  const filter=document.getElementById('ag-filter'); if(filter){filter.value=agSearch;agProps();}
}

const quantNames = {openai:'OpenAI', claude:'Claude', gemini:'Gemini', incumbent:'Baseline rerun'};
let quantPrice = 'maker_edge', quantPositive = true, quantEvent = '';
function originalCell(x) {
  const o = x.original;
  if (o?.prob == null) return '<td class="num sub" title="No identical market and side in Model Plays">—</td>';
  const stamp = Date.parse(o.forecast_utc);
  const time = Number.isFinite(stamp) ? new Date(stamp).toISOString().slice(5,19).replace('T',' ')+' UTC' : '';
  const pct = Math.round(Number(o.prob)*100*10)/10;
  return `<td class="num"><b>${pct.toFixed(1)}%</b><div class="sub">${escHtml(o.version||'')} ${time}</div></td>`;
}
let quantMatched = false;
function renderQuant(body, board, key) {
  const name = quantNames[key];
  const scored = board.filter(x => x.models?.[key] && (!quantMatched || x.original));
  const events = new Map(scored.map(x => [x.event_slug, x.matchup + ' · ' + x.event_date]));
  if (!events.has(quantEvent)) quantEvent = '';
  const options = [...events].sort((a,b)=>a[1].localeCompare(b[1])).map(([slug,label])=>
    `<option value="${escHtml(slug)}" ${slug===quantEvent?'selected':''}>${escHtml(label)}</option>`).join('');
  const gap = x => x.models[key][quantPrice];
  const universe = scored.filter(x => !quantEvent || x.event_slug===quantEvent);
  const rows = universe.filter(x => !quantPositive || gap(x)>0).sort((a,b)=>gap(b)-gap(a));
  const maker = quantPrice==='maker_edge';
  const pp = v => v==null?'—':`<b class="${v>0?'pos':v<0?'neg':'sub'}">${v>0?'+':''}${v.toFixed(2)} pp</b>`;
  const utc = t => Number.isFinite(Date.parse(t)) ? new Date(t).toISOString().slice(5,19).replace('T',' ') : '—';
  const table = rows.map(x=>{
    const m=x.models[key], t=x.live_quote_utc;
    const fresh=Date.now()-Date.parse(t)<=300000;
    const book=agValid(x.market_slug) && ['YES','NO'].includes(x.side)
      ? `<button class="qbtn" onclick="showTab('trade');loadTradeBook('${x.market_slug}','${x.side}')">Book · ${x.side}</button>` : '';
    return `<tr>
      <td><b>${escHtml(cleanSelection(x.selection))}</b> ${book}
        <div class="sub">${escHtml(x.sport)} · ${escHtml(x.matchup)} · ${escHtml(x.event_date)}</div></td>
      <td class="num">${_arFmtProb(m.prob)}</td>
      ${originalCell(x)}<td class="num">${pp(gap(x))}</td>
      <td class="num">${(100*x.maker_bid_price).toFixed(1)}¢</td>
      <td class="num">${(100*x.price_paid).toFixed(1)}¢</td>
      <td class="num">${pp(maker?m.taker_edge:m.maker_edge)}</td>
      <td class="num">${pp(maker?x.ensemble_maker_edge_pct:x.ensemble_taker_edge_pct)}</td>
      <td>${escHtml(m.projection||'—')}<div class="sub">${escHtml(m.version||'—')}</div></td>
      <td>${utc(t)}<div class="${fresh?'sub':'warn'}">${fresh?'':'Stale · '}${escHtml(x.quote_source)}</div></td>
      <td>${utc(m.forecast_utc)}</td></tr>`;
  }).join('');
  body.innerHTML = `<div class="bar-row"><b>${name} Quant · ${rows.length} of ${universe.length} scored sides</b>
    <div class="qbtns">
      <select id="quant-event" aria-label="Matchup" onchange="quantEvent=this.value;renderArena()"><option value="">All matchups</option>${options}</select>
      <select id="quant-price" aria-label="Rank by edge" onchange="quantPrice=this.value;renderArena()">
        <option value="maker_edge" ${maker?'selected':''}>Proposed bid</option>
        <option value="taker_edge" ${maker?'':'selected'}>Ask + fee</option></select>
      <label><input type="checkbox" id="quant-matched" ${quantMatched?'checked':''} onchange="quantMatched=this.checked;renderArena()"> Model Plays matches only</label>
      <label><input type="checkbox" id="quant-positive" ${quantPositive?'checked':''} onchange="quantPositive=this.checked;renderArena()"> Positive only</label>
    </div></div>
    <div class="sub">${key==='incumbent'?'The baseline reruns the model separately with its own forecast time and seed. Its forecast can differ from the original.':'Ranked by '+name+' alone.'} Original Model % comes directly from Model Plays for the same market and side. A dash means no matching play. Edge is forecast probability minus price in percentage points (pp). Proposed bids may never fill. Ask edge includes the estimated taker fee. Combined uses the same price basis. Check the current book before acting.</div>
    ${rows.length?`<div class="scroll" style="max-height:65vh"><table id="quant-table"><thead><tr>
      <th>Selection</th><th>${name} %</th><th>Original Model %</th><th>${maker?'Bid':'Ask + fee'} edge ↓</th><th>Proposed bid</th><th>Ask</th>
      <th>${maker?'Ask + fee':'Bid'} edge</th><th>Combined edge</th><th>Projection / model</th><th>Quote UTC</th><th>Forecast UTC</th>
    </tr></thead><tbody>${table}</tbody></table></div>`:
      '<div class="sub">'+(universe.length?'No positive edges at this price. Uncheck Positive only to see all scored sides.':'No '+name+' forecasts available for this filter.')+'</div>'}`;
}
async function cxNFL(){
 const el=k=>document.getElementById('cx-nfl-'+k),out=el('out');
 try{
  const res=await fetch('/api/codex-nfl',{cache:'no-store'});
  if(!res.ok)throw Error();
  const d=await res.json(),src=el('source').value,model=el('model');
  const data=d.rows.filter(x=>x.venue===src);
  for(const opt of model.options)opt.disabled=!data.some(x=>x.model===opt.value);
  if(model.selectedOptions[0].disabled)model.value='ensemble';
  const pct=x=>x==null?'—':(100*x).toFixed(1)+'%';
  const rows=data.filter(x=>x.model===model.value);
  out.replaceChildren();
  function line(vals,bold){
   const row=document.createElement('div');
   row.style.cssText='display:grid;grid-template-columns:1fr .8fr .9fr 1fr 1.1fr;gap:3px;font-size:12px;padding:5px 0;border-bottom:1px solid var(--border)';
   vals.forEach((v,i)=>{const c=document.createElement(bold?'b':'span');c.textContent=v;c.style.textAlign=i?'right':'left';row.append(c);});
   out.append(row);
  }
  line(['Season','Lines','Priced','ROI','3¢ stress'],true);
  for(const r of rows)line([r.season==='all'?'Overall':r.season,r.lines,r.priced,pct(r.roi),pct(r.stress)],r.season==='all');
  const r=rows[0];
  el('info').textContent=({Kalshi:'Decision at 60 minutes before kickoff, priced one minute later at the displayed offer with estimated fees. Historical size unknown.',Sportsbook:'Historical sportsbook odds include margin. Quote times and size unverified. No exchange fee applied.','PM prints':'Trade prices with estimated fees and 1¢ slippage. No guarantee of a fill.'})[src]+' Through Dec 14, 2026. Coverage varies by model. '+(r.lo==null?'':'Overall 95% weekly interval '+pct(r.lo)+' to '+pct(r.hi)+'.');
  const t=d.forward;
  el('live').textContent=t?t.markets+' markets recorded through '+t.asof.slice(0,16).replace('T',' ')+' UTC. Graded picks with displayed size at both checks · Codex '+t.scores.codex.priced+' ('+pct(t.scores.codex.roi)+') · Blend '+t.scores.ensemble.priced+' ('+pct(t.scores.ensemble.roi)+'). Updated daily. No orders.':'Waiting for the first daily review.';
 }catch{out.textContent='NFL results unavailable.';}
}
let cxHistoryRows=null;
async function cxHistory(){
 const out=document.getElementById('cx-h-output'), note=document.getElementById('cx-h-note');
 if(!cxHistoryRows){
  try{
   const response=await fetch('/api/codex-history',{cache:'no-store'});
   if(!response.ok)throw Error();
   const rows=await response.json();
   if(!Array.isArray(rows))throw Error();
   cxHistoryRows=rows;
  }catch{out.textContent='Historical results unavailable.';return;}
 }
 const val=id=>document.getElementById('cx-h-'+id).value;
 const data=cxHistoryRows.filter(r=>r.sport===val('sport')&&r.venue===val('source')&&r.method===val('method')&&r.phase===val('phase'));
 const pct=x=>x==null?'—':(100*x).toFixed(1)+'%';
 out.replaceChildren();
 function line(values,head,target=out){
  const row=document.createElement('div');
  row.style.cssText='display:grid;grid-template-columns:1.4fr 1fr 1fr .8fr 1fr;gap:3px;padding:6px 0;font-size:12px;border-bottom:1px solid var(--border)';
  values.forEach((v,i)=>{const c=document.createElement(head?'b':'span');c.style.textAlign=i?'right':'left';c.textContent=v;row.append(c);});
  target.append(row);
 }
 const compare=document.getElementById('cx-h-compare');
 compare.replaceChildren();
 line(['Model','Early','Later','Priced','Stress'],true,compare);
 const group=cxHistoryRows.filter(x=>x.sport===val('sport')&&x.venue===val('source')&&x.kind===val('kind'));
 for(const opt of document.getElementById('cx-h-method').options){
  const pick=phase=>group.find(x=>x.method===opt.value&&x.phase===phase);
  const later=pick('later');
  if(later)line([opt.text,pct(pick('early')?.roi),pct(later.roi),later.n,pct(later.stress)],false,compare);
 }
 line(['Market','Lines','Priced','ROI','Stress'],true);
 for(const [k,label] of [['ml','Moneyline'],['spread','Spread'],['total','Total'],['all','All lines']]){
  const r=data.find(x=>x.kind===k);
  if(r)line([label,r.games,r.n,pct(r.roi),pct(r.stress)],k==='all');
 }
 const r=data.find(x=>x.kind==='all');
 note.textContent=(val('source')==='PM prints'?'Polymarket US trade prices, not firm offers. Signals at 60–90 min, priced at 15–45 min before start.':'Kalshi hourly bids and asks, 60–120 min before start. Limited line sample.')+
 ' Estimated one-contract returns after fees and 1¢ slippage. Stress adds 3¢ instead. '+(r?'Priced '+r.n+' of '+r.signals+' signals. ':'')+(r?'Brier score '+r.brier.toFixed(4)+' vs market '+r.market.toFixed(4)+' (lower is better). ':'')+(r&&r.lo!=null?'All lines 95% range '+pct(r.lo)+' to '+pct(r.hi)+' across '+r.weeks+' active weeks. ':'')+'Earlier and later split at 60% of dates per sport and venue. Through Dec 14, 2026. Exploratory only. Venues overlap.';
}
function cxPerformance(visible){
 const box=document.getElementById('cx-focus');
 box.hidden=!visible;
 if(!visible)return;
 const sport=CUR_BV_SPORT||'ALL';
 const data=(fullSlate?.market_scores||[]).filter(r=>r.sport===sport);
 const target=document.getElementById('cx-performance');
 target.replaceChildren();
 const line=(values,head)=>{
  const row=document.createElement('div');
  row.style.cssText='display:grid;grid-template-columns:1.5fr .55fr .85fr .9fr .65fr 1fr;gap:3px;align-items:center;padding:6px 0;font-size:clamp(11px,1.5vw,13px);border-bottom:1px solid var(--border)';
  values.forEach((value,i)=>{const col=document.createElement(head?'b':'span');col.textContent=value;col.style.textAlign=i?'right':'left';row.append(col);});
  target.append(row);
 };
 line(['Market','N','Codex','Odds','Picks','ROI'],true);
 for(const [k,label] of [['ML','Moneyline'],['SPREAD','Spread'],['TOTAL','Total']]){
  const r=data.find(v=>v.kind===k);
  line([label,r?.n||0,r?.model?.toFixed(3)??'—',r?.market?.toFixed(3)??'—',r?.picks||0,r?.roi==null?'—':(100*r.roi).toFixed(1)+'%']);
 }
 const note=document.createElement('div');note.className='sub';
 note.textContent=(sport==='ALL'?'All sports':sport)+' · Odds = quote midpoint · Brier score, lower is better · Estimated ROI after fees';
 target.append(note);
}
let fullSlate=null, slateSide=1, slateGame='', slateLoading=false, slateFailed=false;
async function loadSlate() {
  if (window.__STATIC_OVERVIEW__) {
    if (CUR_TAB==='games') showTab('picks');
    gm('message').textContent='The live slate is unavailable in a static export.';
    return;
  }
  if(slateLoading) return;
  slateLoading=true;
  try {
    const response=await fetch('/api/comparison',{cache:'no-store'});
    if (!response.ok) throw Error();
    const data=await response.json();
    if (!Array.isArray(data.games)) throw Error();
    fullSlate=data;
    slateFailed=false;
  } catch { slateFailed=true; }
  finally {
    slateLoading=false;
    if (CUR_TAB==='games') drawGames();
    if (CUR_TAB==='results') drawResults();
    if (CUR_TAB==='picks' || CUR_TAB==='combined' || CUR_TAB==='codex') renderBestValue();
    else if (DATA && fullSlate && Array.isArray(fullSlate.games)) {
      const bvEl = document.getElementById('bv-cnt');
      if (bvEl) {
        const agEv = slateDeskPlays('model').filter(p => (p.raw_model_prob - (PRICE_MODE === 'bid' ? p.maker_bid_price : p.effective_cost)) >= 0.02).length;
        bvEl.textContent = agEv;
      }
    }
  }
}

// Raw disagreement alone has no validated trading rule. Review at the
// quoted ask without assuming a rebate, independent of slip price mode.
function codexAskGap(p) {
  return p.raw_model_prob - p.price_paid - p.fee_per_contract;
}
function codexReview(p, now) {
  const age = now - Date.parse(p.live_quote_utc || '');
  return age >= 0 && age < 1800000 && Date.parse(p.start_time) > now &&
    Number.isFinite(p.raw_model_prob) && p.raw_model_prob <= 1 &&
    codexAskGap(p) >= 0.02 - 1e-10;
}

function slateDeskPlays(mode) {
  const games = (fullSlate && Array.isArray(fullSlate.games)) ? fullSlate.games : [];
  const now = Date.now();
  const out = [];
  for (const g of games) {
    const startMs = Date.parse(g.start || '');
    if (Number.isFinite(startMs) && startMs <= now) continue;
    const mains = ['ML', 'SPREAD', 'TOTAL'].map(mt => (g.markets || []).find(m => m.market_type === mt && m.main)).filter(Boolean);
    for (const m of mains) {
      const pr = m.probabilities || {};
      const pCx = pr.codex != null ? Number(pr.codex) : null;
      const pAg = pr.original != null ? Number(pr.original) : null;
      const pCl = pr.claude != null ? Number(pr.claude) : null;
      let pYes = null;
      if (mode === 'combined') {
        if (pCx == null || pAg == null || pCl == null) continue;
        pYes = (pCx + pAg + pCl) / 3.0;
      } else if (mode === 'model') {
        if (pAg == null) continue;
        pYes = pAg;
      } else {
        if (pCx == null) continue;
        pYes = pCx;
      }
      const askY = m.ask != null ? Number(m.ask) : null;
      const bidY = m.bid != null ? Number(m.bid) : null;
      if (!(askY > 0.02 && askY < 0.98) || !(bidY >= 0.01 && bidY < 0.98)) continue;
      const bookSpread = askY - bidY;
      if (!(bookSpread >= 0 && bookSpread <= 0.10000001) || (mode==='codex' && bookSpread===0)) continue; // skip dead wide-spread books (e.g. 51c/98c)
      const askN = 1.0 - bidY;
      const bidN = 1.0 - askY;
      const feeOf = px => Math.ceil(6.95 * px * (1.0 - px) - 1e-10) / 100.0; // Official gross API taker fee (no assumed Dec-31-expiring 70% rebate)
      const cands = [
        { side: 'YES', fair: pYes, ask: askY, bid: bidY, ag: pAg, cl: pCl, cx: pCx },
        { side: 'NO', fair: 1.0 - pYes, ask: askN, bid: bidN, ag: pAg != null ? 1.0 - pAg : null, cl: pCl != null ? 1.0 - pCl : null, cx: pCx != null ? 1.0 - pCx : null },
      ].map(c => {
        const eff = c.ask + feeOf(c.ask);
        const mkr = Math.max(0.01, c.bid);
        return { ...c, fee: feeOf(c.ask), eff, mkr, edgeBid: c.fair - mkr, edgeNow: c.fair - eff };
      });
      const best = cands[0].edgeNow >= cands[1].edgeNow ? cands[0] : cands[1];
      const ln = m.line != null ? Number(m.line) : null;
      let sel = '';
      if (m.market_type === 'ML') {
        sel = `${best.side === 'YES' ? g.away : g.home} ML`;
      } else if (m.market_type === 'TOTAL') {
        sel = `${best.side === 'YES' ? 'Over' : 'Under'} ${ln != null ? ln.toFixed(1) : ''}`.trim();
      } else {
        const team = best.side === 'YES' ? g.away : g.home;
        const sLn = ln != null ? (best.side === 'YES' ? ln : -ln) : null;
        sel = `${team} ${sLn != null ? (sLn >= 0 ? '+' : '') + sLn.toFixed(1) : ''}`.trim();
      }
      const refPx = (PRICE_MODE === 'bid') ? best.mkr : best.eff;
      const indProbs = [best.ag, best.cl, best.cx].filter(v => v != null);
      const agreeCnt = indProbs.filter(v => v > refPx).length;
      const spreadPp = indProbs.length >= 2 ? (Math.max(...indProbs) - Math.min(...indProbs)) * 100.0 : null;
      let breakdownStr = '';
      if (mode === 'combined') {
        breakdownStr = `AG ${(best.ag*100).toFixed(0)}% · CL ${(best.cl*100).toFixed(0)}% · CX ${(best.cx*100).toFixed(0)}%`;
      } else if (mode === 'model') {
        breakdownStr = `${best.cx != null ? 'CX ' + (best.cx*100).toFixed(0) + '%' : ''}${best.cx != null && best.cl != null ? ' · ' : ''}${best.cl != null ? 'CL ' + (best.cl*100).toFixed(0) + '%' : ''}`;
      } else {
        breakdownStr = `${best.ag != null ? 'AG ' + (best.ag*100).toFixed(0) + '%' : ''}${best.ag != null && best.cl != null ? ' · ' : ''}${best.cl != null ? 'CL ' + (best.cl*100).toFixed(0) + '%' : ''}`;
      }
      out.push({
        source: mode,
        market_slug: m.slug,
        side: best.side,
        sport: g.sport,
        market_type: m.market_type,
        line: ln,
        event_date: g.date || String(g.start || '').slice(0, 10),
        start_time: g.start,
        matchup: `${g.away} @ ${g.home}`,
        away_team: g.away,
        home_team: g.home,
        selection: sel,
        price_paid: best.ask,
        side_bid: best.bid,
        fee_per_contract: best.fee,
        effective_cost: best.eff,
        net_effective_cost: best.eff,
        maker_bid_price: best.mkr,
        raw_model_prob: best.fair,
        model_prob: best.fair,
        combined_prob: best.fair,
        fee_adj_ev_pct: best.eff > 0 ? 100.0 * (best.fair - best.eff) / best.eff : 0,
        maker_ev_pct: best.mkr > 0 ? 100.0 * (best.fair - best.mkr) / best.mkr : 0,
        proj_vs_line: breakdownStr,
        proj_display: breakdownStr,
        proj_gap: spreadPp,
        agree_count: agreeCnt,
        lineup_check: (best.fair - best.ask) > (String(g.sport || '').toUpperCase() === 'NCAAB' ? 0.25 : (String(g.sport || '').toUpperCase() === 'NHL' ? 0.15 : 0.20)),
        p_ag: best.ag,
        p_cl: best.cl,
        p_cx: best.cx,
        signal_rank: mode === 'codex' ? 0 : (best.edgeNow >= 0.02 || (mode === 'combined' && agreeCnt === 3 && best.edgeBid >= 0.02)) ? 3 : (best.edgeBid >= 0.02 ? 2 : 0),
        snapshot_utc: g.checked || fullSlate.generated || '',
        live_quote_utc: g.checked || null,
        tick: 0.01,
        model_version: mode === 'combined' ? 'mesh_3models_equal' : (mode === 'model' ? 'antigravity' : 'codex'),
      });
    }
  }
  return out;
}

function _sportCheckBadge(p, compact) {
  const sp = String((p && p.sport) || '').toUpperCase();
  const sz = compact ? ' style="font-size:9.5px;"' : '';
  if (sp === 'NHL') {
    return `<span class="badge b-warn"${sz} title="NHL goalies &amp; injuries are auto-checked; large gap — confirm starting goalie">Check Goalie</span>`;
  }
  if (sp === 'NBA' || sp === 'NFL' || sp === 'NFL_PROPS') {
    return `<span class="badge b-warn"${sz} title="Live ESPN injuries are priced into the projection; large gap — verify late scratch news">Check Injury</span>`;
  }
  return `<span class="badge b-warn"${sz} title="Large model-vs-market gap (&gt;25%) — verify no unusual news">Big Gap</span>`;
}

function slateToSlip(slug, side, mode, ev) {
  if (ev) ev.stopPropagation();
  const p = slateDeskPlays(mode).find(x => x.market_slug === slug && x.side === side);
  if (!p) return;
  if (_slipHasSide(slug, side)) {
    SELECTED_SLUGS.delete(slug);
    delete CUSTOM_PLAYS[slug];
  } else {
    CUSTOM_PLAYS[slug] = p;
    SELECTED_SLUGS.add(slug);
    if (!CUSTOM_STAKES[slug]) CUSTOM_STAKES[slug] = _defaultStakeForNewPick();
  }
  renderBestValue();
}
let gmSport='ALL', gmKind='main', gmScroll=0;
const gm=id=>document.getElementById('gm-'+id);
const gmDay=t=>new Date(t).toLocaleDateString(undefined,{weekday:'short',month:'short',day:'numeric'});
const gmTime=t=>new Date(t).toLocaleTimeString(undefined,{hour:'numeric',minute:'2-digit'});
function gmSide(v){slateSide=v;drawGames();}
function gmOpen(slug){
  if(slug) gmScroll=window.scrollY;
  slateGame=slug;
  gmKind='main';
  drawGames();
  window.scrollTo(0,slug?0:gmScroll);
}
function gmBook(slug,side){
  if(!agValid(slug)||!['YES','NO'].includes(side))return;
  showTab('trade');
  loadTradeBook(slug,side);
}
function gmPrice(m){
  const yes=slateSide===1;
  const ps=['codex','original','claude'].map(k=>m.probabilities[k]).map(p=>Number.isFinite(p)?(yes?p:1-p):null);
  const avg=ps.includes(null)?null:ps.reduce((a,b)=>a+b,0)/3;
  const ask=m.ask==null||m.bid==null?null:yes?m.ask:1-m.bid;
  const edge=ask==null||avg==null?null:Math.round((avg-ask)*1000)/10;
  return {ps,avg,ask,edge};
}
function gmLine(g,m,detail){
  const {ps,avg,ask,edge}=gmPrice(m);
  const total=m.market_type==='TOTAL', ml=m.market_type==='ML', yes=slateSide===1;
  const value=m.line*slateSide;
  const line=ml?'Moneyline':total?(yes?'Over ':'Under ')+m.line:(value>0?'+':'')+value;
  const label=line+(m.main==='inferred'?'*':'');
  const side=yes?'YES':'NO';
  const team=total?'':yes?g.away:g.home;
  const accessible=escHtml((team+' '+label).trim());
  const pct=p=>p==null?'—':(p*100).toFixed(1)+'%';
  const button=agValid(m.slug)&&!window.__STATIC_OVERVIEW__?
    `<button class="gm-book" aria-label="Open order book for ${accessible}" onclick="gmBook('${m.slug}','${side}')">Book</button>`:'';
  return `<div class="gm-line">
    <span class="gm-market">${detail&&!total?escHtml(team)+' ':''}${escHtml(label)}</span>
    <span class="gm-price">${ask==null?'—':(ask*100).toFixed(1)+'¢'}</span>
    ${ps.map(p=>'<span>'+pct(p)+'</span>').join('')}
    <strong class="gm-avg">${pct(avg)}</strong>
    <strong class="gm-gap ${edge>0?'up':edge<0?'down':''}">${edge==null?'—':(edge>0?'+':'')+edge.toFixed(1)}</strong>
    <span class="gm-action">${button}</span></div>`;
}
function gmHeader(){
  return '<div class="gm-head"><span>Market</span><span>Ask</span><span>Codex</span><span>Antigravity</span><span>Claude</span><span>Combined</span><span>Edge <small>pp</small></span><span></span></div>';
}
function gmAge(g){
  const age=Math.max(0,Math.floor((Date.now()-Date.parse(g.checked))/60000));
  return `<span class="${age>=15?'warn':''}">Quotes ${age>=15?'stale · ':''}${age}m ago</span>`;
}
function gmMain(g){return ['ML','SPREAD','TOTAL'].map(t=>g.markets.find(m=>m.market_type===t&&m.main)).filter(Boolean);}
function gmRow(g){
  const yes=slateSide===1;
  const lines=gmMain(g);
  return `<article class="gm-row">
    <button class="gm-open" onclick="gmOpen('${g.slug}')" aria-label="All lines for ${escHtml(g.away+' at '+g.home)}">
      <span class="gm-meta"><b class="league l-${escHtml(g.sport)}">${escHtml(g.sport)}</b> ${gmDay(g.start)} · ${gmTime(g.start)}</span>
      <span class="gm-team"><b>${escHtml(yes?g.away:g.home)}</b> <span>${yes?'@':'vs'} ${escHtml(yes?g.home:g.away)}</span></span>
      <span class="gm-bottom">${gmAge(g)} <b>All lines ›</b></span>
    </button>
    <div class="gm-lines">${gmHeader()}${lines.map(m=>gmLine(g,m,false)).join('')||'<div class="gm-empty">No main line</div>'}</div></article>`;
}
function gmSwitch(total=false){
  return `<div class="gm-switch"><button onclick="gmSide(1)" aria-pressed="${slateSide===1}">${total?'Over':'Away / Over'}</button><button onclick="gmSide(-1)" aria-pressed="${slateSide===-1}">${total?'Under':'Home / Under'}</button></div>`;
}
function gmShowDetail(g){
  const kind=gmKind;
  const types=[['main','Main lines'],['spread','Spreads'],['total','Totals']];
  const lines=kind==='main'?gmMain(g):g.markets.filter(m=>m.market_type===kind.toUpperCase())
    .sort((a,b)=>Number(!!b.main)-Number(!!a.main)||(a.line-b.line)*(kind==='total'?1:slateSide));
  gm('detail').innerHTML=`<button class="gm-back" onclick="gmOpen('')">‹ All games</button>
    <div class="gm-title"><h1>${escHtml(g.away)} @ ${escHtml(g.home)}</h1>
      <span class="gm-meta">${escHtml(g.sport)} · ${gmDay(g.start)} · ${gmTime(g.start)} · ${gmAge(g)}</span></div>
    <div class="gm-controls"><div class="gm-types">${types.map(([k,label])=>`<button aria-pressed="${k===kind}" onclick="gmKind='${k}';drawGames();window.scrollTo(0,0)">${label}</button>`).join('')}</div>${gmSwitch(kind==='total')}</div>`;
  gm('board').innerHTML=`<div class="gm-single">${gmHeader()}${lines.map(m=>gmLine(g,m,true)).join('')||'<div class="gm-empty">No lines available for this market.</div>'}</div>`;
}
function drawGames(){
  const games=(fullSlate?.games||[]).filter(g=>agValid(g.slug)&&Date.parse(g.start)>Date.now()).sort((a,b)=>Date.parse(a.start)-Date.parse(b.start));
  const selected=games.find(g=>g.slug===slateGame);
  gm('tools').hidden=!!selected;
  gm('detail').hidden=!selected;
  gm('message').textContent=slateFailed?'Refresh failed. Check quote times.':!fullSlate?'Loading games…':fullSlate.errors?.length?'Partial coverage. Missing forecasts appear as dashes.':'';
  if(selected){gmShowDetail(selected);return;}
  slateGame='';
  const days=[...new Set(games.map(g=>gmDay(g.start)))];
  const date=gm('date'), prev=date.value;
  date.innerHTML='<option value="">All dates</option>'+days.map(d=>'<option>'+escHtml(d)+'</option>').join('');
  if(days.includes(prev))date.value=prev;
  const query=gm('find').value.trim().toLowerCase();
  const visible=games.filter(g=>(!date.value||gmDay(g.start)===date.value)&&
    (gmSport==='ALL'||gmSport===g.sport)&&[g.away,g.home,g.slug,...(g.teams||[])].join(' ').toLowerCase().includes(query));
  if(gm('sort').value==='edge'){
    const best=g=>Math.max(-1000,...gmMain(g).map(m=>gmPrice(m).edge??-1000));
    visible.sort((a,b)=>best(b)-best(a));
  }
  gm('count').textContent=visible.length;
  gm('sports').innerHTML=['ALL','NFL','NCAAF','NBA','NHL','NCAAB'].map(s=>`<button aria-pressed="${s===gmSport}" onclick="gmSport='${s}';drawGames()">${s==='ALL'?'All':s}</button>`).join('');
  gm('toggle').innerHTML=gmSwitch();
  gm('board').innerHTML=visible.length?`<div class="gm-columns"><span>Game · ${slateSide===1?'Away':'Home'} side</span>${gmHeader()}</div>`+visible.map(gmRow).join(''):
    fullSlate?'<div class="gm-empty">No upcoming games match these filters. <button class="gm-btn" onclick="gmReset()">Reset filters</button></div>':'';
}
function gmReset(){gmSport='ALL';gm('date').value='';gm('find').value='';drawGames();}
function drawResults(){
  const scores=fullSlate?.scores||[];
  gm('scores').innerHTML=scores.length?`<div class="scroll"><table><thead><tr><th>Sport</th><th>Market</th><th>Count</th><th>Codex</th><th>Antigravity</th><th>Claude</th></tr></thead>
    <tbody>${scores.map(r=>`<tr><td>${escHtml(r.sport)}</td><td>${escHtml(r.kind)}</td><td>${r.n}</td>${r.brier.map(b=>'<td>'+b.toFixed(5)+'</td>').join('')}</tr>`).join('')}</tbody></table></div>`:
    '<div class="gm-empty">'+(slateFailed?'Results unavailable.':'Waiting for final scores. Matched moneylines, spreads and totals will appear here.')+'</div>';
}
document.addEventListener('click',e=>{if(!e.target.closest('#edge-menu'))document.getElementById('edge-menu').open=false;});
document.addEventListener('keydown',e=>{if(e.key==='Escape')document.getElementById('edge-menu').open=false;});
let compareScope = 'three';
function independentRows(data, claude, sport) {
  const rows = new Map();
  function put(slug,side,s,start,selection,matchup,key,prob,version,stamp,fair=null) {
    if (!slug || !['YES','NO'].includes(side) || !Number.isFinite(prob) || prob<0 || prob>1) return;
    if ((sport!=='ALL' && sport!==s) || Date.parse(start)<=Date.now()) return;
    const id = [s,slug,side].join('|');
    if (!rows.has(id)) rows.set(id,{slug,side,s,start,selection,matchup});
    rows.get(id)[key]={prob,version,stamp,fair};
  }
  for (const x of data.model_arena?.consensus_board||[]) {
    const m=x.models?.openai;
    if (m) put(x.market_slug,x.side,x.sport,x.start_time,x.selection,x.matchup,'codex',m.prob,m.version,m.forecast_utc);
  }
  for (const p of [...(data.model_plays||[]),...(data.best_value_bets||[])]) {
    put(p.market_slug,p.side,p.sport,p.start_time,p.selection,p.matchup,'original',p.raw_model_prob,
        p.model_version,p.entry_snapshot_utc || data.model_arena?.consensus_board?.find(x=>x.market_slug===p.market_slug && x.side===p.side && x.original?.prob===p.raw_model_prob)?.original?.forecast_utc);
  }
  for (const [s,v] of Object.entries(claude?.sports||{})) {
    for (const g of v.games||[]) for (const m of g.markets||[]) {
      put(m.slug,m.side,s,g.start_utc,m.pick+(m.type==='ML'?' ML':''),g.away+' @ '+g.home,
          'standalone',m.model,g.version||v.version,claude.generated_utc,
          claude.market_test?.[s]?.anchor ? m.fair : null);
    }
  }
  for (const x of rows.values()) {
    const probs=[x.codex,x.original,x.standalone].filter(Boolean).map(m=>m.prob);
    x.count=probs.length;
    x.range=100*(Math.max(...probs)-Math.min(...probs));
  }
  return [...rows.values()].sort((a,b)=>b.count-a.count || b.range-a.range || a.slug.localeCompare(b.slug));
}
function renderIndependent(body,kpis,pill,sport) {
  const rows=independentRows(DATA,CLAUDE,sport);
  const full=rows.filter(x=>x.count===3).length;
  const visible=rows.filter(x=>compareScope==='all'||x.count>=(compareScope==='three'?3:2));
  if (pill) pill.textContent=full+' matched by all three';
  kpis.innerHTML='';
  const ts=t=>Number.isFinite(Date.parse(t))?new Date(t).toISOString().slice(5,16).replace('T',' '):'';
  function cell(m,key) {
    if (!m) return '<td class="num sub">—</td>';
    const pct=(Math.round(m.prob*100*10)/10).toFixed(1);
    const fair=m.fair==null?'':'<div class="sub">Adjusted '+_arFmtProb(m.fair)+'</div>';
    return `<td class="num"><b>${pct}%</b>${fair}<div class="sub">${escHtml(m.version||'')}</div>
      <div class="sub">${m.stamp?(key==='standalone'?'Board ':'')+ts(m.stamp):''}</div></td>`;
  }
  body.innerHTML=`<div class="bar-row"><b>Independent forecasts · ${visible.length} market sides</b>
    <select id="compare-scope" aria-label="Model coverage" onchange="compareScope=this.value;renderArena()">
      <option value="three" ${compareScope==='three'?'selected':''}>All three matched</option>
      <option value="two" ${compareScope==='two'?'selected':''}>At least two</option>
      <option value="all" ${compareScope==='all'?'selected':''}>All forecasts</option>
    </select></div>
    <div class="sub">Same contract, line and side. Codex uses OpenAI Round 1. Antigravity uses the original Model Plays list. Claude uses the standalone model before market adjustment. Times are UTC and may differ. The range is the highest minus the lowest forecast in percentage points.</div>
    ${!CLAUDE?.sports?'<div class="warn">Standalone Claude board unavailable or loading.</div>':''}
    ${!visible.length?'<div class="sub">No matching forecasts for this filter. Choose All forecasts to see available predictions.</div>':
    `<div class="scroll" style="max-height:65vh"><table id="independent-table"><thead><tr><th>Market / side</th>
      <th>Codex</th><th>Antigravity</th><th>Claude</th><th>Range</th></tr></thead>
      <tbody>${visible.map(x=>`<tr><td><b>${escHtml(cleanSelection(x.selection||x.slug))}</b> · ${x.side}
      <div class="sub">${escHtml(x.s)} · ${escHtml(x.matchup||'')} · ${ts(x.start)}</div></td>
      ${cell(x.codex,'codex')}${cell(x.original,'original')}${cell(x.standalone,'standalone')}
      <td class="num">${x.count>1?x.range.toFixed(2)+' pp':'—'}</td></tr>`).join('')}</tbody></table></div>`}`;
}
let ARENA_VIEW = 'consensus';
function setArenaView(v) {
  ARENA_VIEW = v || 'consensus';
  ['saved','consensus',...Object.keys(quantNames),'game','oos','live'].forEach(k => {
    document.getElementById('ar-mode-' + k)?.classList.toggle('active', k === ARENA_VIEW);
  });
  renderArena();
}
function _arFmtPct(v, signed) {
  if (v == null || Number.isNaN(Number(v))) return '—';
  const n = Number(v);
  return (signed && n >= 0 ? '+' : '') + n.toFixed(1) + '%';
}
function _arFmtProb(p) {
  if (p == null || Number.isNaN(Number(p))) return '<span class="sub">—</span>';
  return (Number(p) * 100).toFixed(1) + '%';
}
function renderArena() {
  const ar = DATA?.model_arena;
  const kpiEl = document.getElementById('ar-kpis');
  const bodyEl = document.getElementById('ar-body');
  const pillEl = document.getElementById('ar-meta-pill');
  const spFilt = document.getElementById('ar-sport')?.value || 'ALL';
  if (!kpiEl || !bodyEl) return;
  if (!ar) {
    bodyEl.innerHTML = '<div class="sub">No Model Arena data loaded yet. Click <b>&#8635; Run 4-Way Scan</b>.</div>';
    return;
  }

  const oos = ar.oos_leaderboard || {};
  const live = ar.live_leaderboard || {};

  if (ARENA_VIEW==='saved') { renderIndependent(bodyEl,kpiEl,pillEl,spFilt); return; }
  const boardAll = ar.consensus_board || [];
  const board = spFilt === 'ALL' ? boardAll : boardAll.filter(x => String(x.sport || '').toUpperCase() === spFilt);

  if (pillEl) {
    const oosN = Object.values(oos.by_sport || {}).reduce((a, arr) => a + (arr[0]?.scored_count || 0), 0);
    pillEl.textContent = `${boardAll.length} Live Consensus • ${oosN.toLocaleString()} OOS Games`;
  }

  // 5-Card Provider KPI Strip: 3-LLM Ensemble | Claude | OpenAI | Gemini | Incumbent
  const provOrder = [
    { key: 'ensemble_3llm', title: '3-LLM Ensemble', accent: 'var(--green)' },
    { key: 'claude', title: 'Claude Quant', accent: 'var(--blue)' },
    { key: 'openai', title: 'OpenAI Quant', accent: '#a78bfa' },
    { key: 'gemini', title: 'Gemini Quant', accent: 'var(--amber)' },
    { key: 'incumbent', title: 'Baseline rerun', accent: 'var(--muted)' },
  ];
  kpiEl.innerHTML = provOrder.map(po => {
    const lv = (live.by_provider || {})[po.key] || {};
    const os = (oos.provider_summary || {})[po.key] || {};
    const recTxt = lv.settled > 0 ? `${lv.wins}-${lv.losses}` : `${lv.pending || 0} pending`;
    const clvTxt = lv.mean_clv_cents != null ? `${lv.mean_clv_cents >= 0 ? '+' : ''}${Number(lv.mean_clv_cents).toFixed(2)}¢ CLV` : 'CLV building';
    const roiTxt = lv.maker_roi_pct != null ? `Mkr ${_arFmtPct(lv.maker_roi_pct, true)}` : (lv.settled ? '0%' : 'Awaiting grade');
    let subLine = '';
    if (po.key === 'ensemble_3llm') {
      const c3 = boardAll.filter(x => Number(x.agree_count || 0) >= 3).length;
      subLine = `${c3} 3/3 consensus • ${clvTxt}`;
    } else if (po.key === 'incumbent') {
      subLine = `${os.sports_covered || 0} sports baseline • ${clvTxt}`;
    } else {
      const dll = os.avg_delta_log_loss != null ? `ΔLL ${Number(os.avg_delta_log_loss) >= 0 ? '+' : ''}${Number(os.avg_delta_log_loss).toFixed(5)}` : 'OOS pending';
      subLine = `Beat inc: ${os.sports_beat_incumbent || 0}/${os.sports_covered || 0} • ${dll}`;
    }
    return `<div class="kpi" style="border-top:2px solid ${po.accent};">
      <div class="kpi-l">${po.title}</div>
      <div class="kpi-v" style="font-size:19px;">${recTxt}</div>
      <div class="kpi-s">${roiTxt} &bull; ${subLine}</div>
    </div>`;
  }).join('');

  if (quantNames[ARENA_VIEW]) { renderQuant(bodyEl,board,ARENA_VIEW);return; }
  if (ARENA_VIEW === 'game') { agRender(bodyEl,ar,spFilt);return; }
  if (ARENA_VIEW === 'consensus') {
    if (!board.length) {
      bodyEl.innerHTML = `<div class="sub" style="padding:18px;text-align:center;">
        No upcoming 4-way Arena predictions logged yet for <b>${escHtml(spFilt)}</b>. Click <b>&#8635; Run 4-Way Scan</b> above to score all upcoming Polymarket US games across Claude, OpenAI, Gemini, and the 3-LLM Ensemble.
      </div>`;
      return;
    }
    const rowsHtml = board.map(x => {
      const tag = String(x.consensus_tag || '');
      const tagCls = tag.includes('CONSENSUS') ? 'b-gold' : (tag.includes('MAJORITY') ? 'b-sharp' : 'b-mod');
      const edge = x.ensemble_maker_edge_pct;
      const edgeCls = edge != null && edge >= 0 ? 'pos' : 'neg';
      const dis = Number(x.disagreement_pct || 0);
      const disCls = dis >= 8 ? 'warn' : 'sub';
      return `<tr style="cursor:pointer;" onclick="loadTradeBook('${escHtml(x.market_slug)}','${escHtml(x.side)}');showTab('trade');" title="Click to open live order book in Trade (API)">
        <td>
          <div style="font-weight:700;">${escHtml(cleanSelection(x.selection))}</div>
          <div class="sub" style="font-size:11px;">${escHtml(x.matchup)} &bull; ${escHtml(x.sport)} &bull; ${escHtml(x.proj_vs_line || '')}</div>
        </td>
        <td><span class="badge ${tagCls}">${escHtml(tag)}</span></td>
        ${originalCell(x)}
        <td class="num">${_arFmtProb(x.claude_prob)}</td>
        <td class="num">${_arFmtProb(x.openai_prob)}</td>
        <td class="num">${_arFmtProb(x.gemini_prob)}</td>
        <td class="num"><b class="pos">${_arFmtProb(x.ensemble_prob)}</b></td>
        <td class="num blue"><b>${(Number(x.maker_bid_price || x.price_paid || 0.5) * 100).toFixed(1)}&cent;</b></td>
        <td class="num"><b class="${edgeCls}">${_arFmtPct(edge, true)}</b></td>
        <td class="num ${_arFmtProb(x.pinnacle_prob).includes('—') ? 'sub' : ''}">${_arFmtProb(x.pinnacle_prob)}</td>
        <td class="num ${disCls}">${dis.toFixed(1)}%</td>
      </tr>`;
    }).join('');
    bodyEl.innerHTML = `
      <div class="bar-row">
        <div>
          <b style="font-size:14px;">Live 4-Way Consensus &amp; Disagreement Board (${board.length} Plays)</b>
          <div class="sub">Original Model % shows the same market and side from Model Plays when listed. Only Claude, OpenAI and Gemini contribute to the ensemble. Click any row to open its live order book.</div>
        </div>
      </div>
      <div class="scroll"><table>
        <thead><tr>
          <th>Play / Matchup</th><th>Consensus</th><th class="num">Original Model %</th><th class="num">Claude</th><th class="num">OpenAI</th><th class="num">Gemini</th><th class="num">3-LLM Ens</th><th class="num">Bid</th><th class="num">Ens Edge</th><th class="num">Pin %</th><th class="num">Spread</th>
        </tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table></div>`;
    return;
  }

  if (ARENA_VIEW === 'oos') {
    const bySp = oos.by_sport || {};
    const sportsList = spFilt === 'ALL' ? Object.keys(bySp).sort() : (bySp[spFilt] ? [spFilt] : []);
    if (!sportsList.length) {
      bodyEl.innerHTML = '<div class="sub">No historical OOS experiments found in Quant Lab V2 shared registry.</div>';
      return;
    }
    bodyEl.innerHTML = `
      <div>
        <b style="font-size:14px;">Historical Walk-Forward OOS Leaderboard (Quant Lab V2 Shared Registry)</b>
        <div class="sub">Strictly paired out-of-sample evaluation on identical frozen historical splits (lower Log-Loss, Brier &amp; ECE are better).</div>
      </div>` + sportsList.map(sp => {
      const items = bySp[sp] || [];
      const trs = items.map(it => {
        const isInc = it.provider === 'incumbent';
        const dCls = it.delta_log_loss < 0 ? 'pos' : (it.delta_log_loss > 0 ? 'neg' : 'sub');
        const stCls = it.status === 'CANDIDATE_BEAT_INCUMBENT' ? 'b-ap' : (isInc ? 'b-mod' : 'b-inj');
        const medal = it.rank === 1 ? '🥇 ' : (it.rank === 2 ? '🥈 ' : (it.rank === 3 ? '🥉 ' : ''));
        return `<tr>
          <td><b>${medal}${escHtml(it.label)}</b> <span class="sub" style="font-size:11px;">(${escHtml(it.version)})</span></td>
          <td class="num"><b>${Number(it.log_loss).toFixed(5)}</b></td>
          <td class="num ${dCls}">${isInc ? 'baseline' : (it.delta_log_loss >= 0 ? '+' : '') + Number(it.delta_log_loss).toFixed(5)}</td>
          <td class="num">${Number(it.brier).toFixed(5)}</td>
          <td class="num ${it.delta_brier < 0 ? 'pos' : 'sub'}">${isInc ? '—' : (it.delta_brier >= 0 ? '+' : '') + Number(it.delta_brier).toFixed(5)}</td>
          <td class="num">${Number(it.ece || 0).toFixed(4)}</td>
          <td class="num">${it.margin_mae != null ? Number(it.margin_mae).toFixed(2) : '—'}</td>
          <td class="num">${Number(it.scored_count || 0).toLocaleString()}</td>
          <td><span class="badge ${stCls}">${escHtml(it.status.replace('CANDIDATE_', '').replace('_', ' '))}</span></td>
        </tr>`;
      }).join('');
      return `<div style="margin-top:6px;">
        <div style="font-weight:800;font-size:13px;margin-bottom:4px;color:var(--blue);">${escHtml(sp)} (${(items[0]?.scored_count || 0).toLocaleString()} OOS games)</div>
        <div class="scroll"><table>
          <thead><tr><th>Provider / Version</th><th class="num">Log-Loss</th><th class="num">&Delta; LL</th><th class="num">Brier</th><th class="num">&Delta; Brier</th><th class="num">ECE</th><th class="num">Margin MAE</th><th class="num">N</th><th>Status</th></tr></thead>
          <tbody>${trs}</tbody>
        </table></div>
      </div>`;
    }).join('');
    return;
  }

  // ARENA_VIEW === 'live'
  const byProv = live.by_provider || {};
  const byProvSp = live.by_provider_sport || {};
  const matched = live.matched_head_to_head || {};
  const mByProv = matched.by_provider || {};
  const mByProvSp = matched.by_provider_sport || {};
  const mItems = provOrder.map(po => {
    const ms = spFilt === 'ALL' ? (mByProv[po.key] || null) : ((mByProvSp[po.key] || {})[spFilt] || null);
    return ms && ms.settled > 0 ? { po, ms } : null;
  }).filter(Boolean).sort((a, b) => (Number(a.ms.brier ?? 9) - Number(b.ms.brier ?? 9)));
  const mCount = mItems.length ? mItems[0].ms.settled : 0;
  const mMktBrier = mItems.length ? mItems[0].ms.market_brier : matched.market_brier;
  const mPair = matched.pairwise_mean_diff_pp || {};
  const mPairTxt = Object.keys(mPair).length
    ? ` &bull; Inter-model spread: ${Object.entries(mPair).map(([k, v]) => `${k.replace('_vs_', ' vs ')} ${Number(v).toFixed(2)}pp`).join(', ')}`
    : '';
  const matchedHtml = mCount > 0 ? `
    <div style="margin-bottom:14px;padding:12px;border:1px solid rgba(99,230,192,0.35);border-radius:12px;background:rgba(99,230,192,0.04);">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
        <div>
          <b style="font-size:14px;color:var(--mint);">Matched Head-to-Head (${mCount.toLocaleString()} Exact Same Markets &bull; ${escHtml(spFilt)})</b>
          <div class="sub">Zero selection bias &mdash; every provider scored on the exact same settled markets${mMktBrier != null ? ` (Market Mid Brier: <b>${Number(mMktBrier).toFixed(4)}</b>)` : ''}${mPairTxt}</div>
        </div>
        <span class="badge b-ap">Apples-to-Apples</span>
      </div>
      <div class="scroll"><table>
        <thead><tr>
          <th>Provider</th><th class="num">Brier</th><th class="num">vs Mkt</th><th class="num">Log-Loss</th><th class="num">Maker CLV</th><th class="num">Taker CLV</th><th class="num">&ge;5&cent; Edge (N)</th><th class="num">&ge;5&cent; W-L</th><th class="num">&ge;5&cent; Taker ROI</th><th class="num">&ge;5&cent; Maker ROI</th>
        </tr></thead>
        <tbody>${mItems.map(({ po, ms }, idx) => {
          const medal = idx === 0 ? '🥇 ' : (idx === 1 ? '🥈 ' : (idx === 2 ? '🥉 ' : ''));
          const dB = ms.brier_vs_market;
          const dBCls = dB != null && dB < 0 ? 'pos' : (dB != null && dB > 0 ? 'neg' : 'sub');
          const dBTxt = dB != null ? `${dB >= 0 ? '+' : ''}${Number(dB).toFixed(4)}` : '—';
          const mClvTxt = ms.mean_maker_clv_cents != null ? `${ms.mean_maker_clv_cents >= 0 ? '+' : ''}${Number(ms.mean_maker_clv_cents).toFixed(2)}¢` : '—';
          const tClvTxt = ms.mean_clv_cents != null ? `${ms.mean_clv_cents >= 0 ? '+' : ''}${Number(ms.mean_clv_cents).toFixed(2)}¢` : '—';
          const e5Rec = ms.edge5c_n > 0 ? `${ms.edge5c_wins}-${ms.edge5c_losses} (${ms.edge5c_win_rate_pct}%)` : '—';
          return `<tr>
            <td><b>${medal}${po.title}</b></td>
            <td class="num"><b>${ms.brier != null ? Number(ms.brier).toFixed(4) : '—'}</b></td>
            <td class="num ${dBCls}"><b>${dBTxt}</b></td>
            <td class="num">${ms.log_loss != null ? Number(ms.log_loss).toFixed(4) : '—'}</td>
            <td class="num ${ms.mean_maker_clv_cents > 0 ? 'pos' : (ms.mean_maker_clv_cents < 0 ? 'neg' : 'sub')}"><b>${mClvTxt}</b></td>
            <td class="num ${ms.mean_clv_cents > 0 ? 'pos' : (ms.mean_clv_cents < 0 ? 'neg' : 'sub')}">${tClvTxt}</td>
            <td class="num">${ms.edge5c_n || 0}</td>
            <td class="num">${e5Rec}</td>
            <td class="num ${Number(ms.edge5c_taker_roi_pct || 0) >= 0 ? 'pos' : 'neg'}"><b>${_arFmtPct(ms.edge5c_taker_roi_pct, true)}</b></td>
            <td class="num ${Number(ms.edge5c_maker_roi_pct || 0) >= 0 ? 'pos' : 'neg'}"><b>${_arFmtPct(ms.edge5c_maker_roi_pct, true)}</b></td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>
    </div>` : '';

  const rows = provOrder.map(po => {
    const s = spFilt === 'ALL' ? (byProv[po.key] || {}) : ((byProvSp[po.key] || {})[spFilt] || {});
    const rec = s.settled > 0 ? `${s.wins}-${s.losses}` : '0-0';
    const bss = s.brier_skill_vs_market != null ? `${s.brier_skill_vs_market >= 0 ? '+' : ''}${(Number(s.brier_skill_vs_market) * 100).toFixed(1)}%` : '—';
    const mclv = s.mean_maker_clv_cents != null ? `${s.mean_maker_clv_cents >= 0 ? '+' : ''}${Number(s.mean_maker_clv_cents).toFixed(2)}¢` : '—';
    const clv = s.mean_clv_cents != null ? `${s.mean_clv_cents >= 0 ? '+' : ''}${Number(s.mean_clv_cents).toFixed(2)}¢` : '—';
    return `<tr>
      <td><b>${po.title}</b></td>
      <td class="num">${rec} <span class="sub">(${s.pending || 0} pend)</span></td>
      <td class="num">${_arFmtPct(s.win_rate_pct, false)}</td>
      <td class="num sub">${_arFmtPct(s.exp_win_rate_pct, false)}</td>
      <td class="num ${s.calibration_gap_pct >= 0 ? 'pos' : 'neg'}">${_arFmtPct(s.calibration_gap_pct, true)}</td>
      <td class="num">${s.brier != null ? Number(s.brier).toFixed(4) : '—'}</td>
      <td class="num ${s.brier_skill_vs_market > 0 ? 'pos' : (s.brier_skill_vs_market < 0 ? 'neg' : 'sub')}"><b>${bss}</b></td>
      <td class="num ${s.mean_maker_clv_cents > 0 ? 'pos' : (s.mean_maker_clv_cents < 0 ? 'neg' : 'sub')}"><b>${mclv}</b></td>
      <td class="num ${s.mean_clv_cents > 0 ? 'pos' : (s.mean_clv_cents < 0 ? 'neg' : 'sub')}">${clv}</td>
      <td class="num">${_arFmtPct(s.maker_beat_close_pct != null ? s.maker_beat_close_pct : s.beat_close_pct, false)}</td>
      <td class="num ${s.maker_roi_pct >= 0 ? 'pos' : 'neg'}"><b>${_arFmtPct(s.maker_roi_pct, true)}</b></td>
      <td class="num ${s.taker_roi_pct >= 0 ? 'pos' : 'neg'}">${_arFmtPct(s.taker_roi_pct, true)}</td>
    </tr>`;
  }).join('');
  bodyEl.innerHTML = `${matchedHtml}
    <div>
      <b style="font-size:14px;">All Logged Coverage &mdash; Live Forward Paper Arena (${escHtml(spFilt)} &bull; ${live.total_records || 0} Total Predictions)</b>
      <div class="sub">Includes unmatched markets (e.g. extra small-school NCAAB games). Compare providers fairly using the <b>Matched Head-to-Head</b> table above.</div>
    </div>
    <div class="scroll"><table>
      <thead><tr>
        <th>Provider</th><th class="num">Record</th><th class="num">Win %</th><th class="num">Exp %</th><th class="num">Cal Gap</th><th class="num">Brier</th><th class="num">Skill vs Mkt</th><th class="num">Maker CLV</th><th class="num">Taker CLV</th><th class="num">Mkr Beat Close</th><th class="num">Maker ROI</th><th class="num">Taker ROI</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table></div>`;
}

async function triggerArenaScan() {
  if (window.__STATIC_OVERVIEW__) return;
  const btn = document.getElementById('btn-ar-scan');
  if (btn) { btn.disabled = true; btn.textContent = 'Scanning 4 Models...'; }
  try {
    const r = await fetch('/api/arena/scan', { method: 'POST' });
    const d = await r.json();
    if (!r.ok && r.status !== 200) {
      alert(d.error || 'Arena scan could not start.');
      if (btn) { btn.disabled = false; btn.innerHTML = '&#8635; Run 4-Way Scan'; }
      return;
    }
    const poll = setInterval(async () => {
      try {
        const sr = await fetch('/api/arena/status');
        const sd = await sr.json();
        if (!sd.running) {
          clearInterval(poll);
          if (btn) { btn.disabled = false; btn.innerHTML = '&#8635; Run 4-Way Scan'; }
          await refresh();
          renderArena();
        }
      } catch (_) {}
    }, 3000);
  } catch (err) {
    if (btn) { btn.disabled = false; btn.innerHTML = '&#8635; Run 4-Way Scan'; }
    alert(String(err));
  }
}

// =========================================================================
// FULL MODEL PROJECTIONS & ANY-LINE EXPLORER (ALL GAMES + NFL PLAYER PROPS)
// =========================================================================
let PROJ_VIEW = 'games';
let PROJ_DATA = null;
let PROJ_PROPS_DATA = null;
let PROJ_SELECTED_SLUG = null;

function setProjView(v) {
  PROJ_VIEW = v || 'games';
  document.getElementById('pr-mode-games')?.classList.toggle('active', PROJ_VIEW === 'games');
  document.getElementById('pr-mode-props')?.classList.toggle('active', PROJ_VIEW === 'props');
  document.getElementById('pr-sport')?.classList.toggle('hidden', PROJ_VIEW !== 'games');
  document.getElementById('pr-date')?.classList.toggle('hidden', PROJ_VIEW !== 'games');
  document.getElementById('pr-nfl-game')?.classList.toggle('hidden', PROJ_VIEW !== 'props');
  document.getElementById('pr-props-calc')?.classList.toggle('hidden', PROJ_VIEW !== 'props');
  if (PROJ_VIEW !== 'games') {
    document.getElementById('pr-calc-box')?.classList.add('hidden');
  }
  if (PROJ_VIEW === 'props') {
    loadNflPropsProjections(false);
  } else {
    renderProjections();
  }
}

async function loadProjections(force) {
  if (window.__STATIC_OVERVIEW__) return;
  if (PROJ_DATA && !force) {
    renderProjections();
    return;
  }
  const bodyEl = document.getElementById('pr-body');
  if (bodyEl && !PROJ_DATA) bodyEl.innerHTML = '<div class="sub" style="padding:14px;">Loading full upcoming slate projections...</div>';
  try {
    const r = await fetch('/api/projections');
    PROJ_DATA = await r.json();
    const prCnt = document.getElementById('pr-cnt');
    if (prCnt) prCnt.textContent = String(PROJ_DATA.total_games || 0);
    // Populate date dropdown
    const dtSel = document.getElementById('pr-date');
    if (dtSel) {
      const prevV = dtSel.value || 'ALL';
      const dates = [...new Set((PROJ_DATA.games || []).map(g => g.event_date).filter(Boolean))].sort();
      dtSel.innerHTML = '<option value="ALL">All Days</option>' + dates.map(d => `<option value="${escHtml(d)}">${escHtml(d)}</option>`).join('');
      if (dates.includes(prevV)) dtSel.value = prevV;
    }
    // Populate NFL game dropdown for Props sub-view (default to soonest upcoming NFL game for instant load)
    const nflSel = document.getElementById('pr-nfl-game');
    if (nflSel) {
      const prevG = nflSel.value || '';
      const nflGs = (PROJ_DATA.games || []).filter(g => g.sport === 'NFL');
      nflSel.innerHTML = '<option value="">All Upcoming NFL Games</option>' + nflGs.map(g => `<option value="${escHtml(g.event_slug)}">${escHtml(g.event_date)} &bull; ${escHtml(g.matchup)}</option>`).join('');
      if (prevG) {
        nflSel.value = prevG;
      } else if (nflGs.length && !nflSel.dataset.inited) {
        nflSel.value = nflGs[0].event_slug;
        nflSel.dataset.inited = '1';
      }
    }
    renderProjections();
  } catch (err) {
    if (bodyEl) bodyEl.innerHTML = `<div class="sub neg">Failed to load projections: ${escHtml(String(err))}</div>`;
  }
}

async function reloadProjections() {
  if (PROJ_VIEW === 'props') {
    await loadNflPropsProjections(true);
  } else {
    await loadProjections(true);
  }
}

function _prFmtTime(iso) {
  if (!iso) return '';
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso).slice(0, 16);
    return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
  } catch (_) { return String(iso).slice(0, 16); }
}

function _prFmtSpread(away, home, awayMargin) {
  const m = Number(awayMargin || 0);
  if (Math.abs(m) < 0.05) return 'PK';
  return m > 0 ? `${away} -${m.toFixed(1)}` : `${home} -${Math.abs(m).toFixed(1)}`;
}

function renderProjections() {
  if (PROJ_VIEW === 'props') {
    renderNflPropsProjections();
    return;
  }
  const bodyEl = document.getElementById('pr-body');
  const pillEl = document.getElementById('pr-meta-pill');
  if (!bodyEl) return;
  if (!PROJ_DATA || !(PROJ_DATA.games || []).length) {
    bodyEl.innerHTML = '<div class="sub" style="padding:14px;">No upcoming full-slate game projections loaded yet. Click <b>&#8635; Reload</b>.</div>';
    return;
  }
  const spFilt = document.getElementById('pr-sport')?.value || 'ALL';
  const dtFilt = document.getElementById('pr-date')?.value || 'ALL';
  const q = String(document.getElementById('pr-search')?.value || '').trim().toLowerCase();

  let list = PROJ_DATA.games || [];
  if (spFilt !== 'ALL') list = list.filter(g => g.sport === spFilt);
  if (dtFilt !== 'ALL') list = list.filter(g => g.event_date === dtFilt);
  if (q) {
    list = list.filter(g =>
      String(g.matchup || '').toLowerCase().includes(q)
      || String(g.event_slug || '').toLowerCase().includes(q)
      || String(g.sport || '').toLowerCase().includes(q)
    );
  }

  if (pillEl) {
    const byS = PROJ_DATA.by_sport || {};
    const parts = Object.entries(byS).sort().map(([k, v]) => `${k} ${v}`).join(' • ');
    pillEl.textContent = `${list.length}/${PROJ_DATA.total_games || 0} Games (${parts})`;
  }

  if (!list.length) {
    bodyEl.innerHTML = '<div class="sub" style="padding:16px;text-align:center;">No games match those filters.</div>';
    return;
  }

  const rowsHtml = list.map(g => {
    const awayFav = Number(g.model_away_prob) >= 0.5;
    const pmMl = (g.pm_ml_yes_bid != null && g.pm_ml_yes_ask != null)
      ? `${(g.pm_ml_yes_bid * 100).toFixed(1)}&cent; / ${(g.pm_ml_yes_ask * 100).toFixed(1)}&cent;`
      : '<span class="sub">—</span>';
    const pinTxt = g.sharp_away_prob != null
      ? `${(g.sharp_away_prob * 100).toFixed(1)}% / ${(g.sharp_home_prob * 100).toFixed(1)}%`
      : '<span class="sub">—</span>';
    const ensA = g.arena_ml_away?.ensemble_3llm;
    const ensTxt = ensA != null
      ? `<b class="pos">${(ensA * 100).toFixed(1)}%</b> / ${((1 - ensA) * 100).toFixed(1)}%`
      : '<span class="sub">—</span>';
    const spTxt = g.main_spread_away_line != null
      ? `${escHtml(g.away_team)} ${Number(g.main_spread_away_line) >= 0 ? '+' : ''}${Number(g.main_spread_away_line).toFixed(1)} (${g.main_spread_away_prob != null ? (g.main_spread_away_prob * 100).toFixed(1) + '%' : '—'})`
      : '<span class="sub">—</span>';
    const totTxt = g.main_total_line != null
      ? `O/U ${Number(g.main_total_line).toFixed(1)} (${g.main_total_over_prob != null ? 'O ' + (g.main_total_over_prob * 100).toFixed(1) + '%' : '—'})`
      : '<span class="sub">—</span>';
    const selCls = (g.event_slug === PROJ_SELECTED_SLUG) ? ' style="background:rgba(56,189,248,0.10);cursor:pointer;"' : ' style="cursor:pointer;"';
    return `<tr${selCls} onclick="openGameLineCalc('${escHtml(g.event_slug)}')" title="Click to project ANY custom spread or total line for this game">
      <td>
        <div style="font-weight:700;">${escHtml(g.matchup)}</div>
        <div class="sub" style="font-size:11px;"><span class="badge b-mod" style="font-size:10px;padding:1px 5px;">${escHtml(g.sport)}</span> ${_prFmtTime(g.start_time)}${g.pregame_notes ? ' &bull; ' + escHtml(g.pregame_notes).slice(0, 48) : ''}</div>
      </td>
      <td class="num"><b>${Number(g.exp_away).toFixed(1)} &ndash; ${Number(g.exp_home).toFixed(1)}</b><div class="sub" style="font-size:11px;">Tot ${Number(g.proj_total).toFixed(1)}</div></td>
      <td class="num"><b>${escHtml(_prFmtSpread(g.away_team, g.home_team, g.proj_margin_away))}</b><div class="sub" style="font-size:11px;">${spTxt}</div></td>
      <td class="num">${totTxt}</td>
      <td class="num"><b class="${awayFav ? 'pos' : ''}">${(Number(g.model_away_prob) * 100).toFixed(1)}%</b> / <b class="${!awayFav ? 'pos' : ''}">${(Number(g.model_home_prob) * 100).toFixed(1)}%</b></td>
      <td class="num blue">${pmMl}${g.quote_live ? '<div class="sub" style="font-size:10px;color:var(--green);">Live WS</div>' : ''}</td>
      <td class="num">${pinTxt}</td>
      <td class="num">${ensTxt}</td>
      <td><button class="qbtn active" style="padding:4px 8px;font-size:11px;" onclick="event.stopPropagation();openGameLineCalc('${escHtml(g.event_slug)}')">Any Line</button></td>
    </tr>`;
  }).join('');

  bodyEl.innerHTML = `
    <div class="bar-row" style="margin:0;">
      <div>
        <b style="font-size:14px;">All Upcoming Model Projections (${list.length} Games)</b>
        <div class="sub">Every matched game across NFL, NBA, NHL, and NCAAB (not filtered to +EV). Click any row to test <b>any custom spread or total line</b>. ML columns show <b>Away / Home</b>.</div>
      </div>
    </div>
    <div class="scroll"><table>
      <thead><tr>
        <th>Matchup / Start</th><th class="num">Proj Score</th><th class="num">Proj / Main Spread</th><th class="num">Main Total</th><th class="num">Model ML (A/H)</th><th class="num">PM Away ML</th><th class="num">Pinnacle (A/H)</th><th class="num">3-LLM Ens (A/H)</th><th>Custom</th>
      </tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table></div>`;
}

function openGameLineCalc(eventSlug) {
  const g = (PROJ_DATA?.games || []).find(x => x.event_slug === eventSlug);
  const box = document.getElementById('pr-calc-box');
  if (!g || !box) return;
  PROJ_SELECTED_SLUG = eventSlug;
  box.classList.remove('hidden');

  const defSp = g.main_spread_away_line != null ? Number(g.main_spread_away_line) : (Math.round(-Number(g.proj_margin_away) * 2) / 2);
  const defTot = g.main_total_line != null ? Number(g.main_total_line) : (Math.round(Number(g.proj_total) * 2) / 2);
  const pp = g.pillar_probs || {};
  const pillarTxt = ['elo','linear','xgb','mc']
    .filter(k => pp[k] != null)
    .map(k => `${k.toUpperCase()}: ${((1 - Number(pp[k])) * 100).toFixed(1)}% / ${(Number(pp[k]) * 100).toFixed(1)}%`)
    .join(' &bull; ');
  const am = g.arena_ml_away || {};
  const llmTxt = ['claude','openai','gemini','ensemble_3llm']
    .filter(k => am[k] != null)
    .map(k => `${k === 'ensemble_3llm' ? '3-LLM Ens' : k.toUpperCase()}: ${(Number(am[k]) * 100).toFixed(1)}% ${escHtml(g.away_team)}`)
    .join(' &bull; ');

  box.innerHTML = `
    <div class="bar-row" style="margin:0;">
      <div>
        <b style="font-size:15px;">${escHtml(g.matchup)}</b>
        <span class="badge b-mod" style="margin-left:6px;">${escHtml(g.sport)}</span>
        <span class="sub" style="margin-left:8px;">Proj Score: <b>${escHtml(g.away_team)} ${Number(g.exp_away).toFixed(1)} &ndash; ${escHtml(g.home_team)} ${Number(g.exp_home).toFixed(1)}</b> (Total <b>${Number(g.proj_total).toFixed(1)}</b>, &sigma;<sub>m</sub>=${g.margin_std}, &sigma;<sub>t</sub>=${g.total_std})</span>
      </div>
      <div style="display:flex;gap:6px;align-items:center;">
        ${g.ml_market_slug ? `<button class="qbtn" onclick="loadTradeBook('${escHtml(g.ml_market_slug)}','YES');showTab('trade');">Open ML Book</button>` : ''}
        ${g.spread_market_slug ? `<button class="qbtn" onclick="loadTradeBook('${escHtml(g.spread_market_slug)}','YES');showTab('trade');">Open Spread Book</button>` : ''}
        ${g.total_market_slug ? `<button class="qbtn" onclick="loadTradeBook('${escHtml(g.total_market_slug)}','YES');showTab('trade');">Open Total Book</button>` : ''}
        <button class="qbtn" onclick="document.getElementById('pr-calc-box').classList.add('hidden');PROJ_SELECTED_SLUG=null;">&times; Close</button>
      </div>
    </div>
    <div class="sub" style="font-size:11.5px;">
      <b>4 Pillars (Away/Home):</b> ${pillarTxt || '—'}
      ${llmTxt ? `<br/><b>3-LLM Arena ML:</b> ${llmTxt}` : ''}
      ${g.drivers_summary ? `<br/><b>Top Drivers:</b> ${escHtml(g.drivers_summary)}` : ''}
      ${g.pregame_notes ? `<br/><b>Pregame Notes:</b> ${escHtml(g.pregame_notes)}` : ''}
    </div>
    <div class="two-col" style="gap:12px;">
      <div style="background:rgba(15,23,42,0.55);border:1px solid var(--border);border-radius:10px;padding:10px 12px;display:grid;gap:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <b>Custom Spread (${escHtml(g.away_team)} Line)</b>
          <div style="display:flex;gap:4px;align-items:center;">
            <button class="qbtn" style="padding:3px 7px;" onclick="stepCustomLine('SPREAD',-1)">-1</button>
            <button class="qbtn" style="padding:3px 7px;" onclick="stepCustomLine('SPREAD',-0.5)">-0.5</button>
            <input id="pr-sp-in" type="number" step="0.5" value="${defSp}" style="width:76px;text-align:center;font-weight:700;" oninput="calcCustomGameLine('SPREAD')"/>
            <button class="qbtn" style="padding:3px 7px;" onclick="stepCustomLine('SPREAD',0.5)">+0.5</button>
            <button class="qbtn" style="padding:3px 7px;" onclick="stepCustomLine('SPREAD',1)">+1</button>
          </div>
        </div>
        <div id="pr-sp-out" class="sub">Calculating...</div>
      </div>
      <div style="background:rgba(15,23,42,0.55);border:1px solid var(--border);border-radius:10px;padding:10px 12px;display:grid;gap:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <b>Custom Total (Over / Under)</b>
          <div style="display:flex;gap:4px;align-items:center;">
            <button class="qbtn" style="padding:3px 7px;" onclick="stepCustomLine('TOTAL',-1)">-1</button>
            <button class="qbtn" style="padding:3px 7px;" onclick="stepCustomLine('TOTAL',-0.5)">-0.5</button>
            <input id="pr-tot-in" type="number" step="0.5" value="${defTot}" style="width:76px;text-align:center;font-weight:700;" oninput="calcCustomGameLine('TOTAL')"/>
            <button class="qbtn" style="padding:3px 7px;" onclick="stepCustomLine('TOTAL',0.5)">+0.5</button>
            <button class="qbtn" style="padding:3px 7px;" onclick="stepCustomLine('TOTAL',1)">+1</button>
          </div>
        </div>
        <div id="pr-tot-out" class="sub">Calculating...</div>
      </div>
    </div>`;

  calcCustomGameLine('SPREAD');
  calcCustomGameLine('TOTAL');
  box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  renderProjections();
}

function stepCustomLine(mt, delta) {
  const el = document.getElementById(mt === 'SPREAD' ? 'pr-sp-in' : 'pr-tot-in');
  if (!el) return;
  const cur = Number(el.value || 0);
  el.value = (cur + delta).toFixed(1);
  calcCustomGameLine(mt);
}

async function calcCustomGameLine(mt) {
  const g = (PROJ_DATA?.games || []).find(x => x.event_slug === PROJ_SELECTED_SLUG);
  const el = document.getElementById(mt === 'SPREAD' ? 'pr-sp-in' : 'pr-tot-in');
  const outEl = document.getElementById(mt === 'SPREAD' ? 'pr-sp-out' : 'pr-tot-out');
  if (!g || !el || !outEl) return;
  const ln = Number(el.value);
  if (Number.isNaN(ln)) return;
  try {
    const qs = new URLSearchParams({
      event_slug: g.event_slug,
      market_type: mt,
      line: String(ln),
    });
    const r = await fetch('/api/projections/line?' + qs.toString());
    const d = await r.json();
    if (!d.ok) {
      outEl.innerHTML = `<span class="neg">${escHtml(d.error || 'Error')}</span>`;
      return;
    }
    if (mt === 'SPREAD') {
      const aLn = (d.away_line >= 0 ? '+' : '') + Number(d.away_line).toFixed(1);
      const hLn = (d.home_line >= 0 ? '+' : '') + Number(d.home_line).toFixed(1);
      const pushTxt = d.push_prob > 0.001 ? ` &bull; Push ${(d.push_prob * 100).toFixed(1)}%` : '';
      outEl.innerHTML = `
        <div style="display:flex;justify-content:space-between;gap:10px;font-size:13px;">
          <span><b>${escHtml(g.away_team)} ${aLn}:</b> <b class="${d.away_cover_prob >= 0.5 ? 'pos' : ''}">${(d.away_cover_prob * 100).toFixed(1)}%</b> (${d.away_fair_cents.toFixed(1)}&cent; / ${escHtml(d.away_fair_odds)})</span>
          <span><b>${escHtml(g.home_team)} ${hLn}:</b> <b class="${d.home_cover_prob >= 0.5 ? 'pos' : ''}">${(d.home_cover_prob * 100).toFixed(1)}%</b> (${d.home_fair_cents.toFixed(1)}&cent; / ${escHtml(d.home_fair_odds)})</span>
        </div>
        <div class="sub" style="font-size:11px;margin-top:4px;">Model projected margin: ${escHtml(_prFmtSpread(g.away_team, g.home_team, d.proj_away_margin))}${pushTxt}</div>`;
    } else {
      const pushTxt = d.push_prob > 0.001 ? ` &bull; Push ${(d.push_prob * 100).toFixed(1)}%` : '';
      outEl.innerHTML = `
        <div style="display:flex;justify-content:space-between;gap:10px;font-size:13px;">
          <span><b>Over ${Number(d.total_line).toFixed(1)}:</b> <b class="${d.over_prob >= 0.5 ? 'pos' : ''}">${(d.over_prob * 100).toFixed(1)}%</b> (${d.over_fair_cents.toFixed(1)}&cent; / ${escHtml(d.over_fair_odds)})</span>
          <span><b>Under ${Number(d.total_line).toFixed(1)}:</b> <b class="${d.under_prob >= 0.5 ? 'pos' : ''}">${(d.under_prob * 100).toFixed(1)}%</b> (${d.under_fair_cents.toFixed(1)}&cent; / ${escHtml(d.under_fair_odds)})</span>
        </div>
        <div class="sub" style="font-size:11px;margin-top:4px;">Model projected total: <b>${Number(d.proj_total).toFixed(1)}</b> (gap ${(Number(d.proj_total) - Number(d.total_line)) >= 0 ? '+' : ''}${(Number(d.proj_total) - Number(d.total_line)).toFixed(1)})${pushTxt}</div>`;
    }
  } catch (err) {
    outEl.innerHTML = `<span class="neg">${escHtml(String(err))}</span>`;
  }
}

async function loadNflPropsProjections(force) {
  if (window.__STATIC_OVERVIEW__) return;
  const evSlug = document.getElementById('pr-nfl-game')?.value || '';
  if (PROJ_PROPS_DATA && !force && (PROJ_PROPS_DATA._evSlug || '') === evSlug) {
    renderNflPropsProjections();
    return;
  }
  const bodyEl = document.getElementById('pr-body');
  if (bodyEl) bodyEl.innerHTML = '<div class="sub" style="padding:14px;">Loading upgraded NFL player prop projections (Mean, Median, Skew, Live ESPN Injuries)...</div>';
  try {
    const qs = new URLSearchParams();
    if (evSlug) qs.set('event_slug', evSlug);
    const r = await fetch('/api/projections/nfl-props' + (qs.toString() ? '?' + qs.toString() : ''));
    PROJ_PROPS_DATA = await r.json();
    PROJ_PROPS_DATA._evSlug = evSlug;
    renderNflPropsProjections();
  } catch (err) {
    if (bodyEl) bodyEl.innerHTML = `<div class="sub neg">Failed to load NFL player props: ${escHtml(String(err))}</div>`;
  }
}

function prefillCustomNflProp(name, ptype, line) {
  const pe = document.getElementById('pr-cp-player');
  const te = document.getElementById('pr-cp-type');
  const le = document.getElementById('pr-cp-line');
  if (pe) pe.value = name;
  if (te) te.value = ptype;
  if (le) le.value = String(line);
  calcCustomNflProp();
  document.getElementById('pr-props-calc')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

async function calcCustomNflProp() {
  const player = String(document.getElementById('pr-cp-player')?.value || '').trim();
  const ptype = String(document.getElementById('pr-cp-type')?.value || 'REC_YDS');
  const line = Number(document.getElementById('pr-cp-line')?.value);
  const outEl = document.getElementById('pr-cp-out');
  if (!outEl) return;
  if (!player || Number.isNaN(line)) {
    outEl.innerHTML = '<span class="warn">Enter a player name and line (e.g. George Kittle, REC_YDS, 54.5).</span>';
    return;
  }
  outEl.innerHTML = 'Calculating upgraded projection...';
  try {
    const qs = new URLSearchParams({ player, prop_type: ptype, line: String(line) });
    const evSlug = document.getElementById('pr-nfl-game')?.value || '';
    if (evSlug) qs.set('event_slug', evSlug);
    const r = await fetch('/api/projections/nfl-props?' + qs.toString());
    const d = await r.json();
    const players = d.players || [];
    if (!players.length) {
      outEl.innerHTML = `<span class="warn">No matching active NFL player found for "${escHtml(player)}".</span>`;
      return;
    }
    outEl.innerHTML = players.slice(0, 4).map(pl => {
      const pr = (pl.props || [])[0];
      if (!pr) return '';
      const skewBadge = pr.right_skew_trap
        ? '<span class="badge b-inj" style="margin-left:6px;">Right-Skew Trap</span>'
        : (pr.skew_ratio >= 1.15 ? `<span class="badge b-mod" style="margin-left:6px;">Skew ${pr.skew_ratio}x</span>` : '');
      const notesTxt = (pr.notes || []).length ? `<div class="sub" style="font-size:11px;margin-top:3px;"><b>Live Modifiers:</b> ${escHtml(pr.notes.join(' • '))}</div>` : '';
      return `<div style="background:rgba(15,23,42,0.6);border:1px solid var(--border);border-radius:9px;padding:9px 11px;margin-top:6px;">
        <div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:13px;">
          <span><b>${escHtml(pl.player_name)}</b> (${escHtml(pl.position)}, ${escHtml(pl.team)} vs ${escHtml(pl.opp_team || '—')}) &mdash; <b>${escHtml(pr.prop_type)} &ge; ${pr.line}</b>${pl.injury_status ? ` <span class="badge b-inj">${escHtml(pl.injury_status)}</span>` : ''}${skewBadge}</span>
          <span>Over: <b class="${pr.prob_over >= 0.5 ? 'pos' : ''}">${(pr.prob_over * 100).toFixed(1)}%</b> (${pr.over_fair_cents.toFixed(1)}&cent; / ${escHtml(pr.over_fair_odds)}) &bull; Under: <b>${(pr.prob_under * 100).toFixed(1)}%</b> (${pr.under_fair_cents.toFixed(1)}&cent;)</span>
        </div>
        <div class="sub" style="font-size:11.5px;margin-top:4px;">
          Proj Mean: <b>${pr.proj_mean}</b> &bull; Parametric Median: <b>${pr.proj_median}</b> &bull; Opp Def: ${pr.opp_mult}x &bull; Script/Env: ${pr.env_mult}x &bull; Inj Mult: ${pr.inj_mult}x &bull; Last 4: [${(pr.recent_last4 || []).join(', ')}]
        </div>${notesTxt}
      </div>`;
    }).join('');
  } catch (err) {
    outEl.innerHTML = `<span class="neg">${escHtml(String(err))}</span>`;
  }
}

function renderNflPropsProjections() {
  const bodyEl = document.getElementById('pr-body');
  const pillEl = document.getElementById('pr-meta-pill');
  if (!bodyEl) return;
  const d = PROJ_PROPS_DATA;
  if (!d || !(d.players || []).length) {
    bodyEl.innerHTML = '<div class="sub" style="padding:14px;">No NFL player projections loaded.</div>';
    return;
  }
  const q = String(document.getElementById('pr-search')?.value || '').trim().toLowerCase();
  let list = d.players || [];
  if (q) {
    list = list.filter(pl =>
      String(pl.player_name || '').toLowerCase().includes(q)
      || String(pl.team || '').toLowerCase().includes(q)
      || String(pl.matchup || '').toLowerCase().includes(q)
      || String(pl.position || '').toLowerCase().includes(q)
    );
  }
  if (pillEl) pillEl.textContent = `${list.length} NFL Players (${d.model_version || 'nfl_props_v4'})`;

  const rowsHtml = list.slice(0, 120).map(pl => {
    const pCards = (pl.props || []).map(pr => {
      const trap = pr.right_skew_trap ? ' <span class="badge b-inj" style="font-size:9.5px;">Skew</span>' : '';
      return `<button class="qbtn" style="padding:3px 7px;font-size:11px;margin:2px;" onclick="prefillCustomNflProp('${escHtml(pl.player_name)}','${escHtml(pr.prop_type)}',${pr.line})" title="Click to test custom lines for ${escHtml(pl.player_name)} ${escHtml(pr.prop_type)}">
        <b>${escHtml(pr.prop_type)}</b> ${pr.proj_mean} <span class="sub">(Med ${pr.proj_median})</span> &bull; &ge;${pr.line}: <b class="${pr.prob_over >= 0.5 ? 'pos' : ''}">${(pr.prob_over * 100).toFixed(0)}%</b>${trap}
      </button>`;
    }).join('');
    const allNotes = [...new Set((pl.props || []).flatMap(pr => pr.notes || []))];
    return `<tr>
      <td>
        <div style="font-weight:700;">${escHtml(pl.player_name)} <span class="badge b-mod" style="font-size:10px;padding:1px 5px;">${escHtml(pl.position)}</span>${pl.injury_status ? ` <span class="badge b-inj" style="font-size:10px;padding:1px 5px;">${escHtml(pl.injury_status)}</span>` : ''}</div>
        <div class="sub" style="font-size:11px;">${escHtml(pl.team)} &bull; ${escHtml(pl.matchup)} (${escHtml(pl.event_date || '')})</div>
      </td>
      <td>${pCards}</td>
      <td class="sub" style="font-size:11px;">${allNotes.length ? escHtml(allNotes.join(' • ')) : '—'}</td>
    </tr>`;
  }).join('');

  bodyEl.innerHTML = `
    <div class="bar-row" style="margin:0;">
      <div>
        <b style="font-size:14px;">All Upcoming NFL Player Projections (${list.length} Players)</b>
        <div class="sub">Powered by <b>${escHtml(d.model_version || 'nfl_props_v4')}</b> (live ESPN defense/teammate injuries + OC regimes + QB scramble script + Mean/Median skew). Click any prop chip to price a custom line above.</div>
      </div>
    </div>
    <div class="scroll"><table>
      <thead><tr><th>Player / Matchup</th><th>Projected Props (Mean / Median &amp; Ref Line %)</th><th>Live Injury &amp; Regime Modifiers</th></tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table></div>`;
}

// =========================================================================
// DIRECT API TRADE DESK (ANY POLYMARKET US MARKET + LIVE BOOK + 70% REBATE)
// =========================================================================
let TRD_BOOK = null;
let TRD_SIDE = 'YES';
let TRD_SEARCH_RESULTS = [];

// =========================================================================
// RESET QUEUE & LOW-ASK WATCH STRIP (READ-ONLY MONITOR + 1-CLICK PREFILL)
// =========================================================================
const RW_STORAGE_KEY = 'pm_reset_watch_v1';
const RW_DEFAULT_ITEMS = [
  { slug: 'aec-nfl-chi-buf-2026-12-19', label: 'Bears ML (Sat Dec 19)', askTarget: 0.4100, bidTarget: 0.4100, builtin: true },
  { slug: 'tec-nfl-champ-2027-02-14-w-chibea', label: 'Bears Super Bowl 2027', askTarget: 0.0900, bidTarget: 0.0900, builtin: true },
  { slug: 'tec-nfl-nfcchamp-2027-01-31-w-chi', label: 'Bears NFC Champ 2027', askTarget: 0.1700, bidTarget: 0.1700, builtin: true },
];
let RW_STATE = null;
let RW_SNAPSHOT = null;
let RW_POLL_TIMER = null;
let RW_CLOCK_TIMER = null;
let RW_LAST_CHIME_KEY = '';

function _rwLoadState() {
  if (RW_STATE) return RW_STATE;
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(RW_STORAGE_KEY) || 'null'); } catch (_) {}
  const items = Array.isArray(saved?.items) && saved.items.length
    ? saved.items.map(it => ({
        slug: String(it.slug || '').trim(),
        label: String(it.label || it.slug || ''),
        askTarget: Number(it.askTarget),
        bidTarget: Number(it.bidTarget),
        builtin: Boolean(it.builtin),
      })).filter(it => it.slug.length >= 4)
    : RW_DEFAULT_ITEMS.map(x => ({ ...x }));
  RW_STATE = {
    items: items.length ? items : RW_DEFAULT_ITEMS.map(x => ({ ...x })),
    pollSec: (saved && typeof saved.pollSec === 'number') ? saved.pollSec : 15,
    sound: Boolean(saved?.sound),
  };
  return RW_STATE;
}
function _rwSaveState() {
  if (!RW_STATE) return;
  try { localStorage.setItem(RW_STORAGE_KEY, JSON.stringify(RW_STATE)); } catch (_) {}
}
function stopResetWatchTimers() {
  if (RW_POLL_TIMER) { clearInterval(RW_POLL_TIMER); RW_POLL_TIMER = null; }
  if (RW_CLOCK_TIMER) { clearInterval(RW_CLOCK_TIMER); RW_CLOCK_TIMER = null; }
}
function _rwScheduleTimers() {
  stopResetWatchTimers();
  if (CUR_TAB !== 'trade' || window.__STATIC_OVERVIEW__) return;
  const st = _rwLoadState();
  if (st.pollSec > 0) {
    RW_POLL_TIMER = setInterval(() => {
      if (CUR_TAB === 'trade' && !document.hidden) loadResetWatch(false);
    }, st.pollSec * 1000);
  }
  RW_CLOCK_TIMER = setInterval(_rwRenderClock, 1000);
}
function onResetWatchPollChange() {
  const st = _rwLoadState();
  st.pollSec = Number(document.getElementById('rw-poll-sec')?.value || 0);
  _rwSaveState();
  _rwScheduleTimers();
}
function onResetWatchSoundChange() {
  const st = _rwLoadState();
  st.sound = Boolean(document.getElementById('rw-sound')?.checked);
  _rwSaveState();
  if (st.sound) _rwPlayChime();
}
function _rwPlayChime() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(1174.66, ctx.currentTime + 0.14);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.28);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.29);
  } catch (_) {}
}
function _rwFmtDur(totalSec) {
  const s = Math.max(0, Math.floor(Number(totalSec || 0)));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  const pad = n => String(n).padStart(2, '0');
  if (d > 0) return `${d}d ${pad(h)}h ${pad(m)}m`;
  return `${pad(h)}:${pad(m)}:${pad(rem)}`;
}
function _rwRenderClock() {
  const el = document.getElementById('rw-clock-pill');
  const rw = RW_SNAPSHOT?.reset_window;
  if (!el || !rw) return;
  const nowMs = Date.now();
  const reopenMs = Date.parse(rw.next_reopen_utc || '');
  const startMs = Date.parse(rw.next_reset_start_utc || '');
  if (rw.phase === 'maintenance') {
    const secLeft = Number.isFinite(reopenMs) ? Math.max(0, (reopenMs - nowMs) / 1000) : rw.seconds_to_reopen;
    el.className = 'pill warn';
    el.textContent = `MAINTENANCE ACTIVE (GTCs Cleared) • Reopens in ${_rwFmtDur(secLeft)}`;
  } else if (rw.phase === 'fresh_reopen') {
    el.className = 'pill live';
    el.textContent = 'FRESH 8:00 AM ET REOPEN • #1 FIFO Window Live';
  } else {
    const secLeft = Number.isFinite(reopenMs) ? Math.max(0, (reopenMs - nowMs) / 1000) : rw.seconds_to_reopen;
    const cancelLeft = Number.isFinite(startMs) ? Math.max(0, (startMs - nowMs) / 1000) : rw.seconds_to_reset_start;
    el.className = (cancelLeft <= 3600) ? 'pill warn' : 'pill';
    el.textContent = `Thu 8:00 AM ET Reopen: ${_rwFmtDur(secLeft)} (${rw.next_reopen_et || ''})`;
  }
}
async function loadResetWatch(force) {
  if (window.__STATIC_OVERVIEW__) return;
  const st = _rwLoadState();
  const pollEl = document.getElementById('rw-poll-sec');
  const sndEl = document.getElementById('rw-sound');
  if (pollEl) pollEl.value = String(st.pollSec);
  if (sndEl) sndEl.checked = Boolean(st.sound);
  const slugs = st.items.map(i => i.slug).join(',');
  try {
    const r = await fetch(`/api/market/reset_watch?slugs=${encodeURIComponent(slugs)}${force ? '&_=' + Date.now() : ''}`);
    const d = await r.json();
    if (!r.ok || !d.ok) return;
    RW_SNAPSHOT = d;
    _rwRenderClock();
    renderResetWatch();
  } catch (err) {
    const box = document.getElementById('rw-cards');
    if (box && !RW_SNAPSHOT) box.innerHTML = `<div class="neg">${escHtml(String(err))}</div>`;
  }
}
function setResetWatchTarget(slug, field, rawVal) {
  const st = _rwLoadState();
  const item = st.items.find(x => x.slug === slug);
  const num = Number(rawVal);
  if (!item || !Number.isFinite(num) || num <= 0 || num >= 1) return;
  item[field] = Number(num.toFixed(4));
  _rwSaveState();
  renderResetWatch();
}
function addCurrentMarketToResetWatch() {
  if (!TRD_BOOK?.market_slug) {
    alert('Load a market into the order book below first, then click + Watch Loaded.');
    return;
  }
  const st = _rwLoadState();
  const slug = TRD_BOOK.market_slug;
  if (st.items.some(x => x.slug === slug)) {
    loadResetWatch(true);
    return;
  }
  if (st.items.length >= 8) {
    alert('Watch strip holds up to 8 markets. Remove one before adding another.');
    return;
  }
  const bid = Number(TRD_BOOK.yes_bid ?? TRD_BOOK.yes_ask ?? 0.5);
  const ask = Number(TRD_BOOK.yes_ask ?? bid);
  st.items.push({
    slug,
    label: String(TRD_BOOK.title || TRD_BOOK.question || slug).slice(0, 36),
    askTarget: Number(Math.max(0.01, Math.min(0.99, bid)).toFixed(4)),
    bidTarget: Number(Math.max(0.01, Math.min(0.99, bid)).toFixed(4)),
    builtin: false,
  });
  _rwSaveState();
  loadResetWatch(true);
}
function removeResetWatchSlug(slug) {
  const st = _rwLoadState();
  st.items = st.items.filter(x => x.slug !== slug);
  if (!st.items.length) st.items = RW_DEFAULT_ITEMS.map(x => ({ ...x }));
  _rwSaveState();
  loadResetWatch(true);
}
async function prefillResetWatchOrder(slug, style, targetPrice) {
  await loadTradeBook(slug, 'YES');
  const stSel = document.getElementById('trd-style');
  if (stSel) stSel.value = (style === 'ioc') ? 'ioc' : 'maker';
  const tk = Number(TRD_BOOK?.tick || 0.01);
  const dec = _tickDecimals(tk);
  const pxNum = Number(targetPrice);
  const pxInp = document.getElementById('trd-px');
  if (pxInp && Number.isFinite(pxNum) && pxNum > 0 && pxNum < 1) {
    const snapped = Math.min(0.99, Math.max(0.01, Math.round(pxNum / tk) * tk));
    pxInp.value = snapped.toFixed(dec);
  } else {
    snapTradePrice(style === 'ioc' ? 'ask' : 'bid');
  }
  recalcTradeTicket();
  const prevBtn = document.getElementById('btn-trd-preview');
  if (prevBtn) {
    prevBtn.classList.add('rw-flash');
    prevBtn.scrollIntoView({ behavior: 'smooth', block: 'center' });
    setTimeout(() => prevBtn.classList.remove('rw-flash'), 1600);
  }
}
function renderResetWatch() {
  const box = document.getElementById('rw-cards');
  const subEl = document.getElementById('rw-sub');
  const alertPill = document.getElementById('rw-alert-pill');
  if (!box) return;
  const st = _rwLoadState();
  const snap = RW_SNAPSHOT;
  if (!snap || !Array.isArray(snap.markets)) {
    box.innerHTML = '<div class="sub">Loading live watched books...</div>';
    return;
  }
  if (subEl) {
    subEl.innerHTML = `Checked <b>${escHtml(snap.checked_utc || '')}</b> &bull; <code>bestBid/bestAsk &amp; book bids/offers</code> &bull; Every <b>Thu 6:00&ndash;8:00 AM ET</b> GTC orders clear. Buttons only <b>prefill</b> your Order Ticket below (never auto-submit).`;
  }

  const bySlug = {};
  snap.markets.forEach(m => { bySlug[m.slug] = m; });

  const triggeredKeys = [];
  box.innerHTML = st.items.map(cfg => {
    const m = bySlug[cfg.slug];
    if (!m || !m.ok) {
      return `<div class="rw-card">
        <div class="bar-row"><b>${escHtml(cfg.label)}</b>${cfg.builtin ? '' : `<button class="qbtn" onclick="removeResetWatchSlug('${escHtml(cfg.slug)}')">&#10005;</button>`}</div>
        <div class="neg" style="font-size:11.5px;">${escHtml(m?.error || 'Book unavailable')}</div>
      </div>`;
    }
    const tk = Number(m.tick || 0.01);
    const dec = _tickDecimals(tk);
    const bid = m.best_bid;
    const ask = m.best_ask;
    const askTgt = Number.isFinite(cfg.askTarget) ? cfg.askTarget : (bid ?? ask ?? 0.5);
    const bidTgt = Number.isFinite(cfg.bidTarget) ? cfg.bidTarget : (m.gap_tick_bid ?? bid ?? 0.5);
    const lowAskHit = (ask != null && ask <= askTgt + 1e-9);
    const emptyQ = Boolean(m.empty_bid_queue);
    const gapOpen = (m.gap_tick_bid != null);

    let cardCls = 'rw-card';
    const hasDepth = (m.best_bid_qty != null);
    let badgeHtml = hasDepth
      ? `<span class="badge b-mod">Queue: ${Math.round(Number(m.best_bid_qty || 0)).toLocaleString()} sh</span>`
      : `<span class="badge b-mod">Depth pending&hellip;</span>`;
    if (lowAskHit) {
      cardCls += ' rw-hit';
      badgeHtml = `<span class="badge b-gold">LOW ASK HIT (&le; $${askTgt.toFixed(dec)})</span>`;
      triggeredKeys.push(`ask:${cfg.slug}:${ask}`);
    } else if (emptyQ) {
      cardCls += ' rw-empty';
      badgeHtml = `<span class="badge b-sharp">#1 FIFO EMPTY QUEUE</span>`;
      triggeredKeys.push(`empty:${cfg.slug}`);
    } else if (gapOpen) {
      cardCls += ' rw-gap';
      badgeHtml = `<span class="badge b-gold">GAP OPEN ($${Number(m.gap_tick_bid).toFixed(dec)} #1 Bid)</span>`;
    }

    const imb = (m.bid_imbalance_pct != null) ? Number(m.bid_imbalance_pct) : 50;
    const makerPx = gapOpen ? Number(m.gap_tick_bid) : bidTgt;
    const makerLbl = emptyQ
      ? `Bid #1 $${makerPx.toFixed(dec)} (0%)`
      : (gapOpen ? `Jump Bid $${makerPx.toFixed(dec)} (0%)` : `Maker Bid $${makerPx.toFixed(dec)}`);
    const askPx = (ask != null) ? Number(ask) : askTgt;
    const askLbl = lowAskHit ? `Snipe Ask $${askPx.toFixed(dec)}!` : `Take Ask $${askPx.toFixed(dec)}`;
    const bidDepthTxt = hasDepth
      ? `<b>${Math.round(Number(m.best_bid_qty)).toLocaleString()}</b> sh ($${Math.round(Number(m.best_bid_usd || 0)).toLocaleString()})`
      : `<span class="sub">Depth refreshing&hellip;</span>`;
    const askDepthTxt = (m.best_ask_qty != null)
      ? `<b>${Math.round(Number(m.best_ask_qty)).toLocaleString()}</b> sh ($${Math.round(Number(m.best_ask_usd || 0)).toLocaleString()})`
      : `<span class="sub">Depth refreshing&hellip;</span>`;

    return `<div class="${cardCls}">
      <div class="bar-row" style="align-items:flex-start;gap:6px;">
        <div>
          <div style="font-weight:800;font-size:13px;line-height:1.25;">${escHtml(cfg.label)}</div>
          <div class="sub" style="font-size:10.5px;"><code>${escHtml(m.slug)}</code> &bull; Tick $${tk.toFixed(dec)}</div>
        </div>
        <div style="display:flex;align-items:center;gap:4px;">
          ${badgeHtml}
          ${cfg.builtin ? '' : `<button class="qbtn" style="padding:2px 6px;" onclick="removeResetWatchSlug('${escHtml(cfg.slug)}')" title="Remove from watch strip">&#10005;</button>`}
        </div>
      </div>

      <div class="rw-nums">
        <div>
          <div class="sub" style="font-size:10.5px;">Best Bid (Queue Ahead)</div>
          <div class="pos" style="font-weight:800;font-size:14px;">${bid != null ? '$' + Number(bid).toFixed(dec) : '—'} <span class="sub" style="font-size:11px;">(${_fmtCentsExact(bid, tk)})</span></div>
          <div class="sub" style="font-size:11px;">${bidDepthTxt}</div>
        </div>
        <div style="text-align:right;">
          <div class="sub" style="font-size:10.5px;">Best Ask (Depth Left)</div>
          <div class="neg" style="font-weight:800;font-size:14px;">${ask != null ? '$' + Number(ask).toFixed(dec) : '—'} <span class="sub" style="font-size:11px;">(${_fmtCentsExact(ask, tk)})</span></div>
          <div class="sub" style="font-size:11px;">${askDepthTxt}</div>
        </div>
      </div>

      <div style="display:grid;gap:3px;">
        <div class="bar-row" style="font-size:10.5px;">
          <span class="pos">Bid Pressure ${imb.toFixed(0)}%</span>
          <span class="sub">${m.spread_cents != null ? Number(m.spread_cents).toFixed(tk < 0.01 ? 2 : 1) + 'c spread' : ''}</span>
          <span class="neg">Ask ${(100 - imb).toFixed(0)}%</span>
        </div>
        <div class="rw-bar"><span style="width:${Math.max(4, Math.min(96, imb))}%;"></span></div>
      </div>

      <div class="rw-tgt-row">
        <label>Alert Ask &le; ($)
          <input type="number" step="${tk}" min="0.01" max="0.99" value="${askTgt.toFixed(dec)}" onchange="setResetWatchTarget('${escHtml(cfg.slug)}','askTarget',this.value)"/>
        </label>
        <label>Reset Maker Bid ($)
          <input type="number" step="${tk}" min="0.01" max="0.99" value="${bidTgt.toFixed(dec)}" onchange="setResetWatchTarget('${escHtml(cfg.slug)}','bidTarget',this.value)"/>
        </label>
      </div>

      <div class="rw-btns">
        <button class="qbtn ${emptyQ || gapOpen ? 'active' : ''}" style="padding:6px 8px;font-size:11.5px;font-weight:700;" onclick="prefillResetWatchOrder('${escHtml(cfg.slug)}','maker',${makerPx})">${makerLbl}</button>
        <button class="${lowAskHit ? 'btn-primary' : 'qbtn'}" style="padding:6px 8px;font-size:11.5px;font-weight:700;" onclick="prefillResetWatchOrder('${escHtml(cfg.slug)}','ioc',${askPx})">${askLbl}</button>
      </div>
    </div>`;
  }).join('');

  if (alertPill) {
    if (triggeredKeys.length) {
      alertPill.classList.remove('hidden');
      alertPill.className = 'pill live';
      alertPill.textContent = `${triggeredKeys.length} Target Ready`;
      const sig = triggeredKeys.join('|');
      if (st.sound && sig !== RW_LAST_CHIME_KEY) {
        RW_LAST_CHIME_KEY = sig;
        _rwPlayChime();
      }
    } else {
      alertPill.classList.add('hidden');
      RW_LAST_CHIME_KEY = '';
    }
  }
}

function _tickDecimals(tick) {
  const s = String(Number(tick || 0.01));
  const dot = s.indexOf('.');
  return dot >= 0 ? Math.max(2, Math.min(4, s.length - dot - 1)) : 2;
}
function _fmtCentsExact(p, tick) {
  if (p == null || Number.isNaN(Number(p))) return '—';
  const dec = Math.max(1, _tickDecimals(tick) - 2);
  return (Number(p) * 100).toFixed(dec) + '¢';
}
function _syncTradeBpPill() {
  const el = document.getElementById('trd-bp-pill');
  if (!el) return;
  if (DATA?.account?.connected && DATA.account.buying_power != null) {
    el.textContent = `Avail: $${Number(DATA.account.buying_power).toFixed(2)}`;
    el.className = 'pill live';
  } else {
    el.textContent = 'Read-Only Preview';
    el.className = 'pill warn';
  }
}
function initTradeTab() {
  _syncTradeBpPill();
  loadResetWatch(false);
  _rwScheduleTimers();
  recalcTradeTicket();
}

async function searchTradeMarkets() {
  if (window.__STATIC_OVERVIEW__) return;
  const q = (document.getElementById('trd-q')?.value || '').trim();
  const sp = document.getElementById('trd-sport')?.value || 'ALL';
  const box = document.getElementById('trd-search-res');
  if (!box) return;
  if (q.length < 2) {
    box.innerHTML = '<div class="sub">Type at least 2 characters (e.g. Bears, Bills, Super Bowl, or paste a market slug).</div>';
    return;
  }
  box.innerHTML = '<div class="sub">Searching live Polymarket US markets...</div>';
  try {
    const r = await fetch(`/api/market/search?q=${encodeURIComponent(q)}&sport=${encodeURIComponent(sp)}`);
    const d = await r.json();
    if (!r.ok || !d.ok) {
      box.innerHTML = `<div class="neg">${escHtml(d.error || 'Search failed')}</div>`;
      return;
    }
    TRD_SEARCH_RESULTS = d.results || [];
    if (!TRD_SEARCH_RESULTS.length) {
      box.innerHTML = '<div class="sub">No open Polymarket US markets matched.</div>';
      return;
    }
    box.innerHTML = TRD_SEARCH_RESULTS.map(m => {
      const tk = Number(m.tick || 0.01);
      const yb = _fmtCentsExact(m.yes_bid, tk);
      const ya = _fmtCentsExact(m.yes_ask, tk);
      const na = _fmtCentsExact(m.no_ask, tk);
      const outLbl = m.outcome && m.outcome !== m.question ? `<span class="badge b-a">${escHtml(m.outcome)}</span> ` : '';
      return `<div style="background:var(--card);border:1px solid var(--border-soft);border-radius:9px;padding:8px 10px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <div style="min-width:0;flex:1;">
          <div style="font-weight:700;font-size:13px;color:#fff;">${outLbl}${escHtml(m.question)}</div>
          <div class="sub" style="font-size:11px;">${escHtml(m.matchup || '')} &bull; <code>${escHtml(m.market_slug)}</code> &bull; Tick ${(tk*100).toFixed(tk<0.01?2:0)}c</div>
        </div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="sub" style="font-variant-numeric:tabular-nums;">YES <b>${yb}/${ya}</b> &bull; NO <b>${na}</b></span>
          <button class="qbtn active" onclick="loadTradeBook('${escHtml(m.market_slug)}','YES')">YES Book &rarr;</button>
          <button class="qbtn" onclick="loadTradeBook('${escHtml(m.market_slug)}','NO')">NO Book &rarr;</button>
        </div>
      </div>`;
    }).join('');
  } catch (err) {
    box.innerHTML = `<div class="neg">${escHtml(String(err))}</div>`;
  }
}

let TRD_REQ = 0;  // only the latest book request may fill the ticket
async function loadTradeBook(slug, side) {
  if (window.__STATIC_OVERVIEW__ || !slug) return;
  const req = ++TRD_REQ;
  TRD_BOOK = null;  // Invalidate the old quote before changing side or market.
  recalcTradeTicket();
  TRD_SIDE = (side === 'NO') ? 'NO' : 'YES';
  const titleEl = document.getElementById('trd-book-title');
  const subEl = document.getElementById('trd-book-sub');
  const gridEl = document.getElementById('trd-book-grid');
  if (titleEl) titleEl.textContent = `Loading live order book for ${slug}...`;
  if (gridEl) gridEl.innerHTML = '<div class="sub">Fetching live Polymarket US order book...</div>';
  try {
    const r = await fetch(`/api/market/book?slug=${encodeURIComponent(slug)}`);
    const d = await r.json();
    if (req !== TRD_REQ) return;
    if (!r.ok || !d.ok) {
      if (titleEl) titleEl.textContent = 'Order Book Error';
      if (gridEl) gridEl.innerHTML = `<div class="neg">${escHtml(d.error || 'Could not load live book')}</div>`;
      return;
    }
    TRD_BOOK = d;
    document.getElementById('btn-trd-refresh')?.classList.remove('hidden');
    _syncTradeSideButtons();
    renderTradeBook();
    // Auto-fill best price for the currently selected execution style
    const style = document.getElementById('trd-style')?.value || 'maker';
    snapTradePrice(style === 'ioc' ? 'ask' : 'bid');
    recalcTradeTicket();
  } catch (err) {
    if (req !== TRD_REQ) return;
    if (gridEl) gridEl.innerHTML = `<div class="neg">${escHtml(String(err))}</div>`;
  }
}

function refreshTradeBook() {
  if (TRD_BOOK?.market_slug) loadTradeBook(TRD_BOOK.market_slug, TRD_SIDE);
}

function _syncTradeSideButtons() {
  document.getElementById('trd-side-yes')?.classList.toggle('active', TRD_SIDE === 'YES');
  document.getElementById('trd-side-no')?.classList.toggle('active', TRD_SIDE === 'NO');
}

function setTradeSide(side) {
  TRD_SIDE = (side === 'NO') ? 'NO' : 'YES';
  _syncTradeSideButtons();
  if (TRD_BOOK) {
    renderTradeBook();
    const style = document.getElementById('trd-style')?.value || 'maker';
    snapTradePrice(style === 'ioc' ? 'ask' : 'bid');
    recalcTradeTicket();
  }
}

function onTradeStyleChange() {
  const style = document.getElementById('trd-style')?.value || 'maker';
  if (TRD_BOOK) {
    if (style === 'ioc') snapTradePrice('ask');
    else if (style === 'maker') snapTradePrice('bid');
  }
  recalcTradeTicket();
}

function renderTradeBook() {
  const b = TRD_BOOK;
  if (!b) return;
  const tk = Number(b.tick || 0.01);
  const dec = _tickDecimals(tk);
  const isYes = TRD_SIDE === 'YES';
  const bids = isYes ? (b.yes_bids || []) : (b.no_bids || []);
  const asks = isYes ? (b.yes_asks || []) : (b.no_asks || []);
  const bestBid = isYes ? b.yes_bid : b.no_bid;
  const bestAsk = isYes ? b.yes_ask : b.no_ask;

  const titleEl = document.getElementById('trd-book-title');
  const subEl = document.getElementById('trd-book-sub');
  const metaEl = document.getElementById('trd-book-meta');
  const gridEl = document.getElementById('trd-book-grid');
  if (titleEl) titleEl.textContent = `${b.question || b.title} (${TRD_SIDE} Book)`;
  if (subEl) subEl.textContent = `Checked ${b.checked_utc} • ${b.price_source || 'bestBid/bestAsk'} • Click any price level to populate your ticket`;
  if (metaEl) {
    const sprTxt = b.spread_cents != null ? `${Number(b.spread_cents).toFixed(tk < 0.01 ? 2 : 1)}c spread` : '—';
    const volTxt = b.shares_traded != null ? `${Math.round(Number(b.shares_traded)).toLocaleString()} sh traded` : '';
    const oiTxt = b.open_interest != null ? `OI ${Math.round(Number(b.open_interest)).toLocaleString()} sh` : '';
    metaEl.innerHTML = [
      `<span class="pill live">Best Bid: <b>${_fmtCentsExact(bestBid, tk)}</b></span>`,
      `<span class="pill">Best Ask: <b>${_fmtCentsExact(bestAsk, tk)}</b></span>`,
      `<span class="pill">${sprTxt}</span>`,
      `<span class="pill">Tick: $${tk.toFixed(dec)}</span>`,
      volTxt ? `<span class="pill">${volTxt}</span>` : '',
      oiTxt ? `<span class="pill">${oiTxt}</span>` : '',
    ].filter(Boolean).join('');
  }

  const _lvlRows = (lvls, kind) => {
    if (!lvls.length) return `<tr><td colspan="4" class="sub" style="text-align:center;padding:10px;">No resting ${kind}s</td></tr>`;
    return lvls.map((l, i) => `<tr style="cursor:pointer;" onclick="pickTradeBookLevel(${l.price}, '${kind}')" title="Click to set ${kind === 'bid' ? 'Maker' : 'IOC'} limit price to $${l.price.toFixed(dec)}">
      <td class="${kind === 'bid' ? 'pos' : 'neg'}"><b>$${l.price.toFixed(dec)}</b> <span class="sub">(${(l.price*100).toFixed(Math.max(1,dec-2))}c)</span></td>
      <td class="num">${Number(l.contracts).toLocaleString(undefined,{maximumFractionDigits:0})}</td>
      <td class="num"><b>$${Number(l.usd).toLocaleString(undefined,{maximumFractionDigits:0})}</b></td>
      <td class="num sub">$${Number(l.cum_usd).toLocaleString(undefined,{maximumFractionDigits:0})}</td>
    </tr>`).join('');
  };
  if (gridEl) {
    gridEl.innerHTML = `
      <div>
        <div class="sub" style="font-weight:700;margin-bottom:4px;color:var(--green);">${TRD_SIDE} Bids (Maker Queue Ahead — Click to Bid)</div>
        <table><thead><tr><th>Price</th><th class="num">Qty</th><th class="num">Size $</th><th class="num">Cum $</th></tr></thead><tbody>${_lvlRows(bids, 'bid')}</tbody></table>
      </div>
      <div>
        <div class="sub" style="font-weight:700;margin-bottom:4px;color:var(--red);">${TRD_SIDE} Asks (Fill Now Depth — Click to Take)</div>
        <table><thead><tr><th>Price</th><th class="num">Qty</th><th class="num">Size $</th><th class="num">Cum $</th></tr></thead><tbody>${_lvlRows(asks, 'ask')}</tbody></table>
      </div>`;
  }

  const slugEl = document.getElementById('trd-ticket-slug');
  const tkEl = document.getElementById('trd-tick-pill');
  const pxInp = document.getElementById('trd-px');
  if (slugEl) slugEl.textContent = `${b.market_slug} • ${b.status === 'MARKET_STATUS_OPEN' ? 'OPEN' : b.status}`;
  if (tkEl) tkEl.textContent = `Tick: $${tk.toFixed(dec)}`;
  if (pxInp) pxInp.step = String(tk);
}

function pickTradeBookLevel(px, kind) {
  if (!TRD_BOOK) return;
  const dec = _tickDecimals(TRD_BOOK.tick);
  const pxInp = document.getElementById('trd-px');
  if (pxInp) pxInp.value = Number(px).toFixed(dec);
  const stSel = document.getElementById('trd-style');
  if (stSel && stSel.value !== 'split') {
    stSel.value = (kind === 'ask') ? 'ioc' : 'maker';
  }
  recalcTradeTicket();
}

function snapTradePrice(which) {
  if (!TRD_BOOK) return;
  const tk = Number(TRD_BOOK.tick || 0.01);
  const dec = _tickDecimals(tk);
  const isYes = TRD_SIDE === 'YES';
  const bid = isYes ? TRD_BOOK.yes_bid : TRD_BOOK.no_bid;
  const ask = isYes ? TRD_BOOK.yes_ask : TRD_BOOK.no_ask;
  let px = bid ?? ask ?? 0.5;
  if (which === 'ask' && ask != null) px = ask;
  else if (which === 'bid' && bid != null) px = bid;
  else if (which === 'jump' && bid != null) {
    const jumped = Math.round((bid + tk) / tk) * tk;
    px = (ask != null && jumped >= ask - 1e-9) ? bid : jumped;
  }
  px = Math.min(0.99, Math.max(0.01, px));
  const pxInp = document.getElementById('trd-px');
  if (pxInp) pxInp.value = px.toFixed(dec);
  recalcTradeTicket();
}

function _tradeQtyForBudget(usdBudget, px, style) {
  if (!Number.isFinite(usdBudget) || usdBudget <= 0 || !Number.isFinite(px) || px <= 0) return 0;
  const budgetCents = Math.floor(usdBudget * 100 + 1e-6);
  const feeRate = (style === 'ioc') ? (0.0695 * px * (1 - px)) : 0;
  let qty = Math.max(0, Math.floor(usdBudget / (px + feeRate)));
  const _totalCents = (q) => {
    const pCents = Math.ceil(q * px * 100 - 1e-9);
    const fCents = (style === 'ioc') ? Math.ceil(0.0695 * q * px * (1 - px) * 100 - 1e-9) : 0;
    return pCents + fCents;
  };
  while (qty > 0 && _totalCents(qty) > budgetCents) qty -= 1;
  while (_totalCents(qty + 1) <= budgetCents) qty += 1;
  return qty;
}

function setTradeUsd(val) {
  const inp = document.getElementById('trd-usd');
  if (!inp) return;
  if (val === 'max') {
    const bp = (DATA?.account?.connected && DATA.account.buying_power != null) ? Number(DATA.account.buying_power) : 500;
    const maxAvail = Math.max(1, Math.floor(bp * 100) / 100);
    inp.value = maxAvail.toFixed(2);
  } else {
    inp.value = String(val);
  }
  recalcTradeTicket();
}

function recalcTradeTicket() {
  _syncTradeBpPill();
  const b = TRD_BOOK;
  const btn = document.getElementById('btn-trd-preview');
  const box = document.getElementById('trd-fee-box');
  const qtyEl = document.getElementById('trd-qty-lbl');
  const yesSentEl = document.getElementById('trd-yes-sent');
  if (!b) {
    if (btn) btn.disabled = true;
    return;
  }
  const tk = Number(b.tick || 0.01);
  const dec = _tickDecimals(tk);
  const style = document.getElementById('trd-style')?.value || 'maker';
  const px = parseFloat(document.getElementById('trd-px')?.value || '0');
  const usd = parseFloat(document.getElementById('trd-usd')?.value || '0');
  const isYes = TRD_SIDE === 'YES';
  const bid = isYes ? b.yes_bid : b.no_bid;
  const ask = isYes ? b.yes_ask : b.no_ask;

  if (!Number.isFinite(px) || px < 0.01 || px > 0.99 || !Number.isFinite(usd) || usd < 1) {
    if (qtyEl) qtyEl.textContent = '0 contracts';
    if (box) box.innerHTML = '<div class="warn">Enter a limit price between $0.01 and $0.99 and stake >= $1.</div>';
    if (btn) btn.disabled = true;
    return;
  }

  const ticksRatio = Math.round(px / tk);
  const offTick = Math.abs(px - ticksRatio * tk) > 1e-6;
  const yesValSent = isYes ? px : (1 - px);
  if (yesSentEl) yesSentEl.textContent = `YES price.value sent: $${yesValSent.toFixed(dec)}`;

  // Factor upfront gross fee into contract sizing so total upfront cost ALWAYS stays <= entered Dollar Stake / Max Avail
  const qty = _tradeQtyForBudget(usd, px, style === 'split' ? 'maker' : style);
  const payout = qty;

  const appT1Fee = 0.11 * qty * px * (1 - px);
  const apiGrossFee = Math.ceil(0.0695 * qty * px * (1 - px) * 100 - 1e-9) / 100;
  const apiRebate = 0.70 * apiGrossFee;
  const apiNetFee = apiGrossFee - apiRebate;

  let upfrontNeeded = 0;
  let html = '';
  if (offTick && style !== 'split') {
    html += `<div class="neg"><b>Off-tick price:</b> Must be a multiple of $${tk.toFixed(dec)} (e.g. $${(ticksRatio*tk).toFixed(dec)}).</div>`;
  }
  if (style === 'maker') {
    const cost = Math.ceil(qty * px * 100 - 1e-9) / 100;
    upfrontNeeded = cost;
    const profit = Math.max(0, payout - cost);
    if (qtyEl) qtyEl.textContent = `${qty.toLocaleString()} contracts → pays $${payout.toLocaleString()} (+$${profit.toFixed(2)} profit)`;
    html += `
      <div class="bar-row"><span>Order Type</span><b class="pos">Post-Only GTC Maker ($0 Fee)</b></div>
      <div class="bar-row"><span>Max Cost (Locked)</span><b>$${cost.toFixed(2)}</b></div>
      <div class="bar-row"><span>Exchange Fee</span><b class="pos">$0.00</b></div>
      <div class="bar-row"><span>Saved vs App Taker (Tier 1)</span><b class="pos">+$${appT1Fee.toFixed(2)}</b></div>
      ${ask != null && px >= ask - 1e-9 ? `<div class="warn" style="font-size:11px;">Warning: $${px.toFixed(dec)} is at/above Best Ask ($${ask.toFixed(dec)}) — Post-Only will reject instead of crossing. Click <b>Bid</b> or switch to <b>Fill Now (IOC)</b>.</div>` : ''}`;
  } else if (style === 'ioc') {
    const cost = Math.ceil(qty * px * 100 - 1e-9) / 100;
    upfrontNeeded = cost + apiGrossFee;
    const profit = Math.max(0, payout - (cost + apiNetFee));
    const effPx = qty > 0 ? (px + apiNetFee / qty) : px;
    const saved = Math.max(0, appT1Fee - apiNetFee);
    if (qtyEl) qtyEl.textContent = `${qty.toLocaleString()} contracts → pays $${payout.toLocaleString()} (+$${profit.toFixed(2)} net profit)`;
    html += `
      <div class="bar-row"><span>Order Type</span><b class="blue">IOC Limit (Cap $${px.toFixed(dec)}, Zero Slippage)</b></div>
      <div class="bar-row"><span>Upfront Max Cost + Gross Fee</span><b>$${upfrontNeeded.toFixed(2)}</b> <span class="sub">($${cost.toFixed(2)} + $${apiGrossFee.toFixed(2)} fee)</span></div>
      <div class="bar-row"><span>70% Daily API Rebate (thru Dec 31)</span><b class="pos">&minus;$${apiRebate.toFixed(2)}</b></div>
      <div class="bar-row"><span>Net API Cost / Effective Price</span><b>$${(cost + apiNetFee).toFixed(2)} (${(effPx*100).toFixed(2)}c)</b></div>
      <div class="bar-row"><span>Saved vs App Tier 1 (&Theta;=0.11)</span><b class="pos">+$${saved.toFixed(2)}</b></div>`;
  } else {
    const askP = ask ?? px, bidP = bid ?? px;
    const halfUsd = usd * 0.5;
    const qIoc = _tradeQtyForBudget(halfUsd, askP, 'ioc');
    const qMkr = _tradeQtyForBudget(halfUsd, bidP, 'maker');
    const gFee = Math.ceil(0.0695 * qIoc * askP * (1 - askP) * 100 - 1e-9) / 100;
    const nFee = gFee * 0.30;
    const appEq = 0.11 * (qIoc + qMkr) * askP * (1 - askP);
    const splitCost = Math.ceil((qIoc * askP + qMkr * bidP) * 100 - 1e-9) / 100 + gFee;
    upfrontNeeded = splitCost;
    const totQty = qIoc + qMkr;
    const splitProfit = Math.max(0, totQty - (splitCost - gFee + nFee));
    if (qtyEl) qtyEl.textContent = `${totQty.toLocaleString()} contracts → pays $${totQty.toLocaleString()} (+$${splitProfit.toFixed(2)} net profit)`;
    html += `
      <div class="bar-row"><span>Leg 1 (50% Fill Now IOC @ $${askP.toFixed(dec)})</span><b>${qIoc.toLocaleString()} qty</b></div>
      <div class="bar-row"><span>Leg 2 (50% $0 Maker GTC @ $${bidP.toFixed(dec)})</span><b>${qMkr.toLocaleString()} qty</b></div>
      <div class="bar-row"><span>Est. Net API Fee (w/ 70% Rebate)</span><b class="pos">$${nFee.toFixed(2)}</b> <span class="sub">($${gFee.toFixed(2)} gross)</span></div>
      <div class="bar-row"><span>Saved vs App Tier 1 Full Taker</span><b class="pos">+$${Math.max(0, appEq - nFee).toFixed(2)}</b></div>`;
  }
  const acctOk = Boolean(DATA?.account?.connected);
  const availBp = (acctOk && DATA.account.buying_power != null) ? Number(DATA.account.buying_power) : null;
  const exceedsBp = (availBp != null && upfrontNeeded > availBp + 0.005);
  if (exceedsBp) {
    html = `<div class="neg" style="font-weight:700;margin-bottom:6px;">Exceeds available buying power ($${availBp.toFixed(2)} avail vs $${upfrontNeeded.toFixed(2)} required). Lower stake or click Max Avail.</div>` + html;
  }
  if (box) box.innerHTML = html;
  if (btn) {
    btn.disabled = !acctOk || qty < 1 || exceedsBp || (offTick && style !== 'split') || b.status !== 'MARKET_STATUS_OPEN';
    btn.textContent = !acctOk
      ? 'Connect Account Keys on Server to Preview'
      : (exceedsBp ? `Exceeds Available ($${availBp.toFixed(2)})` : (style === 'split' ? 'Preview Split 50/50 API Orders →' : 'Preview API Order →'));
  }
}

async function previewTradeTicket() {
  const b = TRD_BOOK;
  if (!b) return;
  const btn = document.getElementById('btn-trd-preview');
  const style = document.getElementById('trd-style')?.value || 'maker';
  const tk = Number(b.tick || 0.01);
  const dec = _tickDecimals(tk);
  const px = parseFloat(document.getElementById('trd-px')?.value || '0');
  const usd = parseFloat(document.getElementById('trd-usd')?.value || '0');
  const qty = _tradeQtyForBudget(usd, px, style === 'split' ? 'maker' : style);
  const sel = `${b.question || b.title} (${TRD_SIDE})`;

  if (style === 'split') {
    await _postCustomOrdersPreview(
      [{ market_slug: b.market_slug, side: TRD_SIDE, stake_usd: Math.max(2, Math.floor(usd * 100) / 100), selection: sel, sport: '', matchup: b.title || b.market_slug }],
      'split',
      `Split 50/50 API Preview (${TRD_SIDE})`,
      btn
    );
    return;
  }

  const prevTxt = btn ? btn.textContent : '';
  if (btn) { btn.disabled = true; btn.textContent = 'Previewing live via API...'; }
  try {
    const r = await fetch('/api/order/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        market_slug: b.market_slug,
        side: TRD_SIDE,
        price_paid: px.toFixed(dec),
        quantity: qty,
        order_style: style,
        selection: sel,
        sport: '',
        matchup: b.title || b.market_slug,
      }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      alert('API Preview rejected: ' + (data.error || r.statusText));
      return;
    }
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, `API Order Preview (${style === 'maker' ? 'Post-Only Maker $0' : 'IOC Fill Now'})`);
  } catch (err) {
    alert('API Preview failed: ' + err);
  } finally {
    if (btn) btn.textContent = prevTxt;
    recalcTradeTicket();
  }
}

function _matchesSport(p, sp) {
  if (sp === 'ALL') return true;
  if (sp === 'NFL') return p.sport === 'NFL' || p.sport === 'NFL_PROPS';
  return p.sport === sp;
}

function _sportName(sp) {
  return ({ ALL:'All', NFL:'NFL (Games + Props)', NFL_PROPS:'NFL Props', NBA:'NBA', NHL:'NHL', NCAAB:'NCAAB', NCAAF:'College FB' })[sp] || sp;
}

function _getAvailBudget() {
  const sb = parseFloat(document.getElementById('slate-budget')?.value);
  if (!isNaN(sb) && sb > 0) return sb;
  if (DATA?.account?.connected && DATA.account.buying_power != null) return Number(DATA.account.buying_power);
  return Math.max(0, parseFloat(document.getElementById('inp-bal')?.value) || 500);
}

function _getMinBetUsd() {
  const v = parseFloat(document.getElementById('slate-min-bet')?.value);
  return (!isNaN(v) && v >= 5) ? v : 50;
}

function _allKnownPlays() {
  if (CUR_DESK_MODE === 'books') {
    return [...(DATA?.book_edge_plays || []), ...(DATA?.best_value_bets || []), ...(DATA?.model_plays || [])];
  }
  return [...(DATA?.best_value_bets || []), ...(DATA?.model_plays || []), ...(DATA?.book_edge_plays || [])];
}

function _getPlayBySlug(slug) {
  return _allKnownPlays().find(p => p.market_slug === slug) || CUSTOM_PLAYS[slug] || null;
}

function _getSelectedPlays() {
  const bySlug = {};
  _allKnownPlays().forEach(p => { if (!bySlug[p.market_slug]) bySlug[p.market_slug] = p; });
  // A pick added by hand wins over a board play in the same market, which may be on the OTHER side.
  return [...SELECTED_SLUGS].map(s => CUSTOM_PLAYS[s] || bySlug[s]).filter(Boolean);
}

async function triggerBookScan() {
  if (window.__STATIC_OVERVIEW__) return;
  const btn = document.getElementById('btn-scan-books');
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  btn.textContent = 'Scanning Pinnacle...';
  try {
    const r = await fetch('/api/book-edge/scan', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    const d = await r.json();
    if (!r.ok || !d.ok) {
      btn.textContent = d.cooldown_sec ? `Wait ${d.cooldown_sec}s` : 'Scan Err';
      setTimeout(() => { btn.disabled = false; btn.innerHTML = '&#8635; Scan Pinnacle'; }, 2500);
      return;
    }
    if (BOOK_SCAN_POLL_TIMER) clearInterval(BOOK_SCAN_POLL_TIMER);
    BOOK_SCAN_POLL_TIMER = setInterval(async () => {
      try {
        const sr = await fetch('/api/book-edge/status');
        const sd = await sr.json();
        if (!sd.running) {
          clearInterval(BOOK_SCAN_POLL_TIMER);
          BOOK_SCAN_POLL_TIMER = null;
          await refresh();
          btn.disabled = false;
          btn.innerHTML = '&#8635; Scan Pinnacle';
        }
      } catch (e) {
        clearInterval(BOOK_SCAN_POLL_TIMER);
        BOOK_SCAN_POLL_TIMER = null;
        btn.disabled = false;
        btn.innerHTML = '&#8635; Scan Pinnacle';
      }
    }, 2000);
  } catch (err) {
    btn.disabled = false;
    btn.innerHTML = '&#8635; Scan Pinnacle';
  }
}

async function searchLiveMarkets() {
  if (window.__STATIC_OVERVIEW__) return;
  const q = (document.getElementById('mkt-q')?.value || '').trim();
  const resEl = document.getElementById('mkt-q-res');
  if (q.length < 2) { resEl.innerHTML = 'Type at least 2 characters (e.g. Tuten, PPR, HOU).'; return; }
  resEl.innerHTML = 'Searching live Polymarket US markets...';
  try {
    const r = await fetch(`/api/market/search?q=${encodeURIComponent(q)}&sport=${encodeURIComponent(CUR_BV_SPORT === 'NFL_PROPS' ? 'NFL' : CUR_BV_SPORT)}`);
    const d = await r.json();
    if (!r.ok || !d.ok) { resEl.innerHTML = `<span class="neg">${escHtml(d.error || 'Search failed')}</span>`; return; }
    LAST_SEARCH_RESULTS = d.results || [];
    if (!LAST_SEARCH_RESULTS.length) { resEl.innerHTML = 'No open Polymarket US markets matched.'; return; }
    resEl.innerHTML = LAST_SEARCH_RESULTS.map((m, idx) => {
      const tk = Number(m.tick || 0.01);
      const yb = _fmtCentsExact(m.yes_bid, tk);
      const ya = _fmtCentsExact(m.yes_ask, tk);
      const na = _fmtCentsExact(m.no_ask, tk);
      return `<div style="background:var(--surface);border:1px solid var(--border);border-radius:7px;padding:6px 8px;display:grid;gap:4px;">
        <div style="font-weight:700;color:var(--text);">${escHtml(m.question)}</div>
        <div class="bar-row" style="font-size:11px;">
          <span>YES ${yb}/${ya} &bull; NO ${na}</span>
          <div class="qbtns">
            <button class="qbtn" onclick="addCustomMarketToSlip(${idx},'YES')">+ YES</button>
            <button class="qbtn" onclick="addCustomMarketToSlip(${idx},'NO')">+ NO</button>
            <button class="qbtn active" onclick="showTab('trade');loadTradeBook('${escHtml(m.market_slug)}','YES')">Book</button>
          </div>
        </div>
      </div>`;
    }).join('');
  } catch (err) { resEl.innerHTML = `<span class="neg">${escHtml(String(err))}</span>`; }
}

function addCustomMarketToSlip(idx, side) {
  const m = LAST_SEARCH_RESULTS[idx];
  if (!m) return;
  const isYes = side === 'YES';
  const ask = isYes ? Number(m.yes_ask || m.yes_bid || 0.5) : Number(m.no_ask || m.no_bid || 0.5);
  const bid = isYes ? Number(m.yes_bid || Math.max(0.01, ask - 0.02)) : Number(m.no_bid || Math.max(0.01, ask - 0.02));
  const tick = Number(m.tick || 0.01);
  const mkr = bid + tick < ask ? Number((bid + tick).toFixed(4)) : Number(bid.toFixed(4));
  const mid = Number(((bid + ask) / 2).toFixed(4));
  CUSTOM_PLAYS[m.market_slug] = {
    market_slug: m.market_slug,
    event_slug: m.event_slug,
    event_date: m.event_date,
    sport: m.sport,
    matchup: m.matchup,
    side,
    selection: `${m.question} (${side})`,
    price_paid: ask,
    effective_cost: ask,
    maker_bid_price: mkr,
    combined_prob: mid,
    raw_model_prob: mid,
    value_score: 50,
    rec_units: 1.0,
    signal_rank: 1,
    tick,
  };
  SELECTED_SLUGS.add(m.market_slug);
  if (!CUSTOM_STAKES[m.market_slug]) CUSTOM_STAKES[m.market_slug] = _defaultStakeForNewPick();
  renderBetSlip();
}

async function triggerRefreshScan() {
  if (window.__STATIC_OVERVIEW__) return;
  const btn = document.getElementById('btn-refresh-scan');
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  btn.textContent = 'Scanning...';
  try {
    const r = await fetch('/api/refresh-scan', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    const d = await r.json();
    if (!r.ok || !d.ok) {
      btn.textContent = d.cooldown_sec ? `Wait ${d.cooldown_sec}s` : 'Refresh Err';
      setTimeout(() => { btn.disabled = false; btn.innerHTML = '&#8635; Refresh'; }, 2500);
      return;
    }
    if (REFRESH_POLL_TIMER) clearInterval(REFRESH_POLL_TIMER);
    REFRESH_POLL_TIMER = setInterval(async () => {
      try {
        const sr = await fetch('/api/refresh-status');
        const sd = await sr.json();
        if (!sd.running) {
          clearInterval(REFRESH_POLL_TIMER);
          REFRESH_POLL_TIMER = null;
          await refresh();
          btn.disabled = false;
          btn.innerHTML = '&#8635; Refresh';
        }
      } catch (e) {
        clearInterval(REFRESH_POLL_TIMER);
        REFRESH_POLL_TIMER = null;
        btn.disabled = false;
        btn.innerHTML = '&#8635; Refresh';
      }
    }, 3000);
  } catch (err) {
    btn.disabled = false;
    btn.innerHTML = '&#8635; Refresh';
  }
}

function renderAccount(acct) {
  const navBtn = document.getElementById('nt-account');
  const balBtn = document.getElementById('hdr-bal-btn');
  const tradePill = document.getElementById('trade-mode-pill');
  const armed = Boolean(DATA && DATA.trading_armed);
  if (!acct) {
    navBtn.classList.remove('hidden');
    balBtn.classList.add('hidden');
    tradePill.classList.add('hidden');
    return;
  }
  navBtn.classList.remove('hidden');
  balBtn.classList.remove('hidden');
  tradePill.classList.remove('hidden');
  tradePill.textContent = armed ? 'AUTO-TRADING OFF • MANUAL TICKET' : 'AUTO-TRADING OFF • READ-ONLY';
  tradePill.title = armed
    ? 'Automated trading is DISABLED across all daemons, crons & research runners (0 bots). Manual owner browser ticket requires explicit preview & click.'
    : 'Automated trading is DISABLED and browser ticket is in read-only mode.';
  tradePill.className = 'pill ' + (armed ? 'warn' : 'live');

  const bp = Number(acct.buying_power || 0);
  document.getElementById('hdr-bal-val').textContent = '$' + bp.toFixed(2);
  _syncTradeBpPill();
  document.getElementById('acct-pos-cnt').textContent = (acct.positions || []).length;
  const pill = document.getElementById('acct-pill');
  pill.textContent = acct.connected ? 'Synced ' + (acct.checked_utc || '').slice(11,19) + 'Z' : (acct.error || 'Disconnected');
  pill.className = 'pill ' + (acct.connected ? 'live' : 'warn');

  if (!ACCT_BAL_SYNCED && acct.connected && acct.buying_power != null) {
    const bpStr = bp.toFixed(2);
    const sb = document.getElementById('slate-budget');
    if (sb && !sb.value) sb.value = bpStr;
    const ib = document.getElementById('inp-bal');
    if (ib) ib.value = bpStr;
    ACCT_BAL_SYNCED = true;
  }

  const openOrders = acct.open_orders || [];
  const openLockedUsd = Number(acct.open_orders_usd || 0);
  const openNotionalUsd = openOrders.reduce((acc, o) => {
    const qty = Number(o.leaves_quantity ?? o.quantity ?? 0);
    const px = Number(o.price_yes ?? 0);
    return acc + (Number.isFinite(qty) && Number.isFinite(px) && qty > 0 && px > 0 ? qty * px : 0);
  }, 0);
  const restDisplayUsd = openNotionalUsd > 0 ? openNotionalUsd : openLockedUsd;
  const restSub = (openNotionalUsd > 0 && Math.abs(openNotionalUsd - openLockedUsd) >= 0.05)
    ? `${openOrders.length} open order(s) • $${openLockedUsd.toFixed(2)} cash locked`
    : `${openOrders.length} open order(s)`;
  const cards = [
    ['Buying Power', `<span class="pos">$${bp.toFixed(2)}</span>`, 'Available to deploy'],
    ['Total Cash', `$${Number(acct.current_balance||0).toFixed(2)}`, `${(acct.positions||[]).length} active position(s)`],
    ['Resting Orders', `$${restDisplayUsd.toFixed(2)}`, restSub],
  ];
  if (acct.est_app_tier) {
    cards.push(['App Fee Tier', `<span class="blue">${acct.est_app_tier}</span>`, `API orders use 0.0695 • 30d Vol $${Math.round(Number(acct.taker_vol_30d||0)).toLocaleString()}`]);
  }
  document.getElementById('acct-kpis').innerHTML = cards.map(([l,v,s]) =>
    `<div class="kpi"><div class="kpi-l">${l}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`
  ).join('');

  document.getElementById('acct-pos-tbl').innerHTML = `<thead><tr><th>Position</th><th>Side</th><th class="num">Qty</th><th class="num">Cost</th></tr></thead>
    <tbody>${(acct.positions||[]).map(p => `<tr data-slug="${escHtml(p.market_slug||'')}" data-side="${escHtml(p.side||'')}">
      <td><b>${escHtml(humanizeSlug(p.market_slug))}</b><div style="font-size:10.5px;color:var(--dim);">${escHtml(p.market_slug)}</div></td>
      <td><span class="badge ${p.side==='YES'?'b-ap':'b-a'}">${p.side}</span></td>
      <td class="num">${Number(p.contracts||0).toFixed(1)}</td>
      <td class="num"><b>${p.cost_usd!=null?'$'+Number(p.cost_usd).toFixed(2):'-'}</b></td>
    </tr>`).join('') || '<tr><td colspan="4" style="color:var(--muted);">No open positions.</td></tr>'}</tbody>`;

  document.getElementById('acct-ord-tbl').innerHTML = `<thead><tr><th>Market</th><th>Side</th><th class="num">YES Px</th><th class="num">Leaves</th><th></th></tr></thead>
    <tbody>${(acct.open_orders||[]).map(o => `<tr data-slug="${escHtml(o.market_slug||'')}">
      <td><b>${escHtml(humanizeSlug(o.market_slug||''))}</b><div style="font-size:10.5px;color:var(--dim);">${escHtml(o.market_slug||'')}</div></td>
      <td>${(o.intent||'').replace('ORDER_INTENT_','')}</td>
      <td class="num">${o.price_yes ?? '-'}</td>
      <td class="num">${o.leaves_quantity ?? o.quantity ?? '-'}</td>
      <td class="num">${o.id && o.market_slug ? `<button class="btn-danger" onclick="cancelOpenOrder('${o.id}','${o.market_slug}')">Cancel</button>` : ''}</td>
    </tr>`).join('') || '<tr><td colspan="5" style="color:var(--muted);">No resting open orders.</td></tr>'}</tbody>`;

  const trTbl = document.getElementById('acct-trades-tbl');
  if (trTbl) {
    trTbl.innerHTML = `<thead><tr><th>Time (UTC)</th><th>Market</th><th>Side</th><th>Type</th><th class="num">Price</th><th class="num">Qty</th><th class="num">Cost</th></tr></thead>
      <tbody>${(acct.recent_trades||[]).map(t => {
        const rawSide = String(t.side || '').trim().toUpperCase();
        const rawInt = String(t.intent || '').replace('ORDER_INTENT_', '').toUpperCase();
        const sideLbl = rawSide || (rawInt.includes('SHORT') ? 'NO' : (rawInt.includes('LONG') ? 'YES' : (rawInt || '')));
        const sideCls = sideLbl.startsWith('SELL') ? 'b-warn' : (sideLbl.includes('YES') ? 'b-ap' : 'b-a');
        const sideHtml = sideLbl
          ? `<span class="badge ${sideCls}">${escHtml(sideLbl)}</span>`
          : `<span class="sub">&mdash;</span>`;
        return `<tr data-slug="${escHtml(t.market_slug||'')}" data-side="${escHtml(sideLbl)}">
        <td style="white-space:nowrap;color:var(--muted);">${escHtml(String(t.time_utc||'').replace('T',' ').slice(5,16))}</td>
        <td><b>${escHtml(humanizeSlug(t.market_slug||''))}</b><div style="font-size:10.5px;color:var(--dim);">${escHtml(t.market_slug||'')}</div></td>
        <td>${sideHtml}</td>
        <td><span class="badge ${t.role==='Maker'?'b-sharp':'b-mod'}">${escHtml(t.role||'Fill')}</span></td>
        <td class="num">${t.price!=null?(Number(t.price)*100).toFixed(1)+'c':'-'}</td>
        <td class="num">${t.qty!=null?Number(t.qty).toFixed(1):'-'}</td>
        <td class="num"><b>${t.cost_usd!=null?'$'+Number(t.cost_usd).toFixed(2):'-'}</b></td>
      </tr>`;
      }).join('') || '<tr><td colspan="7" style="color:var(--muted);">No recent fills found in the last 30 days.</td></tr>'}</tbody>`;
  }
}

function setBvSport(sp) { CUR_BV_SPORT = sp; renderBestValue(); }
function toggleBestOnly() { BEST_ONLY = !BEST_ONLY; document.getElementById('btn-best-only').classList.toggle('active', BEST_ONLY); renderBestValue(); }
function setBoardLimit(v) { BOARD_LIMIT = Math.max(1, parseInt(v, 10) || 8); renderBestValue(); }
function showMorePlays(n) { BOARD_LIMIT = n >= 999 ? 999 : BOARD_LIMIT + n; if (BOARD_LIMIT >= 999) document.getElementById('bv-limit').value = '999'; renderBestValue(); }

function switchSlipTab(t) {
  CUR_SLIP_TAB = t;
  ['straight','parlay','rr','ladder'].forEach(k => {
    document.getElementById('st-' + k).classList.toggle('active', k === t);
    document.getElementById('slip-' + k + '-body').classList.toggle('hidden', k !== t);
  });
  renderBetSlip();
}

function setRRMode(m) {
  RR_MODE = m;
  ['2','3','23'].forEach(k => document.getElementById('rr-m-' + k).classList.toggle('active', k === m));
  renderBetSlip();
}

function setLadderMode(m) {
  LADDER_MODE = m;
  document.getElementById('lad-m-price').classList.toggle('active', m === 'price');
  document.getElementById('lad-m-prop').classList.toggle('active', m === 'prop');
  document.getElementById('ladder-price-pane').classList.toggle('hidden', m !== 'price');
  document.getElementById('ladder-prop-pane').classList.toggle('hidden', m !== 'prop');
  renderLadderTool();
}

function _defaultStakeForNewPick() {
  const avail = _getAvailBudget();
  const minBet = Math.min(_getMinBetUsd(), Math.max(5, avail));
  const raw = Math.round((avail / Math.max(4, SELECTED_SLUGS.size || 1)) / 5) * 5;
  return Math.max(minBet, Math.min(100, raw || 75));
}

function setAllStakes(amt) {
  _getSelectedPlays().forEach(p => { CUSTOM_STAKES[p.market_slug] = Number(amt); });
  renderBetSlip();
}

const _slipHasSide = (slug, side) => SELECTED_SLUGS.has(slug) && (!CUSTOM_PLAYS[slug] || CUSTOM_PLAYS[slug].side === side);
function toggleSlip(slug, ev, side) {
  if (ev) ev.stopPropagation();
  if (side && SELECTED_SLUGS.has(slug) && !_slipHasSide(slug, side)) delete CUSTOM_PLAYS[slug]; // swap to the board's side
  else if (SELECTED_SLUGS.has(slug)) { SELECTED_SLUGS.delete(slug); delete CUSTOM_PLAYS[slug]; }
  else {
    SELECTED_SLUGS.add(slug);
    if (!CUSTOM_STAKES[slug]) CUSTOM_STAKES[slug] = _defaultStakeForNewPick();
  }
  renderBestValue();
}

// A "take now" call is only as good as the Pinnacle price behind it.
const EXEC_MAX_AGE_MIN = 40;
function _pinAgeMin(p) { const t = Date.parse(p.pinnacle_fetched_utc || ''); return isFinite(t) ? (Date.now() - t) / 60000 : null; }
function _priceIsOld(p) { const a = _pinAgeMin(p); return p.source === 'book_edge' && a != null && a > EXEC_MAX_AGE_MIN; }
function _execTag(p) { return !p.exec_tag ? '' : _priceIsOld(p) ? 'OLD PRICE' : p.exec_tag; }
function _execWhy(p) { const a = _pinAgeMin(p); return _priceIsOld(p) ? 'The Pinnacle price behind this edge is ' + (a >= 90 ? (a / 60).toFixed(1) + ' hours' : Math.round(a) + ' minutes') + ' old. Click Scan Pinnacle before acting.' : (p.exec_reason || ''); }
function quickPickTop(n) {
  if (CUR_DESK_MODE === 'codex') return;
  const cleanVis = LAST_VISIBLE.filter(p => p.signal_rank > 0 && !_priceIsOld(p));
  SELECTED_SLUGS.clear(); CUSTOM_PLAYS = {};
  cleanVis.slice(0, n).forEach(p => { SELECTED_SLUGS.add(p.market_slug); if (p.source === 'claude') CUSTOM_PLAYS[p.market_slug] = p; });
  autoSplitCustomStakes('ev', false);
  renderBestValue();
}

function clearSlip() { SELECTED_SLUGS.clear(); CUSTOM_PLAYS = {}; renderBestValue(); }
function setCustomStake(slug, val) { CUSTOM_STAKES[slug] = Math.max(0, parseFloat(val) || 0); renderStraightSummaryOnly(); }

function autoSplitCustomStakes(mode = 'ev', rerender = true) {
  const selected = _getSelectedPlays();
  if (!selected.length) return;
  const budget = _getAvailBudget();
  const minBet = _getMinBetUsd();
  if (mode === 'equal') {
    const each = Math.round((budget / selected.length) * 100) / 100;
    selected.forEach(p => { CUSTOM_STAKES[p.market_slug] = each; });
  } else {
    const ws = selected.map(p => Math.max(0.2, Number(p.rec_units || 1) * Math.max(0.3, Number(p.value_score || 40) / 40)));
    const sumW = ws.reduce((a, b) => a + b, 0) || 1;
    if (budget >= minBet * selected.length) {
      const surplus = budget - minBet * selected.length;
      selected.forEach((p, i) => { CUSTOM_STAKES[p.market_slug] = Math.round((minBet + surplus * (ws[i] / sumW)) * 100) / 100; });
    } else {
      selected.forEach((p, i) => { CUSTOM_STAKES[p.market_slug] = Math.round((budget * (ws[i] / sumW)) * 100) / 100; });
    }
  }
  if (rerender) renderBetSlip();
}

function _combinations(arr, k) {
  const out = [];
  function rec(start, cur) {
    if (cur.length === k) { out.push([...cur]); return; }
    for (let i = start; i < arr.length; i++) { cur.push(arr[i]); rec(i + 1, cur); cur.pop(); }
  }
  rec(0, []);
  return out;
}

function _getRRCombos(legs) {
  const sizes = RR_MODE === '2' ? [2] : (RR_MODE === '3' ? [3] : [2, 3]);
  let combos = [];
  sizes.forEach(k => { if (legs.length >= k) combos = combos.concat(_combinations(legs, k)); });
  return combos;
}

function _slipUnitPx(p, style) {
  const mkr = Number(p.maker_bid_price || p.price_paid || 0.5);
  const eff = Number(p.effective_cost || p.price_paid || 0.5);
  if (style === 'maker') return mkr;
  if (style === 'split') return 0.5 * mkr + 0.5 * eff;
  return eff;
}

function renderStraightSummaryOnly() {
  const selected = _getSelectedPlays();
  const style = document.getElementById('slate-style')?.value || 'maker';
  const avail = _getAvailBudget();
  const acctOk = Boolean(DATA?.account?.connected);
  const bp = acctOk ? Number(DATA.account.buying_power || 0) : avail;
  const maxAllowed = acctOk ? bp : avail;
  let totalTarget = 0, totalActual = 0, totalPayout = 0, totalQty = 0;
  selected.forEach(p => {
    const stk = Number(CUSTOM_STAKES[p.market_slug] || 0);
    const px = _slipUnitPx(p, style);
    const qty = stk > 0 && px > 0 ? Math.floor(stk / px) : 0;
    const actualCost = qty * px;
    const profit = Math.max(0, qty - actualCost);
    totalTarget += stk;
    totalActual += actualCost;
    totalPayout += qty;
    totalQty += qty;
    const subEl = document.getElementById('st-sub-' + p.market_slug);
    if (subEl) {
      subEl.textContent = qty > 0
        ? `${qty} qty @ ${(px*100).toFixed(1)}c ($${actualCost.toFixed(2)})${style==='split'?' (50/50)':''} → pays $${qty} (+$${profit.toFixed(2)} profit)`
        : `0 qty @ ${(px*100).toFixed(1)}c — raise stake`;
    }
  });
  const sumEl = document.getElementById('straight-summary');
  const btn = document.getElementById('btn-preview-straight');
  if (selected.length) {
    const totalProfit = Math.max(0, totalPayout - totalActual);
    const overBp = acctOk && (totalActual > bp + 0.01 || totalTarget > bp + 0.01);
    const overBudget = !acctOk && (totalActual > avail + 0.01 || totalTarget > avail + 0.01);
    const over = overBp || overBudget;
    sumEl.innerHTML = `<div class="bar-row"><span>Exact Cost (${selected.length} bet${selected.length>1?'s':''}, ${totalQty} qty)</span><b class="${over?'neg':'pos'}">$${totalActual.toFixed(2)}</b></div>
      <div class="bar-row" style="color:var(--muted);margin-top:3px;"><span>Potential Return</span><b>Pays $${totalPayout.toFixed(2)} (+$${totalProfit.toFixed(2)} profit)</b></div>
      ${overBp ? `<div class="neg" style="font-size:11px;margin-top:4px;font-weight:700;">Exceeds $${bp.toFixed(2)} buying power — lower stake or click EV Split / Equal.</div>` : (overBudget ? `<div class="neg" style="font-size:11px;margin-top:4px;">Over $${avail.toFixed(2)} budget — hit EV Split or Equal.</div>` : '')}`;
    btn.disabled = !acctOk || totalQty < 1 || totalActual < 0.01 || overBp;
    btn.textContent = !acctOk
      ? 'Connect Account to Place Bets'
      : (overBp
          ? `Exceeds $${bp.toFixed(2)} Buying Power`
          : `Preview & Place ${selected.length} Bet${selected.length>1?'s':''} ($${totalActual.toFixed(2)}) →`);
  } else {
    const cleanVis = LAST_VISIBLE.filter(p => p.signal_rank > 0 && !_priceIsOld(p));
    const autoAmt = Math.min(avail, maxAllowed);
    sumEl.innerHTML = `<div style="color:var(--muted);">Click <b>+ Bet</b> on plays on the left, or click below to auto-size <b>$${autoAmt.toFixed(2)}</b> ($${_getMinBetUsd()}+/play) across the top <b>${_sportName(CUR_BV_SPORT)}</b> picks.</div>`;
    btn.disabled = !acctOk || cleanVis.length === 0 || autoAmt < 1;
    btn.textContent = acctOk ? `Preview Top ${_sportName(CUR_BV_SPORT)} Plays ($${autoAmt.toFixed(2)}) →` : 'Connect Account to Place Bets';
  }
}

function renderBetSlip() {
  if (!DATA) return;
  const selected = _getSelectedPlays();
  const acctOk = Boolean(DATA.account && DATA.account.connected);
  const bp = acctOk ? Number(DATA.account.buying_power || 0) : 0;
  const style = document.getElementById('slate-style')?.value || 'maker';
  document.getElementById('slip-cnt').textContent = selected.length;
  document.getElementById('st-straight-cnt').textContent = selected.length;
  document.getElementById('slip-bp-note').textContent = acctOk
    ? `$${bp.toFixed(2)} avail • ${DATA.trading_armed ? 'Manual Ticket (Auto-Trade OFF)' : 'Read-Only (Auto-Trade OFF)'}`
    : 'Public preview mode';

  const itemsEl = document.getElementById('straight-items');
  itemsEl.innerHTML = selected.map(p => {
    const px = _slipUnitPx(p, style);
    const stk = CUSTOM_STAKES[p.market_slug] != null ? CUSTOM_STAKES[p.market_slug] : _defaultStakeForNewPick();
    CUSTOM_STAKES[p.market_slug] = stk;
    const qty = stk > 0 && px > 0 ? Math.floor(stk / px) : 0;
    const actualCost = qty * px;
    const profit = Math.max(0, qty - actualCost);
    const stkNum = Number(stk);
    const stkDisp = Number.isInteger(stkNum) ? String(stkNum) : stkNum.toFixed(2);
    return `<div class="slip-item">
      <div class="slip-item-top">
        <div style="min-width:0;">
          <div style="font-weight:700;font-size:13px;">${escHtml(cleanSelection(p.selection))}</div>
          <div style="font-size:11px;color:var(--muted);">${p.sport} &bull; ${escHtml(p.matchup)}</div>
        </div>
        <button class="slip-rm" onclick="toggleSlip('${p.market_slug}', event)">&times;</button>
      </div>
      <div class="slip-item-bot">
        <span id="st-sub-${p.market_slug}">${qty > 0 ? `${qty} qty @ ${(px*100).toFixed(1)}c ($${actualCost.toFixed(2)})${style==='split'?' (50/50)':''} → pays $${qty} (+$${profit.toFixed(2)} profit)` : `0 qty @ ${(px*100).toFixed(1)}c — raise stake`}</span>
        <label style="display:flex;align-items:center;gap:3px;color:#fff;font-weight:700;">$
          <input type="number" min="1" step="0.5" value="${stkDisp}" style="width:72px;padding:4px 6px;" oninput="setCustomStake('${p.market_slug}', this.value)"/>
        </label>
      </div>
    </div>`;
  }).join('');
  renderStraightSummaryOnly();

  // PARLAY
  const pLegs = selected.slice(0, 6);
  const pStake = Math.max(1, parseFloat(document.getElementById('parlay-stake')?.value) || 50);
  document.getElementById('parlay-leg-badge').textContent = `${pLegs.length} Leg${pLegs.length===1?'':'s'}`;
  const _legFair = l => l.source === 'book_edge'
    ? Number(l.book_fair_prob || l.combined_prob || 0.5)
    : Number(l.raw_model_prob || l.model_prob || l.combined_prob || 0.5);
  document.getElementById('parlay-legs-list').innerHTML = pLegs.length
    ? pLegs.map((l, i) => `<div class="slip-item" style="padding:7px 9px;"><div class="slip-item-top"><div style="font-size:12px;"><b>${i+1}. ${escHtml(cleanSelection(l.selection))}</b><div style="font-size:10.5px;color:var(--muted);">${l.sport} &bull; ${l.source==='book_edge'?'Pin':'Model'} ${(_legFair(l)*100).toFixed(1)}%</div></div><button class="slip-rm" onclick="toggleSlip('${l.market_slug}', event)">&times;</button></div></div>`).join('')
    : `<div class="m-box" style="color:var(--muted);">Click <b>+ Bet</b> on 2&ndash;6 picks (or <b>Top 2 / 3 / 4</b> above) to quote a live Polymarket US Parlay.</div>`;

  const pMet = document.getElementById('parlay-metrics');
  const pWarn = document.getElementById('parlay-corr-warn');
  const pRfq = document.getElementById('btn-parlay-rfq');
  const pStr = document.getElementById('btn-parlay-straight');
  if (pLegs.length >= 2) {
    const fairP = pLegs.reduce((a, l) => a * Math.max(0.02, Math.min(0.98, _legFair(l))), 1);
    const impP = pLegs.reduce((a, l) => a * Math.max(0.02, Math.min(0.98, Number(l.price_paid || 0.5))), 1);
    const impDec = 1 / Math.max(0.001, impP);
    const ev = ((fairP / Math.max(0.001, impP)) - 1) * 100;
    const estPay = pStake * impDec;
    const estProf = Math.max(0, estPay - pStake);
    const pOverBp = acctOk && pStake > bp + 0.01;
    pMet.innerHTML = [
      ['Fair Odds', `<span class="blue">${probToAmerican(fairP)}</span>`, `${(fairP*100).toFixed(1)}% chance`],
      ['Est. Return', `<span class="pos">Pays $${estPay.toFixed(0)}</span>`, `+$${estProf.toFixed(0)} profit (${impDec.toFixed(2)}x, ${fmtPct(ev)} gross)`],
    ].map(([l,v,s]) => `<div class="m-box"><div class="kpi-l">${l}</div><div class="kpi-v" style="font-size:16px;">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
    const gc = {};
    pLegs.forEach(l => { const g = l.event_slug || l.matchup || ''; if (g) gc[g] = (gc[g] || 0) + 1; });
    const sgp = Object.entries(gc).filter(([,c]) => c >= 2);
    const warns = [];
    if (pOverBp) warns.push(`<span class="neg"><b>Exceeds Buying Power:</b> $${pStake.toFixed(2)} stake exceeds $${bp.toFixed(2)} available.</span>`);
    if (sgp.length) warns.push(`<b>Same-Game Parlay:</b> ${sgp.map(([g,c]) => `${c} legs in ${g}`).join(', ')}. Live RFQ price reflects correlation.`);
    if (warns.length) {
      pWarn.classList.remove('hidden');
      pWarn.innerHTML = warns.join('<br/>');
    } else pWarn.classList.add('hidden');
    pRfq.disabled = !acctOk || pOverBp;
    pRfq.textContent = !acctOk ? 'Connect Account for Live Quote' : (pOverBp ? `Exceeds $${bp.toFixed(2)} Buying Power` : `Get Live Combo Quote ($${pStake.toFixed(2)}) →`);
    pStr.disabled = !acctOk || pOverBp;
  } else {
    pMet.innerHTML = '';
    pWarn.classList.add('hidden');
    pRfq.disabled = true; pRfq.textContent = 'Pick 2–6 Plays for Parlay Quote';
    pStr.disabled = true;
  }

  // ROUND ROBIN
  const rrLegs = selected.slice(0, 6);
  const rrStake = Math.max(1, parseFloat(document.getElementById('rr-stake')?.value) || 25);
  const rrSum = document.getElementById('rr-summary');
  const rrScen = document.getElementById('rr-scenarios');
  const rrList = document.getElementById('rr-combos-list');
  const rrRfq = document.getElementById('btn-rr-rfq');
  const rrStr = document.getElementById('btn-rr-straight');
  if (rrLegs.length < 3) {
    rrSum.innerHTML = '';
    rrScen.innerHTML = `<div style="color:var(--muted);">Pick <b>3&ndash;6 plays</b> (or click <b>Top 3 / 4 / 5</b> above) to build a Round Robin.</div>`;
    rrList.innerHTML = '';
    rrRfq.disabled = true; rrRfq.textContent = 'Pick 3–6 Plays for Round Robin';
    rrStr.disabled = true;
  } else {
    const combos = _getRRCombos(rrLegs);
    const totalRisk = combos.length * rrStake;
    const rrOverBp = acctOk && totalRisk > bp + 0.01;
    const mults = combos.map(c => 1 / c.reduce((a, l) => a * Math.max(0.02, Math.min(0.98, Number(l.price_paid || 0.5))), 1));
    const maxPay = mults.reduce((a, m) => a + rrStake * m, 0);
    const maxProf = Math.max(0, maxPay - totalRisk);
    const nL = rrLegs.length, minHit = RR_MODE === '3' ? 3 : 2;
    rrSum.innerHTML = [
      ['Tickets / Risk', `<b class="${rrOverBp?'neg':''}">${combos.length} &times; $${rrStake}</b>`, `$${totalRisk.toFixed(2)} total risk${rrOverBp ? ' (over $' + bp.toFixed(2) + ' BP)' : ''}`],
      ['Max Return', `<span class="pos">Pays $${maxPay.toFixed(0)}</span>`, `+$${maxProf.toFixed(0)} profit if ${nL}/${nL} hit`],
    ].map(([l,v,s]) => `<div class="m-box"><div class="kpi-l">${l}</div><div class="kpi-v" style="font-size:15.5px;">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
    const idxArr = rrLegs.map((_, i) => i);
    const sRows = [];
    for (let h = nL; h >= minHit; h--) {
      const subs = _combinations(idxArr, h);
      let minP = Infinity, maxP = 0, sumP = 0;
      subs.forEach(w => {
        const ws = new Set(w); let pay = 0;
        combos.forEach((c, ci) => { if (c.every(l => ws.has(rrLegs.indexOf(l)))) pay += rrStake * mults[ci]; });
        if (pay < minP) minP = pay; if (pay > maxP) maxP = pay; sumP += pay;
      });
      const avgNet = (sumP / Math.max(1, subs.length)) - totalRisk;
      sRows.push(`<tr><td><b>${h} of ${nL} hit</b></td><td class="num">$${minP.toFixed(0)}&ndash;$${maxP.toFixed(0)}</td><td class="num ${avgNet>=0?'pos':'neg'}">${fmt$(avgNet)}</td></tr>`);
    }
    rrScen.innerHTML = `<div style="font-weight:700;margin-bottom:4px;">Payout Matrix</div><table><thead><tr><th>Result</th><th class="num">Return</th><th class="num">Avg Net</th></tr></thead><tbody>${sRows.join('')}</tbody></table>`;
    rrList.innerHTML = combos.map((c, i) => `<div class="bar-row" style="padding:3px 0;border-bottom:1px solid var(--border-soft);"><span><b>#${i+1}</b> ${c.map(l => escHtml(cleanSelection(l.selection))).join(' + ')}</span><span class="pos">${mults[i].toFixed(1)}x</span></div>`).join('');
    const over = combos.length > 10;
    rrRfq.disabled = !acctOk || over || rrOverBp;
    rrRfq.textContent = !acctOk ? 'Connect Account' : (rrOverBp ? `Exceeds $${bp.toFixed(2)} Buying Power` : (over ? `${combos.length} Combos (>10 max) — Pick ≤5 Legs` : `Quote All ${combos.length} Combos ($${totalRisk.toFixed(2)}) →`));
    rrStr.disabled = !acctOk || rrOverBp;
  }
  renderLadderTool();
}

function _buildPropLadderGroups() {
  const pool = [...(DATA?.best_value_bets || []), ...(DATA?.pending_plays || [])];
  const seen = new Set(), byKey = {};
  const rx = /^(.*?)\\s+(REC_YDS|RUSH_YDS|PASS_YDS|REC|PASS_TD|ANYTIME_TD|SCRIM_YDS|INT)\\s*(>=|<=|>|<)?\\s*(\\d+(?:\\.\\d+)?)/i;
  pool.forEach(p => {
    if (p.sport !== 'NFL_PROPS' || !p.market_slug || seen.has(p.market_slug)) return;
    seen.add(p.market_slug);
    const m = cleanSelection(p.selection).match(rx);
    if (!m) return;
    const player = m[1].trim(), stat = m[2].toUpperCase(), op = m[3] || '>=', line = parseFloat(m[4]);
    const key = `${player}__${stat}__${p.side || 'YES'}`;
    if (!byKey[key]) byKey[key] = { key, player, stat, op, side: p.side || 'YES', matchup: p.matchup || '', rungs: [] };
    byKey[key].rungs.push({ ...p, line, maker_px: Number(p.maker_bid_price || Math.max(0.01, Number(p.price_paid || 0.5) - 0.01)) });
  });
  return Object.values(byKey).filter(g => g.rungs.length >= 2).map(g => {
    g.rungs.sort((a, b) => a.line - b.line);
    g.inverted = g.rungs.some((r, i) => i > 0 && g.rungs[i - 1].price_paid < r.price_paid);
    return g;
  });
}

function renderLadderTool() {
  if (!DATA) return;
  const acctOk = Boolean(DATA.account && DATA.account.connected);
  const selected = _getSelectedPlays();
  const pool = [...selected, ...LAST_VISIBLE.filter(p => p.signal_rank > 0 && !SELECTED_SLUGS.has(p.market_slug))];
  const selEl = document.getElementById('lad-play');
  if (selEl) {
    const prev = selEl.value;
    selEl.innerHTML = pool.slice(0, 25).map(p => `<option value="${p.market_slug}">${p.sport} • ${escHtml(cleanSelection(p.selection))} (${(p.maker_bid_price*100).toFixed(0)}c)</option>`).join('') || '<option value="">No plays</option>';
    if (prev && pool.some(p => p.market_slug === prev)) selEl.value = prev;
    else if (selected.length) selEl.value = selected[0].market_slug;
  }
  const p = pool.find(x => x.market_slug === (selEl?.value || ''));
  const prevEl = document.getElementById('lad-price-preview');
  const btnP = document.getElementById('btn-lad-price');
  if (p) {
    const budget = Math.max(5, parseFloat(document.getElementById('lad-budget')?.value) || 150);
    const nR = Math.max(2, Math.min(6, parseInt(document.getElementById('lad-rungs')?.value || '4', 10)));
    const stepT = Math.max(1, parseInt(document.getElementById('lad-step')?.value || '1', 10));
    const curve = document.getElementById('lad-curve')?.value || 'front';
    const tick = Number(p.tick || 0.01);
    const topPx = Number(p.maker_bid_price || Math.max(0.01, Number(p.price_paid || 0.5) - tick));
    const ws = Array.from({length: nR}, (_, i) => curve === 'equal' ? 1 : (curve === 'back' ? i + 1 : nR - i));
    const wSum = ws.reduce((a, b) => a + b, 0);
    let totCost = 0, totQty = 0;
    const rows = ws.map((w, i) => {
      const rPx = Math.max(0.01, Math.round((topPx - i * stepT * tick) * 1000) / 1000);
      const qty = Math.floor((budget * (w / wSum)) / rPx);
      const cost = qty * rPx; totCost += cost; totQty += qty;
      return `<tr><td>Rung ${i+1}</td><td class="num blue"><b>${(rPx*100).toFixed(1)}c</b></td><td class="num">$${cost.toFixed(0)}</td><td class="num">${qty}</td></tr>`;
    }).join('');
    const avgPx = totQty > 0 ? totCost / totQty : 0;
    prevEl.innerHTML = `<div class="bar-row" style="margin-bottom:5px;"><b>${escHtml(cleanSelection(p.selection))}</b><span class="pos">Avg ${(avgPx*100).toFixed(1)}c</span></div>
      <table><thead><tr><th>Rung</th><th class="num">Bid</th><th class="num">Stake</th><th class="num">Qty</th></tr></thead><tbody>${rows}</tbody></table>`;
    btnP.disabled = !acctOk || totQty < 1;
    btnP.textContent = acctOk ? `Preview ${nR} Maker Rungs ($${totCost.toFixed(0)}) →` : 'Connect Account';
  } else {
    prevEl.innerHTML = '<div style="color:var(--muted);">Select a play to build staggered $0-fee Maker bids.</div>';
    btnP.disabled = true;
  }

  PROP_LADDER_GROUPS = _buildPropLadderGroups();
  const pgSel = document.getElementById('lad-prop-group');
  if (pgSel) {
    const prevG = pgSel.value;
    pgSel.innerHTML = PROP_LADDER_GROUPS.map(g => `<option value="${g.key}">${g.inverted?'★ INVERTED • ':''}${escHtml(g.player)} ${g.stat} (${g.rungs.length})</option>`).join('') || '<option value="">No multi-rung NFL props active</option>';
    if (prevG && PROP_LADDER_GROUPS.some(g => g.key === prevG)) pgSel.value = prevG;
  }
  renderPropLadderPane();
}

function renderPropLadderPane() {
  const acctOk = Boolean(DATA?.account?.connected);
  const grp = PROP_LADDER_GROUPS.find(g => g.key === (document.getElementById('lad-prop-group')?.value || ''));
  const outEl = document.getElementById('lad-prop-preview');
  const btn = document.getElementById('btn-lad-prop');
  if (!grp) {
    outEl.innerHTML = '<div style="color:var(--muted);">No player has 2+ open NFL alt-line prop rungs right now. Use <b>Price Entry</b> to ladder any play.</div>';
    btn.disabled = true; return;
  }
  const budget = Math.max(10, parseFloat(document.getElementById('lad-prop-budget')?.value) || 150);
  const curve = document.getElementById('lad-prop-curve')?.value || 'front';
  const n = grp.rungs.length;
  const ws = grp.rungs.map((_, i) => curve === 'equal' ? 1 : (curve === 'back' ? i + 1 : n - i));
  const wSum = ws.reduce((a, b) => a + b, 0);
  let cumPay = 0, totCost = 0;
  const rows = grp.rungs.map((r, i) => {
    const qty = Math.floor((budget * (ws[i] / wSum)) / Math.max(0.01, r.maker_px));
    const cost = qty * r.maker_px; totCost += cost; cumPay += qty;
    return `<tr><td><b>${grp.op}${r.line}</b></td><td class="num blue">${(r.maker_px*100).toFixed(0)}c</td><td class="num">$${cost.toFixed(0)}</td><td class="num pos"><b>$${cumPay}</b></td></tr>`;
  }).join('');
  outEl.innerHTML = `<div class="bar-row" style="margin-bottom:4px;"><b>${escHtml(grp.player)} ${grp.stat}</b>${grp.inverted?'<span class="badge b-gold">INVERTED</span>':''}</div>
    <table><thead><tr><th>Line</th><th class="num">Bid</th><th class="num">Stake</th><th class="num">If Hits</th></tr></thead><tbody>${rows}</tbody></table>`;
  btn.disabled = !acctOk || totCost < 1;
  btn.textContent = acctOk ? `Preview ${n}-Rung Prop Ladder ($${totCost.toFixed(0)}) →` : 'Connect Account';
}

function renderBestValue() {
  if (!DATA) return;
  const trackedList = DATA.best_value_bets || DATA.model_plays || [];
  const pureList = DATA.model_plays || trackedList.filter(p => Boolean(p.is_pure_model_ev));
  const goldCount = trackedList.filter(p => p.signal_rank === 3).length;
  const bookListRaw = DATA.book_edge_plays || [];
  const pinOnlyBooks = bookListRaw.filter(p => Boolean(p.has_pinnacle));
  const pinCount = pinOnlyBooks.length || bookListRaw.length;
  const hasLiveSlate = Boolean(fullSlate && Array.isArray(fullSlate.games) && fullSlate.games.length);
  const isBooks = CUR_DESK_MODE === 'books';
  const isClaude = CUR_DESK_MODE === 'claude';
  const isCombined = CUR_DESK_MODE === 'combined';
  const isCodex = CUR_DESK_MODE === 'codex';
  cxPerformance(isCodex);
  document.querySelectorAll('button[onclick^="quickPickTop"]').forEach(btn => btn.disabled = isCodex);
  const isAntigravity = CUR_DESK_MODE === 'model';
  const isSlateMode = (isCombined || isCodex || (isAntigravity && hasLiveSlate));
  const cvAll = isClaude ? cvDeskPlays() : [], cvOwn = isClaude ? cvDeskPlays(true) : [];
  const cvRows = k => (CV_SCOPES[k][2] ? cvOwn : cvAll).filter(p => CV_SCOPES[k][1](p, PRICE_MODE === 'bid'));
  const cxKind = isCodex ? document.getElementById('cx-kind').value : '';
  const slateAll = isSlateMode ? slateDeskPlays(CUR_DESK_MODE).filter(p=>!cxKind||p.market_type===cxKind) : [];
  const cvCount = k => cvRows(k).length;
  if (isClaude) CV_OWN = !!CV_SCOPES[CV_SCOPES[SCOPE_BY_MODE.claude] ? SCOPE_BY_MODE.claude : (cvRows('OWN').length ? 'OWN' : 'OWNALL')][2];
  const cvAuto = !CV_SCOPES[SCOPE_BY_MODE.claude];
  const cvScope = !cvAuto ? SCOPE_BY_MODE.claude : cvCount('OWN') ? 'OWN' : 'OWNALL';
  const slateEdgeVal = p => (p.raw_model_prob - (PRICE_MODE === 'bid' ? p.maker_bid_price : p.effective_cost));
  const reviewTime = Date.now();
  const cxReview = isCodex ? slateAll.filter(p => codexReview(p, reviewTime)) : [];
  const slateEvCnt = slateAll.filter(p => slateEdgeVal(p) >= 0.02).length;
  const slate3Cnt = slateAll.filter(p => p.agree_count === 3 && slateEdgeVal(p) >= 0.02).length;
  const agNavCnt = hasLiveSlate
    ? (isAntigravity ? slateEvCnt : slateDeskPlays('model').filter(p => slateEdgeVal(p) >= 0.02).length)
    : trackedList.length;
  document.getElementById('bv-cnt').textContent = agNavCnt;
  const beCnt = document.getElementById('be-cnt');
  if (beCnt) beCnt.textContent = pinCount;
  const scopeEl = document.getElementById('bv-scope');
  if (scopeEl && isClaude) {
    scopeEl.classList.remove('hidden');
    scopeEl.innerHTML = Object.keys(CV_SCOPES).map(k => `<option value="${k}">${CV_SCOPES[k][0]} (${cvCount(k)})</option>`).join('');
    scopeEl.value = cvScope;
  } else if (scopeEl && isCodex) {
    scopeEl.classList.remove('hidden');
    scopeEl.innerHTML = `<option value="REVIEW">Ask + full fee ≥2 pp (${cxReview.length})</option>

      <option value="ALL">All main (${slateAll.length})</option>`;
    scopeEl.value = SCOPE_BY_MODE.codex;
  } else if (scopeEl && isSlateMode) {
    scopeEl.classList.remove('hidden');
    const prevS = SCOPE_BY_MODE[CUR_DESK_MODE] || 'EV';
    scopeEl.innerHTML = `<option value="EV">+EV Plays (${slateEvCnt})</option>` +
      (isCombined ? `<option value="AGREE3">3/3 Agree (${slate3Cnt})</option>` : '') +
      `<option value="ALL">All Main (${slateAll.length})</option>`;
    scopeEl.value = [...scopeEl.options].some(o => o.value === prevS) ? prevS : 'EV';
  } else if (scopeEl) {
    scopeEl.classList.toggle('hidden', isBooks);
    const prevScope = SCOPE_BY_MODE.model || 'ALL';
    scopeEl.innerHTML = `<option value="ALL">All Tracked Plays (${trackedList.length})</option>` +
      `<option value="GOLD">&#9733; Gold Only (${goldCount})</option>` +
      `<option value="PURE">Pure Model +EV Only (${pureList.length})</option>`;
    if ([...scopeEl.options].some(o => o.value === prevScope)) scopeEl.value = prevScope;
  }
  const curScope = (!isBooks && !isClaude && !isSlateMode && scopeEl) ? (scopeEl.value || 'ALL') : 'ALL';
  const slateScope = (isSlateMode && scopeEl) ? (scopeEl.value || 'EV') : 'EV';
  const isPureMode = (!isBooks && curScope === 'PURE');
  const bookPool = (isBooks && !BEST_ONLY && pinOnlyBooks.length) ? pinOnlyBooks : bookListRaw;
  const modelPool = curScope === 'PURE'
    ? pureList
    : (curScope === 'GOLD' ? trackedList.filter(p => p.signal_rank === 3) : trackedList);
  const slatePool = isCodex && slateScope === 'REVIEW' ? cxReview : slateScope === 'ALL'
    ? slateAll
    : (slateScope === 'AGREE3' ? slateAll.filter(p => p.agree_count === 3 && slateEdgeVal(p) >= 0.02) : slateAll.filter(p => slateEdgeVal(p) >= 0.02));
  const allPlays = isClaude
    ? cvRows(cvScope)
    : (isSlateMode ? slatePool : (isBooks ? bookPool : modelPool));

  // Update mode banner & headers cleanly
  _syncBoardControlsFromPrefs();
  const showBid = !isCodex && PRICE_MODE === 'bid';
  document.querySelector('#mode-banner .seg-toggle')?.classList.toggle('hidden',isCodex);
  const bannerTxt = document.getElementById('mode-banner-txt');
  const scanBtn = document.getElementById('btn-scan-books');
  const bestBtn = document.getElementById('btn-best-only');
  const titleHdr = document.getElementById('col-title-hdr');
  const projHdr = document.getElementById('col-proj-hdr');
  const pxHdr = document.getElementById('col-px-hdr');
  const fairHdr = document.getElementById('col-fair-hdr');
  const edgeHdr = document.getElementById('col-edge-hdr');
  const pinHdr = document.getElementById('col-pin-hdr');
  const liqHdr = document.getElementById('col-liq-hdr');
  const _setSortHdr = (el, col, label) => {
    if (!el) return;
    const active = SORT_COL === col;
    el.classList.toggle('active', active);
    const arrow = active ? (SORT_DIR === 'asc' ? '▲' : '▼') : '';
    el.innerHTML = `${label} <span class="s-arr" data-col="${col}">${arrow}</span>`;
  };
  if (isCombined) {
    if (bannerTxt) bannerTxt.innerHTML = `<b>Combined (3 Models &mdash; Equal 1/3 Mesh)</b> &mdash; Average of Antigravity + Claude + Codex vs <b>${showBid ? 'At my bid ($0 fee)' : 'Fill now (Ask + net API fee)'}</b>. Click any row to open the live book.`;
    if (scanBtn) scanBtn.classList.add('hidden');
    if (bestBtn) bestBtn.classList.add('hidden');
    _setSortHdr(titleHdr, 'start', `Play / Start (${allPlays.length})`);
    _setSortHdr(projHdr, 'proj_gap', '3-Model Mesh');
    _setSortHdr(pxHdr, 'price', showBid ? 'At my bid' : 'Fill now');
    _setSortHdr(fairHdr, 'fair', 'Mesh %');
    _setSortHdr(edgeHdr, 'edge', showBid ? 'Edge (at my bid)' : 'Edge (fill now)');
    _setSortHdr(pinHdr, 'pin_edge', 'Spread (pp)');
    _setSortHdr(liqHdr, 'liquidity', 'Consensus');
  } else if (isAntigravity && isSlateMode) {
    if (bannerTxt) bannerTxt.innerHTML = `<b>Antigravity (Gemini)</b> &mdash; Independent Antigravity win % on regular main lines vs <b>${showBid ? 'At my bid ($0 fee)' : 'Fill now (Ask + net API fee)'}</b>. Click any row to open the live book.`;
    if (scanBtn) scanBtn.classList.add('hidden');
    if (bestBtn) bestBtn.classList.add('hidden');
    _setSortHdr(titleHdr, 'start', `Play / Start (${allPlays.length})`);
    _setSortHdr(projHdr, 'proj_gap', 'Other Models');
    _setSortHdr(pxHdr, 'price', showBid ? 'At my bid' : 'Fill now');
    _setSortHdr(fairHdr, 'fair', 'Antigravity %');
    _setSortHdr(edgeHdr, 'edge', showBid ? 'Edge (at my bid)' : 'Edge (fill now)');
    _setSortHdr(pinHdr, 'pin_edge', 'Codex');
    _setSortHdr(liqHdr, 'liquidity', 'Claude');
  } else if (isCodex) {
    if (bannerTxt) bannerTxt.textContent = 'Main lines only · Ask plus full fee · Estimated gaps have not been validated.';
    if (scanBtn) scanBtn.classList.add('hidden');
    if (bestBtn) bestBtn.classList.add('hidden');
    _setSortHdr(titleHdr, 'start', `Market / Start (${allPlays.length})`);
    _setSortHdr(projHdr, 'proj_gap', 'Other Models');
    _setSortHdr(pxHdr, 'price', 'Ask + fee');
    _setSortHdr(fairHdr, 'fair', 'Codex %');
    _setSortHdr(edgeHdr, 'edge', 'Gap (pp)');
    _setSortHdr(pinHdr, 'pin_edge', 'Antigravity');
    _setSortHdr(liqHdr, 'liquidity', 'Claude');
  } else if (isClaude) {
    const fairAges = Object.entries((CLAUDE && CLAUDE.sports) || {}).filter(([s]) => cvAnchored(s)).map(([, v]) => Math.round((Date.now() - Date.parse(v.quotes_utc)) / 60000)).filter(Number.isFinite);
    const oldest = fairAges.length ? Math.max(...fairAges) : null;
    if (bannerTxt) bannerTxt.innerHTML = `<b>Claude</b> &mdash; Edge = Our model % &minus; Polymarket <b>${showBid ? 'At my bid ($0 fee)' : 'Fill now (Ask + fee)'}</b>. Click a column header to sort or a row to trade.` +
      (oldest == null ? '' : ` <span class="${oldest > CV_MAX_AGE_MIN ? 'warn' : 'sub'}">Fair price ${oldest}m old${oldest > CV_MAX_AGE_MIN ? ', waiting for a refresh' : ''}.</span>`);
    if (scanBtn) scanBtn.classList.add('hidden');
    if (bestBtn) bestBtn.classList.add('hidden');
    _setSortHdr(titleHdr, 'start', `Play / Start (${allPlays.length})`);
    _setSortHdr(projHdr, 'proj_gap', 'Our projection');
    _setSortHdr(pxHdr, 'price', showBid ? 'At my bid' : 'Fill now');
    _setSortHdr(fairHdr, 'fair', 'Fair %');
    _setSortHdr(edgeHdr, 'edge', showBid ? 'Edge (at my bid)' : 'Edge (fill now)');
    _setSortHdr(pinHdr, 'pin_edge', 'Max to pay');
    _setSortHdr(liqHdr, 'liquidity', '2nd opinion');
  } else if (isBooks) {
    const meta = DATA.book_edge_meta || {};
    const byS = meta.by_sport || {};
    const hasDirect = Object.values(byS).some(v => v && (Number(v.pinnacle_direct_plays || 0) > 0 || String(v.source || '').includes('pinnacle_direct')));
    const pinTsList = Object.values(byS).map(v => v && v.pinnacle_fetched_utc).filter(Boolean).sort();
    const latestPinTs = pinTsList.length ? pinTsList[pinTsList.length - 1] : meta.generated_utc;
    const tsTxt = latestPinTs ? ` &bull; ${hasDirect ? 'Direct Pinnacle Live' : 'Scanned'} ${String(latestPinTs).slice(11,16)} UTC` : '';
    const scopeTxt = (!BEST_ONLY && pinOnlyBooks.length) ? `Direct Pinnacle (${pinOnlyBooks.length})` : `All sportsbooks (${bookListRaw.length})`;
    if (bannerTxt) bannerTxt.innerHTML = `<b>Pinnacle Edge (No Model &mdash; API Credits Paused)</b> &mdash; ${scopeTxt}${tsTxt}. Edge = Fair % &minus; ${showBid ? 'Bid' : 'Fill Now'}.`;
    if (scanBtn) scanBtn.classList.toggle('hidden', Boolean(window.__STATIC_OVERVIEW__));
    if (bestBtn) {
      bestBtn.classList.remove('hidden');
      bestBtn.innerHTML = BEST_ONLY ? '&#10003; Showing All Books' : '+ Include Other Books';
    }
    _setSortHdr(titleHdr, 'start', 'Play / Start');
    _setSortHdr(projHdr, 'proj_gap', 'Line / Ref');
    _setSortHdr(pxHdr, 'price', showBid ? 'At my bid' : 'Fill now');
    _setSortHdr(fairHdr, 'fair', (!BEST_ONLY && pinOnlyBooks.length) ? 'Pin %' : 'Book %');
    _setSortHdr(edgeHdr, 'edge', showBid ? 'Edge (at my bid)' : 'Edge (fill now)');
    _setSortHdr(pinHdr, 'pin_edge', 'Rev Arb');
    _setSortHdr(liqHdr, 'liquidity', 'Liquidity');
  } else {
    if (bannerTxt) {
      bannerTxt.innerHTML = `<b>Antigravity</b> &mdash; Edge = Antigravity Win % &minus; <b>${showBid ? 'At my bid ($0 fee)' : 'Fill now (Ask + fee)'}</b>. Click any column header to sort or any row for full math.`;
    }
    if (scanBtn) scanBtn.classList.add('hidden');
    if (bestBtn) bestBtn.classList.add('hidden');
    _setSortHdr(titleHdr, 'start', `Play / Start (${allPlays.length})`);
    _setSortHdr(projHdr, 'proj_gap', 'Projection');
    _setSortHdr(pxHdr, 'price', showBid ? 'At my bid' : 'Fill now');
    _setSortHdr(fairHdr, 'fair', 'Model %');
    _setSortHdr(edgeHdr, 'edge', showBid ? 'Edge (at my bid)' : 'Edge (fill now)');
    _setSortHdr(pinHdr, 'pin_edge', 'Pin Edge');
    _setSortHdr(liqHdr, 'liquidity', 'Liquidity');
  }

  // Clean single-row Sport Pills
  const sportDefs = [
    ['ALL', 'All', allPlays.length],
    ['NFL', (isBooks || isClaude || isSlateMode) ? 'NFL' : 'NFL (Games + Props)', allPlays.filter(p => p.sport === 'NFL' || p.sport === 'NFL_PROPS').length],
    ['NBA', 'NBA', allPlays.filter(p => p.sport === 'NBA').length],
    ['NHL', 'NHL', allPlays.filter(p => p.sport === 'NHL').length],
    ['NCAAB', 'NCAAB', allPlays.filter(p => p.sport === 'NCAAB').length],
  ];
  const nCfb = allPlays.filter(p => p.sport === 'NCAAF').length;
  if (nCfb || CUR_BV_SPORT === 'NCAAF') sportDefs.push(['NCAAF', 'College FB', nCfb]);
  document.getElementById('sport-hub-tabs').innerHTML = sportDefs.map(([k, lbl, cnt]) =>
    `<button class="sp-btn ${k===CUR_BV_SPORT?'active':''}" onclick="setBvSport('${k}')">${lbl} <span style="opacity:.7;">(${cnt})</span></button>`
  ).join('');

  // Populate Day filter dropdown with Today / Tomorrow / Weekday labels
  const dateSel = document.getElementById('bv-date');
  const sportFilteredBase = [...allPlays].filter(p => _matchesSport(p, CUR_BV_SPORT));
  const nowEt = new Date(Date.now() - 5 * 3600 * 1000);
  const todayStr = nowEt.toISOString().slice(0, 10);
  const tmrwStr = new Date(nowEt.getTime() + 86400 * 1000).toISOString().slice(0, 10);
  const fmtDayLbl = d => {
    if (!d) return 'TBD';
    const dtObj = new Date(d + 'T12:00:00Z');
    const wd = isNaN(dtObj.getTime()) ? '' : dtObj.toLocaleDateString('en-US', { weekday: 'short', timeZone: 'UTC' });
    const mmdd = d.slice(5).replace('-', '/');
    if (d === todayStr) return `Today (${mmdd})`;
    if (d === tmrwStr) return `Tomorrow (${mmdd})`;
    return `${wd} ${mmdd}`;
  };
  if (dateSel) {
    const prevDate = dateSel.value || 'ALL';
    const countsByDate = {};
    sportFilteredBase.forEach(p => {
      const d = String(p.event_date || '').slice(0, 10);
      if (d) countsByDate[d] = (countsByDate[d] || 0) + 1;
    });
    const dates = Object.keys(countsByDate).sort();
    dateSel.innerHTML = `<option value="ALL">All Days (${sportFilteredBase.length})</option>` +
      dates.map(d => `<option value="${d}">${fmtDayLbl(d)} (${countsByDate[d]})</option>`).join('');
    dateSel.value = (prevDate !== 'ALL' && countsByDate[prevDate]) ? prevDate : 'ALL';
  }
  const dateFilter = dateSel ? dateSel.value : 'ALL';
  const searchQ = (document.getElementById('bv-search')?.value || '').trim().toLowerCase();

  // Reconciled 1-decimal math: displayed Model % minus displayed Price ALWAYS equals displayed Edge!
  const _r1 = x => Math.round(x * 10) / 10;
  const _fairFor = p => isBooks
    ? Number(p.book_fair_prob || p.combined_prob || 0.5)
    : Number(p.raw_model_prob || p.model_prob || p.combined_prob || 0.5);
  const _pxFor = p => {
    const ask = Number(p.price_paid || 0.5);
    const net = Number(p.net_effective_cost || p.effective_cost || ask);
    const mkr = Number(p.maker_bid_price || ask);
    return showBid ? mkr : net;
  };
  const _rowMetrics = p => {
    const fairP = _fairFor(p);
    const execPx = _pxFor(p);
    const fairDisp = _r1(fairP * 100);
    const pxDisp = _r1(execPx * 100);
    const edgeDisp = _r1(fairDisp - pxDisp);
    const pinRaw = p.pinnacle_prob != null ? Number(p.pinnacle_prob) : (p.sharp_prob != null ? Number(p.sharp_prob) : null);
    const pinDisp = pinRaw != null ? _r1(pinRaw * 100) : null;
    const pinEdgeDisp = isBooks
      ? (showBid ? (p.reverse_maker_arb_cents != null ? _r1(Number(p.reverse_maker_arb_cents)) : null) : (p.reverse_arb_edge_cents != null ? _r1(Number(p.reverse_arb_edge_cents)) : null))
      : (pinDisp != null ? _r1(pinDisp - pxDisp) : null);
    const liqVal = p.market_volume_usd != null ? Number(p.market_volume_usd) : Number(p.top3_book_depth_usd || 0);
    const projGap = p.proj_gap != null ? Number(p.proj_gap) : null;
    const startKey = String(p.start_time || (p.event_date ? p.event_date + 'T23:59:59Z' : '9999'));
    if (isClaude) {
      const secDisp = p.second_prob != null ? _r1(p.second_prob * 100) : null;
      return { fairP, execPx, fairDisp, pxDisp, edgeDisp, pinRaw, pinDisp, pinEdgeDisp: p.max_price != null ? _r1(p.max_price * 100) : null,
        liqVal: secDisp != null ? _r1(secDisp - pxDisp) : null, secDisp, evPct: execPx > 0 ? 100 * (fairP - execPx) / execPx : null, projGap, startKey };
    }
    if (isSlateMode) {
      const slCol6 = isCombined
        ? projGap
        : (isAntigravity ? (p.p_cx != null ? _r1(p.p_cx * 100) : null) : (p.p_ag != null ? _r1(p.p_ag * 100) : null));
      const slCol7 = isCombined
        ? (p.agree_count != null ? Number(p.agree_count) : null)
        : (p.p_cl != null ? _r1(p.p_cl * 100) : null);
      return { fairP, execPx, fairDisp, pxDisp, edgeDisp, pinRaw, pinDisp, pinEdgeDisp: slCol6, liqVal: slCol7, projGap, startKey };
    }
    return { fairP, execPx, fairDisp, pxDisp, edgeDisp, pinRaw, pinDisp, pinEdgeDisp, liqVal, projGap, startKey };
  };

  let list = sportFilteredBase;
  if (dateFilter && dateFilter !== 'ALL') {
    list = list.filter(p => String(p.event_date || '').slice(0, 10) === dateFilter);
  }
  if (MIN_EDGE > 0) {
    list = list.filter(p => _rowMetrics(p).edgeDisp >= MIN_EDGE - 1e-9);
  }
  if (searchQ) {
    list = list.filter(p => `${p.selection||''} ${p.matchup||''} ${p.sport||''} ${p.book_label||''} ${p.pregame_notes||''} ${p.proj_display||''}`.toLowerCase().includes(searchQ));
  }

  const _cmpNumNullLast = (va, vb, asc) => {
    const na = (va == null || Number.isNaN(va));
    const nb = (vb == null || Number.isNaN(vb));
    if (na && nb) return 0;
    if (na) return 1;
    if (nb) return -1;
    return asc ? (va - vb) : (vb - va);
  };
  const asc = (SORT_DIR === 'asc');
  list.sort((a, b) => {
    const ma = _rowMetrics(a), mb = _rowMetrics(b);
    let c = 0;
    if (SORT_COL === 'start') {
      c = asc ? ma.startKey.localeCompare(mb.startKey) : mb.startKey.localeCompare(ma.startKey);
    } else if (SORT_COL === 'proj_gap') {
      c = _cmpNumNullLast(ma.projGap, mb.projGap, asc);
    } else if (SORT_COL === 'price') {
      c = _cmpNumNullLast(ma.pxDisp, mb.pxDisp, asc);
    } else if (SORT_COL === 'fair') {
      c = _cmpNumNullLast(ma.fairDisp, mb.fairDisp, asc);
    } else if (SORT_COL === 'pin_edge') {
      c = _cmpNumNullLast(ma.pinEdgeDisp, mb.pinEdgeDisp, asc);
    } else if (SORT_COL === 'liquidity') {
      c = _cmpNumNullLast(ma.liqVal, mb.liqVal, asc);
    } else {
      c = _cmpNumNullLast(ma.edgeDisp, mb.edgeDisp, asc);
    }
    if (c !== 0) return c;
    return _cmpNumNullLast(ma.edgeDisp, mb.edgeDisp, false);
  });

  LAST_VISIBLE = list;
  const shown = list.slice(0, BOARD_LIMIT);
  const _fmtK = (v) => v >= 1000 ? `$${(v/1000).toFixed(1)}k` : `$${Math.round(v)}`;
  const _fmtStart = (p) => {
    const st = String(p.start_time || '');
    if (st && st.includes('T')) {
      const dt = new Date(st);
      if (!isNaN(dt.getTime())) {
        return dt.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit', hour12: true });
      }
    }
    return '';
  };

  const _renderClaudeRow = (p, m) => {
    const inSlip = _slipHasSide(p.market_slug, p.side) && (CUSTOM_PLAYS[p.market_slug] || {}).source === 'claude';
    const stTxt = _fmtStart(p), gap = m.projGap;
    const projHtml = p.proj_vs_line ? `<div class="pk-proj" title="Our own model&#39;s projection against the market line"><div class="pk-proj-main">${escHtml(p.proj_vs_line)}</div>
        <div class="pk-proj-gap ${gap >= 0 ? 'pos' : 'neg'}">&middot; ${gap >= 0 ? '+' : ''}${gap.toFixed(1)}</div></div>` : `<div class="pk-proj"><div class="pk-proj-main" style="color:var(--dim);">&mdash;</div></div>`;
    const ageS = Math.max(0, Math.round((Date.now() - Date.parse(p.snapshot_utc)) / 1000));
    const freshSub = !Number.isFinite(ageS) ? '' : (p.live_quote_utc && ageS < 180) ? `<div class="pk-tiny pos" title="Live Polymarket price checked ${escHtml(p.live_quote_utc)}">Live ${ageS < 60 ? ageS + 's' : Math.round(ageS / 60) + 'm'}</div>`
      : (ageS >= 600 ? `<div class="pk-tiny warn" title="Polymarket price checked ${escHtml(p.snapshot_utc)} — stale quote">Stale ${ageS >= 3600 ? (ageS / 3600).toFixed(1).replace('.0', '') + 'h' : Math.round(ageS / 60) + 'm'}</div>`
        : `<div class="pk-tiny" title="Polymarket price checked ${escHtml(p.snapshot_utc)}">${Math.round(ageS / 60)}m ago</div>`);
    const canPay = p.price_paid <= p.max_price + 1e-9;
    const secCls = m.liqVal == null ? '' : (m.liqVal > 0 ? 'pos' : 'neg');
    return `<div class="pick-row ${inSlip ? 'selected' : ''}" data-slug="${p.market_slug}" data-side="${p.side}" onclick="openClaudePlay('${p.market_slug}','${p.side}')">
      <div class="pk-main">
        <div class="pk-title">${cvPill(p)} <span>${escHtml(p.selection)}</span> ${cvTags(p)}</div>
        <div class="pk-sub">${escHtml(p.matchup)} &bull; ${p.sport} &bull; ${(p.event_date || '').slice(5)}${stTxt ? ' ' + escHtml(stTxt) : ''}</div>
      </div>
      ${projHtml}
      <div class="pk-cell"><div class="pk-big blue">${m.pxDisp.toFixed(1)}&cent;</div>${freshSub}</div>
      <div class="pk-cell" title="${p.anchored ? 'Pinnacle fair price' : 'Our model, not proven'}, read ${p.fair_age_min} min ago"><div class="pk-big">${m.fairDisp.toFixed(1)}%</div><div class="pk-tiny ${p.stale ? 'warn' : ''}"><span class="cv-lbl">fair &middot; </span>${p.anchored ? 'Pin' : 'model'} ${p.fair_age_min}m</div></div>
      <div class="pk-cell" title="${m.fairDisp.toFixed(1)}% minus ${m.pxDisp.toFixed(1)}¢ (${showBid ? 'at my bid, if it fills' : 'fill now, fee included'})">
        <div class="pk-big ${m.edgeDisp < 0 ? 'neg' : (p.anchored && !p.stale ? 'pos' : 'warn')}">${m.edgeDisp >= 0 ? '+' : ''}${m.edgeDisp.toFixed(1)}%</div>
        <div class="pk-tiny">EV ${m.evPct == null ? '–' : (m.evPct >= 0 ? '+' : '') + m.evPct.toFixed(1) + '%'}</div>
      </div>
      <div class="pk-cell" title="Highest ask that still leaves 1 cent of edge after the fee"><div class="pk-big ${canPay ? 'pos' : ''}" style="${canPay ? '' : 'color:var(--dim);'}">${m.pinEdgeDisp == null ? '&mdash;' : m.pinEdgeDisp.toFixed(1) + '&cent;'}</div><div class="pk-tiny"><span class="cv-lbl">max &middot; </span>ask ${(100 * p.price_paid).toFixed(1)}&cent;</div></div>
      <div class="pk-cell" title="${p.second_label === 'Pinnacle' ? 'Pinnacle fair price' : 'Our own model, shown for comparison only'}"><div style="font-size:12.5px;font-weight:700;color:#e2e8f0;">${m.secDisp == null ? '&mdash;' : m.secDisp.toFixed(1) + '%'}</div><div class="pk-tiny ${secCls}">${escHtml(p.second_label)}</div></div>
      <div><button class="bet-btn ${inSlip ? 'added' : ''}" onclick="claudeToSlip('${p.market_slug}','${p.side}',event)">${inSlip ? '✓ Added' : '+ Bet'}</button></div>
    </div>`;
  };

  const _renderSlateRow = (p, m) => {
    const inSlip = _slipHasSide(p.market_slug, p.side);
    const stTxt = _fmtStart(p);
    const wideSpread = p.proj_gap != null && Number(p.proj_gap) > 8.0;
    const badgeHtml = isCombined
      ? (p.agree_count === 3
          ? (wideSpread
              ? `<span class="badge b-warn" title="All 3 models see +EV, but disagree by ${Number(p.proj_gap).toFixed(1)} pp">3/3 +EV</span>`
              : `<span class="badge b-ap" title="All 3 models within ${p.proj_gap != null ? Number(p.proj_gap).toFixed(1) : '8'} pp">3/3 Agree</span>`)
          : (p.agree_count === 2
              ? (wideSpread ? `<span class="badge b-mod">2/3 +EV</span>` : `<span class="badge b-sharp">2/3 Agree</span>`)
              : `<span class="badge b-mod">1/3 Mesh</span>`))
      : (isAntigravity
          ? (m.edgeDisp >= 3 ? `<span class="badge b-gold">&#9733; Antigravity +EV</span>` : `<span class="badge b-ap">Antigravity</span>`)
          : `<span class="badge b-mod">Ask + full fee gap ${(100 * codexAskGap(p)).toFixed(1)} pp</span>`);
    const col6Html = isCombined
      ? `<div class="pk-cell" title="Max minus min model probability across Antigravity, Claude, and Codex"><div class="pk-big ${p.proj_gap != null && p.proj_gap > 8 ? 'warn' : ''}">${p.proj_gap != null ? p.proj_gap.toFixed(1) + 'pp' : '&mdash;'}</div><div class="pk-tiny">spread</div></div>`
      : (isAntigravity
          ? `<div class="pk-cell"><div class="pk-big">${p.p_cx != null ? (p.p_cx * 100).toFixed(1) + '%' : '&mdash;'}</div><div class="pk-tiny">Codex</div></div>`
          : `<div class="pk-cell"><div class="pk-big">${p.p_ag != null ? (p.p_ag * 100).toFixed(1) + '%' : '&mdash;'}</div><div class="pk-tiny">Antigravity</div></div>`);
    const col7Html = isCombined
      ? `<div class="pk-cell"><div style="font-size:12.5px;font-weight:700;color:${p.agree_count===3 && !wideSpread?'var(--mint)':'#e2e8f0'};">${p.agree_count}/3 +EV</div><div class="pk-tiny">equal 1/3</div></div>`
      : `<div class="pk-cell"><div style="font-size:12.5px;font-weight:700;color:#e2e8f0;">${p.p_cl != null ? (p.p_cl * 100).toFixed(1) + '%' : '&mdash;'}</div><div class="pk-tiny">Claude</div></div>`;
    const ageS = Math.max(0, Math.round((Date.now() - Date.parse(p.snapshot_utc || '')) / 1000));
    const freshSub = !Number.isFinite(ageS)
      ? ''
      : (ageS < 180
          ? `<div class="pk-tiny pos" title="Live quote checked ${escHtml(p.snapshot_utc || '')}">Live ${ageS < 60 ? ageS + 's' : Math.round(ageS / 60) + 'm'}</div>`
          : (ageS >= 600
              ? `<div class="pk-tiny warn" title="Quote checked ${escHtml(p.snapshot_utc || '')} — stale quote">Stale ${ageS >= 3600 ? (ageS / 3600).toFixed(1).replace('.0', '') + 'h' : Math.round(ageS / 60) + 'm'}</div>`
              : `<div class="pk-tiny" title="Quote checked ${escHtml(p.snapshot_utc || '')}">${Math.round(ageS / 60)}m ago</div>`));
    return `<div class="pick-row ${inSlip ? 'selected' : ''}" data-slug="${escHtml(p.market_slug)}" data-side="${p.side}" onclick="showTab('trade');loadTradeBook('${escHtml(p.market_slug)}','${p.side}')">
      <div class="pk-main">
        <div class="pk-title">${badgeHtml} <span>${escHtml(p.selection)}</span>${p.lineup_check ? ' ' + _sportCheckBadge(p, false) : ''}</div>
        <div class="pk-sub">${escHtml(p.matchup)} &bull; ${escHtml(p.sport)} &bull; ${(p.event_date || '').slice(5)}${stTxt ? ' ' + escHtml(stTxt) : ''}</div>
      </div>
      <div class="pk-proj"><div class="pk-proj-main" style="font-size:12px;">${escHtml(p.proj_vs_line || '—')}</div></div>
      <div class="pk-cell"><div class="pk-big blue">${m.pxDisp.toFixed(1)}&cent;</div>${freshSub}</div>
      <div class="pk-cell"><div class="pk-big">${m.fairDisp.toFixed(1)}%</div><div class="pk-tiny">${isCombined ? '1/3 mesh' : (isAntigravity ? 'Antigravity' : 'Codex')}</div></div>
      <div class="pk-cell"><div class="pk-big ${isCodex ? '' : m.edgeDisp >= 0 ? 'pos' : 'neg'}">${m.edgeDisp >= 0 ? '+' : ''}${m.edgeDisp.toFixed(1)}${isCodex ? ' pp' : '%'}</div></div>
      ${col6Html}
      ${col7Html}
      <div><button class="bet-btn ${inSlip ? 'added' : ''}" onclick="slateToSlip('${escHtml(p.market_slug)}','${p.side}','${CUR_DESK_MODE}',event)">${inSlip ? '✓ Added' : '+ Bet'}</button></div>
    </div>`;
  };

  const _renderRow = (p) => {
    const m = _rowMetrics(p);
    if (isClaude) return _renderClaudeRow(p, m);
    if (isSlateMode) return _renderSlateRow(p, m);
    const inSlip = _slipHasSide(p.market_slug, p.side);
    const fillP = p.maker_fill_prob != null ? Number(p.maker_fill_prob) : null;
    const fillPct = fillP != null ? Math.round(fillP * 100) : null;
    const stTxt = _fmtStart(p);

    // Column 2: Model projection against the line + signed gap (replaces old "Sim 68.3-76.9" text)
    let projHtml = `<div class="pk-proj"><div class="pk-proj-main" style="color:var(--dim);">&mdash;</div></div>`;
    if (!isBooks && p.proj_vs_line) {
      const gap = m.projGap;
      const gapTxt = gap != null ? `${gap >= 0 ? '+' : ''}${gap.toFixed(1)}` : '';
      const gapCls = gap == null ? '' : (gap >= 0 ? 'pos' : 'neg');
      projHtml = `<div class="pk-proj" title="${escHtml(p.proj_display || p.proj_vs_line)}">
        <div class="pk-proj-main">${escHtml(p.proj_vs_line)}</div>
        <div class="pk-proj-gap ${gapCls}">${gapTxt ? '&middot; ' + gapTxt : ''}</div>
      </div>`;
    } else if (isBooks && p.pinnacle_quote_str) {
      projHtml = `<div class="pk-proj"><div class="pk-proj-main">${escHtml(p.pinnacle_quote_str)}</div><div class="pk-tiny">${escHtml(p.book_label || 'Pinnacle')}</div></div>`;
    }

    // Column 6: Pinnacle Edge (reconciled to exact Pin % minus Price) or Rev Arb on Books tab
    let pinHtml = `<div class="pk-cell"><div class="pk-big" style="color:var(--dim);">&mdash;</div></div>`;
    if (isBooks) {
      if (m.pinEdgeDisp != null) {
        pinHtml = `<div class="pk-cell"><div class="pk-big ${m.pinEdgeDisp>=0?'pos':'neg'}">${m.pinEdgeDisp>=0?'+':''}${m.pinEdgeDisp.toFixed(1)}&cent;</div></div>`;
      }
    } else if (m.pinEdgeDisp != null) {
      pinHtml = `<div class="pk-cell" title="${escHtml(p.pinnacle_source||'Pin')} ${m.pinDisp.toFixed(1)}% minus ${m.pxDisp.toFixed(1)}¢">
        <div class="pk-big ${m.pinEdgeDisp>=0?'pos':'neg'}">${m.pinEdgeDisp>=0?'+':''}${m.pinEdgeDisp.toFixed(1)}%</div>
      </div>`;
    } else if (p.pinnacle_line_moved && p.pinnacle_main_line != null) {
      pinHtml = `<div class="pk-cell" title="Pinnacle moved its current main line to ${escHtml(String(p.pinnacle_main_line))} — stale alt edge cleared">
        <div class="pk-tiny warn" style="font-weight:700;">Pin &rarr; ${escHtml(String(p.pinnacle_main_line))}</div>
      </div>`;
    }

    // Live API quote freshness label (green < 3m, muted < 10m, amber >= 10m)
    let freshSub = '';
    const qTs = p.live_quote_utc || p.snapshot_utc || '';
    const qMs = Date.parse(qTs);
    if (Number.isFinite(qMs)) {
      const ageS = Math.max(0, Math.round((Date.now() - qMs) / 1000));
      if (ageS < 180) {
        freshSub = `<div class="pk-tiny pos" title="Live Polymarket US quote checked ${escHtml(qTs)}">Live ${ageS < 60 ? ageS + 's' : Math.round(ageS/60) + 'm'}</div>`;
      } else if (ageS < 600) {
        freshSub = `<div class="pk-tiny" title="Quote checked ${escHtml(qTs)}">${Math.round(ageS/60)}m ago</div>`;
      } else if (ageS < 3600) {
        freshSub = `<div class="pk-tiny warn" title="Quote checked ${escHtml(qTs)} — stale quote">Stale ${Math.round(ageS/60)}m</div>`;
      } else {
        const hrs = (ageS / 3600).toFixed(1).replace('.0', '');
        freshSub = `<div class="pk-tiny warn" title="Quote checked ${escHtml(qTs)} — refreshing in background">Stale ${hrs}h</div>`;
      }
    }

    // Column 7: Liquidity (Vol / Depth + Fill %)
    const volStr = p.market_volume_usd != null ? `Vol ${_fmtK(Number(p.market_volume_usd))}` : (p.top3_book_depth_usd > 0 ? `Dep ${_fmtK(Number(p.top3_book_depth_usd))}` : '—');
    const fillSub = fillPct != null ? `<span class="${fillPct < 35 ? 'neg' : (fillPct < 55 ? 'warn' : 'pos')}">~${fillPct}% fill</span>` : '';
    const liqHtml = `<div class="pk-cell">
      <div style="font-size:12.5px;font-weight:700;color:#e2e8f0;">${volStr}</div>
      <div class="pk-tiny">${fillSub}</div>
    </div>`;

    const execTag = _execTag(p);
    const execCls = execTag === 'TAKE NOW' ? 'b-ap' : (execTag === 'SPLIT 50/50' ? 'b-a' : (execTag === 'LOW FILL' || execTag === 'OLD PRICE' ? 'b-inj' : 'b-sharp'));
    const execBadge = execTag ? `<span class="badge ${execCls}" title="${escHtml(_execWhy(p))}">${escHtml(execTag)}</span>` : '';
    const thinAskBadge = p.thin_ask_warning ? `<span class="badge b-inj" title="Best ask has less than $75 available">THIN ASK</span>` : '';
    const heldTag = p.held_position ? `<span class="badge b-ap">HELD</span>` : '';
    const extraTag = isBooks
      ? `<span class="badge ${p.has_pinnacle?'b-gold':'b-spt'}">${escHtml(p.book_label || 'Book')}</span> ${execBadge} ${thinAskBadge}`
      : `${execBadge} ${thinAskBadge} ${p.lineup_check ? _sportCheckBadge(p, false) : ''}`;
    const btnHtml = `<button class="bet-btn ${inSlip?'added':''}" onclick="toggleSlip('${p.market_slug}', event, '${p.side}')">${inSlip ? '✓ Added' : '+ Bet'}</button>`;

    return `<div class="pick-row ${inSlip?'selected':''}" onclick="openPlayModal('${p.market_slug}')">
      <div class="pk-main">
        <div class="pk-title">${sigPill(p)} <span>${escHtml(cleanSelection(p.selection))}</span> ${extraTag} ${heldTag}</div>
        <div class="pk-sub">${escHtml(p.matchup)} &bull; ${p.sport} &bull; ${(p.event_date||'').slice(5)}${stTxt ? ' ' + escHtml(stTxt) : ''}</div>
      </div>
      ${projHtml}
      <div class="pk-cell">
        <div class="pk-big blue">${m.pxDisp.toFixed(1)}&cent;</div>
        ${freshSub}
      </div>
      <div class="pk-cell">
        <div class="pk-big">${m.fairDisp.toFixed(1)}%</div>
      </div>
      <div class="pk-cell" title="${m.fairDisp.toFixed(1)}% minus ${m.pxDisp.toFixed(1)}¢ = ${m.edgeDisp>=0?'+':''}${m.edgeDisp.toFixed(1)}% (${showBid?'at my bid':'fill now'})">
        <div class="pk-big ${m.edgeDisp>=0?'pos':'neg'}">${m.edgeDisp>=0?'+':''}${m.edgeDisp.toFixed(1)}%</div>
      </div>
      ${pinHtml}
      ${liqHtml}
      <div>${btnHtml}</div>
    </div>`;
  };

  let bodyHtml = '';
  if (!shown.length && isCodex) {
    bodyHtml = `<div style="padding:24px;text-align:center;color:var(--muted)">No Codex forecasts match these filters.
      <button class="qbtn" onclick="setBvScope('ALL')">All main markets (${slateAll.length})</button></div>`;
  } else if (!shown.length && isClaude) {
    const waiting = cvAll.filter(p => p.would_play && p.stale).length, anyEdge = cvAll.filter(p => CV_SCOPES.EDGE[1](p, showBid)).length;
    const why = !CLAUDE || !CLAUDE.sports ? 'The Claude board has not loaded yet.'
      : cvScope !== 'PLAYS' ? 'Nothing matches these filters. Try lowering the Min Edge slider or picking another sport.'
      : waiting ? `<b>${waiting}</b> pick${waiting === 1 ? '' : 's'} would qualify, but the fair price is more than ${CV_MAX_AGE_MIN} minutes old. They come back at the next refresh.`
      : 'No pick beats the Pinnacle fair price by more than 1&cent; after the fee right now.';
    bodyHtml = `<div style="padding:28px;text-align:center;color:var(--muted);">${why}
      <div class="qbtns" style="justify-content:center;margin-top:12px;">${cvScope === 'PLAYS' ? `<button class="qbtn" onclick="setBvScope('EDGE')">Show any edge vs Pinnacle (${anyEdge})</button>` : ''}${cvScope !== 'ALL' ? `<button class="qbtn" onclick="setBvScope('ALL')">Show all markets (${cvAll.length})</button>` : ''}</div></div>`;
  } else if (!shown.length) {
    bodyHtml = isBooks
      ? '<div style="padding:28px;text-align:center;color:var(--muted);">No Pinnacle / sharp plays match this filter (check Min Edge slider or click <b>&#8635; Scan Pinnacle</b>).</div>'
      : '<div style="padding:28px;text-align:center;color:var(--muted);">No model plays match this filter. Try lowering the Min Edge slider or switching to All.</div>';
  } else if (GROUP_BY === 'sport' || GROUP_BY === 'day') {
    const groups = new Map();
    shown.forEach(p => {
      const k = GROUP_BY === 'sport' ? String(p.sport || 'OTHER') : String(p.event_date || '').slice(0, 10);
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(p);
    });
    const keys = [...groups.keys()];
    if (GROUP_BY === 'day') keys.sort();
    bodyHtml = keys.map(k => {
      const rows = groups.get(k);
      const lbl = GROUP_BY === 'day' ? fmtDayLbl(k) : _sportName(k);
      return `<div class="group-hdr"><span>${escHtml(lbl)}</span><span style="opacity:.75;">${rows.length} ${rows.length===1?'play':'plays'}</span></div>` +
        rows.map(_renderRow).join('');
    }).join('');
  } else {
    bodyHtml = shown.map(_renderRow).join('');
  }
  if (isClaude && CV_SCOPES[cvScope][2] && shown.length) {
    const waiting = cvAll.filter(p => p.would_play && p.stale).length;
    const why = waiting ? `<b>${waiting}</b> pick${waiting === 1 ? '' : 's'} would qualify, but the fair price is more than ${CV_MAX_AGE_MIN} minutes old.` : 'Nothing can be bought now for more than 1&cent; under the fair price after the fee.';
    const what = cvScope === 'EDGE' ? 'Showing the closest ones instead, best first. Most only work as a resting bid.' : cvScope === 'PIN' ? 'Showing every NBA and college market instead, closest first. None has an edge at this price.' : 'Showing every market instead, best edge first.';
    const ownN = allPlays.length, ownAgree = allPlays.filter(p => showBid ? p.pin_agrees : p.pin_take_agrees).length, ownNoPin = allPlays.filter(p => p.no_pin).length;
    const mt = (CLAUDE && CLAUDE.market_test) || {};
    const past = ['NFL', 'NBA', 'NHL', 'NCAAB', 'NCAAF'].map(k => { const r = (mt[k] || {}).polymarket; return r ? `${k === 'NCAAB' ? 'College' : k === 'NCAAF' ? 'College FB' : k} <b class="${r.roi_pct >= 0 ? 'pos' : 'neg'}">${r.roi_pct >= 0 ? '+' : '&minus;'}${Math.abs(r.roi_pct).toFixed(1)}%</b>` : ''; }).filter(Boolean).join(' &middot; ');
    const head = cvScope === 'OWNALL' ? `<b>Our model vs the live Polymarket price</b>, every market (${ownN}).` : `<b>Model picks vs the live Polymarket price:</b> <b>${ownN}</b> market${ownN === 1 ? '' : 's'} where our projection beats ${showBid ? 'your bid' : 'the price after the fee'} by 3&cent; or more.`;
    const msg = cvScope !== 'PLAYS' && CV_SCOPES[cvScope][2]
      ? `${head} Unproven: buying every model edge on past Polymarket prices returned ${past || 'no better than break-even'}. Pinnacle (free second opinion, where it has a line) agrees on <b>${ownAgree}</b>; <b>${ownNoPin}</b> have no Pinnacle line.`
      : `<b>No plays to buy right now.</b> ${why} ${what}`;
    bodyHtml = `<div id="cv-noplays" style="padding:10px 14px;border-bottom:1px solid var(--border);color:var(--amber, #f59e0b);font-size:12.5px;">${msg}</div>` + bodyHtml;
  }
  document.getElementById('picks-list').innerHTML = bodyHtml;

  const sm = document.getElementById('show-more-bar');
  if (list.length > shown.length) {
    sm.classList.remove('hidden');
    sm.innerHTML = `<span>Showing top <b>${shown.length}</b> of <b>${list.length}</b> plays</span>
      <div class="qbtns"><button class="qbtn" onclick="showMorePlays(8)">Show 8 More</button><button class="qbtn" onclick="showMorePlays(999)">Show All (${list.length})</button></div>`;
  } else sm.classList.add('hidden');

  renderBetSlip();
}

function openPlayModal(slug) {
  const p = _getPlayBySlug(slug);
  if (!p) return;
  const isBook = p.source === 'book_edge';
  const mkrPx = Number(p.maker_bid_price || p.price_paid || 0.5);
  const askPx = Number(p.price_paid || 0.5);
  const eff = Number(p.effective_cost || askPx);
  const netEff = Number(p.net_effective_cost || eff);
  const feeC = Number(p.gross_fee_cents != null ? p.gross_fee_cents : (eff - askPx) * 100);
  const netFeeC = Number(p.net_fee_cents != null ? p.net_fee_cents : feeC);
  const netTkrEv = Number(p.net_taker_ev_pct != null ? p.net_taker_ev_pct : (p.fee_adj_ev_pct || 0));
  const rebPct = Number(p.api_rebate_pct || 0);
  const recStyle = p.exec_style || 'split';
  const fairP = isBook ? Number(p.book_fair_prob || p.combined_prob || 0.5) : Number(p.raw_model_prob || p.model_prob || p.combined_prob || 0.5);
  const _r1 = x => Math.round(x * 10) / 10;
  const fairDisp = _r1(fairP * 100);
  const mkrDisp = _r1(mkrPx * 100);
  const netDisp = _r1(netEff * 100);
  const netAskEdgePts = _r1(fairDisp - netDisp);
  const netAskRoi = netEff > 0 ? ((fairP - netEff) / netEff) * 100 : 0;
  const grossAskRoi = eff > 0 ? ((fairP - eff) / eff) * 100 : 0;
  const mkrEdgePts = _r1(fairDisp - mkrDisp);
  const mkrRoi = mkrPx > 0 ? ((fairP - mkrPx) / mkrPx) * 100 : 0;
  const fillP = p.maker_fill_prob != null ? Number(p.maker_fill_prob) : null;
  const fillAdjRoi = fillP != null ? (fillP * mkrRoi) : null;
  const acctOk = Boolean(DATA?.account?.connected);
  const initPx = recStyle === 'ioc' ? askPx : (recStyle === 'split' ? (0.5 * askPx + 0.5 * mkrPx) : mkrPx);
  const qty = Math.max(1, Math.floor(75 / Math.max(0.01, initPx)));
  document.getElementById('m-badges').innerHTML = `${sigPill(p)} <span class="badge b-spt">${p.sport} &bull; ${p.market_type||''}</span>${isBook ? ' <span class="badge b-sharp">ZERO MODEL</span>' : ' <span class="badge b-mod">PURE MODEL</span>'}${_execTag(p) ? ` <span class="badge ${_execTag(p)==='TAKE NOW'?'b-ap':(_execTag(p)==='SPLIT 50/50'?'b-a':(_execTag(p)==='LOW FILL'?'b-inj':'b-sharp'))}">${escHtml(_execTag(p))}</span>` : ''}`;
  document.getElementById('m-title').textContent = `${cleanSelection(p.selection)} — ${p.matchup}`;
  document.getElementById('m-sub').textContent = `Checked ${p.snapshot_utc||''} • ${p.side==='YES'?'bestAsk (YES)':'1 − bestBid (NO)'} • ${p.market_slug}`;
  const orderBox = acctOk ? `<div class="m-box" style="border-color:rgba(34,197,94,0.4);display:grid;gap:8px;">
    <div class="bar-row"><b class="pos">Quick Single Order (Manual Click Only)</b><span class="sub">${DATA.trading_armed?'Manual Ticket (Auto-Trade OFF)':'Read-Only (Auto-Trade OFF)'}</span></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
      <label style="font-size:11.5px;">Price $ <input id="so-px" type="number" step="${p.tick||0.01}" min="0.01" max="0.99" value="${(recStyle==='ioc'?askPx:mkrPx).toFixed(2)}" style="width:72px;"/></label>
      <label style="font-size:11.5px;">Qty <input id="so-qty" type="number" step="1" min="1" value="${qty}" style="width:70px;"/></label>
      <select id="so-style">
        <option value="split"${recStyle==='split'?' selected':''}>Split 50/50 (IOC + $0 Maker)</option>
        <option value="maker"${recStyle==='maker'?' selected':''}>Maker ($0 fee)</option>
        <option value="ioc"${recStyle==='ioc'?' selected':''}>Instant (IOC${rebPct>0?' • '+rebPct+'% Rebate':''})</option>
      </select>
      <button class="btn-primary" style="margin-left:auto;padding:7px 12px;" onclick="previewSingleOrder('${p.market_slug}','${p.side}')">Preview &rarr;</button>
    </div></div>` : '';
  const uncTxt = (!isBook && p.model_uncertainty != null)
    ? ` &bull; &plusmn;${(Number(p.model_uncertainty)*100).toFixed(1)}%${p.prob_edge_pos != null ? ` (P(+edge) ${(Number(p.prob_edge_pos)*100).toFixed(0)}%)` : ''}`
    : '';
  const fairSub = isBook
    ? `${p.pinnacle_quote_str ? 'Raw Pin ' + escHtml(p.pinnacle_quote_str) : escHtml(p.book_label || 'Pinnacle')}${p.consensus_prob!=null && p.has_pinnacle ? ' • Consensus ' + (p.consensus_prob*100).toFixed(1) + '%' : ''}`
    : `${escHtml(p.model_version || 'Prediction Model')}${uncTxt}`;
  const execBox = _execTag(p)
    ? `<div class="m-box" style="border-color:${_execTag(p)==='TAKE NOW'?'rgba(34,197,94,0.45)':(_execTag(p)==='SPLIT 50/50'?'rgba(56,189,248,0.45)':(_execTag(p)==='LOW FILL'?'rgba(239,68,68,0.5)':'rgba(99,102,241,0.45)'))};">
         <b>Smart Execution Advisor: <span class="${_execTag(p)==='TAKE NOW'?'pos':(_execTag(p)==='SPLIT 50/50'?'blue':(_execTag(p)==='LOW FILL'?'neg':'warn'))}">${escHtml(_execTag(p))}</span></b>
         <div style="color:var(--muted);margin-top:4px;">${escHtml(_execWhy(p))}</div>
       </div>`
    : '';
  const revBox = (isBook && p.pinnacle_quote_str)
    ? `<div class="m-box" style="border-color:rgba(56,189,248,0.35);"><b>Raw Two-Way Pinnacle Line &amp; Reverse Check:</b>
       <div style="color:var(--muted);margin-top:4px;">Pinnacle Raw: <b>${escHtml(p.pinnacle_quote_str)}</b> &bull; Power-Devigged Fair: <b>${fairDisp.toFixed(1)}% (${probToAmerican(fairP)})</b>${p.pinnacle_reverse_arb_ceiling!=null ? ` &bull; Reverse-Line Arb Ceiling: <b>${(Number(p.pinnacle_reverse_arb_ceiling)*100).toFixed(1)}c</b> (${p.reverse_arb_edge_cents>0?'<span class="pos">BEATS REVERSE +'+Number(p.reverse_arb_edge_cents).toFixed(1)+'c</span>':'Taker '+Number(p.reverse_arb_edge_cents||0).toFixed(1)+'c'})` : ''}</div></div>`
    : '';
  const pinBox = (!isBook && p.pinnacle_prob != null)
    ? `<div class="m-box" style="border-color:rgba(234,179,8,0.35);"><b>Separate ${escHtml(p.pinnacle_source||'Pinnacle')} Check (Not Blended Into Model EV):</b>
       <div style="color:var(--muted);margin-top:4px;">${escHtml(p.pinnacle_source||'Pinnacle')}${p.pinnacle_quote_str ? ' Raw <b>' + escHtml(p.pinnacle_quote_str) + '</b> &rarr;' : ''} Fair <b>${_r1(Number(p.pinnacle_prob)*100).toFixed(1)}%</b> (${probToAmerican(Number(p.pinnacle_prob))}) &bull; Pin Edge vs Bid <b class="${(_r1(_r1(Number(p.pinnacle_prob)*100)-mkrDisp))>=0?'pos':'neg'}">${fmtPct(_r1(_r1(Number(p.pinnacle_prob)*100)-mkrDisp))}</b> &bull; vs Fill Now <b class="${(_r1(_r1(Number(p.pinnacle_prob)*100)-netDisp))>=0?'pos':'neg'}">${fmtPct(_r1(_r1(Number(p.pinnacle_prob)*100)-netDisp))}</b></div></div>`
    : '';
  const volLine = p.market_volume_usd != null ? `Vol <b>$${Math.round(Number(p.market_volume_usd)).toLocaleString()}</b>` : `Depth <b>$${Math.round(p.top3_book_depth_usd||0).toLocaleString()}</b>`;
  const oiLine = p.open_interest_usd != null ? ` &bull; OI $${Math.round(Number(p.open_interest_usd)).toLocaleString()}` : '';
  const askSzLine = p.top_ask_usd != null ? `Best Ask <b>$${Math.round(Number(p.top_ask_usd)).toLocaleString()}</b>` : `Top-3 $${Math.round(p.top3_book_depth_usd||0).toLocaleString()}`;
  const qLine = p.is_front_of_queue ? '#1 Queue ($0 ahead)' : (p.effective_queue_ahead_usd != null ? `Queue $${Math.round(Number(p.effective_queue_ahead_usd)).toLocaleString()}` : '');
  const projBox = (!isBook && (p.proj_display || p.proj_score))
    ? `<div class="m-box" style="border-color:rgba(56,189,248,0.35);"><b>Model Projection vs Line:</b> <span class="pos" style="font-weight:800;margin-left:4px;">${escHtml(p.proj_display || p.proj_score)}</span>${p.proj_score ? ` <span style="color:var(--muted);">&bull; Sim ${escHtml(p.proj_score)}</span>` : ''}</div>`
    : '';
  document.getElementById('m-body').innerHTML = `
    ${execBox}
    ${projBox}
    <div class="m-box"><b>${isBook ? 'Pinnacle vs. Polymarket Edge (No Model):' : 'Pure Model Edge Math:'}</b><div style="color:var(--muted);margin-top:4px;">${escHtml(p.reason||'')}</div></div>
    ${revBox}
    ${pinBox}
    ${!isBook && p.pregame_notes ? `<div class="m-box" style="border-color:rgba(56,189,248,0.35);"><b>Live Pre-Game Intel:</b><div style="margin-top:3px;">${escHtml(p.pregame_notes)}</div></div>` : ''}
    <div class="m-grid">
      <div class="m-box"><div class="kpi-l">${isBook ? 'Pinnacle / Book Fair' : 'Model Win %'}</div><div class="kpi-v pos" style="font-size:18px;">${fairDisp.toFixed(1)}%</div><div class="kpi-s">${fairSub} (${probToAmerican(fairP)})</div></div>
      <div class="m-box"><div class="kpi-l">Fill Now (Ask + ${rebPct}% Rebate Net Fee)</div><div class="kpi-v" style="font-size:18px;">${netDisp.toFixed(1)}c</div><div class="kpi-s">Edge <b class="${netAskEdgePts>=0?'pos':'neg'}">${fmtPct(netAskEdgePts)}</b> (${fmtPct(netAskRoi)} ROI &bull; ${netFeeC.toFixed(2)}c net / ${feeC.toFixed(2)}c gross &rarr; ${fmtPct(grossAskRoi)} gross ROI)</div></div>
      <div class="m-box"><div class="kpi-l">At My Bid ($0 Fee)</div><div class="kpi-v blue" style="font-size:18px;">${mkrDisp.toFixed(1)}c</div><div class="kpi-s">Edge <b class="${mkrEdgePts>=0?'pos':'neg'}">${fmtPct(mkrEdgePts)}</b> (${fmtPct(mkrRoi)} ROI)${fillP!=null ? ` &bull; <b class="${fillP<0.35?'neg':(fillP<0.55?'warn':'pos')}">~${Math.round(fillP*100)}% fill</b> &rarr; E[ROI] <b>${fmtPct(fillAdjRoi)}</b>` : ''}</div></div>
      <div class="m-box"><div class="kpi-l">Order Book &amp; Volume (${escHtml(p.book_quality||'BOOK')})</div><div class="kpi-v" style="font-size:18px;">${p.market_volume_usd!=null ? '$'+Math.round(Number(p.market_volume_usd)).toLocaleString() : '$'+Math.round(p.top3_book_depth_usd||0).toLocaleString()}</div><div class="kpi-s">${volLine}${oiLine} &bull; ${askSzLine}${qLine ? ' &bull; '+qLine : ''} &bull; Spread ${Number(p.spread_cents||0).toFixed(1)}c</div></div>
    </div>
    ${orderBox}`;
  document.getElementById('modal-bg').classList.remove('hidden');
}
function closeModal() { CT = null; document.getElementById('modal-bg').classList.add('hidden'); }
function closeOrderModal() { document.getElementById('order-modal-bg').classList.add('hidden'); }

async function _postCustomOrdersPreview(items, orderStyle, heading, btnEl, sweepTicks = 2) {
  const prev = btnEl ? btnEl.textContent : '';
  if (btnEl) { btnEl.disabled = true; btnEl.textContent = `Previewing ${items.length} order(s)...`; }
  try {
    const r = await fetch('/api/order/preview-custom', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ items, order_style: orderStyle, sweep_ticks: sweepTicks }) });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Preview error: ' + (data.error || r.statusText)); return; }
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, heading);
  } catch (err) { alert('Preview failed: ' + err); }
  finally { if (btnEl) { btnEl.disabled = false; btnEl.textContent = prev; } renderBetSlip(); if (typeof renderGamedayTicket === 'function') renderGamedayTicket(); if (typeof renderGamedayLadder === 'function') renderGamedayLadder(); }
}

async function previewStraightSlip() {
  const selected = _getSelectedPlays();
  const style = document.getElementById('slate-style')?.value || 'maker';
  const btn = document.getElementById('btn-preview-straight');
  if (selected.length) {
    const items = selected.map(p => ({ market_slug:p.market_slug, side:p.side, stake_usd:Number(CUSTOM_STAKES[p.market_slug]||0), selection:p.selection, sport:p.sport, matchup:p.matchup })).filter(x => x.stake_usd >= 0.5);
    if (!items.length) { alert('Enter a stake >= $1.'); return; }
    await _postCustomOrdersPreview(items, style, `Bet Slip Preview (${items.length} Bets${style==='split'?' • Split 50/50':''})`, btn);
    return;
  }
  const cleanVis = LAST_VISIBLE.filter(p => p.signal_rank > 0 && !_priceIsOld(p)).slice(0, BOARD_LIMIT);
  if (!cleanVis.length) return;
  if (style === 'split' || CUR_DESK_MODE === 'claude') {
    const budget = _getAvailBudget();
    const minBet = Math.max(10, _getMinBetUsd());
    const nPlays = Math.max(1, Math.min(cleanVis.length, 6, Math.floor(budget / minBet)));
    // Claude picks: never more than a quarter of the budget on one pick (the model slate route applies the same cap server-side).
    const each = Math.round((CUR_DESK_MODE === 'claude' ? Math.min(budget / nPlays, 0.25 * budget) : budget / nPlays) * 100) / 100;
    const items = cleanVis.slice(0, nPlays).map(p => ({ market_slug:p.market_slug, side:p.side, stake_usd:each, selection:p.selection, sport:p.sport, matchup:p.matchup }));
    await _postCustomOrdersPreview(items, style, `Top ${nPlays} ${_sportName(CUR_BV_SPORT)} Plays${style === 'split' ? ' (Split 50/50)' : ''}`, btn);
    return;
  }
  if (btn) { btn.disabled = true; btn.textContent = 'Previewing...'; }
  try {
    const r = await fetch('/api/order/preview-slate', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ budget_usd:_getAvailBudget(), order_style:style, sizing_strategy:'ev_weighted', selected_slugs:cleanVis.map(p=>p.market_slug), max_single_pct:25, max_per_game_pct:40, min_play_usd:_getMinBetUsd(), skip_existing:true }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Preview error: ' + (data.error || r.statusText)); return; }
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, `Top ${_sportName(CUR_BV_SPORT)} Plays Preview`);
  } catch (err) { alert('Preview failed: ' + err); }
  finally { renderBetSlip(); }
}

async function previewParlayAsStraight() {
  const legs = _getSelectedPlays().slice(0, 6); if (legs.length < 2) return;
  const stake = Math.max(2, parseFloat(document.getElementById('parlay-stake')?.value) || 50);
  const each = Math.round((stake / legs.length) * 100) / 100;
  await _postCustomOrdersPreview(legs.map(l => ({ market_slug:l.market_slug, side:l.side, stake_usd:each, selection:l.selection, sport:l.sport, matchup:l.matchup })), 'maker', `${legs.length} Parlay Legs ($0-Fee Makers)`, document.getElementById('btn-parlay-straight'));
}

async function previewRRAsStraight() {
  const legs = _getSelectedPlays().slice(0, 6); if (legs.length < 3) return;
  const tot = _getRRCombos(legs).length * Math.max(1, parseFloat(document.getElementById('rr-stake')?.value) || 25);
  const each = Math.round((tot / legs.length) * 100) / 100;
  await _postCustomOrdersPreview(legs.map(l => ({ market_slug:l.market_slug, side:l.side, stake_usd:each, selection:l.selection, sport:l.sport, matchup:l.matchup })), 'maker', `${legs.length} Round Robin Legs ($0-Fee Makers)`, document.getElementById('btn-rr-straight'));
}

async function previewPriceLadder() {
  const ladSlug = document.getElementById('lad-play')?.value || '';
  const p = (SELECTED_SLUGS.has(ladSlug) && CUSTOM_PLAYS[ladSlug]) || (CUR_DESK_MODE === 'claude' ? LAST_VISIBLE.find(x => x.market_slug === ladSlug && x.signal_rank > 0) : null) || _getPlayBySlug(ladSlug); if (!p) return;
  const btn = document.getElementById('btn-lad-price');
  const rungs = parseInt(document.getElementById('lad-rungs')?.value || '4', 10);
  if (btn) { btn.disabled = true; btn.textContent = `Previewing ${rungs} rungs...`; }
  try {
    const r = await fetch('/api/order/preview-ladder', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ market_slug:p.market_slug, side:p.side, budget_usd:parseFloat(document.getElementById('lad-budget')?.value)||150, rungs, step_ticks:parseInt(document.getElementById('lad-step')?.value||'1',10), weight_curve:document.getElementById('lad-curve')?.value||'front', selection:p.selection, sport:p.sport, matchup:p.matchup }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Ladder error: ' + (data.error || r.statusText)); return; }
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, `Maker Entry Ladder (${rungs} Rungs)`);
  } catch (err) { alert('Ladder failed: ' + err); }
  finally { renderLadderTool(); }
}

async function previewPropLadder() {
  const grp = PROP_LADDER_GROUPS.find(g => g.key === (document.getElementById('lad-prop-group')?.value || '')); if (!grp) return;
  const budget = Math.max(10, parseFloat(document.getElementById('lad-prop-budget')?.value) || 150);
  const curve = document.getElementById('lad-prop-curve')?.value || 'front';
  const n = grp.rungs.length;
  const ws = grp.rungs.map((_, i) => curve === 'equal' ? 1 : (curve === 'back' ? i + 1 : n - i));
  const wSum = ws.reduce((a, b) => a + b, 0);
  await _postCustomOrdersPreview(grp.rungs.map((r, i) => ({ market_slug:r.market_slug, side:r.side, stake_usd:Math.round((budget*(ws[i]/wSum))*100)/100, selection:r.selection, sport:r.sport, matchup:r.matchup })), 'maker', `Prop Ladder: ${grp.player} ${grp.stat}`, document.getElementById('btn-lad-prop'));
}

async function _requestComboQuotes(tickets, heading, btnEl) {
  const prev = btnEl ? btnEl.textContent : '';
  const eta = Math.max(3, Math.round(tickets.length * 2.1));
  if (btnEl) { btnEl.disabled = true; btnEl.textContent = `Quoting ${tickets.length} combo(s) (~${eta}s)...`; }
  try {
    const r = await fetch('/api/combo/quote', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ tickets }) });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Combo quote error: ' + (data.error || r.statusText)); return; }
    CUR_COMBO_QUOTE = data;
    renderComboQuoteModal(data, heading);
  } catch (err) { alert('Combo RFQ failed: ' + err); }
  finally { if (btnEl) { btnEl.disabled = false; btnEl.textContent = prev; } renderBetSlip(); if (typeof renderGamedayTicket === 'function') renderGamedayTicket(); }
}

async function requestParlayQuote() {
  const legs = _getSelectedPlays().slice(0, 6); if (legs.length < 2) return;
  const stake = Math.max(1, parseFloat(document.getElementById('parlay-stake')?.value) || 50);
  await _requestComboQuotes([{ label:`${legs.length}-Leg Parlay: ` + legs.map(l=>cleanSelection(l.selection)).join(' + '), legs:legs.map(l=>({ market_slug:l.market_slug, side:l.side, selection:cleanSelection(l.selection) })), stake_usd:stake }], `Live ${legs.length}-Leg Parlay Quote`, document.getElementById('btn-parlay-rfq'));
}

async function requestRoundRobinQuotes() {
  const legs = _getSelectedPlays().slice(0, 6); if (legs.length < 3) return;
  const combos = _getRRCombos(legs); if (!combos.length || combos.length > 20) return;
  const stk = Math.max(1, parseFloat(document.getElementById('rr-stake')?.value) || 25);
  await _requestComboQuotes(combos.map((c, i) => ({ label:`RR #${i+1}: ` + c.map(l=>cleanSelection(l.selection)).join(' + '), legs:c.map(l=>({ market_slug:l.market_slug, side:l.side, selection:cleanSelection(l.selection) })), stake_usd:stk })), `Live Round Robin Quotes (${combos.length})`, document.getElementById('btn-rr-rfq'));
}

function renderComboQuoteModal(data, heading) {
  const quoted = data.quoted || [], unq = data.unquoted || [], armed = Boolean(data.trading_armed);
  document.getElementById('om-title').textContent = heading;
  document.getElementById('om-sub').textContent = `${quoted.length} live RFQ quote(s) • Review window ${data.expires_in_sec||90}s • Stale quotes (>10s) auto-refresh w/ +15% price cap • Fees: https://docs.polymarket.us/fees.md`;
  const rows = quoted.map(q => `<tr><td><b>${escHtml(q.label||q.combo_id)}</b><div class="sub">${q.combo_id}</div></td><td class="num"><b>$${q.buy_price_str}</b></td><td class="num">${Number(q.contracts||0).toFixed(1)}</td><td class="num">$${Number(q.stake_usd||0).toFixed(2)}</td><td class="num pos"><b>$${Number(q.payout_usd||0).toFixed(2)}</b> (${Number(q.multiplier||0).toFixed(1)}x)</td></tr>`).join('');
  const unqHtml = unq.length ? `<div class="m-box"><b class="warn">Not Quoted (${unq.length}):</b><div class="sub" style="margin-top:4px;">${unq.map(u=>`&bull; ${escHtml(u.label)}: ${escHtml(u.reason||'No MM quote')}`).join('<br/>')}</div></div>` : '';
  const actHtml = !quoted.length
    ? `<div class="m-box"><b class="warn">No active Market-Maker quote returned.</b> You can still place these legs as $0-fee Straight Maker orders.</div>`
    : `<div class="m-box bar-row" style="border-color:${armed?'rgba(34,197,94,0.45)':'rgba(245,158,11,0.45)'};">
        <div><b>Total Stake: $${Number(data.total_stake_usd||0).toFixed(2)}</b> &rarr; <b class="pos">Est. Payout: $${Number(data.total_est_payout_usd||0).toFixed(2)}</b><div class="sub">${armed?'Auto-refreshes any quote >10s old right before accepting (max +15% slippage guard; 1 accept per combo, never double-submits).':'Dry-run mode.'}</div></div>
        <button id="btn-confirm-combo" class="${armed?'btn-live':'btn-dry'}" onclick="acceptQuotedCombos()">${armed?`Confirm &amp; Place All ${quoted.length} Combo(s)`:`Simulate (${quoted.length})`}</button>
      </div>`;
  document.getElementById('om-body').innerHTML = `${quoted.length?`<div class="scroll"><table><thead><tr><th>Combo</th><th class="num">Quote</th><th class="num">Qty</th><th class="num">Stake</th><th class="num">Payout</th></tr></thead><tbody>${rows}</tbody></table></div>`:''}${unqHtml}${actHtml}<div id="om-results"></div>`;
  document.getElementById('order-modal-bg').classList.remove('hidden');
}

async function acceptQuotedCombos() {
  if (!CUR_COMBO_QUOTE?.combo_token) return;
  const armed = Boolean(CUR_COMBO_QUOTE.trading_armed);
  const nCombos = (CUR_COMBO_QUOTE.quoted || []).length;
  if (armed && !window.confirm(`Place ${nCombos} LIVE Combo bet(s) for $${Number(CUR_COMBO_QUOTE.total_stake_usd||0).toFixed(2)}?\n\nAny quote older than 10s will auto-refresh to a live Market-Maker quote under a strict +15% price cap before accepting.`)) return;
  const eta = Math.max(3, Math.round(nCombos * 1.9));
  const btn = document.getElementById('btn-confirm-combo'); if (btn) { btn.disabled = true; btn.textContent = `Placing ${nCombos} combo(s) w/ fresh quotes (~${eta}s)...`; }
  const tok = CUR_COMBO_QUOTE.combo_token; CUR_COMBO_QUOTE.combo_token = null;
  try {
    const r = await fetch('/api/combo/accept', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ combo_token:tok, confirm_live:true }) });
    const res = await r.json();
    if (!r.ok || !res.ok) { document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${escHtml(res.error||r.statusText)}</div>`; return; }
    const rows = res.results || [];
    const placed = Number(res.placed_count != null ? res.placed_count : rows.filter(x => x.submitted).length);
    const refreshed = Number(res.refreshed_count || 0);
    const placedStake = Number(res.total_placed_stake || 0);
    const placedPayout = Number(res.total_placed_payout || 0);
    const summaryBanner = `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;padding:8px 10px;border-radius:8px;background:${placed===rows.length&&placed>0?'rgba(34,197,94,0.12)':'rgba(245,158,11,0.12)'};border:1px solid ${placed===rows.length&&placed>0?'rgba(34,197,94,0.4)':'rgba(245,158,11,0.4)'};">
      <b>${placed} / ${rows.length} Combos Placed${refreshed ? ` (${refreshed} auto-refreshed)` : ''}</b>
      ${placed > 0 ? `<span class="pos"><b>$${placedStake.toFixed(2)} &rarr; Est. $${placedPayout.toFixed(2)}</b></span>` : ''}
    </div>`;
    document.getElementById('om-results').innerHTML = `<div class="m-box">${summaryBanner}<div class="scroll"><table><tbody>${rows.map(x=>{
      const pxTag = x.buy_price_str ? `$${x.buy_price_str}` : '';
      const payTag = x.payout_usd != null ? ` &rarr; $${Number(x.payout_usd).toFixed(2)}` : '';
      const refTag = x.refreshed ? ' • fresh quote' : '';
      return `<tr><td><b>${escHtml(x.label||x.combo_id)}</b><div class="sub">${pxTag}${payTag}${refTag}</div></td><td><span class="badge ${x.submitted?'b-ap':'b-inj'}">${x.mode}</span></td><td class="sub">${x.submitted?(x.quote_status||'ACCEPTED')+' • '+(x.order_id||''):escHtml(x.reason||'')}</td></tr>`;
    }).join('')}</tbody></table></div></div>`;
    if (btn) btn.textContent = `Done (${placed}/${rows.length} Placed)`;
    refresh();
  } catch (err) { document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${err}</div>`; }
}

async function previewSingleOrder(slug, side) {
  const p = _getPlayBySlug(slug) || {};
  const style = document.getElementById('so-style').value || 'maker';
  const pxVal = parseFloat(document.getElementById('so-px').value) || Number(p.price_paid || 0.5);
  const qtyVal = parseFloat(document.getElementById('so-qty').value) || 1;
  try {
    if (style === 'split') {
      const stakeUsd = Math.max(2, Math.round(pxVal * qtyVal * 100) / 100);
      const r = await fetch('/api/order/preview-custom', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({ items:[{ market_slug:slug, side, stake_usd:stakeUsd, selection:p.selection||slug, sport:p.sport||'', matchup:p.matchup||'' }], order_style:'split' }),
      });
      const data = await r.json();
      if (!r.ok || !data.ok) { alert('Split preview rejected: ' + (data.error || r.statusText)); return; }
      closeModal(); CUR_PREVIEW = data; renderOrderPreviewModal(data, 'Split 50/50 Preview (IOC + $0 Maker)');
      return;
    }
    const r = await fetch('/api/order/preview', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ market_slug:slug, side, price_paid:String(document.getElementById('so-px').value), quantity:qtyVal, order_style:style, selection:p.selection||slug, sport:p.sport||'', matchup:p.matchup||'' }) });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Preview rejected: ' + (data.error || r.statusText)); return; }
    closeModal(); CUR_PREVIEW = data; renderOrderPreviewModal(data, 'Single Order Preview');
  } catch (err) { alert('Preview failed: ' + err); }
}

function renderOrderPreviewModal(data, heading) {
  const orders = data.orders || [], skipped = data.skipped || [], armed = Boolean(data.trading_armed);
  document.getElementById('om-title').textContent = heading;
  document.getElementById('om-sub').textContent = `${orders.length} order(s) • Avail $${Number(data.buying_power||0).toFixed(2)} • Valid ${data.expires_in_sec||120}s • Fees: https://docs.polymarket.us/fees.md`;
  const rows = orders.map(o => {
    const d = o.l2_depth;
    let depthLine = '';
    if (!o.post_only && d && d.source === 'l2_book') {
      const availSh = Number(d.avail_shares_at_limit || 0);
      const availTxt = availSh >= 1000 ? `${(availSh/1000).toFixed(1)}k sh` : `${Math.round(availSh)} sh`;
      if (d.dust_skipped) {
        depthLine = `<div style="margin-top:3px;"><span class="badge b-ap" style="font-size:10px;">Skipped ${Number(d.top_ask_avail_shares||0).toFixed(2)} sh dust (+${d.ticks_crossed}&cent;) &bull; ${availTxt} avail</span></div>`;
      } else if (d.thin_book) {
        depthLine = `<div style="margin-top:3px;"><span class="badge b-inj" style="font-size:10px;">&#9888; Thin book (${availTxt} / ~${Number(d.est_fill_pct||0).toFixed(0)}% est fill)</span></div>`;
      } else if (d.ticks_crossed > 0) {
        depthLine = `<div class="sub" style="font-size:10.5px;">Swept +${d.ticks_crossed}&cent; &bull; ${availTxt} avail (~${Number(d.est_fill_pct||100).toFixed(0)}% fill)</div>`;
      } else {
        depthLine = `<div class="sub" style="font-size:10.5px;">L2 Depth: ${availTxt} avail at ask</div>`;
      }
    }
    return `<tr><td><b>${escHtml(cleanSelection(o.selection||o.market_slug))}</b><div class="sub">${o.market_slug}</div>${depthLine}</td><td>${o.side}</td><td class="num"><b>$${o.price_paid_str}</b></td><td class="num">${o.quantity}</td><td>${o.post_only?'<span class="badge b-ap">MAKER $0</span>':'<span class="badge b-a">IOC</span>'}</td><td class="num"><b>$${Number(o.max_total_cost||o.max_cost_before_fees||0).toFixed(2)}</b></td></tr>`;
  }).join('');
  const skHtml = skipped.length ? `<div class="m-box"><b class="warn">Skipped (${skipped.length}):</b><div class="sub" style="margin-top:4px;">${skipped.map(s=>`&bull; ${escHtml(cleanSelection(s.selection||s.market_slug))}: ${escHtml(s.reason)}`).join('<br/>')}</div></div>` : '';
  const gFee = Number(data.total_max_gross_fee || 0);
  const rebPct = Number(data.api_rebate_pct != null ? data.api_rebate_pct : 70);
  const nFee = data.est_net_fee_after_rebate != null ? Number(data.est_net_fee_after_rebate) : (gFee * (1 - rebPct / 100));
  const feeTxt = gFee > 0 && rebPct > 0
    ? `(Gross Fee $${gFee.toFixed(2)} &bull; Est. Net ~$${nFee.toFixed(2)} w/ ${rebPct}% API rebate)`
    : `(Fee $${gFee.toFixed(2)})`;
  const actHtml = !orders.length
    ? `<div class="m-box"><b class="warn">No eligible orders passed live checks.</b></div>`
    : `<div class="m-box bar-row" style="border-color:${armed?'rgba(34,197,94,0.45)':'rgba(245,158,11,0.45)'};">
        <div><b>Total Max Cost: $${Number(data.total_max_cost||0).toFixed(2)}</b> <span class="sub">${feeTxt}</span><div class="sub">${armed?'LIVE ARMED — submits real orders ONCE (no auto-retry).':'DRY-RUN MODE — simulates only.'}</div></div>
        <button id="btn-confirm-submit" class="${armed?'btn-live':'btn-dry'}" onclick="submitPreviewedOrders()">${armed?`Confirm &amp; Place ${orders.length} Order(s)`:`Simulate (${orders.length})`}</button>
      </div>`;
  document.getElementById('om-body').innerHTML = `${orders.length?`<div class="scroll"><table><thead><tr><th>Bet</th><th>Side</th><th class="num">Price</th><th class="num">Qty</th><th>Type</th><th class="num">Max Cost</th></tr></thead><tbody>${rows}</tbody></table></div>`:''}${skHtml}${actHtml}<div id="om-results"></div>`;
  document.getElementById('order-modal-bg').classList.remove('hidden');
}

async function submitPreviewedOrders() {
  if (!CUR_PREVIEW?.preview_token) return;
  const armed = Boolean(CUR_PREVIEW.trading_armed);
  if (armed && !window.confirm(`Submit ${CUR_PREVIEW.orders.length} LIVE order(s) totaling up to $${Number(CUR_PREVIEW.total_max_cost||0).toFixed(2)}?`)) return;
  const btn = document.getElementById('btn-confirm-submit'); if (btn) { btn.disabled = true; btn.textContent = 'Submitting...'; }
  const tok = CUR_PREVIEW.preview_token; CUR_PREVIEW.preview_token = null;
  try {
    const r = await fetch('/api/order/submit', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ preview_token:tok, confirm_live:true }) });
    const res = await r.json();
    if (!r.ok || !res.ok) { document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${escHtml(res.error||r.statusText)}</div>`; return; }
    document.getElementById('om-results').innerHTML = `<div class="m-box"><b>Execution Results:</b><table><tbody>${(res.results||[]).map(x => {
      const st = x.status || {};
      const detail = x.submitted ? `${st.state||'SUBMITTED'} • Filled ${st.cumQuantity ?? 0} • Leaves ${st.leavesQuantity ?? '-'}` : escHtml(x.reason||'');
      return `<tr><td><b>${escHtml(cleanSelection(x.selection||x.market_slug))}</b></td><td>${x.quantity} @ $${x.price_paid_str}</td><td><span class="badge ${x.submitted?'b-ap':'b-inj'}">${x.mode}</span></td><td class="sub">${detail}</td></tr>`;
    }).join('')}</tbody></table></div>`;
    refresh();
  } catch (err) { document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${err}. Refresh My Account before retrying.</div>`; }
}

async function cancelOpenOrder(orderId, marketSlug) {
  const armed = Boolean(DATA?.trading_armed);
  if (!window.confirm(`${armed?'CANCEL LIVE':'Simulate cancel of'} order ${orderId}?`)) return;
  const r = await fetch('/api/order/cancel', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ order_id:orderId, market_slug:marketSlug, confirm_live:true }) });
  const data = await r.json();
  if (!r.ok || !data.ok) { alert('Cancel failed: ' + (data.error||r.statusText)); return; }
  refresh();
}

function logit(p) { const c = Math.min(1-1e-6, Math.max(1e-6, p)); return Math.log(c/(1-c)); }
function sigmoid(x) { return 1/(1+Math.exp(-x)); }
function runCalc() {
  const mod = parseFloat(document.getElementById('c-mod').value)/100;
  const shp = parseFloat(document.getElementById('c-shp').value)/100;
  const ask = parseFloat(document.getElementById('c-ask').value)/100;
  document.getElementById('c-mod-v').textContent = (mod*100).toFixed(1)+'%';
  document.getElementById('c-shp-v').textContent = (shp*100).toFixed(1)+'%';
  document.getElementById('c-ask-v').textContent = (ask*100).toFixed(1)+'c';
  const fee = 0.0695 * ask * (1 - ask);
  const eff = Math.min(0.999, ask + fee);
  const mkr = Math.max(0.01, ask - 0.01);
  const modTkr = ((mod / eff) - 1) * 100, modMkr = ((mod / mkr) - 1) * 100;
  const bkTkr = ((shp / eff) - 1) * 100, bkMkr = ((shp / mkr) - 1) * 100;
  document.getElementById('c-res').innerHTML =
    `<div>Effective Ask+Fee: <b>${(eff*100).toFixed(2)}c</b> (+${(fee*100).toFixed(2)}c fee)</div>` +
    `<div>Model Edge: <b class="${modTkr>=0?'pos':'neg'}">${fmtPct(modTkr)}</b> Taker &bull; <b class="${modMkr>=0?'pos':'neg'}">${fmtPct(modMkr)}</b> Maker ($0)</div>` +
    `<div>Book Scanner Edge: <b class="${bkTkr>=0?'pos':'neg'}">${fmtPct(bkTkr)}</b> Taker &bull; <b class="${bkMkr>=0?'pos':'neg'}">${fmtPct(bkMkr)}</b> Maker ($0)</div>`;
}

const TR_PROVIDERS = [
  { key: 'gemini', label: 'Gemini' },
  { key: 'openai', label: 'OpenAI' },
  { key: 'claude', label: 'Claude' },
];
const TR_SPORTS = ['NFL', 'NBA', 'NHL', 'NCAAB', 'NCAAF'];

function pickMatrixCell(prov, sport) {
  const modEl = document.getElementById('tr-model');
  const spEl = document.getElementById('tr-sport');
  if (modEl && prov) {
    modEl.value = (modEl.value === prov && (!sport || spEl?.value === sport)) ? 'ALL_3' : prov;
  }
  if (spEl && sport) {
    spEl.value = (spEl.value === sport && (!prov || modEl?.value === 'ALL_3')) ? 'ALL' : sport;
  }
  renderModelTracking();
}

function resetTrackingFilters() {
  const modEl = document.getElementById('tr-model');
  if (modEl) modEl.value = 'ALL_3';
  const spEl = document.getElementById('tr-sport');
  if (spEl) spEl.value = 'ALL';
  const btEl = document.getElementById('tr-btype');
  if (btEl) btEl.value = 'ALL';
  const tiEl = document.getElementById('tr-tier');
  if (tiEl) tiEl.value = 'ALL';
  const dtEl = document.getElementById('tr-date');
  if (dtEl) dtEl.value = 'CURRENT';
  const arScopeEl = document.getElementById('tr-arena-scope');
  if (arScopeEl) arScopeEl.value = 'MATCHED';
  renderModelTracking();
}

function renderRecord(d) {
  const all = (d && Array.isArray(d.all_graded_plays))
    ? d.all_graded_plays
    : ((d && Array.isArray(d.recent_settled)) ? d.recent_settled : ((d && d.graded_plays) ? d.graded_plays : []));
  const activeSet = new Set(d?.active_models || []);

  // Keep #tr-model strictly to the 3 AI Model Families (+ All 3) — zero raw config version spam
  const modSel = document.getElementById('tr-model');
  if (modSel && !modSel.value) modSel.value = 'ALL_3';

  const dtSel = document.getElementById('tr-date');
  if (dtSel) {
    const prev = dtSel.dataset.userPicked ? (dtSel.value || 'CURRENT') : null;
    const dates = [...new Set(all.map(t => String(t.event_date || '').slice(0, 10)).filter(Boolean))].sort().reverse();
    const latestDate = dates[0] || '';
    const activeCnt = all.filter(t => t.is_active_model || activeSet.has(String(t.model_version || '').trim())).length;
    dtSel.classList.toggle('hidden', all.length === 0);
    dtSel.innerHTML = `<option value="CURRENT">Current Models (${activeCnt})</option>` +
      `<option value="ALL">All History (${all.length})</option>` +
      `<option value="LATEST">Latest Day${latestDate ? ' (' + latestDate + ')' : ''}</option>` +
      dates.map(dt => `<option value="${dt}">${dt}</option>`).join('');
    if (prev && [...dtSel.options].some(o => o.value === prev)) {
      dtSel.value = prev;
    } else {
      dtSel.value = activeCnt > 0 ? 'CURRENT' : 'ALL';
    }
    if (!dtSel.dataset.bound) {
      dtSel.addEventListener('change', () => { dtSel.dataset.userPicked = '1'; });
      dtSel.dataset.bound = '1';
    }
  }

  document.getElementById('recs').innerHTML = (d.recommendations || []).map(r =>
    `<div class="rec ${r.severity}"><div class="rec-t">${escHtml(r.title)}</div><div class="rec-d">${escHtml(r.detail)}</div></div>`
  ).join('') || '<div class="sub">All models calibrated cleanly.</div>';

  renderModelTracking();
  renderBreakdown(CUR_BREAK);
  const cfgTbl = document.getElementById('cfg-tbl');
  if (cfgTbl) {
    const allCfgs = d.model_configs || [];
    const activeCfgs = allCfgs.filter(x => x.is_active || activeSet.has(x.model_version));
    const shownCfgs = activeCfgs.length ? activeCfgs : allCfgs;
    cfgTbl.innerHTML = `<thead><tr><th>Active Config</th><th>Sport</th><th class="num">Min EV</th></tr></thead>
      <tbody>${shownCfgs.map(x => `<tr><td><b>${escHtml(x.model_version)}</b> <span class="badge b-ap" style="font-size:9.5px;">Active</span></td><td>${escHtml(x.sport)}</td><td class="num">${x.min_ev_pct ?? '-'}%</td></tr>`).join('')}</tbody>`;
  }
}

function renderTrackingMatrix(modF, spF) {
  const tbl = document.getElementById('tr-matrix-tbl');
  if (!tbl) return;
  const oosBySport = DATA?.model_arena?.oos_leaderboard?.by_sport || {};
  const liveByProvSport = DATA?.model_arena?.live_leaderboard?.by_provider_sport || {};

  const headCells = TR_PROVIDERS.map(p =>
    `<th style="cursor:pointer;" onclick="pickMatrixCell('${p.key}', null)" title="Filter to ${p.label} across all 5 sports">${p.label}${modF === p.key ? ' <span class="mx-crown">Selected</span>' : ''}</th>`
  ).join('');

  const bodyRows = TR_SPORTS.map(sp => {
    const oosRows = (oosBySport[sp] || []).filter(r => ['gemini', 'openai', 'claude'].includes(String(r.provider || '').toLowerCase()));
    const byProv = {};
    oosRows.forEach(r => { byProv[String(r.provider || '').toLowerCase()] = r; });
    const bestLL = oosRows.length ? Math.min(...oosRows.map(r => Number(r.log_loss ?? 99))) : null;

    const cells = TR_PROVIDERS.map(p => {
      const r = byProv[p.key];
      const live = (liveByProvSport[p.key] || {})[sp] || {};
      const ll = (r && r.log_loss != null) ? Number(r.log_loss) : null;
      const br = (r && r.brier != null) ? Number(r.brier) : null;
      const isLead = (ll != null && bestLL != null && Math.abs(ll - bestLL) < 1e-6);
      const isSel = (modF === p.key && (spF === sp || spF === 'ALL')) || (modF === 'ALL_3' && spF === sp);
      const liveTxt = live.settled > 0
        ? `${live.wins}W–${live.losses}L live`
        : (live.pending > 0 ? `${live.pending} live contracts` : (sp === 'NCAAF' ? 'OOS ready' : 'Awaiting slate'));
      const clvTxt = (live.clv_count > 0 && live.mean_clv_cents != null)
        ? ` &bull; CLV ${live.mean_clv_cents >= 0 ? '+' : ''}${Number(live.mean_clv_cents).toFixed(2)}c`
        : '';
      return `<td>
        <button class="mx-cell${isSel ? ' active' : ''}" onclick="pickMatrixCell('${p.key}','${sp}')" title="Filter Tracking to ${p.label} ${sp}">
          <div class="mx-top">
            <span>${ll != null ? 'LL ' + ll.toFixed(4) : '—'}</span>
            ${isLead ? '<span class="mx-crown">#1</span>' : ''}
          </div>
          <div class="mx-sub">${br != null ? 'Brier ' + br.toFixed(4) : 'OOS pending'} &bull; ${liveTxt}${clvTxt}</div>
        </button>
      </td>`;
    }).join('');

    return `<tr>
      <td class="mx-sport" onclick="pickMatrixCell(null,'${sp}')" title="Filter all 3 models to ${sp}">${sp}${spF === sp ? ' <span class="mx-crown">On</span>' : ''}</td>
      ${cells}
    </tr>`;
  }).join('');

  tbl.innerHTML = `<thead><tr><th style="width:92px;">Sport (5)</th>${headCells}</tr></thead><tbody>${bodyRows}</tbody>`;
}

function renderGradingNext(modF, spF, btF, tiF) {
  const pCnt = document.getElementById('pend-grade-cnt');
  const pTbl = document.getElementById('pending-grade-tbl');
  if (!pTbl) return;
  const todayIso = new Date().toISOString().slice(0, 10);
  const pendSeen = new Set();
  const pendList = [];
  const _normSp = (s) => {
    const u = String(s || '').toUpperCase();
    return u === 'NFL_PROPS' ? 'NFL' : u;
  };
  const _normBt = (item) => {
    const rawSp = String(item.sport || '').toUpperCase();
    return String(item.bet_type || (rawSp === 'NFL_PROPS' ? 'PROPS' : String(item.market_type || '').toUpperCase()));
  };
  const _passesFilters = (item) => {
    if (spF !== 'ALL' && _normSp(item.sport) !== spF) return false;
    if (btF !== 'ALL' && _normBt(item) !== btF) return false;
    if (tiF === 'CLEAN' && item.confidence_tier === 'CHECK INJURY') return false;
    if (tiF === 'CHECK_INJURY' && item.confidence_tier !== 'CHECK INJURY') return false;
    return true;
  };
  const _addPend = (item, awaitingFinal) => {
    if (!_passesFilters(item)) return;
    const key = `${item.market_slug || item.event_slug || ''}|${item.side || ''}|${item.selection || ''}`;
    if (pendSeen.has(key)) return;
    pendSeen.add(key);
    pendList.push({ ...item, _awaiting_final: awaitingFinal });
  };

  if (modF === 'openai' || modF === 'claude') {
    const provLabel = modF === 'openai' ? 'Codex (OpenAI)' : 'Claude';
    const board = DATA?.model_arena?.consensus_board || [];
    board.forEach(x => {
      const pInfo = (x.providers || {})[modF];
      if (!pInfo) return;
      const ev = Number(pInfo.maker_ev_pct ?? pInfo.ev_pct ?? 0);
      if (ev < 2.5) return;
      const evd = String(x.event_date || '').slice(0, 10);
      _addPend({
        market_slug: x.market_slug,
        event_slug: x.event_slug,
        event_date: x.event_date,
        sport: x.sport,
        market_type: x.market_type,
        side: x.side,
        selection: x.selection || `${x.matchup || x.market_slug} (${x.side})`,
        matchup: x.matchup || '',
        model_version: pInfo.model_version || provLabel,
        maker_bid_price: x.maker_bid_price ?? x.price_paid,
        price_paid: x.price_paid,
        raw_model_prob: pInfo.prob ?? pInfo.raw_prob,
        proj_display: x.proj_display || '',
      }, Boolean(evd && evd < todayIso));
    });
  } else {
    (DATA?.pending_plays || []).forEach(p => {
      const evd = String(p.event_date || '').slice(0, 10);
      _addPend(p, Boolean(evd && evd < todayIso));
    });
    (DATA?.model_plays || DATA?.best_value_bets || []).forEach(p => _addPend(p, false));
  }

  pendList.sort((a, b) =>
    (a._awaiting_final ? 0 : 1) - (b._awaiting_final ? 0 : 1) ||
    String(a.event_date || '9').localeCompare(String(b.event_date || '9')) ||
    String(a.sport || '').localeCompare(String(b.sport || ''))
  );
  if (pCnt) pCnt.textContent = pendList.length;
  const _r1 = x => Math.round(x * 10) / 10;
  pTbl.innerHTML = pendList.length
    ? `<thead><tr><th>Date</th><th>Model</th><th>Sport</th><th>Play</th><th>Projection</th><th class="num">Bid</th><th class="num">Model %</th><th class="num">Edge (at bid)</th></tr></thead><tbody>` +
      pendList.map(p => {
        const mkrD = _r1(Number(p.maker_bid_price || p.price_paid || 0.5) * 100);
        const fairD = _r1(Number(p.raw_model_prob || p.model_prob || p.blended_prob || p.combined_prob || 0.5) * 100);
        const edgeD = _r1(fairD - mkrD);
        const matchup = p.matchup || ((p.away_team && p.home_team) ? `${p.away_team} @ ${p.home_team}` : '');
        const waitPill = p._awaiting_final ? ` <span class="badge b-warn" style="font-size:9.5px;">Awaiting Final</span>` : '';
        const tierPill = p.confidence_tier === 'CHECK INJURY' ? ' ' + _sportCheckBadge(p, true) : '';
        return `<tr data-slug="${escHtml(p.market_slug || '')}" data-side="${escHtml(p.side || '')}">
          <td>${escHtml(String(p.event_date || '').slice(5))}</td>
          <td><span class="badge b-mod">${escHtml(p.model_version || '—')}</span></td>
          <td><span class="badge b-spt">${escHtml(p.sport || '')}</span></td>
          <td><b>${escHtml(cleanSelection(p.selection))}</b>${waitPill}${tierPill} <span class="sub">${escHtml(matchup)}</span></td>
          <td>${p.proj_display ? escHtml(p.proj_display) : '&mdash;'}</td>
          <td class="num blue">${mkrD.toFixed(1)}c</td>
          <td class="num">${fairD.toFixed(1)}%</td>
          <td class="num ${edgeD>=0?'pos':'neg'}"><b>${edgeD>=0?'+':''}${edgeD.toFixed(1)}%</b></td>
        </tr>`;
      }).join('') + `</tbody>`
    : `<tbody><tr><td style="color:var(--muted);padding:12px;">No pending plays matching current filter (${escHtml(spF === 'ALL' ? 'all sports' : spF)}).</td></tr></tbody>`;
}

let motionArchive;
async function showMotion(){
 const el=k=>document.getElementById('mm-'+k),out=el('result');
 try{
  if(!motionArchive){
   const res=await fetch('/api/arena/motion',{cache:'no-store'});
   if(!res.ok)throw Error();
   motionArchive=await res.json();
  }
  const sport=el('sp').value,kind=el('kind').value,period=el('period').value;
  const rows=motionArchive.scores.filter(r=>r.period===period&&r.sport===sport&&r.kind===kind);
  out.replaceChildren();
  const pct=v=>v==null?'—':(100*v).toFixed(1)+'%';
  function row(values,head=false){
   const box=document.createElement('div');
   box.style.cssText='display:grid;grid-template-columns:1.55fr .85fr .75fr 1fr 1fr;gap:3px;padding:6px 0;font-size:12px;border-bottom:1px solid var(--border)';
   values.forEach((v,i)=>{const c=document.createElement(head?'b':'span');c.style.cssText='min-width:0;overflow-wrap:anywhere;text-align:'+(i?'right':'left');c.textContent=v;box.append(c);});out.append(box);
  }
  row(['Model','Signals','Priced','ROI','Stress'],true);
  for(const [key,label] of Object.entries({worker:'Codex',motion:'Movement',matchups:'Matchups',combined:'Combined',trees:'Trees',conservative:'Agreement',cross:'US trades'})){
   const r=rows.find(x=>x.method===key);
   if(r)row([label,r.signals,r.priced,pct(r.roi),pct(r.stress)]);
  }
  if(!rows.length)out.textContent='No matched lines in this selection.';
  const b=motionArchive.reference.find(r=>r.sport===sport&&r.model==='blend');
  el('pin').textContent=b?'Separate Polymarket US replay · Dec 17–21 · all market types. 80% Pinnacle + 20% Codex had '+b.priced+' picks on '+b.lines+' matched lines. Estimated ROI '+pct(b.roi)+' at recorded offers. Without the best game: '+pct(b.without_best_game)+'. Size unknown. See Edge breakdown for forward tracking.':'No matching Pinnacle sample for this sport.';
 }catch{out.textContent='Test data unavailable.';}
}
async function showBands(){
 const e=k=>document.getElementById('bands-'+k),out=e('table');
 try{
  const res=await fetch('/api/arena/bands',{cache:'no-store'});
  if(!res.ok)throw Error();
  const d=await res.json(),s=e('src').value,sp=e('sp').value,live=!['PM prints','Kalshi quotes'].includes(s),f=d.forward;
  const rows=(live?(f?.rows||[]):d.history).filter(r=>r.sport===sp&&(live?r.model:r.venue)===s);
  e('status').textContent=live?(f?(s==='Reference blend'?f.references+' exact reference matches. ':'')+f.pairs+' paired sides · '+f.valid+' fresh · '+f.settled+' settled across all sports as of '+f.asof.slice(0,16).replace('T',' ')+' UTC.':'Awaiting first check.'):'Historical model replay through Dec 14, 2026. Separate from the Dec 17–20 sample.';
  out.replaceChildren();
  function line(vals,head=false){
   const row=document.createElement('div');
   row.style.cssText='display:grid;grid-template-columns:1.2fr 1fr 1fr 1fr 1.2fr;gap:3px;padding:7px 0;border-bottom:1px solid var(--border);font-size:12px';
   vals.forEach((v,i)=>{const c=document.createElement(head?'b':'span');c.textContent=v;c.style.textAlign=i?'right':'left';row.append(c);});
   out.append(row);
  }
  line(['Edge','Signals','Priced','Games','ROI'],true);
  for(const band of ['0–<2','2–<5','5–<10','10–<15','15+','10+']){
   const r=rows.find(x=>x.band===band);
   if(r)line([band+'¢',r.signals,r.priced,r.games,r.roi==null?'—':(100*r.roi).toFixed(1)+'%'],band==='10+');
  }
  if(!rows.length)out.textContent='No graded signals for this selection yet.';
  e('info').textContent=(live?'Two public book checks in the last hour before start. Estimate at the second offer, capped at 1¢ worse, using size shown at both checks.':s==='PM prints'?'Signal at 60–90 minutes. Priced at a later trade 15–45 minutes before start plus 1¢. Size unknown.':'Hourly bid and ask closes 60–120 minutes before start plus 1¢. Size unknown.')+' Up to $25 including gross fees. Estimated returns only. The 10¢+ row combines the last two bands. Games and venues overlap.';
 }catch{out.textContent='Edge data unavailable.';}
}
let replayCache;
async function arenaReplay(){
 const el=k=>document.getElementById('atrep-'+k),out=el('output');
 if(!out)return;
 try{
  if(!replayCache){
   const res=await fetch('/api/arena/replay',{cache:'no-store'});
   if(!res.ok)throw Error();
   replayCache=await res.json();
  }
  const mode=el('price').value,scope=el('scope').value,sport=el('sport').value;
  const rows=replayCache[scope].filter(r=>r.sport===sport);
  out.replaceChildren();
  const line=(cells,head=false)=>{
   const row=document.createElement('div');
   row.style.cssText='display:grid;grid-template-columns:1.35fr 1fr 1fr;gap:6px;border-bottom:1px solid var(--border);padding:8px 0;font-size:13px;align-items:center';
   cells.forEach((v,i)=>{
    const cell=document.createElement(head?'strong':'div');
    cell.style.cssText='min-width:0;overflow-wrap:anywhere;text-align:'+(i?'right':'left');
    if(i&&!head){
     const value=v[mode],n=mode==='delayed'?v.within:v.picks;
     const num=document.createElement('strong');
     num.textContent=value==null?'—':(value>0?'+':'')+(100*value).toFixed(2)+'%';
     if(value!=null)num.className=value>0?'pos':value<0?'neg':'';
     const note=document.createElement('div');
     note.className='sub';note.textContent=mode==='delayed'?n+' of '+v.checked+' priced':n+' picks';
     cell.append(num,note);
    }else cell.textContent=v;
    row.append(cell);
   });
   out.append(row);
  };
  line(['Model','2¢ ROI','5¢ ROI'],true);
  for(const name of new Set(rows.map(r=>r.model)))line([name,...[2,5].map(t=>rows.find(r=>r.model===name&&r.edge===t))]);
  const c=rows.find(r=>r.model==='Codex'&&r.edge===5);
  el('context').textContent=!c.lines?'No matched results for this sport.':mode==='delayed'?
   'Codex 5¢ · '+c.checked+' of '+c.picks+' picks had a later pregame quote. '+c.within+' met the price limit. Size unknown.':
   'Codex 5¢ · '+c.wins+' wins, '+(c.picks-c.wins)+' losses.'+(mode==='offer'?' Estimated net $'+c.net.toFixed(2)+' on $'+c.spent.toFixed(2)+' spent, including $'+c.fees.toFixed(2)+' fees.':'');
 }catch{out.textContent='After-fee replay unavailable.';}
}
function renderModelTracking() {
  arenaReplay();
  const all = (DATA && Array.isArray(DATA.all_graded_plays))
    ? DATA.all_graded_plays
    : ((DATA && Array.isArray(DATA.recent_settled)) ? DATA.recent_settled : ((DATA && DATA.graded_plays) ? DATA.graded_plays : []));
  const activeSet = new Set(DATA?.active_models || []);

  const modF = document.getElementById('tr-model')?.value || 'ALL_3';
  const spF = document.getElementById('tr-sport')?.value || 'ALL';
  const btF = document.getElementById('tr-btype')?.value || 'ALL';
  const tiF = document.getElementById('tr-tier')?.value || 'ALL';
  const dtF = document.getElementById('tr-date')?.value || 'CURRENT';
  const arScope = document.getElementById('tr-arena-scope')?.value || 'MATCHED';
  const dates = [...new Set(all.map(t => String(t.event_date || '').slice(0, 10)).filter(Boolean))].sort().reverse();
  const latestDate = dates[0] || '';

  renderTrackingMatrix(modF, spF);
  renderGradingNext(modF, spF, btF, tiF);

  const liveByPAll = DATA?.model_arena?.live_leaderboard?.by_provider || {};
  const liveByPSAll = DATA?.model_arena?.live_leaderboard?.by_provider_sport || {};
  const matchedH2H = DATA?.model_arena?.live_leaderboard?.matched_head_to_head || {};
  const mByP = matchedH2H.by_provider || {};
  const mByPS = matchedH2H.by_provider_sport || {};
  const _arenaStatFor = (provKey, sportFilter) => {
    if (sportFilter && sportFilter !== 'ALL') {
      return (liveByPSAll[provKey] || {})[sportFilter] || { settled: 0, wins: 0, losses: 0, pending: 0, clv_count: 0, mean_clv_cents: null, beat_close_pct: null, maker_clv_count: 0, mean_maker_clv_cents: null, maker_beat_close_pct: null };
    }
    return liveByPAll[provKey] || { settled: 0, wins: 0, losses: 0, pending: 0, clv_count: 0, mean_clv_cents: null, beat_close_pct: null, maker_clv_count: 0, mean_maker_clv_cents: null, maker_beat_close_pct: null };
  };
  const _matchedStatFor = (provKey, sportFilter) => {
    if (sportFilter && sportFilter !== 'ALL') {
      return (mByPS[provKey] || {})[sportFilter] || null;
    }
    return mByP[provKey] || null;
  };
  const _fmtClvSpan = (val, label) => {
    if (val == null || !Number.isFinite(Number(val))) return '';
    const nVal = Number(val);
    const cCls = nVal > 0 ? 'pos' : (nVal < 0 ? 'neg' : '');
    return `<span class="${cCls}">${label} ${nVal >= 0 ? '+' : ''}${nVal.toFixed(2)}c</span>`;
  };

  // Explicit 4-card Live Record Strip — supports Matched Head-to-Head (Fair) OR All Logged Coverage + Maker/Taker CLV
  const stripEl = document.getElementById('tr-live-strip');
  if (stripEl) {
    const agCurAll = all.filter(t => t.is_active_model || activeSet.has(String(t.model_version || '').trim()));
    const agCur = agCurAll.filter(t => {
      if (tiF === 'CLEAN') return t.confidence_tier !== 'CHECK INJURY';
      if (tiF === 'CHECK_INJURY') return t.confidence_tier === 'CHECK INJURY';
      return true;
    });
    const agW = agCur.filter(t => t.status === 'WON').length;
    const agL = agCur.filter(t => t.status === 'LOST').length;
    const agPendCnt = (DATA?.pending_plays || []).length || (DATA?.model_plays || []).length;
    const pCard = (title, key, subFallback) => {
      const st = _arenaStatFor(key, spF);
      const mst = _matchedStatFor(key, spF);
      if (arScope === 'MATCHED' && mst && Number(mst.settled || 0) > 0) {
        const hasE5 = Number(mst.edge5c_n || 0) > 0;
        const recVal = hasE5
          ? `${mst.edge5c_wins}W&ndash;${mst.edge5c_losses}L <span style="font-size:12px;color:var(--muted);">(&ge;5c)</span>`
          : `${mst.wins}W&ndash;${mst.losses}L`;
        const bTxt = mst.brier != null ? `Brier <b>${Number(mst.brier).toFixed(4)}</b>` : '';
        const mRoiVal = hasE5 ? mst.edge5c_maker_roi_pct : mst.maker_roi_pct;
        const mRoiTxt = mRoiVal != null ? ` &bull; Assumed maker ROI before fees <span class="${Number(mRoiVal)>=0?'pos':'neg'}">${Number(mRoiVal)>=0?'+':''}${Number(mRoiVal).toFixed(1)}%</span>` : '';
        const mClvTxt = _fmtClvSpan(mst.mean_maker_clv_cents, 'Mkr CLV');
        const tClvTxt = _fmtClvSpan(mst.mean_clv_cents, 'Tkr CLV');
        const clvLine = [mClvTxt, tClvTxt].filter(Boolean).join(' &bull; ');
        const sub = `Matched ${mst.settled} mkts &bull; ${bTxt}${mRoiTxt}${clvLine ? `<br>${clvLine}` : ''}`;
        return [`${title} <span class="badge b-ap" style="font-size:9px;padding:1px 5px;vertical-align:middle;">H2H</span>`, recVal, sub, key];
      }
      const settled = Number(st.settled || 0);
      const pending = Number(st.pending || 0);
      if (key === 'gemini' && settled === 0 && pending === 0 && agCurAll.length > 0 && spF === 'ALL') {
        return [title, `${agW}W&ndash;${agL}L`, `${agCur.length} paper contracts &bull; ${agPendCnt} live`, key];
      }
      const rec = settled > 0 ? `${st.wins}W&ndash;${st.losses}L` : '0W&ndash;0L';
      const mClvTxt = _fmtClvSpan(st.mean_maker_clv_cents, 'Mkr CLV');
      const tClvTxt = _fmtClvSpan(st.mean_clv_cents, 'Tkr CLV');
      const clvLine = [mClvTxt, tClvTxt].filter(Boolean).join(' &bull; ');
      const sub = settled > 0
        ? `${settled} graded &bull; ${pending} live${clvLine ? `<br>${clvLine}` : ''}`
        : `${pending} live contracts &bull; ${subFallback}`;
      return [title, rec, sub, key];
    };
    const cards = [
      pCard('Antigravity (Gemini) Live', 'gemini', 'grades after finals'),
      pCard('Codex (OpenAI) Live', 'openai', 'grades after finals'),
      pCard('Claude Live', 'claude', 'grades after finals'),
      pCard('Combined (3-Model Mesh)', 'ensemble_3llm', 'grades after finals'),
    ];
    stripEl.innerHTML = cards.map(([lbl, val, sub, key]) => {
      const isAct = (modF === key) || (modF === 'ALL_3' && key === 'ensemble_3llm');
      const clickKey = key === 'ensemble_3llm' ? 'ALL_3' : key;
      return `<div class="kpi" style="cursor:pointer;${isAct ? 'border-color:var(--mint);background:rgba(99,230,192,0.08);' : ''}" onclick="document.getElementById('tr-model').value='${clickKey}';renderModelTracking();">
        <div class="kpi-l">${lbl}</div>
        <div class="kpi-v">${val}</div>
        <div class="kpi-s">${sub}</div>
      </div>`;
    }).join('');
  }

  const provLabels = { ALL_3: 'All 3 Models', gemini: 'Antigravity (Gemini)', openai: 'Codex (OpenAI)', claude: 'Claude' };
  const isArenaOnlyProv = (modF === 'openai' || modF === 'claude');
  const provKeyForStat = modF === 'ALL_3' ? 'ensemble_3llm' : modF;
  const liveStat = _arenaStatFor(provKeyForStat, spF);
  const matchedStat = _matchedStatFor(provKeyForStat, spF);
  const shown = isArenaOnlyProv ? [] : all.filter(t => {
    const mv = String(t.model_version || '').trim() || '(unknown)';
    if (dtF === 'CURRENT' && !(t.is_active_model || activeSet.has(mv))) return false;
    if (tiF === 'CLEAN' && t.confidence_tier === 'CHECK INJURY') return false;
    if (tiF === 'CHECK_INJURY' && t.confidence_tier !== 'CHECK INJURY') return false;
    const rawSp = String(t.sport || '').toUpperCase();
    const normSp = (rawSp === 'NFL_PROPS') ? 'NFL' : rawSp;
    if (spF !== 'ALL' && normSp !== spF) return false;
    const bt = String(t.bet_type || (rawSp === 'NFL_PROPS' ? 'PROPS' : String(t.market_type || '').toUpperCase()));
    if (btF !== 'ALL' && bt !== btF) return false;
    const dt = String(t.event_date || '').slice(0, 10);
    if (dtF === 'LATEST' && latestDate && dt !== latestDate) return false;
    if (dtF !== 'ALL' && dtF !== 'CURRENT' && dtF !== 'LATEST' && dt !== dtF) return false;
    return true;
  });

  const kpisEl = document.getElementById('kpis');
  const analyticsEl = document.getElementById('tr-graded-analytics');
  if (kpisEl) kpisEl.classList.toggle('hidden', !isArenaOnlyProv && shown.length === 0);
  if (analyticsEl) analyticsEl.classList.toggle('hidden', isArenaOnlyProv || shown.length === 0);

  const bannerEl = document.getElementById('tr-chart-banner');
  if (bannerEl) {
    const spLbl = spF === 'ALL' ? 'all 5 sports' : spF;
    const scopeLbl = arScope === 'MATCHED' ? 'Matched Head-to-Head' : 'All Logged Coverage';
    if (isArenaOnlyProv) {
      const mNote = (arScope === 'MATCHED' && matchedStat && matchedStat.settled > 0)
        ? `Matched H2H (${matchedStat.settled} identical mkts): Brier <b>${Number(matchedStat.brier).toFixed(4)}</b>, Maker CLV <b>${matchedStat.mean_maker_clv_cents != null ? (matchedStat.mean_maker_clv_cents >= 0 ? '+' : '') + Number(matchedStat.mean_maker_clv_cents).toFixed(2) + 'c' : '—'}</b>.`
        : `${liveStat.wins || 0}W&ndash;${liveStat.losses || 0}L own +EV contracts graded &bull; ${liveStat.pending || 0} live contracts.`;
      bannerEl.innerHTML = `<span><b>Inspecting <span style="color:var(--mint);">${escHtml(provLabels[modF])}</span> (${escHtml(spLbl)} &bull; ${scopeLbl}):</b> OOS walk-forward benchmark &amp; live Arena tracking (${mNote})</span>`;
    } else if (shown.length === 0) {
      const arNote = (liveStat.settled || 0) > 0
        ? ` Arena live record (${escHtml(spLbl)}): <b>${liveStat.wins}W&ndash;${liveStat.losses}L</b> (${liveStat.settled} contracts).`
        : '';
      bannerEl.innerHTML = `<span><b style="color:var(--mint);">No Graded Paper Ledger Plays (${escHtml(spLbl)})</b> &mdash;${arNote} Detailed calibration &amp; edge-bucket charts populate as paper ledger contracts grade.</span>`;
    } else {
      const agVersTxt = [...new Set(shown.map(t => t.model_version).filter(Boolean))].sort().join(', ');
      const tierTxt = tiF === 'CLEAN' ? 'standard plays only' : (tiF === 'CHECK_INJURY' ? 'flagged outliers only' : 'all graded plays');
      const arNote = (arScope === 'MATCHED' && matchedStat && matchedStat.settled > 0)
        ? ` &bull; Matched H2H (${matchedStat.settled} mkts): Brier <b>${Number(matchedStat.brier).toFixed(4)}</b>`
        : ((liveStat.settled || 0) > 0 ? ` &bull; Arena own +EV (${escHtml(spLbl)}): <b>${liveStat.wins}W&ndash;${liveStat.losses}L</b>` : '');
      bannerEl.innerHTML = `<span><b>Charts &amp; KPIs below:</b> <b style="color:var(--mint);">Antigravity Paper Ledger</b> (${shown.length} graded contracts &bull; ${tierTxt} &bull; ${escHtml(agVersTxt || 'current production')})${arNote}.</span>`;
    }
  }

  const scopeParts = [
    provLabels[modF] || modF,
    spF !== 'ALL' ? spF : '5 Sports',
    arScope === 'MATCHED' ? 'Matched H2H' : 'All Coverage',
    btF !== 'ALL' ? btF : null,
    tiF === 'CLEAN' ? 'Standard Plays' : (tiF === 'CHECK_INJURY' ? 'Flagged Outliers' : null),
    dtF === 'CURRENT' ? 'Current Models' : (dtF === 'LATEST' ? (latestDate || 'Latest') : (dtF !== 'ALL' ? dtF : 'All History')),
  ].filter(Boolean);
  const scopeBadge = document.getElementById('tr-scope-badge');

  if (isArenaOnlyProv) {
    const oosBySport = DATA?.model_arena?.oos_leaderboard?.by_sport || {};
    const oosSports = spF !== 'ALL' ? [spF] : TR_SPORTS;
    const oosHits = oosSports.map(s => (oosBySport[s] || []).find(r => String(r.provider || '').toLowerCase() === modF)).filter(Boolean);
    const avgLL = oosHits.length ? (oosHits.reduce((a, r) => a + Number(r.log_loss), 0) / oosHits.length) : null;
    const avgBr = oosHits.length ? (oosHits.reduce((a, r) => a + Number(r.brier), 0) / oosHits.length) : null;
    const wins1 = oosSports.filter(s => {
      const rs = (oosBySport[s] || []).filter(r => ['gemini', 'openai', 'claude'].includes(String(r.provider || '').toLowerCase()));
      if (!rs.length) return false;
      const best = Math.min(...rs.map(r => Number(r.log_loss ?? 99)));
      const mine = rs.find(r => String(r.provider || '').toLowerCase() === modF);
      return mine && Math.abs(Number(mine.log_loss) - best) < 1e-6;
    }).length;
    const activeArenaSt = (arScope === 'MATCHED' && matchedStat && matchedStat.settled > 0) ? matchedStat : liveStat;
    const mkrClvV = activeArenaSt.mean_maker_clv_cents;
    const tkrClvV = activeArenaSt.mean_clv_cents;
    const clvValHtml = mkrClvV != null
      ? `<span class="${cls(mkrClvV)}">${mkrClvV >= 0 ? '+' : ''}${Number(mkrClvV).toFixed(2)}c</span>`
      : (tkrClvV != null ? `<span class="${cls(tkrClvV)}">${tkrClvV >= 0 ? '+' : ''}${Number(tkrClvV).toFixed(2)}c</span>` : '&mdash;');
    const clvSubHtml = mkrClvV != null
      ? `Maker beat close ${activeArenaSt.maker_beat_close_pct != null ? Number(activeArenaSt.maker_beat_close_pct).toFixed(1) + '%' : '—'} &bull; Taker CLV ${tkrClvV != null ? (tkrClvV >= 0 ? '+' : '') + Number(tkrClvV).toFixed(2) + 'c' : '—'}`
      : (activeArenaSt.beat_close_pct != null ? `Beat close ${Number(activeArenaSt.beat_close_pct).toFixed(1)}% (${activeArenaSt.clv_count || 0} settled contracts)` : 'Awaiting settled close quotes');
    if (scopeBadge) scopeBadge.textContent = `${scopeParts.join(' • ')} (${liveStat.settled || 0} graded / ${liveStat.pending || 0} live contracts)`;
    document.getElementById('kpis').innerHTML = [
      ['OOS Log-Loss (Walk-Forward)', avgLL != null ? avgLL.toFixed(4) : '&mdash;', `${oosHits.length}/${oosSports.length} sport(s) verified &bull; #1 in ${wins1}/${oosSports.length}`],
      ['OOS Brier Score', avgBr != null ? avgBr.toFixed(4) : '&mdash;', 'Lower is better (walk-forward out-of-sample)'],
      ['Live Graded Record', (liveStat.settled || 0) > 0 ? `${liveStat.wins}W&ndash;${liveStat.losses}L` : `0 graded`, `${liveStat.pending || 0} live upcoming contracts tracked`],
      ['Maker / Taker CLV', clvValHtml, clvSubHtml],
    ].map(([lbl, v, s]) => `<div class="kpi"><div class="kpi-l">${lbl}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
  } else {
    if (scopeBadge) scopeBadge.textContent = `${scopeParts.join(' • ')} (${shown.length} graded contracts)`;
  }

  const n = shown.length;
  const w = shown.filter(t => t.status === 'WON').length;
  const l = shown.filter(t => t.status === 'LOST').length;
  const wrPct = n ? (100 * w / n) : null;
  const _predP = t => {
    const p = t.raw_model_prob != null ? Number(t.raw_model_prob) : (t.blended_prob != null ? Number(t.blended_prob) : null);
    return (p != null && Number.isFinite(p) && p > 0 && p < 1) ? p : null;
  };
  const expProbs = shown.map(_predP).filter(v => v != null);
  const expWrPct = expProbs.length ? (100 * expProbs.reduce((a, b) => a + b, 0) / expProbs.length) : null;
  const wrDelta = (wrPct != null && expWrPct != null) ? (wrPct - expWrPct) : null;

  const staked = shown.reduce((a, t) => a + Number(t.paper_stake_usd || 0), 0);
  const tPnl = shown.reduce((a, t) => a + Number(t.paper_pnl_usd || 0), 0);
  const mPnl = shown.reduce((a, t) => a + Number(t.maker_paper_pnl_usd != null ? t.maker_paper_pnl_usd : (t.paper_pnl_usd || 0)), 0);
  const mRoi = staked > 0 ? (100 * mPnl / staked) : null;
  const tRoi = staked > 0 ? (100 * tPnl / staked) : null;

  const clvRows = shown.filter(t => t.clv_cents != null && Number.isFinite(Number(t.clv_cents)));
  const meanClv = clvRows.length ? (clvRows.reduce((a, t) => a + Number(t.clv_cents), 0) / clvRows.length) : null;
  const beatClose = clvRows.length ? (100 * clvRows.filter(t => Number(t.clv_cents) > 0).length / clvRows.length) : null;
  const mkrClvVals = shown.map(t => {
    if (t.maker_clv_cents != null && Number.isFinite(Number(t.maker_clv_cents))) return Number(t.maker_clv_cents);
    if (t.clv_cents != null && t.closing_market_prob != null && t.maker_bid_price != null) {
      const cm = Number(t.closing_market_prob), mb = Number(t.maker_bid_price);
      if (cm > 0 && cm < 1 && mb > 0 && mb < 1) return (cm - mb) * 100.0;
    }
    return null;
  }).filter(v => v != null);
  const meanMkrClv = mkrClvVals.length ? (mkrClvVals.reduce((a, v) => a + v, 0) / mkrClvVals.length) : null;
  const mkrBeatClose = mkrClvVals.length ? (100 * mkrClvVals.filter(v => v > 0).length / mkrClvVals.length) : null;

  // Score projection accuracy across unique games with sim + actual scores
  const gameSeen = new Set();
  const marginErrs = [], totalErrs = [];
  shown.forEach(t => {
    const gk = String(t.event_slug || `${t.event_date}_${t.away_team}_${t.home_team}`);
    if (gameSeen.has(gk)) return;
    if (t.margin_proj_error != null && t.total_proj_error != null) {
      gameSeen.add(gk);
      marginErrs.push(Number(t.margin_proj_error));
      totalErrs.push(Number(t.total_proj_error));
    }
  });
  const mMae = marginErrs.length ? (marginErrs.reduce((a, v) => a + Math.abs(v), 0) / marginErrs.length) : null;
  const tMae = totalErrs.length ? (totalErrs.reduce((a, v) => a + Math.abs(v), 0) / totalErrs.length) : null;

  // 1. Dynamic KPI Strip (when All 3 or Gemini selected)
  if (!isArenaOnlyProv) {
    const wrDeltaHtml = wrDelta != null ? ` (<span class="${wrDelta >= 0 ? 'pos' : 'neg'}">${wrDelta >= 0 ? '+' : ''}${wrDelta.toFixed(1)}%</span>)` : '';
    const clvPrimary = meanMkrClv != null
      ? `<span class="${cls(meanMkrClv)}">${meanMkrClv >= 0 ? '+' : ''}${meanMkrClv.toFixed(2)}c</span> <span style="font-size:12px;color:var(--muted);">mkr</span>`
      : (meanClv != null ? `<span class="${cls(meanClv)}">${meanClv >= 0 ? '+' : ''}${meanClv.toFixed(2)}c</span>` : '&mdash;');
    const clvSub = meanMkrClv != null
      ? `Mkr beat close ${mkrBeatClose.toFixed(0)}% (${mkrClvVals.length}) &bull; Taker CLV ${meanClv != null ? `<span class="${cls(meanClv)}">${meanClv >= 0 ? '+' : ''}${meanClv.toFixed(2)}c</span>` : '—'}`
      : (clvRows.length ? `Beat close ${beatClose.toFixed(0)}% across ${clvRows.length}/${n} plays` : 'No pre-tipoff closing lines saved yet');
    document.getElementById('kpis').innerHTML = [
      ['Record vs Expected Win Rate', n ? `${w}W&ndash;${l}L` : '&mdash;', n ? `${wrPct.toFixed(1)}% actual vs ${expWrPct != null ? expWrPct.toFixed(1) + '%' : '—'} exp${wrDeltaHtml}` : 'No plays in filter'],
      ['ROI (At My Bid / Fill Now)', mRoi != null ? `<span class="${cls(mRoi)}">${fmtPct(mRoi)}</span>` : '&mdash;', mRoi != null ? `Bid ${fmt$(mPnl)} &bull; Fill now <span class="${cls(tRoi)}">${fmtPct(tRoi)}</span> (${fmt$(tPnl)})` : 'No staked plays'],
      ['Closing Line Value (Maker / Taker)', clvPrimary, clvSub],
      ['Projection Accuracy (MAE)', mMae != null ? `${mMae.toFixed(1)} <span style="font-size:13px;color:var(--muted);">pts</span>` : '&mdash;', mMae != null ? `Margin MAE ${mMae.toFixed(1)} &bull; Total MAE ${tMae.toFixed(1)} (${marginErrs.length} games)` : 'No final game scores in filter'],
    ].map(([lbl, v, s]) => `<div class="kpi"><div class="kpi-l">${lbl}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
  }

  // 2. Calibration Chart SVG (Predicted Win % vs Actual Win %)
  const calSvg = document.getElementById('cal-chart');
  const calPill = document.getElementById('cal-brier-pill');
  const calPairs = shown.map(t => {
    const p = _predP(t);
    const y = t.status === 'WON' ? 1 : (t.status === 'LOST' ? 0 : null);
    const mp = t.market_mid_prob != null ? Number(t.market_mid_prob) : (t.price_paid != null ? Number(t.price_paid) : null);
    return (p != null && y != null) ? { p, y, mp } : null;
  }).filter(Boolean);
  if (calPairs.length < 3) {
    if (calPill) calPill.textContent = 'Need ≥3 graded plays';
    if (calSvg) calSvg.innerHTML = `<text x="350" y="125" text-anchor="middle" fill="#94a3b8" font-size="13">Need at least 3 graded plays in this filter for calibration chart.</text>`;
  } else {
    const modBrier = calPairs.reduce((a, r) => a + (r.p - r.y) ** 2, 0) / calPairs.length;
    const mktPairs = calPairs.filter(r => r.mp != null && r.mp > 0 && r.mp < 1);
    const mktBrier = mktPairs.length ? (mktPairs.reduce((a, r) => a + (r.mp - r.y) ** 2, 0) / mktPairs.length) : null;
    if (calPill) calPill.innerHTML = `Brier <b>${modBrier.toFixed(4)}</b>${mktBrier != null ? ` vs Mkt ${mktBrier.toFixed(4)}` : ''} (N=${calPairs.length})`;

    const bins = [
      [0.0, 0.35], [0.35, 0.45], [0.45, 0.55], [0.55, 0.65], [0.65, 0.75], [0.75, 1.01]
    ].map(([lo, hi]) => {
      const sub = calPairs.filter(r => r.p >= lo && r.p < hi);
      if (!sub.length) return null;
      return {
        n: sub.length,
        pred: sub.reduce((a, r) => a + r.p, 0) / sub.length,
        act: sub.reduce((a, r) => a + r.y, 0) / sub.length,
      };
    }).filter(Boolean);

    const W = 700, H = 240, pL = 48, pR = 24, pT = 20, pB = 34;
    const sx = v => pL + v * (W - pL - pR);
    const sy = v => H - pB - v * (H - pT - pB);
    const grid = [0.2, 0.4, 0.6, 0.8].map(g =>
      `<line x1="${pL}" y1="${sy(g).toFixed(1)}" x2="${W - pR}" y2="${sy(g).toFixed(1)}" stroke="#1e293b" stroke-width="1"/>` +
      `<text x="${pL - 8}" y="${(sy(g) + 4).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10">${Math.round(g * 100)}%</text>` +
      `<text x="${sx(g).toFixed(1)}" y="${H - 12}" text-anchor="middle" fill="#64748b" font-size="10">${Math.round(g * 100)}%</text>`
    ).join('');
    const poly = bins.map((b, i) => `${i === 0 ? 'M' : 'L'}${sx(b.pred).toFixed(1)},${sy(b.act).toFixed(1)}`).join(' ');
    const dots = bins.map(b => {
      const r = Math.min(12, Math.max(4.5, 3.5 + Math.sqrt(b.n) * 1.4));
      const cx = sx(b.pred).toFixed(1), cy = sy(b.act).toFixed(1);
      const col = Math.abs(b.act - b.pred) <= 0.08 ? '#22c55e' : (b.act > b.pred ? '#38bdf8' : '#f59e0b');
      return `<circle cx="${cx}" cy="${cy}" r="${r.toFixed(1)}" fill="${col}" fill-opacity="0.85" stroke="#0b1120" stroke-width="1.5">` +
        `<title>Predicted ${(b.pred * 100).toFixed(1)}% vs Actual ${(b.act * 100).toFixed(1)}% (N=${b.n})</title></circle>` +
        `<text x="${cx}" y="${(sy(b.act) - r - 4).toFixed(1)}" text-anchor="middle" fill="#cbd5e1" font-size="10">${Math.round(b.act * 100)}% (n=${b.n})</text>`;
    }).join('');
    if (calSvg) {
      calSvg.innerHTML = `${grid}
        <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#475569" stroke-dasharray="5 5" stroke-width="1.3"/>
        <path d="${poly}" fill="none" stroke="#38bdf8" stroke-width="2" stroke-opacity="0.7"/>
        ${dots}
        <text x="${W / 2}" y="${H - 1}" text-anchor="middle" fill="#94a3b8" font-size="10.5">Predicted Model Win % (dashed = perfect calibration)</text>`;
    }
  }

  // 3. Filtered Cumulative Return Curve SVG
  const eqSvg = document.getElementById('eq-chart');
  const chrono = [...shown].reverse();
  if (chrono.length < 2) {
    if (eqSvg) eqSvg.innerHTML = `<text x="350" y="125" text-anchor="middle" fill="#94a3b8" font-size="13">Need at least 2 graded plays for return curve.</text>`;
  } else {
    let mc = 0, tc = 0;
    const pts = [{ m: 0, t: 0 }];
    chrono.forEach(r => {
      mc += Number(r.maker_paper_pnl_usd != null ? r.maker_paper_pnl_usd : (r.paper_pnl_usd || 0));
      tc += Number(r.paper_pnl_usd || 0);
      pts.push({ m: mc, t: tc });
    });
    const vals = pts.flatMap(p => [p.m, p.t, 0]);
    const mn = Math.min(...vals) - 5, mx = Math.max(...vals) + 5, W = 700, H = 240, pad = 36;
    const x = i => pad + (i / (pts.length - 1)) * (W - 2 * pad);
    const y = v => H - pad - ((v - mn) / Math.max(1, mx - mn)) * (H - 2 * pad);
    const path = k => pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(p[k]).toFixed(1)}`).join(' ');
    if (eqSvg) {
      eqSvg.innerHTML = `<line x1="${pad}" y1="${y(0).toFixed(1)}" x2="${W - pad}" y2="${y(0).toFixed(1)}" stroke="#334155" stroke-dasharray="4 4"/>
        <path d="${path('m')}" fill="none" stroke="#22c55e" stroke-width="2.4"/>
        <path d="${path('t')}" fill="none" stroke="#38bdf8" stroke-width="2.1"/>
        <text x="${W - pad}" y="${Math.max(16, y(mc) - 6).toFixed(1)}" text-anchor="end" fill="#4ade80" font-size="11" font-weight="700">Bid ${fmt$(mc)}</text>
        <text x="${W - pad}" y="${Math.min(H - 8, y(tc) + 14).toFixed(1)}" text-anchor="end" fill="#38bdf8" font-size="11" font-weight="700">Now ${fmt$(tc)}</text>`;
    }
  }

  // 4. Results by Edge Bucket Table
  const ebDefs = [
    ['< 2%', -999, 2],
    ['2% – 5%', 2, 5],
    ['5% – 8%', 5, 8],
    ['8% – 12%', 8, 12],
    ['12%+', 12, 999],
  ];
  const ebTbl = document.getElementById('edge-bucket-tbl');
  if (ebTbl) {
    const ebRows = ebDefs.map(([lbl, lo, hi]) => {
      const sub = shown.filter(t => {
        const p = _predP(t);
        const bid = Number(t.maker_bid_price != null ? t.maker_bid_price : (t.price_paid || 0.5));
        if (p == null) return false;
        const e = (p - bid) * 100;
        return e >= lo && e < hi;
      });
      if (!sub.length) return `<tr><td><b>${lbl}</b></td><td class="num">0</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>`;
      const sw = sub.filter(t => t.status === 'WON').length;
      const sl = sub.filter(t => t.status === 'LOST').length;
      const swr = 100 * sw / sub.length;
      const sexp = 100 * sub.reduce((a, t) => a + (_predP(t) || 0.5), 0) / sub.length;
      const sst = sub.reduce((a, t) => a + Number(t.paper_stake_usd || 0), 0);
      const sm = sub.reduce((a, t) => a + Number(t.maker_paper_pnl_usd != null ? t.maker_paper_pnl_usd : (t.paper_pnl_usd || 0)), 0);
      const st = sub.reduce((a, t) => a + Number(t.paper_pnl_usd || 0), 0);
      const smr = sst > 0 ? 100 * sm / sst : null;
      const str = sst > 0 ? 100 * st / sst : null;
      const sclv = sub.filter(t => t.clv_cents != null);
      const mclv = sclv.length ? (sclv.reduce((a, t) => a + Number(t.clv_cents), 0) / sclv.length) : null;
      return `<tr>
        <td><b>${lbl}</b></td>
        <td class="num">${sub.length}</td>
        <td class="num">${sw}W&ndash;${sl}L</td>
        <td class="num">${swr.toFixed(1)}% <span class="sub">(${sexp.toFixed(1)}%)</span></td>
        <td class="num ${cls(smr)}"><b>${smr != null ? fmtPct(smr) : '&mdash;'}</b></td>
        <td class="num ${cls(str)}">${str != null ? fmtPct(str) : '&mdash;'}</td>
        <td class="num ${cls(mclv)}">${mclv != null ? (mclv >= 0 ? '+' : '') + mclv.toFixed(1) + 'c' : '&mdash;'}</td>
      </tr>`;
    }).join('');
    ebTbl.innerHTML = `<thead><tr><th>Edge Bucket</th><th class="num">Plays</th><th class="num">Record</th><th class="num">Win % (Exp)</th><th class="num">Bid ROI</th><th class="num">Fill Now</th><th class="num">CLV</th></tr></thead><tbody>${ebRows}</tbody>`;
  }

  // 5. Projection Accuracy vs Final Scores Table (grouped by sport)
  const paTbl = document.getElementById('proj-acc-tbl');
  if (paTbl) {
    const bySp = {};
    const seenGameSp = new Set();
    shown.forEach(t => {
      if (t.margin_proj_error == null || t.total_proj_error == null) return;
      const sp = String(t.sport || 'OTHER').toUpperCase();
      const gk = `${sp}|${t.event_slug || t.event_date + '_' + t.away_team + '_' + t.home_team}`;
      if (seenGameSp.has(gk)) return;
      seenGameSp.add(gk);
      if (!bySp[sp]) bySp[sp] = { mErr: [], tErr: [] };
      bySp[sp].mErr.push(Number(t.margin_proj_error));
      bySp[sp].tErr.push(Number(t.total_proj_error));
    });
    const spKeys = Object.keys(bySp).sort();
    const paRows = spKeys.map(sp => {
      const g = bySp[sp];
      const ng = g.mErr.length;
      const mM = g.mErr.reduce((a, v) => a + Math.abs(v), 0) / ng;
      const mB = g.mErr.reduce((a, v) => a + v, 0) / ng;
      const tM = g.tErr.reduce((a, v) => a + Math.abs(v), 0) / ng;
      const tB = g.tErr.reduce((a, v) => a + v, 0) / ng;
      return `<tr>
        <td><span class="badge b-spt">${escHtml(sp)}</span></td>
        <td class="num">${ng}</td>
        <td class="num"><b>${mM.toFixed(2)}</b></td>
        <td class="num ${Math.abs(mB) > 2 ? 'warn' : ''}">${mB >= 0 ? '+' : ''}${mB.toFixed(2)}</td>
        <td class="num"><b>${tM.toFixed(2)}</b></td>
        <td class="num ${Math.abs(tB) > 2 ? 'warn' : ''}">${tB >= 0 ? '+' : ''}${tB.toFixed(2)}</td>
      </tr>`;
    }).join('');
    paTbl.innerHTML = paRows
      ? `<thead><tr><th>Sport</th><th class="num">Games</th><th class="num">Margin MAE</th><th class="num">Margin Bias</th><th class="num">Total MAE</th><th class="num">Total Bias</th></tr></thead><tbody>${paRows}</tbody>`
      : `<tbody><tr><td style="color:var(--muted);padding:14px;text-align:center;">No games with stored score projections &amp; final scores in this filter.</td></tr></tbody>`;
  }

  // 6. Graded Plays Ledger (showing Model, Proj vs Line, Final, Bid/Close, CLV, Result, Return; dash when missing)
  const sumEl = document.getElementById('gr-summary');
  if (sumEl) {
    sumEl.innerHTML = n ? `
      <span class="pill ${w >= l ? 'live' : ''}"><b>${w}W&ndash;${l}L</b> (${wrPct.toFixed(1)}%)</span>
      <span class="pill">Bid ROI: <b class="${cls(mRoi)}" style="margin-left:3px;">${mRoi != null ? fmtPct(mRoi) : '—'}</b></span>
      <span class="pill">CLV: <b class="${cls(meanClv)}" style="margin-left:3px;">${meanClv != null ? (meanClv >= 0 ? '+' : '') + meanClv.toFixed(2) + 'c' : '—'}</b></span>` : '';
  }

  const tbl = document.getElementById('graded-hist-tbl');
  if (tbl) {
    tbl.innerHTML = `<thead><tr><th>Date</th><th>Model</th><th>Sport / Type</th><th>Play</th><th>Proj vs Line</th><th>Final</th><th class="num">Bid / Close</th><th class="num">CLV</th><th>Result</th><th class="num">Return</th></tr></thead>
      <tbody>${shown.map(t => {
        const matchup = (t.away_team && t.home_team) ? `${t.away_team} @ ${t.home_team}` : (t.event_slug || '');
        const mkr = t.maker_bid_price != null ? Number(t.maker_bid_price) * 100 : (t.price_paid != null ? Number(t.price_paid) * 100 : null);
        const clsPx = t.closing_side_price != null ? Number(t.closing_side_price) * 100 : null;
        const clv = t.clv_cents != null ? Number(t.clv_cents) : null;
        const fin = t.final_score || (t.actual_away_score != null ? `${Math.round(t.actual_away_score)}–${Math.round(t.actual_home_score)}` : (t.actual_stat != null ? `Stat ${t.actual_stat}` : '—'));
        const isChk = t.confidence_tier === 'CHECK INJURY';
        const isStaked = Number(t.paper_stake_usd || 0) > 0;
        const mp = t.maker_paper_pnl_usd != null ? t.maker_paper_pnl_usd : t.paper_pnl_usd;
        const retCell = isStaked
          ? `<td class="num ${cls(mp)}"><b>${mp != null ? fmt$(mp) : '&mdash;'}</b></td>`
          : `<td class="num"><span class="sub" title="Unstaked outlier">Tracked</span></td>`;
        const chkPill = isChk ? ' ' + _sportCheckBadge(t, true) : '';
        const bt = t.bet_type || t.market_type || '';
        return `<tr data-slug="${escHtml(t.market_slug || '')}" data-side="${escHtml(t.side || '')}" data-done="1">
          <td>${escHtml((t.event_date || '').slice(5))}</td>
          <td>${t.model_version ? `<span class="badge b-mod">${escHtml(t.model_version)}</span>` : '&mdash;'}</td>
          <td><span class="badge b-spt">${escHtml(t.sport || '')}</span> <span class="sub">${escHtml(bt)}</span></td>
          <td><b>${escHtml(cleanSelection(t.selection))}</b>${chkPill}<div class="pk-tiny">${escHtml(matchup)}</div></td>
          <td>${t.proj_display ? escHtml(t.proj_display) : '&mdash;'}</td>
          <td>${escHtml(String(fin))}</td>
          <td class="num"><span class="blue">${mkr != null ? mkr.toFixed(1) + 'c' : '&mdash;'}</span> / ${clsPx != null ? clsPx.toFixed(1) + 'c' : '&mdash;'}</td>
          <td class="num ${cls(clv)}">${clv != null ? (clv >= 0 ? '+' : '') + clv.toFixed(1) + 'c' : '&mdash;'}</td>
          <td><span class="badge ${t.status === 'WON' ? 'b-ap' : 'b-inj'}">${escHtml(t.status || '—')}</span></td>
          ${retCell}
        </tr>`;
      }).join('') || '<tr><td colspan="10" style="color:var(--muted);padding:16px;text-align:center;">No graded plays match these filters.</td></tr>'}</tbody>`;
  }
}

function renderGradedHistory() { renderModelTracking(); }

function renderBreakdown(key) {
  CUR_BREAK = key;
  const rows = Object.entries(DATA[key] || {}).map(([k, s]) => `<tr>
    <td><b>${escHtml(k)}</b></td><td class="num">${s.wins??0}W&ndash;${s.losses??0}L</td>
    <td class="num">${s.win_rate_pct??'-'}% <span class="sub">(${s.exp_win_rate_pct??'-'}%)</span></td>
    <td class="num ${cls(s.maker_roi_pct)}">${fmtPct(s.maker_roi_pct)} <span class="sub">(${fmt$(s.maker_pnl_usd)})</span></td>
    <td class="num ${cls(s.taker_roi_pct)}">${fmtPct(s.taker_roi_pct)} <span class="sub">(${fmt$(s.taker_pnl_usd)})</span></td>
    <td class="num ${cls(s.mean_clv_cents)}">${s.mean_clv_cents!=null?(s.mean_clv_cents>=0?'+':'')+s.mean_clv_cents.toFixed(1)+'c':'-'}</td>
  </tr>`).join('');
  document.getElementById('break-tbl').innerHTML = `<thead><tr><th>Bucket</th><th class="num">W&ndash;L</th><th class="num">Win% (Exp)</th><th class="num">Maker ($0 Fee)</th><th class="num">Instant Fill</th><th class="num">CLV</th></tr></thead><tbody>${rows}</tbody>`;
}

function switchBreak(key, btn) {
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderBreakdown(key);
}

function setMmUniverse(u, btn) {
  CUR_MM_UNIV = u;
  document.querySelectorAll('#mm-univ-tabs .sp-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderMarketMaker();
}

function renderMarketMaker() {
  const mm = (DATA && DATA.market_maker) ? DATA.market_maker : {};
  const allQuotes = Array.isArray(mm.quotes) ? mm.quotes : [];
  const cntEl = document.getElementById('mm-cnt');
  if (cntEl) cntEl.textContent = allQuotes.length;

  const metaEl = document.getElementById('mm-meta-txt');
  const ws = mm.ws_status || {};
  if (metaEl) {
    const wsTxt = ws.connected
      ? `WS LIVE (${ws.l2_books_live||0} L2 • ${(ws.total_trades_seen||0).toLocaleString()} trades)`
      : (ws.l2_books_live ? `WS Cached (${ws.l2_books_live} L2)` : 'WS Standby');
    const wallTxt = (mm.wall_blocked_count || 0) > 0 ? ` • Anti-Wall filtered ${mm.wall_blocked_count}` : '';
    const ghostTxt = (mm.ghost_blocked_count || 0) > 0 ? ` • Ghost-Book filtered ${mm.ghost_blocked_count}` : '';
    metaEl.textContent = mm.generated_utc
      ? `${wsTxt} • Scanned ${(mm.candidates_scanned||0).toLocaleString()} mkts • ${mm.books_verified||0} L2 verified${wallTxt}${ghostTxt} • ${String(mm.generated_utc).slice(11,16)} UTC`
      : `${wsTxt} • No Maker scan yet — click Scan Maker Books.`;
  }

  // 1. Shadow MM Live Scoreboard + Hostile Go/No-Go Stress Test KPIs
  const sh = mm.shadow_summary || {};
  const hs = sh.hostile_stress || {};
  const fd = sh.fill_diagnostics || {};
  const kpiEl = document.getElementById('mm-shadow-kpis');
  if (kpiEl) {
    const mk = sh.avg_markout_cents;
    const sc = sh.avg_spread_captured_cents;
    const vText = hs.verdict === 'PASS'
      ? `<span class="pos">PASS</span>`
      : (hs.verdict === 'FAIL' ? `<span class="neg">FAIL</span>` : `<span class="warn">WAIT (${hs.n_fills||0}/${hs.min_fills_required||15})</span>`);
    const wsFillNote = fd.ws_queue_verified_fills ? ` • ${fd.ws_queue_verified_fills} WS-queue` : '';
    kpiEl.innerHTML = [
      ['Shadow Quotes', `${sh.open_quotes ?? 0} Open`, `${sh.total_posted ?? 0} posted • ${sh.filled_quotes ?? 0} filled (${Number(sh.fill_rate_pct||0).toFixed(1)}%)${wsFillNote}`],
      ['2-Sided Round-Trips', `${sh.matched_round_trips ?? 0} Matched`, `Locked spread ${fmt$(sh.locked_round_trip_pnl_usd ?? 0)}`],
      ['Spread vs. Markout', `${sc!=null ? '+'+Number(sc).toFixed(1)+'c' : 'n/a'} <span class="sub">/</span> <span class="${cls(mk)}">${mk!=null ? (mk>=0?'+':'')+Number(mk).toFixed(1)+'c' : 'n/a'}</span>`, `Net/ct: ${fd.net_edge_per_contract_cents!=null ? (fd.net_edge_per_contract_cents>=0?'+':'')+Number(fd.net_edge_per_contract_cents).toFixed(2)+'c' : 'n/a'}`],
      ['Raw Shadow PnL', `<span class="${cls(sh.total_shadow_pnl_usd)}">${fmt$(sh.total_shadow_pnl_usd ?? 0)}</span>`, `$0 rewards • Realized ${fmt$(sh.realized_pnl_usd ?? 0)}`],
      ['Hostile Go/No-Go', vText, `2x adverse + -0.5c: ${fmt$(hs.hostile_pnl_usd ?? 0)}`],
      ['Live Stream & Shield', ws.connected ? `<span class="pos">WS LIVE</span>` : `<span class="blue">${sh.toxic_pulls_avoided ?? 0} Pulls</span>`, `${ws.l2_books_live ?? 0} L2 • ${sh.toxic_pulls_avoided ?? 0} toxic pulls • ${sh.hysteresis_holds ?? 0} holds`],
    ].map(([l,v,s]) => `<div class="kpi"><div class="kpi-l">${l}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
  }

  // 1b. Correlated Factor Exposure Strip (TEAM:* / CONF:* / EVENT:*)
  const facBar = document.getElementById('mm-factor-bar');
  const factors = Array.isArray(mm.factor_exposure) ? mm.factor_exposure : [];
  if (facBar) {
    if (factors.length) {
      facBar.classList.remove('hidden');
      facBar.innerHTML = `<div class="bar-row" style="gap:8px;">
        <b style="font-size:12px;white-space:nowrap;">Correlated Portfolio Factor Risk (&minus;&lambda;<sub>C</sub>C<sub>t</sub> Active):</b>
        <div style="display:flex;gap:7px;flex-wrap:wrap;flex:1;">
          ${factors.slice(0, 6).map(f => {
            const cCls = f.risk_level === 'HIGH' ? 'b-inj' : (f.risk_level === 'MED' ? 'b-gold' : 'b-spt');
            const dir = Number(f.net_usd) >= 0 ? 'LONG' : 'SHORT';
            return `<span class="badge ${cCls}" title="Correlated skew automatically shades quotes on all ${escHtml(f.factor)} markets">${escHtml(f.factor)}: ${dir} $${Math.round(Math.abs(Number(f.net_usd||0))).toLocaleString()} (${f.positions_count} pos)</span>`;
          }).join('')}
        </div>
      </div>`;
    } else {
      facBar.classList.add('hidden');
    }
  }

  // 2. Filter quotes (with Ghost-Book protection on both fresh and cached scans)
  const modeF = document.getElementById('mm-mode')?.value || 'ALL';
  const maxTox = parseInt(document.getElementById('mm-tox')?.value || '50', 10);
  const bookF = document.getElementById('mm-book-filter')?.value || 'REAL';
  const ladderMode = document.getElementById('mm-ladder-mode')?.value || '1level';
  const qStr = (document.getElementById('mm-search')?.value || '').trim().toLowerCase();
  const pairBudget = Math.max(10, parseFloat(document.getElementById('mm-leg-usd')?.value || '100') || 100);

  const _isGhostQuote = (q) => {
    if (q.ghost_book) return true;
    const verified = Boolean(q.book_verified);
    const anchored = Boolean(q.has_external_anchor);
    if (!verified && !anchored) return true;
    if (verified) {
      const bd = Number(q.bid_depth_top3_usd ?? 0);
      const ad = Number(q.ask_depth_top3_usd ?? 0);
      const td = Number(q.total_depth_top3_usd ?? (bd + ad));
      if (Math.min(bd, ad) < 25 || td < 100) return true;
    }
    return false;
  };

  const filtered = allQuotes.filter(q => {
    if (CUR_MM_UNIV !== 'ALL' && q.universe !== CUR_MM_UNIV) return false;
    if (modeF !== 'ALL' && q.strategy_type !== modeF) return false;
    if (Number(q.toxicity_score || 0) > maxTox) return false;
    if (bookF === 'REAL' && _isGhostQuote(q)) return false;
    if (qStr) {
      const hay = `${q.question||''} ${q.event_title||''} ${q.sport||''} ${q.market_slug||''}`.toLowerCase();
      if (!qStr.split(/\\s+/).every(tok => hay.includes(tok))) return false;
    }
    return true;
  });
  LAST_MM_QUOTES = filtered;

  const acctOk = Boolean(DATA && DATA.account && DATA.account.connected);
  const tbl = document.getElementById('mm-quotes-tbl');
  if (tbl) {
    tbl.innerHTML = `<thead><tr>
      <th>Market &amp; Correlated Risk</th>
      <th>Strategy &amp; Anchor</th>
      <th class="num">YES BBO / L2 Depth</th>
      <th>Suggested $0-Fee Maker Quote(s)</th>
      <th class="num">Fair &amp; Edge</th>
      <th class="num">Toxicity</th>
      <th style="text-align:center;">Action</th>
    </tr></thead><tbody>${filtered.map((q, idx) => {
      const is2 = q.strategy_type === 'TWO_SIDED_SPREAD' && q.two_sided;
      const isGhost = _isGhostQuote(q);
      const ts = q.two_sided;
      const dm = q.directional;
      const stratBadge = is2
        ? `<span class="badge b-gold">2-SIDED SPREAD</span>`
        : `<span class="badge b-sharp">DIR MAKER +EV</span>`;
      const univTag = q.universe === 'NFL_PROPS' ? 'NFL Props' : (q.universe === 'FUTURES_AWARDS' ? 'Futures' : q.sport);
      const heldUsd = Number(q.held_net_yes_usd || 0);
      const corrUsd = Number(q.correlated_yes_usd || 0);
      const invBadge = Math.abs(heldUsd) >= 1
        ? `<span class="badge b-ap" title="Direct inventory skew ${Number(q.inventory_skew_cents||0).toFixed(2)}c">HELD ${heldUsd>0?'YES':'NO'} $${Math.round(Math.abs(heldUsd))}</span>`
        : '';
      const corrBadge = Math.abs(corrUsd) >= 50
        ? `<span class="badge b-inj" title="Correlated factor ${escHtml(q.dominant_factor||'')} skew ${Number(q.correlated_skew_cents||0).toFixed(2)}c">CORR ${escHtml(String(q.dominant_factor||'').replace('TEAM:NFL:',''))} $${Math.round(Math.abs(corrUsd))}</span>`
        : '';
      const verBadge = q.book_verified
        ? `<span class="badge ${q.book_source==='WS_L2'?'b-ap':'b-a'}" title="${q.book_source==='WS_L2'?'Real-time WebSocket L2 depth verified':'Live REST /book L2 depth verified'}">${q.book_source==='WS_L2'?'WS L2':'L2'}</span>`
        : '';
      const ghostBadge = isGhost
        ? `<span class="badge b-inj" title="${escHtml(q.ghost_book_reason||'Unverified or paper-thin ghost book — inspect live book before quoting')}">GHOST BOOK</span>`
        : '';
      const sweetBadge = (!isGhost && is2 && ts.uncrowded_sweet_spot)
        ? `<span class="badge b-ap" title="Verified uncrowded 3c+ spread with <=$1,500 queue ahead">UNCROWDED</span>`
        : (q.wall_blocked ? `<span class="badge b-gold" title="${escHtml(q.wall_block_reason||'Crowded wall filtered from 2-sided quoting')}">WALL-SKIP</span>` : '');
      const rewBadge = q.reward_eligible ? `<span class="badge b-mod" title="Polymarket US sports liquidity-reward market family (excluded from raw PnL)">REWARD</span>` : '';
      const cohBadge = (q.event_overround != null)
        ? `<span class="badge b-spt" title="Joint Sum-to-1 overround across ${q.event_outcomes_count||0} outcomes">Sum ${(Number(q.event_overround)*100).toFixed(1)}%</span>`
        : '';
      const depthTxt = q.total_depth_top3_usd != null
        ? `$${Math.round(q.total_depth_top3_usd).toLocaleString()} &bull; OBI ${(Number(q.obi||0)>=0?'+':'')}${Number(q.obi||0).toFixed(2)}`
        : `Spread ${Number(q.spread_cents||0).toFixed(1)}c`;

      let quoteHtml = '-';
      let edgeHtml = '-';
      const use2L = ladderMode === '2level';
      if (is2) {
        const yPrio = String(ts.yes_queue_priority||'').startsWith('FRONT') ? '#1' : 'Join';
        const nPrio = String(ts.no_queue_priority||'').startsWith('FRONT') ? '#1' : 'Join';
        const yL = Array.isArray(ts.yes_ladder) ? ts.yes_ladder : [];
        const nL = Array.isArray(ts.no_ladder) ? ts.no_ladder : [];
        const comb = Number(ts.combined_cost || (Number(ts.yes_bid_quote||0.5) + Number(ts.no_bid_quote||0.5)));
        const eqQty = comb > 0 ? Math.floor(pairBudget / comb) : 0;
        const lockedUsd = eqQty * Math.max(0, 1 - comb);
        const ladSub = (use2L && yL.length >= 2 && nL.length >= 2)
          ? `L1(25%): Y ${(yL[0].price*100).toFixed(1)}c / N ${(nL[0].price*100).toFixed(1)}c &bull; L2(75%): Y ${(yL[1].price*100).toFixed(1)}c / N ${(nL[1].price*100).toFixed(1)}c`
          : `Equal ${eqQty} qty/side ($${(eqQty*Number(ts.yes_bid_quote||0)).toFixed(0)} Y + $${(eqQty*Number(ts.no_bid_quote||0)).toFixed(0)} N) &rarr; +$${lockedUsd.toFixed(2)} locked`;
        quoteHtml = `<div><b class="pos">YES ${(ts.yes_bid_quote*100).toFixed(1)}c</b> <span class="sub">(${yPrio})</span> + <b class="blue">NO ${(ts.no_bid_quote*100).toFixed(1)}c</b> <span class="sub">(${nPrio})</span></div>
          <div class="pk-tiny">${ladSub}</div>`;
        edgeHtml = `<div class="pk-big pos">+${Number(ts.spread_capture_cents||0).toFixed(1)}&cent;</div>
          <div class="pk-tiny">+${Number(ts.round_trip_roi_pct||0).toFixed(1)}% RT &bull; Fair ${(Number(q.p_fair_yes||0.5)*100).toFixed(1)}%</div>`;
      } else if (dm) {
        const prio = String(dm.queue_priority||'').startsWith('FRONT') ? '#1 Queue ($0 ahead)' : (dm.queue_ahead_usd!=null ? `Join ($${Math.round(dm.queue_ahead_usd).toLocaleString()} ahead)` : 'Join Top Bid');
        const qWarn = dm.queue_warning ? ` <span class="badge b-gold">${escHtml(dm.queue_warning)}</span>` : '';
        const dL = Array.isArray(dm.ladder) ? dm.ladder : [];
        const ladSub = (use2L && dL.length >= 2)
          ? `L1(25%): ${(dL[0].price*100).toFixed(1)}c &bull; L2(75%): ${(dL[1].price*100).toFixed(1)}c &bull; r=${(Number(dm.r_side_skewed||0)*100).toFixed(1)}%`
          : `r=${(Number(dm.r_side_skewed||0)*100).toFixed(1)}% &bull; Skew ${Number(q.total_skew_cents||0).toFixed(1)}c`;
        quoteHtml = `<div><b class="blue">${dm.side} @ ${(dm.bid_quote*100).toFixed(1)}c</b> <span class="sub">(${prio})</span>${qWarn}</div>
          <div class="pk-tiny">${ladSub}</div>`;
        edgeHtml = `<div class="pk-big pos">+${Number(dm.maker_ev_pct||0).toFixed(1)}%</div>
          <div class="pk-tiny">+${Number(dm.edge_cents||0).toFixed(1)}c vs Fair ${(Number(dm.p_side_fair||0)*100).toFixed(1)}%</div>`;
      }

      const tox = Number(q.toxicity_score || 0);
      const toxCls = tox >= 70 ? 'b-inj' : (tox >= 40 ? 'b-gold' : 'b-ap');
      const toxSub = (q.toxicity_reasons || []).slice(0,2).join(', ') || 'Clean';
      const btnLabel = is2
        ? (use2L ? `4 Rungs &rarr;` : `2-Sided &rarr;`)
        : (use2L ? `2 Rungs &rarr;` : `Maker &rarr;`);
      const bookBtn = `<button class="qbtn" style="padding:6px 8px;" onclick="showTab('trade');loadTradeBook('${escHtml(q.market_slug)}','YES')" title="Inspect full live YES/NO order book before quoting">Book</button>`;
      const actBtn = acctOk
        ? `<div style="display:flex;gap:5px;justify-content:center;">${bookBtn}<button class="bet-btn" style="width:auto;padding:6px 9px;" onclick="previewMmQuote(${idx}, this)">${btnLabel}</button></div>`
        : bookBtn;
      const pinNote = q.pinnacle_quote_str ? ` &bull; Pin ${escHtml(q.pinnacle_quote_str)}` : '';
      const dispNote = Number(q.book_dispersion_pct||0) > 0 ? ` &bull; Disp ${Number(q.book_dispersion_pct).toFixed(1)}%` : '';

      return `<tr data-slug="${escHtml(q.market_slug || '')}">
        <td>
          <div style="font-weight:700;color:#fff;">${escHtml(q.question || q.market_slug)} ${verBadge} ${ghostBadge} ${sweetBadge} ${rewBadge} ${invBadge} ${corrBadge} ${cohBadge}</div>
          <div class="pk-tiny"><span class="badge b-spt">${escHtml(univTag)}</span> &bull; Score <b>${Number(q.mm_score||0).toFixed(0)}</b>${q.minutes_to_start!=null ? ` &bull; Starts in ${Math.round(q.minutes_to_start/60*10)/10}h` : ''}${pinNote}${dispNote}</div>
        </td>
        <td>${stratBadge}<div class="pk-tiny">${escHtml(q.anchor_source||'')}</div></td>
        <td class="num">
          <div><b>${(Number(q.yes_bid||0)*100).toFixed(1)}c / ${(Number(q.yes_ask||0)*100).toFixed(1)}c</b></div>
          <div class="pk-tiny">${depthTxt}</div>
        </td>
        <td>${quoteHtml}</td>
        <td class="num">${edgeHtml}</td>
        <td class="num"><span class="badge ${toxCls}">${tox}</span><div class="pk-tiny">${escHtml(toxSub)}</div></td>
        <td style="text-align:center;min-width:152px;">${actBtn}</td>
      </tr>`;
    }).join('') || `<tr><td colspan="7" style="color:var(--muted);padding:24px;text-align:center;">No verified Maker quotes match this filter. Click <b>&#8635; Scan Maker Books</b> or inspect books in <b>Trade (API)</b>.</td></tr>`}</tbody>`;
  }

  // 3. Multi-Horizon Markouts (+5s/+30s/+5m/+30m/+60m/Final) + Go/No-Go Fill Diagnostics
  const mh = sh.markout_horizons || {};
  const fmtMk = v => v == null ? 'n/a' : `<b class="${cls(v)}">${v>=0?'+':''}${Number(v).toFixed(2)}c</b>`;
  const hBar = document.getElementById('mm-horizons-bar');
  if (hBar) {
    const balLabel = fd.bid_ask_balance_label || 'WAIT';
    const balCls = balLabel === 'BALANCED' ? 'pos' : (balLabel === 'BUILDING_SAMPLE' ? 'sub' : 'warn');
    const pickTxt = fd.preceded_by_move_pct != null
      ? `<b class="${Number(fd.preceded_by_move_pct)>45?'neg':'pos'}">${Number(fd.preceded_by_move_pct).toFixed(0)}%</b> (${fd.preceded_by_move_count||0}/${fd.preceded_by_move_tracked||0})`
      : 'tracking via WS';
    const netCt = fd.net_edge_per_contract_cents != null
      ? `<b class="${cls(fd.net_edge_per_contract_cents)}">${fd.net_edge_per_contract_cents>=0?'+':''}${Number(fd.net_edge_per_contract_cents).toFixed(2)}c/ct</b>`
      : 'n/a';
    hBar.innerHTML = `
      <span class="pill">+5s: ${fmtMk(mh.m_5s)}</span>
      <span class="pill">+30s: ${fmtMk(mh.m_30s)}</span>
      <span class="pill">+5m: ${fmtMk(mh.m_5m)}</span>
      <span class="pill">+30m: ${fmtMk(mh.m_30m ?? mh.m_20m)}</span>
      <span class="pill">+60m: ${fmtMk(mh.m_60m)}</span>
      <span class="pill">Final: ${fmtMk(mh.terminal)}</span>
      <span class="pill">Bid/Ask Fills: <b class="${balCls}">Y ${fd.yes_fills??0} / N ${fd.no_fills??0}</b> (${escHtml(balLabel)})</span>
      <span class="pill">Picked-Off Rate: ${pickTxt}</span>
      <span class="pill">Net Edge/Contract: ${netCt}</span>
      <span class="pill">Hostile Stress (${escHtml(hs.verdict||'WAIT')}): Base <b>${fmt$(hs.base_pnl_usd??0)}</b> &rarr; <b class="${cls(hs.hostile_pnl_usd)}">${fmt$(hs.hostile_pnl_usd??0)}</b></span>`;
  }

  const shBadge = document.getElementById('mm-shadow-badge');
  if (shBadge) shBadge.textContent = `${sh.filled_quotes ?? 0} fills (${fd.ws_queue_verified_fills ?? 0} WS-queue) • ${sh.open_quotes ?? 0} open • Stress: ${hs.verdict || 'WAIT'}`;
  const shTbl = document.getElementById('mm-shadow-tbl');
  if (shTbl) {
    const rec = sh.recent_quotes || [];
    shTbl.innerHTML = `<thead><tr><th>Posted</th><th>Strategy</th><th>Market</th><th>Side @ Quote</th><th>Status</th><th class="num">Spread Cap</th><th class="num">Markout (+5s/+30s/+5m)</th><th class="num">Shadow PnL</th></tr></thead>
      <tbody>${rec.map(r => {
        const stCls = r.status==='FILLED'||r.status==='SETTLED' ? 'b-ap' : (r.status==='OPEN' ? 'b-a' : 'b-inj');
        const pnl = r.status==='SETTLED' ? r.settled_pnl_usd : r.unrealized_pnl_usd;
        const hasSub = r.markout_5s_cents != null || r.markout_30s_cents != null || r.markout_5m_cents != null;
        const mSub = hasSub
          ? `<div class="pk-tiny">${r.markout_5s_cents!=null?(r.markout_5s_cents>=0?'+':'')+Number(r.markout_5s_cents).toFixed(1)+'c':'-'} / ${r.markout_30s_cents!=null?(r.markout_30s_cents>=0?'+':'')+Number(r.markout_30s_cents).toFixed(1)+'c':'-'} / ${r.markout_5m_cents!=null?(r.markout_5m_cents>=0?'+':'')+Number(r.markout_5m_cents).toFixed(1)+'c':'-'}</div>`
          : ((r.markout_20m_cents != null || r.markout_60m_cents != null)
              ? `<div class="pk-tiny">20m ${r.markout_20m_cents!=null?(r.markout_20m_cents>=0?'+':'')+Number(r.markout_20m_cents).toFixed(1)+'c':'-'} / 60m ${r.markout_60m_cents!=null?(r.markout_60m_cents>=0?'+':'')+Number(r.markout_60m_cents).toFixed(1)+'c':'-'}</div>`
              : '');
        const flags = [
          r.ws_queue_verified ? '<span class="badge b-ap">WS-Q</span>' : '',
          r.preceded_by_price_move ? '<span class="badge b-inj">PICKED-OFF</span>' : '',
        ].filter(Boolean).join(' ');
        const qInfo = r.status === 'OPEN' && r.remaining_queue_ahead_usd != null
          ? ` • Queue left: $${Math.round(Number(r.remaining_queue_ahead_usd)).toLocaleString()}`
          : '';
        return `<tr data-slug="${escHtml(r.market_slug || '')}" data-side="${escHtml(r.side || '')}">
          <td>${escHtml(String(r.posted_utc||'').slice(5,16).replace('T',' '))}</td>
          <td><span class="badge ${r.strategy_type==='TWO_SIDED_SPREAD'?'b-gold':'b-sharp'}">${r.strategy_type==='TWO_SIDED_SPREAD'?'2-SIDED':'DIR'}</span></td>
          <td><b>${escHtml(String(r.question||r.market_slug||'').slice(0,48))}</b> ${flags}<div class="pk-tiny">${escHtml(r.fill_reason || r.cancel_reason || (r.is_front_of_queue?'#1 Front-of-Queue':'Joined Top Bid'))}${qInfo}</div></td>
          <td><b>${r.side} @ ${(Number(r.quote_price||0)*100).toFixed(1)}c</b> <span class="sub">(${Number(r.contracts||0).toFixed(0)} qty)</span></td>
          <td><span class="badge ${stCls}">${escHtml(r.status||'')}</span></td>
          <td class="num">${r.spread_captured_cents!=null ? '+'+Number(r.spread_captured_cents).toFixed(1)+'c' : '-'}</td>
          <td class="num ${cls(r.markout_cents)}">${r.markout_cents!=null ? (r.markout_cents>=0?'+':'')+Number(r.markout_cents).toFixed(1)+'c' : '-'}${mSub}</td>
          <td class="num ${cls(pnl)}"><b>${pnl!=null ? fmt$(pnl) : '-'}</b></td>
        </tr>`;
      }).join('') || '<tr><td colspan="8" style="color:var(--muted);padding:16px;text-align:center;">Shadow MM simulator starts recording virtual Maker quotes on the first scan.</td></tr>'}</tbody>`;
  }
}

async function previewMmQuote(idx, btnEl) {
  const q = LAST_MM_QUOTES[idx];
  if (!q) return;
  const budgetUsd = Math.max(10, parseFloat(document.getElementById('mm-leg-usd')?.value || '100') || 100);
  const use2L = (document.getElementById('mm-ladder-mode')?.value || '1level') === '2level';
  const items = [];
  let heading = 'Maker Quote Preview ($0 Fee • Post-Only GTC)';

  const pushSide = (sideLbl, pxStr, ladderArr, sideBudgetUsd) => {
    if (use2L && Array.isArray(ladderArr) && ladderArr.length >= 2) {
      ladderArr.forEach(lv => {
        const sUsd = Number((sideBudgetUsd * (Number(lv.weight_pct || 50) / 100)).toFixed(2));
        if (sUsd >= 1.0) {
          items.push({
            market_slug: q.market_slug,
            side: sideLbl,
            stake_usd: sUsd,
            price_paid: lv.price_str,
            selection: `${q.question} — ${sideLbl} L${lv.level} (${lv.weight_pct}%)`,
            sport: q.sport,
            matchup: q.event_title,
          });
        }
      });
    } else {
      items.push({
        market_slug: q.market_slug,
        side: sideLbl,
        stake_usd: Number(sideBudgetUsd.toFixed(2)),
        price_paid: pxStr,
        selection: `${q.question} — ${sideLbl} Maker`,
        sport: q.sport,
        matchup: q.event_title,
      });
    }
  };

  if (q.strategy_type === 'TWO_SIDED_SPREAD' && q.two_sided) {
    // Size BOTH legs in EQUAL CONTRACT COUNTS so the pair is truly market-neutral!
    const yPx = Number(q.two_sided.yes_bid_quote || 0.5);
    const nPx = Number(q.two_sided.no_bid_quote || 0.5);
    const comb = Math.max(0.02, yPx + nPx);
    const eqQty = Math.max(1, Math.floor(budgetUsd / comb));
    const yUsd = Math.max(1.0, eqQty * yPx);
    const nUsd = Math.max(1.0, eqQty * nPx);
    pushSide('YES', q.two_sided.yes_bid_str, q.two_sided.yes_ladder, yUsd);
    pushSide('NO', q.two_sided.no_bid_str, q.two_sided.no_ladder, nUsd);
    heading = `2-Sided Equal-Qty (${eqQty} ct/side • +${Number(q.two_sided.spread_capture_cents||0).toFixed(1)}c Capture • $0 Fee)`;
  } else if (q.directional) {
    pushSide(q.directional.side, q.directional.bid_str, q.directional.ladder, budgetUsd);
    heading = `Directional Maker ${use2L?'Ladder ':''}Preview (+${Number(q.directional.maker_ev_pct||0).toFixed(1)}% EV • $0 Fee)`;
  }
  if (!items.length) return;
  await _postCustomOrdersPreview(items, 'maker', heading, btnEl);
}

async function triggerMmScan() {
  if (window.__STATIC_OVERVIEW__) return;
  const btn = document.getElementById('btn-scan-mm');
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  btn.textContent = 'Scanning Books...';
  try {
    const r = await fetch('/api/mm/scan', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    const d = await r.json();
    if (!r.ok || !d.ok) {
      btn.textContent = d.cooldown_sec ? `Wait ${d.cooldown_sec}s` : 'Scan Err';
      setTimeout(() => { btn.disabled = false; btn.innerHTML = '&#8635; Scan Maker Books'; }, 2500);
      return;
    }
    if (MM_SCAN_POLL_TIMER) clearInterval(MM_SCAN_POLL_TIMER);
    MM_SCAN_POLL_TIMER = setInterval(async () => {
      try {
        const sr = await fetch('/api/mm/status');
        const sd = await sr.json();
        if (!sd.running) {
          clearInterval(MM_SCAN_POLL_TIMER);
          MM_SCAN_POLL_TIMER = null;
          await refresh();
          btn.disabled = false;
          btn.innerHTML = '&#8635; Scan Maker Books';
        }
      } catch (e) {
        clearInterval(MM_SCAN_POLL_TIMER);
        MM_SCAN_POLL_TIMER = null;
        btn.disabled = false;
        btn.innerHTML = '&#8635; Scan Maker Books';
      }
    }, 2500);
  } catch (err) {
    btn.disabled = false;
    btn.innerHTML = '&#8635; Scan Maker Books';
  }
}

// =========================================================================
// EVERYTHING IS CLICKABLE: sort any column, open any row, card or chart
// =========================================================================
const _tblKey = t => t.id || [...t.querySelectorAll('th')].map(h => h.textContent.trim()).join('|');
function _cellVal(td) {
  const t = ((td && (td.querySelector('b') || td).textContent) || '').trim().replace(/−/g, '-');
  if (!t || /^[–—-]$/.test(t)) return null;
  if (/^\\d{2,4}-\\d{2}(\\D|$)/.test(t)) return t; // a date, not a number
  const n = t.match(/^[+-]?\\$?[+-]?[\\d,]*\\.?\\d+/);
  return n ? { n: parseFloat(n[0].replace(/[$,]/g, '')), t } : t;
}
function sortTable(table) {
  const st = TABLE_SORTS[_tblKey(table)];
  const head = [...table.rows].find(r => r.querySelector('th'));
  if (!st || !head) return;
  const rows = [...table.rows].filter(r => r !== head), data = rows.filter(r => r.cells.length === head.cells.length);
  if (data.length < 2) return;
  rows.forEach((r, i) => { if (r._ord == null) r._ord = i; });
  const vals = new Map(data.map(r => [r, _cellVal(r.cells[st.col])])), full = [...vals.values()].filter(v => v != null);
  const numeric = full.filter(v => typeof v === 'object').length >= 0.6 * full.length;
  const key = v => v == null ? null : numeric ? (typeof v === 'object' ? v.n : null) : (typeof v === 'object' ? v.t : v);
  data.sort((a, b) => {
    const x = key(vals.get(a)), y = key(vals.get(b));
    if (x == null || y == null) return (x == null) - (y == null) || a._ord - b._ord; // blanks always last
    return (numeric ? x - y : x.localeCompare(y, undefined, { numeric: true })) * st.dir || a._ord - b._ord;
  });
  const parent = data[0].parentNode;
  data.forEach(r => parent.appendChild(r));
  [...head.cells].forEach((h, i) => { h.dataset.dir = i === st.col ? (st.dir > 0 ? 'up' : 'down') : ''; });
}
function clickHeader(th) {
  const table = th.closest('table');
  if (!table || !th.textContent.trim()) return;
  const key = _tblKey(table), col = th.cellIndex, old = TABLE_SORTS[key];
  // First click: biggest first (A first for names). Second click: reversed.
  if (old && old.col === col) old.dir = -old.dir;
  else TABLE_SORTS[key] = { col, dir: th.classList.contains('num') ? -1 : 1 };
  sortTable(table);
  _sortWatch.takeRecords();
}
const _sortWatch = new MutationObserver(muts => { // keep the chosen order when the page refreshes
  if (!Object.keys(TABLE_SORTS).length) return;
  const tables = new Set();
  for (const m of muts) {
    const t = m.target.closest && m.target.closest('table');
    if (t) tables.add(t); else if (m.target.querySelectorAll) m.target.querySelectorAll('table').forEach(x => tables.add(x));
  }
  tables.forEach(sortTable);
  _sortWatch.takeRecords();
});
_sortWatch.observe(document.body, { childList: true, subtree: true });

const KPI_INFO = {
  'Buying Power': ['Cash you can spend on new orders right now.', 'Open the trade ticket', () => showTab('trade')],
  'Total Cash': ['All cash in the account, including money held for open orders.', 'See open positions', () => goTo('account', 'acct-pos-tbl')],
  'Resting Orders': ['Money held by bids that have not filled yet.', 'See open orders', () => goTo('account', 'acct-ord-tbl')],
  'Fee Tier': ['Your estimated app fee level, based on how much you traded as a taker in the last 30 days.', 'See recent trades', () => goTo('account', 'acct-trades-tbl')],
  'Record vs Expected Win Rate': ['Wins and losses next to the win rate the model predicted. Actual below expected means the model was too confident.', 'See every graded play', () => goTo('record', 'graded-hist-tbl')],
  'ROI (At My Bid / Fill Now)': ['Profit as a share of money bet on paper. The bid number assumes every bid filled, which is optimistic.', 'See every graded play', () => goTo('record', 'graded-hist-tbl')],
  'Closing Line Value (CLV)': ['How much the price moved your way between the pick and the start. Above zero is a good sign, even before results come in.', 'See every graded play', () => goTo('record', 'graded-hist-tbl')],
  'Projection Accuracy (MAE)': ['How many points the projections missed by on average. Lower is better.', 'See accuracy by sport', () => goTo('record', 'proj-acc-tbl')],
};
function goTo(tab, id) {
  closeModal();
  if (CUR_TAB !== tab) showTab(tab);
  const el = document.getElementById(id);
  if (!el) return;
  const d = el.closest('details'); if (d) d.open = true;
  el.scrollIntoView({ behavior: 'smooth', block: 'center' });
}
let _INFO_ACTION = null;
function openInfo(title, sub, html, actions) {
  CT = null;
  document.getElementById('m-badges').innerHTML = '';
  document.getElementById('m-title').textContent = title;
  document.getElementById('m-sub').textContent = sub || '';
  _INFO_ACTION = actions || [];
  document.getElementById('m-body').innerHTML = html + (_INFO_ACTION.length ? `<div style="display:flex;gap:8px;flex-wrap:wrap;">${_INFO_ACTION.map((a, i) => `<button class="${i ? 'qbtn' : 'btn-primary'}" onclick="_INFO_ACTION[${i}][1]()">${escHtml(a[0])}</button>`).join('')}</div>` : '');
  document.getElementById('modal-bg').classList.remove('hidden');
}
function _cleanCopy(el) {
  const c = el.cloneNode(true);
  c.querySelectorAll('button,input,select').forEach(x => x.remove());
  [c, ...c.querySelectorAll('*')].forEach(x => { x.removeAttribute('id'); x.removeAttribute('onclick'); });
  return c;
}
function openRow(tr) {
  const table = tr.closest('table'), head = [...table.rows].find(r => r.querySelector('th'));
  const heads = head ? [...head.cells].map(h => h.textContent.trim()) : [], cells = [...tr.cells];
  const notes = [...new Set([...tr.querySelectorAll('[title]')].filter(x => x.tagName !== 'BUTTON').map(x => x.title).filter(Boolean))];
  const rows = cells.map((c, i) => { const v = _cleanCopy(c).innerHTML.trim(); return v ? `<div class="bar-row" style="align-items:flex-start;padding:7px 0;border-bottom:1px solid var(--border-soft);"><span class="sub">${escHtml(heads[i] || '')}</span><div style="text-align:right;">${v}</div></div>` : ''; }).join('');
  const { slug, side, done } = tr.dataset, acts = [];
  if (slug && !done) acts.push(['Open order book and trade', () => { closeModal(); showTab('trade'); loadTradeBook(slug, side === 'NO' ? 'NO' : 'YES'); }]);
  const label = (cells[0].querySelector('b,.badge') || cells[0]).textContent.trim();
  const filter = { 'proj-acc-tbl': 'tr-sport', 'break-tbl': { by_sport_clean: 'tr-sport', by_market_clean: 'tr-btype', by_model_clean: 'tr-model' }[CUR_BREAK], 'cfg-tbl': 'tr-model' }[table.id];
  const opt = filter && [...document.getElementById(filter).options].find(o => [o.value, o.textContent.trim()].includes(label));
  if (opt) acts.push([`Show only ${label} plays`, () => { document.getElementById(filter).value = opt.value; renderModelTracking(); goTo('record', 'graded-hist-tbl'); }]);
  const bold = [...tr.querySelectorAll('b')].map(b => b.textContent.trim()).find(t => /[A-Za-z]{2}/.test(t));
  openInfo(bold || (slug ? humanizeSlug(slug) : label) || 'Details', '', rows + notes.map(n => `<div class="sub">${escHtml(n)}</div>`).join(''), acts);
}
function openKpi(card) {
  const part = c => card.querySelector(c), title = part('.kpi-l')?.textContent.trim() || 'Details', info = KPI_INFO[title];
  const subs = [...card.querySelectorAll('.kpi-s')].map(x => `<div style="padding:5px 0;border-bottom:1px solid var(--border-soft);">${_cleanCopy(x).innerHTML}</div>`).join('');
  let text = info ? info[0] : '', acts = info ? [[info[1], info[2]]] : [];
  const cv = card.closest('#cv-test') && Object.entries({ NFL: 'NFL', NBA: 'NBA', NHL: 'NHL', College: 'NCAAB', 'College FB': 'NCAAF' }).find(([n]) => title.startsWith(n + ':'));
  if (cv) { text = 'Log loss measures how far off the win chances were. Lower is better, and the line column is what we have to beat. The return is what buying every model edge would have made on real past Polymarket prices.'; acts = [[`Show ${cv[0]} picks`, () => { CUR_BV_SPORT = cv[1]; SCOPE_BY_MODE.claude = 'ALL'; closeModal(); showTab('claude'); window.scrollTo({ top: 0 }); }]]; }
  if (card.closest('#mm-shadow-kpis')) { text = 'From the paper market-making simulator. No real orders.'; acts = [['See the paper quotes', () => goTo('mm', 'mm-shadow-tbl')]]; }
  openInfo(title, '', `<div style="font-size:26px;font-weight:800;">${part('.kpi-v') ? _cleanCopy(part('.kpi-v')).innerHTML : ''}</div>${subs}${text ? `<div class="sub">${text}</div>` : ''}`, acts);
}
document.addEventListener('click', e => {
  const t = e.target;
  if (!t.closest || t.closest('button,a,input,select,label,textarea,summary')) return;
  if (String(window.getSelection && window.getSelection()).length) return; // the user is copying text
  const th = t.closest('th');
  if (th) return clickHeader(th);
  if (t.closest('.modal')) return;
  const own = t.closest('[onclick]');
  if (own) return;
  const tr = t.closest('tr');
  if (tr && tr.cells.length > 1) return openRow(tr);
  const card = t.closest('.kpi');
  if (card) return openKpi(card);
  const svg = t.closest('svg.chart');
  if (svg) { const c = _cleanCopy(svg); c.style.width = '100%'; c.style.height = 'auto'; return openInfo(svg.closest('.card')?.querySelector('h2')?.textContent.trim() || 'Chart', '', c.outerHTML, [['See every graded play', () => goTo('record', 'graded-hist-tbl')]]); }
  if (t.closest('#updated-pill')) return refresh();
  if (t.closest('#trade-mode-pill, #trd-bp-pill, #slip-bp-note') && DATA?.account) return showTab('account');
});
document.addEventListener('keydown', e => { if (e.key === 'Escape') { closeModal(); closeOrderModal(); } });

async function refresh() {
  if (window.__STATIC_OVERVIEW__) {
    document.getElementById('btn-refresh-scan')?.classList.add('hidden');
    document.getElementById('mkt-lookup-box')?.classList.add('hidden');
    document.getElementById('btn-scan-mm')?.classList.add('hidden');
  }
  DATA = window.__STATIC_OVERVIEW__ ? window.__STATIC_OVERVIEW__ : await (await fetch('/api/overview')).json();
  document.getElementById('updated-pill').textContent = (DATA.generated_utc || '').slice(11,16) + ' UTC';
  const dp = document.getElementById('daemon-pill');
  const ds = DATA.daemon_status || {};
  if (dp) { dp.textContent = ds.status || 'Active'; dp.className = 'pill ' + (ds.status==='IDLE_WAITING'||ds.status==='RUNNING'?'live':''); }
  renderAccount(DATA.account);
  document.querySelectorAll('.connection-msg').forEach(el=>el.hidden=!!DATA.account?.connected);
  renderBestValue();
  renderMarketMaker();
  const arCntEl = document.getElementById('ar-cnt');
  if (arCntEl) arCntEl.textContent = String((DATA.model_arena?.consensus_board || []).length);
  const prCntEl = document.getElementById('pr-cnt');
  if (prCntEl && DATA.projections_count != null) prCntEl.textContent = String(DATA.projections_count);
  if (CUR_TAB==='arena') renderArena();
  renderRecord(DATA);
  runCalc();
  loadClaude();
  loadSlate();
  loadProjections(false);
}
refresh();
if (!window.__STATIC_OVERVIEW__) setInterval(refresh, 60000);

// PWA Service Worker & Install Prompt + Mobile Bottom Nav Sync
let _PWA_PROMPT = null;
function _syncMobNav(t) {
  const mActive = ['combined', 'picks', 'claude', 'codex', 'books', 'mm'].includes(t) ? 'picks' : (t === 'positions' ? 'account' : t);
  for (const k of ['picks', 'games', 'proj', 'trade', 'account']) {
    document.getElementById('mn-' + k)?.classList.toggle('active', k === mActive);
  }
}
const _origShowTab = showTab;
showTab = function(t) {
  _origShowTab(t);
  _syncMobNav(t);

};
_syncMobNav(CUR_TAB || 'picks');

window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  _PWA_PROMPT = e;
  document.getElementById('btn-install-pwa')?.classList.remove('hidden');
});
async function installPwaApp() {
  if (!_PWA_PROMPT) return;
  _PWA_PROMPT.prompt();
  try { await _PWA_PROMPT.userChoice; } catch (_) {}
  _PWA_PROMPT = null;
  document.getElementById('btn-install-pwa')?.classList.add('hidden');
}
if (!window.__STATIC_OVERVIEW__ && 'serviceWorker' in navigator) {
  navigator.serviceWorker.register('/sw.js').catch(() => {});
}

// =========================================================================
// GAMEDAY PROPS, LADDERS & SGP HUB (KEYLESS PUBLIC ODDS + API REBATE PREVIEW)
// =========================================================================
let GN_DATA = null;
let GN_CUR_SLUG = '';
let GN_SUBTAB = 'ladder';
let GN_TEAM_FILTER = 'ALL';
let GN_STAT_FILTER = 'ALL';
let GN_GMKT_BUCKET = 'main';
let GN_LAD_SELECTED = new Set();
let GN_TICKET = []; // [{ market_slug, side, label, price_paid, best_bid, model_prob, category, matchup }]
let GN_MARKET_INDEX = {};

function _gnFmtCents(px) {
  return (px == null || isNaN(px)) ? '—' : (Number(px) * 100).toFixed(1).replace(/\.0$/, '') + '¢';
}
function _gnFeePerContract(px, theta, rebateRate) {
  if (!px || px <= 0 || px >= 1) return { gross: 0, rebate: 0, net: 0 };
  const gross = Math.max(0, theta * px * (1 - px));
  const rebate = gross * rebateRate;
  return { gross, rebate, net: Math.max(0, gross - rebate) };
}
function _gnFmtTimeLocal(isoStr) {
  if (!isoStr) return '';
  try {
    const d = new Date(isoStr);
    return d.toLocaleString(undefined, { weekday: 'short', hour: 'numeric', minute: '2-digit' });
  } catch (_) { return isoStr; }
}

function switchGnSubtab(st) {
  GN_SUBTAB = st;
  ['ladder', 'props', 'sgp'].forEach(k => {
    document.getElementById('gn-st-' + k)?.classList.toggle('active', k === st);
    document.getElementById('gn-pane-' + k)?.classList.toggle('hidden', k !== st);
  });
  if (st === 'ladder') renderGamedayLadder();
  if (st === 'props') renderGamedayProps();
  if (st === 'sgp') renderGamedaySgp();
}

function setGnLadderBudget(v) {
  const inp = document.getElementById('gn-lad-budget');
  if (inp) inp.value = String(v);
  renderGamedayLadder();
}

async function loadGamedayHub(eventSlug = '', force = false, afterCb = null) {
  if (window.__STATIC_OVERVIEW__) {
    const el = document.getElementById('gn-lad-rungs');
    if (el) el.innerHTML = '<div class="sub">Gameday Props &amp; SGP requires the live dashboard server.</div>';
    return;
  }
  const targetSlug = eventSlug || GN_CUR_SLUG || '';
  if (!force && GN_DATA && GN_DATA.selected_event && (!targetSlug || GN_DATA.selected_event.event_slug === targetSlug)) {
    renderGamedayAll();
    if (afterCb) afterCb();
    return;
  }
  const pillsEl = document.getElementById('gn-game-pills');
  if (pillsEl && !GN_DATA) pillsEl.innerHTML = '<span class="sub">Fetching live Polymarket US prop markets...</span>';
  try {
    const qs = targetSlug ? ('?event_slug=' + encodeURIComponent(targetSlug) + (force ? '&force=1' : '')) : (force ? '?force=1' : '');
    const r = await fetch('/api/gameday-props' + qs);
    const data = await r.json();
    if (!r.ok || !data.ok) throw new Error(data.error || r.statusText);
    GN_DATA = data;
    GN_CUR_SLUG = (data.selected_event && data.selected_event.event_slug) || targetSlug;
    GN_TEAM_FILTER = 'ALL';
    GN_STAT_FILTER = 'ALL';
    GN_LAD_SELECTED = new Set();
    _initGnLadderDefaults();
    renderGamedayAll();
    if (afterCb) afterCb();
  } catch (err) {
    if (pillsEl) pillsEl.innerHTML = `<span class="neg">Failed to load gameday markets: ${escHtml(String(err))}</span>`;
  }
}

async function loadDevontaStarterLadder() {
  switchGnSubtab('ladder');
  const games = (GN_DATA && GN_DATA.games) || [];
  const phiGame = games.find(g => g.is_eagles || (g.event_slug || '').includes('phi')) || { event_slug: 'nfl-sea-phi-2026-12-19' };
  await loadGamedayHub(phiGame.event_slug, false, () => {
    const preset = ((GN_DATA && GN_DATA.quick_ladders) || []).find(q => q.id === 'devonta-60-100')
      || ((GN_DATA && GN_DATA.quick_ladders) || []).find(q => (q.player_norm || '').includes('devonta'));
    if (preset) {
      applyGnQuickLadder(preset.id);
    }
  });
}

function _initGnLadderDefaults() {
  const players = (GN_DATA && GN_DATA.players) || [];
  const selP = document.getElementById('gn-lad-player');
  if (!selP) return;
  const ladderPlayers = players.filter(p => Object.values(p.ladders || {}).some(g => (g.rungs || []).length >= 2));
  const list = ladderPlayers.length ? ladderPlayers : players;
  selP.innerHTML = list.map(p => `<option value="${escHtml(p.player_norm)}">${escHtml((p.team ? '[' + p.team + '] ' : '') + p.player_name + (p.position ? ' (' + p.position + ')' : ''))}</option>`).join('');
  // Default to featured quick ladder if available
  const qlist = (GN_DATA && GN_DATA.quick_ladders) || [];
  const feat = qlist.find(q => q.featured) || qlist[0];
  if (feat) {
    selP.value = feat.player_norm;
    _populateGnStatDropdown(feat.player_norm, feat.stat_key);
    GN_LAD_SELECTED = new Set(feat.rung_slugs || []);
  } else if (list.length) {
    selP.value = list[0].player_norm;
    _populateGnStatDropdown(list[0].player_norm, '');
    _selectDefaultRungs();
  }
}

function _populateGnStatDropdown(pnorm, preferredStat) {
  const p = ((GN_DATA && GN_DATA.players) || []).find(x => x.player_norm === pnorm);
  const selS = document.getElementById('gn-lad-stat');
  if (!selS) return;
  if (!p) { selS.innerHTML = ''; return; }
  const stats = Object.values(p.ladders || {});
  selS.innerHTML = stats.map(g => `<option value="${escHtml(g.stat_key)}">${escHtml(g.stat_label)} (${(g.rungs||[]).length})</option>`).join('');
  if (preferredStat && p.ladders && p.ladders[preferredStat]) {
    selS.value = preferredStat;
  } else {
    const multi = stats.find(g => (g.rungs || []).length >= 2) || stats[0];
    if (multi) selS.value = multi.stat_key;
  }
}

function _selectDefaultRungs() {
  const grp = _getCurGnLadderGroup();
  GN_LAD_SELECTED = new Set();
  if (!grp) return;
  const good = (grp.rungs || []).filter(r => r.yes_ask != null && r.yes_ask >= 0.14 && r.yes_ask <= 0.65);
  const pick = good.length >= 2 ? good.slice(0, 5) : (grp.rungs || []).filter(r => r.yes_ask != null).slice(0, 5);
  pick.forEach(r => GN_LAD_SELECTED.add(r.market_slug));
}

function onGnLadderPlayerChange() {
  const pnorm = document.getElementById('gn-lad-player')?.value || '';
  _populateGnStatDropdown(pnorm, '');
  _selectDefaultRungs();
  renderGamedayLadder();
}

function onGnLadderStatChange() {
  _selectDefaultRungs();
  renderGamedayLadder();
}

function applyGnQuickLadder(presetId) {
  const preset = ((GN_DATA && GN_DATA.quick_ladders) || []).find(q => q.id === presetId);
  if (!preset) return;
  const selP = document.getElementById('gn-lad-player');
  if (selP) selP.value = preset.player_norm;
  _populateGnStatDropdown(preset.player_norm, preset.stat_key);
  GN_LAD_SELECTED = new Set(preset.rung_slugs || []);
  switchGnSubtab('ladder');
}

function jumpToPlayerLadder(pnorm, statKey) {
  const selP = document.getElementById('gn-lad-player');
  if (selP) selP.value = pnorm;
  _populateGnStatDropdown(pnorm, statKey);
  _selectDefaultRungs();
  switchGnSubtab('ladder');
}

function toggleGnLadderRung(slug) {
  if (GN_LAD_SELECTED.has(slug)) GN_LAD_SELECTED.delete(slug);
  else GN_LAD_SELECTED.add(slug);
  renderGamedayLadder();
}

function _getCurGnLadderGroup() {
  const pnorm = document.getElementById('gn-lad-player')?.value || '';
  const sk = document.getElementById('gn-lad-stat')?.value || '';
  const p = ((GN_DATA && GN_DATA.players) || []).find(x => x.player_norm === pnorm);
  if (!p || !p.ladders || !p.ladders[sk]) return null;
  return { player: p, group: p.ladders[sk] };
}

function _computeGnLadderPlan() {
  const cur = _getCurGnLadderGroup();
  if (!cur) return { player: null, group: null, rungs: [], totalStake: 0, totalGrossFee: 0, totalRebate: 0, totalNetFee: 0 };
  const budget = Math.max(5, parseFloat(document.getElementById('gn-lad-budget')?.value) || 100);
  const curve = document.getElementById('gn-lad-curve')?.value || 'front';
  const style = document.getElementById('gn-lad-style')?.value || 'ioc';
  const theta = Number(GN_DATA?.gross_theta || 0.0695);
  const rebRate = Number(GN_DATA?.api_rebate_pct || 70) / 100;

  const chosen = (cur.group.rungs || []).filter(r => GN_LAD_SELECTED.has(r.market_slug) && (r.yes_ask != null || r.yes_bid != null));
  if (!chosen.length) return { player: cur.player, group: cur.group, rungs: [], totalStake: 0, totalGrossFee: 0, totalRebate: 0, totalNetFee: 0 };

  const n = chosen.length;
  const rawW = chosen.map((r, i) => {
    const px = style === 'maker' ? (r.yes_bid || r.yes_ask || 0.5) : (r.yes_ask || r.yes_bid || 0.5);
    if (curve === 'equal') return 1.0;
    if (curve === 'payout') return Math.max(0.05, px);
    if (curve === 'edge') {
      const e = style === 'maker' ? (r.edge_yes_mkr ?? 0) : (r.edge_yes_ioc ?? 0);
      return Math.max(0.25, 1.0 + Math.max(0, e) / 8.0);
    }
    // front-loaded: heavier stake on safer lower rungs, smaller lottery stake on upper rungs
    return (n - i) + 0.35;
  });
  const wSum = rawW.reduce((a, b) => a + b, 0) || 1;
  let totGross = 0, totReb = 0, totNet = 0, totStake = 0;

  const planned = chosen.map((r, i) => {
    const stake = Math.max(1.0, Math.round((budget * (rawW[i] / wSum)) * 100) / 100);
    const ask = r.yes_ask != null ? Number(r.yes_ask) : Number(r.yes_bid || 0.5);
    const bid = r.yes_bid != null ? Number(r.yes_bid) : ask;
    const effPx = style === 'maker' ? bid : (style === 'split' ? (0.5 * ask + 0.5 * bid) : ask);
    const qty = Math.max(1, Math.floor(stake / Math.max(0.01, effPx)));
    const actualStake = Math.round(qty * effPx * 100) / 100;
    const iocFrac = style === 'ioc' ? 1.0 : (style === 'split' ? 0.5 : 0.0);
    const fp = _gnFeePerContract(ask, theta, rebRate);
    const grossFee = qty * iocFrac * fp.gross;
    const rebate = qty * iocFrac * fp.rebate;
    const netFee = qty * iocFrac * fp.net;
    totStake += actualStake;
    totGross += grossFee;
    totReb += rebate;
    totNet += netFee;
    return { ...r, stake_usd: actualStake, eff_px: effPx, qty, gross_fee_usd: grossFee, rebate_usd: rebate, net_fee_usd: netFee, payout_usd: qty * 1.0 };
  });
  return { player: cur.player, group: cur.group, rungs: planned, totalStake: totStake, totalGrossFee: totGross, totalRebate: totReb, totalNetFee: totNet, style };
}

function renderGamedayAll() {
  if (!GN_DATA) return;
  const ev = GN_DATA.selected_event || {};
  const rebPill = document.getElementById('gn-rebate-pill');
  if (rebPill) rebPill.textContent = (GN_DATA.api_rebate_pct > 0) ? `${GN_DATA.api_rebate_pct}% API Taker Rebate Active` : 'Standard API Fees';
  const chkPill = document.getElementById('gn-checked-pill');
  if (chkPill) chkPill.textContent = `Checked ${GN_DATA.checked_utc || ''}`;
  const evMeta = document.getElementById('gn-ev-meta');
  if (evMeta) evMeta.textContent = `${ev.title || ''} • ${_gnFmtTimeLocal(ev.start_time)} • ${ev.open_markets_count || 0} live markets`;

  // Game pills
  const gpEl = document.getElementById('gn-game-pills');
  if (gpEl) {
    gpEl.innerHTML = (GN_DATA.games || []).map(g => {
      const act = g.event_slug === GN_CUR_SLUG ? ' active' : '';
      const tag = g.is_bears ? '🐻 ' : (g.is_eagles ? '🦅 ' : '');
      const todayBadge = g.is_today ? ' <span style="font-size:10px;opacity:0.85;">TODAY</span>' : '';
      return `<button class="gn-gpill${act}" onclick="loadGamedayHub('${escHtml(g.event_slug)}', false)">${tag}${escHtml(g.title)}${todayBadge}</button>`;
    }).join('') || '<span class="sub">No active NFL events found.</span>';
  }

  // Count total player prop markets
  const totalProps = (GN_DATA.players || []).reduce((acc, p) => acc + (p.total_markets || 0), 0);
  const pcEl = document.getElementById('gn-prop-cnt');
  if (pcEl) pcEl.textContent = String(totalProps);

  // Quick ladders
  const qlEl = document.getElementById('gn-quick-ladders');
  if (qlEl) {
    qlEl.innerHTML = (GN_DATA.quick_ladders || []).map(q => `<button class="gn-chip${q.featured ? ' feat' : ''}" onclick="applyGnQuickLadder('${escHtml(q.id)}')" title="${escHtml(q.subtitle)}">${escHtml(q.label)}</button>`).join('')
      || '<span class="sub">Pick any player below to build a custom ladder.</span>';
  }

  renderGamedayLadder();
  renderGamedayProps();
  renderGamedaySgp();
  renderGamedayTicket();
}

function renderGamedayLadder() {
  const cur = _getCurGnLadderGroup();
  const rEl = document.getElementById('gn-lad-rungs');
  const sEl = document.getElementById('gn-lad-summary');
  const bEl = document.getElementById('gn-lad-proj-badge');
  const btn = document.getElementById('gn-btn-preview-ladder');
  if (!rEl || !sEl) return;
  if (!cur) {
    rEl.innerHTML = '<div class="sub">No multi-rung player props available for this selection.</div>';
    sEl.innerHTML = '';
    if (btn) btn.disabled = true;
    return;
  }
  const { player, group } = cur;
  if (bEl) {
    bEl.textContent = group.proj_mean != null
      ? `nfl_props_v4 Model Proj: ${group.proj_mean} ${group.stat_label}`
      : `${player.player_name} • ${group.stat_label}`;
  }

  const plan = _computeGnLadderPlan();
  const planBySlug = {};
  (plan.rungs || []).forEach(x => { planBySlug[x.market_slug] = x; });
  const style = plan.style || 'ioc';

  const hdr = `<div class="gn-rung-row" style="background:transparent;border:none;padding:2px 10px;font-size:11px;color:var(--muted);font-weight:700;">
    <div></div><div>Rung</div><div>Bid / Ask</div><div>Model Fair</div><div>Net Edge</div><div>Stake &rarr; Pays</div>
  </div>`;

  const rows = (group.rungs || []).map(r => {
    const on = GN_LAD_SELECTED.has(r.market_slug);
    const pl = planBySlug[r.market_slug];
    const edge = style === 'maker' ? r.edge_yes_mkr : r.edge_yes_ioc;
    const edgeHtml = edge == null ? '<span class="sub">—</span>' : `<span class="${edge >= 0 ? 'pos' : 'neg'}">${edge >= 0 ? '+' : ''}${edge.toFixed(1)}¢</span>`;
    const fairHtml = r.model_prob != null ? `<b>${(r.model_prob * 100).toFixed(1)}%</b>` : '<span class="sub">—</span>';
    const stakeHtml = pl ? `<b>$${pl.stake_usd.toFixed(0)}</b> &rarr; <span class="pos">$${pl.payout_usd.toFixed(0)}</span>` : '<span class="sub">Off</span>';
    return `<div class="gn-rung-row${on ? ' on' : ''}" onclick="toggleGnLadderRung('${escHtml(r.market_slug)}')" style="cursor:pointer;">
      <input type="checkbox" ${on ? 'checked' : ''} onclick="event.stopPropagation();toggleGnLadderRung('${escHtml(r.market_slug)}')" />
      <div><b>${escHtml(r.line_display)}</b> <span class="sub" style="font-size:11px;">${escHtml(group.stat_label)}</span></div>
      <div><span class="sub">${_gnFmtCents(r.yes_bid)}</span> / <b>${_gnFmtCents(r.yes_ask)}</b></div>
      <div>${fairHtml}</div>
      <div>${edgeHtml}</div>
      <div>${stakeHtml}</div>
    </div>`;
  }).join('');
  rEl.innerHTML = hdr + rows;

  if (!plan.rungs.length) {
    sEl.innerHTML = '<div class="sub">Check 1 or more rungs above to calculate payout ladder &amp; API rebate savings.</div>';
    if (btn) { btn.disabled = true; btn.textContent = 'Select at least 1 rung'; }
    return;
  }

  // Cumulative outcome payout table: if stat hits rung K, rungs 0..K ALL pay $1/share!
  let cumPay = 0;
  const totalOutlayNet = plan.totalStake + plan.totalNetFee;
  const boxes = plan.rungs.map(r => {
    cumPay += r.payout_usd;
    const netProfit = cumPay - totalOutlayNet;
    const roi = totalOutlayNet > 0 ? (netProfit / totalOutlayNet) * 100 : 0;
    return `<div class="gn-pbox">
      <div style="font-size:11px;color:var(--muted);">If hits <b>${escHtml(r.line_display)}</b></div>
      <div class="${netProfit >= 0 ? 'pos' : 'neg'}" style="font-size:15px;font-weight:800;">${netProfit >= 0 ? '+' : '-'}$${Math.abs(netProfit).toFixed(2)}</div>
      <div class="sub" style="font-size:10.5px;">Pays $${cumPay.toFixed(0)} (${roi >= 0 ? '+' : ''}${roi.toFixed(0)}%)</div>
    </div>`;
  }).join('');

  const feeLine = style === 'maker'
    ? `<span class="pos"><b>$0.00 Maker Fee</b></span> (Post-Only GTC at Bid)`
    : `Gross Fee $${plan.totalGrossFee.toFixed(2)} &minus; <span class="pos"><b>70% API Rebate $${plan.totalRebate.toFixed(2)}</b></span> = <b>$${plan.totalNetFee.toFixed(2)} Net Fee</b>`;

  sEl.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
      <div><b>${plan.rungs.length}-Rung Ladder Outlay: $${plan.totalStake.toFixed(2)}</b> &rarr; Max Payout <b class="pos">$${cumPay.toFixed(2)}</b></div>
      <div style="font-size:12px;">${feeLine}</div>
    </div>
    <div class="gn-payout-grid">${boxes}</div>
  `;

  if (btn) {
    btn.disabled = false;
    const modeLbl = style === 'maker' ? '$0-Fee Maker' : (style === 'split' ? '50/50 Split w/ Rebate' : '70% API Rebate IOC');
    btn.textContent = `Preview All ${plan.rungs.length} Rungs ($${plan.totalStake.toFixed(0)} • ${modeLbl}) →`;
  }
}

async function previewGamedayLadder() {
  const plan = _computeGnLadderPlan();
  if (!plan.rungs.length) return;
  const ev = GN_DATA?.selected_event || {};
  const sweepTicks = Math.max(0, Math.min(3, parseInt(document.getElementById('gn-lad-sweep')?.value ?? '2', 10) || 0));
  const items = plan.rungs.map(r => ({
    market_slug: r.market_slug,
    side: 'YES',
    stake_usd: r.stake_usd,
    selection: r.label,
    sport: 'NFL',
    matchup: ev.title || ev.event_slug || 'NFL',
    order_style: plan.style,
    sweep_ticks: sweepTicks,
  }));
  const btn = document.getElementById('gn-btn-preview-ladder');
  await _postCustomOrdersPreview(
    items,
    plan.style,
    `${plan.player.player_name} ${plan.group.stat_label} Ladder (${plan.rungs.length} Rungs)`,
    btn,
    sweepTicks
  );
}

function addSelectedLadderToTicket() {
  const plan = _computeGnLadderPlan();
  if (!plan.rungs.length) return;
  const ev = GN_DATA?.selected_event || {};
  plan.rungs.forEach(r => {
    _upsertGnTicketLeg({
      market_slug: r.market_slug,
      side: 'YES',
      label: r.label,
      price_paid: r.yes_ask,
      best_bid: r.yes_bid,
      model_prob: r.model_prob,
      category: plan.group.stat_label,
      matchup: ev.title || 'NFL',
    }, true);
  });
  renderGamedayTicket();
}

function renderGamedayProps() {
  if (!GN_DATA) return;
  const ev = GN_DATA.selected_event || {};
  const players = GN_DATA.players || [];

  // Team pills
  const teams = ['ALL', ...Array.from(new Set(players.map(p => p.team).filter(Boolean)))];
  const tpEl = document.getElementById('gn-team-pills');
  if (tpEl) {
    tpEl.innerHTML = teams.map(tm => `<button class="gn-chip${GN_TEAM_FILTER === tm ? ' active' : ''}" onclick="GN_TEAM_FILTER='${escHtml(tm)}';renderGamedayProps()">${tm === 'ALL' ? 'All Teams' : (tm === 'CHI' ? '🐻 CHI Bears' : (tm === 'PHI' ? '🦅 PHI Eagles' : tm))}</button>`).join('');
  }

  // Stat pills
  const statChoices = [
    ['ALL', 'All Stats'],
    ['REC_YDS', 'Rec Yds'],
    ['RUSH_YDS', 'Rush Yds'],
    ['PASS_YDS', 'Pass Yds'],
    ['REC', 'Receptions'],
    ['ANYTIME_TD', '1+/2+ TD'],
    ['FIRST_TD', 'First TD'],
    ['TEAM_FIRST_TD', 'Team 1st TD'],
    ['PPR_FPTS', 'PPR'],
  ];
  const spEl = document.getElementById('gn-stat-pills');
  if (spEl) {
    spEl.innerHTML = statChoices.map(([k, lbl]) => `<button class="gn-chip${GN_STAT_FILTER === k ? ' active' : ''}" onclick="GN_STAT_FILTER='${k}';renderGamedayProps()">${lbl}</button>`).join('');
  }

  const q = (document.getElementById('gn-prop-search')?.value || '').trim().toLowerCase();
  const evOnly = Boolean(document.getElementById('gn-ev-only')?.checked);
  const ticketKeys = new Set(GN_TICKET.map(x => x.market_slug + '|' + x.side));

  const out = [];
  players.forEach(p => {
    if (GN_TEAM_FILTER !== 'ALL' && p.team !== GN_TEAM_FILTER) return;
    if (q && !p.player_name.toLowerCase().includes(q) && !(p.team || '').toLowerCase().includes(q)) return;

    const groupsHtml = [];
    Object.values(p.ladders || {}).forEach(grp => {
      if (GN_STAT_FILTER !== 'ALL' && grp.stat_key !== GN_STAT_FILTER) return;
      let rungs = grp.rungs || [];
      if (evOnly) {
        rungs = rungs.filter(r => (r.edge_yes_ioc != null && r.edge_yes_ioc > 0) || (r.edge_no_ioc != null && r.edge_no_ioc > 0));
      }
      if (!rungs.length) return;
      const rungChips = rungs.map(r => {
        const yOn = ticketKeys.has(r.market_slug + '|YES') ? ' on' : '';
        const nOn = ticketKeys.has(r.market_slug + '|NO') ? ' on' : '';
        const fairTxt = r.model_prob != null ? ` · Mdl ${(r.model_prob * 100).toFixed(0)}%` : '';
        const yEdge = r.edge_yes_ioc != null && r.edge_yes_ioc > 0 ? ` <span class="pos">+${r.edge_yes_ioc.toFixed(0)}¢</span>` : '';
        const nEdge = r.edge_no_ioc != null && r.edge_no_ioc > 0 ? ` <span class="pos">+${r.edge_no_ioc.toFixed(0)}¢</span>` : '';
        GN_MARKET_INDEX[r.market_slug] = {
          market_slug: r.market_slug,
          label: r.label,
          yes_ask: r.yes_ask,
          yes_bid: r.yes_bid,
          no_ask: r.no_ask,
          no_bid: r.no_bid,
          model_prob: r.model_prob,
          category: grp.stat_label,
          matchup: ev.title || 'NFL',
        };
        return `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 8px;border:1px solid var(--border);border-radius:8px;background:#0c1522;flex-wrap:wrap;">
          <div style="font-size:12px;"><b>${escHtml(r.line_display)}</b> <span class="sub" style="font-size:11px;">${fairTxt}</span></div>
          <div style="display:flex;gap:5px;">
            ${r.yes_ask != null ? `<button class="gn-side-btn${yOn}" onclick="toggleGnTicketBySlug('${escHtml(r.market_slug)}','YES')">YES ${_gnFmtCents(r.yes_ask)}${yEdge}</button>` : ''}
            ${r.no_ask != null ? `<button class="gn-side-btn${nOn}" onclick="toggleGnTicketBySlug('${escHtml(r.market_slug)}','NO')">NO ${_gnFmtCents(r.no_ask)}${nEdge}</button>` : ''}
          </div>
        </div>`;
      }).join('');
      const ladBtn = (grp.rungs || []).length >= 2
        ? `<button class="qbtn" style="padding:3px 8px;font-size:11px;" onclick="jumpToPlayerLadder('${escHtml(p.player_norm)}','${escHtml(grp.stat_key)}')">Ladder &rarr;</button>`
        : '';
      groupsHtml.push(`<div style="display:grid;gap:5px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <span style="font-size:12px;font-weight:700;color:#9cc2f5;">${escHtml(grp.stat_label)}${grp.proj_mean != null ? ' · Proj ' + grp.proj_mean : ''}</span>
          ${ladBtn}
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:5px;">${rungChips}</div>
      </div>`);
    });

    if (groupsHtml.length) {
      out.push(`<div style="padding:11px 12px;border:1px solid #263954;border-radius:11px;background:#0e1726;display:grid;gap:9px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <div><b style="font-size:14px;">${escHtml(p.player_name)}</b> <span class="badge b-spt">${escHtml(p.team || 'NFL')}${p.position ? ' · ' + escHtml(p.position) : ''}</span>${p.injury_status ? ' <span class="badge b-inj">' + escHtml(p.injury_status) + '</span>' : ''}</div>
          <span class="sub" style="font-size:11px;">${p.total_markets} open markets</span>
        </div>
        ${groupsHtml.join('')}
      </div>`);
    }
  });

  const listEl = document.getElementById('gn-props-list');
  if (listEl) listEl.innerHTML = out.length ? out.join('') : '<div class="sub" style="padding:14px;">No props match the current filters.</div>';
}

function renderGamedaySgp() {
  if (!GN_DATA) return;
  const ev = GN_DATA.selected_event || {};
  const sEl = document.getElementById('gn-scripts-grid');
  if (sEl) {
    const scripts = GN_DATA.sgp_scripts || [];
    sEl.innerHTML = scripts.length ? scripts.map(sc => `
      <div class="gn-script-card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
          <b style="font-size:13.5px;color:#fff;">${escHtml(sc.title)}</b>
          <span class="badge b-ap">${sc.leg_count} Legs · ~${sc.implied_parlay_mult}x</span>
        </div>
        <div class="sub" style="font-size:11.5px;line-height:1.4;">${escHtml(sc.angle)}</div>
        <div style="display:grid;gap:4px;">
          ${(sc.legs || []).map(l => `<div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 7px;background:#0a1220;border-radius:7px;">
            <span><b>${escHtml(l.side)}</b> ${escHtml(l.selection)}</span>
            <span class="pos" style="font-weight:700;">${_gnFmtCents(l.price_paid)}</span>
          </div>`).join('')}
        </div>
        <button class="btn-primary" style="padding:8px 10px;font-size:12.5px;" onclick="loadGnScriptToTicket('${escHtml(sc.id)}')">Load ${sc.leg_count}-Leg Script into Ticket &rarr;</button>
      </div>
    `).join('') : '<div class="sub">Build any custom Same-Game ticket using the markets below.</div>';
  }

  // Game Market Buckets
  const buckets = [
    ['main', 'Main ML / Spread / Total'],
    ['team_totals', 'Team Totals & TDs'],
    ['halves', '1st / 2nd Half'],
    ['quarters', 'Quarters (1Q–4Q)'],
    ['specials', '1st TD / Race / Specials'],
  ];
  const pEl = document.getElementById('gn-gmkt-pills');
  if (pEl) {
    pEl.innerHTML = buckets.map(([k, lbl]) => {
      const cnt = ((GN_DATA.game_markets || {})[k] || []).length;
      return `<button class="gn-chip${GN_GMKT_BUCKET === k ? ' active' : ''}" onclick="GN_GMKT_BUCKET='${k}';renderGamedaySgp()">${lbl} (${cnt})</button>`;
    }).join('');
  }

  const mkts = ((GN_DATA.game_markets || {})[GN_GMKT_BUCKET] || []).slice(0, 60);
  const ticketKeys = new Set(GN_TICKET.map(x => x.market_slug + '|' + x.side));
  const lEl = document.getElementById('gn-gmkt-list');
  if (lEl) {
    lEl.innerHTML = mkts.length ? mkts.map(m => {
      const yOn = ticketKeys.has(m.market_slug + '|YES') ? ' on' : '';
      const nOn = ticketKeys.has(m.market_slug + '|NO') ? ' on' : '';
      GN_MARKET_INDEX[m.market_slug] = {
        market_slug: m.market_slug,
        label: m.label,
        yes_ask: m.yes_ask,
        yes_bid: m.yes_bid,
        no_ask: m.no_ask,
        no_bid: m.no_bid,
        model_prob: null,
        category: m.bucket_label,
        matchup: ev.title || 'NFL',
      };
      return `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:7px 10px;border:1px solid var(--border);border-radius:9px;background:#0d1624;flex-wrap:wrap;">
        <div style="font-size:12.5px;"><b>${escHtml(m.label)}</b> <span class="sub" style="font-size:11px;">${escHtml(m.bucket_label)}${m.is_main ? ' · MAIN' : ''}</span></div>
        <div style="display:flex;gap:6px;">
          ${m.yes_ask != null ? `<button class="gn-side-btn${yOn}" onclick="toggleGnTicketBySlug('${escHtml(m.market_slug)}','YES')">YES ${_gnFmtCents(m.yes_ask)}</button>` : ''}
          ${m.no_ask != null ? `<button class="gn-side-btn${nOn}" onclick="toggleGnTicketBySlug('${escHtml(m.market_slug)}','NO')">NO ${_gnFmtCents(m.no_ask)}</button>` : ''}
        </div>
      </div>`;
    }).join('') : '<div class="sub">No open markets in this bucket.</div>';
  }
}

function toggleGnTicketBySlug(slug, side) {
  const m = GN_MARKET_INDEX[slug];
  if (!m) return;
  const isYes = side === 'YES';
  toggleGnTicketLeg({
    market_slug: m.market_slug,
    side,
    label: m.label + ' (' + side + ')',
    price_paid: isYes ? m.yes_ask : m.no_ask,
    best_bid: isYes ? m.yes_bid : m.no_bid,
    model_prob: m.model_prob == null ? null : (isYes ? m.model_prob : (1 - m.model_prob)),
    category: m.category,
    matchup: m.matchup,
  });
}

function loadGnScriptToTicket(scriptId) {
  const sc = ((GN_DATA && GN_DATA.sgp_scripts) || []).find(s => s.id === scriptId);
  if (!sc) return;
  const ev = GN_DATA?.selected_event || {};
  GN_TICKET = (sc.legs || []).map(l => ({
    market_slug: l.market_slug,
    side: l.side,
    label: l.selection + ' (' + l.side + ')',
    price_paid: l.price_paid,
    best_bid: l.best_bid,
    model_prob: l.model_prob,
    category: l.category || 'SGP',
    matchup: ev.title || 'NFL',
  }));
  renderGamedayTicket();
  renderGamedayProps();
  renderGamedaySgp();
}

function _upsertGnTicketLeg(leg, keepOnly = false) {
  const idx = GN_TICKET.findIndex(x => x.market_slug === leg.market_slug);
  if (idx >= 0) {
    if (!keepOnly && GN_TICKET[idx].side === leg.side) {
      GN_TICKET.splice(idx, 1);
      return;
    }
    GN_TICKET[idx] = leg;
  } else {
    GN_TICKET.push(leg);
  }
}

function toggleGnTicketLeg(leg) {
  _upsertGnTicketLeg(leg, false);
  renderGamedayTicket();
  renderGamedayProps();
  renderGamedaySgp();
}

function removeGnTicketLeg(slug) {
  GN_TICKET = GN_TICKET.filter(x => x.market_slug !== slug);
  renderGamedayTicket();
  renderGamedayProps();
  renderGamedaySgp();
}

function clearGnTicket() {
  GN_TICKET = [];
  renderGamedayTicket();
  renderGamedayProps();
  renderGamedaySgp();
}

let GN_RR_SIZES = null; // null = auto All Combos (2s..N up to 20 tickets), or Set of selected sizes e.g. Set([2,3,4])

function _gnCombosOfSize(arr, k) {
  const res = [];
  if (k < 2 || k > arr.length) return res;
  const cur = [];
  function bt(start) {
    if (cur.length === k) { res.push(cur.slice()); return; }
    for (let i = start; i <= arr.length - (k - cur.length); i++) {
      cur.push(arr[i]);
      bt(i + 1);
      cur.pop();
    }
  }
  bt(0);
  return res;
}

function _gnCombCount(n, k) {
  if (k < 0 || k > n) return 0;
  let num = 1, den = 1;
  for (let i = 1; i <= k; i++) { num *= (n - i + 1); den *= i; }
  return Math.round(num / den);
}

function _gnDefaultRrSizes(n) {
  // Default to All Combos (2s + 3s + ... + N) up to the 20-ticket RFQ batch cap
  const sizes = new Set();
  if (n < 2) return sizes;
  if (n <= 4) {
    for (let k = 2; k <= n; k++) sizes.add(k);
    return sizes; // n=2->1, n=3->4, n=4->11 (6x2s + 4x3s + 1x4)
  }
  // For 5+ legs, default to 2s + full N-leg parlay (fits comfortably in <=20)
  sizes.add(2);
  sizes.add(n);
  return sizes;
}

function _gnActiveRrSizes(n) {
  if (n < 2) return new Set();
  if (!GN_RR_SIZES) return _gnDefaultRrSizes(n);
  const valid = new Set(Array.from(GN_RR_SIZES).filter(k => k >= 2 && k <= n));
  return valid.size ? valid : _gnDefaultRrSizes(n);
}

function setGnRrPreset(mode) {
  const n = Math.min(6, GN_TICKET.length);
  if (n < 2) return;
  if (mode === 'all') {
    const s = new Set();
    let tot = 0;
    for (let k = 2; k <= n; k++) {
      const c = _gnCombCount(n, k);
      if (tot + c <= 20) { s.add(k); tot += c; }
    }
    GN_RR_SIZES = s.size ? s : new Set([n]);
  } else if (mode === 'full') {
    GN_RR_SIZES = new Set([n]);
  } else {
    const k = parseInt(mode, 10);
    if (k >= 2 && k <= n) GN_RR_SIZES = new Set([k]);
  }
  renderGamedayTicket();
}

function toggleGnRrSize(k) {
  const n = Math.min(6, GN_TICKET.length);
  const cur = new Set(_gnActiveRrSizes(n));
  if (cur.has(k)) {
    if (cur.size > 1) cur.delete(k);
  } else {
    cur.add(k);
  }
  GN_RR_SIZES = cur;
  renderGamedayTicket();
}

function _buildGnRrTickets() {
  const legs = GN_TICKET.slice(0, 6);
  const n = legs.length;
  if (n < 2) return { sizes: new Set(), tickets: [], totalStake: 0, overCap: false };
  const sizes = _gnActiveRrSizes(n);
  const sortedK = Array.from(sizes).sort((a, b) => a - b);
  const rawCombos = [];
  sortedK.forEach(k => {
    _gnCombosOfSize(legs, k).forEach(group => rawCombos.push({ k, group }));
  });
  const stakeInp = Math.max(1, parseFloat(document.getElementById('gn-ticket-stake')?.value) || 50);
  const stakeMode = document.getElementById('gn-rr-stake-mode')?.value || 'total';
  const count = rawCombos.length;
  const perCombo = stakeMode === 'per_combo'
    ? Math.max(1, Math.round(stakeInp * 100) / 100)
    : Math.max(1, Math.round((stakeInp / Math.max(1, count)) * 100) / 100);

  const tickets = rawCombos.map((c, idx) => {
    let p = 1.0;
    c.group.forEach(l => { p *= Math.max(0.02, Math.min(0.98, Number(l.price_paid || 0.5))); });
    const mult = 1 / Math.max(0.002, p);
    const shortNames = c.group.map(l => l.label.replace(/\s*\((?:YES|NO)\)\s*$/i, ''));
    return {
      idx: idx + 1,
      k: c.k,
      label: `[${c.k}L] ` + shortNames.join(' + '),
      legs: c.group.map(l => ({ market_slug: l.market_slug, side: l.side, selection: l.label })),
      stake_usd: perCombo,
      est_mult: mult,
      est_payout: perCombo * mult,
    };
  });
  const totalStake = Math.round(tickets.reduce((a, t) => a + t.stake_usd, 0) * 100) / 100;
  return { sizes, sortedK, tickets, perCombo, totalStake, overCap: tickets.length > 20 };
}

function renderGamedayTicket() {
  const cntEl = document.getElementById('gn-ticket-cnt');
  const legsEl = document.getElementById('gn-ticket-legs');
  const mathEl = document.getElementById('gn-ticket-math');
  const btnPrev = document.getElementById('gn-btn-ticket-preview');
  const btnCombo = document.getElementById('gn-btn-ticket-combo');
  const rrBox = document.getElementById('gn-rr-box');
  const stakeLbl = document.getElementById('gn-stake-lbl');
  if (cntEl) cntEl.textContent = String(GN_TICKET.length);
  if (!legsEl || !mathEl) return;

  const stakeMode = document.getElementById('gn-rr-stake-mode')?.value || 'total';
  if (stakeLbl) stakeLbl.textContent = stakeMode === 'per_combo' ? 'Stake Per Combo ($)' : 'Total Budget ($)';

  if (!GN_TICKET.length) {
    GN_RR_SIZES = null;
    rrBox?.classList.add('hidden');
    legsEl.innerHTML = '<div class="sub" style="padding:12px;border:1px dashed var(--border);border-radius:10px;text-align:center;">Tap any <b>YES / NO</b> prop, game line, or <b>Load Script</b> to build your ticket.</div>';
    mathEl.innerHTML = '<div class="sub">Add 2+ legs for Round Robin &amp; All-Combos (2s, 3s, 4s) or Singles IOC w/ 70% API rebate.</div>';
    if (btnPrev) btnPrev.disabled = true;
    if (btnCombo) { btnCombo.disabled = true; btnCombo.textContent = 'Quote Combos (Select 2+ Legs)'; }
    return;
  }

  const stake = Math.max(2, parseFloat(document.getElementById('gn-ticket-stake')?.value) || 50);
  const style = document.getElementById('gn-ticket-style')?.value || 'ioc';
  const theta = Number(GN_DATA?.gross_theta || 0.0695);
  const rebRate = Number(GN_DATA?.api_rebate_pct || 70) / 100;
  const eachSingleStake = Math.max(1, Math.round((stake / GN_TICKET.length) * 100) / 100);

  let totGross = 0, totReb = 0, totNet = 0, maxIndivPayout = 0;
  legsEl.innerHTML = GN_TICKET.map(l => {
    const ask = Number(l.price_paid || 0.5);
    const bid = Number(l.best_bid != null ? l.best_bid : ask);
    const effPx = style === 'maker' ? bid : (style === 'split' ? (0.5 * ask + 0.5 * bid) : ask);
    const qty = Math.max(1, Math.floor(eachSingleStake / Math.max(0.01, effPx)));
    const iocFrac = style === 'ioc' ? 1.0 : (style === 'split' ? 0.5 : 0.0);
    const fp = _gnFeePerContract(ask, theta, rebRate);
    totGross += qty * iocFrac * fp.gross;
    totReb += qty * iocFrac * fp.rebate;
    totNet += qty * iocFrac * fp.net;
    maxIndivPayout += qty;
    return `<div class="gn-leg-item">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px;">
        <div><b>${escHtml(l.label)}</b><div class="sub" style="font-size:10.5px;">${escHtml(l.category || '')}${l.model_prob != null ? ' · Model ' + (l.model_prob * 100).toFixed(1) + '%' : ''}</div></div>
        <button class="slip-rm" onclick="removeGnTicketLeg('${escHtml(l.market_slug)}')">&times;</button>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);">
        <span>${style === 'maker' ? 'Bid ' + _gnFmtCents(bid) : 'Ask ' + _gnFmtCents(ask)}</span>
        <span>Single ~$${eachSingleStake.toFixed(0)} (${qty} sh &rarr; $${qty})</span>
      </div>
    </div>`;
  }).join('');

  // Render Round Robin & All-Combos section when >= 2 legs
  const nUse = Math.min(6, GN_TICKET.length);
  let rr = { sizes: new Set(), sortedK: [], tickets: [], perCombo: 0, totalStake: 0, overCap: false };
  if (nUse >= 2 && rrBox) {
    rrBox.classList.remove('hidden');
    rr = _buildGnRrTickets();
    const allCount = Array.from({ length: nUse - 1 }, (_, i) => _gnCombCount(nUse, i + 2)).reduce((a, b) => a + b, 0);
    const isAll = rr.sortedK.length === (nUse - 1) && allCount <= 20;
    const isFull = rr.sortedK.length === 1 && rr.sortedK[0] === nUse;

    const presEl = document.getElementById('gn-rr-presets');
    if (presEl) {
      const pBtns = [];
      if (allCount <= 20) {
        pBtns.push(`<button class="gn-chip${isAll ? ' active' : ''}" onclick="setGnRrPreset('all')">All Combos (${allCount})</button>`);
      }
      if (nUse >= 3) pBtns.push(`<button class="gn-chip${(rr.sortedK.length===1 && rr.sortedK[0]===2) ? ' active' : ''}" onclick="setGnRrPreset('2')">2s Only (${_gnCombCount(nUse, 2)})</button>`);
      if (nUse >= 4) pBtns.push(`<button class="gn-chip${(rr.sortedK.length===1 && rr.sortedK[0]===3) ? ' active' : ''}" onclick="setGnRrPreset('3')">3s Only (${_gnCombCount(nUse, 3)})</button>`);
      pBtns.push(`<button class="gn-chip${isFull ? ' active' : ''}" onclick="setGnRrPreset('full')">Full ${nUse}-Leg (1)</button>`);
      presEl.innerHTML = pBtns.join('');
    }

    const grpEl = document.getElementById('gn-rr-groups');
    if (grpEl) {
      const gBtns = [];
      for (let k = 2; k <= nUse; k++) {
        const cnt = _gnCombCount(nUse, k);
        const on = rr.sizes.has(k);
        gBtns.push(`<label class="gn-chip${on ? ' active' : ''}" style="display:inline-flex;align-items:center;gap:4px;"><input type="checkbox" ${on ? 'checked' : ''} onchange="toggleGnRrSize(${k})" style="margin:0;"/> ${k}s (${cnt})</label>`);
      }
      grpEl.innerHTML = gBtns.join('');
    }

    const bEl = document.getElementById('gn-rr-cnt-badge');
    if (bEl) bEl.textContent = `${rr.tickets.length} combo${rr.tickets.length === 1 ? '' : 's'} • $${rr.totalStake.toFixed(0)}`;
    const lcEl = document.getElementById('gn-rr-list-cnt');
    if (lcEl) lcEl.textContent = String(rr.tickets.length);
    const listEl = document.getElementById('gn-rr-list');
    if (listEl) {
      listEl.innerHTML = rr.tickets.map(t => `<div style="display:flex;justify-content:space-between;gap:6px;padding:4px 7px;background:#0a1220;border-radius:6px;font-variant-numeric:tabular-nums;">
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"><b>#${t.idx}</b> ${escHtml(t.label)}</span>
        <span style="white-space:nowrap;color:#fde047;">$${t.stake_usd.toFixed(2)} &rarr; ~$${t.est_payout.toFixed(0)}</span>
      </div>`).join('');
    }
  } else {
    rrBox?.classList.add('hidden');
  }

  const maxRrPayout = rr.tickets.reduce((a, t) => a + t.est_payout, 0);
  const groupTag = rr.sortedK.map(k => k + 's').join('+');
  mathEl.innerHTML = `
    ${rr.tickets.length ? `<div style="display:flex;justify-content:space-between;"><span>Combos (${groupTag} = <b>${rr.tickets.length}</b> @ $${rr.perCombo.toFixed(2)}):</span><b style="color:#fde047;">$${rr.totalStake.toFixed(2)} &rarr; ~$${maxRrPayout.toFixed(0)}</b></div>` : ''}
    ${rr.overCap ? `<div class="neg" style="font-size:11px;">Max 20 combos per Polymarket US RFQ batch &mdash; uncheck a group above.</div>` : ''}
    <div style="display:flex;justify-content:space-between;${rr.tickets.length ? 'border-top:1px solid var(--border);padding-top:4px;margin-top:2px;' : ''}"><span>Singles IOC Sweep (${GN_TICKET.length}):</span><b>$${stake.toFixed(2)} &rarr; up to $${maxIndivPayout.toFixed(0)}</b></div>
    <div style="display:flex;justify-content:space-between;"><span>Singles Fee (${style === 'maker' ? '$0 Maker' : '70% API Rebate'}):</span><span class="pos"><b>$${totNet.toFixed(2)} net</b> ${style !== 'maker' ? '(saves $' + totReb.toFixed(2) + ')' : ''}</span></div>
  `;

  if (btnCombo) {
    const canCombo = rr.tickets.length >= 1 && !rr.overCap;
    btnCombo.disabled = !canCombo;
    btnCombo.textContent = canCombo
      ? `Quote ${rr.tickets.length} Combo${rr.tickets.length > 1 ? 's' : ''} (${groupTag} • $${rr.totalStake.toFixed(2)} IOC RFQ) →`
      : (rr.overCap ? `Too Many Combos (${rr.tickets.length} > 20 max)` : 'Quote Combos (Select 2+ Legs)');
  }
  if (btnPrev) {
    btnPrev.disabled = false;
    btnPrev.textContent = `Preview ${GN_TICKET.length} Single${GN_TICKET.length > 1 ? 's' : ''} (${style === 'maker' ? '$0 Maker' : 'IOC • 70% Rebate'}) →`;
  }
}

async function previewGamedayTicketLegs() {
  if (!GN_TICKET.length) return;
  const stake = Math.max(2, parseFloat(document.getElementById('gn-ticket-stake')?.value) || 50);
  const style = document.getElementById('gn-ticket-style')?.value || 'ioc';
  const sweepTicks = Math.max(0, Math.min(3, parseInt(document.getElementById('gn-ticket-sweep')?.value ?? '2', 10) || 0));
  const each = Math.max(1, Math.round((stake / GN_TICKET.length) * 100) / 100);
  const items = GN_TICKET.map(l => ({
    market_slug: l.market_slug,
    side: l.side,
    stake_usd: each,
    selection: l.label,
    sport: 'NFL',
    matchup: l.matchup || (GN_DATA?.selected_event?.title || 'NFL'),
    order_style: style,
    sweep_ticks: sweepTicks,
  }));
  await _postCustomOrdersPreview(
    items,
    style,
    `Gameday Singles (${GN_TICKET.length} Legs • ${style.toUpperCase()})`,
    document.getElementById('gn-btn-ticket-preview'),
    sweepTicks
  );
}

async function quoteGamedayTicketCombo() {
  const rr = _buildGnRrTickets();
  if (!rr.tickets.length || rr.overCap) return;
  const groupTag = rr.sortedK.map(k => k + 's').join('+');
  const payload = rr.tickets.map(t => ({
    label: t.label,
    legs: t.legs,
    stake_usd: t.stake_usd,
  }));
  await _requestComboQuotes(
    payload,
    `Live Round Robin / Combos (${groupTag} • ${rr.tickets.length} Tickets)`,
    document.getElementById('gn-btn-ticket-combo')
  );
}
</script>

<!-- MOBILE NATIVE-STYLE BOTTOM TAB BAR (visible <= 860px) -->
<nav id="mob-nav" class="mob-nav" aria-label="Mobile Navigation">
  <button id="mn-picks" class="mn-btn active" onclick="showTab('picks')"><svg viewBox="0 0 24 24"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg><span>Plays</span></button>
  <button id="mn-games" class="mn-btn" onclick="showTab('games')"><svg viewBox="0 0 24 24"><path d="M3 4h18v16H3z M3 9h18 M8 2v4 M16 2v4 M8 14h2 M14 14h2"/></svg><span>Games</span></button>
  <button id="mn-gamenight" class="mn-btn" onclick="showTab('gamenight')"><svg viewBox="0 0 24 24"><path d="M4 18h4v-4h4v-4h4V6h4"/></svg><span>Props</span></button>
  <button id="mn-proj" class="mn-btn" onclick="showTab('proj')"><svg viewBox="0 0 24 24"><path d="M3 19h18 M4 15l5-6 4 4 7-9 M15 4h5v5"/></svg><span>Proj</span></button>
  <button id="mn-trade" class="mn-btn" onclick="showTab('trade')"><svg viewBox="0 0 24 24"><path d="M7 10l5-5 5 5"/><path d="M17 14l-5 5-5-5"/></svg><span>Trade</span></button>
  <button id="mn-account" class="mn-btn" onclick="showTab('account')"><svg viewBox="0 0 24 24"><path d="M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M4 21a8 8 0 0 1 16 0"/></svg><span>Acct</span></button>
</nav>
</body>
</html>
"""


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
                    snapshot = json.loads(Path("/var/lib/edge-comparison/latest.json").read_text())
                except (OSError, ValueError):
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
                    pt_dir = Path(__file__).resolve().parents[2] / "data" / "paper_tracking"
                    sb_file = pt_dir / "scoreboard_latest.json"
                    if sb_file.exists():
                        payload = json.loads(sb_file.read_text(encoding="utf-8"))
                    else:
                        from betting_analyst.paper_tracking import compute_paper_scoreboard
                        payload = compute_paper_scoreboard(
                            paper_dir=pt_dir,
                            prod_data_dir=Path(__file__).resolve().parents[2] / "data",
                        )
                    self._send_json(200, payload)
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
            elif parsed.path == "/api/market/reset_watch":
                qs = parse_qs(parsed.query)
                raw_slugs = (qs.get("slugs") or [""])[0]
                slugs = [s.strip() for s in raw_slugs.split(",") if s.strip()] if raw_slugs else None
                try:
                    res = _fetch_reset_watch_snapshot(slugs)
                    self._send_json(200, res)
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
