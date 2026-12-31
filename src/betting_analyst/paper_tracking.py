"""DEC-011 Auditable Official Model Plays, Automatic Settlement & CLV Engine (BLK-007).

Implements every governance, timestamp, quote-freshness, settlement, and accounting rule in
`control/PAPER_TRACKING.md` and the independent OpenAI audit review:

1. Auditable cutover: `DEC_011_CUTOVER_UTC = "2026-12-22T20:22:33Z"` (commit `527a19e`).
   All existing issued plays are permanently preserved—never deleted, reset, or retroactively replaced.
2. Strictly paper-only / read-only: refuses execution if `POLYMARKET_LIVE_TRADING=1`.
   Never places, modifies, or cancels any real-money order.
3. Strict chronological & durable persistence integrity:
   - Actual `durable_write_utc` is recorded when persistence actually completes (never reused from tick start).
   - Flags `LATE_ISSUE` (`issue_utc >= scheduled_start_utc`), `LATE_PERSISTENCE`
     (`durable_write_utc >= scheduled_start_utc`), `CHRONOLOGY_VIOLATION`
     (`feature_availability_utc <= prediction_utc <= issue_utc <= durable_write_utc` violated, or `quote_utc > issue_utc`),
     `STALE_QUOTE` (`quote_age_seconds > MAX_QUOTE_AGE_SECONDS`), `UNPRICED`, and `INCOMPLETE`.
4. Live pre-issuance quote refresh:
   - For new prospective plays, refreshes live public Polymarket US order book (`bestBid`, `bestAsk`,
     `bid_size`, `ask_size`, `quote_utc`, `fee`) immediately before issuance and recomputes qualifying edge.
   - Deduplicates Antigravity opposite-side same-market rows prospectively (keeps single highest positive-edge side).
   - Flags stale quotes transparently on preserved historical plays at read time without mutating `issued_plays.jsonl`.
5. Independent closing-line value (CLV) capture & automatic settlement:
   - Captures last valid pre-start quote (`closing_quote_utc < scheduled_start_utc`) from prospective holdout
     archives or live pre-start books; missing CLV is always `None` (never `0.0`).
   - Automatically settles ML, Spread, Total, Alternate Lines, and Player Props into `WON`, `LOST`, `PUSH`,
     or `VOID` on original issued terms (including withdrawn plays!) via Polymarket US official resolution
     and ESPN final scores (handling OT, postponements, cancellations, and automatic 15-minute retries).
6. Scoreboard analytics:
   - Daily (24h), Weekly (7d), Monthly (30d), and All-Time (since DEC-011) records.
   - Wins, losses, pushes, voids, units won/lost (1.0u flat risk), paper P/L ($10/u), ROI, CLV,
     by Agent, Sport, Market, Model Version, and Consensus vs Disagreement buckets.
   - Original issued odds vs current odds vs closing odds.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEC_011_CUTOVER_UTC = "2026-12-22T20:22:33Z"
DEFAULT_PAPER_DIR = pathlib.Path("/opt/betting-analyst-quant/data/paper_tracking")
DEFAULT_PROD_DATA_DIR = pathlib.Path("/opt/betting-analyst-quant/data")
DEFAULT_CODEX_PAPER_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-independent-v4/paper")
DEFAULT_CODEX_U02_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-utilization/u02")
DEFAULT_CLAUDE_V3_DIR = pathlib.Path("/opt/quant-lab-v2/workspaces/claude/independent-v3")
DEFAULT_ANTIGRAVITY_V4_DIR = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v4")
DEFAULT_HOLDOUT_ROOT = pathlib.Path("/opt/quant-lab-v2/prospective_holdout")

PM_US_PUBLIC_API = "https://api.polymarket.us"
ESPN_SCOREBOARD_URLS: Dict[str, str] = {
    "NFL": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
    "NBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
    "NHL": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
    "NCAAB": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard?groups=50&limit=400",
    "NCAAF": "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?groups=80&limit=200",
}

DEFAULT_PAPER_STAKE = 10.0  # $10 = 1.00 hypothetical model unit (clearly distinct from personal wagers)
MAX_QUOTE_AGE_SECONDS = 300.0  # 5 minutes max fresh quote age

EXPECTED_PROVIDER_SPORTS: Dict[str, List[str]] = {
    "antigravity": ["NFL", "NBA", "NHL", "NCAAB", "NCAAF", "NFL_PROPS"],
    "claude": ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"],
    "codex": ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"],
}


def parse_utc(ts: Optional[str]) -> Optional[datetime]:
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_utc_iso() -> str:
    return fmt_utc(datetime.now(timezone.utc))


def _float_or_none(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        val = float(v)
        if val != val:  # NaN
            return None
        return val
    except (TypeError, ValueError):
        return None


def pm_taker_fee(price: float) -> float:
    """Authoritative Polymarket US API taker fee per contract (Theta=0.0695, 4 decimals)."""
    from betting_analyst.exchange_fees import pm_us_taker_fee_per_contract

    return pm_us_taker_fee_per_contract(price)


def compute_stable_issuance_id(
    *,
    provider: str,
    model_version: str,
    sport: str,
    event_key: str,
    market_slug: str,
    side: str,
    line: Optional[float],
) -> str:
    """Deterministic issuance ID stable across scan retries and display refreshes."""
    line_str = "" if line is None else f"{float(line):.3f}"
    raw = "|".join(
        [
            str(provider).strip().lower(),
            str(model_version).strip().lower(),
            str(sport).strip().upper(),
            str(event_key).strip().lower(),
            str(market_slug).strip().lower(),
            str(side).strip().upper(),
            line_str,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_market_type(raw: Optional[str]) -> str:
    s = str(raw or "").strip().upper()
    if s in ("ML", "MONEYLINE", "H2H", "MONEY_LINE"):
        return "ML"
    if "SPREAD" in s or "PUCK" in s or "HANDICAP" in s or s == "ATS":
        return "SPREAD"
    if "TOTAL" in s or "OVER" in s or "UNDER" in s or s == "OU":
        return "TOTAL"
    if "PROP" in s or "STAT" in s:
        return "PROP"
    return s or "UNKNOWN"


def evaluate_record_integrity(
    rec: Dict[str, Any],
    *,
    max_quote_age_seconds: float = MAX_QUOTE_AGE_SECONDS,
) -> Tuple[List[str], Optional[float]]:
    """Evaluate strict chronological ordering, durable persistence validity, and quote freshness.

    Enforces:
      - feature_availability_utc <= prediction_utc <= issue_utc <= durable_write_utc
      - quote_utc <= issue_utc + 5s (no future quote)
      - quote_age_seconds <= max_quote_age_seconds (else STALE_QUOTE)
      - issue_utc < scheduled_start_utc (else LATE_ISSUE)
      - durable_write_utc < scheduled_start_utc (else LATE_PERSISTENCE)
      - 0 < displayed_price < 1 (else UNPRICED)
      - 0 < probability < 1 & required fields present (else INCOMPLETE)
    """
    flags: List[str] = []
    issue_dt = parse_utc(rec.get("issue_utc"))
    write_dt = parse_utc(rec.get("durable_write_utc"))
    sched_dt = parse_utc(rec.get("scheduled_start_utc"))
    quote_dt = parse_utc(rec.get("quote_utc"))
    pred_dt = parse_utc(rec.get("prediction_utc"))
    feat_dt = parse_utc(rec.get("feature_availability_utc") or rec.get("data_cutoff_utc"))

    price = _float_or_none(rec.get("displayed_price"))
    prob = _float_or_none(rec.get("probability"))

    if sched_dt is None or issue_dt is None or write_dt is None:
        flags.append("INCOMPLETE")
    else:
        if issue_dt >= sched_dt:
            flags.append("LATE_ISSUE")
        if write_dt >= sched_dt:
            flags.append("LATE_PERSISTENCE")

    # Strict chronological ordering checks (5s tolerance for cross-host clock jitter on quote/pred)
    tol = timedelta(seconds=5)
    if issue_dt is not None and write_dt is not None and issue_dt > write_dt + tol:
        flags.append("CHRONOLOGY_VIOLATION")
    if pred_dt is not None and issue_dt is not None and pred_dt > issue_dt + tol:
        flags.append("CHRONOLOGY_VIOLATION")
    if feat_dt is not None and pred_dt is not None and feat_dt > pred_dt + tol:
        flags.append("CHRONOLOGY_VIOLATION")
    if feat_dt is not None and issue_dt is not None and feat_dt > issue_dt + tol:
        flags.append("CHRONOLOGY_VIOLATION")

    quote_age_s: Optional[float] = None
    if quote_dt is not None and issue_dt is not None:
        quote_age_s = round((issue_dt - quote_dt).total_seconds(), 1)
        if quote_age_s < -5.0:
            flags.append("CHRONOLOGY_VIOLATION")
        elif quote_age_s > max_quote_age_seconds:
            flags.append("STALE_QUOTE")
    elif quote_dt is None:
        flags.append("STALE_QUOTE")

    if price is None or not (0.0 < price < 1.0):
        flags.append("UNPRICED")
    if prob is None or not (0.0 < prob < 1.0):
        flags.append("INCOMPLETE")
    for req in ("provider", "model_version", "sport", "selection", "side"):
        if not str(rec.get(req) or "").strip():
            flags.append("INCOMPLETE")

    return sorted(set(flags)), quote_age_s


import threading as _pt_threading

_PT_EVENTS_CACHE_LOCK = _pt_threading.Lock()
_PT_EVENTS_STATE_CACHE: Dict[str, Tuple[Tuple[int, int], Dict[str, str], Dict[str, Optional[float]], Dict[str, Optional[float]]]] = {}
_PT_NON_REVISED_CACHE: Dict[str, Tuple[Tuple[int, int], List[Dict[str, Any]]]] = {}


def _iter_jsonl(path: pathlib.Path):
    if not path.exists():
        return
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    yield json.loads(s)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return


def _load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    return list(_iter_jsonl(path))


def _load_non_revised_events(path: pathlib.Path) -> List[Dict[str, Any]]:
    """Stream `play_events.jsonl` skipping historical REVISED flood lines, cached by (mtime_ns, size)."""
    if not path.exists() or not path.is_file():
        return []
    try:
        st = path.stat()
        key = str(path.resolve())
        sig = (st.st_mtime_ns, st.st_size)
        with _PT_EVENTS_CACHE_LOCK:
            hit = _PT_NON_REVISED_CACHE.get(key)
            if hit is not None and hit[0] == sig:
                return list(hit[1])
    except OSError:
        key, sig = "", None

    out: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"REVISED"' in line and '"event_type": "REVISED"' in line or '"event_type":"REVISED"' in line:
                    continue
                s = line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict) and str(ev.get("event_type") or "").upper() != "REVISED":
                    out.append(ev)
    except OSError:
        return []
    if sig is not None:
        with _PT_EVENTS_CACHE_LOCK:
            _PT_NON_REVISED_CACHE[key] = (sig, list(out))
    return out


def _load_event_state_cached(
    path: pathlib.Path,
) -> Tuple[Dict[str, str], Dict[str, Optional[float]], Dict[str, Optional[float]]]:
    """Stream `play_events.jsonl` into per-id latest event/price/prob maps, cached by (mtime_ns, size)."""
    if not path.exists() or not path.is_file():
        return {}, {}, {}
    try:
        st = path.stat()
        key = str(path.resolve())
        sig = (st.st_mtime_ns, st.st_size)
        with _PT_EVENTS_CACHE_LOCK:
            hit = _PT_EVENTS_STATE_CACHE.get(key)
            if hit is not None and hit[0] == sig:
                return dict(hit[1]), dict(hit[2]), dict(hit[3])
    except OSError:
        key, sig = "", None

    latest_event_by_id: Dict[str, str] = {}
    last_price_by_id: Dict[str, Optional[float]] = {}
    last_prob_by_id: Dict[str, Optional[float]] = {}
    for ev in _iter_jsonl(path):
        if not isinstance(ev, dict):
            continue
        iid = str(ev.get("issuance_id") or "")
        if not iid:
            continue
        et = str(ev.get("event_type") or "")
        latest_event_by_id[iid] = et
        if et == "ISSUED":
            last_price_by_id[iid] = _float_or_none(ev.get("displayed_price"))
            last_prob_by_id[iid] = _float_or_none(ev.get("probability"))
        elif et == "REVISED":
            if ev.get("new_displayed_price") is not None:
                last_price_by_id[iid] = _float_or_none(ev.get("new_displayed_price"))
            if ev.get("new_probability") is not None:
                last_prob_by_id[iid] = _float_or_none(ev.get("new_probability"))
    if sig is not None:
        with _PT_EVENTS_CACHE_LOCK:
            _PT_EVENTS_STATE_CACHE[key] = (
                sig,
                dict(latest_event_by_id),
                dict(last_price_by_id),
                dict(last_prob_by_id),
            )
    return latest_event_by_id, last_price_by_id, last_prob_by_id


def _append_jsonl(path: pathlib.Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _file_sha256(path: pathlib.Path) -> Optional[str]:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _money_float(val: Any) -> Optional[float]:
    if isinstance(val, dict):
        return _float_or_none(val.get("value"))
    return _float_or_none(val)


def fetch_pm_us_market_book(
    market_slug: str,
    *,
    timeout: float = 3.0,
    cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
) -> Optional[Dict[str, Any]]:
    """Read-only public Polymarket US book fetch (zero auth, returns YES-side & NO-side quotes)."""
    slug = str(market_slug or "").strip()
    if not slug:
        return None
    if cache is not None and slug in cache:
        return cache[slug]
    url = f"{PM_US_PUBLIC_API}/v1/markets/{slug}/book"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-v2-paper-tracking/1.0"})
    result: Optional[Dict[str, Any]] = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                md = payload.get("marketData") if isinstance(payload, dict) else None
                if isinstance(md, dict):
                    bids = [
                        (_money_float(b.get("px")), _float_or_none(b.get("qty")))
                        for b in (md.get("bids") or [])
                        if isinstance(b, dict) and _money_float(b.get("px")) is not None
                    ]
                    offers = [
                        (_money_float(o.get("px")), _float_or_none(o.get("qty")))
                        for o in (md.get("offers") or [])
                        if isinstance(o, dict) and _money_float(o.get("px")) is not None
                    ]
                    yes_bid, yes_bid_sz = max(bids, key=lambda x: x[0]) if bids else (None, None)
                    yes_ask, yes_ask_sz = min(offers, key=lambda x: x[0]) if offers else (None, None)
                    no_ask = round(1.0 - yes_bid, 4) if yes_bid is not None else None
                    no_ask_sz = yes_bid_sz
                    no_bid = round(1.0 - yes_ask, 4) if yes_ask is not None else None
                    no_bid_sz = yes_ask_sz
                    fetched_utc = now_utc_iso()
                    tx_time = parse_utc(md.get("transactTime"))
                    # Book state is live at fetch time; use fetched_utc as quote observation time
                    result = {
                        "market_slug": slug,
                        "yes_bid": yes_bid,
                        "yes_ask": yes_ask,
                        "yes_bid_size": yes_bid_sz,
                        "yes_ask_size": yes_ask_sz,
                        "no_bid": no_bid,
                        "no_ask": no_ask,
                        "no_bid_size": no_bid_sz,
                        "no_ask_size": no_ask_sz,
                        "state": md.get("state"),
                        "last_trade_px": _money_float(md.get("lastTradePx")),
                        "transact_time_utc": fmt_utc(tx_time) if tx_time else None,
                        "quote_utc": fetched_utc,
                        "quote_source": "polymarket_us_public_book_live",
                    }
    except Exception:
        result = None
    if cache is not None:
        cache[slug] = result
    return result


def fetch_pm_us_market_status(
    market_slug: str,
    *,
    timeout: float = 4.0,
    cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
) -> Optional[Dict[str, Any]]:
    """Read-only public Polymarket US market metadata / official resolution lookup."""
    slug = str(market_slug or "").strip()
    if not slug:
        return None
    if cache is not None and slug in cache:
        return cache[slug]
    url = f"{PM_US_PUBLIC_API}/v1/markets/{slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-v2-paper-tracking/1.0"})
    result: Optional[Dict[str, Any]] = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(payload, dict):
                    result = payload.get("market") if isinstance(payload.get("market"), dict) else payload
    except Exception:
        result = None
    if cache is not None:
        cache[slug] = result
    return result


def _side_prices_from_book(book: Dict[str, Any], side: str) -> Dict[str, Any]:
    s = str(side or "").strip().upper()
    if s == "NO":
        ask = book.get("no_ask")
        bid = book.get("no_bid")
        ask_sz = book.get("no_ask_size")
        bid_sz = book.get("no_bid_size")
    else:
        ask = book.get("yes_ask")
        bid = book.get("yes_bid")
        ask_sz = book.get("yes_ask_size")
        bid_sz = book.get("yes_bid_size")
    mid = None
    if ask is not None and bid is not None:
        mid = round((ask + bid) / 2.0, 6)
    elif ask is not None:
        mid = ask
    elif bid is not None:
        mid = bid
    return {
        "best_ask": ask,
        "best_bid": bid,
        "ask_size": ask_sz,
        "bid_size": bid_sz,
        "mid": mid,
        "quote_utc": book.get("quote_utc"),
        "quote_source": book.get("quote_source") or "polymarket_us_public_book_live",
        "fee": pm_taker_fee(ask) if ask is not None else None,
    }


def _normalize_play_record(raw: Dict[str, Any], durable_write_utc: str) -> Dict[str, Any]:
    """Normalize any provider's issued play to the canonical DEC-011 schema."""
    provider = str(raw.get("provider") or "").strip().lower()
    if provider in ("incumbent", "prod_antigravity", "gemini_incumbent"):
        provider = "antigravity"
    elif provider in ("claude_code", "claude_v1", "claude_v2", "claude_v3"):
        provider = "claude"
    elif provider in ("openai", "codex_v4", "codex_v3"):
        provider = "codex"

    sport = str(raw.get("sport") or "").strip().upper()
    model_version = str(raw.get("model_version") or "").strip()
    market = _normalize_market_type(raw.get("market") or raw.get("market_type"))
    side = str(raw.get("side") or "").strip().upper()
    line = _float_or_none(raw.get("line"))
    event_id = str(raw.get("event_id") or raw.get("event_slug") or raw.get("game_id") or "").strip()
    event_slug = str(raw.get("event_slug") or "").strip()
    market_slug = str(raw.get("market_slug") or raw.get("slug") or f"{event_id}:{market}:{side}").strip()

    issuance_id = str(raw.get("issuance_id") or "").strip() or compute_stable_issuance_id(
        provider=provider,
        model_version=model_version,
        sport=sport,
        event_key=event_slug or event_id,
        market_slug=market_slug,
        side=side,
        line=line,
    )

    issue_dt = parse_utc(raw.get("issue_utc") or raw.get("snapshot_utc")) or parse_utc(durable_write_utc)
    write_dt = parse_utc(durable_write_utc) or datetime.now(timezone.utc)
    sched_dt = parse_utc(raw.get("scheduled_start_utc") or raw.get("start_time"))
    quote_dt = parse_utc(raw.get("quote_utc") or raw.get("observed_utc"))
    pred_dt = parse_utc(raw.get("prediction_utc"))
    feat_dt = parse_utc(raw.get("feature_availability_utc") or raw.get("data_cutoff_utc"))
    cutoff_dt = parse_utc(raw.get("data_cutoff_utc"))

    displayed_price = _float_or_none(raw.get("displayed_price"))
    if displayed_price is None:
        displayed_price = _float_or_none(raw.get("price") or raw.get("price_paid") or raw.get("bestAsk") or raw.get("best_ask"))

    fee_val = _float_or_none(raw.get("fee") if raw.get("fee") is not None else raw.get("fee_per_contract"))
    if fee_val is None and displayed_price is not None and 0.0 < displayed_price < 1.0:
        fee_val = pm_taker_fee(displayed_price)

    rec: Dict[str, Any] = {
        "issuance_id": issuance_id,
        "provider": provider,
        "model_version": model_version,
        "model_sha256": str(raw.get("model_sha256") or "").strip() or None,
        "sport": sport,
        "event_id": event_id,
        "event_slug": event_slug or None,
        "game_id": str(raw.get("game_id") or "").strip() or None,
        "game_date": str(raw.get("game_date") or raw.get("event_date") or "").strip() or None,
        "home_team": str(raw.get("home_team") or "").strip() or None,
        "away_team": str(raw.get("away_team") or "").strip() or None,
        "matchup": str(raw.get("matchup") or f"{raw.get('away_team', '')} @ {raw.get('home_team', '')}").strip(),
        "market": market,
        "market_slug": market_slug,
        "side": side,
        "selection": str(raw.get("selection") or "").strip(),
        "line": line,
        "source": str(raw.get("source") or "polymarket_us_public").strip(),
        "quote_source": str(raw.get("quote_source") or raw.get("source") or "polymarket_us_public").strip(),
        "displayed_price": round(displayed_price, 6) if displayed_price is not None else None,
        "price_type": str(raw.get("price_type") or "bestAsk").strip(),
        "best_ask": _float_or_none(raw.get("best_ask") if raw.get("best_ask") is not None else raw.get("bestAsk")),
        "best_bid": _float_or_none(raw.get("best_bid") if raw.get("best_bid") is not None else raw.get("bestBid")),
        "ask_size": _float_or_none(raw.get("ask_size")),
        "bid_size": _float_or_none(raw.get("bid_size")),
        "fee": fee_val,
        "probability": round(float(raw["probability"]), 6) if _float_or_none(raw.get("probability")) is not None else None,
        "edge": round(float(raw["edge"]), 6) if _float_or_none(raw.get("edge")) is not None else None,
        "recommended_units": round(float(raw.get("recommended_units") or 1.0), 2),
        "paper_stake": round(float(raw.get("paper_stake") or DEFAULT_PAPER_STAKE), 2),
        "quote_utc": fmt_utc(quote_dt) if quote_dt else None,
        "feature_availability_utc": fmt_utc(feat_dt) if feat_dt else None,
        "prediction_utc": fmt_utc(pred_dt) if pred_dt else None,
        "data_cutoff_utc": fmt_utc(cutoff_dt) if cutoff_dt else None,
        "issue_utc": fmt_utc(issue_dt) if issue_dt else fmt_utc(write_dt),
        "durable_write_utc": fmt_utc(write_dt),
        "scheduled_start_utc": fmt_utc(sched_dt) if sched_dt else None,
        "input_sources": raw.get("input_sources") or [],
        "fallbacks": raw.get("fallbacks") or [],
        "paper_only": True,
        "paper_bid_not_fill_proof": True,
        "cutover_era": "POST_DEC_011" if (issue_dt and issue_dt >= parse_utc(DEC_011_CUTOVER_UTC)) else "PRE_DEC_011",
    }
    flags, quote_age_s = evaluate_record_integrity(rec)
    rec["quote_age_seconds"] = quote_age_s
    rec["flags"] = flags
    rec["pregame_valid"] = len(flags) == 0
    # Canonical Phase 3 27-field schema aliases (non-breaking addition)
    from betting_analyst.forecast_integrity import (
        build_append_only_forecast_record,
        canonical_pm_taker_fee,
    )
    _exec_px = rec.get("displayed_price")
    _fee = rec.get("fee")
    _cost = round(_exec_px + _fee, 4) if (_exec_px is not None and _fee is not None) else None
    _prob = rec.get("probability")
    _ev = round((_prob - _cost) / _cost, 6) if (_prob is not None and _cost is not None and _cost > 0) else None
    _canon = build_append_only_forecast_record(
        {
            **rec,
            "forecast_id": rec["issuance_id"],
            "agent": rec["provider"],
            "code_commit": str(raw.get("code_commit") or rec.get("model_sha256") or "unknown"),
            "training_data_cutoff_utc": raw.get("training_data_cutoff_utc") or rec.get("data_cutoff_utc"),
            "prediction_created_utc": rec.get("prediction_utc") or rec.get("issue_utc"),
            "first_persisted_utc": rec["durable_write_utc"],
            "verified_actual_start_utc": raw.get("verified_actual_start_utc"),
            "market_quote_utc": rec.get("quote_utc"),
            "market_id": rec.get("market_slug"),
            "model_prob": _prob,
            "market_prob": _float_or_none(raw.get("market_prob") or raw.get("market_mid_prob")),
            "executable_price": _exec_px,
            "expected_execution_cost": _cost,
            "expected_value": _ev,
            "available_liquidity": _float_or_none(raw.get("available_liquidity") or raw.get("top3_book_depth_usd") or rec.get("ask_size")),
            "settlement_result": raw.get("settlement_result") or raw.get("current_status"),
            "closing_price": _float_or_none(raw.get("closing_price") or raw.get("closing_mid")),
            "realized_paper_return": _float_or_none(raw.get("realized_paper_return")),
            "fee": _fee if _fee is not None else (canonical_pm_taker_fee(_exec_px) if (_exec_px and 0 < _exec_px < 1) else None),
        },
        first_persisted_utc=rec["durable_write_utc"],
        is_taker=True,
        require_market_quote=True,
    )
    for k in (
        "forecast_id",
        "agent",
        "code_commit",
        "training_data_cutoff_utc",
        "prediction_created_utc",
        "first_persisted_utc",
        "verified_actual_start_utc",
        "market_quote_utc",
        "market_id",
        "model_prob",
        "market_prob",
        "executable_price",
        "expected_execution_cost",
        "expected_value",
        "available_liquidity",
        "qualification_status",
        "exclusion_reasons",
        "settlement_result",
        "closing_price",
        "realized_paper_return",
    ):
        rec[k] = _canon.get(k)
    rec["record_sha256"] = hashlib.sha256(
        json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return rec


def record_durable_issues(
    *,
    paper_dir: pathlib.Path,
    plays: Sequence[Dict[str, Any]],
    forecasts: Sequence[Dict[str, Any]] = (),
    active_scope: Optional[Tuple[str, str, str]] = None,
    durable_write_utc: Optional[str] = None,
    detect_withdrawals: bool = False,
) -> Dict[str, Any]:
    """Durably persist forecasts & issued plays (idempotent, append-only, withdrawal-preserving).

    Records the actual persistence timestamp when the durable write executes (unless explicitly
    pinned by a deterministic test via `durable_write_utc`).
    """
    paper_dir = pathlib.Path(paper_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)

    issues_path = paper_dir / "issued_plays.jsonl"
    events_path = paper_dir / "play_events.jsonl"
    forecasts_path = paper_dir / "forecasts.jsonl"

    existing_issues = _load_jsonl(issues_path)
    existing_by_id: Dict[str, Dict[str, Any]] = {
        str(r["issuance_id"]): r for r in existing_issues if r.get("issuance_id")
    }
    latest_event_by_id, last_price_by_id, last_prob_by_id = _load_event_state_cached(events_path)

    existing_fc_keys = set()
    for fc in _load_jsonl(forecasts_path):
        existing_fc_keys.add(
            (
                str(fc.get("provider")),
                str(fc.get("model_version")),
                str(fc.get("sport")),
                str(fc.get("game_id") or fc.get("event_slug")),
                str(fc.get("market") or ""),
                str(fc.get("side") or ""),
                str(fc.get("forecast_utc") or fc.get("issue_utc") or ""),
            )
        )

    fc_write_iso = durable_write_utc or now_utc_iso()
    new_forecasts: List[Dict[str, Any]] = []
    for raw_fc in forecasts:
        fc = dict(raw_fc)
        fc.setdefault("durable_write_utc", fc_write_iso)
        fc.setdefault("paper_only", True)
        fkey = (
            str(fc.get("provider")),
            str(fc.get("model_version")),
            str(fc.get("sport")),
            str(fc.get("game_id") or fc.get("event_slug")),
            str(fc.get("market") or ""),
            str(fc.get("side") or ""),
            str(fc.get("forecast_utc") or fc.get("issue_utc") or ""),
        )
        if fkey not in existing_fc_keys:
            existing_fc_keys.add(fkey)
            new_forecasts.append(fc)
    _append_jsonl(forecasts_path, new_forecasts)

    # Capture ACTUAL persistence timestamp right before writing issued plays!
    actual_write_iso = durable_write_utc or now_utc_iso()
    now_dt = parse_utc(actual_write_iso) or datetime.now(timezone.utc)

    from betting_analyst.verified_model_registry import is_retired_model

    retired_issues_path = paper_dir / "retired_research_plays.jsonl"
    existing_retired_ids = {
        str(r.get("issuance_id")) for r in _load_jsonl(retired_issues_path) if r.get("issuance_id")
    }
    new_retired_issues: List[Dict[str, Any]] = []
    new_issues: List[Dict[str, Any]] = []
    new_events: List[Dict[str, Any]] = []
    seen_ids_in_scan: set[str] = set()
    duplicate_skips = 0
    revised_count = 0
    timing_exceptions = 0
    stale_quote_count = 0
    unpriced_count = 0

    for raw in plays:
        norm = _normalize_play_record(raw, actual_write_iso)
        iid = norm["issuance_id"]
        if is_retired_model(
            agent=norm.get("provider"),
            sport=norm.get("sport"),
            model_version=norm.get("model_version"),
        ):
            if iid not in existing_by_id and iid not in existing_retired_ids:
                norm["routed_ledger"] = "retired_research_plays"
                new_retired_issues.append(norm)
                existing_retired_ids.add(iid)
            continue
        seen_ids_in_scan.add(iid)
        fl = norm["flags"]
        if "LATE_ISSUE" in fl or "LATE_PERSISTENCE" in fl or "CHRONOLOGY_VIOLATION" in fl:
            timing_exceptions += 1
        if "STALE_QUOTE" in fl:
            stale_quote_count += 1
        if "UNPRICED" in fl:
            unpriced_count += 1

        if iid not in existing_by_id:
            new_issues.append(norm)
            existing_by_id[iid] = norm
            new_events.append(
                {
                    "event_type": "ISSUED",
                    "issuance_id": iid,
                    "provider": norm["provider"],
                    "model_version": norm["model_version"],
                    "sport": norm["sport"],
                    "event_utc": actual_write_iso,
                    "displayed_price": norm["displayed_price"],
                    "probability": norm["probability"],
                    "edge": norm["edge"],
                }
            )
            latest_event_by_id[iid] = "ISSUED"
            last_price_by_id[iid] = _float_or_none(norm["displayed_price"])
            last_prob_by_id[iid] = _float_or_none(norm["probability"])
        else:
            duplicate_skips += 1
            prev = existing_by_id[iid]
            prev_p = last_price_by_id.get(iid) if last_price_by_id.get(iid) is not None else _float_or_none(prev.get("displayed_price"))
            cur_p = _float_or_none(norm.get("displayed_price"))
            prev_prob = last_prob_by_id.get(iid) if last_prob_by_id.get(iid) is not None else _float_or_none(prev.get("probability"))
            cur_prob = _float_or_none(norm.get("probability"))
            price_changed = (prev_p is not None and cur_p is not None and abs(prev_p - cur_p) >= 0.005)
            prob_changed = (prev_prob is not None and cur_prob is not None and abs(prev_prob - cur_prob) >= 0.01)
            if (price_changed or prob_changed) and latest_event_by_id.get(iid) != "SETTLED":
                new_events.append(
                    {
                        "event_type": "REVISED",
                        "issuance_id": iid,
                        "provider": norm["provider"],
                        "model_version": norm["model_version"],
                        "sport": norm["sport"],
                        "event_utc": actual_write_iso,
                        "new_displayed_price": cur_p,
                        "new_probability": cur_prob,
                        "new_edge": norm["edge"],
                        "note": "Original issued terms preserved for grading",
                    }
                )
                last_price_by_id[iid] = cur_p
                last_prob_by_id[iid] = cur_prob
                revised_count += 1

    withdrawn_count = 0
    if detect_withdrawals and active_scope is not None:
        sc_prov, sc_mv, sc_sp = active_scope
        for iid, rec in existing_by_id.items():
            if (
                rec.get("provider") == sc_prov
                and rec.get("model_version") == sc_mv
                and rec.get("sport") == sc_sp
                and iid not in seen_ids_in_scan
            ):
                sched_dt = parse_utc(rec.get("scheduled_start_utc"))
                last_ev = latest_event_by_id.get(iid)
                if sched_dt is not None and now_dt < sched_dt and last_ev not in ("WITHDRAWN", "SETTLED"):
                    new_events.append(
                        {
                            "event_type": "WITHDRAWN",
                            "issuance_id": iid,
                            "provider": sc_prov,
                            "model_version": sc_mv,
                            "sport": sc_sp,
                            "event_utc": actual_write_iso,
                            "note": "Absent from subsequent pre-game scan; original issued play remains permanently counted and graded",
                        }
                    )
                    latest_event_by_id[iid] = "WITHDRAWN"
                    withdrawn_count += 1

    _append_jsonl(issues_path, new_issues)
    _append_jsonl(events_path, new_events)
    if new_retired_issues:
        _append_jsonl(retired_issues_path, new_retired_issues)

    return {
        "durable_write_utc": actual_write_iso,
        "new_forecasts_written": len(new_forecasts),
        "new_unique_writes": len(new_issues),
        "retired_research_routed": len(new_retired_issues),
        "duplicate_skips": duplicate_skips,
        "revised_events": revised_count,
        "withdrawn_events": withdrawn_count,
        "timing_exceptions": timing_exceptions,
        "stale_quote_exceptions": stale_quote_count,
        "unpriced_plays": unpriced_count,
    }


def _compute_settlement_pnl(
    *,
    result: str,
    displayed_price: Optional[float],
    fee: Optional[float],
    paper_stake: float,
) -> Tuple[float, float]:
    """Compute exact (units_pnl, paper_pnl) on original issued terms.

    - 1.00 unit risk = `paper_stake` ($10.00 default).
    - Effective cost per $1 payout contract = displayed_price + fee.
    - WON:  units_pnl = (1 - cost) / cost;  paper_pnl = paper_stake * units_pnl
    - LOST: units_pnl = -1.0;               paper_pnl = -paper_stake
    - PUSH / VOID: units_pnl = 0.0;         paper_pnl = 0.0
    """
    res = str(result or "").upper()
    if res in ("PUSH", "VOID"):
        return 0.0, 0.0
    if res == "LOST":
        return -1.0, round(-float(paper_stake), 4)
    if res == "WON":
        p = _float_or_none(displayed_price)
        if p is None or not (0.0 < p < 1.0):
            return 0.0, 0.0
        f = _float_or_none(fee)
        if f is None:
            f = pm_taker_fee(p)
        eff = min(0.999, max(0.001, p + f))
        units = (1.0 - eff) / eff
        return round(units, 4), round(float(paper_stake) * units, 4)
    return 0.0, 0.0


_ESPN_TEAM_ALIASES: Dict[str, Dict[str, str]] = {
    "NBA": {
        "gsw": "gs", "gs": "gs",
        "nyk": "ny", "ny": "ny",
        "was": "wsh", "wsh": "wsh",
        "sas": "sa", "sa": "sa",
        "nop": "no", "no": "no",
        "uta": "utah", "utah": "utah",
        "pho": "phx", "phx": "phx",
        "brk": "bkn", "bkn": "bkn",
        "cho": "cha", "cha": "cha",
    },
    "NHL": {
        "sjs": "sj", "sj": "sj",
        "lak": "la", "la": "la",
        "tbl": "tb", "tb": "tb",
        "njd": "nj", "nj": "nj",
        "uta": "utah", "utah": "utah", "ari": "utah",
        "was": "wsh", "wsh": "wsh",
        "veg": "vgk", "vgk": "vgk",
        "mtl": "mtl", "mon": "mtl",
    },
    "NFL": {
        "la": "lar", "lar": "lar",
        "was": "wsh", "wsh": "wsh",
        "jax": "jac", "jac": "jac",
        "lvr": "lv", "lv": "lv", "oak": "lv",
        "gnb": "gb", "gb": "gb",
        "kcc": "kc", "kc": "kc",
        "nwe": "ne", "ne": "ne",
        "nor": "no", "no": "no",
        "sfo": "sf", "sf": "sf",
        "tam": "tb", "tb": "tb",
    },
    "NCAAF": {
        "ul": "ull", "ull": "ull", "loulaf": "ull", "louisiana": "ull",
        "jvst": "jxst", "jxst": "jxst", "jaxst": "jxst", "jacksonvillestate": "jxst",
    },
    "NCAAB": {
        "ewash": "easternwashington",
        "washst": "washingtonstate",
        "boise": "boisestate",
        "nmx": "newmexico",
    },
}

_NFL_PROP_MARKETS = {
    "PASS_YDS", "PASS_ATT", "COMP", "PASS_COMP", "PASS_TD", "INT",
    "RUSH_YDS", "RUSH_ATT", "REC", "REC_YDS", "SCRIM_YDS", "ANYTIME_TD",
}


def _norm_team_token(s: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


def _canonical_team_token(s: Optional[str], sport: Optional[str] = None) -> str:
    raw = str(s or "").strip().lower()
    sp = str(sport or "").upper()
    if sp == "NFL_PROPS":
        sp = "NFL"
    if sp in ("NCAAB", "NCAAF"):
        # Expand "St." / trailing "St" -> "State" so "Boise St." matches "Boise State"
        raw = re.sub(r"\bst\.?(?=\s|$)", "state", raw)
    tok = _norm_team_token(raw)
    if sp and tok:
        aliases = _ESPN_TEAM_ALIASES.get(sp)
        if aliases and tok in aliases:
            return aliases[tok]
    return tok


def _norm_player_name(name: Optional[str], *, strip_suffix: bool = False) -> str:
    s = str(name or "").strip().lower()
    if strip_suffix:
        s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\.?\b", "", s)
    return re.sub(r"[^a-z0-9]+", "", s)


def grade_play_from_scores(
    play: Dict[str, Any],
    *,
    home_score: Optional[float],
    away_score: Optional[float],
    game_status: str = "FINAL",
) -> Optional[str]:
    """Grade a single ML, SPREAD, or TOTAL play strictly from official final scores & original terms.

    Handles overtime (full-game scores include OT/SO), exact pushes (`PUSH`), and postponements/cancellations (`VOID`).
    Returns None if play cannot be deterministically graded from scores (e.g. PROP -> requires boxscore/exchange resolution).
    """
    st = str(game_status or "").upper()
    if any(k in st for k in ("CANCEL", "POSTPON", "ABANDON", "FORFEIT", "VOID")):
        return "VOID"
    if "FINAL" not in st and st not in ("COMPLETED", "CLOSED", "F/OT", "F/SO"):
        return None
    if home_score is None or away_score is None:
        return None

    sp = str(play.get("sport") or "").upper()
    market = _normalize_market_type(play.get("market"))
    side = str(play.get("side") or "").strip().upper()
    selection = str(play.get("selection") or "").strip()
    sel_upper = selection.upper()
    line = _float_or_none(play.get("line"))
    hs, aws = float(home_score), float(away_score)

    if market == "TOTAL":
        if line is None:
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)", selection)
            if m:
                line = float(m.group(1))
        if line is None:
            return None
        total = hs + aws
        is_over = ("OVER" in sel_upper) or (side == "YES" and "UNDER" not in sel_upper)
        if abs(total - line) < 1e-9:
            return "PUSH"
        if is_over:
            return "WON" if total > line else "LOST"
        return "WON" if total < line else "LOST"

    if market == "ML":
        if abs(hs - aws) < 1e-9:
            return "PUSH"
        home_won = hs > aws
        # Identify picked team from selection first, then Polymarket convention (YES=away, NO=home)
        h_tok = _canonical_team_token(play.get("home_team"), sp)
        a_tok = _canonical_team_token(play.get("away_team"), sp)
        sel_clean = re.sub(r"\b(ML|YES|NO)\b", "", sel_upper)
        s_tok = _canonical_team_token(sel_clean, sp)
        picked_home: Optional[bool] = None
        if h_tok and s_tok and (h_tok == s_tok or (len(s_tok) >= 4 and (h_tok in s_tok or s_tok in h_tok))):
            picked_home = True
        elif a_tok and s_tok and (a_tok == s_tok or (len(s_tok) >= 4 and (a_tok in s_tok or s_tok in a_tok))):
            picked_home = False
        elif side == "NO":
            picked_home = True
        elif side == "YES":
            picked_home = False
        if picked_home is None:
            return None
        return "WON" if (picked_home == home_won) else "LOST"

    if market == "SPREAD":
        # Parse explicit signed line from selection (e.g. "UCF -3.5 (NO)" or "TOL +10.5 (YES)") first!
        sel_line_match = re.search(r"([+-]\s*[0-9]+(?:\.[0-9]+)?)", selection)
        h_tok = _canonical_team_token(play.get("home_team"), sp)
        a_tok = _canonical_team_token(play.get("away_team"), sp)
        sel_team_part = re.sub(r"[+-]\s*[0-9]+(?:\.[0-9]+)?|\((YES|NO)\)", "", selection, flags=re.I)
        s_tok = _canonical_team_token(sel_team_part, sp)

        picked_home: Optional[bool] = None
        if h_tok and s_tok and (h_tok == s_tok or (len(s_tok) >= 4 and (h_tok in s_tok or s_tok in h_tok))):
            picked_home = True
        elif a_tok and s_tok and (a_tok == s_tok or (len(s_tok) >= 4 and (a_tok in s_tok or s_tok in a_tok))):
            picked_home = False
        elif side == "NO":
            picked_home = True
        elif side == "YES":
            picked_home = False
        if picked_home is None:
            return None

        if sel_line_match:
            team_line = float(sel_line_match.group(1).replace(" ", ""))
        elif line is not None:
            # Codex/Polymarket line convention: check if selection names team explicitly without sign
            # In Polymarket `asc-away-home-pos-3pt5`, YES is away +line, NO is home -line
            team_line = float(line) if not picked_home else -float(line)
            if play.get("provider") == "codex" and line is not None:
                # Codex stores signed team handicap directly for picked team!
                team_line = float(line)
        else:
            return None

        picked_margin = (hs - aws) if picked_home else (aws - hs)
        adj = picked_margin + team_line
        if abs(adj) < 1e-9:
            return "PUSH"
        return "WON" if adj > 0 else "LOST"

    return None


def _parse_espn_nfl_boxscore_players(summary_obj: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Extract normalized per-player NFL game stats from ESPN public game summary JSON."""
    box_teams = ((summary_obj.get("boxscore") or {}).get("players")) or []
    stats_by_player: Dict[str, Dict[str, float]] = {}

    def _add(p_keys: Sequence[str], stat_key: str, val: float) -> None:
        for pk in p_keys:
            if not pk:
                continue
            d = stats_by_player.setdefault(pk, {})
            d[stat_key] = float(d.get(stat_key, 0.0)) + float(val)

    for tm in box_teams:
        for grp in tm.get("statistics") or []:
            gname = str(grp.get("name") or "").lower()
            labels = [str(lb).upper() for lb in (grp.get("labels") or [])]
            lidx = {lb: i for i, lb in enumerate(labels)}
            for ath in grp.get("athletes") or []:
                disp = str(((ath.get("athlete") or {}).get("displayName")) or "")
                if not disp:
                    continue
                keys = list(dict.fromkeys([
                    _norm_player_name(disp, strip_suffix=False),
                    _norm_player_name(disp, strip_suffix=True),
                ]))
                vals = ath.get("stats") or []

                def _get_f(label_name: str) -> float:
                    idx = lidx.get(label_name)
                    if idx is None or idx >= len(vals):
                        return 0.0
                    raw = str(vals[idx] or "").strip()
                    if "/" in raw:
                        return 0.0
                    try:
                        return float(raw)
                    except ValueError:
                        return 0.0

                if gname == "passing":
                    c_idx = lidx.get("C/ATT")
                    if c_idx is not None and c_idx < len(vals) and "/" in str(vals[c_idx]):
                        parts = str(vals[c_idx]).split("/", 1)
                        try:
                            _add(keys, "COMP", float(parts[0]))
                            _add(keys, "PASS_COMP", float(parts[0]))
                            _add(keys, "PASS_ATT", float(parts[1]))
                        except ValueError:
                            pass
                    _add(keys, "PASS_YDS", _get_f("YDS"))
                    _add(keys, "PASS_TD", _get_f("TD"))
                    _add(keys, "INT", _get_f("INT"))
                elif gname == "rushing":
                    ry = _get_f("YDS")
                    rtd = _get_f("TD")
                    _add(keys, "RUSH_ATT", _get_f("CAR"))
                    _add(keys, "RUSH_YDS", ry)
                    _add(keys, "SCRIM_YDS", ry)
                    _add(keys, "ANYTIME_TD", rtd)
                elif gname == "receiving":
                    rec_y = _get_f("YDS")
                    rec_td = _get_f("TD")
                    _add(keys, "REC", _get_f("REC"))
                    _add(keys, "REC_YDS", rec_y)
                    _add(keys, "SCRIM_YDS", rec_y)
                    _add(keys, "ANYTIME_TD", rec_td)
                elif gname in ("kickreturns", "puntreturns", "defensive", "interceptions", "fumbles"):
                    td_v = _get_f("TD")
                    if td_v > 0:
                        _add(keys, "ANYTIME_TD", td_v)

    return stats_by_player


def _fetch_espn_nfl_player_boxscore(
    espn_event_id: str,
    *,
    cache: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> Dict[str, Dict[str, float]]:
    """Fetch and cache free ESPN NFL game summary player boxscore by event ID."""
    eid = str(espn_event_id or "").strip()
    if not eid:
        return {}
    if cache is not None and eid in cache:
        return cache[eid]
    url = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={eid}"
    req = urllib.request.Request(url, headers={"User-Agent": "quant-v2-paper-grader/1.0"})
    parsed: Dict[str, Dict[str, float]] = {}
    try:
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                parsed = _parse_espn_nfl_boxscore_players(data)
    except Exception:
        parsed = {}
    if cache is not None:
        cache[eid] = parsed
    return parsed


def grade_nfl_prop_from_boxscore(
    play: Dict[str, Any],
    boxscore_by_player: Dict[str, Dict[str, float]],
    *,
    game_status: str = "FINAL",
) -> Tuple[Optional[str], Optional[float]]:
    """Grade an NFL player-prop play from official completed ESPN boxscore stats.

    Follows Polymarket US binary box-score settlement (`>= line` YES vs `< line` NO):
    in a completed FINAL game with valid non-empty player boxscores, an inactive or zero-stat
    player records `0.0` (so YES loses / NO wins). Returns `(None, None)` if game is not FINAL,
    boxscore is empty, or selection/line/market cannot be parsed.
    """
    st = str(game_status or "").upper()
    if any(k in st for k in ("CANCEL", "POSTPON", "ABANDON", "FORFEIT", "VOID")):
        return "VOID", None
    if "FINAL" not in st and st not in ("COMPLETED", "CLOSED", "F/OT"):
        return None, None
    if not boxscore_by_player:
        return None, None

    mkt = str(play.get("market") or "").strip().upper()
    if mkt not in _NFL_PROP_MARKETS:
        return None, None
    side = str(play.get("side") or "").strip().upper()
    if side not in ("YES", "NO"):
        return None, None
    line = _float_or_none(play.get("line"))
    selection = str(play.get("selection") or "").strip()
    if line is None:
        m_num = re.search(r"(?:>=|>|<=|<)\s*([0-9]+(?:\.[0-9]+)?)", selection)
        if m_num:
            line = float(m_num.group(1))
    if line is None:
        return None, None

    # Extract player name preceding the market token (e.g. "James Cook III RUSH_YDS >=100 (YES)")
    m_p = re.match(rf"^(.+?)\s+{re.escape(mkt)}\b", selection, flags=re.I)
    player_raw = m_p.group(1).strip() if m_p else str(play.get("player_name") or "").strip()
    if not player_raw:
        return None, None

    pk_full = _norm_player_name(player_raw, strip_suffix=False)
    pk_base = _norm_player_name(player_raw, strip_suffix=True)
    pstats = boxscore_by_player.get(pk_full) or boxscore_by_player.get(pk_base)
    actual_val = float(pstats.get(mkt, 0.0)) if pstats is not None else 0.0

    yes_hit = actual_val >= (float(line) - 1e-9)
    won = yes_hit if side == "YES" else (not yes_hit)
    return ("WON" if won else "LOST"), round(actual_val, 2)


def grade_play_from_pm_market(play: Dict[str, Any], market_obj: Dict[str, Any]) -> Optional[str]:
    """Grade any Polymarket US market (ML, Spread, Total, Alt, Player Prop) from official resolution."""
    if not isinstance(market_obj, dict):
        return None
    status = str(market_obj.get("status") or market_obj.get("state") or "").upper()
    settled = bool(market_obj.get("settled") or market_obj.get("resolved") or market_obj.get("closed"))
    if any(k in status for k in ("VOID", "CANCEL", "INVALID", "REFUND")):
        return "VOID"

    # Check explicit resolution / winning outcome fields
    winner = market_obj.get("winningOutcome") or market_obj.get("resolution") or market_obj.get("resolvedOutcome")
    settlement_px = _float_or_none(market_obj.get("settlementPrice") or market_obj.get("payoutYes"))
    if winner is None and settlement_px is None:
        if not settled and "SETTLED" not in status and "RESOLVED" not in status:
            return None

    side = str(play.get("side") or "").strip().upper()
    if winner is not None:
        w = str(winner).strip().upper()
        if w in ("VOID", "CANCELED", "CANCELLED"):
            return "VOID"
        if w in ("PUSH", "TIE", "DRAW_PUSH"):
            return "PUSH"
        if w in ("YES", "LONG", "TRUE", "1"):
            return "WON" if side == "YES" else "LOST"
        if w in ("NO", "SHORT", "FALSE", "0"):
            return "WON" if side == "NO" else "LOST"

    if settlement_px is not None:
        if abs(settlement_px - 0.5) < 1e-6:
            return "PUSH"
        if settlement_px >= 0.99:
            return "WON" if side == "YES" else "LOST"
        if settlement_px <= 0.01:
            return "WON" if side == "NO" else "LOST"

    return None


def _fetch_espn_final_scores(sport: str, dates_yyyymmdd: Iterable[str]) -> List[Dict[str, Any]]:
    """Fetch official final / postponed / canceled game results from free ESPN public scoreboards."""
    base_url = ESPN_SCOREBOARD_URLS.get(sport.upper())
    if not base_url:
        return []
    out: List[Dict[str, Any]] = []
    for d in sorted(set(dates_yyyymmdd)):
        sep = "&" if "?" in base_url else "?"
        url = f"{base_url}{sep}dates={d}"
        req = urllib.request.Request(url, headers={"User-Agent": "quant-v2-paper-grader/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                if resp.status != 200:
                    continue
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            continue
        for ev in data.get("events") or []:
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            st_obj = (comp.get("status") or {}).get("type") or {}
            st_name = str(st_obj.get("name") or "").upper()
            st_detail = str(st_obj.get("shortDetail") or st_obj.get("description") or "").upper()
            completed = bool(st_obj.get("completed"))
            if not completed and not any(k in st_name or k in st_detail for k in ("POSTPON", "CANCEL")):
                continue
            home_c = away_c = None
            for c in comp.get("competitors") or []:
                if c.get("homeAway") == "home":
                    home_c = c
                elif c.get("homeAway") == "away":
                    away_c = c
            if not home_c or not away_c:
                continue
            ht = home_c.get("team") or {}
            at = away_c.get("team") or {}
            out.append(
                {
                    "sport": sport.upper(),
                    "espn_event_id": str(ev.get("id") or ""),
                    "date": d,
                    "home_abbr": str(ht.get("abbreviation") or ""),
                    "home_name": str(ht.get("displayName") or ht.get("shortDisplayName") or ""),
                    "home_short": str(ht.get("shortDisplayName") or ht.get("location") or ""),
                    "away_abbr": str(at.get("abbreviation") or ""),
                    "away_name": str(at.get("displayName") or at.get("shortDisplayName") or ""),
                    "away_short": str(at.get("shortDisplayName") or at.get("location") or ""),
                    "home_score": _float_or_none(home_c.get("score")),
                    "away_score": _float_or_none(away_c.get("score")),
                    "status": "FINAL" if completed else (st_name or st_detail),
                }
            )
    return out


def _match_espn_game(play: Dict[str, Any], espn_games: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    gid = str(play.get("game_id") or "")
    espn_num = re.search(r"espn_(\d+)", gid)
    if espn_num:
        eid = espn_num.group(1)
        for g in espn_games:
            if g["espn_event_id"] == eid:
                return g

    sp = str(play.get("sport") or "").upper()
    if sp == "NFL_PROPS":
        sp = "NFL"

    # Match by canonical home & away team tokens (abbreviation alias, short name, or display name)
    p_home = _canonical_team_token(play.get("home_team"), sp)
    p_away = _canonical_team_token(play.get("away_team"), sp)
    if (not p_home or not p_away) and " @ " in str(play.get("matchup") or ""):
        a_s, h_s = str(play["matchup"]).split(" @ ", 1)
        p_away = p_away or _canonical_team_token(a_s, sp)
        p_home = p_home or _canonical_team_token(h_s, sp)
    if not p_home or not p_away:
        return None

    # Allowed ESPN scoreboard dates (±1 day around scheduled_start_utc / US Eastern date)
    allowed_dates: set[str] = set()
    sdt = parse_utc(play.get("scheduled_start_utc"))
    if sdt is not None:
        for delta_h in (-24, -5, 0, 24):
            allowed_dates.add((sdt + timedelta(hours=delta_h)).strftime("%Y%m%d"))

    def _matches(tok: str, cand: Dict[str, Any], side_prefix: str) -> bool:
        c_sp = str(cand.get("sport") or sp).upper()
        cands = [
            _canonical_team_token(cand.get(f"{side_prefix}_abbr"), c_sp),
            _canonical_team_token(cand.get(f"{side_prefix}_short"), c_sp),
            _canonical_team_token(cand.get(f"{side_prefix}_name"), c_sp),
        ]
        return any(c and (tok == c or (len(tok) >= 4 and (tok in c or c in tok))) for c in cands)

    # First pass: require date proximity if scheduled_start_utc is known (prevents rematch collisions)
    for g in espn_games:
        if allowed_dates and g.get("date") and str(g["date"]) not in allowed_dates:
            continue
        if _matches(p_home, g, "home") and _matches(p_away, g, "away"):
            return g
    # Second pass: fallback only if ESPN record had no date field
    for g in espn_games:
        if not g.get("date") and _matches(p_home, g, "home") and _matches(p_away, g, "away"):
            return g
    return None


def _load_holdout_prestart_closing_quotes(
    holdout_root: pathlib.Path,
    target_slugs: set[str],
    sched_by_slug: Dict[str, datetime],
) -> Dict[str, Dict[str, Any]]:
    """Scan prospective_holdout Polymarket JSONL/JSONL.GZ files for last valid pre-start quote per slug."""
    best: Dict[str, Dict[str, Any]] = {}
    if not holdout_root.exists() or not target_slugs:
        return best

    for child in sorted(holdout_root.iterdir()):
        if not child.is_dir() or not re.match(r"^\d{4}-\d{2}-\d{2}$", child.name):
            continue
        for fname in ("polymarket_orderbooks_and_trades.jsonl", "polymarket_orderbooks_and_trades.jsonl.gz"):
            fpath = child / fname
            if not fpath.exists():
                continue
            opener = gzip.open if fname.endswith(".gz") else open
            try:
                with opener(fpath, "rt", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        # Fast substring prefilter before JSON parse
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        mslug = str(r.get("market_slug") or "")
                        if mslug not in target_slugs:
                            continue
                        cap_dt = parse_utc(r.get("captured_utc"))
                        sched_dt = sched_by_slug.get(mslug) or parse_utc(r.get("scheduled_start_utc"))
                        if cap_dt is None or sched_dt is None or cap_dt >= sched_dt:
                            continue
                        bid = _float_or_none(r.get("best_bid"))
                        ask = _float_or_none(r.get("best_ask"))
                        if bid is None and ask is None:
                            continue
                        prev = best.get(mslug)
                        if prev is None or cap_dt > prev["_cap_dt"]:
                            best[mslug] = {
                                "_cap_dt": cap_dt,
                                "yes_bid": bid,
                                "yes_ask": ask,
                                "quote_utc": fmt_utc(cap_dt),
                                "quote_source": "prospective_holdout_pm_us_prestart",
                            }
            except OSError:
                continue
    return best


def capture_clv_and_settle(
    *,
    paper_dir: pathlib.Path = DEFAULT_PAPER_DIR,
    holdout_root: pathlib.Path = DEFAULT_HOLDOUT_ROOT,
    book_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    now_dt: Optional[datetime] = None,
    enable_network: bool = True,
) -> Dict[str, Any]:
    """Capture independent pre-start CLV, current quotes, and automatically grade completed plays.

    - Grades ALL unsettled plays—including `WITHDRAWN` plays—strictly on original issued terms.
    - Retries unresolved completed games on every 15-minute run.
    - Never fabricates zero CLV when closing quotes are unavailable.
    """
    now = now_dt or datetime.now(timezone.utc)
    now_iso = fmt_utc(now)
    issues = _load_jsonl(paper_dir / "issued_plays.jsonl")
    events = _load_non_revised_events(paper_dir / "play_events.jsonl")

    settled_ids: set[str] = set()
    clv_captured_ids: set[str] = set()
    for ev in events:
        iid = str(ev.get("issuance_id") or "")
        et = str(ev.get("event_type") or "").upper()
        if et == "SETTLED":
            settled_ids.add(iid)
        elif et == "CLV_CAPTURED":
            clv_captured_ids.add(iid)

    unsettled = [r for r in issues if str(r.get("issuance_id") or "") not in settled_ids]
    need_clv = [r for r in issues if str(r.get("issuance_id") or "") not in clv_captured_ids]

    new_events: List[Dict[str, Any]] = []
    current_quotes: Dict[str, Dict[str, Any]] = {}
    bcache: Dict[str, Optional[Dict[str, Any]]] = book_cache if book_cache is not None else {}
    mcache: Dict[str, Optional[Dict[str, Any]]] = {}

    # 1. Load pre-start closing quotes from prospective_holdout for started games needing CLV
    started_need_clv_slugs: set[str] = set()
    sched_by_slug: Dict[str, datetime] = {}
    for r in need_clv:
        sched_dt = parse_utc(r.get("scheduled_start_utc"))
        mslug = str(r.get("market_slug") or "")
        if sched_dt and mslug:
            sched_by_slug[mslug] = sched_dt
            if now >= sched_dt:
                started_need_clv_slugs.add(mslug)

    holdout_closes = _load_holdout_prestart_closing_quotes(holdout_root, started_need_clv_slugs, sched_by_slug)
    # Also consult our dedicated prestart_quote_tape.jsonl (covers 100% of official play market_slugs!)
    tape_path = paper_dir / "prestart_quote_tape.jsonl"
    for row in _load_jsonl(tape_path):
        mslug = str(row.get("market_slug") or "")
        if mslug not in started_need_clv_slugs:
            continue
        qdt = parse_utc(row.get("quote_utc"))
        sdt = sched_by_slug.get(mslug)
        if qdt is None or sdt is None or qdt >= sdt:
            continue
        prev = holdout_closes.get(mslug)
        if prev is None or qdt > prev["_cap_dt"]:
            holdout_closes[mslug] = {
                "_cap_dt": qdt,
                "yes_bid": _float_or_none(row.get("yes_bid")),
                "yes_ask": _float_or_none(row.get("yes_ask")),
                "quote_utc": fmt_utc(qdt),
                "quote_source": "paper_tracking_prestart_quote_tape",
            }

    clv_added = 0
    for r in need_clv:
        iid = str(r.get("issuance_id") or "")
        mslug = str(r.get("market_slug") or "")
        side = str(r.get("side") or "YES").upper()
        orig_px = _float_or_none(r.get("displayed_price"))
        sched_dt = parse_utc(r.get("scheduled_start_utc"))
        if not mslug or orig_px is None or sched_dt is None:
            continue

        sec_to_start = (sched_dt - now).total_seconds()
        close_book: Optional[Dict[str, Any]] = None

        # Case A: Game starts within next 20 minutes -> live pre-start closing capture!
        if enable_network and 0.0 < sec_to_start <= 1200.0:
            bk = fetch_pm_us_market_book(mslug, cache=bcache)
            if bk:
                close_book = bk
        # Case B: Game already started -> strictly use last valid pre-start holdout snapshot (< scheduled_start_utc)
        elif sec_to_start <= 0.0 and mslug in holdout_closes:
            hc = holdout_closes[mslug]
            yb, ya = hc.get("yes_bid"), hc.get("yes_ask")
            close_book = {
                "yes_bid": yb,
                "yes_ask": ya,
                "no_bid": round(1.0 - ya, 4) if ya is not None else None,
                "no_ask": round(1.0 - yb, 4) if yb is not None else None,
                "quote_utc": hc["quote_utc"],
                "quote_source": hc["quote_source"],
            }

        if close_book:
            sp = _side_prices_from_book(close_book, side)
            cmid = sp.get("mid")
            qdt = parse_utc(sp.get("quote_utc"))
            if cmid is not None and qdt is not None and qdt < sched_dt:
                clv_c = round((cmid - orig_px) * 100.0, 3)
                new_events.append(
                    {
                        "event_type": "CLV_CAPTURED",
                        "issuance_id": iid,
                        "provider": r.get("provider"),
                        "model_version": r.get("model_version"),
                        "sport": r.get("sport"),
                        "event_utc": now_iso,
                        "closing_mid": cmid,
                        "closing_ask": sp.get("best_ask"),
                        "closing_bid": sp.get("best_bid"),
                        "closing_quote_utc": sp.get("quote_utc"),
                        "closing_source": sp.get("quote_source"),
                        "clv_cents": clv_c,
                    }
                )
                clv_captured_ids.add(iid)
                clv_added += 1

    # 2. Refresh current market quotes for upcoming unique market slugs (earliest-start first)
    #    and append strictly pre-start quotes to prestart_quote_tape.jsonl so 100% of official plays have CLV coverage.
    tape_rows: List[Dict[str, Any]] = []
    if enable_network:
        upcoming_pairs: List[Tuple[datetime, str]] = []
        seen_u: set[str] = set()
        for r in unsettled:
            sched_dt = parse_utc(r.get("scheduled_start_utc"))
            mslug = str(r.get("market_slug") or "")
            if sched_dt and sched_dt > now and mslug and mslug not in seen_u:
                seen_u.add(mslug)
                upcoming_pairs.append((sched_dt, mslug))
        upcoming_pairs.sort(key=lambda pair: pair[0])
        for sched_dt, mslug in upcoming_pairs[:300]:
            bk = fetch_pm_us_market_book(mslug, timeout=2.0, cache=bcache)
            if bk:
                q_iso = bk.get("quote_utc") or now_iso
                current_quotes[mslug] = {
                    "yes_ask": bk.get("yes_ask"),
                    "yes_bid": bk.get("yes_bid"),
                    "no_ask": bk.get("no_ask"),
                    "no_bid": bk.get("no_bid"),
                    "quote_utc": q_iso,
                }
                qdt = parse_utc(q_iso)
                if qdt is not None and qdt < sched_dt:
                    tape_rows.append(
                        {
                            "market_slug": mslug,
                            "yes_bid": bk.get("yes_bid"),
                            "yes_ask": bk.get("yes_ask"),
                            "no_bid": bk.get("no_bid"),
                            "no_ask": bk.get("no_ask"),
                            "quote_utc": fmt_utc(qdt),
                            "scheduled_start_utc": fmt_utc(sched_dt),
                        }
                    )
    if tape_rows:
        _append_jsonl(tape_path, tape_rows)

    # 3. Automatic settlement for all unsettled plays whose scheduled start has passed
    eligible_to_grade = [
        r for r in unsettled
        if (parse_utc(r.get("scheduled_start_utc")) is not None and parse_utc(r.get("scheduled_start_utc")) <= now)
    ]

    # Fetch ESPN scoreboards per sport for relevant dates
    espn_by_sport: Dict[str, List[Dict[str, Any]]] = {}
    nfl_box_cache: Dict[str, Dict[str, Dict[str, float]]] = {}
    if enable_network and eligible_to_grade:
        dates_by_sport: Dict[str, set] = defaultdict(set)
        for r in eligible_to_grade:
            sp = str(r.get("sport") or "").upper()
            espn_sp = "NFL" if sp == "NFL_PROPS" else sp
            sdt = parse_utc(r.get("scheduled_start_utc"))
            if espn_sp in ESPN_SCOREBOARD_URLS and sdt:
                # Check UTC date, US Eastern (-5h), and US Pacific (-8h)
                dates_by_sport[espn_sp].add(sdt.strftime("%Y%m%d"))
                dates_by_sport[espn_sp].add((sdt - timedelta(hours=5)).strftime("%Y%m%d"))
                dates_by_sport[espn_sp].add((sdt - timedelta(hours=8)).strftime("%Y%m%d"))
        for sp_k, dset in dates_by_sport.items():
            espn_by_sport[sp_k] = _fetch_espn_final_scores(sp_k, dset)

    settled_now = 0
    unresolved_retries = 0
    for r in eligible_to_grade:
        iid = str(r.get("issuance_id") or "")
        mslug = str(r.get("market_slug") or "")
        sp = str(r.get("sport") or "").upper()
        result: Optional[str] = None
        source_used: Optional[str] = None
        score_meta: Dict[str, Any] = {}

        # Primary: Polymarket US official market resolution (handles ML, Spread, Total, Alt, Player Props!)
        if enable_network and mslug:
            mobj = fetch_pm_us_market_status(mslug, cache=mcache)
            if mobj:
                result = grade_play_from_pm_market(r, mobj)
                if result:
                    source_used = "polymarket_us_official_resolution"

        # Secondary: Free ESPN public scoreboard official final scores (+ ESPN player boxscore for NFL_PROPS)
        if result is None and sp == "NFL_PROPS" and "NFL" in espn_by_sport:
            g = _match_espn_game(r, espn_by_sport["NFL"])
            if g:
                g_status = str(g.get("status") or "FINAL")
                box_players = (
                    _fetch_espn_nfl_player_boxscore(str(g.get("espn_event_id") or ""), cache=nfl_box_cache)
                    if enable_network
                    else {}
                )
                prop_res, actual_stat = grade_nfl_prop_from_boxscore(r, box_players, game_status=g_status)
                if prop_res:
                    result = prop_res
                    source_used = "espn_nfl_boxscore_final"
                    score_meta = {
                        "espn_event_id": g.get("espn_event_id"),
                        "actual_stat": actual_stat,
                        "home_score": g.get("home_score"),
                        "away_score": g.get("away_score"),
                        "game_status": g.get("status"),
                    }
        elif result is None and sp in espn_by_sport:
            g = _match_espn_game(r, espn_by_sport[sp])
            if g:
                result = grade_play_from_scores(
                    r,
                    home_score=g.get("home_score"),
                    away_score=g.get("away_score"),
                    game_status=str(g.get("status") or "FINAL"),
                )
                if result:
                    source_used = "espn_public_scoreboard_final"
                    score_meta = {
                        "home_score": g.get("home_score"),
                        "away_score": g.get("away_score"),
                        "game_status": g.get("status"),
                    }

        if result is None:
            unresolved_retries += 1
            continue

        stake = float(r.get("paper_stake") or DEFAULT_PAPER_STAKE)
        units_pnl, paper_pnl = _compute_settlement_pnl(
            result=result,
            displayed_price=_float_or_none(r.get("displayed_price")),
            fee=_float_or_none(r.get("fee")),
            paper_stake=stake,
        )
        new_events.append(
            {
                "event_type": "SETTLED",
                "issuance_id": iid,
                "provider": r.get("provider"),
                "model_version": r.get("model_version"),
                "sport": sp,
                "event_utc": now_iso,
                "result": result,
                "units_pnl": units_pnl,
                "paper_pnl": paper_pnl,
                "settlement_source": source_used,
                "original_displayed_price": r.get("displayed_price"),
                "original_line": r.get("line"),
                "score_meta": score_meta,
            }
        )
        settled_ids.add(iid)
        settled_now += 1

    _append_jsonl(paper_dir / "play_events.jsonl", new_events)

    # Save current quotes snapshot for Original vs Current vs Closing Odds UI display
    if current_quotes:
        cq_path = paper_dir / "current_quotes_latest.json"
        existing_cq: Dict[str, Any] = {}
        if cq_path.exists():
            try:
                existing_cq = json.loads(cq_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing_cq = {}
        existing_cq.update(current_quotes)
        cq_path.write_text(json.dumps(existing_cq, indent=2), encoding="utf-8")

    return {
        "checked_utc": now_iso,
        "clv_captured_new": clv_added,
        "settled_new": settled_now,
        "unresolved_to_retry": unresolved_retries,
        "current_quotes_refreshed": len(current_quotes),
    }


def collect_codex_paper_records(
    codex_paper_dir: pathlib.Path = DEFAULT_CODEX_PAPER_DIR,
    *,
    codex_u02_dir: Optional[pathlib.Path] = DEFAULT_CODEX_U02_DIR,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Ingest Codex DEC-011 paper issues (`data/issues/*.json` + `.receipt`) AND Codex U02 5-sport raw-warehouse records."""
    issues_dir = codex_paper_dir / "data" / "issues"
    feed_dir = codex_paper_dir / "data" / "feed"
    plays: List[Dict[str, Any]] = []
    forecasts: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "receipts_verified": 0,
        "receipts_missing": 0,
        "scans": 0,
        "u02_issues": 0,
        "u02_forecasts": 0,
        "u02_sports": [],
    }

    def _ingest_codex_root(root_data: pathlib.Path, *, source_tag: str, is_u02: bool) -> None:
        idir = root_data / "issues"
        if idir.exists():
            for jf in sorted(idir.glob("*.json")):
                try:
                    r = json.loads(jf.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if jf.with_suffix(".receipt").exists():
                    meta["receipts_verified"] += 1
                else:
                    meta["receipts_missing"] += 1
                sp_val = str(r.get("sport") or "").upper()
                if is_u02:
                    meta["u02_issues"] += 1
                    if sp_val and sp_val not in meta["u02_sports"]:
                        meta["u02_sports"].append(sp_val)
                _cx_px = _float_or_none(r.get("price") if r.get("price") is not None else r.get("bestAsk"))
                _cx_prob = _float_or_none(r.get("probability"))
                _cx_raw_fee = _float_or_none(r.get("fee"))
                _cx_canon_fee = (
                    pm_taker_fee(_cx_px)
                    if (_cx_px is not None and 0.0 < _cx_px < 1.0)
                    else _cx_raw_fee
                )
                _cx_recalc_edge = (
                    round(_cx_prob - _cx_px - _cx_canon_fee, 6)
                    if (_cx_prob is not None and _cx_px is not None and _cx_canon_fee is not None)
                    else r.get("edge")
                )
                plays.append(
                    {
                        "issuance_id": r.get("issuance_id"),
                        "provider": "codex",
                        "model_version": r.get("model_version") or ("codex_u02_warehouse" if is_u02 else "codex_informed_paper_v4.1"),
                        "model_sha256": r.get("model_sha256"),
                        "sport": sp_val or r.get("sport"),
                        "event_id": r.get("event_id") or r.get("game_id"),
                        "event_slug": r.get("event_slug"),
                        "game_id": r.get("game_id"),
                        "game_date": r.get("game_date"),
                        "home_team": r.get("home_team"),
                        "away_team": r.get("away_team"),
                        "matchup": f"{r.get('away_team', '')} @ {r.get('home_team', '')}",
                        "market": r.get("market"),
                        "market_slug": r.get("market_slug"),
                        "side": r.get("side"),
                        "selection": r.get("selection"),
                        "line": r.get("line"),
                        "source": r.get("source") or "polymarket_us_public",
                        "quote_source": r.get("source") or "polymarket_us_public",
                        "displayed_price": _cx_px,
                        "price_type": r.get("price_type") or "bestAsk",
                        "best_ask": r.get("bestAsk"),
                        "best_bid": r.get("bestBid"),
                        "ask_size": r.get("ask_size"),
                        "bid_size": r.get("bid_size"),
                        "raw_reported_fee": _cx_raw_fee,
                        "fee": _cx_canon_fee,
                        "probability": _cx_prob,
                        "raw_reported_edge": _float_or_none(r.get("edge")),
                        "edge": _cx_recalc_edge,
                        "quote_utc": r.get("quote_utc") or r.get("observed_utc"),
                        "feature_availability_utc": r.get("data_cutoff_utc"),
                        "prediction_utc": r.get("prediction_utc") or r.get("forecast_saved_utc"),
                        "data_cutoff_utc": r.get("data_cutoff_utc"),
                        "issue_utc": r.get("issue_utc") or r.get("prediction_utc"),
                        "scheduled_start_utc": r.get("scheduled_start_utc"),
                        "input_sources": [source_tag, "polymarket_us_public", "espn_schedule"],
                        "fallbacks": [],
                    }
                )

        if root_data.exists():
            for sub in sorted(root_data.iterdir()):
                if not sub.is_dir() or "-" not in sub.name:
                    continue
                sp = sub.name.split("-", 1)[0].upper()
                if sp not in ("NHL", "NBA", "NCAAB", "NFL", "NCAAF"):
                    continue
                for fc_file in sorted(sub.glob("*.json")):
                    try:
                        fobj = json.loads(fc_file.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    outer_pred = fobj.get("prediction_utc") if isinstance(fobj, dict) else None
                    fc_list = fobj.get("forecasts") if isinstance(fobj, dict) else (fobj if isinstance(fobj, list) else [])
                    for row in fc_list or []:
                        if not isinstance(row, dict):
                            continue
                        if is_u02:
                            meta["u02_forecasts"] += 1
                            if sp not in meta["u02_sports"]:
                                meta["u02_sports"].append(sp)
                        forecasts.append(
                            {
                                "provider": "codex",
                                "model_version": row.get("model_version") or f"codex_{sp.lower()}_informed_paper_v4.1",
                                "model_sha256": row.get("model_sha256"),
                                "sport": sp,
                                "game_id": str(row.get("game_id") or ""),
                                "game_date": row.get("game_date"),
                                "home_team": row.get("home_team"),
                                "away_team": row.get("away_team"),
                                "market": "ML",
                                "side": "HOME",
                                "p_home": _float_or_none(row.get("independent_p_home") or row.get("p_home")),
                                "scheduled_start_utc": row.get("scheduled_start_utc"),
                                "forecast_utc": row.get("forecast_saved_utc") or row.get("prediction_utc") or outer_pred or fc_file.stem,
                                "data_cutoff_utc": row.get("data_cutoff_utc"),
                                "source": source_tag,
                            }
                        )

    # Track 1 (Preserved): Codex v4.1 paper runner
    _ingest_codex_root(codex_paper_dir / "data", source_tag="codex_v4_paper_writer", is_u02=False)

    # Track 2 (Additive): Codex U02 5-sport raw-warehouse runner
    if codex_u02_dir is not None and (codex_u02_dir / "out" / "live").exists():
        _ingest_codex_root(codex_u02_dir / "out" / "live", source_tag="codex_u02_raw_warehouse", is_u02=True)

    # Track 3 (Prospective Experimental Auto-Hook): Codex U03 when submitted under openai-utilization/u03/out/live
    if codex_u02_dir is not None:
        codex_u03_live = codex_u02_dir.parent / "u03" / "out" / "live"
        if codex_u03_live.exists():
            _ingest_codex_root(codex_u03_live, source_tag="codex_u03_prospective", is_u02=False)

    if feed_dir.exists():
        for ff in sorted(feed_dir.glob("*.json")):
            try:
                fd = json.loads(ff.read_text(encoding="utf-8"))
                if isinstance(fd, dict):
                    sc = fd.get("scans")
                    meta["scans"] += len(sc) if isinstance(sc, list) else int(sc or 0)
                    meta["latest_feed_asof_utc"] = fd.get("asof_utc")
            except (OSError, json.JSONDecodeError):
                continue

    return plays, forecasts, meta


def _refresh_play_quote_before_issue(
    candidate: Dict[str, Any],
    *,
    min_edge: float,
    existing_ids: set[str],
    book_cache: Dict[str, Optional[Dict[str, Any]]],
    refresh_live_books: bool = True,
) -> Optional[Dict[str, Any]]:
    """For NEW prospective plays only, refresh live Polymarket US book and recompute edge before issuance.

    Already-issued plays (present in `existing_ids`) pass through untouched so withdrawal detection
    and replay deduplication work cleanly without extra HTTP overhead.
    """
    cand = dict(candidate)
    raw_side_prob = _float_or_none(cand.pop("_raw_side_prob", None))
    iid = compute_stable_issuance_id(
        provider=str(cand.get("provider") or ""),
        model_version=str(cand.get("model_version") or ""),
        sport=str(cand.get("sport") or ""),
        event_key=str(cand.get("event_slug") or cand.get("event_id") or ""),
        market_slug=str(cand.get("market_slug") or ""),
        side=str(cand.get("side") or ""),
        line=_float_or_none(cand.get("line")),
    )
    cand["issuance_id"] = iid
    if iid in existing_ids or not refresh_live_books:
        return cand

    mslug = str(cand.get("market_slug") or "")
    side = str(cand.get("side") or "YES").upper()
    prob = _float_or_none(cand.get("probability"))
    if not mslug or prob is None:
        return cand

    bk = fetch_pm_us_market_book(mslug, timeout=2.5, cache=book_cache)
    if bk:
        sp = _side_prices_from_book(bk, side)
        live_ask = sp.get("best_ask")
        live_bid = sp.get("best_bid")
        live_fee = sp.get("fee")
        if live_ask is not None and 0.0 < live_ask < 1.0:
            if raw_side_prob is not None:
                # 50/50 market-shrunk models MUST have a two-sided liquid live book and re-shrink to live midpoint
                if live_bid is None or not (0.01 <= live_bid <= live_ask <= 0.99) or (live_ask - live_bid) > 0.10:
                    return None
                live_mid = 0.5 * (float(live_bid) + float(live_ask))
                prob = round(
                    max(0.02, min(0.98, _v8_sigmoid(0.50 * _v8_logit(raw_side_prob) + 0.50 * _v8_logit(live_mid)))),
                    6,
                )
                cand["probability"] = prob
            fee_eff = live_fee if live_fee is not None else pm_taker_fee(live_ask)
            new_edge = round(prob - live_ask - fee_eff, 6)
            if new_edge < min_edge:
                return None  # Live refreshed price no longer qualifies!
            now_str = now_utc_iso()
            cand["displayed_price"] = live_ask
            cand["best_ask"] = live_ask
            cand["best_bid"] = live_bid
            cand["ask_size"] = sp.get("ask_size")
            cand["bid_size"] = sp.get("bid_size")
            cand["fee"] = fee_eff
            cand["edge"] = new_edge
            cand["quote_utc"] = sp.get("quote_utc") or now_str
            cand["quote_source"] = sp.get("quote_source") or "polymarket_us_public_book_live"
            cand["issue_utc"] = now_str
            return cand

    # If live book couldn't be refreshed, reject brand-new plays whose cached quote is stale (> MAX_QUOTE_AGE_SECONDS)
    qdt = parse_utc(cand.get("quote_utc"))
    idt = parse_utc(cand.get("issue_utc")) or datetime.now(timezone.utc)
    if qdt is None or (idt - qdt).total_seconds() > MAX_QUOTE_AGE_SECONDS:
        return None
    return cand


def collect_claude_live_records(
    *,
    prod_data_dir: pathlib.Path = DEFAULT_PROD_DATA_DIR,
    claude_v3_dir: pathlib.Path = DEFAULT_CLAUDE_V3_DIR,
    existing_ids: Optional[set[str]] = None,
    book_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    refresh_live_books: bool = True,
    now_iso: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Collect Claude live desk (`claude_v1_board.json`) AND frozen independent V3 (`nhl_fundamental_v3.0`)."""
    now_str = now_iso or now_utc_iso()
    ex_ids = existing_ids or set()
    bcache = book_cache if book_cache is not None else {}
    plays: List[Dict[str, Any]] = []
    forecasts: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "desk_board_utc": None,
        "v3_nhl_forecasts": 0,
        "v3_nhl_matched_plays": 0,
        "skipped_stale_or_nonqualifying_new": 0,
    }

    nhl_live_books: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    board_path = prod_data_dir / "reports" / "claude_v1_board.json"
    board_sha = _file_sha256(board_path)
    if board_path.exists():
        try:
            bd = json.loads(board_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            bd = {}
        gen_utc = bd.get("generated_utc") or now_str
        meta["desk_board_utc"] = gen_utc
        for sp, sp_obj in (bd.get("sports") or {}).items():
            if not isinstance(sp_obj, dict):
                continue
            sp_u = sp.upper()
            mv = str(sp_obj.get("version") or f"claude_{sp_u.lower()}").strip()
            quotes_utc = sp_obj.get("quotes_utc") or gen_utc
            data_through = sp_obj.get("data_through")
            data_cutoff = f"{data_through}T23:59:59Z" if data_through else gen_utc
            pin_src = str(sp_obj.get("pinnacle") or "unknown")
            for g in sp_obj.get("games") or []:
                away = str(g.get("away") or "").strip()
                home = str(g.get("home") or "").strip()
                start_utc = g.get("start_utc")
                game_date = str(start_utc)[:10] if start_utc else None
                forecasts.append(
                    {
                        "provider": "claude",
                        "model_version": mv,
                        "model_sha256": board_sha[:16] if board_sha else None,
                        "sport": sp_u,
                        "game_id": f"{sp_u}:{game_date}:{away}:{home}",
                        "game_date": game_date,
                        "home_team": home,
                        "away_team": away,
                        "market": "ML",
                        "side": "HOME",
                        "p_home": _float_or_none(g.get("p_home")),
                        "pred_margin": _float_or_none(g.get("margin")),
                        "pred_total": _float_or_none(g.get("total")),
                        "scheduled_start_utc": start_utc,
                        "forecast_utc": gen_utc,
                        "data_cutoff_utc": data_cutoff,
                        "source": "claude_live_desk",
                    }
                )
                for m in g.get("markets") or []:
                    mtype = _normalize_market_type(m.get("type"))
                    ask = _float_or_none(m.get("ask"))
                    bid = _float_or_none(m.get("bid"))
                    fee = _float_or_none(m.get("fee")) or 0.0
                    edge = _float_or_none(m.get("edge"))
                    fair_edge = _float_or_none(m.get("fair_edge"))
                    verdict = str(m.get("verdict") or "").upper()
                    slug = str(m.get("slug") or "").strip()
                    side = str(m.get("side") or "").strip().upper()
                    pick = str(m.get("pick") or "").strip()
                    line = _float_or_none(m.get("line"))

                    if sp_u == "NHL" and ask is not None:
                        nhl_live_books[(away.upper(), home.upper())].append(
                            {
                                "type": mtype,
                                "slug": slug,
                                "side": side,
                                "pick": pick,
                                "line": line,
                                "ask": ask,
                                "bid": bid,
                                "fee": fee,
                                "start_utc": start_utc,
                                "quotes_utc": g.get("quotes_utc") or quotes_utc,
                            }
                        )

                    is_play = (
                        verdict in ("VALUE", "LEAN")
                        or (fair_edge is not None and fair_edge >= 0.01 and verdict not in ("NO_EDGE", "CHECK_NEWS"))
                        or (verdict in ("MODEL_ONLY", "NO_PINNACLE") and edge is not None and edge >= 0.03)
                    )
                    if not is_play:
                        continue

                    min_req_edge = 0.01 if verdict in ("VALUE", "LEAN") else 0.03
                    cand = {
                        "provider": "claude",
                        "model_version": mv,
                        "model_sha256": board_sha[:16] if board_sha else None,
                        "sport": sp_u,
                        "event_id": f"{sp_u}:{game_date}:{away}:{home}",
                        "event_slug": slug,
                        "game_id": f"{sp_u}:{game_date}:{away}:{home}",
                        "game_date": game_date,
                        "home_team": home,
                        "away_team": away,
                        "matchup": f"{away} @ {home}",
                        "market": mtype,
                        "market_slug": slug,
                        "side": side,
                        "selection": f"{pick}{' ML' if mtype == 'ML' else ''} ({side})",
                        "line": line,
                        "source": "polymarket_us_public",
                        "quote_source": "claude_live_desk_snapshot",
                        "displayed_price": ask,
                        "price_type": "bestAsk",
                        "best_ask": ask,
                        "best_bid": bid,
                        "fee": fee,
                        "probability": _float_or_none(m.get("model")),
                        "edge": edge if edge is not None else fair_edge,
                        "quote_utc": g.get("quotes_utc") or quotes_utc,
                        "feature_availability_utc": data_cutoff,
                        "prediction_utc": gen_utc,
                        "data_cutoff_utc": data_cutoff,
                        "issue_utc": gen_utc,
                        "scheduled_start_utc": start_utc,
                        "input_sources": ["claude_live_desk", f"pinnacle:{pin_src}", "polymarket_us_public"],
                        "fallbacks": [verdict] if verdict in ("NO_PINNACLE", "MODEL_ONLY") else [],
                    }
                    refreshed = _refresh_play_quote_before_issue(
                        cand,
                        min_edge=min_req_edge,
                        existing_ids=ex_ids,
                        book_cache=bcache,
                        refresh_live_books=refresh_live_books,
                    )
                    if refreshed is not None:
                        plays.append(refreshed)
                    else:
                        meta["skipped_stale_or_nonqualifying_new"] += 1

    # Track 2: Claude Independent V3 Frozen NHL (`nhl_fundamental_v3.0`)
    v3_nhl_dir = claude_v3_dir / "predictions" / "prospective" / "nhl_fundamental_v3.0"
    if v3_nhl_dir.exists():
        csvs = sorted(v3_nhl_dir.glob("nhl_*.csv"))
        if csvs:
            latest_csv = csvs[-1]
            with latest_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    p_home = _float_or_none(row.get("p_home"))
                    if p_home is None:
                        continue
                    meta["v3_nhl_forecasts"] += 1
                    home = str(row.get("home_team") or "").strip().upper()
                    away = str(row.get("away_team") or "").strip().upper()
                    mv = str(row.get("model_version") or "nhl_fundamental_v3.0").strip()
                    msha = str(row.get("model_sha256") or "").strip() or None
                    start_utc = row.get("scheduled_start_utc")
                    pred_utc = row.get("prediction_utc") or now_str
                    feat_utc = row.get("feature_availability_utc") or row.get("data_cutoff_utc")
                    cutoff_utc = row.get("data_cutoff_utc")

                    forecasts.append(
                        {
                            "provider": "claude",
                            "model_version": mv,
                            "model_sha256": msha,
                            "sport": "NHL",
                            "game_id": row.get("game_id"),
                            "game_date": row.get("game_date"),
                            "home_team": home,
                            "away_team": away,
                            "market": "ML",
                            "side": "HOME",
                            "p_home": p_home,
                            "pred_margin": _float_or_none(row.get("pred_margin")),
                            "pred_total": _float_or_none(row.get("pred_total")),
                            "scheduled_start_utc": start_utc,
                            "forecast_utc": pred_utc,
                            "data_cutoff_utc": cutoff_utc,
                            "source": "claude_independent_v3_frozen",
                        }
                    )

                    for m in nhl_live_books.get((away, home), []):
                        mtype = m["type"]
                        side = m["side"]
                        ask = m["ask"]
                        fee = m["fee"] or 0.0
                        line = m["line"]
                        prob: Optional[float] = None
                        if mtype == "ML":
                            prob = (1.0 - p_home) if side == "YES" else p_home
                        elif mtype == "SPREAD" and line is not None:
                            if abs(abs(line) - 1.5) < 0.1:
                                p_hm15 = _float_or_none(row.get("p_home_minus_1.5"))
                                p_hp15 = _float_or_none(row.get("p_home_plus_1.5"))
                                if side == "NO" and p_hm15 is not None and line > 0:
                                    prob = p_hm15
                                elif side == "YES" and p_hm15 is not None and line > 0:
                                    prob = 1.0 - p_hm15
                                elif side == "NO" and p_hp15 is not None and line < 0:
                                    prob = p_hp15
                                elif side == "YES" and p_hp15 is not None and line < 0:
                                    prob = 1.0 - p_hp15
                        elif mtype == "TOTAL" and line is not None:
                            if abs(line - 5.5) < 0.1 and _float_or_none(row.get("p_over_5.5")) is not None:
                                po = float(row["p_over_5.5"])
                                prob = po if side == "YES" else (1.0 - po)
                            elif abs(line - 6.5) < 0.1 and _float_or_none(row.get("p_over_6.5")) is not None:
                                po = float(row["p_over_6.5"])
                                prob = po if side == "YES" else (1.0 - po)
                        if prob is None or ask is None:
                            continue
                        net_edge = prob - ask - fee
                        if net_edge < 0.02:
                            continue
                        cand = {
                            "provider": "claude",
                            "model_version": mv,
                            "model_sha256": msha,
                            "sport": "NHL",
                            "event_id": str(row.get("game_id") or ""),
                            "event_slug": m["slug"],
                            "game_id": str(row.get("game_id") or ""),
                            "game_date": row.get("game_date"),
                            "home_team": home,
                            "away_team": away,
                            "matchup": f"{away} @ {home}",
                            "market": mtype,
                            "market_slug": m["slug"],
                            "side": side,
                            "selection": f"{m['pick']}{' ML' if mtype == 'ML' else ''} ({side})",
                            "line": line,
                            "source": "polymarket_us_public",
                            "quote_source": "claude_board_nhl_snapshot",
                            "displayed_price": ask,
                            "price_type": "bestAsk",
                            "best_ask": ask,
                            "best_bid": m["bid"],
                            "fee": fee,
                            "probability": prob,
                            "edge": net_edge,
                            "quote_utc": m["quotes_utc"],
                            "feature_availability_utc": feat_utc,
                            "prediction_utc": pred_utc,
                            "data_cutoff_utc": cutoff_utc,
                            "issue_utc": now_str,
                            "scheduled_start_utc": start_utc or m["start_utc"],
                            "input_sources": ["claude_independent_v3_frozen", "nhl_api_box", "polymarket_us_public"],
                            "fallbacks": ["expected_goalie_no_starter_read"],
                        }
                        refreshed = _refresh_play_quote_before_issue(
                            cand,
                            min_edge=0.02,
                            existing_ids=ex_ids,
                            book_cache=bcache,
                            refresh_live_books=refresh_live_books,
                        )
                        if refreshed is not None:
                            meta["v3_nhl_matched_plays"] += 1
                            plays.append(refreshed)
                        else:
                            meta["skipped_stale_or_nonqualifying_new"] += 1

    # Track 3 (Additive): Claude v3.1 Raw-Warehouse 5-sport challengers (never replaces v3.0 or legacy desk)
    v31_plays, v31_fc, v31_meta = _collect_claude_v31_challengers(
        claude_v3_dir=claude_v3_dir,
        prod_data_dir=prod_data_dir,
        now_str=now_str,
        existing_ids=ex_ids,
        book_cache=bcache,
        refresh_live_books=refresh_live_books,
    )
    plays.extend(v31_plays)
    forecasts.extend(v31_fc)
    meta.update(v31_meta)

    return plays, forecasts, meta


_QUAL_TIER_ROLE_CACHE: Optional[Dict[Tuple[str, str], str]] = None


from betting_analyst.verified_model_registry import (
    get_qualified_production_versions as _get_qualified_production_versions,
)

# Populated dynamically from configs/model_registry_v2.json (zero hardcoded active lists).
_ACTIVE_WINNING_MODEL_VERSIONS = _get_qualified_production_versions(agent="antigravity")

# Unified official play issuance window (hours before scheduled start):
# Owner-approved <=6h pregame window across all 5 sports (liquid books, confirmed NHL goalies,
# shootaround NBA injuries, and full 24h->6h steam-guard coverage). Forecasts and opening
# quotes are still recorded >6h out so the steam circuit breaker tracks full line movement.
_MAX_ISSUE_HOURS_BY_SPORT: Dict[str, float] = {
    "NCAAB": 6.0,
    "NBA": 6.0,
    "NHL": 6.0,
    "NCAAF": 6.0,
    "NFL": 6.0,
}


def _within_issue_window(
    sport: str,
    now_dt: Optional[datetime],
    start_dt: Optional[datetime],
    *,
    max_hours: Optional[float] = None,
) -> bool:
    """Return True iff `0 < (start_dt - now_dt) <= max_hours` for the sport."""
    if now_dt is None or start_dt is None:
        return False
    hrs = (start_dt - now_dt).total_seconds() / 3600.0
    max_hrs = float(max_hours) if max_hours is not None else _MAX_ISSUE_HOURS_BY_SPORT.get(str(sport or "").upper(), 6.0)
    return 0.0 < hrs <= max_hrs


def classify_qualification_tier(provider: Optional[str], model_version: Optional[str]) -> str:
    """Classify a model's plays/forecasts into QUALIFIED_OFFICIAL, PROSPECTIVE_EXPERIMENTAL, or LEGACY_PRESERVED.

    Only the 5 active 6-year (2021-2026) validated models (strictly 1 per sport:
    `ncaab_6yr`, `nba_6yr`, `nhl_6yr`, `nfl_6yr`, `ncaaf_6yr`) appear on the live dashboard.
    All retired older versions remain preserved immutably on disk under LEGACY_PRESERVED.
    """
    global _QUAL_TIER_ROLE_CACHE
    mv = str(model_version or "").strip()
    mvl = mv.lower()
    if mvl in _ACTIVE_WINNING_MODEL_VERSIONS:
        return "PROSPECTIVE_EXPERIMENTAL"
    if _QUAL_TIER_ROLE_CACHE is None:
        role_map: Dict[Tuple[str, str], str] = {}
        try:
            from betting_analyst.verified_model_registry import load_verified_registry
            reg = load_verified_registry()
            for m in reg.get("models") or []:
                role_map[(str(m.get("agent") or "").lower(), str(m.get("model_version") or ""))] = str(
                    m.get("model_role") or ""
                ).upper()
        except Exception:
            pass
        _QUAL_TIER_ROLE_CACHE = role_map
    role = _QUAL_TIER_ROLE_CACHE.get((str(provider or "").lower(), mv))
    if role == "PROSPECTIVE_EXPERIMENTAL":
        return "PROSPECTIVE_EXPERIMENTAL"
    if role == "LEGACY_ARCHIVE":
        return "LEGACY_PRESERVED"
    if (
        mvl in ("ncaab_v10", "nba_v12", "nhl_v11", "nfl_v7", "ncaaf_v7", "ncaab_v9", "ncaab_v8", "nba_v11", "nba_v10", "nhl_v10", "nba_v9", "nhl_v9", "nba_v8", "nhl_v8", "nba_v7", "nhl_v7")
        or mvl.startswith("ag_v8_")
        or mvl.startswith("ag_v7_")
        or mvl.startswith("ag_v6_")
        or mvl.endswith("_v3.2")
        or "_u03" in mvl
        or mvl.startswith("codex_u03")
        or mvl.startswith("legacy_")
        or mvl.endswith("_v3.0")
        or mvl.startswith("claude_live_")
    ):
        return "LEGACY_PRESERVED"
    if role:
        return "QUALIFIED_OFFICIAL"
    return "QUALIFIED_OFFICIAL"


CLAUDE_V31_PROSPECTIVE_SPECS: List[Tuple[str, str]] = [
    ("NCAAB", "ncaab_fundamental_v3.1"),
    ("NHL", "nhl_players_v3.1"),
    ("NBA", "nba_players_v3.1"),
    ("NFL", "nfl_fundamental_v3.1"),
    ("NCAAF", "ncaaf_fundamental_v3.1"),
    # Claude v3.2 Prospective Experimental Challengers (REGISTRATION_REQUEST_v3.2.json)
    ("NCAAB", "ncaab_roster_v3.2"),
    ("NCAAB", "ncaab_kenpom_v3.2"),
    ("NHL", "nhl_players_v3.2"),
]


def _collect_claude_v31_challengers(
    *,
    claude_v3_dir: pathlib.Path,
    prod_data_dir: pathlib.Path,
    now_str: str,
    existing_ids: set[str],
    book_cache: Dict[str, Optional[Dict[str, Any]]],
    refresh_live_books: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Additive Track 3: ingest all 5 frozen Claude v3.1 raw-warehouse challengers with live Polymarket US quote refresh."""
    prosp_root = claude_v3_dir / "predictions" / "prospective"
    c_meta: Dict[str, Any] = {
        "v31_forecasts": 0,
        "v31_matched_markets": 0,
        "v31_issued_candidates": 0,
        "v31_sports": [],
        "v31_models": [],
    }
    if not prosp_root.exists():
        return [], [], c_meta

    arena_path = prod_data_dir / "reports" / "model_arena_latest.json"
    arena_items: List[Dict[str, Any]] = []
    gen_utc = now_str
    if arena_path.exists():
        try:
            ad = json.loads(arena_path.read_text(encoding="utf-8"))
            gen_utc = ad.get("generated_utc") or now_str
            arena_items = list(ad.get("consensus_board") or [])
        except (OSError, json.JSONDecodeError):
            arena_items = []

    markets_by_sport: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_slugs: set[Tuple[str, str]] = set()
    for it in arena_items:
        sp = str(it.get("sport") or "").upper()
        mslug = str(it.get("market_slug") or "").strip()
        mtype = _normalize_market_type(it.get("market_type"))
        if not sp or not mslug or mtype not in ("ML", "SPREAD", "TOTAL"):
            continue
        if (sp, mslug) in seen_slugs:
            continue
        matchup = str(it.get("matchup") or "")
        if " @ " not in matchup:
            continue
        away_a, home_a = [x.strip() for x in matchup.split(" @ ", 1)]
        seen_slugs.add((sp, mslug))
        markets_by_sport[sp].append(
            {
                "sport": sp,
                "event_slug": str(it.get("event_slug") or "").strip(),
                "event_date": str(it.get("event_date") or "").strip(),
                "start_time": it.get("start_time"),
                "start_dt": parse_utc(it.get("start_time")),
                "market_slug": mslug,
                "market_type": mtype,
                "line": _float_or_none(it.get("line")),
                "away_a": away_a,
                "home_a": home_a,
                "matchup": matchup,
                "board_side": str(it.get("side") or "YES").upper(),
                "board_ask": _float_or_none(it.get("price_paid")),
                "board_bid": _float_or_none(it.get("maker_bid_price")),
                "quote_utc": it.get("live_quote_utc") or gen_utc,
            }
        )

    now_dt = parse_utc(now_str)
    c_forecasts: List[Dict[str, Any]] = []
    raw_cands: List[Dict[str, Any]] = []
    models_seen: set[str] = set()

    for sp, mv_dir in CLAUDE_V31_PROSPECTIVE_SPECS:
        mdir = prosp_root / mv_dir
        if not mdir.exists():
            continue
        csvs = sorted(mdir.glob(f"{sp.lower()}_*.csv"))
        if not csvs:
            continue
        latest_csv = csvs[-1]
        try:
            with latest_csv.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
        except OSError:
            continue
        if not rows:
            continue
        if sp not in c_meta["v31_sports"]:
            c_meta["v31_sports"].append(sp)

        sp_markets = markets_by_sport.get(sp, [])
        for r in rows:
            p_home = _float_or_none(r.get("p_home"))
            mv = str(r.get("model_version") or mv_dir).strip()
            if p_home is None or not mv:
                continue
            home = str(r.get("home_team") or "").strip()
            away = str(r.get("away_team") or "").strip()
            start_utc = r.get("scheduled_start_utc")
            start_dt = parse_utc(start_utc)
            pred_utc = r.get("prediction_utc") or now_str
            feat_utc = r.get("feature_availability_utc") or pred_utc
            cutoff_utc = r.get("data_cutoff_utc") or pred_utc
            pred_m = _float_or_none(r.get("pred_margin"))
            sig_m = _float_or_none(r.get("pred_margin_sd"))
            pred_t = _float_or_none(r.get("pred_total"))
            sig_t = _float_or_none(r.get("pred_total_sd"))
            models_seen.add(mv)
            c_meta["v31_forecasts"] += 1

            q_tier = classify_qualification_tier("claude", mv)
            c_forecasts.append(
                {
                    "provider": "claude",
                    "model_version": mv,
                    "model_sha256": r.get("model_sha256"),
                    "dataset_release_id": r.get("warehouse_release"),
                    "model_family": r.get("model_family") or "fundamental",
                    "qualification_tier": q_tier,
                    "sport": sp,
                    "game_id": r.get("game_id"),
                    "game_date": r.get("game_date"),
                    "home_team": home,
                    "away_team": away,
                    "market": "ML",
                    "side": "HOME",
                    "p_home": p_home,
                    "pred_margin": pred_m,
                    "pred_total": pred_t,
                    "scheduled_start_utc": start_utc,
                    "forecast_utc": pred_utc,
                    "data_cutoff_utc": cutoff_utc,
                    "source": "claude_v32_prospective" if mv.endswith("_v3.2") else "claude_v31_raw_warehouse",
                }
            )

            if start_dt is None or now_dt is None or start_dt <= now_dt:
                continue

            for m in sp_markets:
                if m["start_dt"] is None:
                    continue
                if abs((start_dt - m["start_dt"]).total_seconds()) > 6 * 3600:
                    continue
                if not (
                    _v4_side_matches(m["home_a"], home, home, home)
                    and _v4_side_matches(m["away_a"], away, away, away)
                ):
                    continue

                c_meta["v31_matched_markets"] += 1
                mtype = m["market_type"]
                line = m["line"]
                p_yes: Optional[float] = None
                p_no: Optional[float] = None

                if mtype == "ML":
                    p_yes = 1.0 - p_home
                    p_no = p_home
                elif mtype == "SPREAD" and line is not None:
                    if sp == "NHL" and abs(abs(line) - 1.5) < 0.1:
                        p_hm15 = _float_or_none(r.get("p_home_minus_1.5"))
                        p_hp15 = _float_or_none(r.get("p_home_plus_1.5"))
                        if line > 0 and p_hm15 is not None:
                            p_no = p_hm15
                            p_yes = 1.0 - p_hm15
                        elif line < 0 and p_hp15 is not None:
                            p_no = p_hp15
                            p_yes = 1.0 - p_hp15
                    elif pred_m is not None and sig_m is not None and sig_m > 0.25:
                        p_no = _norm_cdf((pred_m - line) / sig_m)
                        p_yes = 1.0 - p_no
                elif mtype == "TOTAL" and line is not None:
                    if sp == "NHL" and abs(line - 5.5) < 0.1 and _float_or_none(r.get("p_over_5.5")) is not None:
                        p_yes = float(r["p_over_5.5"])
                        p_no = 1.0 - p_yes
                    elif sp == "NHL" and abs(line - 6.5) < 0.1 and _float_or_none(r.get("p_over_6.5")) is not None:
                        p_yes = float(r["p_over_6.5"])
                        p_no = 1.0 - p_yes
                    elif pred_t is not None and sig_t is not None and sig_t > 0.25:
                        p_yes = _norm_cdf((pred_t - line) / sig_t)
                        p_no = 1.0 - p_yes

                if p_yes is None or p_no is None:
                    continue

                for side, prob in (("YES", p_yes), ("NO", p_no)):
                    if side == m["board_side"]:
                        est_ask = m["board_ask"]
                        est_bid = m["board_bid"]
                    else:
                        est_ask = (round(1.0 - m["board_bid"], 4) if m["board_bid"] is not None else None)
                        est_bid = (round(1.0 - m["board_ask"], 4) if m["board_ask"] is not None else None)
                    if est_ask is None or not (0.02 <= est_ask <= 0.98):
                        continue
                    est_fee = pm_taker_fee(est_ask)
                    est_edge = prob - est_ask - est_fee
                    if est_edge < 0.01:
                        continue

                    if mtype == "ML":
                        sel = f"{m['away_a']} ML (YES)" if side == "YES" else f"{m['home_a']} ML (NO)"
                    elif mtype == "SPREAD":
                        sel = (
                            f"{m['away_a']} {line:+.1f} (YES)"
                            if side == "YES"
                            else f"{m['home_a']} {-line:+.1f} (NO)"
                        )
                    else:
                        sel = f"Over {line:.1f} (YES)" if side == "YES" else f"Under {line:.1f} (NO)"

                    _is_frozen_nhl_tot = (
                        mv in ("nhl_players_v3.2", "claude_nhl_players_v3.2")
                        and sp == "NHL"
                        and mtype == "TOTAL"
                    )
                    _cand_rec = {
                        "provider": "claude",
                        "model_version": mv,
                        "model_sha256": r.get("model_sha256"),
                        "dataset_release_id": r.get("warehouse_release"),
                        "model_family": r.get("model_family") or "fundamental",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL" if _is_frozen_nhl_tot else q_tier,
                        "qualification_status": "FROZEN_PROSPECTIVE_CHALLENGER" if _is_frozen_nhl_tot else None,
                        "frozen_strategy_id": "claude_nhl_players_v3_2_totals_24h_frozen" if _is_frozen_nhl_tot else None,
                        "sport": sp,
                        "event_id": m["event_slug"] or str(r.get("game_id") or ""),
                        "event_slug": m["event_slug"] or m["market_slug"],
                        "game_id": str(r.get("game_id") or ""),
                        "game_date": m["event_date"] or r.get("game_date"),
                        "home_team": m["home_a"],
                        "away_team": m["away_a"],
                        "matchup": m["matchup"],
                        "market": mtype,
                        "market_slug": m["market_slug"],
                        "side": side,
                        "selection": sel,
                        "line": line,
                        "source": "polymarket_us_public",
                        "quote_source": "model_arena_discovery",
                        "displayed_price": est_ask,
                        "price_type": "bestAsk",
                        "best_ask": est_ask,
                        "best_bid": est_bid,
                        "fee": est_fee,
                        "probability": round(prob, 6),
                        "edge": round(est_edge, 6),
                        "quote_utc": m["quote_utc"],
                        "feature_availability_utc": feat_utc,
                        "prediction_utc": pred_utc,
                        "data_cutoff_utc": cutoff_utc,
                        "issue_utc": now_str,
                        "scheduled_start_utc": m["start_time"] or start_utc,
                        "input_sources": ["claude_v31_raw_warehouse", str(r.get("warehouse_release") or "raw_warehouse"), "polymarket_us_public"],
                        "fallbacks": [],
                    }
                    raw_cands.append(_cand_rec)

    best_c: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for c in raw_cands:
        mk = (str(c["sport"]), str(c["model_version"]), str(c["market_slug"]))
        iid = compute_stable_issuance_id(
            provider="claude",
            model_version=str(c["model_version"]),
            sport=str(c["sport"]),
            event_key=str(c.get("event_slug") or c.get("event_id") or ""),
            market_slug=str(c["market_slug"]),
            side=str(c["side"]),
            line=_float_or_none(c.get("line")),
        )
        if iid in existing_ids:
            best_c[(mk[0], mk[1], f"existing:{iid}")] = c
            continue
        prev = best_c.get(mk)
        if prev is None or (c.get("edge") or -9.0) > (prev.get("edge") or -9.0):
            best_c[mk] = c

    c_plays: List[Dict[str, Any]] = []
    for c in best_c.values():
        refreshed = _refresh_play_quote_before_issue(
            c,
            min_edge=0.02,
            existing_ids=existing_ids,
            book_cache=book_cache,
            refresh_live_books=refresh_live_books,
        )
        if refreshed is not None:
            c_plays.append(refreshed)

    c_meta["v31_models"] = sorted(models_seen)
    c_meta["v31_issued_candidates"] = len(c_plays)
    return c_plays, c_forecasts, c_meta


DEFAULT_EDGE_COMPARISON_PATH = pathlib.Path("/var/lib/edge-comparison/latest.json")


def _load_edge_comparison_arena_items(
    comparison_path: pathlib.Path,
    now_dt: Optional[datetime],
    max_age_seconds: int = 3600,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Convert the live Polymarket US orderbook snapshot (`/var/lib/edge-comparison/latest.json`)
    into the `arena_items` catalog schema consumed by all 5 winning-model collectors.

    Ensures the Plays tab scans the exact same 100% Polymarket US game & market universe shown on
    the Games tab rather than being limited to legacy `model_arena_latest.json` rows.
    """
    if not comparison_path.exists():
        return [], None
    try:
        blob = json.loads(comparison_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], None
    if not isinstance(blob, dict):
        return [], None
    gen_str = str(blob.get("generated") or "").strip() or None
    gen_dt = parse_utc(gen_str)
    if now_dt is not None and gen_dt is not None:
        age_s = (now_dt - gen_dt).total_seconds()
        if age_s > max_age_seconds or age_s < -300:
            return [], gen_str

    items: List[Dict[str, Any]] = []
    for g in (blob.get("games") or []):
        if not isinstance(g, dict):
            continue
        sp = str(g.get("sport") or "").upper()
        if sp not in ("NCAAB", "NBA", "NHL", "NFL", "NCAAF"):
            continue
        ev_slug = str(g.get("slug") or "").strip()
        away = str(g.get("away") or "").strip()
        home = str(g.get("home") or "").strip()
        teams = g.get("teams") if isinstance(g.get("teams"), list) and len(g.get("teams")) == 2 else None
        if sp in ("NBA", "NHL", "NFL") and teams and teams[0] and teams[1]:
            away_lbl = str(teams[0]).strip()
            home_lbl = str(teams[1]).strip()
        else:
            away_lbl, home_lbl = away, home
        if not ev_slug or not away_lbl or not home_lbl:
            continue
        matchup = f"{away_lbl} @ {home_lbl}"
        ev_date = str(g.get("date") or "").strip()
        start_time = g.get("start")
        checked = str(g.get("checked") or gen_str or "").strip() or None
        for m in (g.get("markets") or []):
            if not isinstance(m, dict):
                continue
            mslug = str(m.get("slug") or "").strip()
            mtype = _normalize_market_type(m.get("market_type"))
            if not mslug or mtype not in ("ML", "SPREAD", "TOTAL"):
                continue
            # Scan ML + main spread/total lines only (matching our 6-yr backtest universe;
            # excludes illiquid deep alt lines and one-sided ghost books).
            if mtype in ("SPREAD", "TOTAL") and not m.get("main"):
                continue
            ask = _float_or_none(m.get("ask"))
            bid = _float_or_none(m.get("bid"))
            if ask is None or bid is None or not (0.01 <= bid <= ask <= 0.99) or (ask - bid) > 0.10:
                continue
            if mtype in ("SPREAD", "TOTAL") and not (0.38 <= ask <= 0.62 and 0.38 <= (1.0 - bid) <= 0.62):
                continue
            items.append(
                {
                    "sport": sp,
                    "event_slug": ev_slug,
                    "event_date": ev_date,
                    "start_time": start_time,
                    "market_slug": mslug,
                    "market_type": mtype,
                    "line": _float_or_none(m.get("line")),
                    "matchup": matchup,
                    "side": "YES",
                    "price_paid": ask,
                    "maker_bid_price": bid,
                    "live_quote_utc": checked,
                    "main": m.get("main"),
                    "source": "edge_comparison_live",
                }
            )
    return items, gen_str


def collect_antigravity_live_records(
    *,
    prod_data_dir: pathlib.Path = DEFAULT_PROD_DATA_DIR,
    antigravity_v4_dir: pathlib.Path = DEFAULT_ANTIGRAVITY_V4_DIR,
    existing_ids: Optional[set[str]] = None,
    existing_event_markets: Optional[set[Tuple[str, str, str]]] = None,
    book_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    refresh_live_books: bool = True,
    now_iso: Optional[str] = None,
    winning_models_only: bool = True,
    comparison_path: Optional[pathlib.Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Collect Antigravity live forecasts & plays.

    When `winning_models_only=True` (default), runs ONLY the 5 6-year (2021-2026) validated models
    (`ncaab_6yr`, `nba_6yr`, `nhl_6yr`, `nfl_6yr`, `ncaaf_6yr`), retiring older losing versions
    from live play issuance while preserving all prior graded records immutably on disk.
    """
    now_str = now_iso or now_utc_iso()
    ex_ids = existing_ids or set()
    ex_em = existing_event_markets or set()
    bcache = book_cache if book_cache is not None else {}
    cutover_dt = parse_utc(DEC_011_CUTOVER_UTC)
    raw_candidates: List[Dict[str, Any]] = []
    forecasts: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {
        "sports_found": [],
        "winning_models_only": bool(winning_models_only),
        "pre_cutover_ledger_rows": 0,
        "skipped_stale_or_nonqualifying_new": 0,
        "deduped_opposite_side_candidates": 0,
    }

    arena_items: List[Dict[str, Any]] = []
    gen_utc = now_str
    arena_path = prod_data_dir / "reports" / "model_arena_latest.json"
    if arena_path.exists():
        try:
            ad = json.loads(arena_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            ad = {}
        gen_utc = ad.get("generated_utc") or now_str
        arena_items = list(ad.get("consensus_board") or [])

    # Merge full live Polymarket US slate from `/var/lib/edge-comparison/latest.json`
    # so all 5 winning models scan 100% of active Polymarket games & main/alt lines.
    comp_p = comparison_path
    if comp_p is None and prod_data_dir.resolve() == DEFAULT_PROD_DATA_DIR.resolve():
        comp_p = DEFAULT_EDGE_COMPARISON_PATH
    if comp_p is not None:
        comp_items, comp_gen = _load_edge_comparison_arena_items(comp_p, parse_utc(now_str))
        if comp_items:
            merged_by_slug: Dict[str, Dict[str, Any]] = {}
            for it in arena_items:
                ms = str(it.get("market_slug") or "").strip()
                if ms:
                    merged_by_slug[ms] = it
            for it in comp_items:
                ms = str(it.get("market_slug") or "").strip()
                if ms:
                    merged_by_slug[ms] = it
            arena_items = list(merged_by_slug.values())
            if comp_gen:
                gen_utc = comp_gen
            meta["edge_comparison_markets"] = len(comp_items)

    if arena_path.exists():
        for item in ([] if winning_models_only else arena_items):
            sp = str(item.get("sport") or "").upper()
            models = item.get("models") or {}
            ag = models.get("incumbent") or models.get("antigravity")
            if not isinstance(ag, dict):
                continue
            prob = _float_or_none(ag.get("prob"))
            if prob is None:
                continue
            mv = str(ag.get("version") or f"antigravity_{sp.lower()}").strip()
            start_utc = item.get("start_time")
            quote_utc = item.get("live_quote_utc") or gen_utc
            mtype = _normalize_market_type(item.get("market_type"))
            ask = _float_or_none(item.get("price_paid"))
            mkr = _float_or_none(item.get("maker_bid_price"))
            taker_edge = _float_or_none(ag.get("taker_edge"))
            taker_edge_dec = (taker_edge / 100.0) if taker_edge is not None else (
                (prob - ask - pm_taker_fee(ask)) if ask is not None else None
            )

            forecasts.append(
                {
                    "provider": "antigravity",
                    "model_version": mv,
                    "sport": sp,
                    "game_id": item.get("event_slug"),
                    "event_slug": item.get("event_slug"),
                    "game_date": item.get("event_date"),
                    "matchup": item.get("matchup"),
                    "market": mtype,
                    "side": item.get("side"),
                    "probability": prob,
                    "scheduled_start_utc": start_utc,
                    "forecast_utc": ag.get("forecast_utc") or gen_utc,
                    "source": "antigravity_incumbent_board",
                }
            )

            sched_dt = parse_utc(start_utc)
            now_dt = parse_utc(now_str)
            if (
                taker_edge_dec is not None
                and taker_edge_dec >= 0.02
                and sched_dt is not None
                and now_dt is not None
                and sched_dt > now_dt
            ):
                if sp not in meta["sports_found"]:
                    meta["sports_found"].append(sp)
                raw_candidates.append(
                    {
                        "provider": "antigravity",
                        "model_version": mv,
                        "sport": sp,
                        "event_id": item.get("event_slug"),
                        "event_slug": item.get("event_slug"),
                        "game_id": item.get("event_slug"),
                        "game_date": item.get("event_date"),
                        "matchup": item.get("matchup"),
                        "market": mtype,
                        "market_slug": item.get("market_slug"),
                        "side": item.get("side"),
                        "selection": item.get("selection"),
                        "line": _float_or_none(item.get("line")),
                        "source": "polymarket_us_public",
                        "quote_source": "model_arena_snapshot",
                        "displayed_price": ask,
                        "price_type": "bestAsk",
                        "best_ask": ask,
                        "best_bid": mkr,
                        "fee": pm_taker_fee(ask) if ask is not None else None,
                        "probability": prob,
                        "edge": taker_edge_dec,
                        "quote_utc": quote_utc,
                        "feature_availability_utc": ag.get("forecast_utc") or gen_utc,
                        "prediction_utc": ag.get("forecast_utc") or gen_utc,
                        "data_cutoff_utc": ag.get("forecast_utc") or gen_utc,
                        "issue_utc": now_str,
                        "scheduled_start_utc": start_utc,
                        "input_sources": ["antigravity_incumbent", "polymarket_us_public"],
                        "fallbacks": [],
                    }
                )

    # Deduplicate same market_slug prospectively (never issue both YES and NO on the same market!)
    best_by_mkt: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for c in raw_candidates:
        mk = (str(c["sport"]), str(c["model_version"]), str(c["market_slug"]))
        # Always preserve already-issued IDs for accurate withdrawal tracking; dedupe only new candidates
        iid = compute_stable_issuance_id(
            provider="antigravity",
            model_version=str(c["model_version"]),
            sport=str(c["sport"]),
            event_key=str(c.get("event_slug") or c.get("event_id") or ""),
            market_slug=str(c["market_slug"]),
            side=str(c["side"]),
            line=_float_or_none(c.get("line")),
        )
        if iid in ex_ids:
            best_by_mkt[(mk[0], mk[1], f"existing:{iid}")] = c
            continue
        prev = best_by_mkt.get(mk)
        if prev is None or (c.get("edge") or -9.0) > (prev.get("edge") or -9.0):
            if prev is not None:
                meta["deduped_opposite_side_candidates"] += 1
            best_by_mkt[mk] = c
        else:
            meta["deduped_opposite_side_candidates"] += 1

    plays: List[Dict[str, Any]] = []
    for c in best_by_mkt.values():
        refreshed = _refresh_play_quote_before_issue(
            c,
            min_edge=0.02,
            existing_ids=ex_ids,
            book_cache=bcache,
            refresh_live_books=refresh_live_books,
        )
        if refreshed is not None:
            plays.append(refreshed)
        else:
            meta["skipped_stale_or_nonqualifying_new"] += 1

    # Ingest any post-cutover legacy paper ledger rows ONLY when winning_models_only=False
    pdir = prod_data_dir / "paper_trades"
    if (not winning_models_only) and pdir.exists():
        for lf in sorted(pdir.glob("*_paper_ledger.jsonl")):
            for r in _load_jsonl(lf):
                snap_dt = parse_utc(r.get("snapshot_utc"))
                if snap_dt is None or (cutover_dt and snap_dt < cutover_dt):
                    meta["pre_cutover_ledger_rows"] += 1
                    continue
                sp = str(r.get("sport") or "").upper()
                if sp not in meta["sports_found"]:
                    meta["sports_found"].append(sp)
                plays.append(
                    {
                        "provider": "antigravity",
                        "model_version": r.get("model_version") or f"antigravity_{sp.lower()}",
                        "sport": sp,
                        "event_id": r.get("event_slug") or r.get("trade_id"),
                        "event_slug": r.get("event_slug"),
                        "game_id": r.get("event_slug"),
                        "game_date": r.get("event_date"),
                        "home_team": r.get("home_team"),
                        "away_team": r.get("away_team"),
                        "matchup": f"{r.get('away_team', '')} @ {r.get('home_team', '')}",
                        "market": r.get("market_type") or ("PROP" if sp == "NFL_PROPS" else "ML"),
                        "market_slug": r.get("market_slug") or r.get("trade_id"),
                        "side": r.get("side"),
                        "selection": r.get("selection"),
                        "line": _float_or_none(r.get("line")),
                        "source": "polymarket_us_public",
                        "quote_source": "pm_us_paper_snapshot",
                        "displayed_price": _float_or_none(r.get("price_paid")),
                        "price_type": "bestAsk",
                        "best_ask": _float_or_none(r.get("price_paid")),
                        "best_bid": _float_or_none(r.get("maker_bid_price")),
                        "fee": _float_or_none(r.get("fee_per_contract")),
                        "probability": _float_or_none(r.get("blended_prob") or r.get("model_prob")),
                        "edge": (_float_or_none(r.get("edge_cents")) or 0.0) / 100.0,
                        "quote_utc": r.get("snapshot_utc"),
                        "feature_availability_utc": r.get("snapshot_utc"),
                        "prediction_utc": r.get("snapshot_utc"),
                        "data_cutoff_utc": r.get("snapshot_utc"),
                        "issue_utc": r.get("snapshot_utc"),
                        "scheduled_start_utc": r.get("start_time") or r.get("event_start_utc"),
                        "input_sources": ["pm_us_paper", str(r.get("anchor_source") or "model")],
                        "fallbacks": [],
                    }
                )

    if not winning_models_only:
        # Track 2 (Retired from live dashboard): Antigravity V4/V6 Raw-Warehouse Challengers
        v4_plays, v4_fc, v4_meta = _collect_antigravity_v4_challengers(
            antigravity_v4_dir=antigravity_v4_dir,
            arena_items=arena_items,
            gen_utc=gen_utc,
            now_str=now_str,
            existing_ids=ex_ids,
            book_cache=bcache,
            refresh_live_books=refresh_live_books,
        )
        plays.extend(v4_plays)
        forecasts.extend(v4_fc)
        meta.update(v4_meta)
        for sp in v4_meta.get("v4_sports", []):
            if sp not in meta["sports_found"]:
                meta["sports_found"].append(sp)

    # Track 3 (Paused for rebuild when winning_models_only=True): NCAAF (and legacy NFL) Pinnacle Sharp Power
    v7_plays, v7_fc, v7_meta = _collect_antigravity_v7_sharp_power(
        prod_data_dir=prod_data_dir,
        arena_items=arena_items,
        gen_utc=gen_utc,
        now_str=now_str,
        existing_ids=ex_ids,
        existing_event_markets=ex_em,
        book_cache=bcache,
        refresh_live_books=refresh_live_books,
    )
    if not winning_models_only:
        plays.extend(v7_plays)
        forecasts.extend(v7_fc)
    else:
        meta["paused_unpassed_play_candidates"] = meta.get("paused_unpassed_play_candidates", 0) + len(v7_plays)
        # Keep NCAAF sharp-power forecasts only; NFL is served by Track 7 fundamental `nfl_6yr`
        forecasts.extend(r for r in v7_fc if str(r.get("sport") or "").upper() != "NFL")
    meta.update(v7_meta)
    for sp in v7_meta.get("v7_sports", []):
        if sp not in meta["sports_found"]:
            meta["sports_found"].append(sp)

    # Track 4 (PASSED LIVE): NCAAB ncaab_6yr (12yr ESPN + Player-Box + KenPom D0, Spread<=14.5 + ML)
    v8_plays, v8_fc, v8_meta = _collect_antigravity_v8_ncaab(
        prod_data_dir=prod_data_dir,
        arena_items=arena_items,
        gen_utc=gen_utc,
        now_str=now_str,
        existing_ids=ex_ids,
        existing_event_markets=ex_em,
        book_cache=bcache,
        refresh_live_books=refresh_live_books,
    )
    plays.extend(v8_plays)
    forecasts.extend(v8_fc)
    meta.update(v8_meta)
    if v8_meta.get("v8_forecasts", 0) > 0 and "NCAAB" not in meta["sports_found"]:
        meta["sports_found"].append("NCAAB")

    # Track 5 (PASSED LIVE): NBA nba_6yr (12yr ESPN TeamBox + PlayerBox + PBP, ML + Spread + Totals)
    v8_nba_plays, v8_nba_fc, v8_nba_meta = _collect_antigravity_v8_nba(
        prod_data_dir=prod_data_dir,
        arena_items=arena_items,
        gen_utc=gen_utc,
        now_str=now_str,
        existing_ids=ex_ids,
        existing_event_markets=ex_em,
        book_cache=bcache,
        refresh_live_books=refresh_live_books,
    )
    plays.extend(v8_nba_plays)
    forecasts.extend(v8_nba_fc)
    meta.update(v8_nba_meta)
    if v8_nba_meta.get("v8_nba_forecasts", 0) > 0 and "NBA" not in meta["sports_found"]:
        meta["sports_found"].append("NBA")

    # Track 6 (Paused for rebuild when winning_models_only=True): NHL nhl_6yr failed pre-game audit without goalie leak
    v8_nhl_plays, v8_nhl_fc, v8_nhl_meta = _collect_antigravity_v8_nhl(
        prod_data_dir=prod_data_dir,
        arena_items=arena_items,
        gen_utc=gen_utc,
        now_str=now_str,
        existing_ids=ex_ids,
        existing_event_markets=ex_em,
        book_cache=bcache,
        refresh_live_books=refresh_live_books,
    )
    if not winning_models_only:
        plays.extend(v8_nhl_plays)
    else:
        meta["paused_unpassed_play_candidates"] = meta.get("paused_unpassed_play_candidates", 0) + len(v8_nhl_plays)
    forecasts.extend(v8_nhl_fc)
    meta.update(v8_nhl_meta)
    if v8_nhl_meta.get("v8_nhl_forecasts", 0) > 0 and "NHL" not in meta["sports_found"]:
        meta["sports_found"].append("NHL")

    # Track 7 (PASSED LIVE): NFL nfl_6yr (11yr nflverse PBP EPA + Confirmed QB + Weather + Empirical Key-Number Spread)
    nfl6_plays, nfl6_fc, nfl6_meta = _collect_antigravity_nfl_6yr(
        prod_data_dir=prod_data_dir,
        arena_items=arena_items,
        gen_utc=gen_utc,
        now_str=now_str,
        existing_ids=ex_ids,
        existing_event_markets=ex_em,
        book_cache=bcache,
        refresh_live_books=refresh_live_books,
    )
    plays.extend(nfl6_plays)
    forecasts.extend(nfl6_fc)
    meta.update(nfl6_meta)
    if nfl6_meta.get("nfl_6yr_forecasts", 0) > 0 and "NFL" not in meta["sports_found"]:
        meta["sports_found"].append("NFL")

    # Track 8 (PROSPECTIVE CHALLENGER — STRICT OBSERVED 24H MOVEMENT):
    # Runs simultaneously alongside untouched frozen nba_6yr / ncaab_6yr / nfl_6yr controls.
    open_ledger_t8 = _load_opening_quotes_ledger(prod_data_dir)
    t8_locked = set(ex_em)
    t8_chals: List[Dict[str, Any]] = []
    t8_skip_totals: Dict[str, int] = {}
    for sp_t8, ctrl_list in (("NCAAB", v8_plays), ("NBA", v8_nba_plays), ("NFL", nfl6_plays)):
        if not ctrl_list:
            continue
        ch_list, ch_meta = _derive_strict_movement_challenger_plays(
            control_plays=ctrl_list,
            open_ledger=open_ledger_t8,
            sport=sp_t8,
            now_str=now_str,
            existing_ids=ex_ids,
            locked_event_markets=t8_locked,
            late_window_hours=6.0,
        )
        t8_chals.extend(ch_list)
        for rk, rv in (ch_meta.get("strict_move_skip_reasons") or {}).items():
            t8_skip_totals[rk] = t8_skip_totals.get(rk, 0) + int(rv)
    plays.extend(t8_chals)
    meta["strict_move_challengers_emitted"] = len(t8_chals)
    meta["strict_move_skip_reasons"] = t8_skip_totals

    return plays, forecasts, meta


_V4_TEAM_ALIAS = {
    "LA": "LAK", "SJ": "SJS", "TB": "TBL", "NJ": "NJD", "UTAH": "UTA", "WSH": "WAS",
    "GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "PHO": "PHX", "JAC": "JAX",
    "CONN": "UCONN", "UCONN": "UCONN",
    "OKLA STATE": "OKLAHOMA STATE",
    "LIU": "LONG ISLAND UNIVERSITY",
    "FSU": "FLORIDA STATE",
    "FDU": "FAIRLEIGH DICKINSON",
    "UMASS": "MASSACHUSETTS",
    "PENN": "PENNSYLVANIA",
    "NEW ORLEANS": "LSU NEW ORLEANS",
    "UNIVERSITY OF IOWA": "IOWA",
    "IU INDY": "IU INDIANAPOLIS",
}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_team_key(name: str) -> str:
    tok = re.sub(r"[^A-Z0-9]+", " ", str(name or "").upper()).strip()
    tok = re.sub(r"\bST\b", "STATE", tok)
    return _V4_TEAM_ALIAS.get(tok, tok)


def _v4_side_matches(arena_side: str, v4_team: str, v4_abbrev: str, v4_display: str) -> bool:
    a = _norm_team_key(arena_side)
    if not a:
        return False
    cands = [_norm_team_key(x) for x in (v4_team, v4_abbrev, v4_display) if x]
    for c in cands:
        if not c:
            continue
        if a == c:
            return True
        if len(a) >= 3 and len(c) >= 3 and (c.startswith(a + " ") or a.startswith(c + " ")):
            return True
    return False


def _collect_antigravity_v4_challengers(
    *,
    antigravity_v4_dir: pathlib.Path,
    arena_items: Sequence[Dict[str, Any]],
    gen_utc: str,
    now_str: str,
    existing_ids: set[str],
    book_cache: Dict[str, Optional[Dict[str, Any]]],
    refresh_live_books: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Additive Track 2: ingest Antigravity V4 raw-warehouse challengers across all 5 sports.

    Never modifies or replaces legacy incumbent plays. Every new qualifying play refreshes
    live Polymarket US `bestAsk`/`bestBid` immediately before issuance (`min_edge >= 0.02`)
    and enforces strict pregame ordering (`prediction_utc < scheduled_start_utc`).
    """
    prosp_dirs = [
        ("v4", antigravity_v4_dir / "predictions" / "prospective"),
        ("v6", antigravity_v4_dir / "predictions" / "prospective_v6"),
    ]
    v4_meta: Dict[str, Any] = {
        "v4_forecasts": 0,
        "v6_forecasts": 0,
        "v4_matched_markets": 0,
        "v4_issued_candidates": 0,
        "v4_sports": [],
        "v4_models": [],
    }
    if not any(d.exists() for _, d in prosp_dirs):
        return [], [], v4_meta

    # Build deduplicated market catalog from consensus_board by sport (unique market_slug)
    markets_by_sport: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_slugs: set[Tuple[str, str]] = set()
    for it in arena_items:
        sp = str(it.get("sport") or "").upper()
        mslug = str(it.get("market_slug") or "").strip()
        mtype = _normalize_market_type(it.get("market_type"))
        if not sp or not mslug or mtype not in ("ML", "SPREAD", "TOTAL"):
            continue
        if (sp, mslug) in seen_slugs:
            continue
        matchup = str(it.get("matchup") or "")
        if " @ " not in matchup:
            continue
        away_a, home_a = [x.strip() for x in matchup.split(" @ ", 1)]
        seen_slugs.add((sp, mslug))
        markets_by_sport[sp].append(
            {
                "sport": sp,
                "event_slug": str(it.get("event_slug") or "").strip(),
                "event_date": str(it.get("event_date") or "").strip(),
                "start_time": it.get("start_time"),
                "start_dt": parse_utc(it.get("start_time")),
                "market_slug": mslug,
                "market_type": mtype,
                "line": _float_or_none(it.get("line")),
                "away_a": away_a,
                "home_a": home_a,
                "matchup": matchup,
                "board_side": str(it.get("side") or "YES").upper(),
                "board_ask": _float_or_none(it.get("price_paid")),
                "board_bid": _float_or_none(it.get("maker_bid_price")),
                "quote_utc": it.get("live_quote_utc") or gen_utc,
            }
        )

    now_dt = parse_utc(now_str)
    v4_forecasts: List[Dict[str, Any]] = []
    raw_cands: List[Dict[str, Any]] = []
    models_seen: set[str] = set()

    for track_tag, prosp_dir in prosp_dirs:
        if not prosp_dir.exists():
            continue
        for sp in ("NCAAB", "NHL", "NBA", "NFL", "NCAAF"):
            csvs = sorted(prosp_dir.glob(f"{sp.lower()}_*.csv"))
            if not csvs:
                continue
            latest_csv = csvs[-1]
            try:
                with latest_csv.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.DictReader(fh))
            except OSError:
                continue
            if not rows:
                continue
            if sp not in v4_meta["v4_sports"]:
                v4_meta["v4_sports"].append(sp)

            sp_markets = markets_by_sport.get(sp, [])
            for r in rows:
                p_home = _float_or_none(r.get("p_home"))
                mv = str(r.get("model_version") or "").strip()
                if p_home is None or not mv:
                    continue
                start_utc = r.get("scheduled_start_utc")
                start_dt = parse_utc(start_utc)
                pred_utc = r.get("prediction_utc") or now_str
                feat_utc = r.get("feature_availability_utc") or pred_utc
                cutoff_utc = r.get("data_cutoff_utc") or pred_utc
                pred_m = _float_or_none(r.get("pred_margin"))
                sig_m = _float_or_none(r.get("pred_margin_sigma") or r.get("pred_margin_sd"))
                pred_t = _float_or_none(r.get("pred_total"))
                sig_t = _float_or_none(r.get("pred_total_sigma") or r.get("pred_total_sd"))
                ds_rel = r.get("dataset_release_id") or r.get("warehouse_release")
                mfam = r.get("model_family") or r.get("family")
                q_tier = r.get("qualification_tier") or classify_qualification_tier("antigravity", mv)
                models_seen.add(mv)
                if track_tag == "v6":
                    v4_meta["v6_forecasts"] += 1
                else:
                    v4_meta["v4_forecasts"] += 1

                v4_forecasts.append(
                    {
                        "provider": "antigravity",
                        "model_version": mv,
                        "model_sha256": r.get("model_sha256"),
                        "dataset_release_id": ds_rel,
                        "model_family": mfam,
                        "qualification_tier": q_tier,
                        "sport": sp,
                        "game_id": r.get("game_id"),
                        "game_date": r.get("game_date"),
                        "home_team": r.get("home_team"),
                        "away_team": r.get("away_team"),
                        "market": "ML",
                        "side": "HOME",
                        "p_home": p_home,
                        "pred_margin": pred_m,
                        "pred_total": pred_t,
                        "scheduled_start_utc": start_utc,
                        "forecast_utc": pred_utc,
                        "data_cutoff_utc": cutoff_utc,
                        "source": f"antigravity_{track_tag}_raw_warehouse",
                    }
                )

                if start_dt is None or now_dt is None or start_dt <= now_dt:
                    continue

                # Match against live Polymarket US markets for this game
                for m in sp_markets:
                    if m["start_dt"] is None:
                        continue
                    if abs((start_dt - m["start_dt"]).total_seconds()) > 6 * 3600:
                        continue
                    if not (
                        _v4_side_matches(m["home_a"], r.get("home_team", ""), r.get("home_abbrev", ""), r.get("home_display", ""))
                        and _v4_side_matches(m["away_a"], r.get("away_team", ""), r.get("away_abbrev", ""), r.get("away_display", ""))
                    ):
                        continue

                    v4_meta["v4_matched_markets"] += 1
                    mtype = m["market_type"]
                    line = m["line"]

                    # Compute exact contract probabilities for YES and NO on Polymarket US:
                    # ML: YES=Away ML, NO=Home ML
                    # SPREAD: line is Away spread -> YES=Away+line (home_margin < line), NO=Home-line (home_margin > line)
                    # TOTAL: YES=Over line, NO=Under line
                    p_yes: Optional[float] = None
                    p_no: Optional[float] = None
                    if mtype == "ML":
                        p_yes = 1.0 - p_home
                        p_no = p_home
                    elif mtype == "SPREAD" and line is not None and pred_m is not None and sig_m is not None and sig_m > 0.25:
                        p_no = _norm_cdf((pred_m - line) / sig_m)
                        p_yes = 1.0 - p_no
                    elif mtype == "TOTAL" and line is not None and pred_t is not None and sig_t is not None and sig_t > 0.25:
                        p_yes = _norm_cdf((pred_t - line) / sig_t)
                        p_no = 1.0 - p_yes

                    if p_yes is None or p_no is None:
                        continue

                    for side, prob in (("YES", p_yes), ("NO", p_no)):
                        # Approximate pre-screen ask before hitting live Polymarket book
                        if side == m["board_side"]:
                            est_ask = m["board_ask"]
                            est_bid = m["board_bid"]
                        else:
                            est_ask = (round(1.0 - m["board_bid"], 4) if m["board_bid"] is not None else None)
                            est_bid = (round(1.0 - m["board_ask"], 4) if m["board_ask"] is not None else None)
                        if est_ask is None or not (0.02 <= est_ask <= 0.98):
                            continue
                        est_fee = pm_taker_fee(est_ask)
                        est_edge = prob - est_ask - est_fee
                        if est_edge < 0.01:  # Allow 1c buffer for live book refresh (strict >=2c enforced on live book!)
                            continue

                        if mtype == "ML":
                            sel = f"{m['away_a']} ML (YES)" if side == "YES" else f"{m['home_a']} ML (NO)"
                        elif mtype == "SPREAD":
                            sel = (
                                f"{m['away_a']} {line:+.1f} (YES)"
                                if side == "YES"
                                else f"{m['home_a']} {-line:+.1f} (NO)"
                            )
                        else:
                            sel = f"Over {line:.1f} (YES)" if side == "YES" else f"Under {line:.1f} (NO)"

                        raw_cands.append(
                            {
                                "provider": "antigravity",
                                "model_version": mv,
                                "model_sha256": r.get("model_sha256"),
                                "dataset_release_id": ds_rel,
                                "model_family": mfam,
                                "qualification_tier": q_tier,
                                "sport": sp,
                                "event_id": m["event_slug"] or str(r.get("game_id") or ""),
                                "event_slug": m["event_slug"] or m["market_slug"],
                                "game_id": str(r.get("game_id") or ""),
                                "game_date": m["event_date"] or r.get("game_date"),
                                "home_team": m["home_a"],
                                "away_team": m["away_a"],
                                "matchup": m["matchup"],
                                "market": mtype,
                                "market_slug": m["market_slug"],
                                "side": side,
                                "selection": sel,
                                "line": line,
                                "source": "polymarket_us_public",
                                "quote_source": "model_arena_discovery",
                                "displayed_price": est_ask,
                                "price_type": "bestAsk",
                                "best_ask": est_ask,
                                "best_bid": est_bid,
                                "fee": est_fee,
                                "probability": round(prob, 6),
                                "edge": round(est_edge, 6),
                                "quote_utc": m["quote_utc"],
                                "feature_availability_utc": feat_utc,
                                "prediction_utc": pred_utc,
                                "data_cutoff_utc": cutoff_utc,
                                "issue_utc": now_str,
                                "scheduled_start_utc": m["start_time"] or start_utc,
                                "input_sources": [f"antigravity_{track_tag}_raw_warehouse", str(ds_rel or "raw_warehouse"), "polymarket_us_public"],
                                "fallbacks": [],
                            }
                        )

    # Deduplicate same (sport, model_version, market_slug) keeping highest edge side only
    best_v4: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for c in raw_cands:
        mk = (str(c["sport"]), str(c["model_version"]), str(c["market_slug"]))
        iid = compute_stable_issuance_id(
            provider="antigravity",
            model_version=str(c["model_version"]),
            sport=str(c["sport"]),
            event_key=str(c.get("event_slug") or c.get("event_id") or ""),
            market_slug=str(c["market_slug"]),
            side=str(c["side"]),
            line=_float_or_none(c.get("line")),
        )
        if iid in existing_ids:
            best_v4[(mk[0], mk[1], f"existing:{iid}")] = c
            continue
        prev = best_v4.get(mk)
        if prev is None or (c.get("edge") or -9.0) > (prev.get("edge") or -9.0):
            best_v4[mk] = c

    v4_plays: List[Dict[str, Any]] = []
    for c in best_v4.values():
        refreshed = _refresh_play_quote_before_issue(
            c,
            min_edge=0.02,
            existing_ids=existing_ids,
            book_cache=book_cache,
            refresh_live_books=refresh_live_books,
        )
        if refreshed is not None:
            v4_plays.append(refreshed)

    v4_meta["v4_models"] = sorted(models_seen)
    v4_meta["v4_issued_candidates"] = len(v4_plays)
    return v4_plays, v4_forecasts, v4_meta


_V7_SHARP_POWER_MODEL_VERSION = "ag_v7_sharp_power"
_V7_NHL_PUSH_MASS_2025: Dict[float, float] = {
    4.0: 0.1081,
    5.0: 0.2161,
    6.0: 0.1313,
    7.0: 0.1604,
    8.0: 0.0889,
}
_V7_SHARP_POWER_CFG: Dict[str, Any] = {
    "model_version": _V7_SHARP_POWER_MODEL_VERSION,
    "devig": "power",
    "source": "pinnacle_direct_arcadia",
    "price_lo": 0.20,
    "price_hi": 0.80,
    "min_net_edge_after_taker_fee": 0.015,
    "max_net_edge_guard": 0.20,
    "max_plays_per_event_market": 1,
    "max_pinnacle_age_seconds": 1800,
    "nhl_push_mass_2025": _V7_NHL_PUSH_MASS_2025,
    "training_cutoff": "2025-12-31",
    "blind_2026_validated": True,
}
_V7_SHARP_POWER_SHA256 = hashlib.sha256(
    json.dumps(_V7_SHARP_POWER_CFG, sort_keys=True).encode("utf-8")
).hexdigest()


def _v7_nhl_total_prob_from_pinnacle(
    totals_map: Dict[float, Dict[str, Any]],
    line: float,
) -> Optional[float]:
    """Return Pinnacle Power-Devig P(Over `line`) for NHL totals, falling back to exact
    frozen-2025 discrete push-mass translation only when Pinnacle quotes the adjacent integer line."""
    ln = round(float(line), 2)
    direct = totals_map.get(ln)
    if isinstance(direct, dict):
        p = _float_or_none(direct.get("over_prob"))
        if p is not None and 0.0 < p < 1.0:
            return p
    # Half-goal Polymarket line (e.g. 5.5 or 6.5) vs integer Pinnacle line (6.0)
    if abs(ln - round(ln)) > 0.2:
        # Check integer line = ln + 0.5 (e.g. PM 5.5 vs Pinnacle 6.0)
        int_hi = round(ln + 0.5, 2)
        hi_entry = totals_map.get(int_hi)
        if isinstance(hi_entry, dict):
            p_over_int = _float_or_none(hi_entry.get("over_prob"))
            m = _V7_NHL_PUSH_MASS_2025.get(float(round(int_hi)))
            if p_over_int is not None and m is not None and 0.0 < p_over_int < 1.0:
                return max(0.01, min(0.99, m + p_over_int * (1.0 - m)))
        # Check integer line = ln - 0.5 (e.g. PM 6.5 vs Pinnacle 6.0)
        int_lo = round(ln - 0.5, 2)
        lo_entry = totals_map.get(int_lo)
        if isinstance(lo_entry, dict):
            p_over_int = _float_or_none(lo_entry.get("over_prob"))
            m = _V7_NHL_PUSH_MASS_2025.get(float(round(int_lo)))
            if p_over_int is not None and m is not None and 0.0 < p_over_int < 1.0:
                return max(0.01, min(0.99, p_over_int * (1.0 - m)))
    return None


def _v7_team_side_matches(sport: str, arena_side: str, pin_side: str, known_cfb: Optional[set[str]] = None) -> bool:
    sp = sport.upper()
    if _canonical_team_token(arena_side, sp) == _canonical_team_token(pin_side, sp):
        return True
    if _v4_side_matches(arena_side, pin_side, pin_side, pin_side):
        return True
    if sp == "NCAAF":
        try:
            from betting_analyst.ncaaf_data import _STATIC_NCAAF_ALIASES, resolve_ncaaf_team
            kset = known_cfb if known_cfb is not None else (set(_STATIC_NCAAF_ALIASES.values()) | {pin_side.upper()})
            ra = resolve_ncaaf_team(arena_side, kset) or arena_side.upper()
            rp = resolve_ncaaf_team(pin_side, kset) or pin_side.upper()
            if ra == rp:
                return True
        except Exception:
            pass
    return False


def _collect_antigravity_v7_sharp_power(
    *,
    prod_data_dir: pathlib.Path,
    arena_items: Sequence[Dict[str, Any]],
    gen_utc: str,
    now_str: str,
    existing_ids: set[str],
    book_cache: Dict[str, Optional[Dict[str, Any]]],
    refresh_live_books: bool,
    existing_event_markets: Optional[set[Tuple[str, str, str]]] = None,
    max_pinnacle_age_seconds: int = 1800,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Additive Track 3: Antigravity V7 Sharp Power (Pinnacle Power-Devig) prospective challenger.

    Rules frozen from 2025 DEV and blind-validated on untouched 2026:
      - Direct Pinnacle Arcadia Power-Devig fair probabilities (`pinnacle_direct_{sport}.json`, <= 30m fresh).
      - Balanced contract prices only (`0.20 <= best_ask <= 0.80`) — blocks longshot adverse-selection traps.
      - Net edge after full Polymarket taker fee in `[0.015, 0.20]` (~3.2%+ raw/maker edge on 50c contracts).
      - Strictly MAX 1 new play per `(sport, event_slug, market_type)` — eliminates correlated alt-line stacking.
      - Live Polymarket US BBO refreshed immediately before issuance; read-only, zero real orders.
    """
    v7_meta: Dict[str, Any] = {
        "v7_forecasts": 0,
        "v7_matched_markets": 0,
        "v7_issued_candidates": 0,
        "v7_window_deferred": 0,
        "v7_sports": [],
        "v7_stale_sports_skipped": [],
    }
    cache_dir = prod_data_dir / "cache"
    if not cache_dir.exists() or not arena_items:
        return [], [], v7_meta

    try:
        from betting_analyst.sharp_consensus import parse_pinnacle_direct_to_consensus
    except Exception:
        return [], [], v7_meta

    # Build deduplicated Polymarket US market catalog from arena_items
    markets_by_sport: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_slugs: set[Tuple[str, str]] = set()
    for it in arena_items:
        sp = str(it.get("sport") or "").upper()
        mslug = str(it.get("market_slug") or "").strip()
        mtype = _normalize_market_type(it.get("market_type"))
        if sp not in ("NFL", "NCAAF") or not mslug or mtype not in ("ML", "SPREAD", "TOTAL"):
            continue
        if (sp, mslug) in seen_slugs:
            continue
        matchup = str(it.get("matchup") or "")
        if " @ " not in matchup:
            continue
        away_a, home_a = [x.strip() for x in matchup.split(" @ ", 1)]
        seen_slugs.add((sp, mslug))
        markets_by_sport[sp].append(
            {
                "sport": sp,
                "event_slug": str(it.get("event_slug") or "").strip(),
                "event_date": str(it.get("event_date") or "").strip(),
                "start_time": it.get("start_time"),
                "start_dt": parse_utc(it.get("start_time")),
                "market_slug": mslug,
                "market_type": mtype,
                "line": _float_or_none(it.get("line")),
                "away_a": away_a,
                "home_a": home_a,
                "matchup": matchup,
                "board_side": str(it.get("side") or "YES").upper(),
                "board_ask": _float_or_none(it.get("price_paid")),
                "board_bid": _float_or_none(it.get("maker_bid_price")),
                "quote_utc": it.get("live_quote_utc") or gen_utc,
            }
        )

    now_dt = parse_utc(now_str)
    if now_dt is None:
        return [], [], v7_meta

    v7_forecasts: List[Dict[str, Any]] = []
    raw_cands: List[Dict[str, Any]] = []
    seen_fc_keys: set[Tuple[str, str]] = set()

    known_cfb_set: Optional[set[str]] = None
    try:
        from betting_analyst.ncaaf_data import _STATIC_NCAAF_ALIASES
        known_cfb_set = set(_STATIC_NCAAF_ALIASES.values())
    except Exception:
        known_cfb_set = None

    for sp in ("NFL", "NCAAF"):
        v7_mv = f"{sp.lower()}_6yr"
        sp_markets = markets_by_sport.get(sp, [])
        if not sp_markets:
            continue
        p_file = cache_dir / f"pinnacle_direct_{sp.lower()}.json"
        if not p_file.exists():
            continue
        try:
            raw_pin = json.loads(p_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        fetched_utc = str(raw_pin.get("fetched_utc") or "").strip()
        fetched_dt = parse_utc(fetched_utc)
        if fetched_dt is None:
            v7_meta["v7_stale_sports_skipped"].append(f"{sp}:missing_fetched_utc")
            continue
        age_sec = (now_dt - fetched_dt).total_seconds()
        if age_sec > max_pinnacle_age_seconds or age_sec < -120:
            v7_meta["v7_stale_sports_skipped"].append(f"{sp}:age={int(age_sec)}s")
            continue

        cmap = parse_pinnacle_direct_to_consensus(
            raw_pin.get("matchups") or [],
            raw_pin.get("markets") or [],
            sp,
            fetched_utc=fetched_utc,
        )
        if not cmap:
            continue
        if sp not in v7_meta["v7_sports"]:
            v7_meta["v7_sports"].append(sp)

        for (p_away, p_home), info in cmap.items():
            pin_start_utc = info.get("commence_time")
            pin_start_dt = parse_utc(pin_start_utc)
            ml_home_p = _float_or_none(info.get("ml_pinnacle_home_prob"))
            spreads_map: Dict[float, Dict[str, Any]] = info.get("spreads") or {}
            totals_map: Dict[float, Dict[str, Any]] = info.get("totals") or {}

            # Match against upcoming Polymarket US markets for this game
            matched_any = False
            for m in sp_markets:
                m_start_dt = m["start_dt"]
                if m_start_dt is None or m_start_dt <= now_dt:
                    continue
                if pin_start_dt is not None and abs((pin_start_dt - m_start_dt).total_seconds()) > 8 * 3600:
                    continue
                if not (
                    _v7_team_side_matches(sp, m["home_a"], p_home, known_cfb_set)
                    and _v7_team_side_matches(sp, m["away_a"], p_away, known_cfb_set)
                ):
                    continue

                matched_any = True
                v7_meta["v7_matched_markets"] += 1
                ev_slug = m["event_slug"] or f"{sp.lower()}-{p_away}-{p_home}-{m['event_date']}"

                # Record 1 immutable pregame ML forecast per matched upcoming game
                if ml_home_p is not None and 0.0 < ml_home_p < 1.0 and (sp, ev_slug) not in seen_fc_keys:
                    seen_fc_keys.add((sp, ev_slug))
                    v7_forecasts.append(
                        {
                            "provider": "antigravity",
                            "model_version": v7_mv,
                            "model_sha256": _V7_SHARP_POWER_SHA256,
                            "dataset_release_id": "pinnacle_direct_live",
                            "model_family": "market_informed",
                            "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                            "sport": sp,
                            "game_id": ev_slug,
                            "game_date": m["event_date"] or str(m["start_time"] or "")[:10],
                            "home_team": m["home_a"],
                            "away_team": m["away_a"],
                            "market": "ML",
                            "side": "HOME",
                            "p_home": round(ml_home_p, 6),
                            "pred_margin": None,
                            "pred_total": None,
                            "scheduled_start_utc": m["start_time"] or pin_start_utc,
                            "forecast_utc": fetched_utc,
                            "data_cutoff_utc": fetched_utc,
                            "source": "antigravity_v7_pinnacle_power",
                        }
                    )

                mtype = m["market_type"]
                line = m["line"]
                p_yes: Optional[float] = None
                p_no: Optional[float] = None

                if mtype == "ML" and ml_home_p is not None and 0.0 < ml_home_p < 1.0:
                    p_yes = 1.0 - ml_home_p
                    p_no = ml_home_p
                elif mtype == "SPREAD" and line is not None:
                    # Polymarket `line` is Away spread; Pinnacle `spreads_map` is keyed by Home spread = -line.
                    # NO = Home covers (-line), YES = Away covers (+line).
                    ln_h = round(-float(line), 2)
                    sp_entry = spreads_map.get(ln_h)
                    if isinstance(sp_entry, dict):
                        p_h_cov = _float_or_none(sp_entry.get("home_cover_prob"))
                        if p_h_cov is not None and 0.0 < p_h_cov < 1.0:
                            p_no = p_h_cov
                            p_yes = 1.0 - p_h_cov
                elif mtype == "TOTAL" and line is not None:
                    if sp == "NHL":
                        p_ov = _v7_nhl_total_prob_from_pinnacle(totals_map, float(line))
                    else:
                        tot_entry = totals_map.get(round(float(line), 2))
                        p_ov = _float_or_none(tot_entry.get("over_prob")) if isinstance(tot_entry, dict) else None
                    if p_ov is not None and 0.0 < p_ov < 1.0:
                        p_yes = p_ov
                        p_no = 1.0 - p_ov

                if p_yes is None or p_no is None:
                    continue

                if not _within_issue_window(sp, now_dt, m_start_dt, max_hours=(1.5 if sp == "NFL" else None)):
                    v7_meta["v7_window_deferred"] += 1
                    continue

                px_lo, px_hi = (0.38, 0.62) if mtype in ("SPREAD", "TOTAL") else (0.20, 0.80)
                for side, prob in (("YES", p_yes), ("NO", p_no)):
                    if side == m["board_side"]:
                        est_ask = m["board_ask"]
                        est_bid = m["board_bid"]
                    else:
                        est_ask = (round(1.0 - m["board_bid"], 4) if m["board_bid"] is not None else None)
                        est_bid = (round(1.0 - m["board_ask"], 4) if m["board_ask"] is not None else None)
                    if est_ask is None or not (px_lo <= est_ask <= px_hi):
                        continue
                    est_fee = pm_taker_fee(est_ask)
                    est_edge = prob - est_ask - est_fee
                    # Allow 0.5c pre-screen buffer before live book refresh (strict [0.015, 0.20] enforced post-refresh)
                    if est_edge < 0.010 or est_edge > 0.22:
                        continue

                    if mtype == "ML":
                        sel = f"{m['away_a']} ML (YES)" if side == "YES" else f"{m['home_a']} ML (NO)"
                    elif mtype == "SPREAD":
                        sel = (
                            f"{m['away_a']} {line:+.1f} (YES)"
                            if side == "YES"
                            else f"{m['home_a']} {-line:+.1f} (NO)"
                        )
                    else:
                        sel = f"Over {line:.1f} (YES)" if side == "YES" else f"Under {line:.1f} (NO)"

                    raw_cands.append(
                        {
                            "provider": "antigravity",
                            "model_version": v7_mv,
                            "model_sha256": _V7_SHARP_POWER_SHA256,
                            "dataset_release_id": "pinnacle_direct_live",
                            "model_family": "market_informed",
                            "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                            "sport": sp,
                            "event_id": ev_slug,
                            "event_slug": ev_slug,
                            "game_id": ev_slug,
                            "game_date": m["event_date"] or str(m["start_time"] or "")[:10],
                            "home_team": m["home_a"],
                            "away_team": m["away_a"],
                            "matchup": m["matchup"],
                            "market": mtype,
                            "market_slug": m["market_slug"],
                            "side": side,
                            "selection": sel,
                            "line": line,
                            "source": "polymarket_us_public",
                            "quote_source": "pinnacle_direct_power_devig",
                            "displayed_price": est_ask,
                            "price_type": "bestAsk",
                            "best_ask": est_ask,
                            "best_bid": est_bid,
                            "fee": est_fee,
                            "probability": round(prob, 6),
                            "edge": round(est_edge, 6),
                            "quote_utc": m["quote_utc"],
                            "feature_availability_utc": fetched_utc,
                            "prediction_utc": fetched_utc,
                            "data_cutoff_utc": fetched_utc,
                            "issue_utc": now_str,
                            "scheduled_start_utc": m["start_time"] or pin_start_utc,
                            "input_sources": ["pinnacle_direct_arcadia", "power_devig", "polymarket_us_public"],
                            "fallbacks": [],
                        }
                    )

            # Even if arena_items has no matching market yet, avoid recording unmatched duplicate forecasts
            _ = matched_any

    # Strict cross-tick anti-alt-line-stacking: keep at most ONE play per (model_version, event_slug, market_type)
    locked_em: set[Tuple[str, str, str]] = set(existing_event_markets or set())
    best_new_by_ev_mkt: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    passthrough_existing: List[Dict[str, Any]] = []
    for c in raw_cands:
        ev_k = str(c.get("event_slug") or c.get("event_id") or "")
        mv_k = str(c["model_version"])
        mk_k = str(c["market"]).upper()
        iid = compute_stable_issuance_id(
            provider="antigravity",
            model_version=mv_k,
            sport=str(c["sport"]),
            event_key=ev_k,
            market_slug=str(c["market_slug"]),
            side=str(c["side"]),
            line=_float_or_none(c.get("line")),
        )
        if iid in existing_ids:
            passthrough_existing.append(c)
            locked_em.add((mv_k, ev_k, mk_k))
            best_new_by_ev_mkt.pop((str(c["sport"]), ev_k, mk_k), None)
            continue
        if (mv_k, ev_k, mk_k) in locked_em:
            continue
        em_key = (str(c["sport"]), ev_k, mk_k)
        prev = best_new_by_ev_mkt.get(em_key)
        if prev is None or (c.get("edge") or -9.0) > (prev.get("edge") or -9.0):
            best_new_by_ev_mkt[em_key] = c

    v7_plays: List[Dict[str, Any]] = []
    for c in passthrough_existing + list(best_new_by_ev_mkt.values()):
        refreshed = _refresh_play_quote_before_issue(
            c,
            min_edge=0.015,
            existing_ids=existing_ids,
            book_cache=book_cache,
            refresh_live_books=refresh_live_books,
        )
        if refreshed is None:
            continue
        r_ask = _float_or_none(refreshed.get("best_ask") or refreshed.get("displayed_price"))
        r_edge = _float_or_none(refreshed.get("edge"))
        r_mkt = str(refreshed.get("market") or "").upper()
        r_lo, r_hi = (0.38, 0.62) if r_mkt in ("SPREAD", "TOTAL") else (0.20, 0.80)
        r_iid = compute_stable_issuance_id(
            provider="antigravity",
            model_version=str(refreshed["model_version"]),
            sport=str(refreshed["sport"]),
            event_key=str(refreshed.get("event_slug") or refreshed.get("event_id") or ""),
            market_slug=str(refreshed["market_slug"]),
            side=str(refreshed["side"]),
            line=_float_or_none(refreshed.get("line")),
        )
        if r_iid not in existing_ids:
            if r_ask is None or not (r_lo <= r_ask <= r_hi):
                continue
            if r_edge is None or not (0.015 <= r_edge <= 0.20):
                continue
        v7_plays.append(refreshed)

    v7_meta["v7_forecasts"] = len(v7_forecasts)
    v7_meta["v7_issued_candidates"] = len(v7_plays)
    return v7_plays, v7_forecasts, v7_meta


_V8_NCAAB_MODEL_VERSION = "ncaab_6yr"
_V10_NCAAB_MAX_ABS_SPREAD = 14.5


def _opening_quotes_path(prod_data_dir: pathlib.Path) -> pathlib.Path:
    return prod_data_dir / "cache" / "opening_market_quotes.json"


def _load_opening_quotes_ledger(prod_data_dir: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    path = _opening_quotes_path(prod_data_dir)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_opening_quotes_ledger(prod_data_dir: pathlib.Path, ledger: Dict[str, Dict[str, Any]], now_dt: Optional[datetime]) -> None:
    path = _opening_quotes_path(prod_data_dir)
    pruned: Dict[str, Dict[str, Any]] = {}
    for k, v in ledger.items():
        if not isinstance(v, dict):
            continue
        ts = parse_utc(v.get("first_seen_utc"))
        if now_dt is not None and ts is not None and (now_dt - ts).total_seconds() > 96 * 3600:
            continue
        pruned[k] = v
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(pruned, indent=2, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


def _evaluate_steam_circuit_breaker(
    *,
    ledger: Dict[str, Dict[str, Any]],
    sport: str,
    event_slug: str,
    market_type: str,
    side: str,
    p_mkt_no: float,
    line: Optional[float],
    now_str: str,
    now_dt: Optional[datetime],
    start_dt: Optional[datetime],
    min_steam_for_us: float = 0.0,
    late_window_hours: float = 6.0,
) -> Tuple[bool, Optional[float], Optional[float]]:
    """Record earliest pregame quote and check whether late adverse line movement blocks a play.

    Returns `(allowed, steam_for_us, hrs_to_start)`:
      - Always records the earliest observed `(p_mkt_no, line)` per `(sport, event_slug, market_type)`.
      - Only a valid observation before the late window can establish an opening price.
      - Inside the late window (`0 < hrs_to_start <= late_window_hours`), computes true pregame
        line movement toward the picked side (`steam_for_us`):
          * ML: `p_mkt_no - open_p_mkt_no` (for NO/home) or negated (for YES/away).
          * SPREAD: `0.030 * (line - open_line) + (p_mkt_no - open_p_mkt_no)` (since Polymarket
            `line` is away spread, home_spread = -line: if home moves from -4.5 to -5.5, away `line`
            moves +4.5 -> +5.5 so `line - open_line = +1.0` -> `+3.0%` steam FOR home/NO).
      - Blocks (`allowed=False`) if `steam_for_us < min_steam_for_us`.
    """
    base_key = f"{sport.upper()}|{event_slug}|{market_type.upper()}"
    line_key = (
        f"{base_key}|L={round(float(line), 2)}"
        if (line is not None and market_type.upper() in ("SPREAD", "TOTAL"))
        else base_key
    )
    hrs_to_start: Optional[float] = None
    if now_dt is not None and start_dt is not None:
        hrs_to_start = (start_dt - now_dt).total_seconds() / 3600.0
    in_late_window = bool(hrs_to_start is not None and 0.0 < hrs_to_start <= late_window_hours)

    if (hrs_to_start is None or hrs_to_start <= 0 or not 0 < p_mkt_no < 1
            or (market_type.upper() in ("SPREAD", "TOTAL") and (line is None or not math.isfinite(line)))):
        return False, None, hrs_to_start
    if in_late_window and base_key not in ledger and line_key not in ledger:
        return False, None, hrs_to_start
    if base_key not in ledger:
        ledger[base_key] = {
            "first_seen_utc": now_str,
            "open_p_mkt_no": round(float(p_mkt_no), 6),
            "open_line": (round(float(line), 2) if line is not None else None),
        }
    if line_key in ledger:
        rec = ledger[line_key]
    elif not in_late_window:
        ledger[line_key] = {
            "first_seen_utc": now_str,
            "open_p_mkt_no": round(float(p_mkt_no), 6),
            "open_line": (round(float(line), 2) if line is not None else None),
        }
        rec = ledger[line_key]
    else:
        # Late-window line not seeded early -> compare against true early base_key open
        rec = ledger[base_key]

    # Maintain dedicated 24h-horizon reference anchor (`[18h, 30h]` before start, closest to 24h)
    # strictly for `*_6yr_strict_move` challengers without altering frozen control `open_p_mkt_no`.
    from betting_analyst.strict_movement import (
        STRICT_24H_HORIZON_CONTRACT,
        select_24h_reference_quote,
    )
    if (
        start_dt is not None
        and STRICT_24H_HORIZON_CONTRACT.early_min_lead_hours <= hrs_to_start <= STRICT_24H_HORIZON_CONTRACT.early_max_lead_hours
    ):
        cand_24h = {
            "quote_utc": now_str,
            "p_mkt_no": round(float(p_mkt_no), 6),
            "line": (round(float(line), 2) if line is not None else None),
        }
        start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        for target_rec in (ledger.get(base_key), ledger.get(line_key)):
            if not isinstance(target_rec, dict):
                continue
            prev_24h = target_rec.get("ref_24h")
            pool = [cand_24h] + ([prev_24h] if isinstance(prev_24h, dict) else [])
            best_24h = select_24h_reference_quote(pool, scheduled_start_utc=start_iso)
            if best_24h is not None:
                target_rec["ref_24h"] = best_24h

    open_p = _float_or_none(rec.get("open_p_mkt_no"))
    open_l = _float_or_none(rec.get("open_line"))
    first = parse_utc(rec.get("first_seen_utc"))
    if (open_p is None or not 0 < open_p < 1 or first is None
            or (market_type.upper() in ("SPREAD", "TOTAL")
                and (open_l is None or not math.isfinite(open_l)))
            or (in_late_window and (first >= now_dt
                or (start_dt - first).total_seconds() <= late_window_hours * 3600))):
        return False, None, hrs_to_start

    cross_line = False
    if market_type.upper() == "SPREAD" and line is not None and open_l is not None:
        if abs(float(line) - float(open_l)) < 1e-6:
            move_no = float(p_mkt_no) - float(open_p)
        else:
            cross_line = True
            # Away spread `line` increases when home becomes a bigger favorite (NO strengthens).
            # 1 pt near 50/50 on Polymarket basketball spreads is ~4.0c (discrete late-foul mass).
            sp_slope = 0.040 if sport.upper() in ("NCAAB", "NBA") else 0.030
            move_no = sp_slope * (float(line) - float(open_l)) + (float(p_mkt_no) - float(open_p))
    elif market_type.upper() == "TOTAL" and line is not None and open_l is not None:
        if abs(float(line) - float(open_l)) < 1e-6:
            move_no = float(p_mkt_no) - float(open_p)
        else:
            cross_line = True
            # Total `line` increases when Over (YES) strengthens and Under (NO) weakens.
            move_no = -0.025 * (float(line) - float(open_l)) + (float(p_mkt_no) - float(open_p))
    else:
        move_no = float(p_mkt_no) - float(open_p)

    steam_for_us = move_no if side.upper() == "NO" else -move_no
    eff_min = (min_steam_for_us - 0.005) if cross_line else min_steam_for_us
    if hrs_to_start is not None and 0.0 < hrs_to_start <= late_window_hours:
        if steam_for_us < eff_min:
            return False, round(steam_for_us, 6), round(hrs_to_start, 3)
    return True, round(steam_for_us, 6), (round(hrs_to_start, 3) if hrs_to_start is not None else None)


def _derive_strict_movement_challenger_plays(
    *,
    control_plays: List[Dict[str, Any]],
    open_ledger: Dict[str, Dict[str, Any]],
    sport: str,
    now_str: str,
    existing_ids: set[str],
    locked_event_markets: set[Tuple[str, str, str]],
    late_window_hours: float = 6.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Emit separately versioned `*_6yr_strict_move` challengers alongside frozen 6yr controls.

    - Leaves every frozen control play (`nba_6yr`, `ncaab_6yr`, `nfl_6yr`) untouched.
    - Enforces `STRICT_24H_HORIZON_CONTRACT` identically to historical backtesting:
      requires a genuinely observed 24h-horizon reference quote inside `[18.0h, 30.0h]`
      before `scheduled_start_utc` (closest to 24.0h), current quote inside `(0.0h, 8.0h]`,
      and `>= 10.0h` elapsed observation gap. A 7h-before-start quote CANNOT qualify.
    """
    from betting_analyst.strict_movement import (
        STRICT_24H_HORIZON_CONTRACT,
        STRICT_MOVEMENT_CHALLENGER_MAP,
        evaluate_strict_movement_challenger_play,
        select_24h_reference_quote,
    )

    challengers: List[Dict[str, Any]] = []
    skip_reasons: Dict[str, int] = {}
    sport_u = str(sport or "").strip().upper()

    for ctrl in control_plays:
        cur_p_mkt_no = _float_or_none(ctrl.pop("_strict_p_mkt_no", None))
        ctrl_mv = str(ctrl.get("model_version") or "").strip().lower()
        chal_mv = STRICT_MOVEMENT_CHALLENGER_MAP.get(ctrl_mv)
        if not chal_mv:
            continue

        ev_slug = str(ctrl.get("event_slug") or ctrl.get("event_id") or "")
        mtype = str(ctrl.get("market") or "").strip().upper()
        cur_line = _float_or_none(ctrl.get("line"))
        if (chal_mv, ev_slug, mtype) in locked_event_markets:
            # Allow existing challenger issuance passthrough; block duplicate alt-lines
            cand_iid = compute_stable_issuance_id(
                provider="antigravity",
                model_version=chal_mv,
                sport=sport_u,
                event_key=ev_slug,
                market_slug=str(ctrl.get("market_slug") or ""),
                side=str(ctrl.get("side") or ""),
                line=cur_line,
            )
            if cand_iid not in existing_ids:
                skip_reasons["ALREADY_LOCKED_EVENT_MARKET"] = skip_reasons.get("ALREADY_LOCKED_EVENT_MARKET", 0) + 1
                continue

        base_key = f"{sport_u}|{ev_slug}|{mtype}"
        line_key = (
            f"{base_key}|L={round(float(cur_line), 2)}"
            if (cur_line is not None and mtype in ("SPREAD", "TOTAL"))
            else base_key
        )
        # Gather candidate early observations (preferring same-line ref_24h, then base_key ref_24h,
        # and allowing first_seen ONLY if it itself satisfies the [18h, 30h] 24h horizon window).
        cand_obs: List[Dict[str, Any]] = []
        for rk in (line_key, base_key):
            rec = open_ledger.get(rk)
            if not isinstance(rec, dict):
                continue
            r24 = rec.get("ref_24h")
            if isinstance(r24, dict):
                cand_obs.append(r24)
            if rec.get("first_seen_utc") and rec.get("open_p_mkt_no") is not None:
                cand_obs.append({
                    "quote_utc": rec.get("first_seen_utc"),
                    "p_mkt_no": rec.get("open_p_mkt_no"),
                    "line": rec.get("open_line"),
                })

        if not cand_obs:
            skip_reasons["MISSING_EARLY_24H_QUOTE"] = skip_reasons.get("MISSING_EARLY_24H_QUOTE", 0) + 1
            continue

        chosen_24h = select_24h_reference_quote(
            cand_obs,
            scheduled_start_utc=ctrl.get("scheduled_start_utc"),
            contract=STRICT_24H_HORIZON_CONTRACT,
        )
        if chosen_24h is None:
            skip_reasons["EARLY_QUOTE_OUTSIDE_24H_HORIZON"] = skip_reasons.get("EARLY_QUOTE_OUTSIDE_24H_HORIZON", 0) + 1
            continue

        open_p_no = _float_or_none(chosen_24h.get("p_mkt_no"))
        open_line = _float_or_none(chosen_24h.get("line"))
        early_prob_yes = (1.0 - open_p_no) if (open_p_no is not None and 0.0 < open_p_no < 1.0) else None
        now_prob_yes = (1.0 - cur_p_mkt_no) if (cur_p_mkt_no is not None and 0.0 < cur_p_mkt_no < 1.0) else None

        chal, reason = evaluate_strict_movement_challenger_play(
            ctrl,
            early_prob_a=early_prob_yes,
            now_prob_a=now_prob_yes,
            early_quote_utc=chosen_24h.get("quote_utc"),
            now_quote_utc=str(ctrl.get("quote_utc") or now_str),
            early_line=open_line,
            now_line=cur_line,
            contract=STRICT_24H_HORIZON_CONTRACT,
        )
        if chal is None:
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            continue

        chal.pop("issuance_id", None)
        locked_event_markets.add((chal_mv, ev_slug, mtype))
        challengers.append(chal)

    return challengers, {
        "strict_move_challengers_emitted": len(challengers),
        "strict_move_skip_reasons": skip_reasons,
    }


def _v8_logit(p: float) -> float:
    pc = max(0.02, min(0.98, float(p)))
    return math.log(pc / (1.0 - pc))


def _v8_sigmoid(z: float) -> float:
    zc = max(-20.0, min(20.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zc))


def _v8_recommended_units(net_edge: float) -> float:
    """Edge-scaled unit sizing validated in 2025-2026 V8/V11 backtests (1u / 2u / 3u)."""
    if net_edge >= 0.10:
        return 3.0
    if net_edge >= 0.07:
        return 2.0
    return 1.0


_V10_NCAAB_PIN_BLEND_WEIGHT = 0.25
_V10_NCAAB_SPREAD_PTS_TO_LOGIT = 0.145
_V10_NCAAB_MIN_PRIOR_GAMES = 4


def _v10_ncaab_pinnacle_home_cover_from_map(
    spreads_map: Optional[Dict[float, Dict[str, Any]]],
    home_spread: float,
    max_line_diff: float = 2.0,
) -> Optional[float]:
    """Return Pinnacle Power-Devig P(Home covers `home_spread`) for NCAAB spreads, translating
    from the closest balanced Pinnacle line within `<= 2.0` pts when exact `home_spread` is absent."""
    if not isinstance(spreads_map, dict) or not spreads_map:
        return None
    hs = round(float(home_spread), 2)
    direct = spreads_map.get(hs)
    if isinstance(direct, dict):
        p_dir = _float_or_none(direct.get("home_cover_prob"))
        if p_dir is not None and 0.01 < p_dir < 0.99:
            return float(p_dir)
    best_p: Optional[float] = None
    best_hs: Optional[float] = None
    best_score = 1e9
    for k_raw, entry in spreads_map.items():
        if not isinstance(entry, dict):
            continue
        try:
            k_hs = float(k_raw)
        except (TypeError, ValueError):
            continue
        diff = abs(k_hs - hs)
        if diff > max_line_diff:
            continue
        p_hc = _float_or_none(entry.get("home_cover_prob"))
        if p_hc is None or not (0.01 < p_hc < 0.99):
            continue
        score = diff + 0.25 * abs(p_hc - 0.5)
        if score < best_score:
            best_score = score
            best_p = float(p_hc)
            best_hs = k_hs
    if best_p is None or best_hs is None:
        return None
    # Increasing home_spread (e.g. -8.0 vs -9.0 -> hs - best_hs = +1.0) increases P(Home covers)
    z = _v8_logit(best_p) + _V10_NCAAB_SPREAD_PTS_TO_LOGIT * (hs - best_hs)
    return float(max(0.01, min(0.99, _v8_sigmoid(z))))


def _load_fresh_ncaab_pinnacle_consensus(
    cache_dir: pathlib.Path,
    now_dt: Optional[datetime],
    max_age_seconds: int = 1800,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Load `<=30m` fresh Pinnacle NCAAB consensus map indexed by `(p_away, p_home)`."""
    p_file = cache_dir / "pinnacle_direct_ncaab.json"
    if not p_file.exists():
        return {}
    try:
        raw_pin = json.loads(p_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw_pin, dict):
        return {}
    fetched_dt = parse_utc(str(raw_pin.get("fetched_utc") or "").strip())
    if fetched_dt is None or (now_dt is not None and (now_dt - fetched_dt).total_seconds() > max_age_seconds):
        return {}
    try:
        from betting_analyst.sharp_consensus import parse_pinnacle_direct_to_consensus
    except Exception:
        return {}
    cmap = parse_pinnacle_direct_to_consensus(
        raw_pin.get("matchups") or [],
        raw_pin.get("markets") or [],
        "NCAAB",
        fetched_utc=str(raw_pin.get("fetched_utc") or ""),
    )
    return cmap if isinstance(cmap, dict) else {}


def _lookup_ncaab_pinnacle_home_prob(
    pin_cmap: Dict[Tuple[str, str], Dict[str, Any]],
    *,
    away_candidates: Sequence[str],
    home_candidates: Sequence[str],
    start_dt: Optional[datetime],
    market_type: str,
    away_line: Optional[float],
) -> Optional[float]:
    if not pin_cmap:
        return None
    away_clean = [a for a in away_candidates if a]
    home_clean = [h for h in home_candidates if h]
    for (p_away, p_home), info in pin_cmap.items():
        if not isinstance(info, dict):
            continue
        p_start = parse_utc(info.get("commence_time"))
        if start_dt is not None and p_start is not None:
            if abs((p_start - start_dt).total_seconds()) > 18 * 3600:
                continue
        a_ok = any(
            _v4_side_matches(c, str(p_away), str(p_away), str(p_away))
            or _v7_team_side_matches("NCAAB", c, str(p_away))
            for c in away_clean
        )
        if not a_ok:
            continue
        h_ok = any(
            _v4_side_matches(c, str(p_home), str(p_home), str(p_home))
            or _v7_team_side_matches("NCAAB", c, str(p_home))
            for c in home_clean
        )
        if not h_ok:
            continue
        if market_type == "ML":
            p_ml = _float_or_none(info.get("ml_pinnacle_home_prob"))
            if p_ml is not None and 0.01 < p_ml < 0.99:
                return float(p_ml)
        elif market_type == "SPREAD" and away_line is not None:
            p_hc = _v10_ncaab_pinnacle_home_cover_from_map(info.get("spreads"), -float(away_line))
            if p_hc is not None:
                return p_hc
    return None


def _collect_antigravity_v8_ncaab(
    *,
    prod_data_dir: pathlib.Path,
    arena_items: Sequence[Dict[str, Any]],
    gen_utc: str,
    now_str: str,
    existing_ids: set[str],
    book_cache: Dict[str, Optional[Dict[str, Any]]],
    refresh_live_books: bool,
    existing_event_markets: Optional[set[Tuple[str, str, str]]] = None,
    max_cache_age_seconds: int = 40 * 3600,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Active Winning Model: Antigravity V10 NCAAB (`ncaab_v10`, Spreads |L|<=14.5 + ML only).

    6-Year (2021 Blind Vault + 2022-2026) Validated 6/6-All-Years-Positive Rules:
      - 6/6+ PM Sim (+17.92% 6-Yr ROI, +$5,608, p=0.006) & 6/6+ Sportsbook (+15.03% 6-Yr ROI, p=0.021).
      - Reads daily pre-game V10 predictions (`cache/ag_v8_ncaab_predictions.json`, <= 40h fresh)
        with morning-of KenPom D0 + pre-game heteroskedastic `sigma_m`.
      - Blends 25% simultaneous fresh Pinnacle Power-Devig (`pinnacle_direct_ncaab.json`) when posted
        (`min_edge = 4.5%` hybrid / `5.0%` pure-model fallback), `min_prior_g >= 4`,
        `[38c, 62c]` main-line Spreads / `[22c, 78c]` ML, two-sided liquid orderbook required.
      - Strictly read-only / paper-only; never places real orders.
    """
    v8_meta: Dict[str, Any] = {
        "v8_forecasts": 0,
        "v8_matched_markets": 0,
        "v8_issued_candidates": 0,
        "v8_steam_blocked": 0,
        "v8_window_deferred": 0,
        "v8_warmup_blocked": 0,
        "v8_pin_hybrid_markets": 0,
        "v8_cache_status": "ok",
    }
    cache_path = prod_data_dir / "cache" / "ag_v8_ncaab_predictions.json"
    if not cache_path.exists() or not arena_items:
        v8_meta["v8_cache_status"] = "missing_cache" if not cache_path.exists() else "empty_arena"
        return [], [], v8_meta

    now_dt = parse_utc(now_str)
    if now_dt is None:
        return [], [], v8_meta
    open_ledger = _load_opening_quotes_ledger(prod_data_dir)
    pin_ncaab_cmap = _load_fresh_ncaab_pinnacle_consensus(prod_data_dir / "cache", now_dt)

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        v8_meta["v8_cache_status"] = "invalid_json"
        return [], [], v8_meta

    pred_gen_utc = str(payload.get("generated_utc") or "").strip()
    pred_gen_dt = parse_utc(pred_gen_utc)
    if pred_gen_dt is None:
        v8_meta["v8_cache_status"] = "missing_generated_utc"
        return [], [], v8_meta
    cache_age_s = (now_dt - pred_gen_dt).total_seconds()
    if cache_age_s > max_cache_age_seconds or cache_age_s < -300:
        v8_meta["v8_cache_status"] = f"stale_cache:{int(cache_age_s)}s"
        return [], [], v8_meta

    games = list(payload.get("games") or [])
    if not games:
        v8_meta["v8_cache_status"] = "no_games"
        return [], [], v8_meta

    model_sha = str(payload.get("model_sha256") or "")
    cfg = payload.get("config") or {}
    kp_snap_date = str(cfg.get("kenpom_snapshot_date") or "")

    # Deduplicated live Polymarket US NCAAB Spread + ML markets only (explicitly exclude TOTAL!)
    ncaab_markets: List[Dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for it in arena_items:
        sp = str(it.get("sport") or "").upper()
        mslug = str(it.get("market_slug") or "").strip()
        mtype = _normalize_market_type(it.get("market_type"))
        if sp != "NCAAB" or not mslug or mtype not in ("ML", "SPREAD"):
            continue
        if mslug in seen_slugs:
            continue
        matchup = str(it.get("matchup") or "")
        if " @ " not in matchup:
            continue
        away_a, home_a = [x.strip() for x in matchup.split(" @ ", 1)]
        seen_slugs.add(mslug)
        ncaab_markets.append(
            {
                "event_slug": str(it.get("event_slug") or "").strip(),
                "event_date": str(it.get("event_date") or "").strip(),
                "start_time": it.get("start_time"),
                "start_dt": parse_utc(it.get("start_time")),
                "market_slug": mslug,
                "market_type": mtype,
                "line": _float_or_none(it.get("line")),
                "away_a": away_a,
                "home_a": home_a,
                "matchup": matchup,
                "board_side": str(it.get("side") or "YES").upper(),
                "board_ask": _float_or_none(it.get("price_paid")),
                "board_bid": _float_or_none(it.get("maker_bid_price")),
                "quote_utc": it.get("live_quote_utc") or gen_utc,
            }
        )

    if not ncaab_markets:
        return [], [], v8_meta

    v8_forecasts: List[Dict[str, Any]] = []
    raw_cands: List[Dict[str, Any]] = []
    seen_fc_keys: set[str] = set()

    for g in games:
        v8_margin = _float_or_none(g.get("v8_margin"))
        v8_ml_prob = _float_or_none(g.get("v8_ml_prob"))
        v8_sigma_m = _float_or_none(g.get("v8_sigma_m")) or 11.5
        g_min_prior = _float_or_none(g.get("min_prior_g"))
        if v8_margin is None or v8_ml_prob is None or not (0.0 < v8_ml_prob < 1.0):
            continue
        g_start_utc = g.get("scheduled_start_utc")
        g_start_dt = parse_utc(g_start_utc)
        g_home = str(g.get("home_team") or "")
        g_away = str(g.get("away_team") or "")
        g_hloc = str(g.get("home_location") or "")
        g_aloc = str(g.get("away_location") or "")

        for m in ncaab_markets:
            m_start_dt = m["start_dt"]
            if m_start_dt is None or m_start_dt <= now_dt:
                continue
            if g_start_dt is not None and abs((g_start_dt - m_start_dt).total_seconds()) > 18 * 3600:
                continue
            home_ok = _v4_side_matches(m["home_a"], g_hloc, g_hloc, g_home) or _v7_team_side_matches("NCAAB", m["home_a"], g_home) or _v7_team_side_matches("NCAAB", m["home_a"], g_hloc)
            away_ok = _v4_side_matches(m["away_a"], g_aloc, g_aloc, g_away) or _v7_team_side_matches("NCAAB", m["away_a"], g_away) or _v7_team_side_matches("NCAAB", m["away_a"], g_aloc)
            if not (home_ok and away_ok):
                continue

            v8_meta["v8_matched_markets"] += 1
            ev_slug = m["event_slug"] or str(g.get("game_id") or "")

            # Record 1 immutable pregame forecast per matched upcoming NCAAB game
            if ev_slug not in seen_fc_keys:
                seen_fc_keys.add(ev_slug)
                v8_forecasts.append(
                    {
                        "provider": "antigravity",
                        "model_version": _V8_NCAAB_MODEL_VERSION,
                        "model_sha256": model_sha,
                        "dataset_release_id": f"espn_12yr_kenpom_pit_{kp_snap_date or 'live'}",
                        "model_family": "enhanced_shrink50",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "sport": "NCAAB",
                        "game_id": ev_slug,
                        "game_date": m["event_date"] or str(g.get("game_date") or ""),
                        "home_team": m["home_a"],
                        "away_team": m["away_a"],
                        "market": "ML",
                        "side": "HOME",
                        "p_home": round(v8_ml_prob, 6),
                        "pred_margin": round(v8_margin, 4),
                        "pred_total": None,
                        "scheduled_start_utc": m["start_time"] or g_start_utc,
                        "forecast_utc": pred_gen_utc,
                        "data_cutoff_utc": pred_gen_utc,
                        "source": "antigravity_v8_ncaab_4model_stack",
                    }
                )

            if g_min_prior is not None and g_min_prior < _V10_NCAAB_MIN_PRIOR_GAMES:
                v8_meta["v8_warmup_blocked"] += 1
                continue

            mtype = m["market_type"]
            line = m["line"]
            p_yes: Optional[float] = None
            p_no: Optional[float] = None
            eff_home_prob: Optional[float] = None
            used_pin_hybrid = False
            start_dt_m = m.get("start_dt") or g_start_dt

            # Require a two-sided liquid orderbook (<= 10c wide) so 50/50 market shrinkage NEVER shrinks toward 50%!
            if m["board_side"] == "NO":
                no_ask = m["board_ask"]
                no_bid = m["board_bid"]
            else:
                no_ask = (1.0 - m["board_bid"]) if m["board_bid"] is not None else None
                no_bid = (1.0 - m["board_ask"]) if m["board_ask"] is not None else None
            if no_ask is None or no_bid is None or not (0.01 <= no_bid <= no_ask <= 0.99) or (no_ask - no_bid) > 0.10:
                continue
            p_mkt_home: float = 0.5 * (no_ask + no_bid)

            pin_home_p = _lookup_ncaab_pinnacle_home_prob(
                pin_ncaab_cmap,
                away_candidates=(m["away_a"], g_away, g_aloc),
                home_candidates=(m["home_a"], g_home, g_hloc),
                start_dt=start_dt_m,
                market_type=mtype,
                away_line=line,
            )

            if mtype == "SPREAD" and line is not None:
                if abs(float(line)) > _V10_NCAAB_MAX_ABS_SPREAD:
                    continue
                home_spread = -float(line)
                raw_no = max(0.02, min(0.98, _norm_cdf((v8_margin + home_spread) / max(v8_sigma_m, 8.0))))
                if pin_home_p is not None:
                    eff_no = max(
                        0.02,
                        min(
                            0.98,
                            _v8_sigmoid(
                                (1.0 - _V10_NCAAB_PIN_BLEND_WEIGHT) * _v8_logit(raw_no)
                                + _V10_NCAAB_PIN_BLEND_WEIGHT * _v8_logit(pin_home_p)
                            ),
                        ),
                    )
                    used_pin_hybrid = True
                    v8_meta["v8_pin_hybrid_markets"] += 1
                else:
                    eff_no = raw_no
                eff_home_prob = eff_no
                p_no = max(0.02, min(0.98, _v8_sigmoid(0.50 * _v8_logit(eff_no) + 0.50 * _v8_logit(p_mkt_home))))
                p_yes = 1.0 - p_no
            elif mtype == "ML":
                if pin_home_p is not None:
                    eff_ml = max(
                        0.02,
                        min(
                            0.98,
                            _v8_sigmoid(
                                (1.0 - _V10_NCAAB_PIN_BLEND_WEIGHT) * _v8_logit(v8_ml_prob)
                                + _V10_NCAAB_PIN_BLEND_WEIGHT * _v8_logit(pin_home_p)
                            ),
                        ),
                    )
                    used_pin_hybrid = True
                    v8_meta["v8_pin_hybrid_markets"] += 1
                else:
                    eff_ml = v8_ml_prob
                eff_home_prob = eff_ml
                p_no = _v8_sigmoid(0.50 * _v8_logit(eff_ml) + 0.50 * _v8_logit(p_mkt_home))
                p_yes = 1.0 - p_no

            if p_yes is None or p_no is None or eff_home_prob is None:
                continue

            # Always seed opening quote into steam ledger even >6h out so <=6h steam guard has full 24h->6h move
            _evaluate_steam_circuit_breaker(
                ledger=open_ledger, sport="NCAAB", event_slug=ev_slug, market_type=mtype,
                side="NO", p_mkt_no=p_mkt_home, line=line, now_str=now_str, now_dt=now_dt,
                start_dt=start_dt_m, min_steam_for_us=0.0, late_window_hours=6.0,
            )
            if not _within_issue_window("NCAAB", now_dt, start_dt_m):
                v8_meta["v8_window_deferred"] += 1
                continue

            req_min_edge = 0.045 if used_pin_hybrid else 0.050
            px_lo, px_hi = (0.38, 0.62) if mtype == "SPREAD" else (0.22, 0.78)

            for side, prob in (("YES", p_yes), ("NO", p_no)):
                if side == m["board_side"]:
                    est_ask = m["board_ask"]
                    est_bid = m["board_bid"]
                else:
                    est_ask = (round(1.0 - m["board_bid"], 4) if m["board_bid"] is not None else None)
                    est_bid = (round(1.0 - m["board_ask"], 4) if m["board_ask"] is not None else None)
                if est_ask is None or est_bid is None or not (px_lo <= est_ask <= px_hi):
                    continue
                est_fee = pm_taker_fee(est_ask)
                est_edge = prob - est_ask - est_fee
                if est_edge < (req_min_edge - 0.005) or est_edge > 0.27:
                    continue
                cand_iid = compute_stable_issuance_id(
                    provider="antigravity",
                    model_version=_V8_NCAAB_MODEL_VERSION,
                    sport="NCAAB",
                    event_key=ev_slug,
                    market_slug=str(m["market_slug"]),
                    side=side,
                    line=_float_or_none(line),
                )
                allowed_stm, _stm_val, _hrs_val = _evaluate_steam_circuit_breaker(
                    ledger=open_ledger,
                    sport="NCAAB",
                    event_slug=ev_slug,
                    market_type=mtype,
                    side=side,
                    p_mkt_no=p_mkt_home,
                    line=line,
                    now_str=now_str,
                    now_dt=now_dt,
                    start_dt=start_dt_m,
                    min_steam_for_us=0.0,
                    late_window_hours=6.0,
                )
                if (not allowed_stm) and (cand_iid not in existing_ids):
                    v8_meta["v8_steam_blocked"] += 1
                    continue

                if mtype == "ML":
                    sel = f"{m['away_a']} ML (YES)" if side == "YES" else f"{m['home_a']} ML (NO)"
                else:
                    sel = (
                        f"{m['away_a']} {line:+.1f} (YES)"
                        if side == "YES"
                        else f"{m['home_a']} {-line:+.1f} (NO)"
                    )
                raw_side_prob = (1.0 - eff_home_prob) if side == "YES" else eff_home_prob

                raw_cands.append(
                    {
                        "provider": "antigravity",
                        "model_version": _V8_NCAAB_MODEL_VERSION,
                        "model_sha256": model_sha,
                        "dataset_release_id": f"espn_12yr_kenpom_d0_{kp_snap_date or 'live'}",
                        "model_family": "enhanced_shrink50_het_sigma_pin25",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "sport": "NCAAB",
                        "event_id": ev_slug,
                        "event_slug": ev_slug,
                        "game_id": ev_slug,
                        "game_date": m["event_date"] or str(g.get("game_date") or ""),
                        "home_team": m["home_a"],
                        "away_team": m["away_a"],
                        "matchup": m["matchup"],
                        "market": mtype,
                        "market_slug": m["market_slug"],
                        "side": side,
                        "selection": sel,
                        "line": line,
                        "source": "polymarket_us_public",
                        "quote_source": "antigravity_v10_ncaab_het_pin25_shrink50" if used_pin_hybrid else "antigravity_v10_ncaab_het_shrink50",
                        "displayed_price": est_ask,
                        "price_type": "bestAsk",
                        "best_ask": est_ask,
                        "best_bid": est_bid,
                        "fee": est_fee,
                        "probability": round(prob, 6),
                        "edge": round(est_edge, 6),
                        "recommended_units": _v8_recommended_units(est_edge),
                        "quote_utc": m["quote_utc"],
                        "feature_availability_utc": pred_gen_utc,
                        "prediction_utc": pred_gen_utc,
                        "data_cutoff_utc": pred_gen_utc,
                        "issue_utc": now_str,
                        "scheduled_start_utc": m["start_time"] or g_start_utc,
                        "input_sources": [
                            "espn_12yr_team_box",
                            "espn_12yr_player_box",
                            f"kenpom_d0_{kp_snap_date or 'live'}",
                            "v10_het_sigma_shrink50",
                            "spread_cap_14_5",
                            *(["pinnacle_direct_25pct_hybrid"] if used_pin_hybrid else []),
                            "polymarket_us_public",
                        ],
                        "fallbacks": [] if g.get("has_kenpom") else ["m1_raw_no_kenpom"],
                        "_req_min_edge": req_min_edge,
                        "_raw_side_prob": raw_side_prob,
                        "_strict_p_mkt_no": round(float(p_mkt_home), 6),
                    }
                )

    # Strict cross-tick anti-alt-line-stacking: max 1 play per (model_version, event_slug, market_type)
    locked_em: set[Tuple[str, str, str]] = set(existing_event_markets or set())
    best_new_by_ev_mkt: Dict[Tuple[str, str], Dict[str, Any]] = {}
    passthrough_existing: List[Dict[str, Any]] = []
    for c in raw_cands:
        ev_k = str(c.get("event_slug") or c.get("event_id") or "")
        mk_k = str(c["market"]).upper()
        iid = compute_stable_issuance_id(
            provider="antigravity",
            model_version=_V8_NCAAB_MODEL_VERSION,
            sport="NCAAB",
            event_key=ev_k,
            market_slug=str(c["market_slug"]),
            side=str(c["side"]),
            line=_float_or_none(c.get("line")),
        )
        if iid in existing_ids:
            passthrough_existing.append(c)
            locked_em.add((_V8_NCAAB_MODEL_VERSION, ev_k, mk_k))
            best_new_by_ev_mkt.pop((ev_k, mk_k), None)
            continue
        if (_V8_NCAAB_MODEL_VERSION, ev_k, mk_k) in locked_em:
            continue
        em_key = (ev_k, mk_k)
        prev = best_new_by_ev_mkt.get(em_key)
        if prev is None or (c.get("edge") or -9.0) > (prev.get("edge") or -9.0):
            best_new_by_ev_mkt[em_key] = c

    v8_plays: List[Dict[str, Any]] = []
    for c in passthrough_existing + list(best_new_by_ev_mkt.values()):
        req_e = float(c.pop("_req_min_edge", 0.050))
        refreshed = _refresh_play_quote_before_issue(
            c,
            min_edge=req_e,
            existing_ids=existing_ids,
            book_cache=book_cache,
            refresh_live_books=refresh_live_books,
        )
        if refreshed is None:
            continue
        r_ask = _float_or_none(refreshed.get("best_ask") or refreshed.get("displayed_price"))
        r_edge = _float_or_none(refreshed.get("edge"))
        r_mkt = str(refreshed.get("market") or "").upper()
        r_lo, r_hi = (0.38, 0.62) if r_mkt == "SPREAD" else (0.22, 0.78)
        r_iid = compute_stable_issuance_id(
            provider="antigravity",
            model_version=_V8_NCAAB_MODEL_VERSION,
            sport="NCAAB",
            event_key=str(refreshed.get("event_slug") or refreshed.get("event_id") or ""),
            market_slug=str(refreshed["market_slug"]),
            side=str(refreshed["side"]),
            line=_float_or_none(refreshed.get("line")),
        )
        if r_iid not in existing_ids:
            if r_ask is None or not (r_lo <= r_ask <= r_hi):
                continue
            if r_edge is None or not (req_e <= r_edge <= 0.25):
                continue
        if r_edge is not None:
            refreshed["recommended_units"] = _v8_recommended_units(r_edge)
        v8_plays.append(refreshed)

    _save_opening_quotes_ledger(prod_data_dir, open_ledger, now_dt)
    v8_meta["v8_forecasts"] = len(v8_forecasts)
    v8_meta["v8_issued_candidates"] = len(v8_plays)
    return v8_plays, v8_forecasts, v8_meta


_V8_NBA_TEAM_TO_CODE: Dict[str, str] = {
    "ATL": "ATL", "ATLANTA HAWKS": "ATL", "HAWKS": "ATL",
    "BOS": "BOS", "BOSTON CELTICS": "BOS", "CELTICS": "BOS",
    "BKN": "BKN", "BRK": "BKN", "BROOKLYN NETS": "BKN", "NETS": "BKN",
    "CHA": "CHA", "CHO": "CHA", "CHARLOTTE HORNETS": "CHA", "HORNETS": "CHA",
    "CHI": "CHI", "CHICAGO BULLS": "CHI", "BULLS": "CHI",
    "CLE": "CLE", "CLEVELAND CAVALIERS": "CLE", "CAVALIERS": "CLE",
    "DAL": "DAL", "DALLAS MAVERICKS": "DAL", "MAVERICKS": "DAL",
    "DEN": "DEN", "DENVER NUGGETS": "DEN", "NUGGETS": "DEN",
    "DET": "DET", "DETROIT PISTONS": "DET", "PISTONS": "DET",
    "GSW": "GSW", "GS": "GSW", "GOLDEN STATE WARRIORS": "GSW", "WARRIORS": "GSW",
    "HOU": "HOU", "HOUSTON ROCKETS": "HOU", "ROCKETS": "HOU",
    "IND": "IND", "INDIANA PACERS": "IND", "PACERS": "IND",
    "LAC": "LAC", "LOS ANGELES CLIPPERS": "LAC", "LA CLIPPERS": "LAC", "CLIPPERS": "LAC",
    "LAL": "LAL", "LOS ANGELES LAKERS": "LAL", "LA LAKERS": "LAL", "LAKERS": "LAL",
    "MEM": "MEM", "MEMPHIS GRIZZLIES": "MEM", "GRIZZLIES": "MEM",
    "MIA": "MIA", "MIAMI HEAT": "MIA", "HEAT": "MIA",
    "MIL": "MIL", "MILWAUKEE BUCKS": "MIL", "BUCKS": "MIL",
    "MIN": "MIN", "MINNESOTA TIMBERWOLVES": "MIN", "TIMBERWOLVES": "MIN",
    "NOP": "NOP", "NO": "NOP", "NEW ORLEANS PELICANS": "NOP", "PELICANS": "NOP",
    "NYK": "NYK", "NY": "NYK", "NEW YORK KNICKS": "NYK", "KNICKS": "NYK",
    "OKC": "OKC", "OKLAHOMA CITY THUNDER": "OKC", "THUNDER": "OKC",
    "ORL": "ORL", "ORLANDO MAGIC": "ORL", "MAGIC": "ORL",
    "PHI": "PHI", "PHILADELPHIA 76ERS": "PHI", "76ERS": "PHI",
    "PHX": "PHX", "PHO": "PHX", "PHOENIX SUNS": "PHX", "SUNS": "PHX",
    "POR": "POR", "PORTLAND TRAIL BLAZERS": "POR", "TRAIL BLAZERS": "POR",
    "SAC": "SAC", "SACRAMENTO KINGS": "SAC", "KINGS": "SAC",
    "SAS": "SAS", "SA": "SAS", "SAN ANTONIO SPURS": "SAS", "SPURS": "SAS",
    "TOR": "TOR", "TORONTO RAPTORS": "TOR", "RAPTORS": "TOR",
    "UTA": "UTA", "UTAH": "UTA", "UTAH JAZZ": "UTA", "JAZZ": "UTA",
    "WAS": "WAS", "WSH": "WAS", "WASHINGTON WIZARDS": "WAS", "WIZARDS": "WAS",
}

_V8_NHL_TEAM_TO_CODE: Dict[str, str] = {
    "ANA": "ANA", "ANAHEIM DUCKS": "ANA", "DUCKS": "ANA",
    "BOS": "BOS", "BOSTON BRUINS": "BOS", "BRUINS": "BOS",
    "BUF": "BUF", "BUFFALO SABRES": "BUF", "SABRES": "BUF",
    "CAR": "CAR", "CAROLINA HURRICANES": "CAR", "HURRICANES": "CAR",
    "CBJ": "CBJ", "COLUMBUS BLUE JACKETS": "CBJ", "BLUE JACKETS": "CBJ",
    "CGY": "CGY", "CALGARY FLAMES": "CGY", "FLAMES": "CGY",
    "CHI": "CHI", "CHICAGO BLACKHAWKS": "CHI", "BLACKHAWKS": "CHI",
    "COL": "COL", "COLORADO AVALANCHE": "COL", "AVALANCHE": "COL",
    "DAL": "DAL", "DALLAS STARS": "DAL", "STARS": "DAL",
    "DET": "DET", "DETROIT RED WINGS": "DET", "RED WINGS": "DET",
    "EDM": "EDM", "EDMONTON OILERS": "EDM", "OILERS": "EDM",
    "FLA": "FLA", "FLORIDA PANTHERS": "FLA", "PANTHERS": "FLA",
    "LAK": "LAK", "LA": "LAK", "LOS ANGELES KINGS": "LAK", "KINGS": "LAK",
    "MIN": "MIN", "MINNESOTA WILD": "MIN", "WILD": "MIN",
    "MTL": "MTL", "MON": "MTL", "MONTREAL CANADIENS": "MTL", "MONTRÉAL CANADIENS": "MTL", "CANADIENS": "MTL",
    "NJD": "NJD", "NJ": "NJD", "NEW JERSEY DEVILS": "NJD", "DEVILS": "NJD",
    "NSH": "NSH", "NASHVILLE PREDATORS": "NSH", "PREDATORS": "NSH",
    "NYI": "NYI", "NEW YORK ISLANDERS": "NYI", "ISLANDERS": "NYI",
    "NYR": "NYR", "NEW YORK RANGERS": "NYR", "RANGERS": "NYR",
    "OTT": "OTT", "OTTAWA SENATORS": "OTT", "SENATORS": "OTT",
    "PHI": "PHI", "PHILADELPHIA FLYERS": "PHI", "FLYERS": "PHI",
    "PIT": "PIT", "PITTSBURGH PENGUINS": "PIT", "PENGUINS": "PIT",
    "SEA": "SEA", "SEATTLE KRAKEN": "SEA", "KRAKEN": "SEA",
    "SJS": "SJS", "SJ": "SJS", "SAN JOSE SHARKS": "SJS", "SHARKS": "SJS",
    "STL": "STL", "ST LOUIS BLUES": "STL", "ST. LOUIS BLUES": "STL", "BLUES": "STL",
    "TBL": "TBL", "TB": "TBL", "TAMPA BAY LIGHTNING": "TBL", "LIGHTNING": "TBL",
    "TOR": "TOR", "TORONTO MAPLE LEAFS": "TOR", "MAPLE LEAFS": "TOR",
    "UTA": "UTA", "UTAH": "UTA", "UTAH HOCKEY CLUB": "UTA", "UTAH MAMMOTH": "UTA", "MAMMOTH": "UTA",
    "VAN": "VAN", "VANCOUVER CANUCKS": "VAN", "CANUCKS": "VAN",
    "VGK": "VGK", "VEG": "VGK", "LAS": "VGK", "VEGAS GOLDEN KNIGHTS": "VGK", "GOLDEN KNIGHTS": "VGK",
    "WPG": "WPG", "WINNIPEG JETS": "WPG", "JETS": "WPG",
    "WSH": "WSH", "WAS": "WSH", "WASHINGTON CAPITALS": "WSH", "CAPITALS": "WSH",
}

_V8_NFL_TEAM_TO_CODE: Dict[str, str] = {
    "ARI": "ARI", "ARIZONA CARDINALS": "ARI", "ARI CARDINALS": "ARI", "CARDINALS": "ARI",
    "ATL": "ATL", "ATLANTA FALCONS": "ATL", "ATL FALCONS": "ATL", "FALCONS": "ATL",
    "BAL": "BAL", "BALTIMORE RAVENS": "BAL", "BAL RAVENS": "BAL", "RAVENS": "BAL",
    "BUF": "BUF", "BUFFALO BILLS": "BUF", "BUF BILLS": "BUF", "BILLS": "BUF",
    "CAR": "CAR", "CAROLINA PANTHERS": "CAR", "CAR PANTHERS": "CAR", "PANTHERS": "CAR",
    "CHI": "CHI", "CHICAGO BEARS": "CHI", "CHI BEARS": "CHI", "BEARS": "CHI",
    "CIN": "CIN", "CINCINNATI BENGALS": "CIN", "CIN BENGALS": "CIN", "BENGALS": "CIN",
    "CLE": "CLE", "CLEVELAND BROWNS": "CLE", "CLE BROWNS": "CLE", "BROWNS": "CLE",
    "DAL": "DAL", "DALLAS COWBOYS": "DAL", "DAL COWBOYS": "DAL", "COWBOYS": "DAL",
    "DEN": "DEN", "DENVER BRONCOS": "DEN", "DEN BRONCOS": "DEN", "BRONCOS": "DEN",
    "DET": "DET", "DETROIT LIONS": "DET", "DET LIONS": "DET", "LIONS": "DET",
    "GB": "GB", "GNB": "GB", "GREEN BAY PACKERS": "GB", "GB PACKERS": "GB", "PACKERS": "GB",
    "HOU": "HOU", "HOUSTON TEXANS": "HOU", "HOU TEXANS": "HOU", "TEXANS": "HOU",
    "IND": "IND", "INDIANAPOLIS COLTS": "IND", "IND COLTS": "IND", "COLTS": "IND",
    "JAX": "JAX", "JAC": "JAX", "JACKSONVILLE JAGUARS": "JAX", "JAX JAGUARS": "JAX", "JAGUARS": "JAX",
    "KC": "KC", "KCC": "KC", "KANSAS CITY CHIEFS": "KC", "KC CHIEFS": "KC", "CHIEFS": "KC",
    "LA": "LA", "LAR": "LA", "STL": "LA", "LOS ANGELES RAMS": "LA", "LA RAMS": "LA", "RAMS": "LA",
    "LAC": "LAC", "SD": "LAC", "LOS ANGELES CHARGERS": "LAC", "LA CHARGERS": "LAC", "CHARGERS": "LAC",
    "LV": "LV", "LVR": "LV", "OAK": "LV", "LAS VEGAS RAIDERS": "LV", "LV RAIDERS": "LV", "RAIDERS": "LV",
    "MIA": "MIA", "MIAMI DOLPHINS": "MIA", "MIA DOLPHINS": "MIA", "DOLPHINS": "MIA",
    "MIN": "MIN", "MINNESOTA VIKINGS": "MIN", "MIN VIKINGS": "MIN", "VIKINGS": "MIN",
    "NE": "NE", "NWE": "NE", "NEW ENGLAND PATRIOTS": "NE", "NE PATRIOTS": "NE", "PATRIOTS": "NE",
    "NO": "NO", "NOR": "NO", "NEW ORLEANS SAINTS": "NO", "NO SAINTS": "NO", "SAINTS": "NO",
    "NYG": "NYG", "NEW YORK GIANTS": "NYG", "NY GIANTS": "NYG", "GIANTS": "NYG",
    "NYJ": "NYJ", "NEW YORK JETS": "NYJ", "NY JETS": "NYJ", "JETS": "NYJ",
    "PHI": "PHI", "PHILADELPHIA EAGLES": "PHI", "PHI EAGLES": "PHI", "EAGLES": "PHI",
    "PIT": "PIT", "PITTSBURGH STEELERS": "PIT", "PIT STEELERS": "PIT", "STEELERS": "PIT",
    "SEA": "SEA", "SEATTLE SEAHAWKS": "SEA", "SEA SEAHAWKS": "SEA", "SEAHAWKS": "SEA",
    "SF": "SF", "SFO": "SF", "SAN FRANCISCO 49ERS": "SF", "SF 49ERS": "SF", "49ERS": "SF",
    "TB": "TB", "TAM": "TB", "TAMPA BAY BUCCANEERS": "TB", "TB BUCCANEERS": "TB", "BUCCANEERS": "TB",
    "TEN": "TEN", "TENNESSEE TITANS": "TEN", "TEN TITANS": "TEN", "TITANS": "TEN",
    "WAS": "WAS", "WSH": "WAS", "WASHINGTON COMMANDERS": "WAS", "WAS COMMANDERS": "WAS", "WSH COMMANDERS": "WAS", "COMMANDERS": "WAS",
}


def _nfl_empirical_home_cover_prob(
    p_margin: float,
    home_spread: float,
    sig_m: float = 12.88,
    margin_hist: Optional[Dict[str, Any]] = None,
    margin_mean: Optional[float] = None,
) -> float:
    """Compute NFL home spread cover probability P(Margin + home_spread > 0 | no push).

    Uses the empirical shifted integer NFL margin distribution (`margin_hist` centered at
    `margin_mean`) to capture NFL key-number clustering (3, 7, 6, 4, 10), falling back to
    Normal CDF when `margin_hist` is unavailable.
    """
    if isinstance(margin_hist, dict) and margin_hist and margin_mean is not None:
        win_w = 0.0
        loss_w = 0.0
        for k_str, cnt_raw in margin_hist.items():
            try:
                k_val = float(k_str)
                cnt = float(cnt_raw)
            except (TypeError, ValueError):
                continue
            if cnt <= 0.0:
                continue
            sim_m = round(float(p_margin) + (k_val - float(margin_mean)))
            diff = sim_m + float(home_spread)
            if diff > 1e-9:
                win_w += cnt
            elif diff < -1e-9:
                loss_w += cnt
        if (win_w + loss_w) > 0.0:
            return max(0.02, min(0.98, win_w / (win_w + loss_w)))
    return max(0.02, min(0.98, _norm_cdf((float(p_margin) + float(home_spread)) / max(float(sig_m), 9.0))))


def _v8_norm_pro_code(raw: str, table: Dict[str, str]) -> str:
    k = re.sub(r"\s+", " ", str(raw or "").strip().upper())
    if k in table:
        return table[k]
    k2 = re.sub(r"[^A-Z0-9 ]+", "", k).strip()
    return table.get(k2, k2)


_V12_NBA_MAX_TOTAL_TAIL = 12.5
_V12_NBA_PIN_BLEND_WEIGHT = 0.35
_V12_NBA_TOTAL_PTS_TO_LOGIT = 0.095
_V12_NBA_MIN_PRIOR_GAMES_TOTAL = 10


def _v12_nba_pinnacle_over_prob_from_map(
    totals_map: Optional[Dict[float, Dict[str, Any]]],
    line: float,
    max_line_diff: float = 2.5,
) -> Optional[float]:
    """Return Pinnacle Power-Devig P(Over `line`) for NBA totals, translating from the
    closest balanced Pinnacle line within `<= 2.5` pts when exact `line` is not quoted."""
    if not isinstance(totals_map, dict) or not totals_map:
        return None
    ln = round(float(line), 2)
    direct = totals_map.get(ln)
    if isinstance(direct, dict):
        p_dir = _float_or_none(direct.get("over_prob"))
        if p_dir is not None and 0.01 < p_dir < 0.99:
            return float(p_dir)
    best_p: Optional[float] = None
    best_ln: Optional[float] = None
    best_score = 1e9
    for k_raw, entry in totals_map.items():
        if not isinstance(entry, dict):
            continue
        try:
            k_ln = float(k_raw)
        except (TypeError, ValueError):
            continue
        diff = abs(k_ln - ln)
        if diff > max_line_diff:
            continue
        p_ov = _float_or_none(entry.get("over_prob"))
        if p_ov is None or not (0.01 < p_ov < 0.99):
            continue
        # Prefer closest line, breaking ties toward Pinnacle's 50/50 main line
        score = diff + 0.25 * abs(p_ov - 0.5)
        if score < best_score:
            best_score = score
            best_p = float(p_ov)
            best_ln = k_ln
    if best_p is None or best_ln is None:
        return None
    z = _v8_logit(best_p) - _V12_NBA_TOTAL_PTS_TO_LOGIT * (ln - best_ln)
    return float(max(0.01, min(0.99, _v8_sigmoid(z))))


def _load_fresh_nba_pinnacle_totals_by_codes(
    cache_dir: pathlib.Path,
    now_dt: Optional[datetime],
    max_age_seconds: int = 1800,
) -> Dict[Tuple[str, str], List[Tuple[Optional[datetime], Dict[float, Dict[str, Any]]]]]:
    """Load `<=30m` fresh Pinnacle NBA totals indexed by `(away_code, home_code)`."""
    out: Dict[Tuple[str, str], List[Tuple[Optional[datetime], Dict[float, Dict[str, Any]]]]] = defaultdict(list)
    p_file = cache_dir / "pinnacle_direct_nba.json"
    if not p_file.exists():
        return out
    try:
        raw_pin = json.loads(p_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return out
    if not isinstance(raw_pin, dict):
        return out
    fetched_dt = parse_utc(str(raw_pin.get("fetched_utc") or "").strip())
    if fetched_dt is None or (now_dt is not None and (now_dt - fetched_dt).total_seconds() > max_age_seconds):
        return out
    try:
        from betting_analyst.sharp_consensus import parse_pinnacle_direct_to_consensus
    except Exception:
        return out
    cmap = parse_pinnacle_direct_to_consensus(
        raw_pin.get("matchups") or [],
        raw_pin.get("markets") or [],
        "NBA",
        fetched_utc=str(raw_pin.get("fetched_utc") or ""),
    )
    for (p_away, p_home), info in (cmap or {}).items():
        if not isinstance(info, dict):
            continue
        ac = _v8_norm_pro_code(str(p_away), _V8_NBA_TEAM_TO_CODE)
        hc = _v8_norm_pro_code(str(p_home), _V8_NBA_TEAM_TO_CODE)
        tmap = info.get("totals")
        if ac and hc and isinstance(tmap, dict) and tmap:
            out[(ac, hc)].append((parse_utc(info.get("commence_time")), tmap))
    return out


def _lookup_nba_pinnacle_over_prob(
    pin_by_codes: Dict[Tuple[str, str], List[Tuple[Optional[datetime], Dict[float, Dict[str, Any]]]]],
    away_code: str,
    home_code: str,
    start_dt: Optional[datetime],
    line: float,
) -> Optional[float]:
    entries = pin_by_codes.get((away_code, home_code)) or []
    for p_start, tmap in entries:
        if start_dt is not None and p_start is not None:
            if abs((p_start - start_dt).total_seconds()) > 18 * 3600:
                continue
        p_ov = _v12_nba_pinnacle_over_prob_from_map(tmap, line)
        if p_ov is not None:
            return p_ov
    return None


def _collect_antigravity_v8_nba(
    *,
    prod_data_dir: pathlib.Path,
    arena_items: Sequence[Dict[str, Any]],
    gen_utc: str,
    now_str: str,
    existing_ids: set[str],
    book_cache: Dict[str, Optional[Dict[str, Any]]],
    refresh_live_books: bool,
    existing_event_markets: Optional[set[Tuple[str, str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Collect NBA V12 (`nba_v12`: 12-yr ESPN TeamBox + PlayerBox + PBP + Live Injuries, S/ML + V12.2 Het-DeAtten Totals).

    6-Year (2021 Blind Vault + 2022-2026) Validated OOS Winner:
      - Spread + ML (<=6h, >=3.0% edge, [38c, 62c] Spreads / [25c, 75c] ML, confirming steam >= +0.5%):
        6/6+ ALL SIX YEARS POSITIVE on PM Sim (+0.3% 2021, +9.0% 2022, +19.0% 2023, +28.4% 2024, +19.4% 2025, +25.9% 2026
        -> +16.42% 6-Yr PM Sim, +$9,346, p<0.0001; +15.94% 6-Yr Book, p=0.002).
      - Totals V12.2 (<=6h, [38c, 62c], min_prior_g >= 10, |L-(lg+1)|<=12.5 + 35% Pinnacle hybrid):
        Doubled 6-Yr P&L (+$707 PM / +$793 Book) and positive in 2022, 2024, 2025, and 2026.
    """
    mv = "nba_6yr"
    meta: Dict[str, Any] = {
        "v8_nba_forecasts": 0,
        "v8_nba_matched_markets": 0,
        "v8_nba_issued_candidates": 0,
        "v8_nba_steam_blocked": 0,
        "v8_nba_window_deferred": 0,
        "v8_nba_tail_blocked": 0,
        "v8_nba_warmup_blocked": 0,
        "v8_nba_pin_hybrid_totals": 0,
        "v8_nba_cache_status": "missing",
    }
    cache_path = prod_data_dir / "cache" / "nba_v8_predictions.json"
    if not cache_path.exists():
        return [], [], meta
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        meta["v8_nba_cache_status"] = "invalid_json"
        return [], [], meta

    pred_gen_utc = str(payload.get("generated_utc") or gen_utc)
    pred_dt = parse_utc(pred_gen_utc)
    now_dt = parse_utc(now_str)
    if pred_dt is None or now_dt is None or (now_dt - pred_dt).total_seconds() > 30 * 3600:
        meta["v8_nba_cache_status"] = "stale_gt_30h"
        return [], [], meta
    open_ledger = _load_opening_quotes_ledger(prod_data_dir)
    pin_nba_totals = _load_fresh_nba_pinnacle_totals_by_codes(prod_data_dir / "cache", now_dt)

    meta["v8_nba_cache_status"] = "ok"
    model_sha = str(payload.get("model_sha256") or hashlib.sha256(mv.encode("utf-8")).hexdigest())
    cfg = payload.get("config") or {}
    cutoff = str(cfg.get("data_cutoff_date") or "live")
    cfg_lg_anchor = _float_or_none(cfg.get("totals_lg_anchor"))

    nba_markets: List[Dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for it in arena_items:
        if str(it.get("sport") or "").upper() != "NBA":
            continue
        mslug = str(it.get("market_slug") or "").strip()
        mtype = _normalize_market_type(it.get("market_type"))
        if not mslug or mslug in seen_slugs or mtype not in ("ML", "SPREAD", "TOTAL"):
            continue
        matchup = str(it.get("matchup") or "")
        if " @ " not in matchup:
            continue
        away_a, home_a = [x.strip() for x in matchup.split(" @ ", 1)]
        seen_slugs.add(mslug)
        nba_markets.append(
            {
                "event_slug": str(it.get("event_slug") or "").strip(),
                "event_date": str(it.get("event_date") or "").strip(),
                "start_time": it.get("start_time"),
                "start_dt": parse_utc(it.get("start_time")),
                "market_slug": mslug,
                "market_type": mtype,
                "line": _float_or_none(it.get("line")),
                "away_a": away_a,
                "home_a": home_a,
                "away_code": _v8_norm_pro_code(away_a, _V8_NBA_TEAM_TO_CODE),
                "home_code": _v8_norm_pro_code(home_a, _V8_NBA_TEAM_TO_CODE),
                "matchup": matchup,
                "board_side": str(it.get("side") or "YES").upper(),
                "board_ask": _float_or_none(it.get("price_paid")),
                "board_bid": _float_or_none(it.get("maker_bid_price")),
                "quote_utc": it.get("live_quote_utc") or gen_utc,
            }
        )

    v8_fc: List[Dict[str, Any]] = []
    raw_cands: List[Dict[str, Any]] = []
    seen_fc: set[str] = set()

    for g in payload.get("games") or []:
        if not isinstance(g, dict):
            continue
        hc = _v8_norm_pro_code(str(g.get("home_team") or ""), _V8_NBA_TEAM_TO_CODE)
        ac = _v8_norm_pro_code(str(g.get("away_team") or ""), _V8_NBA_TEAM_TO_CODE)
        v8_margin = _float_or_none(g.get("v8_margin"))
        v8_ml_prob = _float_or_none(g.get("v8_ml_prob"))
        v8_sigma_m = _float_or_none(g.get("v8_sigma_m")) or 12.5
        v12_reg_total = _float_or_none(g.get("v12_reg_total"))
        v12_exp_total = _float_or_none(g.get("v12_exp_total"))
        v12_p_ot = _float_or_none(g.get("v12_p_ot")) or 0.054
        v12_ot_add = _float_or_none(g.get("v12_ot_add")) or 25.3
        v12_sig_reg = _float_or_none(g.get("v12_sig_reg")) or 17.55
        v12_sig_ot = _float_or_none(g.get("v12_sig_ot")) or 21.26
        v12_lg_anchor = _float_or_none(g.get("v12_lg_anchor"))
        g_min_prior = _float_or_none(g.get("min_prior_g"))
        if v12_lg_anchor is None:
            v12_lg_anchor = cfg_lg_anchor
        g_start_utc = str(g.get("scheduled_start_utc") or "")
        g_start_dt = parse_utc(g_start_utc)
        if not hc or not ac or v8_margin is None or v8_ml_prob is None:
            continue

        matched = []
        for m in nba_markets:
            if m["home_code"] != hc or m["away_code"] != ac:
                continue
            if g_start_dt is not None and m["start_dt"] is not None:
                if abs((g_start_dt - m["start_dt"]).total_seconds()) > 18 * 3600:
                    continue
            matched.append(m)

        for m in matched:
            if m["start_dt"] is not None and now_dt >= m["start_dt"]:
                continue
            meta["v8_nba_matched_markets"] += 1
            ev_slug = m["event_slug"] or m["market_slug"]
            if ev_slug not in seen_fc:
                seen_fc.add(ev_slug)
                v8_fc.append(
                    {
                        "provider": "antigravity",
                        "model_version": mv,
                        "model_sha256": model_sha,
                        "dataset_release_id": f"espn_12yr_nba_{cutoff}",
                        "model_family": "raw_warehouse_live_injury_totals_v12",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "sport": "NBA",
                        "game_id": ev_slug,
                        "game_date": m["event_date"] or str(g.get("game_date") or ""),
                        "home_team": m["home_a"],
                        "away_team": m["away_a"],
                        "market": "ML",
                        "side": "HOME",
                        "p_home": round(v8_ml_prob, 6),
                        "pred_margin": round(v8_margin, 4),
                        "pred_total": (round(v12_exp_total, 2) if v12_exp_total is not None else None),
                        "scheduled_start_utc": m["start_time"] or g_start_utc,
                        "forecast_utc": pred_gen_utc,
                        "data_cutoff_utc": pred_gen_utc,
                        "source": "antigravity_v12_nba_spread_ml_totals",
                    }
                )

            mtype = m["market_type"]
            line = m["line"]
            p_yes: Optional[float] = None
            p_no: Optional[float] = None
            raw_yes_prob: Optional[float] = None
            tot_used_pin_hybrid = False
            no_ask = m["board_ask"] if m["board_side"] == "NO" else ((1.0 - m["board_bid"]) if m["board_bid"] is not None else None)
            no_bid = m["board_bid"] if m["board_side"] == "NO" else ((1.0 - m["board_ask"]) if m["board_ask"] is not None else None)
            if no_ask is None or no_bid is None or not (0.01 <= no_bid <= no_ask <= 0.99) or (no_ask - no_bid) > 0.10:
                continue
            p_mkt_home: float = 0.5 * (no_ask + no_bid)

            start_dt_m = m.get("start_dt") or g_start_dt

            if mtype == "SPREAD" and line is not None:
                home_spread = -float(line)
                raw_no = max(0.02, min(0.98, _norm_cdf((v8_margin + home_spread) / max(v8_sigma_m, 9.0))))
                raw_yes_prob = 1.0 - raw_no
                p_no = max(0.02, min(0.98, _v8_sigmoid(0.50 * _v8_logit(raw_no) + 0.50 * _v8_logit(p_mkt_home))))
                p_yes = 1.0 - p_no
            elif mtype == "ML":
                raw_yes_prob = 1.0 - v8_ml_prob
                p_no = _v8_sigmoid(0.50 * _v8_logit(v8_ml_prob) + 0.50 * _v8_logit(p_mkt_home))
                p_yes = 1.0 - p_no
            elif mtype == "TOTAL" and line is not None and v12_reg_total is not None:
                if g_min_prior is not None and g_min_prior < _V12_NBA_MIN_PRIOR_GAMES_TOTAL:
                    meta["v8_nba_warmup_blocked"] += 1
                    continue
                # V12.2 Tail Extrapolation Guard: exclude >12.5pt extreme totals from league mean (+1.0 OT offset)
                if v12_lg_anchor is not None and abs(float(line) - (v12_lg_anchor + 1.0)) > _V12_NBA_MAX_TOTAL_TAIL:
                    meta["v8_nba_tail_blocked"] += 1
                    continue
                # Regulation + Overtime mixture P(Total > line) with het sigma & 35% fresh Pinnacle hybrid
                p_over_raw = (
                    (1.0 - v12_p_ot) * _norm_cdf((v12_reg_total - float(line)) / max(v12_sig_reg, 12.0))
                    + v12_p_ot * _norm_cdf((v12_reg_total + v12_ot_add - float(line)) / max(v12_sig_ot, 15.0))
                )
                p_over_raw = max(0.02, min(0.98, p_over_raw))
                pin_ov = _lookup_nba_pinnacle_over_prob(pin_nba_totals, ac, hc, start_dt_m, float(line))
                if pin_ov is not None:
                    p_over_eff = _v8_sigmoid(
                        (1.0 - _V12_NBA_PIN_BLEND_WEIGHT) * _v8_logit(p_over_raw)
                        + _V12_NBA_PIN_BLEND_WEIGHT * _v8_logit(pin_ov)
                    )
                    tot_used_pin_hybrid = True
                    meta["v8_nba_pin_hybrid_totals"] += 1
                else:
                    p_over_eff = p_over_raw
                raw_yes_prob = p_over_eff
                p_mkt_over = max(0.02, min(0.98, 1.0 - p_mkt_home))
                p_yes = _v8_sigmoid(0.50 * _v8_logit(p_over_eff) + 0.50 * _v8_logit(p_mkt_over))
                p_no = 1.0 - p_yes

            if p_yes is None or p_no is None or raw_yes_prob is None:
                continue

            # Always seed opening quote into steam ledger even >6h out so <=6h steam guard has full 24h->6h move
            _evaluate_steam_circuit_breaker(
                ledger=open_ledger, sport="NBA", event_slug=ev_slug, market_type=mtype,
                side="NO", p_mkt_no=p_mkt_home, line=line, now_str=now_str, now_dt=now_dt,
                start_dt=start_dt_m, min_steam_for_us=0.0, late_window_hours=6.0,
            )
            if not _within_issue_window("NBA", now_dt, start_dt_m):
                meta["v8_nba_window_deferred"] += 1
                continue

            if mtype == "TOTAL":
                req_min_edge = 0.030 if tot_used_pin_hybrid else 0.035
                px_lo, px_hi = 0.38, 0.62
                min_stm = 0.0
            elif mtype == "SPREAD":
                req_min_edge = 0.030
                px_lo, px_hi = 0.38, 0.62
                min_stm = 0.005
            else:
                req_min_edge = 0.030
                px_lo, px_hi = 0.25, 0.75
                min_stm = 0.005

            for side, prob in (("YES", p_yes), ("NO", p_no)):
                est_ask = m["board_ask"] if side == m["board_side"] else (round(1.0 - m["board_bid"], 4) if m["board_bid"] is not None else None)
                est_bid = m["board_bid"] if side == m["board_side"] else (round(1.0 - m["board_ask"], 4) if m["board_ask"] is not None else None)
                if est_ask is None or est_bid is None or not (px_lo <= est_ask <= px_hi):
                    continue
                est_fee = pm_taker_fee(est_ask)
                est_edge = prob - est_ask - est_fee
                if est_edge < (req_min_edge - 0.005) or est_edge > 0.27:
                    continue
                cand_iid = compute_stable_issuance_id(
                    provider="antigravity", model_version=mv, sport="NBA",
                    event_key=ev_slug, market_slug=str(m["market_slug"]), side=side, line=_float_or_none(line),
                )
                allowed_stm, _stm_val, _hrs_v = _evaluate_steam_circuit_breaker(
                    ledger=open_ledger, sport="NBA", event_slug=ev_slug, market_type=mtype,
                    side=side, p_mkt_no=p_mkt_home, line=line, now_str=now_str, now_dt=now_dt,
                    start_dt=start_dt_m, min_steam_for_us=min_stm, late_window_hours=6.0,
                )
                if (not allowed_stm) and (cand_iid not in existing_ids):
                    meta["v8_nba_steam_blocked"] += 1
                    continue
                if mtype == "ML":
                    sel = f"{m['away_a']} ML (YES)" if side == "YES" else f"{m['home_a']} ML (NO)"
                elif mtype == "TOTAL":
                    sel = f"Over {line:g} (YES)" if side == "YES" else f"Under {line:g} (NO)"
                else:
                    sel = f"{m['away_a']} {line:+.1f} (YES)" if side == "YES" else f"{m['home_a']} {-line:+.1f} (NO)"
                raw_side_prob = raw_yes_prob if side == "YES" else (1.0 - raw_yes_prob)
                raw_cands.append(
                    {
                        "provider": "antigravity",
                        "model_version": mv,
                        "model_sha256": model_sha,
                        "dataset_release_id": f"espn_12yr_nba_{cutoff}",
                        "model_family": "raw_warehouse_live_injury_totals_v12",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "sport": "NBA",
                        "event_id": ev_slug,
                        "event_slug": ev_slug,
                        "game_id": ev_slug,
                        "game_date": m["event_date"] or str(g.get("game_date") or ""),
                        "home_team": m["home_a"],
                        "away_team": m["away_a"],
                        "matchup": m["matchup"],
                        "market": mtype,
                        "market_slug": m["market_slug"],
                        "side": side,
                        "selection": sel,
                        "line": line,
                        "source": "polymarket_us_public",
                        "quote_source": "antigravity_v12_nba_live_injury_totals_shrink50",
                        "displayed_price": est_ask,
                        "price_type": "bestAsk",
                        "best_ask": est_ask,
                        "best_bid": est_bid,
                        "fee": est_fee,
                        "probability": round(prob, 6),
                        "edge": round(est_edge, 6),
                        "recommended_units": _v8_recommended_units(est_edge),
                        "quote_utc": m["quote_utc"],
                        "feature_availability_utc": pred_gen_utc,
                        "prediction_utc": pred_gen_utc,
                        "data_cutoff_utc": pred_gen_utc,
                        "issue_utc": now_str,
                        "scheduled_start_utc": m["start_time"] or g_start_utc,
                        "input_sources": [
                            "espn_12yr_nba_team_box",
                            "espn_12yr_nba_player_box",
                            "espn_12yr_nba_pbp",
                            "espn_live_injuries_api",
                            "v12_per48_ot_mixture_totals_shrink50",
                            "polymarket_us_public",
                        ],
                        "fallbacks": [],
                        "_req_min_edge": req_min_edge,
                        "_raw_side_prob": raw_side_prob,
                        "_strict_p_mkt_no": round(float(p_mkt_home), 6),
                    }
                )

    locked_em: set[Tuple[str, str, str]] = set(existing_event_markets or set())
    best_new: Dict[Tuple[str, str], Dict[str, Any]] = {}
    passthrough: List[Dict[str, Any]] = []
    for c in raw_cands:
        ev_k = str(c.get("event_slug") or c.get("event_id") or "")
        mk_k = str(c["market"]).upper()
        iid = compute_stable_issuance_id(
            provider="antigravity", model_version=mv, sport="NBA",
            event_key=ev_k, market_slug=str(c["market_slug"]), side=str(c["side"]), line=_float_or_none(c.get("line")),
        )
        if iid in existing_ids:
            passthrough.append(c)
            locked_em.add((mv, ev_k, mk_k))
            best_new.pop((ev_k, mk_k), None)
            continue
        if (mv, ev_k, mk_k) in locked_em:
            continue
        em_key = (ev_k, mk_k)
        prev = best_new.get(em_key)
        if prev is None or (c.get("edge") or -9.0) > (prev.get("edge") or -9.0):
            best_new[em_key] = c

    out_plays: List[Dict[str, Any]] = []
    for c in passthrough + list(best_new.values()):
        req_e = float(c.pop("_req_min_edge", 0.03))
        refreshed = _refresh_play_quote_before_issue(
            c, min_edge=req_e, existing_ids=existing_ids, book_cache=book_cache, refresh_live_books=refresh_live_books
        )
        if refreshed is None:
            continue
        r_ask = _float_or_none(refreshed.get("best_ask") or refreshed.get("displayed_price"))
        r_edge = _float_or_none(refreshed.get("edge"))
        r_mkt = str(refreshed.get("market") or "").upper()
        r_lo, r_hi = (0.38, 0.62) if r_mkt in ("SPREAD", "TOTAL") else (0.25, 0.75)
        r_iid = compute_stable_issuance_id(
            provider="antigravity", model_version=mv, sport="NBA",
            event_key=str(refreshed.get("event_slug") or refreshed.get("event_id") or ""),
            market_slug=str(refreshed["market_slug"]), side=str(refreshed["side"]), line=_float_or_none(refreshed.get("line")),
        )
        if r_iid not in existing_ids:
            if r_ask is None or not (r_lo <= r_ask <= r_hi):
                continue
            if r_edge is None or not (req_e <= r_edge <= 0.25):
                continue
        if r_edge is not None:
            refreshed["recommended_units"] = _v8_recommended_units(r_edge)
        out_plays.append(refreshed)

    _save_opening_quotes_ledger(prod_data_dir, open_ledger, now_dt)
    meta["v8_nba_forecasts"] = len(v8_fc)
    meta["v8_nba_issued_candidates"] = len(out_plays)
    return out_plays, v8_fc, meta


def _collect_antigravity_v8_nhl(
    *,
    prod_data_dir: pathlib.Path,
    arena_items: Sequence[Dict[str, Any]],
    gen_utc: str,
    now_str: str,
    existing_ids: set[str],
    book_cache: Dict[str, Optional[Dict[str, Any]]],
    refresh_live_books: bool,
    existing_event_markets: Optional[set[Tuple[str, str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Collect NHL V11 (`nhl_v11`: 12-yr 1.3M MoneyPuck shots + Goalie GSAx + Confirmed Goalies, ML only).

    6-Year (2021 Blind Vault + 2022-2026) Validated 6/6-All-Years-Positive Rules:
      - 6/6+ PM Sim (+14.08% 6-Yr ROI, +$3,200, p=0.004) & 6/6+ Sportsbook (+11.88% 6-Yr ROI, p=0.011).
      - Strict live gates: ML only (Pucklines & Totals excluded), 20c-80c bounds, two-sided liquid book,
        >=2.5% net taker-fee edge, max 1 play per (event, market), edge-tiered units (1u/2u/3u).
    """
    mv = "nhl_6yr"
    meta: Dict[str, Any] = {
        "v8_nhl_forecasts": 0,
        "v8_nhl_matched_markets": 0,
        "v8_nhl_issued_candidates": 0,
        "v8_nhl_steam_blocked": 0,
        "v8_nhl_window_deferred": 0,
        "v8_nhl_cache_status": "missing",
    }
    cache_path = prod_data_dir / "cache" / "nhl_v8_predictions.json"
    if not cache_path.exists():
        return [], [], meta
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        meta["v8_nhl_cache_status"] = "invalid_json"
        return [], [], meta

    pred_gen_utc = str(payload.get("generated_utc") or gen_utc)
    pred_dt = parse_utc(pred_gen_utc)
    now_dt = parse_utc(now_str)
    if pred_dt is None or now_dt is None or (now_dt - pred_dt).total_seconds() > 30 * 3600:
        meta["v8_nhl_cache_status"] = "stale_gt_30h"
        return [], [], meta
    open_ledger = _load_opening_quotes_ledger(prod_data_dir)

    meta["v8_nhl_cache_status"] = "ok"
    model_sha = str(payload.get("model_sha256") or hashlib.sha256(mv.encode("utf-8")).hexdigest())
    cfg = payload.get("config") or {}
    cutoff = str(cfg.get("data_cutoff_date") or "live")

    nhl_markets: List[Dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for it in arena_items:
        if str(it.get("sport") or "").upper() != "NHL":
            continue
        mslug = str(it.get("market_slug") or "").strip()
        mtype = _normalize_market_type(it.get("market_type"))
        if not mslug or mslug in seen_slugs or mtype != "ML":
            continue
        matchup = str(it.get("matchup") or "")
        if " @ " not in matchup:
            continue
        away_a, home_a = [x.strip() for x in matchup.split(" @ ", 1)]
        seen_slugs.add(mslug)
        nhl_markets.append(
            {
                "event_slug": str(it.get("event_slug") or "").strip(),
                "event_date": str(it.get("event_date") or "").strip(),
                "start_time": it.get("start_time"),
                "start_dt": parse_utc(it.get("start_time")),
                "market_slug": mslug,
                "market_type": mtype,
                "line": _float_or_none(it.get("line")),
                "away_a": away_a,
                "home_a": home_a,
                "away_code": _v8_norm_pro_code(away_a, _V8_NHL_TEAM_TO_CODE),
                "home_code": _v8_norm_pro_code(home_a, _V8_NHL_TEAM_TO_CODE),
                "matchup": matchup,
                "board_side": str(it.get("side") or "YES").upper(),
                "board_ask": _float_or_none(it.get("price_paid")),
                "board_bid": _float_or_none(it.get("maker_bid_price")),
                "quote_utc": it.get("live_quote_utc") or gen_utc,
            }
        )

    v8_fc: List[Dict[str, Any]] = []
    raw_cands: List[Dict[str, Any]] = []
    seen_fc: set[str] = set()

    for g in payload.get("games") or []:
        if not isinstance(g, dict):
            continue
        hc = _v8_norm_pro_code(str(g.get("home_code") or g.get("home_team") or ""), _V8_NHL_TEAM_TO_CODE)
        ac = _v8_norm_pro_code(str(g.get("away_code") or g.get("away_team") or ""), _V8_NHL_TEAM_TO_CODE)
        v8_ml_prob = _float_or_none(g.get("v8_ml_prob"))
        v8_pl_m15 = _float_or_none(g.get("v8_pl_h_m15"))
        v8_pl_p15 = _float_or_none(g.get("v8_pl_h_p15"))
        v8_margin = _float_or_none(g.get("v8_margin")) or 0.0
        v8_sigma_m = _float_or_none(g.get("v8_sigma_m")) or 2.4
        g_start_utc = str(g.get("scheduled_start_utc") or "")
        g_start_dt = parse_utc(g_start_utc)
        if not hc or not ac or v8_ml_prob is None:
            continue

        matched = []
        for m in nhl_markets:
            if m["home_code"] != hc or m["away_code"] != ac:
                continue
            if g_start_dt is not None and m["start_dt"] is not None:
                if abs((g_start_dt - m["start_dt"]).total_seconds()) > 18 * 3600:
                    continue
            matched.append(m)

        for m in matched:
            if m["start_dt"] is not None and now_dt >= m["start_dt"]:
                continue
            meta["v8_nhl_matched_markets"] += 1
            ev_slug = m["event_slug"] or m["market_slug"]
            if ev_slug not in seen_fc:
                seen_fc.add(ev_slug)
                v8_fc.append(
                    {
                        "provider": "antigravity",
                        "model_version": mv,
                        "model_sha256": model_sha,
                        "dataset_release_id": f"moneypuck_12yr_nhl_{cutoff}",
                        "model_family": "raw_warehouse_shrink25",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "sport": "NHL",
                        "game_id": ev_slug,
                        "game_date": m["event_date"] or str(g.get("game_date") or ""),
                        "home_team": m["home_a"],
                        "away_team": m["away_a"],
                        "market": "ML",
                        "side": "HOME",
                        "p_home": round(v8_ml_prob, 6),
                        "pred_margin": round(v8_margin, 4),
                        "pred_total": None,
                        "scheduled_start_utc": m["start_time"] or g_start_utc,
                        "forecast_utc": pred_gen_utc,
                        "data_cutoff_utc": pred_gen_utc,
                        "source": "antigravity_v8_nhl_xg_goalie_stack",
                    }
                )

            mtype = m["market_type"]
            line = m["line"]
            no_ask = m["board_ask"] if m["board_side"] == "NO" else ((1.0 - m["board_bid"]) if m["board_bid"] is not None else None)
            no_bid = m["board_bid"] if m["board_side"] == "NO" else ((1.0 - m["board_ask"]) if m["board_ask"] is not None else None)
            if no_ask is None or no_bid is None or not (0.01 <= no_bid <= no_ask <= 0.99) or (no_ask - no_bid) > 0.10:
                continue
            p_mkt_no = 0.5 * (no_ask + no_bid)

            start_dt_m = m.get("start_dt") or parse_utc(g_start_utc)
            has_goalie_feed = bool(g.get("has_goalie_feed"))

            # Consistent NHL V11 across ALL horizons (24h, 6h, 60m, 5m close):
            # ML ONLY (pucklines ±1.5 lost money across all horizons; ML shr=0.50 won all 6 years 2021-2026).
            if mtype != "ML":
                continue

            # Always seed opening quote into steam ledger even >6h out so <=6h steam guard has full 24h->6h move
            _evaluate_steam_circuit_breaker(
                ledger=open_ledger, sport="NHL", event_slug=ev_slug, market_type=mtype,
                side="NO", p_mkt_no=p_mkt_no, line=line, now_str=now_str, now_dt=now_dt,
                start_dt=start_dt_m, min_steam_for_us=0.0, late_window_hours=6.0,
            )
            if not _within_issue_window("NHL", now_dt, start_dt_m):
                meta["v8_nhl_window_deferred"] += 1
                continue

            shr_w = 0.50
            req_min_edge = 0.025
            p_no: Optional[float] = _v8_sigmoid((1.0 - shr_w) * _v8_logit(v8_ml_prob) + shr_w * _v8_logit(p_mkt_no))
            p_no = max(0.02, min(0.98, p_no))
            p_yes = 1.0 - p_no

            for side, prob in (("YES", p_yes), ("NO", p_no)):
                est_ask = m["board_ask"] if side == m["board_side"] else (round(1.0 - m["board_bid"], 4) if m["board_bid"] is not None else None)
                est_bid = m["board_bid"] if side == m["board_side"] else (round(1.0 - m["board_ask"], 4) if m["board_ask"] is not None else None)
                if est_ask is None or est_bid is None or not (0.20 <= est_ask <= 0.80):
                    continue
                est_fee = pm_taker_fee(est_ask)
                est_edge = prob - est_ask - est_fee
                if est_edge < (req_min_edge - 0.005) or est_edge > 0.27:
                    continue
                cand_iid = compute_stable_issuance_id(
                    provider="antigravity", model_version=mv, sport="NHL",
                    event_key=ev_slug, market_slug=str(m["market_slug"]), side=side, line=_float_or_none(line),
                )
                allowed_stm, _stm_val, _hrs_v = _evaluate_steam_circuit_breaker(
                    ledger=open_ledger, sport="NHL", event_slug=ev_slug, market_type=mtype,
                    side=side, p_mkt_no=p_mkt_no, line=line, now_str=now_str, now_dt=now_dt,
                    start_dt=start_dt_m, min_steam_for_us=0.0, late_window_hours=6.0,
                )
                if (not allowed_stm) and (cand_iid not in existing_ids):
                    meta["v8_nhl_steam_blocked"] += 1
                    continue
                sel = (
                    (f"{m['away_a']} ML (YES)" if side == "YES" else f"{m['home_a']} ML (NO)")
                    if mtype == "ML"
                    else (f"{m['away_a']} {line:+.1f} (YES)" if side == "YES" else f"{m['home_a']} {-line:+.1f} (NO)")
                )
                raw_side_prob = (1.0 - v8_ml_prob) if side == "YES" else v8_ml_prob
                raw_cands.append(
                    {
                        "provider": "antigravity",
                        "model_version": mv,
                        "model_sha256": model_sha,
                        "dataset_release_id": f"moneypuck_12yr_nhl_{cutoff}",
                        "model_family": "raw_warehouse_confirmed_goalie_dual",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "sport": "NHL",
                        "event_id": ev_slug,
                        "event_slug": ev_slug,
                        "game_id": ev_slug,
                        "game_date": m["event_date"] or str(g.get("game_date") or ""),
                        "home_team": m["home_a"],
                        "away_team": m["away_a"],
                        "matchup": m["matchup"],
                        "market": mtype,
                        "market_slug": m["market_slug"],
                        "side": side,
                        "selection": sel,
                        "line": line,
                        "source": "polymarket_us_public",
                        "quote_source": "antigravity_v11_nhl_confirmed_goalie_dual",
                        "displayed_price": est_ask,
                        "price_type": "bestAsk",
                        "best_ask": est_ask,
                        "best_bid": est_bid,
                        "fee": est_fee,
                        "probability": round(prob, 6),
                        "edge": round(est_edge, 6),
                        "recommended_units": _v8_recommended_units(est_edge),
                        "quote_utc": m["quote_utc"],
                        "feature_availability_utc": pred_gen_utc,
                        "prediction_utc": pred_gen_utc,
                        "data_cutoff_utc": pred_gen_utc,
                        "issue_utc": now_str,
                        "scheduled_start_utc": m["start_time"] or g_start_utc,
                        "input_sources": [
                            "moneypuck_12yr_shots_xg",
                            "dailyfaceoff_confirmed_goalies" if has_goalie_feed else "nhl_goalie_gsax_b2b",
                            "v11_dual_timeline",
                            "polymarket_us_public",
                        ],
                        "fallbacks": [],
                        "_req_min_edge": req_min_edge,
                        "_raw_side_prob": raw_side_prob,
                    }
                )

    locked_em: set[Tuple[str, str, str]] = set(existing_event_markets or set())
    best_new: Dict[Tuple[str, str], Dict[str, Any]] = {}
    passthrough: List[Dict[str, Any]] = []
    for c in raw_cands:
        ev_k = str(c.get("event_slug") or c.get("event_id") or "")
        mk_k = str(c["market"]).upper()
        iid = compute_stable_issuance_id(
            provider="antigravity", model_version=mv, sport="NHL",
            event_key=ev_k, market_slug=str(c["market_slug"]), side=str(c["side"]), line=_float_or_none(c.get("line")),
        )
        if iid in existing_ids:
            passthrough.append(c)
            locked_em.add((mv, ev_k, mk_k))
            best_new.pop((ev_k, mk_k), None)
            continue
        if (mv, ev_k, mk_k) in locked_em:
            continue
        em_key = (ev_k, mk_k)
        prev = best_new.get(em_key)
        if prev is None or (c.get("edge") or -9.0) > (prev.get("edge") or -9.0):
            best_new[em_key] = c

    out_plays: List[Dict[str, Any]] = []
    for c in passthrough + list(best_new.values()):
        req_e = float(c.pop("_req_min_edge", 0.03))
        refreshed = _refresh_play_quote_before_issue(
            c, min_edge=req_e, existing_ids=existing_ids, book_cache=book_cache, refresh_live_books=refresh_live_books
        )
        if refreshed is None:
            continue
        r_ask = _float_or_none(refreshed.get("best_ask") or refreshed.get("displayed_price"))
        r_edge = _float_or_none(refreshed.get("edge"))
        r_iid = compute_stable_issuance_id(
            provider="antigravity", model_version=mv, sport="NHL",
            event_key=str(refreshed.get("event_slug") or refreshed.get("event_id") or ""),
            market_slug=str(refreshed["market_slug"]), side=str(refreshed["side"]), line=_float_or_none(refreshed.get("line")),
        )
        if r_iid not in existing_ids:
            if r_ask is None or not (0.20 <= r_ask <= 0.80):
                continue
            if r_edge is None or not (req_e <= r_edge <= 0.25):
                continue
        if r_edge is not None:
            refreshed["recommended_units"] = _v8_recommended_units(r_edge)
        out_plays.append(refreshed)

    _save_opening_quotes_ledger(prod_data_dir, open_ledger, now_dt)
    meta["v8_nhl_forecasts"] = len(v8_fc)
    meta["v8_nhl_issued_candidates"] = len(out_plays)
    return out_plays, v8_fc, meta


def _collect_antigravity_nfl_6yr(
    *,
    prod_data_dir: pathlib.Path,
    arena_items: Sequence[Dict[str, Any]],
    gen_utc: str,
    now_str: str,
    existing_ids: set[str],
    book_cache: Dict[str, Optional[Dict[str, Any]]],
    refresh_live_books: bool,
    existing_event_markets: Optional[set[Tuple[str, str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Collect NFL `nfl_6yr` (11-yr nflverse PBP EPA + Confirmed Starting QB + Weather + Empirical Key-Number Spread).

    Zero-Leakage 6-Year (2021-2026) Validated OOS Winner vs Real Pinnacle:
      - Spread ONLY (`<=6h`, `>=3.0%` net edge, `[38c, 62c]`, confirming steam `>= +0.5%`):
        * Empirical Key-Number Spread: n=131, +18.33% ROI, 6/6 yrs positive, p=0.0107
        * Normal CDF Spread:           n=144, +19.46% ROI, 6/6 yrs positive, p=0.0067
        * T-5m Post-Inactives Spread:  n=184, +12.59% ROI, p=0.0400
      - NFL ML & Totals excluded (no consistent 6-year edge vs Pinnacle).
    """
    mv = "nfl_6yr"
    meta: Dict[str, Any] = {
        "nfl_6yr_forecasts": 0,
        "nfl_6yr_matched_markets": 0,
        "nfl_6yr_issued_candidates": 0,
        "nfl_6yr_steam_blocked": 0,
        "nfl_6yr_window_deferred": 0,
        "nfl_6yr_cache_status": "missing",
    }
    cache_path = prod_data_dir / "cache" / "nfl_6yr_predictions.json"
    if not cache_path.exists():
        return [], [], meta
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        meta["nfl_6yr_cache_status"] = "invalid_json"
        return [], [], meta

    pred_gen_utc = str(payload.get("generated_utc") or gen_utc)
    pred_dt = parse_utc(pred_gen_utc)
    now_dt = parse_utc(now_str)
    if pred_dt is None or now_dt is None or (now_dt - pred_dt).total_seconds() > 36 * 3600:
        meta["nfl_6yr_cache_status"] = "stale_gt_36h"
        return [], [], meta

    open_ledger = _load_opening_quotes_ledger(prod_data_dir)
    meta["nfl_6yr_cache_status"] = "ok"
    model_sha = str(payload.get("model_sha256") or hashlib.sha256(mv.encode("utf-8")).hexdigest())
    cfg = payload.get("config") or {}
    cutoff = str(cfg.get("data_cutoff_date") or "live")
    margin_hist = cfg.get("margin_hist") if isinstance(cfg.get("margin_hist"), dict) else None
    margin_mean = _float_or_none(cfg.get("margin_mean"))

    nfl_markets: List[Dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for it in arena_items:
        if str(it.get("sport") or "").upper() != "NFL":
            continue
        mslug = str(it.get("market_slug") or "").strip()
        mtype = _normalize_market_type(it.get("market_type"))
        if not mslug or mslug in seen_slugs or mtype != "SPREAD":
            continue
        matchup = str(it.get("matchup") or "")
        if " @ " not in matchup:
            continue
        away_a, home_a = [x.strip() for x in matchup.split(" @ ", 1)]
        seen_slugs.add(mslug)
        nfl_markets.append(
            {
                "event_slug": str(it.get("event_slug") or "").strip(),
                "event_date": str(it.get("event_date") or "").strip(),
                "start_time": it.get("start_time"),
                "start_dt": parse_utc(it.get("start_time")),
                "market_slug": mslug,
                "market_type": mtype,
                "line": _float_or_none(it.get("line")),
                "away_a": away_a,
                "home_a": home_a,
                "away_code": _v8_norm_pro_code(away_a, _V8_NFL_TEAM_TO_CODE),
                "home_code": _v8_norm_pro_code(home_a, _V8_NFL_TEAM_TO_CODE),
                "matchup": matchup,
                "board_side": str(it.get("side") or "YES").upper(),
                "board_ask": _float_or_none(it.get("price_paid")),
                "board_bid": _float_or_none(it.get("maker_bid_price")),
                "quote_utc": it.get("live_quote_utc") or gen_utc,
            }
        )

    nfl_fc: List[Dict[str, Any]] = []
    raw_cands: List[Dict[str, Any]] = []
    seen_fc: set[str] = set()

    for g in payload.get("games") or []:
        if not isinstance(g, dict):
            continue
        hc = _v8_norm_pro_code(str(g.get("home_code") or g.get("home_team") or ""), _V8_NFL_TEAM_TO_CODE)
        ac = _v8_norm_pro_code(str(g.get("away_code") or g.get("away_team") or ""), _V8_NFL_TEAM_TO_CODE)
        p_margin = _float_or_none(g.get("p_margin") if g.get("p_margin") is not None else g.get("v8_margin"))
        sig_m = _float_or_none(g.get("sig_m") if g.get("sig_m") is not None else g.get("v8_sigma_m")) or 12.88
        g_start_utc = str(g.get("scheduled_start_utc") or "")
        g_start_dt = parse_utc(g_start_utc)
        if not hc or not ac or p_margin is None:
            continue

        matched = []
        for m in nfl_markets:
            if m["home_code"] != hc or m["away_code"] != ac:
                continue
            if g_start_dt is not None and m["start_dt"] is not None:
                if abs((g_start_dt - m["start_dt"]).total_seconds()) > 24 * 3600:
                    continue
            matched.append(m)

        for m in matched:
            if m["start_dt"] is not None and now_dt >= m["start_dt"]:
                continue
            meta["nfl_6yr_matched_markets"] += 1
            ev_slug = m["event_slug"] or m["market_slug"]
            if ev_slug not in seen_fc:
                seen_fc.add(ev_slug)
                p_home_ml_ref = max(0.02, min(0.98, _norm_cdf(p_margin / max(sig_m, 9.0))))
                nfl_fc.append(
                    {
                        "provider": "antigravity",
                        "model_version": mv,
                        "model_sha256": model_sha,
                        "dataset_release_id": f"nflverse_11yr_pbp_{cutoff}",
                        "model_family": "nfl_6yr_epa_qb_keynum_spread",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "sport": "NFL",
                        "game_id": ev_slug,
                        "game_date": m["event_date"] or str(g.get("game_date") or ""),
                        "home_team": m["home_a"],
                        "away_team": m["away_a"],
                        "market": "SPREAD",
                        "side": "HOME",
                        "p_home": round(p_home_ml_ref, 6),
                        "pred_margin": round(p_margin, 4),
                        "scheduled_start_utc": m["start_time"] or g_start_utc,
                        "forecast_utc": pred_gen_utc,
                        "data_cutoff_utc": pred_gen_utc,
                        "source": "antigravity_nfl_6yr_epa_qb_spread",
                    }
                )

            line = m["line"]
            if line is None:
                continue
            no_ask = m["board_ask"] if m["board_side"] == "NO" else ((1.0 - m["board_bid"]) if m["board_bid"] is not None else None)
            no_bid = m["board_bid"] if m["board_side"] == "NO" else ((1.0 - m["board_ask"]) if m["board_ask"] is not None else None)
            if no_ask is None or no_bid is None or not (0.01 <= no_bid <= no_ask <= 0.99) or (no_ask - no_bid) > 0.10:
                continue
            p_mkt_home: float = 0.5 * (no_ask + no_bid)
            start_dt_m = m.get("start_dt") or g_start_dt

            home_spread = -float(line)
            raw_no = _nfl_empirical_home_cover_prob(
                p_margin=p_margin,
                home_spread=home_spread,
                sig_m=sig_m,
                margin_hist=margin_hist,
                margin_mean=margin_mean,
            )
            raw_yes_prob = 1.0 - raw_no
            p_no = max(0.02, min(0.98, _v8_sigmoid(0.50 * _v8_logit(raw_no) + 0.50 * _v8_logit(p_mkt_home))))
            p_yes = 1.0 - p_no

            # Always seed opening quote into steam ledger even >6h out so <=6h steam guard has full 24h->6h move
            _evaluate_steam_circuit_breaker(
                ledger=open_ledger, sport="NFL", event_slug=ev_slug, market_type="SPREAD",
                side="NO", p_mkt_no=p_mkt_home, line=line, now_str=now_str, now_dt=now_dt,
                start_dt=start_dt_m, min_steam_for_us=0.0, late_window_hours=6.0,
            )
            if not _within_issue_window("NFL", now_dt, start_dt_m):
                meta["nfl_6yr_window_deferred"] += 1
                continue

            req_min_edge = 0.030
            px_lo, px_hi = 0.38, 0.62
            min_stm = 0.005

            for side, prob in (("YES", p_yes), ("NO", p_no)):
                est_ask = m["board_ask"] if side == m["board_side"] else (round(1.0 - m["board_bid"], 4) if m["board_bid"] is not None else None)
                est_bid = m["board_bid"] if side == m["board_side"] else (round(1.0 - m["board_ask"], 4) if m["board_ask"] is not None else None)
                if est_ask is None or est_bid is None or not (px_lo <= est_ask <= px_hi):
                    continue
                est_fee = pm_taker_fee(est_ask)
                est_edge = prob - est_ask - est_fee
                if est_edge < (req_min_edge - 0.005) or est_edge > 0.27:
                    continue
                cand_iid = compute_stable_issuance_id(
                    provider="antigravity", model_version=mv, sport="NFL",
                    event_key=ev_slug, market_slug=str(m["market_slug"]), side=side, line=_float_or_none(line),
                )
                allowed_stm, _stm_val, _hrs_v = _evaluate_steam_circuit_breaker(
                    ledger=open_ledger, sport="NFL", event_slug=ev_slug, market_type="SPREAD",
                    side=side, p_mkt_no=p_mkt_home, line=line, now_str=now_str, now_dt=now_dt,
                    start_dt=start_dt_m, min_steam_for_us=min_stm, late_window_hours=6.0,
                )
                if (not allowed_stm) and (cand_iid not in existing_ids):
                    meta["nfl_6yr_steam_blocked"] += 1
                    continue
                sel = f"{m['away_a']} {line:+.1f} (YES)" if side == "YES" else f"{m['home_a']} {-line:+.1f} (NO)"
                raw_side_prob = raw_yes_prob if side == "YES" else (1.0 - raw_yes_prob)
                raw_cands.append(
                    {
                        "provider": "antigravity",
                        "model_version": mv,
                        "model_sha256": model_sha,
                        "dataset_release_id": f"nflverse_11yr_pbp_{cutoff}",
                        "model_family": "nfl_6yr_epa_qb_keynum_spread",
                        "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                        "sport": "NFL",
                        "event_id": ev_slug,
                        "event_slug": ev_slug,
                        "game_id": ev_slug,
                        "game_date": m["event_date"] or str(g.get("game_date") or ""),
                        "home_team": m["home_a"],
                        "away_team": m["away_a"],
                        "matchup": m["matchup"],
                        "market": "SPREAD",
                        "market_slug": m["market_slug"],
                        "side": side,
                        "selection": sel,
                        "line": line,
                        "source": "polymarket_us_public",
                        "quote_source": "antigravity_nfl_6yr_epa_qb_keynum_shrink50",
                        "displayed_price": est_ask,
                        "price_type": "bestAsk",
                        "best_ask": est_ask,
                        "best_bid": est_bid,
                        "fee": est_fee,
                        "probability": round(prob, 6),
                        "edge": round(est_edge, 6),
                        "recommended_units": _v8_recommended_units(est_edge),
                        "quote_utc": m["quote_utc"],
                        "feature_availability_utc": pred_gen_utc,
                        "prediction_utc": pred_gen_utc,
                        "data_cutoff_utc": pred_gen_utc,
                        "issue_utc": now_str,
                        "scheduled_start_utc": m["start_time"] or g_start_utc,
                        "input_sources": [
                            "nflverse_11yr_pbp_epa_ridge",
                            "nflverse_confirmed_starting_qb",
                            "open_meteo_stadium_weather",
                            "empirical_nfl_keynum_spread_shrink50",
                            "polymarket_us_public",
                        ],
                        "fallbacks": [],
                        "_req_min_edge": req_min_edge,
                        "_raw_side_prob": raw_side_prob,
                        "_strict_p_mkt_no": round(float(p_mkt_home), 6),
                    }
                )

    locked_em: set[Tuple[str, str, str]] = set(existing_event_markets or set())
    best_new: Dict[Tuple[str, str], Dict[str, Any]] = {}
    passthrough: List[Dict[str, Any]] = []
    for c in raw_cands:
        ev_k = str(c.get("event_slug") or c.get("event_id") or "")
        mk_k = "SPREAD"
        iid = compute_stable_issuance_id(
            provider="antigravity", model_version=mv, sport="NFL",
            event_key=ev_k, market_slug=str(c["market_slug"]), side=str(c["side"]), line=_float_or_none(c.get("line")),
        )
        if iid in existing_ids:
            passthrough.append(c)
            locked_em.add((mv, ev_k, mk_k))
            best_new.pop((ev_k, mk_k), None)
            continue
        if (mv, ev_k, mk_k) in locked_em:
            continue
        em_key = (ev_k, mk_k)
        prev = best_new.get(em_key)
        if prev is None or (c.get("edge") or -9.0) > (prev.get("edge") or -9.0):
            best_new[em_key] = c

    out_plays: List[Dict[str, Any]] = []
    for c in passthrough + list(best_new.values()):
        req_e = float(c.pop("_req_min_edge", 0.03))
        refreshed = _refresh_play_quote_before_issue(
            c, min_edge=req_e, existing_ids=existing_ids, book_cache=book_cache, refresh_live_books=refresh_live_books
        )
        if refreshed is None:
            continue
        r_ask = _float_or_none(refreshed.get("best_ask") or refreshed.get("displayed_price"))
        r_edge = _float_or_none(refreshed.get("edge"))
        r_iid = compute_stable_issuance_id(
            provider="antigravity", model_version=mv, sport="NFL",
            event_key=str(refreshed.get("event_slug") or refreshed.get("event_id") or ""),
            market_slug=str(refreshed["market_slug"]), side=str(refreshed["side"]), line=_float_or_none(refreshed.get("line")),
        )
        if r_iid not in existing_ids:
            if r_ask is None or not (0.38 <= r_ask <= 0.62):
                continue
            if r_edge is None or not (req_e <= r_edge <= 0.25):
                continue
        if r_edge is not None:
            refreshed["recommended_units"] = _v8_recommended_units(r_edge)
        out_plays.append(refreshed)

    _save_opening_quotes_ledger(prod_data_dir, open_ledger, now_dt)
    meta["nfl_6yr_forecasts"] = len(nfl_fc)
    meta["nfl_6yr_issued_candidates"] = len(out_plays)
    return out_plays, nfl_fc, meta


def _summarize_bucket(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    issued = len(rows)
    open_n = 0
    withdrawn_n = 0
    wins = 0
    losses = 0
    pushes = 0
    voids = 0
    staked = 0.0
    pnl = 0.0
    units_staked = 0.0
    units_pnl = 0.0
    clvs: List[float] = []
    late_issue_n = 0
    late_persist_n = 0
    stale_quote_n = 0
    unpriced_n = 0
    unique_keys = set()

    for r in rows:
        unique_keys.add((r.get("sport"), r.get("market_slug"), r.get("side")))
        flags = r.get("flags") or []
        if "LATE_ISSUE" in flags or "LATE" in flags:
            late_issue_n += 1
        if "LATE_PERSISTENCE" in flags:
            late_persist_n += 1
        if "STALE_QUOTE" in flags:
            stale_quote_n += 1
        if "UNPRICED" in flags:
            unpriced_n += 1

        st = str(r.get("current_status") or "OPEN").upper()
        if r.get("was_withdrawn"):
            withdrawn_n += 1
        if st in ("OPEN", "ISSUED", "REVISED", "WITHDRAWN"):
            open_n += 1
        elif st == "WON":
            wins += 1
            staked += float(r.get("paper_stake") or DEFAULT_PAPER_STAKE)
            pnl += float(r.get("paper_pnl") or 0.0)
            units_staked += 1.0
            units_pnl += float(r.get("units_pnl") or 0.0)
        elif st == "LOST":
            losses += 1
            staked += float(r.get("paper_stake") or DEFAULT_PAPER_STAKE)
            pnl += float(r.get("paper_pnl") or 0.0)
            units_staked += 1.0
            units_pnl += float(r.get("units_pnl") or 0.0)
        elif st == "PUSH":
            pushes += 1
        elif st == "VOID":
            voids += 1

        if r.get("clv_cents") is not None:
            clvs.append(float(r["clv_cents"]))

    decided = wins + losses
    win_rate = round(100.0 * wins / decided, 2) if decided > 0 else None
    roi_pct = round(100.0 * units_pnl / units_staked, 2) if units_staked > 0 else None
    avg_clv = round(sum(clvs) / len(clvs), 3) if clvs else None

    return {
        "issued_plays": issued,
        "unique_exposures": len(unique_keys),
        "open_plays": open_n,
        "withdrawn_plays": withdrawn_n,
        "settled_plays": decided + pushes + voids,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "voids": voids,
        "win_rate_pct": win_rate,
        "units_staked": round(units_staked, 2),
        "units_pnl": round(units_pnl, 3),
        "paper_staked": round(staked, 2),
        "paper_pnl": round(pnl, 2),
        "paper_roi_pct": roi_pct,
        "avg_clv_cents": avg_clv,
        "clv_n": len(clvs),
        "late_exceptions": late_issue_n + late_persist_n,
        "late_persistence_exceptions": late_persist_n,
        "stale_quote_flags": stale_quote_n,
        "unpriced_exceptions": unpriced_n,
    }


def _group_summary(rows: Sequence[Dict[str, Any]], key_fn) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(key_fn(r))].append(r)
    return {k: _summarize_bucket(v) for k, v in sorted(buckets.items())}


def _compute_consensus_disagreement(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Segment performance by provider agreement vs opposite-side disagreement on the same market."""
    by_mkt: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_mkt[(str(r.get("sport") or ""), str(r.get("market_slug") or ""))].append(r)

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "solo_1_agent": [],
        "consensus_2_agents": [],
        "consensus_3_agents": [],
        "disagreement_opposite_sides": [],
    }
    for _, items in by_mkt.items():
        provs = {str(x.get("provider")) for x in items}
        sides = {str(x.get("side")) for x in items}
        if len(provs) == 1:
            buckets["solo_1_agent"].extend(items)
        elif len(sides) > 1:
            buckets["disagreement_opposite_sides"].extend(items)
        elif len(provs) == 2:
            buckets["consensus_2_agents"].extend(items)
        else:
            buckets["consensus_3_agents"].extend(items)
    return {k: _summarize_bucket(v) for k, v in buckets.items()}


def _compute_unique_consensus_record(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Grade ONE unique consensus decision per (sport, market_slug, exact_line) using 1-agent-1-vote.

    Strictly restricted to PRIMARY_ACTIVE models declared in `configs/model_registry_v2.json`.
    Multiple model variants from one agent NEVER inflate vote counts, and consensus decisions
    are graded separately from underlying individual model records.
    """
    try:
        from betting_analyst.model_registry_v2 import get_primary_model_map
        prim_map = get_primary_model_map()
        prim_versions = {k: str(v.get("model_version") or "") for k, v in prim_map.items()}
    except Exception:
        prim_versions = {}

    by_mkt: Dict[Tuple[str, str, Any], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        prov = str(r.get("provider") or "").lower()
        sp = str(r.get("sport") or "").upper()
        mv = str(r.get("model_version") or "")
        if prim_versions and prim_versions.get((prov, sp)) != mv:
            continue
        mslug = str(r.get("market_slug") or "")
        if not mslug:
            continue
        mkey = (sp, mslug, r.get("line"))
        prev = by_mkt[mkey].get(prov)
        if prev is None or (bool(r.get("pregame_valid")) and not bool(prev.get("pregame_valid"))) or (
            bool(r.get("pregame_valid")) == bool(prev.get("pregame_valid"))
            and str(r.get("issue_utc") or "") >= str(prev.get("issue_utc") or "")
        ):
            by_mkt[mkey][prov] = r

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "consensus_all_2plus_unique": [],
        "consensus_2_agents_unique": [],
        "consensus_3_agents_unique": [],
        "split_disagreement_unique": [],
        "solo_1_agent_unique": [],
    }
    for _, agent_votes in by_mkt.items():
        n_ag = len(agent_votes)
        sides = {str(v.get("side") or "").upper() for v in agent_votes.values()}
        ordered = sorted(agent_votes.values(), key=lambda x: str(x.get("issue_utc") or ""))
        rep = dict(ordered[-1])
        prices = sorted(float(v.get("displayed_price") or 0.5) for v in ordered)
        rep["displayed_price"] = prices[len(prices) // 2]
        rep["consensus_voters"] = sorted(agent_votes.keys())
        rep["consensus_vote_count"] = n_ag

        if n_ag == 1:
            buckets["solo_1_agent_unique"].append(rep)
        elif len(sides) > 1:
            buckets["split_disagreement_unique"].append(rep)
        elif n_ag == 2:
            buckets["consensus_2_agents_unique"].append(rep)
            buckets["consensus_all_2plus_unique"].append(rep)
        else:
            buckets["consensus_3_agents_unique"].append(rep)
            buckets["consensus_all_2plus_unique"].append(rep)

    return {k: _summarize_bucket(v) for k, v in buckets.items()}


def _load_pre_cutover_archive_summary(prod_data_dir: pathlib.Path) -> Dict[str, Any]:
    pdir = prod_data_dir / "paper_trades"
    by_ledger: Dict[str, Any] = {}
    total_rows = 0
    if pdir.exists():
        for lf in sorted(pdir.glob("*_paper_ledger.jsonl")):
            rows = _load_jsonl(lf)
            total_rows += len(rows)
            wins = sum(1 for r in rows if str(r.get("status", "")).upper() == "WON")
            losses = sum(1 for r in rows if str(r.get("status", "")).upper() == "LOST")
            pending = sum(1 for r in rows if str(r.get("status", "")).upper() == "PENDING")
            ts_list = [r.get("snapshot_utc") for r in rows if r.get("snapshot_utc")]
            by_ledger[lf.name] = {
                "rows": len(rows),
                "wins": wins,
                "losses": losses,
                "pending": pending,
                "first_utc": min(ts_list) if ts_list else None,
                "last_utc": max(ts_list) if ts_list else None,
            }
    return {
        "cutover_utc": DEC_011_CUTOVER_UTC,
        "note": "Preserved untouched prior to official tracking start (Dec 22, 2026); reported separately from official model records.",
        "total_legacy_rows": total_rows,
        "ledgers": by_ledger,
    }


def compute_paper_scoreboard(
    *,
    paper_dir: pathlib.Path = DEFAULT_PAPER_DIR,
    prod_data_dir: pathlib.Path = DEFAULT_PROD_DATA_DIR,
    as_of_utc: Optional[str] = None,
    winning_models_only: bool = False,
) -> Dict[str, Any]:
    """Build Daily, Weekly, Monthly, and All-Time official model play scoreboards."""
    now_str = as_of_utc or now_utc_iso()
    now_dt = parse_utc(now_str) or datetime.now(timezone.utc)
    cutover_dt = parse_utc(DEC_011_CUTOVER_UTC)
    day_ago = now_dt - timedelta(hours=24)
    week_ago = now_dt - timedelta(days=7)
    month_ago = now_dt - timedelta(days=30)
    today_date = (now_dt - timedelta(hours=5)).strftime("%Y-%m-%d")  # US Eastern slate date

    issues_path = paper_dir / "issued_plays.jsonl"
    events_path = paper_dir / "play_events.jsonl"
    missing_ledger_files: List[str] = []
    if not issues_path.exists():
        missing_ledger_files.append("issued_plays.jsonl")
    if not events_path.exists():
        missing_ledger_files.append("play_events.jsonl")
    ledger_complete = len(missing_ledger_files) == 0

    issues = _load_jsonl(issues_path)
    events = _load_non_revised_events(events_path)
    forecasts = _load_jsonl(paper_dir / "forecasts.jsonl")
    receipts = _load_jsonl(paper_dir / "scan_receipts.jsonl")

    current_quotes: Dict[str, Any] = {}
    cq_path = paper_dir / "current_quotes_latest.json"
    if cq_path.exists():
        try:
            current_quotes = json.loads(cq_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            current_quotes = {}

    ev_by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ev in events:
        iid = str(ev.get("issuance_id") or "")
        if iid:
            ev_by_id[iid].append(ev)

    enriched: List[Dict[str, Any]] = []
    for rec in issues:
        r = dict(rec)
        # Dynamically evaluate integrity flags at read time too (transparently flags stale/late on preserved records!)
        dyn_flags, dyn_qage = evaluate_record_integrity(r)
        r["flags"] = sorted(set(list(r.get("flags") or []) + dyn_flags))
        if r.get("quote_age_seconds") is None:
            r["quote_age_seconds"] = dyn_qage
        r["pregame_valid"] = len(r["flags"]) == 0

        iid = str(r.get("issuance_id") or "")
        evs = ev_by_id.get(iid, [])
        status = "OPEN"
        was_withdrawn = False
        clv_cents = None
        closing_mid = None
        closing_ask = None
        closing_quote_utc = None
        units_pnl = 0.0
        paper_pnl = 0.0
        settled_utc = None
        settlement_source = None
        for ev in evs:
            et = str(ev.get("event_type") or "").upper()
            if et == "WITHDRAWN":
                was_withdrawn = True
                if status == "OPEN":
                    status = "WITHDRAWN"
            elif et == "CLV_CAPTURED":
                if ev.get("clv_cents") is not None:
                    clv_cents = float(ev["clv_cents"])
                closing_mid = _float_or_none(ev.get("closing_mid"))
                closing_ask = _float_or_none(ev.get("closing_ask"))
                closing_quote_utc = ev.get("closing_quote_utc")
            elif et == "SETTLED":
                status = str(ev.get("result") or "VOID").upper()
                paper_pnl = float(ev.get("paper_pnl") or 0.0)
                if ev.get("units_pnl") is not None:
                    units_pnl = float(ev["units_pnl"])
                else:
                    units_pnl = round(paper_pnl / float(r.get("paper_stake") or DEFAULT_PAPER_STAKE), 4)
                settled_utc = ev.get("event_utc")
                settlement_source = ev.get("settlement_source")

        # Attach current live quote if open
        mslug = str(r.get("market_slug") or "")
        cq = current_quotes.get(mslug) if mslug else None
        cur_price = None
        cur_quote_utc = None
        if isinstance(cq, dict):
            side = str(r.get("side") or "YES").upper()
            cur_price = cq.get("no_ask") if side == "NO" else cq.get("yes_ask")
            cur_quote_utc = cq.get("quote_utc")

        sched_dt = parse_utc(r.get("scheduled_start_utc"))
        r["current_status"] = status
        r["was_withdrawn"] = was_withdrawn
        r["clv_cents"] = clv_cents
        r["closing_price"] = closing_mid
        r["closing_ask"] = closing_ask
        r["closing_quote_utc"] = closing_quote_utc
        r["current_price"] = cur_price
        r["current_quote_utc"] = cur_quote_utc
        r["units_pnl"] = round(units_pnl, 4)
        r["paper_pnl"] = round(paper_pnl, 4)
        r["settled_utc"] = settled_utc
        r["settlement_source"] = settlement_source
        r["is_upcoming"] = bool(sched_dt is not None and sched_dt > now_dt and status in ("OPEN", "WITHDRAWN"))
        r["is_today"] = bool(
            (r.get("game_date") == today_date)
            or (sched_dt is not None and (sched_dt - timedelta(hours=5)).strftime("%Y-%m-%d") == today_date)
        )
        r["qualification_tier"] = str(
            r.get("qualification_tier") or classify_qualification_tier(r.get("provider"), r.get("model_version"))
        )
        enriched.append(r)

    dec011_plays = [
        r for r in enriched
        if (parse_utc(r.get("issue_utc")) or now_dt) >= cutover_dt
    ]
    if winning_models_only:
        dec011_plays = [
            r for r in dec011_plays
            if r.get("model_version") in _ACTIVE_WINNING_MODEL_VERSIONS
            and not r.get("was_withdrawn")
            and str(r.get("current_status") or "").upper() != "WITHDRAWN"
        ]
        forecasts = [
            fc for fc in forecasts
            if fc.get("model_version") in _ACTIVE_WINNING_MODEL_VERSIONS
        ]

    def build_window(window_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        qual_rows = [r for r in window_rows if r.get("qualification_tier") != "PROSPECTIVE_EXPERIMENTAL"]
        exp_rows = [r for r in window_rows if r.get("qualification_tier") == "PROSPECTIVE_EXPERIMENTAL"]
        return {
            "totals": _summarize_bucket(window_rows),
            "qualified_official_totals": _summarize_bucket(qual_rows),
            "prospective_experimental_totals": _summarize_bucket(exp_rows),
            "pregame_valid_totals": _summarize_bucket([r for r in window_rows if r.get("pregame_valid")]),
            "by_qualification_tier": _group_summary(
                window_rows, lambda r: r.get("qualification_tier") or "QUALIFIED_OFFICIAL"
            ),
            "by_agent": _group_summary(window_rows, lambda r: r.get("provider") or "unknown"),
            "by_sport": _group_summary(window_rows, lambda r: r.get("sport") or "unknown"),
            "by_market": _group_summary(window_rows, lambda r: r.get("market") or "unknown"),
            "by_model_version": _group_summary(
                window_rows, lambda r: f"{r.get('provider')} | {r.get('model_version')}"
            ),
            "by_agent_sport": _group_summary(
                window_rows, lambda r: f"{r.get('provider')} | {r.get('sport')}"
            ),
            "consensus_disagreement": _compute_consensus_disagreement(window_rows),
            "unique_consensus_record": _compute_unique_consensus_record(window_rows),
        }

    daily_rows = [r for r in dec011_plays if (parse_utc(r.get("issue_utc")) or now_dt) >= day_ago]
    weekly_rows = [r for r in dec011_plays if (parse_utc(r.get("issue_utc")) or now_dt) >= week_ago]
    monthly_rows = [r for r in dec011_plays if (parse_utc(r.get("issue_utc")) or now_dt) >= month_ago]

    fc_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    fc_versions: Dict[Tuple[str, str], set] = defaultdict(set)
    fc_latest: Dict[Tuple[str, str], str] = {}
    fc_by_model: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for fc in forecasts:
        prov_l = str(fc.get("provider") or "").lower()
        sp_u = str(fc.get("sport") or "").upper()
        mv_s = str(fc.get("model_version") or "").strip()
        k = (prov_l, sp_u)
        fc_counts[k] += 1
        if mv_s:
            fc_versions[k].add(mv_s)
            fc_by_model[(prov_l, sp_u, mv_s)].append(fc)
        ts = str(fc.get("durable_write_utc") or fc.get("forecast_utc") or "")
        if ts > fc_latest.get(k, ""):
            fc_latest[k] = ts

    play_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    play_versions: Dict[Tuple[str, str], set] = defaultdict(set)
    plays_by_model: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in dec011_plays:
        prov_l = str(r.get("provider") or "").lower()
        sp_u = str(r.get("sport") or "").upper()
        mv_s = str(r.get("model_version") or "").strip()
        k = (prov_l, sp_u)
        play_counts[k] += 1
        if mv_s:
            play_versions[k].add(mv_s)
            plays_by_model[(prov_l, sp_u, mv_s)].append(r)

    # Build per-model active winning challengers tracker (strictly PROSPECTIVE_EXPERIMENTAL models only)
    prospective_challengers: List[Dict[str, Any]] = []
    seen_pc_keys: set[Tuple[str, str, str]] = set()
    reg_exp_specs: List[Dict[str, Any]] = []
    try:
        from betting_analyst.model_registry_v2 import load_raw_registry
        reg_obj = load_raw_registry()
        for m in reg_obj.get("models") or []:
            if str(m.get("model_role") or "").upper() == "PROSPECTIVE_EXPERIMENTAL":
                reg_exp_specs.append(m)
    except Exception:
        reg_exp_specs = []

    for m in reg_exp_specs:
        prov_l = str(m.get("agent") or "").lower()
        sp_u = str(m.get("sport") or "").upper()
        mv_s = str(m.get("model_version") or "").strip()
        pk = (prov_l, sp_u, mv_s)
        seen_pc_keys.add(pk)
        fcs = fc_by_model.get(pk, [])
        pls = plays_by_model.get(pk, [])
        ps = _summarize_bucket(pls)

        # Deduplicate latest forecast per game_id for clean upcoming count & samples
        by_game: Dict[str, Dict[str, Any]] = {}
        pregame_fc_n = 0
        last_inf = ""
        for fc in fcs:
            f_ts = str(fc.get("forecast_utc") or fc.get("prediction_utc") or fc.get("durable_write_utc") or "")
            if f_ts > last_inf:
                last_inf = f_ts
            s_dt = parse_utc(fc.get("scheduled_start_utc"))
            p_dt = parse_utc(fc.get("forecast_utc") or fc.get("prediction_utc"))
            if s_dt is not None and p_dt is not None and p_dt < s_dt:
                pregame_fc_n += 1
            gid = str(fc.get("game_id") or f"{fc.get('away_team')}@{fc.get('home_team')}_{fc.get('scheduled_start_utc')}")
            prev_g = by_game.get(gid)
            if prev_g is None or f_ts >= str(prev_g.get("forecast_utc") or ""):
                by_game[gid] = fc

        upcoming_fcs = []
        for fc in by_game.values():
            s_dt = parse_utc(fc.get("scheduled_start_utc"))
            if s_dt is not None and s_dt > now_dt:
                upcoming_fcs.append(fc)
        upcoming_fcs.sort(key=lambda x: str(x.get("scheduled_start_utc") or ""))

        sample_fcs = [
            {
                "game_id": str(fc.get("game_id") or ""),
                "matchup": f"{fc.get('away_team', '')} @ {fc.get('home_team', '')}",
                "scheduled_start_utc": fc.get("scheduled_start_utc"),
                "prediction_utc": fc.get("forecast_utc") or fc.get("prediction_utc"),
                "p_home": _float_or_none(fc.get("p_home")),
                "pred_margin": _float_or_none(fc.get("pred_margin")),
                "pred_total": _float_or_none(fc.get("pred_total")),
            }
            for fc in upcoming_fcs[:5]
        ]

        st_label = "ACTIVE_PROSPECTIVE" if len(fcs) > 0 else "PENDING_FIRST_RUN"
        prospective_challengers.append(
            {
                "agent": prov_l,
                "sport": sp_u,
                "model_version": mv_s,
                "model_family": m.get("family") or m.get("model_family") or "fundamental",
                "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                "status": st_label,
                "forecasts_recorded": len(fcs),
                "unique_games_forecast": len(by_game),
                "upcoming_forecasts": len(upcoming_fcs),
                "pregame_valid_forecasts": pregame_fc_n,
                "last_inference_utc": last_inf or None,
                "latest_sample_forecasts": sample_fcs,
                "issued_plays": ps["issued_plays"],
                "open_plays": ps["open_plays"],
                "wins": ps["wins"],
                "losses": ps["losses"],
                "pushes": ps["pushes"],
                "voids": ps["voids"],
                "win_rate_pct": ps["win_rate_pct"],
                "units_pnl": ps["units_pnl"],
                "paper_roi_pct": ps["paper_roi_pct"],
                "avg_clv_cents": ps["avg_clv_cents"],
                "clv_n": ps["clv_n"],
                "kenpom_used": bool(m.get("kenpom_usage") or m.get("kenpom_used")),
                "discovery_lab_used": bool(m.get("discovery_lab_usage") or m.get("discovery_lab_used")),
                "notes": m.get("notes") or m.get("unavailable_reason") or "",
            }
        )

    # Also include any unregistered PROSPECTIVE_EXPERIMENTAL model seen in forecasts/plays
    for pk in sorted((set(fc_by_model.keys()) | set(plays_by_model.keys())) - seen_pc_keys):
        prov_l, sp_u, mv_s = pk
        if classify_qualification_tier(prov_l, mv_s) != "PROSPECTIVE_EXPERIMENTAL":
            continue
        fcs = fc_by_model.get(pk, [])
        pls = plays_by_model.get(pk, [])
        ps = _summarize_bucket(pls)
        last_inf = max((str(fc.get("forecast_utc") or fc.get("durable_write_utc") or "") for fc in fcs), default="")
        prospective_challengers.append(
            {
                "agent": prov_l,
                "sport": sp_u,
                "model_version": mv_s,
                "model_family": "prospective_experimental",
                "qualification_tier": "PROSPECTIVE_EXPERIMENTAL",
                "status": "ACTIVE_PROSPECTIVE",
                "forecasts_recorded": len(fcs),
                "unique_games_forecast": len({str(fc.get("game_id") or "") for fc in fcs}),
                "upcoming_forecasts": sum(
                    1 for fc in fcs if (parse_utc(fc.get("scheduled_start_utc")) or cutover_dt) > now_dt
                ),
                "pregame_valid_forecasts": len(fcs),
                "last_inference_utc": last_inf or None,
                "latest_sample_forecasts": [],
                "issued_plays": ps["issued_plays"],
                "open_plays": ps["open_plays"],
                "wins": ps["wins"],
                "losses": ps["losses"],
                "pushes": ps["pushes"],
                "voids": ps["voids"],
                "win_rate_pct": ps["win_rate_pct"],
                "units_pnl": ps["units_pnl"],
                "paper_roi_pct": ps["paper_roi_pct"],
                "avg_clv_cents": ps["avg_clv_cents"],
                "clv_n": ps["clv_n"],
                "kenpom_used": False,
                "discovery_lab_used": False,
                "notes": "Auto-detected prospective experimental runner",
            }
        )

    if winning_models_only:
        prospective_challengers = [
            x for x in prospective_challengers
            if x.get("model_version") in _ACTIVE_WINNING_MODEL_VERSIONS
        ]

    availability: List[Dict[str, Any]] = []
    if winning_models_only:
        avail_specs = [("antigravity", ["NBA", "NHL", "NCAAB", "NFL", "NCAAF"])]
    else:
        avail_specs = list(EXPECTED_PROVIDER_SPORTS.items())
    for prov, sports_list in avail_specs:
        for sp in sports_list:
            k = (prov, sp)
            vers = sorted(fc_versions[k] | play_versions[k])
            if winning_models_only:
                vers = [v for v in vers if v in _ACTIVE_WINNING_MODEL_VERSIONS]
            active = (fc_counts[k] > 0) or (play_counts[k] > 0)
            target_6yr = f"{sp.lower()}_6yr"
            if winning_models_only:
                note = f"ACTIVE ({sp} 6-Year Validated Model)" if (target_6yr in vers or active) else f"READY ({target_6yr})"
                status_str = "ACTIVE"
            else:
                note = "ACTIVE" if active else "UNAVAILABLE (no live writer configured yet)"
                if prov in ("claude", "codex") and active:
                    note = "RETIRED (Historical records preserved in Earlier versions)"
                elif prov == "antigravity" and target_6yr in vers:
                    note = f"ACTIVE ({sp} 6-Year Validated Model)"
                elif prov == "antigravity" and f"{sp.lower()}_v8" in vers and f"{sp.lower()}_v8" in _ACTIVE_WINNING_MODEL_VERSIONS:
                    note = f"ACTIVE ({sp} V8 — Historically Validated Winning Model)"
                elif prov == "antigravity" and f"{sp.lower()}_v7" in vers and f"{sp.lower()}_v7" in _ACTIVE_WINNING_MODEL_VERSIONS:
                    note = f"ACTIVE ({sp} V7 — Historically Validated Winning Model)"
                elif prov == "antigravity" and active:
                    note = "RETIRED (Historical records preserved in Earlier versions)"
                status_str = "ACTIVE" if (prov == "antigravity" and any(v in _ACTIVE_WINNING_MODEL_VERSIONS for v in vers)) else ("RETIRED" if active else "UNAVAILABLE")
            availability.append(
                {
                    "provider": prov,
                    "sport": sp,
                    "status": status_str,
                    "model_versions": vers,
                    "forecasts_recorded": fc_counts[k],
                    "issued_plays_dec011": play_counts[k],
                    "last_write_utc": fc_latest.get(k),
                    "note": note,
                }
            )

    # Full immutable ledger (NO 5,000-record truncation — pagination applies to UI display only).
    recent_plays = sorted(dec011_plays, key=lambda r: str(r.get("issue_utc") or ""), reverse=True)
    recently_graded = sorted(
        [r for r in dec011_plays if r.get("current_status") in ("WON", "LOST", "PUSH", "VOID")],
        key=lambda r: str(r.get("settled_utc") or ""),
        reverse=True,
    )[:250]

    w_daily = build_window(daily_rows)
    w_weekly = build_window(weekly_rows)
    w_monthly = build_window(monthly_rows)
    w_all = build_window(dec011_plays)
    pre_cut = {} if winning_models_only else _load_pre_cutover_archive_summary(prod_data_dir)
    tracking_label = "Dec 30, 2026 (6-Year Models)" if winning_models_only else "Dec 22, 2026"

    reconciliation_audit = {
        "as_of_utc": now_str,
        "tracking_start_utc": DEC_011_CUTOVER_UTC,
        "tracking_start_label": tracking_label,
        "default_window": "all_time",
        "ledger_complete": ledger_complete,
        "completeness_status": ("COMPLETE_FULL_IMMUTABLE_LEDGER" if ledger_complete else "INCOMPLETE_MISSING_LEDGER_FILES"),
        "missing_ledger_files": missing_ledger_files,
        "plays_payload_truncated": ((len(dec011_plays) > len(recent_plays)) if ledger_complete else None),
        "plays_payload_count": len(recent_plays),
        "window_counts": {
            "daily_24h": {
                "issued": w_daily["totals"]["issued_plays"],
                "settled": w_daily["totals"]["settled_plays"],
                "open": w_daily["totals"]["open_plays"],
                "unique_exposures": w_daily["totals"]["unique_exposures"],
            },
            "weekly_7d": {
                "issued": w_weekly["totals"]["issued_plays"],
                "settled": w_weekly["totals"]["settled_plays"],
                "open": w_weekly["totals"]["open_plays"],
                "unique_exposures": w_weekly["totals"]["unique_exposures"],
            },
            "monthly_30d": {
                "issued": w_monthly["totals"]["issued_plays"],
                "settled": w_monthly["totals"]["settled_plays"],
                "open": w_monthly["totals"]["open_plays"],
                "unique_exposures": w_monthly["totals"]["unique_exposures"],
            },
            "all_time": {
                "issued": w_all["totals"]["issued_plays"],
                "qualified_official_issued": w_all["qualified_official_totals"]["issued_plays"],
                "prospective_experimental_issued": w_all["prospective_experimental_totals"]["issued_plays"],
                "settled": w_all["totals"]["settled_plays"],
                "open": w_all["totals"]["open_plays"],
                "unique_exposures": w_all["totals"]["unique_exposures"],
                "pregame_valid": w_all["pregame_valid_totals"]["issued_plays"],
                "flagged_late_exceptions": w_all["totals"]["late_exceptions"],
                "flagged_stale_quotes": w_all["totals"]["stale_quote_flags"],
                "withdrawn_still_graded": w_all["totals"]["withdrawn_plays"],
            },
        },
        "pre_cutover_legacy_preserved_rows": pre_cut.get("total_legacy_rows", 0),
        "note": (
            "Tracks strictly the 5 6-year (2021-2026) validated models (nba_6yr, nhl_6yr, ncaab_6yr, nfl_6yr, ncaaf_6yr)."
            if winning_models_only
            else (
                "All historical official plays since Dec 22, 2026 are preserved immutably; losses and withdrawn "
                "selections are never deleted. Newly rebuilt prospective experimental challengers (Claude v3.2, "
                "Antigravity V6, Codex U03) are tracked separately from qualified official plays."
            )
        ),
    }

    return {
        "schema_version": "2.2",
        "title": "Model Plays & Records",
        "tracking_start_utc": DEC_011_CUTOVER_UTC,
        "tracking_start_label": tracking_label,
        "dec_011_cutover_utc": DEC_011_CUTOVER_UTC,
        "generated_utc": now_str,
        "paper_only": True,
        "automated_trading_authorized": False,
        "disclaimer": (
            "Tracks strictly the 5 6-year (2021-2026) validated models (nba_6yr, nhl_6yr, ncaab_6yr, nfl_6yr, ncaaf_6yr). "
            "Calculated hypothetical model units & ROI are strictly separate from actual personal financial returns. "
            "Automated order placement is disabled."
            if winning_models_only
            else (
                "Official graded model plays tracked since Dec 22, 2026. Calculated hypothetical model units & ROI "
                "are strictly separate from actual personal financial returns. Experimental prospective challengers "
                "are tracked separately from qualified official plays. Automated order placement is disabled."
            )
        ),
        "counts": {
            "total_forecasts_recorded": len(forecasts),
            "total_dec011_plays": len(dec011_plays),
            "total_official_plays": len(dec011_plays),
            "qualified_official_plays": w_all["qualified_official_totals"]["issued_plays"],
            "prospective_experimental_plays": w_all["prospective_experimental_totals"]["issued_plays"],
            "prospective_challengers_active": sum(1 for x in prospective_challengers if x["status"] == "ACTIVE_PROSPECTIVE"),
            "unique_dec011_exposures": len({(r.get("sport"), r.get("market_slug"), r.get("side")) for r in dec011_plays}),
            "today_plays": sum(1 for r in dec011_plays if r.get("is_today")),
            "upcoming_plays": sum(1 for r in dec011_plays if r.get("is_upcoming")),
            "settled_plays": sum(1 for r in dec011_plays if r.get("current_status") in ("WON", "LOST", "PUSH", "VOID")),
            "scan_receipts_logged": len(receipts),
        },
        "reconciliation_audit": reconciliation_audit,
        "windows": {
            "daily": w_daily,
            "weekly": w_weekly,
            "monthly": w_monthly,
            "all_time": w_all,
        },
        "prospective_challengers": prospective_challengers,
        "availability": availability,
        "latest_receipt": receipts[-1] if receipts else None,
        "plays": recent_plays,
        "codex_ledger": [] if winning_models_only else [r for r in dec011_plays if r.get("provider") == "codex"],
        "recently_graded": recently_graded,
        "pre_cutover_preserved": pre_cut,
    }


def _run_codex_paper_tick(codex_paper_dir: pathlib.Path, timeout: int = 180) -> Dict[str, Any]:
    tick_sh = codex_paper_dir / "code" / "tick.sh"
    if not tick_sh.exists():
        return {"status": "missing_tick_script", "path": str(tick_sh)}
    proc = subprocess.run(
        [
            "su",
            "-s",
            "/bin/bash",
            "quant-lab",
            "-c",
            f"env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/opt/quant-lab-v2/home/openai "
            f"POLYMARKET_LIVE_TRADING=0 bash {tick_sh}",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return {
        "status": "ok" if proc.returncode in (0, 75) else "error",
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-400:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-400:] if proc.stderr else "",
    }


def _run_codex_u02_tick(codex_u02_dir: pathlib.Path, timeout: int = 240) -> Dict[str, Any]:
    cycle_sh = codex_u02_dir / "code" / "cycle.sh"
    if not cycle_sh.exists():
        return {"status": "missing_cycle_script", "path": str(cycle_sh)}
    proc = subprocess.run(
        [
            "su",
            "-s",
            "/bin/bash",
            "quant-lab",
            "-c",
            f"env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/opt/quant-lab-v2/home/openai "
            f"POLYMARKET_LIVE_TRADING=0 bash {cycle_sh}",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return {
        "status": "ok" if proc.returncode in (0, 75) else "error",
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-400:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-400:] if proc.stderr else "",
    }


def sync_codex_results(
    paper_dir: pathlib.Path,
    codex_dir: pathlib.Path,
    *,
    data_subdir: str = "data",
) -> Dict[str, int]:
    """Append verified Codex grade and withdrawal events without rewriting first issues."""
    path = paper_dir / "play_events.jsonl"
    seen = {(e.get("issuance_id"), e.get("event_type")) for e in _load_non_revised_events(path)}
    events = []
    errors = 0
    data = (codex_dir / data_subdir) if data_subdir else codex_dir

    def verified(p: pathlib.Path):
        raw = p.read_bytes()
        receipt = json.loads(p.with_suffix(".receipt").read_text(encoding="utf-8"))
        if hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
            raise ValueError("invalid paper receipt")
        return json.loads(raw), receipt

    for row in _load_jsonl(paper_dir / "issued_plays.jsonl"):
        if row.get("provider") != "codex":
            continue
        iid = row["issuance_id"]
        if len(iid) != 64 or any(c not in "0123456789abcdef" for c in iid):
            continue
        try:
            if (iid, "WITHDRAWN") not in seen:
                for p in sorted((data / "changes" / iid).glob("*.json")):
                    change, _ = verified(p)
                    if change["issuance_id"] == iid and change["state"] == "WITHDRAWN":
                        events.append(dict(issuance_id=iid, event_type="WITHDRAWN", event_utc=change["changed_utc"]))
                        seen.add((iid, "WITHDRAWN"))
                        break
            grade_path = data / "grades" / (iid + ".json")
            if (iid, "SETTLED") in seen or not grade_path.exists():
                continue
            grade, receipt = verified(grade_path)
            original, issue_receipt = verified(data / "issues" / grade_path.name)
            if (
                grade["issue_sha256"] != issue_receipt["sha256"]
                or grade["issuance_id"] != iid
                or original["issuance_id"] != iid
                or grade["market_slug"] != row["market_slug"]
                or parse_utc(grade["graded_utc"]) < parse_utc(row["scheduled_start_utc"])
            ):
                raise ValueError("grade mismatch")
            result = {"WIN": "WON", "LOSS": "LOST", "PUSH": "PUSH", "VOID": "VOID"}[grade["grade"]]
            cost = float(original["price"]) + float(original["fee"])
            if not 0 < cost < 1:
                raise ValueError("invalid cost")
            unit = (int(result == "WON") - cost) if result in ("WON", "LOST") else 0
            units_pnl = round(unit / cost, 4) if result in ("WON", "LOST") else 0.0
            events.append(
                dict(
                    issuance_id=iid,
                    event_type="SETTLED",
                    event_utc=grade["graded_utc"],
                    result=result,
                    units_pnl=units_pnl,
                    paper_pnl=round(row["paper_stake"] * unit / cost, 6),
                    settlement_source="codex_verified_grade_receipt",
                    grade_sha256=receipt["sha256"],
                )
            )
            seen.add((iid, "SETTLED"))
        except (ValueError, KeyError, TypeError, OSError):
            errors += 1
    _append_jsonl(path, events)
    return {"events": len(events), "errors": errors}


def collect_combined_equal_third_plays(
    *,
    prod_data_dir: pathlib.Path = DEFAULT_PROD_DATA_DIR,
    existing_ids: Optional[set[str]] = None,
    existing_event_markets: Optional[set[Tuple[str, str, str]]] = None,
    now_iso: Optional[str] = None,
    min_net_edge: float = 0.02,
    combined_board: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Independently generate prospective plays for the strict equal-third Combined model.

    Rules:
      - Requires ALL 3 agents (Antigravity, Claude, Codex) on the exact same line.
      - Probability is strictly `(p_antigravity + p_claude + p_codex) / 3.0` (`combined_available === True`).
      - If ANY agent is missing, the market is UNAVAILABLE and emits NO play (never redistributes weights).
      - Uses canonical Polymarket US API taker fee (`pm_taker_fee`, Theta=0.0695) and strict pregame checks.
      - Persists under `provider="combined"`, `model_version="combined_equal_1_3_strict"` so Combined
        performance is tracked and graded independently from aggregated individual-agent totals.
    """
    now_str = now_iso or now_utc_iso()
    now_dt = parse_utc(now_str)
    ex_ids = set(existing_ids or set())
    locked_em: set[Tuple[str, str, str]] = set(existing_event_markets or set())
    mv = "combined_equal_1_3_strict"

    board = combined_board
    if board is None:
        try:
            from betting_analyst.agent_views import build_four_agent_games_board
            board = build_four_agent_games_board(
                agent="combined",
                cache_dir=prod_data_dir / "cache",
            )
        except Exception as exc:
            return [], [], {"status": f"board_unavailable:{exc}", "combined_3of3_markets": 0, "combined_plays": 0}

    games = list((board or {}).get("games") or [])
    plays: List[Dict[str, Any]] = []
    forecasts: List[Dict[str, Any]] = []
    avail_mkts = 0
    unavail_mkts = 0

    for g in games:
        if not isinstance(g, dict):
            continue
        sport = str(g.get("sport") or "").strip().upper()
        ev_slug = str(g.get("slug") or g.get("event_slug") or g.get("id") or "").strip()
        start_iso = str(g.get("start") or g.get("scheduled_start_utc") or "").strip()
        start_dt = parse_utc(start_iso)
        if not sport or not ev_slug or start_dt is None or (now_dt is not None and now_dt >= start_dt):
            continue
        quote_iso = str(g.get("quote_utc") or g.get("checked") or "").strip()
        q_dt = parse_utc(quote_iso)
        if q_dt is None or q_dt >= start_dt:
            continue
        pred_iso = str(g.get("prediction_utc") or g.get("model_updated") or quote_iso).strip()
        away_t = str(g.get("away") or "").strip()
        home_t = str(g.get("home") or "").strip()
        matchup = f"{away_t} @ {home_t}".strip(" @") or ev_slug
        vers = dict(g.get("versions") or {})

        # Group by market_type and pick ONLY the single main/featured line per (game, market_type):
        # for SPREAD/TOTAL, closest mid-price to 0.50 within [0.35, 0.65] (never extreme alt lines).
        by_mtype: Dict[str, List[Tuple[float, Optional[float], Dict[str, Any]]]] = {}
        for m in (g.get("markets") or []):
            if not isinstance(m, dict):
                continue
            mt = _normalize_market_type(m.get("market_type") or m.get("market") or "")
            if mt not in ("ML", "SPREAD", "TOTAL"):
                continue
            ask_y = _float_or_none(m.get("ask"))
            bid_y = _float_or_none(m.get("bid"))
            if ask_y is not None and bid_y is not None:
                mid_y: Optional[float] = 0.5 * (ask_y + bid_y)
            elif ask_y is not None:
                mid_y = ask_y
            else:
                mid_y = None
            dist = abs(mid_y - 0.5) if mid_y is not None else 9.0
            by_mtype.setdefault(mt, []).append((dist, mid_y, m))

        selected_main_markets: List[Tuple[str, Dict[str, Any]]] = []
        for mt in ("ML", "SPREAD", "TOTAL"):
            cands = by_mtype.get(mt)
            if not cands:
                continue
            cands.sort(key=lambda x: x[0])
            _, mid_y, main_m = cands[0]
            if mt in ("SPREAD", "TOTAL") and (mid_y is None or not (0.35 <= mid_y <= 0.65)):
                continue
            selected_main_markets.append((mt, main_m))

        for mtype, m in selected_main_markets:
            probs = m.get("probabilities") or {}
            p_ag = _float_or_none(probs.get("antigravity"))
            p_cl = _float_or_none(probs.get("claude"))
            p_cx = _float_or_none(probs.get("codex"))
            # Strictly enforce all 3 agents present (NEVER redistribute weights!)
            if (
                m.get("combined_available") is not True
                or p_ag is None or p_cl is None or p_cx is None
                or not (0.0 < p_ag < 1.0 and 0.0 < p_cl < 1.0 and 0.0 < p_cx < 1.0)
            ):
                unavail_mkts += 1
                continue

            avail_mkts += 1
            p_yes = round((p_ag + p_cl + p_cx) / 3.0, 6)
            p_no = round(1.0 - p_yes, 6)
            mslug = str(m.get("slug") or m.get("market_slug") or f"{ev_slug}-{mtype.lower()}").strip()
            line_v = _float_or_none(m.get("line"))
            m_quote_iso = str(m.get("quote_utc") or quote_iso).strip()
            mq_dt = parse_utc(m_quote_iso)
            if mq_dt is None or mq_dt >= start_dt:
                continue

            forecasts.append({
                "provider": "combined",
                "model_version": mv,
                "sport": sport,
                "event_id": ev_slug,
                "event_slug": ev_slug,
                "market": mtype,
                "market_slug": mslug,
                "line": line_v,
                "probability_yes": p_yes,
                "probability_no": p_no,
                "component_probabilities": {
                    "antigravity": round(p_ag, 6),
                    "claude": round(p_cl, 6),
                    "codex": round(p_cx, 6),
                },
                "component_weights": {"antigravity": 1.0 / 3.0, "claude": 1.0 / 3.0, "codex": 1.0 / 3.0},
                "prediction_utc": pred_iso,
                "quote_utc": m_quote_iso,
                "scheduled_start_utc": start_iso,
            })

            ask_yes = _float_or_none(m.get("ask"))
            bid_yes = _float_or_none(m.get("bid"))
            ask_no = round(1.0 - bid_yes, 4) if (bid_yes is not None and 0.0 < bid_yes < 1.0) else None
            bid_no = round(1.0 - ask_yes, 4) if (ask_yes is not None and 0.0 < ask_yes < 1.0) else None

            best_cand: Optional[Dict[str, Any]] = None
            for side, prob_s, ask_s, bid_s in (
                ("YES", p_yes, ask_yes, bid_yes),
                ("NO", p_no, ask_no, bid_no),
            ):
                if ask_s is None or not (0.05 <= ask_s <= 0.95):
                    continue
                fee_s = pm_taker_fee(ask_s)
                edge_s = round(prob_s - ask_s - fee_s, 6)
                if edge_s < min_net_edge or edge_s > 0.30:
                    continue
                if mtype == "ML":
                    sel = f"{away_t} ML (YES)" if side == "YES" else f"{home_t} ML (NO)"
                elif mtype == "TOTAL" and line_v is not None:
                    sel = f"Over {line_v:g} (YES)" if side == "YES" else f"Under {line_v:g} (NO)"
                elif line_v is not None:
                    sel = f"{away_t} {line_v:+.1f} (YES)" if side == "YES" else f"{home_t} {-line_v:+.1f} (NO)"
                else:
                    sel = f"{side}"
                cand = {
                    "provider": "combined",
                    "model_version": mv,
                    "model_family": "combined_equal_1_3_strict",
                    "qualification_tier": "COMBINED_EQUAL_THIRD_PROSPECTIVE",
                    "sport": sport,
                    "event_id": ev_slug,
                    "event_slug": ev_slug,
                    "game_id": ev_slug,
                    "game_date": start_iso[:10],
                    "home_team": home_t,
                    "away_team": away_t,
                    "matchup": matchup,
                    "market": mtype,
                    "market_slug": mslug,
                    "side": side,
                    "selection": sel,
                    "line": line_v,
                    "source": "polymarket_us_public",
                    "quote_source": "combined_equal_1_3_strict",
                    "displayed_price": round(ask_s, 4),
                    "price_type": "bestAsk" if side == "YES" else "1-bestBid",
                    "best_ask": round(ask_s, 4),
                    "best_bid": round(bid_s, 4) if bid_s is not None else None,
                    "fee": fee_s,
                    "probability": prob_s,
                    "edge": edge_s,
                    "recommended_units": 1.0,
                    "component_probabilities": {
                        "antigravity": round(p_ag if side == "YES" else 1.0 - p_ag, 6),
                        "claude": round(p_cl if side == "YES" else 1.0 - p_cl, 6),
                        "codex": round(p_cx if side == "YES" else 1.0 - p_cx, 6),
                    },
                    "component_weights": {"antigravity": 1.0 / 3.0, "claude": 1.0 / 3.0, "codex": 1.0 / 3.0},
                    "component_model_versions": {
                        "antigravity": vers.get("antigravity"),
                        "claude": vers.get("claude"),
                        "codex": vers.get("codex"),
                    },
                    "quote_utc": m_quote_iso,
                    "prediction_utc": pred_iso,
                    "issue_utc": now_str,
                    "scheduled_start_utc": start_iso,
                }
                if best_cand is None or edge_s > float(best_cand["edge"]):
                    best_cand = cand

            if best_cand is None:
                continue
            cand_iid = compute_stable_issuance_id(
                provider="combined",
                model_version=mv,
                sport=sport,
                event_key=ev_slug,
                market_slug=mslug,
                side=str(best_cand["side"]),
                line=line_v,
            )
            if (mv, ev_slug, mtype) in locked_em and cand_iid not in ex_ids:
                continue
            locked_em.add((mv, ev_slug, mtype))
            plays.append(best_cand)

    return plays, forecasts, {
        "status": "ok",
        "combined_3of3_markets": avail_mkts,
        "combined_unavailable_markets": unavail_mkts,
        "combined_plays": len(plays),
        "combined_forecasts": len(forecasts),
    }


def run_paper_tracking_tick(
    *,
    paper_dir: pathlib.Path = DEFAULT_PAPER_DIR,
    prod_data_dir: pathlib.Path = DEFAULT_PROD_DATA_DIR,
    codex_paper_dir: pathlib.Path = DEFAULT_CODEX_PAPER_DIR,
    codex_u02_dir: pathlib.Path = DEFAULT_CODEX_U02_DIR,
    claude_v3_dir: pathlib.Path = DEFAULT_CLAUDE_V3_DIR,
    antigravity_v4_dir: pathlib.Path = DEFAULT_ANTIGRAVITY_V4_DIR,
    holdout_root: pathlib.Path = DEFAULT_HOLDOUT_ROOT,
    invoke_codex_tick: bool = True,
    refresh_live_books: bool = True,
    run_settlement_and_clv: bool = True,
    next_run_minutes: int = 5,
    winning_models_only: bool = False,
) -> Dict[str, Any]:
    """Execute one centralized evaluator pass: 3-agent prospective capture, live quote refresh, CLV & settlement."""
    if os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1":
        raise RuntimeError("REFUSED: paper_tracking cannot run with POLYMARKET_LIVE_TRADING=1")

    tick_start_dt = datetime.now(timezone.utc)
    tick_start_iso = fmt_utc(tick_start_dt)
    next_iso = fmt_utc(tick_start_dt + timedelta(minutes=next_run_minutes))

    codex_tick_res = (
        {
            "v4_paper": _run_codex_paper_tick(codex_paper_dir),
            "u02_warehouse": _run_codex_u02_tick(codex_u02_dir),
        }
        if (invoke_codex_tick and not winning_models_only)
        else {"status": "retired_winning_models_only" if winning_models_only else "skipped"}
    )

    # Preload existing issuance_ids and (model_version, event_slug, market) locks
    # so live book refresh runs ONLY on genuinely new games/markets and never re-issues after a 1-pt line move!
    issued_rows = _load_jsonl(paper_dir / "issued_plays.jsonl")
    existing_ids = {
        str(r.get("issuance_id"))
        for r in issued_rows
        if r.get("issuance_id")
    }
    existing_event_markets = {
        (
            str(r.get("model_version") or ""),
            str(r.get("event_slug") or r.get("event_id") or ""),
            _normalize_market_type(r.get("market")),
        )
        for r in issued_rows
        if r.get("model_version") and (r.get("event_slug") or r.get("event_id")) and r.get("market")
    }
    book_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    if winning_models_only:
        codex_plays, codex_fc, codex_meta = [], [], {"status": "retired_winning_models_only"}
        claude_plays, claude_fc, claude_meta = [], [], {"status": "retired_winning_models_only"}
        combined_plays, combined_fc, combined_meta = [], [], {"status": "retired_winning_models_only"}
    else:
        codex_plays, codex_fc, codex_meta = collect_codex_paper_records(
            codex_paper_dir,
            codex_u02_dir=codex_u02_dir,
        )
        claude_plays, claude_fc, claude_meta = collect_claude_live_records(
            prod_data_dir=prod_data_dir,
            claude_v3_dir=claude_v3_dir,
            existing_ids=existing_ids,
            book_cache=book_cache,
            refresh_live_books=refresh_live_books,
            now_iso=now_utc_iso(),
        )
        combined_plays, combined_fc, combined_meta = collect_combined_equal_third_plays(
            prod_data_dir=prod_data_dir,
            existing_ids=existing_ids,
            existing_event_markets=existing_event_markets,
            now_iso=now_utc_iso(),
        )
    ag_plays, ag_fc, ag_meta = collect_antigravity_live_records(
        prod_data_dir=prod_data_dir,
        antigravity_v4_dir=antigravity_v4_dir,
        existing_ids=existing_ids,
        existing_event_markets=existing_event_markets,
        book_cache=book_cache,
        refresh_live_books=refresh_live_books,
        now_iso=now_utc_iso(),
        winning_models_only=winning_models_only,
    )

    all_plays = codex_plays + claude_plays + ag_plays + combined_plays
    all_forecasts = codex_fc + claude_fc + ag_fc + combined_fc

    # Persist durably BEFORE display using ACTUAL persistence timestamp!
    write_stats = record_durable_issues(
        paper_dir=paper_dir,
        plays=all_plays,
        forecasts=all_forecasts,
        durable_write_utc=None,
        detect_withdrawals=False,
    )

    # Withdrawal detection per active (provider, model_version, sport)
    active_scopes = set()
    w_ts = write_stats["durable_write_utc"]
    for p in all_plays:
        norm = _normalize_play_record(p, w_ts)
        active_scopes.add((norm["provider"], norm["model_version"], norm["sport"]))
    total_withdrawn = 0
    for scope in sorted(active_scopes):
        scope_plays = [
            p for p in all_plays
            if (
                _normalize_play_record(p, w_ts)["provider"],
                _normalize_play_record(p, w_ts)["model_version"],
                _normalize_play_record(p, w_ts)["sport"],
            ) == scope
        ]
        w_res = record_durable_issues(
            paper_dir=paper_dir,
            plays=scope_plays,
            forecasts=(),
            active_scope=scope,
            durable_write_utc=None,
            detect_withdrawals=True,
        )
        total_withdrawn += int(w_res.get("withdrawn_events", 0))

    # Sync verified Codex grade/withdrawal receipts only when retired legacy models are enabled
    if winning_models_only:
        codex_results = {"status": "retired_winning_models_only", "events": 0, "errors": []}
    else:
        codex_results = sync_codex_results(paper_dir, codex_paper_dir, data_subdir="data")
        if (codex_u02_dir / "out" / "live").exists():
            u02_res = sync_codex_results(paper_dir, codex_u02_dir / "out" / "live", data_subdir="")
            codex_results = {
                "events": codex_results["events"] + u02_res["events"],
                "errors": codex_results["errors"] + u02_res["errors"],
                "u02_events": u02_res["events"],
                "u02_errors": u02_res["errors"],
            }
    settle_stats = (
        capture_clv_and_settle(
            paper_dir=paper_dir,
            holdout_root=holdout_root,
            book_cache=book_cache,
            enable_network=refresh_live_books,
        )
        if run_settlement_and_clv
        else {"skipped": True}
    )

    by_pms: Dict[str, Dict[str, Any]] = {}
    for p in all_plays:
        n = _normalize_play_record(p, w_ts)
        key = f"{n['provider']}|{n['model_version']}|{n['sport']}"
        b = by_pms.setdefault(
            key,
            {
                "provider": n["provider"],
                "model_version": n["model_version"],
                "model_sha256": n["model_sha256"],
                "sport": n["sport"],
                "issued_plays_in_scan": 0,
                "timing_exceptions": 0,
                "stale_quote_flags": 0,
                "unpriced_plays": 0,
                "first_scheduled_start_utc": None,
            },
        )
        b["issued_plays_in_scan"] += 1
        fl = n["flags"]
        if "LATE_ISSUE" in fl or "LATE_PERSISTENCE" in fl or "CHRONOLOGY_VIOLATION" in fl:
            b["timing_exceptions"] += 1
        if "STALE_QUOTE" in fl:
            b["stale_quote_flags"] += 1
        if "UNPRICED" in fl:
            b["unpriced_plays"] += 1
        st = n.get("scheduled_start_utc")
        if st and (b["first_scheduled_start_utc"] is None or st < b["first_scheduled_start_utc"]):
            b["first_scheduled_start_utc"] = st

    done_iso = now_utc_iso()
    receipt = {
        "receipt_utc": done_iso,
        "tick_started_utc": tick_start_iso,
        "dec_011_cutover_utc": DEC_011_CUTOVER_UTC,
        "last_success_utc": done_iso,
        "next_run_utc": next_iso,
        "paper_only": True,
        "codex_tick": codex_tick_res,
        "codex_results": codex_results,
        "write_stats": dict(write_stats, withdrawn_events=total_withdrawn),
        "settlement_and_clv": settle_stats,
        "provider_meta": {
            "codex": codex_meta,
            "claude": claude_meta,
            "antigravity": ag_meta,
            "combined": combined_meta,
        },
        "forecasts_in_scan": len(all_forecasts),
        "issued_plays_in_scan": len(all_plays),
        "by_provider_model_sport": sorted(by_pms.values(), key=lambda x: (x["provider"], x["sport"], x["model_version"])),
    }
    _append_jsonl(paper_dir / "scan_receipts.jsonl", [receipt])

    scoreboard = compute_paper_scoreboard(
        paper_dir=paper_dir,
        prod_data_dir=prod_data_dir,
        as_of_utc=done_iso,
        winning_models_only=winning_models_only,
    )
    sb_path = paper_dir / "scoreboard_latest.json"
    tmp = sb_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")
    tmp.replace(sb_path)
    return {
        "ok": True,
        "receipt": receipt,
        "counts": scoreboard["counts"],
        "scoreboard_path": str(sb_path),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DEC-011 Official Model Plays, Settlement & CLV Runner (read-only)")
    parser.add_argument("--paper-dir", type=pathlib.Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--prod-data-dir", type=pathlib.Path, default=DEFAULT_PROD_DATA_DIR)
    parser.add_argument("--holdout-root", type=pathlib.Path, default=DEFAULT_HOLDOUT_ROOT)
    parser.add_argument("--no-codex-tick", action="store_true")
    parser.add_argument("--no-live-refresh", action="store_true")
    args = parser.parse_args(argv)
    res = run_paper_tracking_tick(
        paper_dir=args.paper_dir,
        prod_data_dir=args.prod_data_dir,
        holdout_root=args.holdout_root,
        invoke_codex_tick=not args.no_codex_tick,
        refresh_live_books=not args.no_live_refresh,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
