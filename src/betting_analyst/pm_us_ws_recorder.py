"""Strictly Read-Only Polymarket US WebSocket L2 Book & Trade Tape Recorder.

Connects ONLY to Polymarket US's read-only market-data stream (`/v1/ws/markets`)
via `MarketsWebSocket` (`SUBSCRIPTION_TYPE_MARKET_DATA` + `SUBSCRIPTION_TYPE_TRADE`).

SAFETY GUARANTEES:
- ZERO order-placement, order-modification, order-cancellation, or RFQ code.
- Never imports `PrivateWebSocket`, `orders`, or trading helpers.
- Never reads, prints, or logs API keys or signing headers.
- All shadow fills are virtual entries in `data/mm/shadow_mm_ledger.jsonl` guarded
  by a conservative queue-ahead model (only fills when real traded volume clears
  the queue ahead, never assuming cancellations occurred ahead of us).
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_MM_DIR = Path("data/mm")
DEFAULT_WS_BOOKS_PATH = DEFAULT_MM_DIR / "ws_books_latest.json"
DEFAULT_SHADOW_LEDGER_PATH = DEFAULT_MM_DIR / "shadow_mm_ledger.jsonl"
DEFAULT_SHADOW_SUMMARY_PATH = DEFAULT_MM_DIR / "shadow_mm_summary.json"
DEFAULT_SHADOW_LOCK_PATH = DEFAULT_MM_DIR / "shadow_mm.lock"
DEFAULT_QUOTES_PATH = DEFAULT_MM_DIR / "mm_quotes_latest.json"

MAX_WS_SUBSCRIPTIONS = 120
PRICE_MOVE_LOOKBACK_SEC = 60.0
PRICE_MOVE_THRESHOLD = 0.015  # 1.5c jump against resting quote within 60s => picked-off flag


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, dict):
        val = val.get("value")
    try:
        return float(val)
    except Exception:
        return None


@contextlib.contextmanager
def shadow_ledger_lock(lock_path: Path = DEFAULT_SHADOW_LOCK_PATH):
    """Advisory file lock so the WS thread and 20m daemon never race on shadow ledger files."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def parse_ws_market_data_to_book_metrics(
    msg: Mapping[str, Any],
    *,
    received_utc: str | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Convert a `SUBSCRIPTION_TYPE_MARKET_DATA` WebSocket message into normalized L2 book metrics."""
    md = msg.get("marketData") if isinstance(msg.get("marketData"), Mapping) else msg
    if not isinstance(md, Mapping):
        return None
    slug = str(md.get("marketSlug") or "").strip()
    if not slug:
        return None

    raw_bids = md.get("bids") or []
    raw_offers = md.get("offers") or []

    bids: list[tuple[float, float]] = []
    for lvl in raw_bids:
        if not isinstance(lvl, Mapping):
            continue
        px = _safe_float(lvl.get("px"))
        qty = _safe_float(lvl.get("qty"))
        if px is not None and qty is not None and 0.0 < px < 1.0 and qty > 0.0:
            bids.append((px, qty))

    offers: list[tuple[float, float]] = []
    for lvl in raw_offers:
        if not isinstance(lvl, Mapping):
            continue
        px = _safe_float(lvl.get("px"))
        qty = _safe_float(lvl.get("qty"))
        if px is not None and qty is not None and 0.0 < px < 1.0 and qty > 0.0:
            offers.append((px, qty))

    if not bids or not offers:
        return None

    bids.sort(key=lambda x: x[0], reverse=True)
    offers.sort(key=lambda x: x[0])

    yes_bid = bids[0][0]
    yes_ask = offers[0][0]
    if yes_bid >= yes_ask:
        return None

    top_bid_qty = bids[0][1]
    top_ask_qty = offers[0][1]
    top_bid_usd = round(yes_bid * top_bid_qty, 2)
    top_ask_usd = round((1.0 - yes_ask) * top_ask_qty, 2)
    bid_depth_top3 = round(sum(px * q for px, q in bids[:3]), 2)
    ask_depth_top3 = round(sum((1.0 - px) * q for px, q in offers[:3]), 2)
    total_depth_top3 = round(bid_depth_top3 + ask_depth_top3, 2)

    denom_top = top_bid_qty + top_ask_qty
    if denom_top > 0:
        obi = (top_bid_qty - top_ask_qty) / denom_top
        microprice_yes = (yes_bid * top_ask_qty + yes_ask * top_bid_qty) / denom_top
    else:
        obi = 0.0
        microprice_yes = 0.5 * (yes_bid + yes_ask)

    rec_ts = received_utc or _utc_now()
    metrics = {
        "market_slug": slug,
        "yes_bid": round(yes_bid, 4),
        "yes_ask": round(yes_ask, 4),
        "top_bid_qty": round(top_bid_qty, 2),
        "top_ask_qty": round(top_ask_qty, 2),
        "top_bid_usd": top_bid_usd,
        "top_ask_usd": top_ask_usd,
        "yes_top_bid_usd": top_bid_usd,
        "no_top_bid_usd": top_ask_usd,
        "bid_depth_top3_usd": bid_depth_top3,
        "ask_depth_top3_usd": ask_depth_top3,
        "total_depth_top3_usd": total_depth_top3,
        "obi": round(obi, 4),
        "microprice_yes": round(microprice_yes, 4),
        "bid_levels": len(bids),
        "offer_levels": len(offers),
        "state": str(md.get("state") or ""),
        "transact_time": md.get("transactTime"),
        "received_utc": rec_ts,
        "book_source": "WS_L2",
    }
    return slug, metrics


def parse_ws_trade_message(
    msg: Mapping[str, Any],
    *,
    received_utc: str | None = None,
) -> dict[str, Any] | None:
    """Parse a `SUBSCRIPTION_TYPE_TRADE` WebSocket message into normalized trade dict."""
    tr = msg.get("trade") if isinstance(msg.get("trade"), Mapping) else msg
    if not isinstance(tr, Mapping):
        return None
    slug = str(tr.get("marketSlug") or "").strip()
    px = _safe_float(tr.get("price"))
    qty = _safe_float(tr.get("quantity"))
    if not slug or px is None or qty is None or not (0.0 < px < 1.0) or qty <= 0.0:
        return None
    return {
        "market_slug": slug,
        "yes_price": round(px, 4),
        "quantity": round(qty, 4),
        "trade_time": tr.get("tradeTime") or received_utc or _utc_now(),
        "maker": tr.get("maker") or {},
        "taker": tr.get("taker") or {},
    }


def load_fresh_ws_books(
    *,
    ws_books_path: Path = DEFAULT_WS_BOOKS_PATH,
    max_age_seconds: float = 300.0,
    now_utc: datetime | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load fresh L2 book metrics and WS status recorded by the live WebSocket stream."""
    empty_status = {
        "connected": False,
        "subscribed_slugs": 0,
        "l2_books_live": 0,
        "total_book_updates": 0,
        "total_trades_seen": 0,
        "last_message_utc": None,
        "last_error": None,
        "mode": "WS_INACTIVE",
    }
    if not ws_books_path.exists():
        return {}, empty_status
    try:
        raw = json.loads(ws_books_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, empty_status

    now = now_utc or datetime.now(timezone.utc)
    status = dict(raw.get("ws_status") or empty_status)
    books_raw = raw.get("books") or {}
    fresh: dict[str, dict[str, Any]] = {}
    for slug, bm in books_raw.items():
        if not isinstance(bm, Mapping):
            continue
        rec_dt = _parse_iso_utc(bm.get("received_utc"))
        if rec_dt is None:
            continue
        age_s = (now - rec_dt).total_seconds()
        if age_s <= float(max_age_seconds):
            row = dict(bm)
            row["ws_age_sec"] = round(max(0.0, age_s), 1)
            fresh[str(slug)] = row
    status["l2_books_live"] = len(fresh)
    return fresh, status


class WebSocketShadowTracker:
    """Deterministic, queue-aware shadow fill & sub-minute markout tracker driven by live WS events.

    Designed as pure state logic so unit tests can replay synthetic L2 + Trade streams
    deterministically and verify queue depletion, `5s/30s/5m/30m` markouts, and picked-off flags.
    """

    def __init__(
        self,
        *,
        mm_dir: Path = DEFAULT_MM_DIR,
        summarize_fn: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]] | None = None,
    ) -> None:
        self.mm_dir = Path(mm_dir)
        self.ws_books_path = self.mm_dir / "ws_books_latest.json"
        self.ledger_path = self.mm_dir / "shadow_mm_ledger.jsonl"
        self.summary_path = self.mm_dir / "shadow_mm_summary.json"
        self.lock_path = self.mm_dir / "shadow_mm.lock"
        self._summarize_fn = summarize_fn

        self.books: dict[str, dict[str, Any]] = {}
        # Per-slug rolling (epoch_sec, mid_yes) history for 60s pre-fill price-move detection
        self.mid_history: dict[str, deque[tuple[float, float]]] = {}
        self.total_book_updates: int = 0
        self.total_trades_seen: int = 0
        self.ws_queue_fills: int = 0
        self.last_message_utc: str | None = None
        self.started_utc: str = _utc_now()
        self.connected: bool = False
        self.subscribed_slugs: list[str] = []
        self.reconnects: int = 0
        self.last_error: str | None = None
        self._books_dirty: bool = False
        self._last_books_flush_ts: float = 0.0
        self._last_shadow_sync_ts: float = 0.0

    def _record_mid(self, slug: str, mid_yes: float, now_ts: float) -> None:
        dq = self.mid_history.setdefault(slug, deque(maxlen=120))
        dq.append((now_ts, float(mid_yes)))
        cutoff = now_ts - 600.0
        while dq and dq[0][0] < cutoff:
            dq.popleft()

    def _was_preceded_by_adverse_move(
        self,
        slug: str,
        *,
        side: str,
        current_mid_yes: float,
        now_ts: float,
    ) -> tuple[bool, float]:
        """Return `(preceded_by_move, adverse_move_cents)` over the prior 60 seconds.

        For a YES bid, an adverse pre-fill move is YES mid *dropping* by >= 1.5c before our fill.
        For a NO bid, an adverse pre-fill move is YES mid *rising* (NO mid dropping) by >= 1.5c.
        """
        dq = self.mid_history.get(slug)
        if not dq:
            return False, 0.0
        cutoff = now_ts - PRICE_MOVE_LOOKBACK_SEC
        recent_mids = [m for ts, m in dq if ts >= cutoff]
        if not recent_mids:
            return False, 0.0
        if side.upper() == "YES":
            peak_before = max(recent_mids)
            adverse = peak_before - float(current_mid_yes)
        else:
            trough_before = min(recent_mids)
            adverse = float(current_mid_yes) - trough_before
        return (adverse >= PRICE_MOVE_THRESHOLD), round(adverse * 100.0, 2)

    def on_market_data(
        self,
        msg: Mapping[str, Any],
        *,
        now_utc: datetime | None = None,
        sync_shadow: bool = True,
    ) -> dict[str, Any] | None:
        """Ingest one `marketData` message, update live L2 book, and advance shadow markouts/crosses."""
        now = now_utc or datetime.now(timezone.utc)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        now_ts = now.timestamp()

        parsed = parse_ws_market_data_to_book_metrics(msg, received_utc=now_iso)
        if parsed is None:
            return None
        slug, metrics = parsed
        self.books[slug] = metrics
        self.total_book_updates += 1
        self.last_message_utc = now_iso
        self._books_dirty = True

        mid_yes = 0.5 * (metrics["yes_bid"] + metrics["yes_ask"])
        self._record_mid(slug, mid_yes, now_ts)

        if sync_shadow and self.ledger_path.exists():
            self._apply_book_update_to_shadow(slug, metrics, now=now, now_iso=now_iso, now_ts=now_ts)
        return metrics

    def on_trade(
        self,
        msg: Mapping[str, Any],
        *,
        now_utc: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Ingest one `trade` print and conservatively deplete `remaining_queue_ahead_usd` on open shadow quotes."""
        now = now_utc or datetime.now(timezone.utc)
        now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        now_ts = now.timestamp()

        tr = parse_ws_trade_message(msg, received_utc=now_iso)
        if tr is None:
            return None
        self.total_trades_seen += 1
        self.last_message_utc = now_iso

        if self.ledger_path.exists():
            self._apply_trade_to_shadow(tr, now=now, now_iso=now_iso, now_ts=now_ts)
        return tr

    def _load_rows_unlocked(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        try:
            with self.ledger_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except Exception:
            return []
        return rows

    def _save_rows_and_summary_unlocked(self, rows: list[dict[str, Any]]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        tmp.replace(self.ledger_path)

        summarize = self._summarize_fn
        if summarize is None:
            from betting_analyst.pm_us_mm import summarize_shadow_mm_ledger

            summarize = summarize_shadow_mm_ledger
        summary = summarize(rows)
        tmp_s = self.summary_path.with_suffix(".json.tmp")
        tmp_s.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp_s.replace(self.summary_path)

    def _stamp_subminute_markouts(
        self,
        row: dict[str, Any],
        *,
        live_mid_side: float,
        q_px: float,
        contracts: float,
        now: datetime,
    ) -> bool:
        """Stamp `5s`, `30s`, `5m`, `30m`, `60m`, `4h` markouts on a FILLED shadow quote. Returns True if mutated."""
        mk_now = round((live_mid_side - q_px) * 100.0, 2)
        changed = False
        if row.get("markout_cents") != mk_now or row.get("latest_mid_side") != round(live_mid_side, 4):
            row["latest_mid_side"] = round(live_mid_side, 4)
            row["markout_cents"] = mk_now
            row["unrealized_pnl_usd"] = round(contracts * (live_mid_side - q_px), 2)
            changed = True

        filled_dt = _parse_iso_utc(row.get("filled_utc"))
        if filled_dt is None:
            return changed
        elapsed_s = (now - filled_dt).total_seconds()
        checkpoints = (
            (5.0, "markout_5s_cents"),
            (30.0, "markout_30s_cents"),
            (300.0, "markout_5m_cents"),
            (1200.0, "markout_20m_cents"),
            (1800.0, "markout_30m_cents"),
            (3600.0, "markout_60m_cents"),
            (14400.0, "markout_240m_cents"),
        )
        for sec, field in checkpoints:
            if elapsed_s >= sec and row.get(field) is None:
                row[field] = mk_now
                changed = True
        return changed

    def _mark_quote_filled(
        self,
        row: dict[str, Any],
        *,
        fill_reason: str,
        live_mid_yes: float,
        now: datetime,
        now_iso: str,
        now_ts: float,
        ws_verified: bool,
    ) -> None:
        side = str(row.get("side") or "YES").upper()
        q_px = float(row.get("quote_price") or 0.5)
        contracts = float(row.get("contracts") or 0.0)
        live_mid_side = live_mid_yes if side == "YES" else (1.0 - live_mid_yes)
        mk_now = round((live_mid_side - q_px) * 100.0, 2)
        prec_move, adv_cents = self._was_preceded_by_adverse_move(
            str(row.get("market_slug") or ""),
            side=side,
            current_mid_yes=live_mid_yes,
            now_ts=now_ts,
        )
        posted_dt = _parse_iso_utc(row.get("posted_utc"))
        wait_sec = round(max(0.0, (now - posted_dt).total_seconds()), 1) if posted_dt else None

        row["status"] = "FILLED"
        row["filled_utc"] = now_iso
        row["fill_reason"] = fill_reason
        row["ws_queue_verified"] = bool(ws_verified)
        row["fill_mid_side"] = round(live_mid_side, 4)
        row["spread_captured_cents"] = round((float(row.get("entry_mid_side") or live_mid_side) - q_px) * 100.0, 2)
        row["latest_mid_side"] = round(live_mid_side, 4)
        row["markout_cents"] = mk_now
        row["unrealized_pnl_usd"] = round(contracts * (live_mid_side - q_px), 2)
        row["preceded_by_price_move"] = bool(prec_move)
        row["pre_fill_adverse_move_cents"] = adv_cents
        row["queue_wait_sec"] = wait_sec
        if ws_verified:
            self.ws_queue_fills += 1

    def _apply_trade_to_shadow(
        self,
        tr: Mapping[str, Any],
        *,
        now: datetime,
        now_iso: str,
        now_ts: float,
    ) -> None:
        slug = str(tr["market_slug"])
        yes_px = float(tr["yes_price"])
        qty = float(tr["quantity"])
        bm = self.books.get(slug)
        live_mid_yes = 0.5 * (bm["yes_bid"] + bm["yes_ask"]) if bm else yes_px

        with shadow_ledger_lock(self.lock_path):
            rows = self._load_rows_unlocked()
            dirty = False
            for r in rows:
                if r.get("status") != "OPEN" or r.get("market_slug") != slug:
                    continue
                side = str(r.get("side") or "YES").upper()
                q_px = float(r.get("quote_price") or 0.0)
                if q_px <= 0.0:
                    continue
                t_px_side = yes_px if side == "YES" else (1.0 - yes_px)
                # Conservative rule: ONLY count trades executing at or through our resting bid price
                if t_px_side <= q_px + 1e-6:
                    t_usd = qty * t_px_side
                    # Initialize remaining queue ahead conservatively (never assume cancels occurred ahead)
                    rem = r.get("remaining_queue_ahead_usd")
                    if rem is None:
                        qa = r.get("queue_ahead_usd")
                        if bool(r.get("is_front_of_queue")):
                            rem = 0.0
                        elif qa is not None:
                            rem = max(0.0, float(qa))
                        else:
                            # Unknown queue depth: default conservative $500 queue ahead
                            rem = 500.0
                    rem_after = max(0.0, float(rem) - t_usd)
                    r["remaining_queue_ahead_usd"] = round(rem_after, 2)
                    r["traded_through_usd"] = round(float(r.get("traded_through_usd") or 0.0) + t_usd, 2)
                    dirty = True

                    # Fill ONLY once traded volume actually clears queue ahead (or trades strictly below our bid)
                    if rem_after <= 0.0 or t_px_side < q_px - 1e-6:
                        reason = "WS_QUEUE_CLEARED" if rem_after <= 0.0 else "WS_TRADED_THROUGH"
                        self._mark_quote_filled(
                            r,
                            fill_reason=reason,
                            live_mid_yes=live_mid_yes,
                            now=now,
                            now_iso=now_iso,
                            now_ts=now_ts,
                            ws_verified=True,
                        )
            if dirty:
                self._save_rows_and_summary_unlocked(rows)

    def _apply_book_update_to_shadow(
        self,
        slug: str,
        metrics: Mapping[str, Any],
        *,
        now: datetime,
        now_iso: str,
        now_ts: float,
    ) -> None:
        yb = float(metrics["yes_bid"])
        ya = float(metrics["yes_ask"])
        live_mid_yes = 0.5 * (yb + ya)

        with shadow_ledger_lock(self.lock_path):
            rows = self._load_rows_unlocked()
            dirty = False
            for r in rows:
                st = r.get("status")
                if st not in {"OPEN", "FILLED"} or r.get("market_slug") != slug:
                    continue
                side = str(r.get("side") or "YES").upper()
                q_px = float(r.get("quote_price") or 0.0)
                contracts = float(r.get("contracts") or 0.0)
                if q_px <= 0.0:
                    continue
                s_bid = yb if side == "YES" else (1.0 - ya)
                s_ask = ya if side == "YES" else (1.0 - yb)
                live_mid_side = live_mid_yes if side == "YES" else (1.0 - live_mid_yes)

                if st == "OPEN":
                    # Book crossed strictly through our resting bid (ask <= bid or top bid dropped below our bid)
                    if s_ask <= q_px + 1e-6 or s_bid < q_px - 1e-6:
                        reason = "WS_ASK_CROSSED" if s_ask <= q_px + 1e-6 else "WS_BOOK_TRADED_THROUGH"
                        self._mark_quote_filled(
                            r,
                            fill_reason=reason,
                            live_mid_yes=live_mid_yes,
                            now=now,
                            now_iso=now_iso,
                            now_ts=now_ts,
                            ws_verified=True,
                        )
                        dirty = True
                elif st == "FILLED":
                    if self._stamp_subminute_markouts(
                        r,
                        live_mid_side=live_mid_side,
                        q_px=q_px,
                        contracts=contracts,
                        now=now,
                    ):
                        dirty = True
            if dirty:
                self._save_rows_and_summary_unlocked(rows)

    def get_status(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "mode": "WS_STREAMING_READ_ONLY" if self.connected else "WS_RECONNECTING",
            "subscribed_slugs": len(self.subscribed_slugs),
            "l2_books_live": len(self.books),
            "total_book_updates": self.total_book_updates,
            "total_trades_seen": self.total_trades_seen,
            "ws_queue_fills": self.ws_queue_fills,
            "reconnects": self.reconnects,
            "started_utc": self.started_utc,
            "last_message_utc": self.last_message_utc,
            "last_error": self.last_error,
        }

    def flush_books_to_disk(self, *, force: bool = False) -> None:
        now_t = time.monotonic()
        if not force and (not self._books_dirty or (now_t - self._last_books_flush_ts) < 3.0):
            return
        self.ws_books_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_utc": _utc_now(),
            "ws_status": self.get_status(),
            "books": self.books,
        }
        tmp = self.ws_books_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.ws_books_path)
        self._books_dirty = False
        self._last_books_flush_ts = now_t


def collect_target_ws_slugs(
    *,
    mm_dir: Path = DEFAULT_MM_DIR,
    max_slugs: int = MAX_WS_SUBSCRIPTIONS,
) -> list[str]:
    """Choose the top priority slugs to stream: all active Shadow MM slugs + top balanced MM quotes."""
    slugs: list[str] = []
    seen: set[str] = set()

    def _add(s: Any) -> None:
        ss = str(s or "").strip()
        if ss and ss not in seen and len(slugs) < int(max_slugs):
            seen.add(ss)
            slugs.append(ss)

    # 1. Always subscribe to every OPEN or FILLED shadow MM quote first!
    ledger_path = Path(mm_dir) / "shadow_mm_ledger.jsonl"
    if ledger_path.exists():
        try:
            with ledger_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r.get("status") in {"OPEN", "FILLED"}:
                        _add(r.get("market_slug"))
        except Exception:
            pass

    # 1b. Always stream upcoming Best-Value / Model plays from paper ledgers & top Book Edge plays (zero REST rate-limits!)
    data_root = Path(mm_dir).parent
    paper_dir = data_root / "paper_trades"
    if paper_dir.exists():
        try:
            from betting_analyst.best_value import is_upcoming_play

            upcoming_rows: list[dict[str, Any]] = []
            for lp in sorted(paper_dir.glob("*_paper_ledger.jsonl")):
                try:
                    with lp.open("r", encoding="utf-8") as fh:
                        for line in fh:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                r = json.loads(line)
                            except Exception:
                                continue
                            if r.get("status") == "PENDING" and is_upcoming_play(r):
                                upcoming_rows.append(r)
                except Exception:
                    continue
            upcoming_rows.sort(
                key=lambda x: (
                    0 if x.get("confidence_tier") != "CHECK INJURY" else 1,
                    -float(x.get("fee_adj_ev_pct") or 0.0),
                )
            )
            for r in upcoming_rows[:55]:
                _add(r.get("market_slug"))
        except Exception:
            pass

        # 1c. Stream upcoming 4-Way Model Arena consensus plays so WebSocket CLV & live BBO cover 3-LLM picks too
        arena_ledger = paper_dir / "model_arena_ledger.jsonl"
        if arena_ledger.exists():
            try:
                from betting_analyst.best_value import is_upcoming_play

                arena_rows: list[dict[str, Any]] = []
                with arena_ledger.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            r = json.loads(line)
                        except Exception:
                            continue
                        if (
                            r.get("status") == "PENDING"
                            and r.get("provider") == "ensemble_3llm"
                            and is_upcoming_play(r)
                        ):
                            arena_rows.append(r)
                arena_rows.sort(
                    key=lambda x: -float(x.get("maker_fee_adj_ev_pct") or x.get("fee_adj_ev_pct") or 0.0)
                )
                for r in arena_rows[:25]:
                    _add(r.get("market_slug"))
            except Exception:
                pass

    be_path = data_root / "reports" / "book_edge_latest.json"
    if be_path.exists():
        try:
            be_payload = json.loads(be_path.read_text(encoding="utf-8"))
            for p in (be_payload.get("plays") or [])[:20]:
                _add(p.get("market_slug"))
        except Exception:
            pass

    # 2. Add top quotes balanced across all 3 universes from latest MM scan
    q_path = Path(mm_dir) / "mm_quotes_latest.json"
    if q_path.exists():
        try:
            payload = json.loads(q_path.read_text(encoding="utf-8"))
            quotes = payload.get("quotes") or []
            for univ, cap in (("GAMES_ALTS", 20), ("NFL_PROPS", 18), ("FUTURES_AWARDS", 15)):
                cnt = 0
                for q in quotes:
                    if q.get("universe") == univ and cnt < cap:
                        _add(q.get("market_slug"))
                        cnt += 1
            for q in quotes:
                _add(q.get("market_slug"))
        except Exception:
            pass

    return slugs[: int(max_slugs)]


async def run_ws_recorder_forever(
    *,
    mm_dir: Path = DEFAULT_MM_DIR,
    stop_event: threading.Event | None = None,
    max_slugs: int = MAX_WS_SUBSCRIPTIONS,
    refresh_slugs_interval_sec: float = 180.0,
) -> None:
    """Connect to Polymarket US read-only `/v1/ws/markets` and stream L2 books + trades continuously."""
    key_id = os.environ.get("POLYMARKET_KEY_ID", "").strip()
    secret_key = os.environ.get("POLYMARKET_SECRET_KEY", "").strip()
    if not key_id or not secret_key:
        return

    from polymarket_us.websocket import MarketsWebSocket

    tracker = WebSocketShadowTracker(mm_dir=mm_dir)
    backoff = 2.0

    while stop_event is None or not stop_event.is_set():
        slugs = collect_target_ws_slugs(mm_dir=mm_dir, max_slugs=max_slugs)
        if not slugs:
            tracker.connected = False
            tracker.last_error = "Waiting for initial MM scan slugs"
            tracker.flush_books_to_disk(force=True)
            await asyncio.sleep(15.0)
            continue

        ws = MarketsWebSocket(key_id=key_id, secret_key=secret_key)
        closed_evt = asyncio.Event()
        last_activity = [time.monotonic()]

        def _on_md(msg: dict[str, Any]) -> None:
            last_activity[0] = time.monotonic()
            try:
                tracker.on_market_data(msg)
            except Exception as exc:
                tracker.last_error = f"md_err: {type(exc).__name__}"

        def _on_tr(msg: dict[str, Any]) -> None:
            last_activity[0] = time.monotonic()
            try:
                tracker.on_trade(msg)
            except Exception as exc:
                tracker.last_error = f"tr_err: {type(exc).__name__}"

        def _on_hb(*_args: Any) -> None:
            last_activity[0] = time.monotonic()

        def _on_err(err: Any) -> None:
            tracker.last_error = str(err)[:180]

        def _on_close() -> None:
            tracker.connected = False
            closed_evt.set()

        ws.on("market_data", _on_md)
        ws.on("trade", _on_tr)
        ws.on("heartbeat", _on_hb)
        ws.on("error", _on_err)
        ws.on("close", _on_close)

        try:
            await ws.connect()
            tracker.connected = True
            tracker.last_error = None
            tracker.subscribed_slugs = list(slugs)
            backoff = 2.0

            await ws.subscribe_market_data("mm_l2_v1", slugs)
            await ws.subscribe_trades("mm_tr_v1", slugs)
            tracker.flush_books_to_disk(force=True)

            last_sub_refresh = time.monotonic()
            while not closed_evt.is_set() and (stop_event is None or not stop_event.is_set()):
                await asyncio.sleep(2.0)
                tracker.flush_books_to_disk(force=False)

                # Heartbeat watchdog: reconnect if silent for >120s
                if (time.monotonic() - last_activity[0]) > 120.0:
                    tracker.last_error = "Watchdog timeout (>120s quiet); reconnecting"
                    break

                # Refresh subscription universe periodically as new games/quotes appear
                if (time.monotonic() - last_sub_refresh) >= float(refresh_slugs_interval_sec):
                    last_sub_refresh = time.monotonic()
                    new_slugs = collect_target_ws_slugs(mm_dir=mm_dir, max_slugs=max_slugs)
                    if set(new_slugs) != set(tracker.subscribed_slugs) and new_slugs:
                        with contextlib.suppress(Exception):
                            await ws.unsubscribe("mm_l2_v1")
                            await ws.unsubscribe("mm_tr_v1")
                        await ws.subscribe_market_data("mm_l2_v1", new_slugs)
                        await ws.subscribe_trades("mm_tr_v1", new_slugs)
                        tracker.subscribed_slugs = list(new_slugs)
                        tracker.flush_books_to_disk(force=True)
        except Exception as exc:
            tracker.connected = False
            tracker.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            tracker.flush_books_to_disk(force=True)
        finally:
            tracker.connected = False
            with contextlib.suppress(Exception):
                await ws.close()
            tracker.reconnects += 1
            tracker.flush_books_to_disk(force=True)

        if stop_event is not None and stop_event.is_set():
            break
        await asyncio.sleep(backoff)
        backoff = min(30.0, backoff * 2.0)


_WS_THREAD: threading.Thread | None = None
_WS_STOP_EVENT: threading.Event | None = None


def start_ws_recorder_thread(
    *,
    mm_dir: Path = DEFAULT_MM_DIR,
    max_slugs: int = MAX_WS_SUBSCRIPTIONS,
) -> bool:
    """Start the strictly read-only WebSocket L2 recorder in a daemon thread (idempotent)."""
    global _WS_THREAD, _WS_STOP_EVENT
    if not os.environ.get("POLYMARKET_KEY_ID") or not os.environ.get("POLYMARKET_SECRET_KEY"):
        return False
    if _WS_THREAD is not None and _WS_THREAD.is_alive():
        return True

    stop_evt = threading.Event()
    _WS_STOP_EVENT = stop_evt

    def _runner() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                run_ws_recorder_forever(
                    mm_dir=mm_dir,
                    stop_event=stop_evt,
                    max_slugs=max_slugs,
                )
            )
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                loop.close()

    t = threading.Thread(target=_runner, name="pm-us-ws-l2-recorder", daemon=True)
    t.start()
    _WS_THREAD = t
    return True


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Strictly read-only Polymarket US WebSocket L2 & Trade Tape Recorder"
    )
    parser.add_argument("--mm-dir", type=Path, default=DEFAULT_MM_DIR)
    parser.add_argument("--max-slugs", type=int, default=MAX_WS_SUBSCRIPTIONS)
    args = parser.parse_args()
    asyncio.run(run_ws_recorder_forever(mm_dir=args.mm_dir, max_slugs=args.max_slugs))


if __name__ == "__main__":
    main()
