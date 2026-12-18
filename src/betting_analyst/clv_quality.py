"""Closing-line-value (CLV) integrity helpers. Pure functions: no I/O, no network, no orders.

Why this exists: the CLV capture jobs refresh the closing quote on every PENDING bet every 30 minutes, and a
bet stays PENDING until the morning grade. So after kickoff the "closing" quote kept being overwritten with
in-play / post-game prices, and the last overwrite before grading won. On the 2026-12-17 ledger snapshot,
123 of 179 settled bets with a CLV (69%) had a closing quote captured AFTER the game started (median 93 minutes
after), which gives CLV values spread over +/-50 cents that mean nothing.

A close is only trusted when it was captured strictly before the start, recently enough to be "the close",
from a sane two-sided quote.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

MAX_CLOSE_AGE_MIN = 120.0        # older than this before the start is not "the close"
MAX_CLOSE_SPREAD_CENTS = 8.0     # a wider closing market is too noisy to score against
NEAR_RESOLVED_LOW = 0.03         # quotes pinned near 0 / 1 are resolved or in-play prices
NEAR_RESOLVED_HIGH = 0.97


def parse_utc(value: Any) -> datetime | None:
    if not value:
        return None
    s = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def should_capture_close(rec: dict[str, Any], now: datetime | None = None) -> bool:
    """False once the game has started (never overwrite the pre-start close with an in-play quote).

    If the start time is unknown the capture is allowed, but `close_status` will then mark the result
    unverifiable, so it cannot be mistaken for a trusted close.
    """
    start = parse_utc(rec.get("start_time"))
    if start is None:
        return True
    return (now or datetime.now(timezone.utc)) < start


def _f(x: Any) -> float | None:
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def close_status(rec: dict[str, Any]) -> dict[str, Any]:
    """{'valid': bool, 'reason': str, ...}. Reasons: ok, no_close, no_quote, no_start_time, no_capture_time,
    captured_after_start, stale_close, wide_spread, near_resolved."""
    out: dict[str, Any] = {"valid": False, "reason": "no_close", "minutes_before_start": None, "spread_cents": None}
    if rec.get("clv_cents") is None:
        return out
    bid, ask = _f(rec.get("closing_yes_bid")), _f(rec.get("closing_yes_ask"))
    if bid is None or ask is None or ask < bid:
        out["reason"] = "no_quote"
        return out
    out["spread_cents"] = round((ask - bid) * 100.0, 2)
    start, cap = parse_utc(rec.get("start_time")), parse_utc(rec.get("closing_captured_utc"))
    if start is None:
        out["reason"] = "no_start_time"
        return out
    if cap is None:
        out["reason"] = "no_capture_time"
        return out
    mins = (start - cap).total_seconds() / 60.0
    out["minutes_before_start"] = round(mins, 1)
    if mins <= 0:
        out["reason"] = "captured_after_start"
    elif mins > MAX_CLOSE_AGE_MIN:
        out["reason"] = "stale_close"
    elif out["spread_cents"] > MAX_CLOSE_SPREAD_CENTS:
        out["reason"] = "wide_spread"
    elif bid < NEAR_RESOLVED_LOW or ask > NEAR_RESOLVED_HIGH:
        out["reason"] = "near_resolved"
    else:
        out["valid"], out["reason"] = True, "ok"
    return out


def is_valid_close(rec: dict[str, Any]) -> bool:
    return bool(close_status(rec)["valid"])


def gross_clv_cents(rec: dict[str, Any]) -> float | None:
    """Close mid minus ENTRY PRICE, in cents, before any fee. This is the information the entry price had;
    `clv_cents` in the ledger is measured against effective cost (price + taker fee), so it carries about
    -(fee + half-spread) for any bet with no price edge at all."""
    mid = _f(rec.get("closing_mid_prob"))
    if mid is None:
        mid = _f(rec.get("closing_market_prob"))
    price = _f(rec.get("price_paid"))
    if mid is None or price is None:
        return None
    return round((mid - price) * 100.0, 3)
