"""Polymarket US fee math (pure functions; no I/O, no network, no orders).

Source of truth: https://docs.polymarket.us/fees.md (checked 2026-12-17 UTC).

Combo taker fee (per fill, C contracts at execution price p, coefficient theta):

    before 2026-12-17 18:00 UTC (1:00 PM ET):  C * p * [theta*(1-p) + 0.06*(1-p)^4]
    from   2026-12-17 18:00 UTC             :  the above  +  0.60 * p^8 * C * p * (1-p)

Combo maker fee: 0.03 * C * p * (1-p). Combo fills earn no maker rebate.
API taker rebate: 70% of taker fees (straight and combo) through 2026-12-31, paid
daily rather than netted at the fill. Fees round to the cent, banker's rounding.

Estimates assume a single fill; the exchange applies a cumulative per-order
rounding rule across multiple fills, so a multi-fill order can differ by a cent.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any

STANDARD_API_THETA = 0.0695
API_TAKER_REBATE_RATE = 0.70
API_TAKER_REBATE_END_UTC = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
# 1:00 PM ET on Thu 2026-12-17; ET is UTC-5 in December.
COMBO_P8_TERM_START_UTC = datetime(2026, 12, 17, 18, 0, 0, tzinfo=timezone.utc)
COMBO_MAKER_COEFF = Decimal("0.03")

_CENT = Decimal("0.01")


def _d(x: Any) -> Decimal:
    return Decimal(str(x))


def _cents(x: Decimal) -> Decimal:
    return x.quantize(_CENT, rounding=ROUND_HALF_EVEN)


def _validate(price: Any, contracts: Any) -> tuple[Decimal, Decimal]:
    p, c = _d(price), _d(contracts)
    if not (Decimal(0) < p < Decimal(1)):
        raise ValueError(f"price must be strictly between 0 and 1, got {price!r}")
    if c <= 0:
        raise ValueError(f"contracts must be > 0, got {contracts!r}")
    return p, c


def _now(now_utc: datetime | None) -> datetime:
    return now_utc if now_utc is not None else datetime.now(timezone.utc)


def p8_term_active(now_utc: datetime | None = None) -> bool:
    return _now(now_utc) >= COMBO_P8_TERM_START_UTC


def rebate_rate(now_utc: datetime | None = None) -> float:
    return API_TAKER_REBATE_RATE if _now(now_utc) <= API_TAKER_REBATE_END_UTC else 0.0


def straight_taker_fee_exact(price: Any, contracts: Any, *, theta: float = STANDARD_API_THETA) -> Decimal:
    p, c = _validate(price, contracts)
    return _d(theta) * c * p * (1 - p)


def combo_taker_fee_exact(
    price: Any,
    contracts: Any,
    *,
    theta: float = STANDARD_API_THETA,
    now_utc: datetime | None = None,
) -> Decimal:
    p, c = _validate(price, contracts)
    q = 1 - p
    fee = c * p * (_d(theta) * q + Decimal("0.06") * q**4)
    if p8_term_active(now_utc):
        fee += Decimal("0.60") * p**8 * c * p * q
    return fee


def combo_maker_fee_exact(price: Any, contracts: Any) -> Decimal:
    p, c = _validate(price, contracts)
    return COMBO_MAKER_COEFF * c * p * (1 - p)


def combo_taker_fee_estimate(
    price: Any,
    contracts: Any,
    *,
    theta: float = STANDARD_API_THETA,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Gross fee charged at the fill, the 70% rebate, and the net cost (all USD)."""
    now = _now(now_utc)
    exact = combo_taker_fee_exact(price, contracts, theta=theta, now_utc=now)
    gross = _cents(exact)
    rate = _d(rebate_rate(now))
    rebate = _cents(gross * rate)
    net = gross - rebate
    return {
        "gross_usd": float(gross),
        "rebate_rate": float(rate),
        "rebate_usd": float(rebate),
        "net_usd": float(net),
        "exact_gross_usd": float(exact),
        "p8_term_active": p8_term_active(now),
        "p8_term_start_utc": COMBO_P8_TERM_START_UTC.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rebate_paid": "daily",
        "basis": "single_fill_estimate",
        "formula": "combo_taker_p8" if p8_term_active(now) else "combo_taker",
        "as_of_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
