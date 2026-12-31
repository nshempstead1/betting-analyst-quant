"""Single Authoritative Polymarket US Retail Exchange Fee Schedule.

Source verified directly from https://docs.polymarket.us/fees.md (2026-12-31):
  - Standard single-market (straight) taker fee formula:
        Fee = Theta * C * p * (1 - p)
    where C = contracts, p = execution price in (0.01, 0.99), and Theta is the
    taker fee coefficient:
      * All API traders (flat, no volume minimum): Theta = 0.0695
      * App/web retail tiers (30d taker volume):
          Tier 1 (<$10k):           0.11
          Tier 2 ($10k - <$50k):    0.10
          Tier 3 ($50k - <$250k):   0.09
          Tier 4 ($250k+):          0.0695
  - Standard single-market maker fee: 0.0 (maker rebates require >= $10M volume;
    conservatively modeled as 0.0 for retail).
  - Temporary 70% API taker rebate promo (Nov 21 - Dec 31, 2026) is EXCLUDED
    from primary EV, qualification, and backtesting calculations.
  - Note: 0.07 * p * (1 - p) is Kalshi's taker schedule, NOT Polymarket US.

All runners, validators, backtests, and dashboards MUST import fee calculations
from this module to prevent fee-schedule drift.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

PM_US_API_TAKER_THETA: float = 0.0695
PM_US_API_TAKER_THETA_DECIMAL: Decimal = Decimal("0.0695")
PM_US_MAKER_FEE_THETA: float = 0.0
PM_US_FEE_TOLERANCE: float = 0.0025

PM_US_RETAIL_TIERS: Dict[str, float] = {
    "api_flat": 0.0695,
    "tier_1_under_10k": 0.11,
    "tier_2_10k_to_50k": 0.10,
    "tier_3_50k_to_250k": 0.09,
    "tier_4_250k_plus": 0.0695,
}


def pm_us_fee_schedule_metadata() -> Dict[str, Any]:
    return {
        "exchange": "Polymarket US Retail (CFTC-regulated)",
        "source_url": "https://docs.polymarket.us/fees.md",
        "verified_utc": "2026-12-31T18:55:00Z",
        "formula": "Fee = Theta * C * p * (1 - p)",
        "api_taker_theta": PM_US_API_TAKER_THETA,
        "maker_fee_theta": PM_US_MAKER_FEE_THETA,
        "retail_app_web_tiers": dict(PM_US_RETAIL_TIERS),
        "promo_70pct_rebate_included_in_primary_ev": False,
        "promo_70pct_rebate_expiry_utc": "2026-12-31T23:59:59Z",
    }


def pm_us_taker_fee_per_contract(
    price: float,
    *,
    theta: float = PM_US_API_TAKER_THETA,
    is_maker: bool = False,
) -> float:
    """Authoritative per-contract Polymarket US fee rounded to 4 decimals."""
    if is_maker:
        return 0.0
    p = float(price)
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        return 0.0
    return round(float(theta) * p * (1.0 - p), 4)


def pm_us_taker_fee_usd(
    contracts: float | Decimal,
    price: float | Decimal,
    *,
    theta: float | Decimal = PM_US_API_TAKER_THETA_DECIMAL,
    is_maker: bool = False,
    round_up_cent: bool = True,
) -> Decimal:
    """Authoritative total USD taker fee for an order of `contracts` at `price`."""
    if is_maker:
        return Decimal("0.00")
    c = Decimal(str(contracts))
    p = Decimal(str(price))
    th = Decimal(str(theta))
    if c <= 0 or p <= 0 or p >= 1:
        return Decimal("0.00")
    raw = th * c * p * (Decimal("1") - p)
    mode = ROUND_CEILING if round_up_cent else ROUND_HALF_UP
    return raw.quantize(Decimal("0.01"), rounding=mode)


def pm_us_taker_fee_array(prices: Any, *, theta: float = PM_US_API_TAKER_THETA) -> Any:
    """Vectorized authoritative Polymarket US per-contract taker fee for NumPy arrays."""
    import numpy as np

    p = np.asarray(prices, dtype=float)
    valid = np.isfinite(p) & (p > 0.0) & (p < 1.0)
    out = np.zeros_like(p, dtype=float)
    out[valid] = np.round(float(theta) * p[valid] * (1.0 - p[valid]), 4)
    return out


def validate_recorded_fee(
    *,
    price: Optional[float],
    recorded_fee: Optional[float],
    is_taker: bool = True,
    theta: float = PM_US_API_TAKER_THETA,
    tolerance: float = PM_US_FEE_TOLERANCE,
) -> Tuple[bool, Optional[float], Optional[float]]:
    """Return `(is_valid, canonical_fee, fee_diff)` for a recorded fee."""
    if price is None or not (0.0 < float(price) < 1.0):
        return (False, None, None)
    canon = pm_us_taker_fee_per_contract(float(price), theta=theta, is_maker=(not is_taker))
    if recorded_fee is None or not math.isfinite(float(recorded_fee)):
        return (False, canon, None)
    diff = round(float(recorded_fee) - canon, 6)
    return (abs(diff) <= tolerance, canon, diff)


def revalidate_fee_quarantined_record(
    record: Dict[str, Any],
    *,
    min_edge: float = 0.02,
    max_quote_age_seconds: float = 300.0,
    theta: float = PM_US_API_TAKER_THETA,
) -> Dict[str, Any]:
    """Reconstruct a fee-corrected view of an `INVALID_FEE` quarantined record WITHOUT mutating the original.

    Strictly revalidates EVERY eligibility condition:
      1. Non-fee exclusion reasons must be empty (e.g., LATE_PERSISTENCE, STALE_QUOTE still reject).
      2. Complete pre-start timestamps (`scheduled_start_utc`, `issue_utc`/`prediction_utc`,
         `durable_write_utc`/`first_persisted_utc`, `quote_utc`/`market_quote_utc`).
      3. Strict chronological ordering (`prediction < start`, `persisted < start`, `quote < start`).
      4. Quote age <= `max_quote_age_seconds`.
      5. Valid executable price in `(0.01, 0.99)` and model probability in `(0.0, 1.0)`.
      6. Recalculated net edge (`prob - price - canonical_fee`) >= `min_edge`.

    Never auto-qualifies any record.
    """
    from betting_analyst.forecast_integrity import _num_or_none, parse_utc

    orig_flags = [
        str(x).strip()
        for x in (list(record.get("flags") or []) + list(record.get("exclusion_reasons") or []))
        if str(x).strip()
    ]
    non_fee_flags = [f for f in dict.fromkeys(orig_flags) if f != "INVALID_FEE"]
    reval_failures: List[str] = list(non_fee_flags)

    px = _num_or_none(record.get("executable_price") or record.get("displayed_price") or record.get("best_ask"))
    prob = _num_or_none(record.get("model_prob") if record.get("model_prob") is not None else record.get("probability"))
    orig_fee = _num_or_none(record.get("fee"))
    canon_fee = pm_us_taker_fee_per_contract(px, theta=theta) if (px is not None and 0.0 < px < 1.0) else None

    if px is None or not (0.01 <= px <= 0.99):
        reval_failures.append("INVALID_PRICE")
    if prob is None or not (0.0 < prob < 1.0):
        reval_failures.append("INVALID_PROBABILITY")

    t_start = parse_utc(record.get("scheduled_start_utc"))
    t_pred = parse_utc(record.get("prediction_created_utc") or record.get("prediction_utc") or record.get("issue_utc"))
    t_persist = parse_utc(record.get("first_persisted_utc") or record.get("durable_write_utc"))
    t_quote = parse_utc(record.get("market_quote_utc") or record.get("quote_utc"))

    if t_start is None:
        reval_failures.append("MISSING_SCHEDULED_START_UTC")
    if t_pred is None:
        reval_failures.append("MISSING_PREDICTION_UTC")
    if t_persist is None:
        reval_failures.append("MISSING_PERSISTENCE_UTC")
    if t_quote is None:
        reval_failures.append("MISSING_QUOTE_UTC")

    if t_start is not None:
        if t_pred is not None and t_pred >= t_start:
            reval_failures.append("LATE_PREDICTION")
        if t_persist is not None and t_persist >= t_start:
            reval_failures.append("LATE_PERSISTENCE")
        if t_quote is not None and t_quote >= t_start:
            reval_failures.append("POST_START_QUOTE")

    qa = _num_or_none(record.get("quote_age_seconds"))
    if qa is not None and qa > max_quote_age_seconds:
        reval_failures.append("STALE_QUOTE")
    elif t_pred is not None and t_quote is not None and (t_pred - t_quote).total_seconds() > max_quote_age_seconds:
        reval_failures.append("STALE_QUOTE")

    recalc_edge: Optional[float] = None
    if prob is not None and px is not None and canon_fee is not None:
        recalc_edge = round(prob - px - canon_fee, 6)
        if recalc_edge < min_edge:
            reval_failures.append("INSUFFICIENT_RECALCULATED_EDGE")

    # Recompute settled units PnL under authoritative fee if settled
    st = str(record.get("current_status") or record.get("settlement_result") or "OPEN").upper()
    recalc_units_pnl: Optional[float] = None
    if st in ("WON", "LOST", "PUSH", "VOID") and px is not None and canon_fee is not None:
        eff_cost = px + canon_fee
        if st == "WON" and 0.0 < eff_cost < 1.0:
            recalc_units_pnl = round((1.0 - eff_cost) / eff_cost, 4)
        elif st == "LOST":
            recalc_units_pnl = -1.0
        else:
            recalc_units_pnl = 0.0

    dedup_failures = list(dict.fromkeys(reval_failures))
    return {
        "issuance_id": record.get("issuance_id"),
        "provider": record.get("provider") or record.get("agent"),
        "sport": record.get("sport"),
        "model_version": record.get("model_version"),
        "matchup": record.get("matchup"),
        "market": record.get("market"),
        "selection": record.get("selection"),
        "scheduled_start_utc": record.get("scheduled_start_utc"),
        "original_flags": orig_flags,
        "original_fee": orig_fee,
        "canonical_fee": canon_fee,
        "price": px,
        "probability": prob,
        "original_edge": _num_or_none(record.get("edge")),
        "recalculated_edge": recalc_edge,
        "current_status": st,
        "recalculated_units_pnl": recalc_units_pnl,
        "revalidation_passed": len(dedup_failures) == 0,
        "revalidation_failures": dedup_failures,
        "original_record_preserved_immutable": True,
    }
