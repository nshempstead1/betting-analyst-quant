"""Human-Run Polymarket US Account Reader, Balance-Based Unit Sizer & Order Helper (Workflows c & d).

Strictly adheres to Polymarket US Retail API safety rules (no retail sandbox — every live order is real money):
  - Keys come ONLY from `POLYMARKET_KEY_ID` and `POLYMARKET_SECRET_KEY` in `os.environ` (never `.env`, never CLI args).
  - Never prints keys, environment variables, or signing headers.
  - `account`   : Authenticated read of balances, open orders, positions & balance-based unit ladder.
  - `units`     : Keyless/offline balance-based unit sizing calculator for any contract price.
  - `preview`   : Full tick/min-qty/BBO/buying-power validation + `POST /v1/order/preview` table (places NO order).
  - `submit`    : HUMAN-RUN ONLY. Refuses to submit unless BOTH `POLYMARKET_LIVE_TRADING=1` AND `--confirm-live`
                  are explicitly set by the human. Previews first, submits ONCE (never retries), logs audit trail.
  - `status`    : Authenticated read of `GET /v1/order/{id}` (`state`, `cumQuantity`, `leavesQuantity`, `avgPx`).
  - `reconcile` : Read-only open-orders + recent trade activities lookup for ambiguous/timeout recovery.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path
from typing import Any

from polymarket_us import PolymarketUS

from betting_analyst.pm_us_fees import COMBO_P8_TERM_START_UTC, combo_taker_fee_estimate
from betting_analyst.pm_us_paper import DEFAULT_LEDGER_DIR, DEFAULT_TAKER_FEE_THETA

DEFAULT_ORDER_AUDIT_LOG = DEFAULT_LEDGER_DIR / "pm_us_order_audit.jsonl"

VALID_TIFS: dict[str, str] = {
    "IOC": "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL",
    "GTC": "TIME_IN_FORCE_GOOD_TILL_CANCEL",
    "GTD": "TIME_IN_FORCE_GOOD_TILL_DATE",
    "FOK": "TIME_IN_FORCE_FILL_OR_KILL",
}

INTENT_MAP: dict[tuple[str, str], str] = {
    ("BUY", "YES"): "ORDER_INTENT_BUY_LONG",
    ("SELL", "YES"): "ORDER_INTENT_SELL_LONG",
    ("BUY", "NO"): "ORDER_INTENT_BUY_SHORT",
    ("SELL", "NO"): "ORDER_INTENT_SELL_SHORT",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_audit(entry: dict[str, Any], audit_path: Path = DEFAULT_ORDER_AUDIT_LOG) -> None:
    """Append a timestamped audit entry (NEVER includes keys or auth headers)."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp_utc": _utc_now(), **entry}
    with audit_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def build_authenticated_client() -> PolymarketUS:
    """Build an authenticated Polymarket US client strictly from process environment variables."""
    key_id = os.environ.get("POLYMARKET_KEY_ID", "").strip()
    secret = os.environ.get("POLYMARKET_SECRET_KEY", "").strip()
    if not key_id or not secret:
        raise RuntimeError(
            "Missing POLYMARKET_KEY_ID or POLYMARKET_SECRET_KEY in your shell environment. "
            "Create keys at https://polymarket.us/developer and export them in your terminal (never in chat or source)."
        )
    return PolymarketUS(key_id=key_id, secret_key=secret)


def compute_gross_fee_usd(
    contracts: float,
    price_paid: Decimal,
    theta: Decimal = Decimal(str(DEFAULT_TAKER_FEE_THETA)),
    post_only: bool = False,
) -> Decimal:
    """Worst-case gross taker fee (rounded up to the cent) per https://docs.polymarket.us/fees.md."""
    if post_only or contracts <= 0:
        return Decimal("0.00")
    raw = theta * Decimal(str(contracts)) * price_paid * (Decimal("1") - price_paid)
    return raw.quantize(Decimal("0.01"), rounding=ROUND_CEILING)


def compute_unit_ladder(
    buying_power_usd: float,
    unit_pct: float = 1.0,
    max_single_units: float = 2.0,
    max_slate_pct: float = 100.0,
) -> dict[str, float]:
    """Compute balance-based staking units from live Polymarket US buying power."""
    bp = max(0.0, float(buying_power_usd))
    u_pct = max(0.1, min(25.0, float(unit_pct)))
    one_unit = round(bp * (u_pct / 100.0), 2)
    return {
        "buying_power_usd": round(bp, 2),
        "unit_pct": u_pct,
        "half_unit_usd": round(one_unit * 0.5, 2),
        "one_unit_usd": one_unit,
        "one_half_unit_usd": round(one_unit * 1.5, 2),
        "max_single_bet_usd": round(one_unit * max_single_units, 2),
        "max_slate_exposure_usd": round(bp * (max_slate_pct / 100.0), 2),
        "max_slate_pct": float(max_slate_pct),
    }


def size_contracts_for_units(
    buying_power_usd: float,
    units: float,
    price_paid: float,
    unit_pct: float = 1.0,
    min_qty: float = 1.0,
    post_only: bool = False,
) -> dict[str, Any]:
    """Convert a target unit size (e.g. 1.0u of buyingPower) into a whole contract count bounded by gross fee."""
    ladder = compute_unit_ladder(buying_power_usd, unit_pct=unit_pct)
    target_usd = round(ladder["one_unit_usd"] * float(units), 2)
    p_dec = Decimal(str(price_paid))
    fee_per_c = Decimal("0") if post_only else (Decimal(str(DEFAULT_TAKER_FEE_THETA)) * p_dec * (Decimal("1") - p_dec))
    eff_cost = float(p_dec + fee_per_c)
    if eff_cost <= 0 or target_usd <= 0:
        return {"target_usd": target_usd, "contracts": 0, "est_cost_before_fees": 0.0, "max_gross_fee": 0.0, "max_total_cost": 0.0}

    raw_qty = math.floor(target_usd / eff_cost)
    qty = max(int(math.ceil(min_qty)), raw_qty) if target_usd >= float(p_dec) * min_qty else 0
    # Ensure gross fee rounding doesn't exceed buying power
    while qty > 0:
        base_cost = Decimal(str(qty)) * p_dec
        gross_fee = compute_gross_fee_usd(qty, p_dec, post_only=post_only)
        if float(base_cost + gross_fee) <= buying_power_usd + 1e-9:
            return {
                "target_usd": target_usd,
                "contracts": qty,
                "est_cost_before_fees": float(base_cost.quantize(Decimal("0.01"))),
                "max_gross_fee": float(gross_fee),
                "max_total_cost": float((base_cost + gross_fee).quantize(Decimal("0.01"))),
            }
        qty -= 1

    return {"target_usd": target_usd, "contracts": 0, "est_cost_before_fees": 0.0, "max_gross_fee": 0.0, "max_total_cost": 0.0}


def convert_price_to_yes_decimal(side: str, side_price_str: str) -> tuple[Decimal, Decimal]:
    """Return (price_paid_decimal, yes_price_decimal) with exact Decimal arithmetic.

    Polymarket US `price.value` is ALWAYS the YES price. For NO orders at price q, YES price = 1 - q.
    """
    s = side.strip().upper()
    if s not in {"YES", "NO"}:
        raise ValueError(f"Invalid side '{side}'. Must be YES or NO.")
    try:
        paid = Decimal(str(side_price_str).strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal price '{side_price_str}'.") from exc
    yes_px = paid if s == "YES" else (Decimal("1") - paid)
    return paid, yes_px


def validate_tick_and_range(yes_price: Decimal, tick: Decimal) -> None:
    """Reject out-of-range (<0.01 or >0.99) or off-tick YES prices (never silently round)."""
    if yes_price < Decimal("0.01") or yes_price > Decimal("0.99"):
        raise ValueError(f"YES price {yes_price} is outside Polymarket US v1 range [0.01, 0.99].")
    if tick <= Decimal("0"):
        raise ValueError(f"Invalid market tick size: {tick}")
    rem = yes_price % tick
    if rem != Decimal("0"):
        raise ValueError(f"YES price {yes_price} is off-tick for tick size {tick} (must be an exact multiple).")


def format_yes_price_str(yes_price: Decimal, tick: Decimal) -> str:
    """Format YES price string matching tick precision (e.g. '0.42' or '0.425')."""
    decimals = max(2, -tick.normalize().as_tuple().exponent)
    return f"{yes_price:.{decimals}f}"


def read_account_snapshot(client: Any, unit_pct: float = 1.0) -> dict[str, Any]:
    """Authenticated read (Workflow c): balances, open positions (paginated), open orders & unit ladder."""
    bal_resp = client.account.balances()
    balances = bal_resp.get("balances") or []
    primary = balances[0] if balances else {}
    current_balance = float(primary.get("currentBalance", 0.0) or 0.0)
    buying_power = float(primary.get("buyingPower", 0.0) or 0.0)
    open_orders_usd = float(primary.get("openOrders", 0.0) or 0.0)
    unsettled_usd = float(primary.get("unsettledFunds", 0.0) or 0.0)
    pending_withdrawals = primary.get("pendingWithdrawals") or []

    # Positions map keyed by market slug (paginate until eof)
    positions: dict[str, Any] = {}
    cursor: str | None = None
    for _ in range(20):
        pos_resp = client.portfolio.positions({"cursor": cursor} if cursor else {})
        chunk = pos_resp.get("positions") or {}
        if isinstance(chunk, dict):
            positions.update(chunk)
        if pos_resp.get("eof", True) or not pos_resp.get("nextCursor"):
            break
        cursor = str(pos_resp["nextCursor"])

    open_orders = (client.orders.list() or {}).get("orders") or []
    ladder = compute_unit_ladder(buying_power, unit_pct=unit_pct)
    return {
        "checked_utc": _utc_now(),
        "current_balance": round(current_balance, 2),
        "buying_power": round(buying_power, 2),
        "open_orders_usd": round(open_orders_usd, 2),
        "unsettled_funds_usd": round(unsettled_usd, 2),
        "pending_withdrawals_count": len(pending_withdrawals),
        "positions": positions,
        "open_orders": open_orders,
        "unit_ladder": ladder,
    }


def format_account_report(snap: dict[str, Any]) -> str:
    lad = snap["unit_ladder"]
    lines = [
        f"\nPOLYMARKET US ACCOUNT SNAPSHOT @ {snap['checked_utc']}",
        "=" * 78,
        f"Current Balance : ${snap['current_balance']:,.2f}",
        f"Buying Power    : ${snap['buying_power']:,.2f}",
        f"Open Orders     : ${snap['open_orders_usd']:,.2f} ({len(snap['open_orders'])} open orders)",
        f"Unsettled Funds : ${snap['unsettled_funds_usd']:,.2f} | Pending Withdrawals: {snap['pending_withdrawals_count']}",
        "",
        f"BALANCE-BASED UNIT SYSTEM ({lad['unit_pct']:.2f}% of Buying Power = 1.0u):",
        f"  0.5u (Lean / B)    : ${lad['half_unit_usd']:,.2f}",
        f"  1.0u (Standard / A): ${lad['one_unit_usd']:,.2f}",
        f"  1.5u (Strong / A+) : ${lad['one_half_unit_usd']:,.2f}",
        f"  2.0u (Max Single)  : ${lad['max_single_bet_usd']:,.2f}",
        f"  Max Daily Exposure : ${lad['max_slate_exposure_usd']:,.2f} ({lad['max_slate_pct']:.0f}% of balance)",
    ]
    active_pos = []
    for slug, info in (snap.get("positions") or {}).items():
        net_s = str(info.get("netPositionDecimal", info.get("netPosition", "0")))
        try:
            net_v = float(net_s)
        except ValueError:
            net_v = 0.0
        if abs(net_v) > 1e-9:
            side_lbl = "YES" if net_v > 0 else "NO"
            active_pos.append(f"  - {slug}: {abs(net_v):g} {side_lbl} (netPositionDecimal={net_s})")
    if active_pos:
        lines.append("\nOpen Positions:")
        lines.extend(active_pos)
    else:
        lines.append("\nOpen Positions: None")
    return "\n".join(lines)


def prepare_and_preview_order(
    client: Any,
    market_slug: str,
    side: str,
    action: str,
    price_paid_str: str,
    quantity: float | None = None,
    units: float | None = None,
    unit_pct: float = 1.0,
    tif_code: str = "IOC",
    post_only: bool = False,
    manual_indicator: str = "MANUAL",
    good_till_time: str | None = None,
    audit_path: Path = DEFAULT_ORDER_AUDIT_LOG,
    *,
    account_snap: dict[str, Any] | None = None,
    market_meta: dict[str, Any] | None = None,
    bbo_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate every Polymarket US safety rule and run `POST /v1/order/preview` (places NO order)."""
    s = side.strip().upper()
    act = action.strip().upper()
    if (act, s) not in INTENT_MAP:
        raise ValueError(f"Unsupported action/side combination: {act} {s}")
    intent = INTENT_MAP[(act, s)]

    tif_key = tif_code.strip().upper()
    if tif_key not in VALID_TIFS:
        raise ValueError(f"Unsupported TIF '{tif_code}'. Allowed: {sorted(VALID_TIFS.keys())} (DAY is disallowed).")
    tif = VALID_TIFS[tif_key]
    if tif_key == "GTD" and not good_till_time:
        raise ValueError("--good-till-time (ISO-8601 UTC) is required when using TIF=GTD.")
    if post_only and tif_key == "IOC":
        raise ValueError("Post-only maker orders cannot use IOC; use --tif GTC or --tif GTD with --post-only.")

    mi_key = manual_indicator.strip().upper()
    if mi_key not in {"MANUAL", "AUTOMATIC"}:
        raise ValueError("--manual-indicator must be MANUAL or AUTOMATIC.")
    manual_ind_val = f"MANUAL_ORDER_INDICATOR_{mi_key}"

    # 1. Fetch market metadata (status, tick, minimumTradeQty)
    if market_meta is not None:
        market = market_meta
    else:
        mkt_resp = client.markets.retrieve_by_slug(market_slug)
        market = mkt_resp.get("market") or mkt_resp
    if market.get("status") != "MARKET_STATUS_OPEN":
        raise ValueError(f"Market {market_slug} is NOT open (status={market.get('status')}).")

    tick = Decimal(str(market.get("orderPriceMinTickSize") or "0.01"))
    min_qty = float(market.get("minimumTradeQty") or 1.0)
    price_paid_dec, yes_price_dec = convert_price_to_yes_decimal(s, price_paid_str)
    validate_tick_and_range(yes_price_dec, tick)
    yes_price_str = format_yes_price_str(yes_price_dec, tick)

    # 2. Check fresh BBO in YES terms
    bbo_checked_utc = _utc_now()
    bbo = bbo_data if bbo_data is not None else ((client.markets.bbo(market_slug) or {}).get("marketData") or {})
    best_bid_val = (bbo.get("bestBid") or {}).get("value")
    best_ask_val = (bbo.get("bestAsk") or {}).get("value")
    best_bid = Decimal(str(best_bid_val)) if best_bid_val is not None else None
    best_ask = Decimal(str(best_ask_val)) if best_ask_val is not None else None

    warnings: list[str] = []
    tolerance = tick * Decimal("3")
    if intent in {"ORDER_INTENT_BUY_LONG", "ORDER_INTENT_SELL_SHORT"}:
        if best_ask is None:
            raise ValueError(f"Market {market_slug} has no bestAsk (null); refusing to price blind.")
        if yes_price_dec > best_ask + tolerance:
            raise ValueError(
                f"Sanity check failed: {intent} YES price {yes_price_dec} exceeds bestAsk {best_ask} by >3 ticks. "
                "Possible YES/NO price mix-up."
            )
        if tif_key == "IOC" and yes_price_dec < best_ask:
            warnings.append(
                f"IOC limit YES price {yes_price_dec} is below bestAsk {best_ask}: it will cancel without filling. "
                "Use --post-only --tif GTC if you want to rest a passive maker bid."
            )
    else:  # SELL_LONG or BUY_SHORT (buying NO)
        if best_bid is None:
            raise ValueError(f"Market {market_slug} has no bestBid (null); refusing to price blind.")
        if yes_price_dec < best_bid - tolerance:
            raise ValueError(
                f"Sanity check failed: {intent} YES price {yes_price_dec} is below bestBid {best_bid} by >3 ticks. "
                "Possible YES/NO price mix-up."
            )
        if tif_key == "IOC" and yes_price_dec > best_bid:
            warnings.append(
                f"IOC limit YES price {yes_price_dec} (NO {price_paid_dec}) is below NO bestAsk ({Decimal('1') - best_bid}): "
                "it will cancel without filling. Use --post-only --tif GTC for a passive maker bid."
            )

    # 3. Read account buyingPower (and positions if SELL)
    acct = account_snap if account_snap is not None else read_account_snapshot(client, unit_pct=unit_pct)
    buying_power = acct["buying_power"]

    if quantity is None and units is not None:
        sized = size_contracts_for_units(
            buying_power_usd=buying_power,
            units=units,
            price_paid=float(price_paid_dec),
            unit_pct=unit_pct,
            min_qty=min_qty,
            post_only=post_only,
        )
        qty = float(sized["contracts"])
        if qty < min_qty:
            raise ValueError(
                f"Unit sizing ({units}u of ${buying_power:.2f} = ${sized['target_usd']:.2f}) "
                f"yields 0 contracts at ${price_paid_dec} (min_qty={min_qty})."
            )
    elif quantity is not None:
        qty = float(quantity)
    else:
        raise ValueError("Provide either --quantity <contracts> or --units <e.g. 1.0>.")

    if qty < min_qty:
        raise ValueError(f"Quantity {qty} is below minimumTradeQty {min_qty} for {market_slug}.")

    # Sells never accidentally open the opposite side
    if act == "SELL":
        pos = (acct.get("positions") or {}).get(market_slug) or {}
        held = float(pos.get("netPositionDecimal", pos.get("netPosition", 0.0)) or 0.0)
        held_side = held if s == "YES" else (-held)
        if held_side <= 0:
            raise ValueError(f"No {s} position held in {market_slug} (netPositionDecimal={held}); sell blocked.")
        if qty > held_side + 1e-9:
            raise ValueError(f"Sell quantity {qty} exceeds held {s} position {held_side}; blocked to prevent flipping sides.")

    max_cost_before_fees = (Decimal(str(qty)) * price_paid_dec).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    max_gross_fee = compute_gross_fee_usd(qty, price_paid_dec, post_only=post_only)
    max_total_cost = max_cost_before_fees + max_gross_fee

    if act == "BUY" and float(max_total_cost) > buying_power + 1e-9:
        raise ValueError(
            f"Insufficient buying power: max cost w/ gross fee = ${max_total_cost:.2f} > buyingPower ${buying_power:.2f}."
        )

    order_payload: dict[str, Any] = {
        "marketSlug": market_slug,
        "intent": intent,
        "type": "ORDER_TYPE_LIMIT",
        "price": {"value": yes_price_str, "currency": "USD"},
        "quantity": int(qty) if qty.is_integer() else qty,
        "tif": tif,
        "manualOrderIndicator": manual_ind_val,
    }
    if post_only:
        order_payload["participateDontInitiate"] = True
    if tif_key == "GTD" and good_till_time:
        order_payload["goodTillTime"] = good_till_time

    # 4. Run authenticated POST /v1/order/preview (never submits a real order)
    preview_resp = client.orders.preview({"request": order_payload})
    preview_order = preview_resp.get("order") or preview_resp

    result = {
        "market_title": str(market.get("question") or market.get("title") or market_slug),
        "market_slug": market_slug,
        "action_words": f"{act.title()} {s}: {market.get('title') or market.get('question') or market_slug}",
        "side": s,
        "action": act,
        "price_paid_str": str(price_paid_dec),
        "yes_price_sent": yes_price_str,
        "tick": str(tick),
        "min_qty": min_qty,
        "quantity": order_payload["quantity"],
        "order_type": order_payload["type"],
        "tif": tif,
        "post_only": post_only,
        "manual_order_indicator": manual_ind_val,
        "max_cost_before_fees": float(max_cost_before_fees),
        "max_gross_fee": float(max_gross_fee),
        "max_total_cost": float(max_total_cost),
        "buying_power": buying_power,
        "bbo_yes_bid": str(best_bid) if best_bid is not None else "null",
        "bbo_yes_ask": str(best_ask) if best_ask is not None else "null",
        "bbo_checked_utc": bbo_checked_utc,
        "warnings": warnings,
        "order_payload": order_payload,
        "preview_response": preview_order,
    }
    _append_audit({"event": "preview", "market_slug": market_slug, "order_payload": order_payload, "preview": preview_order}, audit_path)
    return result


def format_preview_table(res: dict[str, Any]) -> str:
    lines = [
        "\nPOLYMARKET US ORDER PREVIEW TABLE (NO ORDER PLACED)",
        "=" * 86,
        f"  Market Title           : {res['market_title']}",
        f"  Market Slug            : {res['market_slug']} (tick={res['tick']}, minQty={res['min_qty']})",
        f"  Action                 : {res['action_words']}",
        f"  Price Paid ({res['side']:<3})        : ${res['price_paid_str']} per contract",
        f"  YES price.value Sent   : ${res['yes_price_sent']}",
        f"  Quantity               : {res['quantity']} contracts",
        f"  Type / TIF             : {res['order_type']} / {res['tif']}" + (" (POST-ONLY MAKER)" if res["post_only"] else ""),
        f"  manualOrderIndicator   : {res['manual_order_indicator']}",
        f"  Max Cost Before Fees   : ${res['max_cost_before_fees']:.2f}",
        f"  Worst-Case Gross Fee   : ${res['max_gross_fee']:.2f} (see https://docs.polymarket.us/fees.md; 70% API taker rebate thru Dec 31, 2026)",
        f"  Buying Power Available : ${res['buying_power']:.2f}",
        f"  Live YES BBO           : Bid ${res['bbo_yes_bid']} / Ask ${res['bbo_yes_ask']} (checked {res['bbo_checked_utc']})",
        f"  Preview Returned       : {json.dumps(res['preview_response'])}",
        "=" * 86,
    ]
    for w in res.get("warnings") or []:
        lines.append(f"  [!] WARNING: {w}")
    return "\n".join(lines)


def execute_single_order_gateway(
    client: Any,
    preview_result: dict[str, Any],
    confirm_live: bool = False,
    audit_path: Path = DEFAULT_ORDER_AUDIT_LOG,
) -> dict[str, Any]:
    """Single gated order-submission function. Dry-run unless BOTH POLYMARKET_LIVE_TRADING=1 AND confirm_live=True."""
    payload = preview_result["order_payload"]
    live_env = os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1"

    if not (live_env and confirm_live):
        dry_res = {
            "mode": "DRY_RUN",
            "submitted": False,
            "reason": "Set POLYMARKET_LIVE_TRADING=1 in your terminal AND pass --confirm-live to submit a real order.",
            "order_payload": payload,
        }
        _append_audit({"event": "dry_run_order", **dry_res}, audit_path)
        return dry_res

    # Live single-shot create (NEVER retries!)
    try:
        resp = client.orders.create(payload)
        out = {
            "mode": "LIVE",
            "submitted": True,
            "order_id": resp.get("id"),
            "response": resp,
            "order_payload": payload,
        }
        _append_audit({"event": "live_order_submitted", **out}, audit_path)
        return out
    except Exception as exc:
        err_out = {
            "mode": "LIVE_ERROR_AMBIGUOUS",
            "submitted": False,
            "error": str(exc),
            "action_required": (
                "DO NOT RERUN BLINDLY. Run `python -m betting_analyst.pm_us_trade reconcile --slug "
                f"{payload['marketSlug']}` to verify open orders and recent trade fills first."
            ),
            "order_payload": payload,
        }
        _append_audit({"event": "live_order_error", **err_out}, audit_path)
        return err_out


def retrieve_order_status(client: Any, order_id: str, audit_path: Path = DEFAULT_ORDER_AUDIT_LOG) -> dict[str, Any]:
    """Authenticated read (Workflow d step 5): fetch order state, fills, and avgPx."""
    resp = client.orders.retrieve(order_id)
    order = resp.get("order") or resp
    summary = {
        "checked_utc": _utc_now(),
        "order_id": order_id,
        "state": order.get("state"),
        "cumQuantity": order.get("cumQuantity"),
        "leavesQuantity": order.get("leavesQuantity"),
        "avgPx": order.get("avgPx"),
        "marketSlug": order.get("marketSlug"),
        "rejectReason": order.get("rejectReason") or order.get("reason") or order.get("errorMessage"),
        "raw": order,
    }
    _append_audit({"event": "order_status", "order_id": order_id, "state": summary["state"], "cumQuantity": summary["cumQuantity"]}, audit_path)
    return summary



_TERMINAL_STATES = {"FILLED", "CANCELED", "REJECTED", "EXPIRED"}
_PENDING_STATES = {"PENDING_NEW", "PENDING_RISK", "PENDING_REPLACE", "PENDING_CANCEL"}
_NEEDS_TERMINAL_TIFS = {"TIME_IN_FORCE_IMMEDIATE_OR_CANCEL", "TIME_IN_FORCE_FILL_OR_KILL"}

REJECT_HELP: dict[str, str] = {
    "INSUFFICIENT_CREDIT_LIMIT": (
        "Insufficient buying power. The exchange credit-checks the FULL quantity "
        "(qty x limit price + fees) and counts your resting orders. Cancel resting orders or reduce the size."
    ),
    "PRICE_OUT_OF_BOUNDS": "Limit price outside the allowed 0.01 to 0.99 range.",
    "INVALID_PRICE_INCREMENT": "Limit price is not a multiple of this market's tick size.",
    "INCORRECT_QUANTITY": "Quantity is below the market minimum or not on its share increment.",
    "NO_LIQUIDITY": "No liquidity available for this order.",
    "EXCHANGE_CLOSED": "The exchange or this market is closed right now.",
    "UNKNOWN_MARKET": "The exchange does not recognise this market.",
    "INCORRECT_ORDER_TYPE": "This order type is not valid for the market.",
}


def _norm_state(state: Any) -> str:
    s = str(state or "").strip().upper()
    return s[len("ORDER_STATE_"):] if s.startswith("ORDER_STATE_") else s


def _reject_reason_of(order: dict[str, Any]) -> str | None:
    """Find a reject reason under whichever key the API uses (matched case-insensitively on 'reject')."""
    for k, v in order.items():
        if "reject" in str(k).lower() and v not in (None, "", 0):
            s = str(v).strip()
            return s[len("ORD_REJECT_REASON_"):] if s.upper().startswith("ORD_REJECT_REASON_") else s
    for k in ("reason", "errorMessage"):
        if order.get(k):
            return str(order[k])
    return None


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def classify_order_outcome(order: dict[str, Any] | None, *, tif: str = "", requested_qty: Any = None) -> dict[str, Any]:
    """Turn an exchange order object into a plain-English outcome (pure; no I/O)."""
    if not order:
        return {
            "outcome": "UNKNOWN", "severity": "warn", "terminal": False, "state": None,
            "headline": "Could not confirm the result",
            "detail": "No order status came back. Check My Account (open orders and recent trades) before resubmitting.",
            "filled_qty": None, "avg_px": None, "reject_reason": None,
        }
    state = _norm_state(order.get("state"))
    cum, leaves, avg = _f(order.get("cumQuantity")), order.get("leavesQuantity"), order.get("avgPx")
    if isinstance(avg, dict):
        avg = avg.get("value")
    reject = _reject_reason_of(order)
    is_ioc = "IMMEDIATE_OR_CANCEL" in tif or "FILL_OR_KILL" in tif
    base = {"state": state, "filled_qty": cum, "avg_px": avg, "reject_reason": reject, "leaves_qty": leaves}
    req = f" of {requested_qty}" if requested_qty not in (None, "") else ""

    if state == "REJECTED":
        help_txt = REJECT_HELP.get((reject or "").upper(), "")
        return {**base, "outcome": "REJECTED", "severity": "bad", "terminal": True,
                "headline": "Rejected by the exchange" + (f": {reject}" if reject else ""),
                "detail": help_txt or "The exchange refused the order; nothing was bought. No fee is charged on rejects."}
    if state == "FILLED":
        return {**base, "outcome": "FILLED", "severity": "ok", "terminal": True,
                "headline": f"Filled {cum:g}{req} contracts" + (f" at avg {avg}" if avg else ""),
                "detail": "Fees are charged at the fill; any API taker rebate is paid daily."}
    if state in {"CANCELED", "EXPIRED"}:
        if cum > 0:
            return {**base, "outcome": "PARTIAL_FILL", "severity": "warn", "terminal": True,
                    "headline": f"Partly filled: {cum:g}{req} contracts, remainder cancelled",
                    "detail": "Only the quantity available at your limit price traded." if is_ioc else "The order ended before filling completely."}
        if reject:
            help_txt = REJECT_HELP.get(reject.upper(), "")
            return {**base, "outcome": "REJECTED", "severity": "bad", "terminal": True,
                    "headline": f"Cancelled by the exchange: {reject}", "detail": help_txt}
        return {**base, "outcome": "NO_FILL", "severity": "bad", "terminal": True,
                "headline": "Not filled: nothing traded, order cancelled" if is_ioc else "Cancelled without a fill",
                "detail": ("An IOC fills only what is available at or better than your limit at that instant. "
                           "Likely causes: limit below the current ask, the ask size was taken first, or a buying-power / "
                           "self-match check on the exchange side. Compare the limit with the live ask, and check for "
                           "resting orders that tie up buying power.") if is_ioc else ""}
    if state == "PARTIALLY_FILLED":
        return {**base, "outcome": "PARTIAL_RESTING", "severity": "warn", "terminal": not is_ioc,
                "headline": f"Partly filled: {cum:g}{req}, remainder resting",
                "detail": "The unfilled part is still on the book."}
    if state == "NEW":
        return {**base, "outcome": "RESTING", "severity": "ok" if not is_ioc else "warn", "terminal": not is_ioc,
                "headline": "Resting on the book, no fill yet",
                "detail": "Maker orders pay no fee. They fill only when the queue ahead of you trades through."}
    if state in _PENDING_STATES:
        return {**base, "outcome": "PENDING", "severity": "warn", "terminal": False,
                "headline": "Still pending at the exchange", "detail": "Not final yet. Check My Account shortly."}
    return {**base, "outcome": "UNKNOWN", "severity": "warn", "terminal": False,
            "headline": f"Unrecognised order state {state or '?'}", "detail": "Check My Account before resubmitting."}


def resolve_order_outcome(
    client: Any,
    order_id: str,
    *,
    tif: str = "",
    requested_qty: Any = None,
    attempts: int = 5,
    delay: float = 0.35,
    sleep: Any = time.sleep,
    audit_path: Path = DEFAULT_ORDER_AUDIT_LOG,
) -> dict[str, Any]:
    """Poll a just-submitted order until it reaches a final outcome. READ-ONLY: never submits,
    modifies, cancels or retries an order; only calls GET /v1/order/{id}.

    The submit response returns before the exchange has finished (executions is always [] and
    rejects such as insufficient buying power arrive afterwards), so one immediate lookup
    often sees nothing useful. IOC/FOK orders wait for a terminal state; resting orders wait
    until they leave PENDING_*.
    """
    needs_terminal = any(t in tif for t in ("IMMEDIATE_OR_CANCEL", "FILL_OR_KILL"))
    last_order: dict[str, Any] | None = None
    last_err: str | None = None
    polls = 0
    for i in range(max(1, int(attempts))):
        polls += 1
        try:
            resp = client.orders.retrieve(order_id)
            last_order = (resp.get("order") or resp) if isinstance(resp, dict) else None
            last_err = None
        except Exception as exc:  # noqa: BLE001 - lookup is best-effort and must never raise into the submit path
            last_err = str(exc)
        if last_order is not None:
            st = _norm_state(last_order.get("state"))
            done = (st in _TERMINAL_STATES) if needs_terminal else (st not in _PENDING_STATES and st != "")
            if done:
                break
        if i < attempts - 1:
            sleep(delay)
    out = classify_order_outcome(last_order, tif=tif, requested_qty=requested_qty)
    if last_order is None and last_err:
        out["detail"] = f"{out['detail']} (lookup error: {last_err[:160]})"
    out["order_id"] = order_id
    out["polls"] = polls
    out["checked_utc"] = _utc_now()
    out["status_summary"] = {
        "state": (last_order or {}).get("state"),
        "cumQuantity": (last_order or {}).get("cumQuantity"),
        "leavesQuantity": (last_order or {}).get("leavesQuantity"),
        "avgPx": (last_order or {}).get("avgPx"),
        **({"error": last_err} if last_err and last_order is None else {}),
    }
    try:
        _append_audit(
            {"event": "order_outcome", "order_id": order_id, "outcome": out["outcome"], "state": out.get("state"),
             "filled_qty": out.get("filled_qty"), "reject_reason": out.get("reject_reason"), "polls": polls, "tif": tif},
            audit_path,
        )
    except Exception:  # noqa: BLE001
        pass
    return out


def reconcile_market_orders(client: Any, market_slug: str) -> dict[str, Any]:
    """Read-only ambiguous-result lookup: open orders + recent trade activities for a market slug."""
    open_orders = (client.orders.list({"slugs": [market_slug]}) or {}).get("orders") or []
    acts = (client.portfolio.activities({"limit": 15, "marketSlug": market_slug}) or {}).get("activities") or []
    return {
        "checked_utc": _utc_now(),
        "market_slug": market_slug,
        "open_orders": open_orders,
        "recent_activities": acts,
    }


def cancel_single_order_gateway(
    client: Any,
    order_id: str,
    market_slug: str,
    confirm_live: bool = False,
    audit_path: Path = DEFAULT_ORDER_AUDIT_LOG,
) -> dict[str, Any]:
    """Single gated cancel function by explicit order_id + marketSlug (NEVER bare cancel_all).

    Dry-run by default unless BOTH `POLYMARKET_LIVE_TRADING=1` AND `confirm_live=True`.
    """
    oid = str(order_id or "").strip()
    slug = str(market_slug or "").strip()
    if not oid or not slug:
        raise ValueError("Both non-empty order_id and market_slug are required to cancel an order.")

    live_env = os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1"
    if not (live_env and confirm_live):
        dry_res = {
            "mode": "DRY_RUN",
            "canceled": False,
            "order_id": oid,
            "market_slug": slug,
            "reason": "Set POLYMARKET_LIVE_TRADING=1 in your server env AND confirm to cancel a live order.",
        }
        _append_audit({"event": "dry_run_cancel", **dry_res}, audit_path)
        return dry_res

    try:
        client.orders.cancel(oid, {"marketSlug": slug})
        status = retrieve_order_status(client, oid, audit_path=audit_path)
        out = {
            "mode": "LIVE",
            "canceled": True,
            "order_id": oid,
            "market_slug": slug,
            "status": status,
        }
        _append_audit({"event": "live_order_canceled", "order_id": oid, "market_slug": slug, "state": status.get("state")}, audit_path)
        return out
    except Exception as exc:
        err_out = {
            "mode": "LIVE_ERROR_AMBIGUOUS",
            "canceled": False,
            "order_id": oid,
            "market_slug": slug,
            "error": str(exc),
        }
        _append_audit({"event": "live_cancel_error", **err_out}, audit_path)
        return err_out


def prepare_and_preview_slate_orders(
    client: Any,
    plays: list[dict[str, Any]],
    budget_usd: float | None = None,
    order_style: str = "maker",
    manual_indicator: str = "MANUAL",
    max_single_pct: float = 25.0,
    max_per_game_pct: float = 35.0,
    top_n: int = 8,
    min_play_usd: float = 50.0,
    skip_existing: bool = True,
    sizing_strategy: str = "ev_weighted",
    audit_path: Path = DEFAULT_ORDER_AUDIT_LOG,
) -> dict[str, Any]:
    """Allocate available Polymarket US buyingPower across selected/top EV plays and preview every order live (places NO orders)."""
    from betting_analyst.pm_us_allocator import allocate_budget_across_plays

    style = str(order_style or "maker").strip().lower()
    if style not in {"maker", "ioc"}:
        raise ValueError("order_style must be 'maker' (GTC post-only, $0 fee) or 'ioc' (instant limit).")
    post_only = style == "maker"
    tif_code = "GTC" if post_only else "IOC"

    acct = read_account_snapshot(client)
    buying_power = float(acct.get("buying_power", 0.0) or 0.0)
    req_budget = buying_power if (budget_usd is None or float(budget_usd) <= 0.0) else float(budget_usd)
    eff_budget = round(min(req_budget, buying_power), 2)

    held_slugs: set[str] = set()
    for sl, info in (acct.get("positions") or {}).items():
        try:
            if abs(float(info.get("netPositionDecimal", info.get("netPosition", 0)) or 0)) > 1e-9:
                held_slugs.add(str(sl))
        except (TypeError, ValueError):
            pass
    open_slugs = {str(o.get("marketSlug") or "") for o in (acct.get("open_orders") or []) if o.get("marketSlug")}

    eligible: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for p in plays:
        slug = str(p.get("market_slug") or "")
        if not slug:
            continue
        if p.get("confidence_tier") == "CHECK INJURY" or p.get("signal_rank") == 0:
            skipped.append({"market_slug": slug, "selection": str(p.get("selection") or slug), "reason": "CHECK INJURY guardrail"})
            continue
        if skip_existing and (slug in held_slugs or slug in open_slugs):
            skipped.append({"market_slug": slug, "selection": str(p.get("selection") or slug), "reason": "Already held or open order"})
            continue
        eligible.append(p)

    if eff_budget < 5.0 or not eligible:
        return {
            "checked_utc": _utc_now(),
            "buying_power": buying_power,
            "budget_requested": round(req_budget, 2),
            "effective_budget": eff_budget,
            "order_style": style,
            "tif": VALID_TIFS[tif_code],
            "post_only": post_only,
            "total_max_cost_before_fees": 0.0,
            "total_max_gross_fee": 0.0,
            "total_max_cost": 0.0,
            "orders": [],
            "skipped": skipped,
        }

    # If the user focused on a 1-2 game slate (e.g. Monday Night Football) or selected a few specific legs,
    # automatically lift per-game concentration caps so their chosen budget deploys cleanly across those plays.
    unique_games = {str(p.get("event_slug") or p.get("matchup") or p.get("market_slug")) for p in eligible}
    eff_game_cap = 100.0 if len(unique_games) <= 2 else max_per_game_pct
    eff_single_cap = max(max_single_pct, min(100.0, round((100.0 / max(1, len(eligible))) + 15.0, 1))) if len(eligible) <= 5 else max_single_pct
    eff_min = min(float(min_play_usd), eff_budget)

    strat = str(sizing_strategy or "ev_weighted").strip().lower()
    if strat == "equal":
        max_n_eq = max(1, int(eff_budget // max(eff_min, 1.0)))
        chosen = eligible[: min(top_n, max_n_eq)]
        each_usd = round(eff_budget / max(1, len(chosen)), 2)
        allocated = [
            {
                "slug": str(p["market_slug"]),
                "side": str(p.get("side") or "YES").upper(),
                "label": str(p.get("selection") or p["market_slug"]),
                "sport": str(p.get("sport") or ""),
                "blended_prob": float(p.get("combined_prob") or p.get("blended_prob") or 0.0),
                "max_usd_per_order": each_usd,
            }
            for p in chosen
        ]
    else:
        allocated = allocate_budget_across_plays(
            eligible,
            total_budget_usd=eff_budget,
            mode="game" if len(unique_games) <= 1 else "slate",
            top_n=top_n,
            max_single_pct=eff_single_cap,
            max_per_game_pct=eff_game_cap,
            min_play_usd=eff_min,
            theta=0.0 if post_only else DEFAULT_TAKER_FEE_THETA,
        )
    play_by_slug = {str(p.get("market_slug") or ""): p for p in eligible}

    previewed: list[dict[str, Any]] = []
    remaining_bp = eff_budget
    total_before_fees = Decimal("0.00")
    total_fees = Decimal("0.00")

    for row in allocated:
        slug = str(row.get("slug") or row.get("market_slug") or "")
        side = str(row.get("side") or "YES").upper()
        src = play_by_slug.get(slug) or {}
        sel_lbl = str(src.get("selection") or row.get("label") or row.get("selection") or slug)
        comb_prob = float(src.get("combined_prob") or src.get("blended_prob") or row.get("blended_prob") or 0.0)
        target_usd = min(float(row.get("max_usd_per_order") or row.get("allocated_usd") or 0.0), remaining_bp)
        if not slug or target_usd < 1.0:
            continue

        try:
            mkt_resp = client.markets.retrieve_by_slug(slug)
            mkt = mkt_resp.get("market") or mkt_resp
            if mkt.get("status") != "MARKET_STATUS_OPEN":
                skipped.append({"market_slug": slug, "selection": str(row.get("selection") or slug), "reason": f"Market not open ({mkt.get('status')})"})
                continue
            tick = Decimal(str(mkt.get("orderPriceMinTickSize") or "0.01"))
            min_qty = float(mkt.get("minimumTradeQty") or 1.0)
            bbo = (client.markets.bbo(slug) or {}).get("marketData") or {}
            bb_raw = (bbo.get("bestBid") or {}).get("value")
            ba_raw = (bbo.get("bestAsk") or {}).get("value")
            bb = Decimal(str(bb_raw)) if bb_raw is not None else None
            ba = Decimal(str(ba_raw)) if ba_raw is not None else None

            if side == "YES":
                if ba is None:
                    skipped.append({"market_slug": slug, "selection": str(row.get("selection") or slug), "reason": "Live bestAsk is null"})
                    continue
                if post_only:
                    # Rest 1 tick below bestAsk (or at bestBid if spread is already 1 tick) so post-only won't cross
                    cand_px = ba - tick
                    if bb is not None and cand_px < bb:
                        cand_px = bb
                    live_px = max(Decimal("0.01"), min(Decimal("0.99"), cand_px))
                else:
                    live_px = ba
            else:
                if bb is None:
                    skipped.append({"market_slug": slug, "selection": str(row.get("selection") or slug), "reason": "Live bestBid is null"})
                    continue
                no_ask = Decimal("1") - bb
                if post_only:
                    # Rest 1 tick below NO ask (i.e. YES price = bestBid + tick)
                    cand_yes = bb + tick
                    if ba is not None and cand_yes > ba:
                        cand_yes = ba
                    live_px = max(Decimal("0.01"), min(Decimal("0.99"), Decimal("1") - cand_yes))
                else:
                    live_px = no_ask

            # Re-verify positive edge against live BBO so stale snapshot prices are never submitted
            fee_1 = Decimal("0") if post_only else (Decimal(str(DEFAULT_TAKER_FEE_THETA)) * live_px * (Decimal("1") - live_px))
            live_eff = float(live_px + fee_1)
            if comb_prob > 0 and live_eff >= comb_prob - 0.005:
                skipped.append(
                    {
                        "market_slug": slug,
                        "selection": str(row.get("selection") or slug),
                        "reason": f"Live price {live_px*100:.1f}c moved past fair value ({comb_prob*100:.1f}%)",
                    }
                )
                continue

            qty = int(math.floor(target_usd / max(live_eff, 0.01)))
            while qty >= int(math.ceil(min_qty)):
                c_base = (Decimal(str(qty)) * live_px).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
                c_fee = compute_gross_fee_usd(qty, live_px, post_only=post_only)
                if float(c_base + c_fee) <= remaining_bp + 1e-9:
                    break
                qty -= 1
            if qty < int(math.ceil(min_qty)):
                skipped.append({"market_slug": slug, "selection": str(row.get("selection") or slug), "reason": "Below minimumTradeQty for remaining budget"})
                continue

            prev = prepare_and_preview_order(
                client=client,
                market_slug=slug,
                side=side,
                action="BUY",
                price_paid_str=format_yes_price_str(live_px, tick),
                quantity=float(qty),
                tif_code=tif_code,
                post_only=post_only,
                manual_indicator=manual_indicator,
                audit_path=audit_path,
                account_snap=acct,
                market_meta=mkt,
                bbo_data=bbo,
            )
            prev["selection"] = sel_lbl
            prev["sport"] = str(src.get("sport") or row.get("sport") or "")
            prev["matchup"] = str(src.get("matchup") or row.get("matchup") or "")
            prev["combined_prob"] = round(comb_prob, 4)
            prev["live_ev_pct"] = round(((comb_prob / live_eff) - 1.0) * 100.0, 2) if comb_prob > 0 and live_eff > 0 else None
            previewed.append(prev)
            total_before_fees += Decimal(str(prev["max_cost_before_fees"]))
            total_fees += Decimal(str(prev["max_gross_fee"]))
            remaining_bp = max(0.0, remaining_bp - float(prev["max_total_cost"]))
            time.sleep(0.25)
        except Exception as exc:
            err_txt = str(exc)
            if "1015" in err_txt or "rate limit" in err_txt.lower() or "429" in err_txt:
                err_txt = "Rate limited by Polymarket US (HTTP 429/1015) — wait 15s and preview again"
                time.sleep(1.5)
            elif "<html" in err_txt.lower():
                err_txt = "Upstream gateway error — retry preview shortly"
            skipped.append({"market_slug": slug, "selection": sel_lbl, "reason": err_txt})

    return {
        "checked_utc": _utc_now(),
        "buying_power": buying_power,
        "budget_requested": round(req_budget, 2),
        "effective_budget": eff_budget,
        "order_style": style,
        "tif": VALID_TIFS[tif_code],
        "post_only": post_only,
        "total_max_cost_before_fees": float(total_before_fees.quantize(Decimal("0.01"))),
        "total_max_gross_fee": float(total_fees.quantize(Decimal("0.01"))),
        "total_max_cost": float((total_before_fees + total_fees).quantize(Decimal("0.01"))),
        "orders": previewed,
        "skipped": skipped,
    }


def _clean_api_err(exc: Exception) -> str:
    txt = str(exc)
    if "1015" in txt or "rate limit" in txt.lower() or "429" in txt:
        return "Rate limited by Polymarket US (HTTP 429/1015) — wait 15s and retry"
    if "<html" in txt.lower():
        return "Upstream gateway error — retry shortly"
    return txt


def _live_side_price_from_bbo(
    side: str,
    bbo: dict[str, Any],
    tick: Decimal,
    post_only: bool,
) -> Decimal | None:
    bb_raw = (bbo.get("bestBid") or {}).get("value")
    ba_raw = (bbo.get("bestAsk") or {}).get("value")
    bb = Decimal(str(bb_raw)) if bb_raw is not None else None
    ba = Decimal(str(ba_raw)) if ba_raw is not None else None
    if side == "YES":
        if ba is None:
            return None
        if post_only:
            cand = ba - tick
            if bb is not None and cand < bb:
                cand = bb
            return max(Decimal("0.01"), min(Decimal("0.99"), cand))
        return ba
    if bb is None:
        return None
    if post_only:
        cand_yes = bb + tick
        if ba is not None and cand_yes > ba:
            cand_yes = ba
        return max(Decimal("0.01"), min(Decimal("0.99"), Decimal("1") - cand_yes))
    return Decimal("1") - bb


def prepare_and_preview_custom_orders(
    client: Any,
    items: list[dict[str, Any]],
    order_style: str = "maker",
    manual_indicator: str = "MANUAL",
    audit_path: Path = DEFAULT_ORDER_AUDIT_LOG,
) -> dict[str, Any]:
    """Preview an exact user-selected list of bets with explicit per-bet USD stakes (places NO orders).

    Supports `order_style`:
      - `'maker'` : Resting Post-Only GTC limit ($0 fee)
      - `'ioc'`   : Immediate-or-Cancel limit at live Ask
      - `'split'` : Hybrid 50/50 (50% Instant IOC at Ask + 50% $0-fee Maker GTC at Bid)
    """
    from betting_analyst.pm_us_paper import polymarket_us_net_api_taker_theta

    style = str(order_style or "maker").strip().lower()
    if style not in {"maker", "ioc", "split"}:
        raise ValueError("order_style must be 'maker', 'ioc', or 'split'.")

    acct = read_account_snapshot(client)
    buying_power = float(acct.get("buying_power", 0.0) or 0.0)
    remaining_bp = buying_power

    _, active_rebate_rate = polymarket_us_net_api_taker_theta()
    previewed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    total_before_fees = Decimal("0.00")
    total_fees = Decimal("0.00")

    for item in items:
        slug = str(item.get("market_slug") or "").strip()
        side = str(item.get("side") or "YES").strip().upper()
        sel_lbl = str(item.get("selection") or slug)
        stake_usd = float(item.get("stake_usd") or 0.0)
        custom_px = item.get("price_paid")
        item_style = str(item.get("order_style") or style).strip().lower()
        if item_style not in {"maker", "ioc", "split"}:
            item_style = style

        if not slug or stake_usd < 0.50:
            skipped.append({"market_slug": slug, "selection": sel_lbl, "reason": "Stake must be >= $0.50"})
            continue

        try:
            mkt_resp = client.markets.retrieve_by_slug(slug)
            mkt = mkt_resp.get("market") or mkt_resp
            if mkt.get("status") != "MARKET_STATUS_OPEN":
                skipped.append({"market_slug": slug, "selection": sel_lbl, "reason": f"Market not open ({mkt.get('status')})"})
                continue
            tick = Decimal(str(mkt.get("orderPriceMinTickSize") or "0.01"))
            min_qty = float(mkt.get("minimumTradeQty") or 1.0)
            bbo = (client.markets.bbo(slug) or {}).get("marketData") or {}

            if item_style == "split":
                half_ioc = round(stake_usd * 0.5, 2)
                half_mkr = round(max(0.0, stake_usd - half_ioc), 2)
                legs = [
                    (False, "IOC", half_ioc, f"{sel_lbl} [50% IOC]", None),
                    (True, "GTC", half_mkr, f"{sel_lbl} [50% MAKER $0]", None),
                ]
            else:
                is_po = item_style == "maker"
                legs = [(is_po, "GTC" if is_po else "IOC", stake_usd, sel_lbl, custom_px)]

            for post_only, tif_code, leg_stake, leg_label, leg_custom_px in legs:
                if leg_stake < 0.50:
                    continue
                if leg_custom_px not in (None, ""):
                    live_px = Decimal(str(leg_custom_px))
                else:
                    live_px = _live_side_price_from_bbo(side, bbo, tick, post_only=post_only)
                    if live_px is None:
                        skipped.append({"market_slug": slug, "selection": leg_label, "reason": "Live BBO unavailable"})
                        continue

                fee_1 = Decimal("0") if post_only else (Decimal(str(DEFAULT_TAKER_FEE_THETA)) * live_px * (Decimal("1") - live_px))
                eff_1 = float(live_px + fee_1)
                target_usd = min(leg_stake, remaining_bp)
                qty = int(math.floor(target_usd / max(eff_1, 0.01)))
                while qty >= int(math.ceil(min_qty)):
                    c_base = (Decimal(str(qty)) * live_px).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
                    c_fee = compute_gross_fee_usd(qty, live_px, post_only=post_only)
                    if float(c_base + c_fee) <= remaining_bp + 1e-9:
                        break
                    qty -= 1
                if qty < int(math.ceil(min_qty)):
                    skipped.append({"market_slug": slug, "selection": leg_label, "reason": f"Stake ${target_usd:.2f} below min qty at ${live_px}"})
                    continue

                prev = prepare_and_preview_order(
                    client=client,
                    market_slug=slug,
                    side=side,
                    action="BUY",
                    price_paid_str=format_yes_price_str(live_px, tick),
                    quantity=float(qty),
                    tif_code=tif_code,
                    post_only=post_only,
                    manual_indicator=manual_indicator,
                    audit_path=audit_path,
                    account_snap=acct,
                    market_meta=mkt,
                    bbo_data=bbo,
                )
                prev["selection"] = leg_label
                prev["sport"] = str(item.get("sport") or "")
                prev["matchup"] = str(item.get("matchup") or "")
                previewed.append(prev)
                total_before_fees += Decimal(str(prev["max_cost_before_fees"]))
                total_fees += Decimal(str(prev["max_gross_fee"]))
                remaining_bp = max(0.0, remaining_bp - float(prev["max_total_cost"]))
                if len(items) > 1 or len(legs) > 1:
                    time.sleep(0.15)
        except Exception as exc:
            skipped.append({"market_slug": slug, "selection": sel_lbl, "reason": _clean_api_err(exc)})

    est_net_fee = float((total_fees * Decimal(str(1.0 - active_rebate_rate))).quantize(Decimal("0.01")))
    return {
        "checked_utc": _utc_now(),
        "buying_power": buying_power,
        "order_style": style,
        "tif": "SPLIT (IOC + GTC)" if style == "split" else VALID_TIFS["GTC" if style == "maker" else "IOC"],
        "post_only": style == "maker",
        "api_rebate_pct": int(round(active_rebate_rate * 100)),
        "total_max_cost_before_fees": float(total_before_fees.quantize(Decimal("0.01"))),
        "total_max_gross_fee": float(total_fees.quantize(Decimal("0.01"))),
        "est_net_fee_after_rebate": est_net_fee,
        "total_max_cost": float((total_before_fees + total_fees).quantize(Decimal("0.01"))),
        "orders": previewed,
        "skipped": skipped,
    }


def prepare_and_preview_price_ladder(
    client: Any,
    market_slug: str,
    side: str,
    budget_usd: float,
    rungs: int = 4,
    step_ticks: int = 1,
    weight_curve: str = "front",
    selection: str = "",
    sport: str = "",
    matchup: str = "",
    manual_indicator: str = "MANUAL",
    audit_path: Path = DEFAULT_ORDER_AUDIT_LOG,
) -> dict[str, Any]:
    """Build & preview a staggered $0-fee Maker Limit Entry Ladder (2-6 rungs) on one market (places NO orders)."""
    n_rungs = max(2, min(6, int(rungs)))
    step_t = max(1, min(5, int(step_ticks)))
    s = str(side or "YES").strip().upper()
    sel_lbl = selection or market_slug

    acct = read_account_snapshot(client)
    buying_power = float(acct.get("buying_power", 0.0) or 0.0)
    eff_budget = round(min(float(budget_usd), buying_power), 2)
    if eff_budget < 2.0:
        raise ValueError(f"Insufficient buying power (${buying_power:.2f}) for ladder budget ${budget_usd:.2f}.")

    mkt_resp = client.markets.retrieve_by_slug(market_slug)
    mkt = mkt_resp.get("market") or mkt_resp
    if mkt.get("status") != "MARKET_STATUS_OPEN":
        raise ValueError(f"Market {market_slug} is NOT open (status={mkt.get('status')}).")
    tick = Decimal(str(mkt.get("orderPriceMinTickSize") or "0.01"))
    min_qty = float(mkt.get("minimumTradeQty") or 1.0)
    bbo = (client.markets.bbo(market_slug) or {}).get("marketData") or {}

    top_maker_px = _live_side_price_from_bbo(s, bbo, tick, post_only=True)
    if top_maker_px is None:
        raise ValueError(f"Live BBO unavailable for {market_slug}.")

    curve = str(weight_curve or "front").strip().lower()
    if curve == "equal":
        raw_w = [1.0] * n_rungs
    elif curve == "back":
        raw_w = [float(i + 1) for i in range(n_rungs)]
    else:  # front-loaded (heaviest near top of book)
        raw_w = [float(n_rungs - i) for i in range(n_rungs)]
    w_sum = sum(raw_w)

    previewed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    remaining_bp = eff_budget
    total_before_fees = Decimal("0.00")
    total_qty = 0

    for i in range(n_rungs):
        rung_px = top_maker_px - (tick * Decimal(str(i * step_t)))
        if rung_px < Decimal("0.01") or rung_px > Decimal("0.99"):
            skipped.append({"market_slug": market_slug, "selection": f"Rung {i + 1}", "reason": f"Price ${rung_px} out of range"})
            continue
        rung_budget = min(eff_budget * (raw_w[i] / w_sum), remaining_bp)
        qty = int(math.floor(rung_budget / max(float(rung_px), 0.01)))
        while qty >= int(math.ceil(min_qty)):
            c_base = (Decimal(str(qty)) * rung_px).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
            if float(c_base) <= remaining_bp + 1e-9:
                break
            qty -= 1
        if qty < int(math.ceil(min_qty)):
            skipped.append({"market_slug": market_slug, "selection": f"Rung {i + 1} @ ${rung_px}", "reason": "Below minimumTradeQty"})
            continue

        try:
            prev = prepare_and_preview_order(
                client=client,
                market_slug=market_slug,
                side=s,
                action="BUY",
                price_paid_str=format_yes_price_str(rung_px, tick),
                quantity=float(qty),
                tif_code="GTC",
                post_only=True,
                manual_indicator=manual_indicator,
                audit_path=audit_path,
                account_snap=acct,
                market_meta=mkt,
                bbo_data=bbo,
            )
            prev["selection"] = f"{sel_lbl} [Rung {i + 1}/{n_rungs} @ {float(rung_px)*100:.1f}c]"
            prev["sport"] = sport
            prev["matchup"] = matchup
            previewed.append(prev)
            total_before_fees += Decimal(str(prev["max_cost_before_fees"]))
            total_qty += qty
            remaining_bp = max(0.0, remaining_bp - float(prev["max_total_cost"]))
            if i < n_rungs - 1:
                time.sleep(0.15)
        except Exception as exc:
            skipped.append({"market_slug": market_slug, "selection": f"Rung {i + 1}", "reason": _clean_api_err(exc)})

    avg_px = round(float(total_before_fees) / total_qty, 4) if total_qty > 0 else 0.0
    return {
        "checked_utc": _utc_now(),
        "buying_power": buying_power,
        "order_style": "maker",
        "tif": VALID_TIFS["GTC"],
        "post_only": True,
        "ladder_mode": "price",
        "avg_entry_price": avg_px,
        "total_contracts": total_qty,
        "total_max_cost_before_fees": float(total_before_fees.quantize(Decimal("0.01"))),
        "total_max_gross_fee": 0.0,
        "total_max_cost": float(total_before_fees.quantize(Decimal("0.01"))),
        "orders": previewed,
        "skipped": skipped,
    }


def _pm_signed_request(client: Any, method: str, path: str, *, query: dict[str, Any] | None = None, body: dict[str, Any] | None = None) -> Any:
    """Invoke authenticated Retail API endpoint on PolymarketUS client (or fake test client)."""
    if hasattr(client, "_request"):
        return client._request(method, path, query=query, body=body, authenticated=True)
    m = method.upper()
    if m == "POST" and hasattr(client, "post"):
        return client.post(path, query=query, body=body, authenticated=True)
    if m == "GET" and hasattr(client, "get"):
        return client.get(path, query=query, authenticated=True)
    if m == "DELETE" and hasattr(client, "delete"):
        return client.delete(path, query=query, authenticated=True)
    raise RuntimeError(f"Client does not support authenticated {method} {path}.")


def request_combo_rfq_quote(
    client: Any,
    legs: list[dict[str, Any]],
    stake_usd: float,
    poll_seconds: float = 3.5,
    pace_seconds: float = 1.05,
    audit_path: Path = DEFAULT_ORDER_AUDIT_LOG,
) -> dict[str, Any]:
    """Create canonical Polymarket US Combo & request a live Market-Maker RFQ quote (does NOT accept/trade)."""
    if len(legs) < 2 or len(legs) > 20:
        raise ValueError("A Polymarket US Combo / Parlay requires between 2 and 20 legs.")
    stake = round(float(stake_usd), 2)
    if stake < 1.0:
        raise ValueError("Parlay / Combo stake must be at least $1.00.")

    api_legs = [
        {
            "symbol": str(lg["market_slug"]).strip(),
            "side": "SIDE_BUY" if str(lg.get("side") or "YES").strip().upper() == "YES" else "SIDE_SELL",
        }
        for lg in legs
    ]

    # 1. Create or retrieve canonical combo instrument (POST /v1/combos)
    combo_resp = _pm_signed_request(client, "POST", "/v1/combos", body={"legs": api_legs}) or {}
    combo = combo_resp.get("combo") or combo_resp
    combo_id = str(combo.get("id") or "").strip()
    if not combo_id:
        raise RuntimeError(f"Failed to resolve Polymarket US combo instrument: {combo_resp}")

    # Strictly respect 1 req/sec shared rate limit on POST /v1/combos & POST /v1/rfqs
    if pace_seconds > 0:
        time.sleep(pace_seconds)

    # 2. Request live cash RFQ quote (POST /v1/rfqs)
    rfq_resp = _pm_signed_request(
        client,
        "POST",
        "/v1/rfqs",
        body={"symbol": combo_id, "cashOrderQty": f"{stake:.2f}", "restRemainder": False},
    ) or {}
    rfq_id = str(rfq_resp.get("rfqId") or "").strip()
    if not rfq_id:
        raise RuntimeError(f"Failed to create Polymarket US RFQ for combo {combo_id}: {rfq_resp}")

    # 3. Poll active market-maker quotes for this RFQ
    deadline = time.time() + max(0.1, float(poll_seconds))
    best_quote: dict[str, Any] | None = None
    while True:
        q_resp = _pm_signed_request(
            client,
            "GET",
            "/v1/rfqs/quotes",
            query={"rfqId": rfq_id, "status": "QUOTE_STATUS_ACTIVE", "limit": 20},
        ) or {}
        quotes = q_resp.get("quotes") or []
        valid_q = [q for q in quotes if q.get("buyPrice") not in (None, "") and float(q.get("buyPrice") or 0) > 0]
        if valid_q:
            valid_q.sort(key=lambda q: float(q["buyPrice"]))
            best_quote = valid_q[0]
            break
        if time.time() >= deadline:
            break
        time.sleep(0.6)

    checked_utc = _utc_now()
    if not best_quote:
        out = {
            "checked_utc": checked_utc,
            "quoted": False,
            "combo_id": combo_id,
            "rfq_id": rfq_id,
            "quote_id": None,
            "stake_usd": stake,
            "legs": legs,
            "reason": "No active market-maker quote returned within timeout (market makers may not quote this leg combination right now).",
        }
        _append_audit({"event": "combo_rfq_no_quote", **out}, audit_path)
        return out

    buy_px = float(best_quote["buyPrice"])
    contracts = float(best_quote.get("buyQtyDecimal") or 0.0)
    est_payout = round(contracts, 2)
    mult = round(est_payout / stake, 2) if stake > 0 else 0.0
    out = {
        "checked_utc": checked_utc,
        "quoted": True,
        "combo_id": combo_id,
        "rfq_id": rfq_id,
        "quote_id": str(best_quote["id"]),
        "buy_price": buy_px,
        "buy_price_str": str(best_quote["buyPrice"]),
        "contracts": round(contracts, 4),
        "stake_usd": stake,
        "payout_usd": est_payout,
        "multiplier": mult,
        "quote_status": best_quote.get("status"),
        "legs": legs,
    }
    # Combo taker fee estimate (single fill). Straight-order fee math does NOT apply to combos.
    try:
        out["fee_est"] = combo_taker_fee_estimate(buy_px, contracts)
        if datetime.now(timezone.utc) < COMBO_P8_TERM_START_UTC:
            out["fee_est_after_change"] = combo_taker_fee_estimate(buy_px, contracts, now_utc=COMBO_P8_TERM_START_UTC)
    except ValueError:
        out["fee_est"] = None
    _append_audit({"event": "combo_rfq_quoted", **out}, audit_path)
    return out


def accept_combo_rfq_quote_gateway(
    client: Any,
    rfq_id: str,
    quote_id: str,
    combo_id: str,
    stake_usd: float,
    confirm_live: bool = False,
    audit_path: Path = DEFAULT_ORDER_AUDIT_LOG,
) -> dict[str, Any]:
    """Single gated Combo/Parlay RFQ accept function. Dry-run unless POLYMARKET_LIVE_TRADING=1 AND confirm_live=True."""
    rid = str(rfq_id or "").strip()
    qid = str(quote_id or "").strip()
    if not rid or not qid:
        raise ValueError("Both rfq_id and quote_id are required to accept a Combo RFQ quote.")

    live_env = os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1"
    if not (live_env and confirm_live):
        dry_res = {
            "mode": "DRY_RUN",
            "submitted": False,
            "rfq_id": rid,
            "quote_id": qid,
            "combo_id": combo_id,
            "stake_usd": round(float(stake_usd), 2),
            "reason": "Set POLYMARKET_LIVE_TRADING=1 on your server AND confirm to accept a live Polymarket US Combo quote.",
        }
        _append_audit({"event": "dry_run_combo_accept", **dry_res}, audit_path)
        return dry_res

    # Single-shot accept (NEVER retries!)
    try:
        _pm_signed_request(
            client,
            "PUT",
            f"/v1/rfqs/{rid}/quotes/{qid}/accept",
            body={"acceptedSide": "SIDE_BUY"},
        )
        # Read back quote status & requester order ID
        q_resp = _pm_signed_request(client, "GET", "/v1/rfqs/quotes", query={"quoteId": qid}) or {}
        q_list = q_resp.get("quotes") or []
        q_state = q_list[0] if q_list else {}
        out = {
            "mode": "LIVE",
            "submitted": True,
            "rfq_id": rid,
            "quote_id": qid,
            "combo_id": combo_id,
            "stake_usd": round(float(stake_usd), 2),
            "quote_status": q_state.get("status") or "QUOTE_STATUS_ACCEPTED",
            "order_id": q_state.get("rfqCreatorOrderId"),
        }
        _append_audit({"event": "live_combo_accepted", **out}, audit_path)
        return out
    except Exception as exc:
        err_out = {
            "mode": "LIVE_ERROR_AMBIGUOUS",
            "submitted": False,
            "rfq_id": rid,
            "quote_id": qid,
            "combo_id": combo_id,
            "error": _clean_api_err(exc),
            "action_required": "DO NOT RESUBMIT BLINDLY. Refresh Account Open Positions / Open Orders to verify if this combo filled.",
        }
        _append_audit({"event": "live_combo_accept_error", **err_out}, audit_path)
        return err_out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Human-Run Polymarket US Account, Unit Sizer & Order Preview/Submit Helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_acct = sub.add_parser("account", help="Read live balances, buyingPower, positions & balance-based unit ladder.")
    p_acct.add_argument("--unit-pct", type=float, default=1.0, help="Percent of buyingPower per 1.0 unit (default 1.0%)")

    p_units = sub.add_parser("units", help="Keyless unit-sizing calculator for any balance & contract price.")
    p_units.add_argument("--balance", type=float, required=True, help="Available USD buying power")
    p_units.add_argument("--unit-pct", type=float, default=1.0, help="Percent of balance per 1.0 unit (default 1.0%)")
    p_units.add_argument("--units", type=float, default=1.0, help="Units to size (e.g. 0.5, 1.0, 1.5)")
    p_units.add_argument("--price", type=float, required=True, help="Contract price paid in USD (e.g. 0.50)")
    p_units.add_argument("--post-only", action="store_true", help="Zero-fee passive maker sizing")

    for cmd_name, cmd_help in (
        ("preview", "Validate tick/BBO/buyingPower & run POST /v1/order/preview (places NO order)."),
        ("submit", "HUMAN-RUN ONLY: preview then submit ONCE if POLYMARKET_LIVE_TRADING=1 and --confirm-live."),
    ):
        p = sub.add_parser(cmd_name, help=cmd_help)
        p.add_argument("--slug", type=str, required=True, help="Exact Polymarket US market slug")
        p.add_argument("--side", type=str, required=True, choices=["YES", "NO", "yes", "no"])
        p.add_argument("--action", type=str, default="BUY", choices=["BUY", "SELL", "buy", "sell"])
        p.add_argument("--price", type=str, required=True, help="Limit price paid for YOUR side (e.g. 0.50)")
        p.add_argument("--quantity", type=float, default=None, help="Explicit contract quantity")
        p.add_argument("--units", type=float, default=None, help="OR size automatically in units of buyingPower (e.g. 1.0)")
        p.add_argument("--unit-pct", type=float, default=1.0, help="Percent of buyingPower per 1.0 unit (default 1.0%)")
        p.add_argument("--tif", type=str, default="IOC", choices=["IOC", "GTC", "GTD", "FOK"])
        p.add_argument("--good-till-time", type=str, default=None, help="ISO-8601 UTC expiry (required if --tif GTD)")
        p.add_argument("--post-only", action="store_true", help="Maker-only resting limit order (requires GTC or GTD)")
        p.add_argument("--manual-indicator", type=str, required=True, choices=["MANUAL", "AUTOMATIC"])
        if cmd_name == "submit":
            p.add_argument("--confirm-live", action="store_true", help="Required alongside POLYMARKET_LIVE_TRADING=1")

    p_stat = sub.add_parser("status", help="Retrieve order state, cumQuantity, leavesQuantity & avgPx.")
    p_stat.add_argument("--order-id", type=str, required=True)

    p_rec = sub.add_parser("reconcile", help="Read-only lookup of open orders & recent fills for a market slug.")
    p_rec.add_argument("--slug", type=str, required=True)

    args = parser.parse_args(argv)

    if args.cmd == "units":
        lad = compute_unit_ladder(args.balance, unit_pct=args.unit_pct)
        sz = size_contracts_for_units(
            args.balance, units=args.units, price_paid=args.price, unit_pct=args.unit_pct, post_only=args.post_only
        )
        print(f"Balance ${lad['buying_power_usd']:,.2f} | 1.0u ({lad['unit_pct']}%) = ${lad['one_unit_usd']:,.2f} | Max Single (2u) = ${lad['max_single_bet_usd']:,.2f} | Max Daily = ${lad['max_slate_exposure_usd']:,.2f} ({lad['max_slate_pct']:.0f}%)")
        print(f"Sizing {args.units}u (${sz['target_usd']:.2f}) @ ${args.price:.3f} ({'Maker 0% fee' if args.post_only else 'Taker gross fee'}): {sz['contracts']} contracts | Base=${sz['est_cost_before_fees']:.2f} | MaxGrossFee=${sz['max_gross_fee']:.2f} | Total=${sz['max_total_cost']:.2f}")
        return

    client = build_authenticated_client()

    if args.cmd == "account":
        print(format_account_report(read_account_snapshot(client, unit_pct=args.unit_pct)))
    elif args.cmd in {"preview", "submit"}:
        prev = prepare_and_preview_order(
            client=client,
            market_slug=args.slug,
            side=args.side,
            action=args.action,
            price_paid_str=args.price,
            quantity=args.quantity,
            units=args.units,
            unit_pct=args.unit_pct,
            tif_code=args.tif,
            post_only=args.post_only,
            manual_indicator=args.manual_indicator,
            good_till_time=args.good_till_time,
        )
        print(format_preview_table(prev))
        if args.cmd == "submit":
            res = execute_single_order_gateway(client, prev, confirm_live=bool(args.confirm_live))
            print("\nORDER EXECUTION RESULT:")
            print(json.dumps(res, indent=2))
            if res.get("order_id"):
                print(f"\nCheck fills & state: python -m betting_analyst.pm_us_trade status --order-id {res['order_id']}")
    elif args.cmd == "status":
        st = retrieve_order_status(client, args.order_id)
        print(json.dumps({k: v for k, v in st.items() if k != "raw"}, indent=2))
    elif args.cmd == "reconcile":
        print(json.dumps(reconcile_market_orders(client, args.slug), indent=2))


if __name__ == "__main__":
    main()
