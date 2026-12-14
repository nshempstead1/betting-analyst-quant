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
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path
from typing import Any

from polymarket_us import PolymarketUS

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
    bbo = (client.markets.bbo(market_slug) or {}).get("marketData") or {}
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
    acct = read_account_snapshot(client, unit_pct=unit_pct)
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
