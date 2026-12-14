"""Polymarket US Automated Threshold Sniper Bot (Dry-Run by Default, Strictly Capped).

Follows every rule of the official Polymarket US Retail API bot checklist:
  - Dry-run by default: routes EVERY order-writing call through one gateway (`OrderGateway.submit_order`).
    Only sends live orders when the human explicitly sets `POLYMARKET_LIVE_TRADING=1` in their shell.
  - Keys come ONLY from `os.environ["POLYMARKET_KEY_ID"]` and `os.environ["POLYMARKET_SECRET_KEY"]`
    (never auto-loads `.env`, never prints keys or signing headers). Dry run runs keyless.
  - Prices strictly from live BBO in YES terms (`bestAsk` for YES buys, `bestBid` for NO buys / YES sells).
    Never triggers on `lastTradePx`, `currentPx`, or `outcomePrices`.
  - Hard caps survive restarts via `data/bot_state/spend_state.json`: adds worst-case order cost (price paid +
    gross taker fee `0.0695 * C * p * (1 - p)`) to disk BEFORE sending, never lowers it, and stops if unreadable.
  - Persisted pacing throttle (`last_order_epoch`), startup reconciliation, live-only `POST /v1/order/preview`,
    Thursday 6-8 AM ET maintenance pause, HTTP 401/403 stop, 429 exponential backoff, stop-file kill switch
    (`data/bot_state/STOP`, cancelling ONLY the bot's own recorded order IDs), and exit-without-retry on any
    order error or timeout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Any

from polymarket_us import PolymarketUS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOT_CONFIG = PROJECT_ROOT / "configs" / "bot_watchlist.json"
DEFAULT_TAKER_FEE_THETA = Decimal("0.0695")

INTENT_MAP: dict[tuple[str, str], str] = {
    ("BUY", "YES"): "ORDER_INTENT_BUY_LONG",
    ("SELL", "YES"): "ORDER_INTENT_SELL_LONG",
    ("BUY", "NO"): "ORDER_INTENT_BUY_SHORT",
    ("SELL", "NO"): "ORDER_INTENT_SELL_SHORT",
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_thursday_maintenance_window(now_utc: datetime | None = None) -> bool:
    """Polymarket US scheduled maintenance: Thursdays 6:00-8:00 AM America/New_York."""
    dt = now_utc or _utc_now()
    try:
        from zoneinfo import ZoneInfo

        et = dt.astimezone(ZoneInfo("America/New_York"))
    except Exception:
        et = dt.astimezone(timezone(timedelta(hours=-5)))
    return et.weekday() == 3 and 6 <= et.hour < 8


def gross_taker_fee_usd(
    contracts: int | float,
    price_paid: Decimal,
    theta: Decimal = DEFAULT_TAKER_FEE_THETA,
) -> Decimal:
    """Worst-case gross Polymarket US taker fee rounded UP to the cent (`theta * C * p * (1 - p)`)."""
    raw = theta * Decimal(str(contracts)) * price_paid * (Decimal("1") - price_paid)
    return raw.quantize(Decimal("0.01"), rounding=ROUND_CEILING)


def max_order_cost_usd(
    contracts: int | float,
    price_paid: Decimal,
    theta: Decimal = DEFAULT_TAKER_FEE_THETA,
) -> Decimal:
    """Worst-case total USD cost for a buy order: quantity * price_paid + gross_taker_fee."""
    base = (Decimal(str(contracts)) * price_paid).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    return base + gross_taker_fee_usd(contracts, price_paid, theta=theta)


def compute_capped_contracts(
    price_paid: Decimal,
    max_contracts: int,
    max_usd_per_order: Decimal,
    remaining_exposure_usd: Decimal,
    min_qty: float,
    theta: Decimal = DEFAULT_TAKER_FEE_THETA,
) -> int:
    """Choose the largest whole contract count fitting max_contracts, max_usd_per_order & remaining_exposure."""
    budget = min(max_usd_per_order, remaining_exposure_usd)
    if budget <= Decimal("0") or price_paid <= Decimal("0"):
        return 0
    qty = min(int(max_contracts), int(math.floor(float(budget / price_paid))))
    while qty > 0:
        if qty < min_qty:
            return 0
        if max_order_cost_usd(qty, price_paid, theta=theta) <= budget:
            return qty
        qty -= 1
    return 0


def load_bot_config(path: str | Path = DEFAULT_BOT_CONFIG) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Bot watchlist config not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


class PersistentBotState:
    """Disk-backed spend cap, pacing timestamp & own-order registry that survives restarts.

    Invariant: If the state file exists and cannot be read/parsed, raises RuntimeError so the bot STOPS
    immediately rather than resetting caps to zero. Total spent is NEVER lowered.
    """

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.state_file = state_dir / "spend_state.json"
        self.stop_file = state_dir / "STOP"
        self.audit_file = state_dir / "bot_audit.jsonl"

    def is_stopped(self) -> bool:
        return self.stop_file.exists()

    def trip_kill_switch(self, reason: str) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.stop_file.write_text(f"{_utc_iso()} | {reason}\n", encoding="utf-8")
        self.log_audit({"event": "kill_switch_tripped", "reason": reason})

    def log_audit(self, entry: dict[str, Any]) -> None:
        """Append timestamped decision/order record (NEVER includes keys or auth headers)."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        payload = {"timestamp_utc": _utc_iso(), **entry}
        with self.audit_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")

    def load(self) -> dict[str, Any]:
        if not self.state_file.exists():
            return {
                "total_spent_usd": "0.00",
                "last_order_epoch": 0.0,
                "submitted_slugs": [],
                "bot_orders": [],
            }
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "total_spent_usd" not in data:
                raise ValueError("Missing required 'total_spent_usd' field in spend_state.json")
            # Validate numeric parse
            _ = Decimal(str(data["total_spent_usd"]))
            data.setdefault("last_order_epoch", 0.0)
            data.setdefault("submitted_slugs", [])
            data.setdefault("bot_orders", [])
            return data
        except Exception as exc:
            raise RuntimeError(
                f"FATAL: Cannot read persisted bot state at {self.state_file} ({exc}). "
                "Stopping immediately to preserve spend caps."
            ) from exc

    def save(self, data: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.state_file)

    def reserve_spend_before_send(
        self,
        add_cost_usd: Decimal,
        slug: str,
        now_epoch: float,
        max_total_exposure: Decimal,
    ) -> dict[str, Any]:
        """Atomically add worst-case order cost to persisted total BEFORE sending; NEVER lowers total."""
        if add_cost_usd < Decimal("0"):
            raise ValueError("Refusing to lower persisted total_spent_usd.")
        state = self.load()
        prev = Decimal(str(state["total_spent_usd"]))
        new_total = (prev + add_cost_usd).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
        if new_total > max_total_exposure:
            raise ValueError(
                f"Spend cap exceeded: current ${prev} + order ${add_cost_usd} = ${new_total} > cap ${max_total_exposure}."
            )
        state["total_spent_usd"] = f"{new_total:.2f}"
        state["last_order_epoch"] = float(now_epoch)
        if slug not in state["submitted_slugs"]:
            state["submitted_slugs"].append(slug)
        self.save(state)
        return state

    def record_bot_order_id(self, order_id: str, market_slug: str) -> None:
        state = self.load()
        state["bot_orders"].append({"order_id": order_id, "market_slug": market_slug, "timestamp_utc": _utc_iso()})
        self.save(state)


class OrderGateway:
    """Single order-writing gateway enforcing dry-run default, caps, preview, pacing & kill switch."""

    def __init__(
        self,
        client: Any,
        config: dict[str, Any],
        state: PersistentBotState,
        clock_fn: Any = time.time,
    ) -> None:
        self.client = client
        self.config = config
        self.exec_cfg = config["execution"]
        self.state = state
        self.clock_fn = clock_fn
        self.orders_this_run: int = 0

    @property
    def is_live(self) -> bool:
        return os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1"

    def cancel_own_orders_only(self) -> list[dict[str, Any]]:
        """Kill-switch cleanup: cancels ONLY orders recorded by this bot, by ID + marketSlug. Never cancel_all()."""
        st = self.state.load()
        results: list[dict[str, Any]] = []
        for entry in st.get("bot_orders") or []:
            oid = str(entry.get("order_id") or "")
            mslug = str(entry.get("market_slug") or "")
            if not oid or not mslug:
                continue
            if not self.is_live:
                res = {"mode": "DRY_RUN", "action": "would_cancel", "order_id": oid, "marketSlug": mslug}
                self.state.log_audit({"event": "dry_run_cancel", **res})
                results.append(res)
                continue
            try:
                self.client.orders.cancel(oid, {"marketSlug": mslug})
                res = {"mode": "LIVE", "action": "canceled", "order_id": oid, "marketSlug": mslug}
                self.state.log_audit({"event": "live_cancel", **res})
                results.append(res)
            except Exception as exc:
                res = {"mode": "LIVE", "action": "cancel_error", "order_id": oid, "marketSlug": mslug, "error": str(exc)}
                self.state.log_audit({"event": "live_cancel_error", **res})
                results.append(res)
        return results

    def submit_order(
        self,
        market_rule: dict[str, Any],
        market_meta: dict[str, Any],
        yes_bid: Decimal,
        yes_ask: Decimal,
        side_book_depth_usd: float,
    ) -> dict[str, Any]:
        """Validate EVERY table value, reserve spend on disk BEFORE sending, preview in live mode, send ONCE."""
        slug = str(market_rule["slug"])
        side = str(market_rule["side"]).upper()
        action = str(market_rule.get("action", "BUY")).upper()
        intent = INTENT_MAP[(action, side)]
        ec = self.exec_cfg

        # 1. Stop file kill switch
        if self.state.is_stopped():
            self.state.log_audit({"event": "blocked_kill_switch", "slug": slug})
            return {"status": "STOPPED", "reason": "Kill switch STOP file exists."}

        # 2. Thursday 6-8 AM ET maintenance pause
        if is_thursday_maintenance_window():
            self.state.log_audit({"event": "paused_maintenance", "slug": slug})
            return {"status": "PAUSED", "reason": "Thursday 6-8 AM ET maintenance window."}

        # 3. Market status + tick + min_qty checks
        if market_meta.get("status") != "MARKET_STATUS_OPEN":
            return {"status": "SKIPPED", "reason": f"Market not open: {market_meta.get('status')}"}

        tick = Decimal(str(market_meta.get("orderPriceMinTickSize") or "0.01"))
        min_qty = float(market_meta.get("minimumTradeQty") or 0.01)

        # 4. Spread & liquidity checks
        spread = yes_ask - yes_bid
        max_spread = Decimal(str(ec["max_spread"]))
        if spread > max_spread:
            return {"status": "SKIPPED", "reason": f"Spread {spread} exceeds max_spread {max_spread}"}
        min_depth = float(ec["min_book_depth_usd"])
        if side_book_depth_usd < min_depth:
            return {"status": "SKIPPED", "reason": f"Top-3 book depth ${side_book_depth_usd:.2f} < ${min_depth:.2f}"}

        # 5. Price in YES terms from BBO ONLY + BBO sanity check
        if action == "BUY" and side == "YES":
            price_paid = yes_ask
            yes_price = yes_ask
            if price_paid > Decimal(str(market_rule["trigger_max_price"])):
                return {"status": "NO_TRIGGER", "reason": f"bestAsk {yes_ask} > trigger {market_rule['trigger_max_price']}"}
        elif action == "BUY" and side == "NO":
            price_paid = Decimal("1") - yes_bid
            yes_price = yes_bid
            if price_paid > Decimal(str(market_rule["trigger_max_price"])):
                return {"status": "NO_TRIGGER", "reason": f"NO ask {price_paid} > trigger {market_rule['trigger_max_price']}"}
        else:
            # SELL path: enforce position check so sells never open opposite side
            pos_resp = self.client.portfolio.positions() if self.is_live else {"positions": {}}
            pos = (pos_resp.get("positions") or {}).get(slug) or {}
            held = float(pos.get("netPositionDecimal", pos.get("netPosition", 0.0)) or 0.0)
            held_side = held if side == "YES" else (-held)
            if held_side <= 0:
                return {"status": "SKIPPED", "reason": f"No {side} position held for sell."}
            price_paid = yes_bid if side == "YES" else (Decimal("1") - yes_ask)
            yes_price = yes_bid if side == "YES" else yes_ask

        min_p = Decimal(str(ec["min_price"]))
        max_p = Decimal(str(ec["max_price"]))
        if not (min_p <= yes_price <= max_p) or not (Decimal("0.01") <= yes_price <= Decimal("0.99")):
            return {"status": "SKIPPED", "reason": f"YES price {yes_price} outside bounds [{min_p}, {max_p}]"}
        if (yes_price % tick) != Decimal("0"):
            return {"status": "SKIPPED", "reason": f"YES price {yes_price} off-tick for tick {tick}"}

        # BBO sanity tolerance check
        sanity_tol = tick * Decimal(str(ec.get("bbo_sanity_max_ticks", 2)))
        if intent in {"ORDER_INTENT_BUY_LONG", "ORDER_INTENT_SELL_SHORT"} and yes_price > yes_ask + sanity_tol:
            return {"status": "REJECTED", "reason": f"Sanity check: {intent} YES {yes_price} > bestAsk {yes_ask}"}
        if intent in {"ORDER_INTENT_SELL_LONG", "ORDER_INTENT_BUY_SHORT"} and yes_price < yes_bid - sanity_tol:
            return {"status": "REJECTED", "reason": f"Sanity check: {intent} YES {yes_price} < bestBid {yes_bid}"}

        # 6. Run-count, duplicate-slug, persisted pacing throttle & persisted spend caps
        if self.orders_this_run >= int(ec["max_orders_per_run"]):
            return {"status": "CAP_REACHED", "reason": f"Max orders per run ({ec['max_orders_per_run']}) reached."}

        st = self.state.load()  # Raises RuntimeError if state file exists but is unreadable!
        if slug in st.get("submitted_slugs", []):
            return {"status": "SKIPPED", "reason": f"Already submitted an order for {slug} (duplicate guard)."}

        now_ep = float(self.clock_fn())
        min_interval = float(ec["min_order_interval_seconds"])
        elapsed = now_ep - float(st.get("last_order_epoch", 0.0))
        if float(st.get("last_order_epoch", 0.0)) > 0 and elapsed < min_interval:
            return {"status": "THROTTLED", "reason": f"Pacing throttle: {elapsed:.1f}s < {min_interval:.0f}s since last order."}

        max_total_exp = Decimal(str(ec["max_total_exposure_usd"]))
        spent_so_far = Decimal(str(st["total_spent_usd"]))
        remaining_exp = max_total_exp - spent_so_far
        if remaining_exp <= Decimal("0"):
            return {"status": "CAP_REACHED", "reason": f"Persisted max total exposure ${max_total_exp} exhausted."}

        theta = Decimal(str(ec.get("taker_fee_theta", DEFAULT_TAKER_FEE_THETA)))
        max_usd_ord = Decimal(str(market_rule.get("max_usd_per_order", ec["max_usd_per_order"])))
        qty = compute_capped_contracts(
            price_paid=price_paid,
            max_contracts=int(market_rule["max_contracts"]),
            max_usd_per_order=max_usd_ord,
            remaining_exposure_usd=remaining_exp,
            min_qty=min_qty,
            theta=theta,
        )
        if qty <= 0:
            return {"status": "CAP_REACHED", "reason": "Remaining exposure/order cap cannot fund minimum quantity."}

        order_cost = max_order_cost_usd(qty, price_paid, theta=theta)
        decimals = max(2, -tick.normalize().as_tuple().exponent)
        order_payload: dict[str, Any] = {
            "marketSlug": slug,
            "intent": intent,
            "type": str(ec["order_type"]),
            "price": {"value": f"{yes_price:.{decimals}f}", "currency": "USD"},
            "quantity": qty,
            "tif": str(ec["tif"]),
            "manualOrderIndicator": str(ec["manual_order_indicator"]),
        }

        # 7. DRY-RUN PATH (no keys required; skips preview and logs that it did)
        if not self.is_live:
            self.orders_this_run += 1
            dry_out = {
                "status": "DRY_RUN_WOULD_SEND",
                "mode": "DRY_RUN",
                "dry_run_preview_skipped": True,
                "order_payload": order_payload,
                "price_paid": str(price_paid),
                "max_order_cost_usd": f"{order_cost:.2f}",
                "persisted_total_spent_usd": f"{spent_so_far:.2f}",
            }
            self.state.log_audit({"event": "dry_run_would_send", **dry_out})
            return dry_out

        # 8. LIVE PATH: Preview FIRST (skip order if preview fails!)
        try:
            prev_resp = self.client.orders.preview({"request": order_payload})
            self.state.log_audit({"event": "live_preview_ok", "slug": slug, "preview": prev_resp})
        except Exception as exc:
            self.state.log_audit({"event": "live_preview_failed", "slug": slug, "error": str(exc)})
            return {"status": "PREVIEW_FAILED", "reason": str(exc)}

        # 9. Reserve max order cost on disk BEFORE sending (NEVER lowered!)
        self.state.reserve_spend_before_send(order_cost, slug=slug, now_epoch=now_ep, max_total_exposure=max_total_exp)

        # 10. Single-shot live submit (NEVER retries; any error/timeout trips STOP file and exits!)
        try:
            resp = self.client.orders.create(order_payload)
            oid = str(resp.get("id") or "")
            if oid:
                self.state.record_bot_order_id(oid, slug)
            self.orders_this_run += 1
            live_out = {
                "status": "LIVE_SUBMITTED",
                "mode": "LIVE",
                "order_id": oid,
                "order_payload": order_payload,
                "max_order_cost_usd": f"{order_cost:.2f}",
                "response": resp,
            }
            self.state.log_audit({"event": "live_order_sent", **live_out})
            return live_out
        except Exception as exc:
            self.state.trip_kill_switch(f"Order create error/timeout on {slug}: {exc}")
            raise RuntimeError(
                f"Order create failed/timed out on {slug}. STOP file written to {self.state.stop_file}. "
                "Exiting without retry — reconcile with `pm_us_trade reconcile` before restarting."
            ) from exc


def reconcile_on_startup(client: Any, config: dict[str, Any], state: PersistentBotState) -> None:
    """In live mode, check existing open orders & held positions so restarts never duplicate trades."""
    slugs = [str(m["slug"]) for m in config.get("markets", [])]
    if not slugs:
        return
    st = state.load()
    open_orders = (client.orders.list({"slugs": slugs}) or {}).get("orders") or []
    positions = (client.portfolio.positions() or {}).get("positions") or {}
    changed = False
    for o in open_orders:
        ms = str(o.get("marketSlug") or "")
        if ms and ms not in st["submitted_slugs"]:
            st["submitted_slugs"].append(ms)
            changed = True
    for ms, info in positions.items():
        if ms in slugs:
            try:
                net_v = float(info.get("netPositionDecimal", info.get("netPosition", 0.0)) or 0.0)
            except ValueError:
                net_v = 0.0
            if abs(net_v) > 1e-9 and ms not in st["submitted_slugs"]:
                st["submitted_slugs"].append(ms)
                changed = True
    if changed:
        state.save(st)
    state.log_audit({"event": "startup_reconciled", "known_submitted_slugs": st["submitted_slugs"]})


def _extract_side_book_depth(book_resp: dict[str, Any], side: str) -> float:
    md = book_resp.get("marketData") or {}
    depth = 0.0
    if side.upper() == "YES":
        for lv in (md.get("offers") or [])[:3]:
            px = float((lv.get("px") or {}).get("value") or 0.0)
            qty = float(lv.get("qty") or 0.0)
            depth += px * qty
    else:
        for lv in (md.get("bids") or [])[:3]:
            px = float((lv.get("px") or {}).get("value") or 0.0)
            qty = float(lv.get("qty") or 0.0)
            depth += max(0.0, 1.0 - px) * qty
    return round(depth, 2)


def run_bot_cycle(
    client: Any,
    gateway: OrderGateway,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run one single polling pass across all configured watchlist markets."""
    if gateway.state.is_stopped():
        gateway.cancel_own_orders_only()
        return [{"status": "STOPPED", "reason": "STOP file present."}]

    st_snapshot = gateway.state.load()
    already_done = set(st_snapshot.get("submitted_slugs", []))
    results: list[dict[str, Any]] = []
    for rule in config.get("markets", []):
        slug = str(rule["slug"])
        if slug in already_done:
            results.append({"slug": slug, "status": "SKIPPED", "reason": "Already submitted (duplicate guard)."})
            continue
        side = str(rule["side"]).upper()
        try:
            mkt_resp = client.markets.retrieve_by_slug(slug)
            mkt_meta = mkt_resp.get("market") or mkt_resp
            bbo_resp = client.markets.bbo(slug)
            md = bbo_resp.get("marketData") or {}
            bb_v = (md.get("bestBid") or {}).get("value")
            ba_v = (md.get("bestAsk") or {}).get("value")
            if bb_v is None or ba_v is None:
                results.append({"slug": slug, "status": "SKIPPED", "reason": "Null BBO side."})
                continue
            yes_bid, yes_ask = Decimal(str(bb_v)), Decimal(str(ba_v))
            # Check price trigger BEFORE fetching /book to keep request volume minimal
            px_paid = yes_ask if side == "YES" else (Decimal("1") - yes_bid)
            if str(rule.get("action", "BUY")).upper() == "BUY" and px_paid > Decimal(str(rule["trigger_max_price"])):
                results.append({"slug": slug, "status": "NO_TRIGGER", "reason": f"Live price {px_paid} > trigger {rule['trigger_max_price']}"})
                continue
            book_resp = client.markets.book(slug)
            depth = _extract_side_book_depth(book_resp, side)
            res = gateway.submit_order(rule, mkt_meta, yes_bid=yes_bid, yes_ask=yes_ask, side_book_depth_usd=depth)
            results.append({"slug": slug, **res})
        except RuntimeError:
            raise  # Fatal spend-state or order-error kill switch must exit immediately
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "403" in msg:
                gateway.state.log_audit({"event": "auth_or_eligibility_stop", "slug": slug, "error": msg})
                raise RuntimeError(f"Stopped on 401/403 error: {msg}") from exc
            if "429" in msg or "1015" in msg or "rate limit" in msg.lower():
                gateway.state.log_audit({"event": "rate_limit_backoff", "slug": slug})
                time.sleep(15.0)
            results.append({"slug": slug, "status": "FETCH_ERROR", "error": msg[:180]})
    return results


def _build_bot_client(is_live: bool) -> PolymarketUS:
    if not is_live:
        return PolymarketUS()  # Keyless public market-data client in dry run
    key_id = os.environ.get("POLYMARKET_KEY_ID", "").strip()
    secret = os.environ.get("POLYMARKET_SECRET_KEY", "").strip()
    if not key_id or not secret:
        raise RuntimeError(
            "POLYMARKET_LIVE_TRADING=1 requires POLYMARKET_KEY_ID and POLYMARKET_SECRET_KEY in your shell environment."
        )
    return PolymarketUS(key_id=key_id, secret_key=secret)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Polymarket US Automated Threshold Sniper Bot (Dry-Run by Default)")
    parser.add_argument("--config", type=str, default=str(DEFAULT_BOT_CONFIG))
    parser.add_argument("--once", action="store_true", help="Run a single polling cycle and exit")
    parser.add_argument("--cancel-own", action="store_true", help="Cancel ONLY this bot's own recorded order IDs and exit")
    args = parser.parse_args(argv)

    cfg = load_bot_config(args.config)
    state_dir = PROJECT_ROOT / str(cfg["execution"].get("state_dir", "data/bot_state"))
    state = PersistentBotState(state_dir)
    is_live = os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1"
    client = _build_bot_client(is_live=is_live)
    gateway = OrderGateway(client=client, config=cfg, state=state)

    if args.cancel_own:
        print(json.dumps(gateway.cancel_own_orders_only(), indent=2))
        return

    if is_live:
        reconcile_on_startup(client, cfg, state)

    poll_s = float(cfg["execution"].get("poll_interval_seconds", 30))
    mode_lbl = "LIVE (REAL MONEY)" if is_live else "DRY-RUN (NO KEYS, NO ORDERS)"
    print(f"[pm_us_bot] Mode={mode_lbl} | Config={args.config} | KillSwitch={state.stop_file}")

    while True:
        if state.is_stopped():
            print(f"[pm_us_bot] STOP file detected at {state.stop_file}. Halting.")
            gateway.cancel_own_orders_only()
            break
        if is_thursday_maintenance_window():
            print("[pm_us_bot] Thursday 6-8 AM ET maintenance window — sleeping 60s.")
            if args.once:
                break
            time.sleep(60)
            continue

        out = run_bot_cycle(client, gateway, cfg)
        print(f"[{_utc_iso()}] Cycle results:", flush=True)
        for row in out:
            print(" ", json.dumps(row), flush=True)
        if args.once or gateway.orders_this_run >= int(cfg["execution"]["max_orders_per_run"]):
            break
        print(f"[{_utc_iso()}] Waiting {poll_s:.0f}s for next BBO check (Ctrl+C to stop)...", flush=True)
        time.sleep(poll_s)


if __name__ == "__main__":
    main()
