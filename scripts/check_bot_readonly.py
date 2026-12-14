"""Keyless Read-Only Bot Check Script (imports NO order code, uses NO API keys).

Calls ONLY public Polymarket US market-data endpoints (`gateway.polymarket.us`) via keyless
`PolymarketUS()` and prints what the configured watchlist bot would do at live BBO prices.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from polymarket_us import PolymarketUS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "bot_watchlist.json"


def _gross_fee(contracts: int, price_paid: Decimal, theta: Decimal) -> Decimal:
    raw = theta * Decimal(str(contracts)) * price_paid * (Decimal("1") - price_paid)
    return raw.quantize(Decimal("0.01"), rounding=ROUND_CEILING)


def _max_cost(contracts: int, price_paid: Decimal, theta: Decimal) -> Decimal:
    base = (Decimal(str(contracts)) * price_paid).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    return base + _gross_fee(contracts, price_paid, theta)


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    ec = cfg["execution"]
    theta = Decimal(str(ec["taker_fee_theta"]))
    max_usd = Decimal(str(ec["max_usd_per_order"]))
    max_spread = Decimal(str(ec["max_spread"]))
    min_depth = float(ec["min_book_depth_usd"])

    client = PolymarketUS()  # Strictly keyless public client
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"KEYLESS READ-ONLY BOT CHECK @ {now_utc} (public gateway.polymarket.us, zero order code)")
    print("=" * 108)
    print(f"{'MARKET':<26} {'SIDE':<4} {'BID/ASK':<13} {'TRIG':<7} {'DEPTH':>8} {'ACTION AT CURRENT BBO'}")
    print("-" * 108)

    for rule in cfg["markets"]:
        slug = str(rule["slug"])
        side = str(rule["side"]).upper()
        trig = Decimal(str(rule["trigger_max_price"]))
        max_c = int(rule["max_contracts"])

        mkt = (client.markets.retrieve_by_slug(slug) or {}).get("market", {})
        time.sleep(0.20)
        bbo = (client.markets.bbo(slug) or {}).get("marketData", {})
        time.sleep(0.20)
        book = (client.markets.book(slug) or {}).get("marketData", {})
        time.sleep(0.20)

        status = mkt.get("status")
        bb_v = (bbo.get("bestBid") or {}).get("value")
        ba_v = (bbo.get("bestAsk") or {}).get("value")
        if bb_v is None or ba_v is None:
            print(f"{rule['label']:<26} {side:<4} {'null':<13} {str(trig):<7} {'$0':>8} SKIP (null BBO)")
            continue

        yb, ya = Decimal(str(bb_v)), Decimal(str(ba_v))
        spread = ya - yb
        depth = 0.0
        levels = (book.get("offers") if side == "YES" else book.get("bids")) or []
        for lv in levels[:3]:
            px = float((lv.get("px") or {}).get("value") or 0.0)
            qty = float(lv.get("qty") or 0.0)
            depth += (px if side == "YES" else max(0.0, 1.0 - px)) * qty

        px_paid = ya if side == "YES" else (Decimal("1") - yb)
        if status != "MARKET_STATUS_OPEN":
            action = f"SKIP (status={status})"
        elif spread > max_spread:
            action = f"SKIP (spread {spread} > {max_spread})"
        elif depth < min_depth:
            action = f"SKIP (depth ${depth:.0f} < ${min_depth:.0f})"
        elif px_paid > trig:
            action = f"WAIT (live ask {px_paid} > trigger {trig})"
        else:
            mkt_max_usd = Decimal(str(rule.get("max_usd_per_order", max_usd)))
            qty = min(max_c, int(math.floor(float(mkt_max_usd / px_paid))))
            while qty > 0 and _max_cost(qty, px_paid, theta) > mkt_max_usd:
                qty -= 1
            cost = _max_cost(qty, px_paid, theta)
            fee = _gross_fee(qty, px_paid, theta)
            action = f"WOULD BUY {qty} {side} @ ${px_paid} (YES ${ya}) | MaxCost ${cost} (incl ${fee} gross fee)"

        print(f"{rule['label'][:26]:<26} {side:<4} {f'{yb:.2f}/{ya:.2f}':<13} {f'<={trig:.2f}':<7} {f'${depth:,.0f}':>8} {action}")


if __name__ == "__main__":
    main()
