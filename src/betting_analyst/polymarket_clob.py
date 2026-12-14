"""Polymarket CLOB Account, Live L2 Orderbook Depth & Safe Maker Order Staging.

Security & Risk Controls:
  - Reads credentials STRICTLY from `<repo>/.env` (never walks parent directories).
  - Public L2 orderbook depth & VWAP slippage checks work with ZERO credentials.
  - Order staging ALWAYS defaults to `--dry-run`. Even with `--execute`, enforces
    hard per-order & per-session USDC caps and prompts for explicit `[y/N]` approval
    on every single order before signing or posting.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import requests

from betting_analyst.polymarket import (
    PolymarketEVPlay,
    polymarket_ev_pct,
    run_live_polymarket_scan,
)
from betting_analyst.stage1_odds import prob_to_american
from betting_analyst.stage2_clv import BetRecord, append_bet_record

CLOB_HOST = "https://clob.polymarket.com"
DATA_API_HOST = "https://data-api.polymarket.com"
POLYGON_CHAIN_ID = 137
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ENV_PATH = PROJECT_ROOT / ".env"


@dataclass(frozen=True)
class OrderbookDepth:
    token_id: str
    best_bid: float
    best_ask: float
    spread_cents: float
    bid_depth_top3_usd: float
    ask_depth_top3_usd: float
    total_ask_depth_usd: float
    target_usd: float
    vwap_ask: float
    slippage_cents: float
    fillable_usd: float
    liquidity_ok: bool


@dataclass(frozen=True)
class EnrichedPolymarketPlay:
    play: PolymarketEVPlay
    depth: OrderbookDepth | None
    already_exposed: bool
    exposure_reason: str = ""


def load_project_env() -> bool:
    """Load `<repo>/.env` strictly without walking parent directories."""
    if PROJECT_ENV_PATH.exists():
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=PROJECT_ENV_PATH, override=False)
        return True
    return False


def analyze_orderbook(
    book_payload: dict[str, Any],
    token_id: str,
    target_usd: float = 25.0,
    max_slippage_cents: float = 1.5,
) -> OrderbookDepth:
    """Compute top-of-book spread, top-3 depth, and exact VWAP fill price for `target_usd`."""
    raw_bids = book_payload.get("bids") or []
    raw_asks = book_payload.get("asks") or []

    bids = sorted(
        [(float(lv["price"]), float(lv["size"])) for lv in raw_bids if float(lv.get("size", 0)) > 0],
        key=lambda x: x[0],
        reverse=True,
    )
    asks = sorted(
        [(float(lv["price"]), float(lv["size"])) for lv in raw_asks if float(lv.get("size", 0)) > 0],
        key=lambda x: x[0],
    )

    best_bid = bids[0][0] if bids else 0.0
    best_ask = asks[0][0] if asks else 1.0
    spread_cents = max(0.0, (best_ask - best_bid) * 100.0)

    bid_top3_usd = sum(p * s for p, s in bids[:3])
    ask_top3_usd = sum(p * s for p, s in asks[:3])
    total_ask_usd = sum(p * s for p, s in asks)

    # Walk the ask ladder to compute exact VWAP execution price for target_usd
    rem_usd = max(0.0, float(target_usd))
    spent_usd = 0.0
    bought_shares = 0.0
    for price, size in asks:
        if rem_usd <= 1e-9:
            break
        level_usd = price * size
        take_usd = min(rem_usd, level_usd)
        spent_usd += take_usd
        bought_shares += take_usd / price
        rem_usd -= take_usd

    vwap_ask = (spent_usd / bought_shares) if bought_shares > 0 else best_ask
    slippage_cents = max(0.0, (vwap_ask - best_ask) * 100.0)
    fillable_usd = spent_usd
    fully_filled = rem_usd <= 1e-6 and bought_shares > 0
    liquidity_ok = fully_filled and slippage_cents <= max_slippage_cents and ask_top3_usd >= max(target_usd, 15.0)

    return OrderbookDepth(
        token_id=token_id,
        best_bid=round(best_bid, 4),
        best_ask=round(best_ask, 4),
        spread_cents=round(spread_cents, 2),
        bid_depth_top3_usd=round(bid_top3_usd, 2),
        ask_depth_top3_usd=round(ask_top3_usd, 2),
        total_ask_depth_usd=round(total_ask_usd, 2),
        target_usd=round(target_usd, 2),
        vwap_ask=round(vwap_ask, 4),
        slippage_cents=round(slippage_cents, 2),
        fillable_usd=round(fillable_usd, 2),
        liquidity_ok=liquidity_ok,
    )


def fetch_orderbook_depth(
    token_id: str,
    target_usd: float = 25.0,
    max_slippage_cents: float = 1.5,
    timeout: int = 12,
) -> OrderbookDepth:
    """Fetch real-time L2 CLOB orderbook for a Polymarket token (FREE, no auth required)."""
    resp = requests.get(f"{CLOB_HOST}/book", params={"token_id": token_id}, timeout=timeout)
    resp.raise_for_status()
    return analyze_orderbook(
        resp.json(),
        token_id=token_id,
        target_usd=target_usd,
        max_slippage_cents=max_slippage_cents,
    )


def fetch_open_positions(funder_address: str, timeout: int = 12) -> list[dict[str, Any]]:
    """Fetch open Polymarket token positions for a wallet/proxy address via public Data API."""
    addr = funder_address.strip()
    if not addr:
        return []
    resp = requests.get(
        f"{DATA_API_HOST}/positions",
        params={"user": addr, "sizeThreshold": "0.1", "limit": "200"},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, list) else []


class PolymarketAccountClient:
    """Authenticated wrapper around `py-clob-client` reading credentials strictly from `<repo>/.env`."""

    def __init__(self) -> None:
        load_project_env()
        self.api_key = os.getenv("POLYMARKET_API_KEY", "").strip()
        self.api_secret = os.getenv("POLYMARKET_API_SECRET", "").strip()
        self.api_passphrase = os.getenv("POLYMARKET_API_PASSPHRASE", "").strip()
        self.private_key = os.getenv("POLYMARKET_PRIVATE_KEY", "").strip()
        self.funder = os.getenv("POLYMARKET_FUNDER_ADDRESS", "").strip()
        self.signature_type = int(os.getenv("POLYMARKET_SIGNATURE_TYPE", "1") or "1")
        self._client: Any = None

    @property
    def has_l2_creds(self) -> bool:
        return bool(self.api_key and self.api_secret and self.api_passphrase)

    @property
    def has_signing_key(self) -> bool:
        return bool(self.private_key)

    def _build_client(self) -> Any:
        if self._client is not None:
            return self._client
        from py_clob_client.client import ClobClient
        from py_clob_client.clob_types import ApiCreds

        creds = (
            ApiCreds(
                api_key=self.api_key,
                api_secret=self.api_secret,
                api_passphrase=self.api_passphrase,
            )
            if self.has_l2_creds
            else None
        )

        if self.has_signing_key:
            client = ClobClient(
                CLOB_HOST,
                key=self.private_key,
                chain_id=POLYGON_CHAIN_ID,
                creds=creds,
                signature_type=self.signature_type,
                funder=self.funder or None,
            )
            if creds is None:
                derived = client.create_or_derive_api_creds()
                client.set_api_creds(derived)
        elif creds is not None:
            # Read-only L2 authenticated client (can check balance/open orders; cannot sign new orders)
            client = ClobClient(CLOB_HOST, chain_id=POLYGON_CHAIN_ID, creds=creds)
        else:
            raise RuntimeError(
                "No Polymarket credentials found in .env. Add POLYMARKET_API_KEY / SECRET / PASSPHRASE "
                "(and POLYMARKET_PRIVATE_KEY + POLYMARKET_FUNDER_ADDRESS for balance/order signing)."
            )
        self._client = client
        return client

    def get_usdc_balance(self) -> float | None:
        """Fetch live USDC collateral balance available on Polymarket CLOB."""
        client = self._build_client()
        from py_clob_client.clob_types import AssetType, BalanceAllowanceParams

        res = client.get_balance_allowance(
            BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=self.signature_type)
        )
        raw_bal = res.get("balance") if isinstance(res, dict) else None
        if raw_bal is None:
            return None
        val = float(raw_bal)
        # Polymarket CLOB returns USDC in 6-decimal micro-units (1_000_000 = $1.00)
        return round(val / 1_000_000.0 if val >= 10_000 else val, 2)

    def get_open_orders(self) -> list[dict[str, Any]]:
        """Fetch currently resting open limit orders on your Polymarket account."""
        client = self._build_client()
        from py_clob_client.clob_types import OpenOrderParams

        orders = client.get_orders(OpenOrderParams())
        return orders if isinstance(orders, list) else []

    def get_open_positions(self) -> list[dict[str, Any]]:
        """Fetch active token holdings for your configured funder/proxy address."""
        return fetch_open_positions(self.funder) if self.funder else []

    def place_maker_limit_bid(
        self,
        token_id: str,
        price: float,
        size_shares: float,
        tick_size: str = "0.01",
        neg_risk: bool = False,
    ) -> dict[str, Any]:
        """Sign and submit a GTC Maker limit BUY order on Polymarket CLOB."""
        if not self.has_signing_key:
            raise RuntimeError(
                "POLYMARKET_PRIVATE_KEY is required in .env to sign and submit real orders."
            )
        client = self._build_client()
        from py_clob_client.clob_types import OrderArgs, OrderType, PartialCreateOrderOptions
        from py_clob_client.order_builder.constants import BUY

        order_args = OrderArgs(
            token_id=token_id,
            price=round(float(price), 2),
            size=round(float(size_shares), 2),
            side=BUY,
        )
        options = PartialCreateOrderOptions(tick_size=tick_size, neg_risk=neg_risk)
        signed = client.create_order(order_args, options=options)
        return client.post_order(signed, OrderType.GTC)


def enrich_plays_with_clob_and_exposure(
    plays: Sequence[PolymarketEVPlay],
    held_token_ids: set[str],
    open_order_token_ids: set[str],
    fetch_depth: bool = True,
    max_plays_to_probe: int = 20,
) -> list[EnrichedPolymarketPlay]:
    """Attach live L2 CLOB orderbook depth and flag duplicate account exposure."""
    enriched: list[EnrichedPolymarketPlay] = []
    for i, p in enumerate(plays):
        depth = None
        if fetch_depth and p.token_id and i < max_plays_to_probe:
            try:
                depth = fetch_orderbook_depth(p.token_id, target_usd=max(10.0, p.recommended_usd))
            except Exception:
                depth = None

        reasons: list[str] = []
        if p.token_id and p.token_id in held_token_ids:
            reasons.append("OPEN POSITION HELD")
        if p.token_id and p.token_id in open_order_token_ids:
            reasons.append("OPEN LIMIT ORDER RESTING")
        enriched.append(
            EnrichedPolymarketPlay(
                play=p,
                depth=depth,
                already_exposed=bool(reasons),
                exposure_reason=", ".join(reasons),
            )
        )
    return enriched


def format_enriched_clob_card(items: Sequence[EnrichedPolymarketPlay], top_n: int = 15) -> str:
    """Format Polymarket +EV plays enriched with real L2 orderbook depth, VWAP slippage & exposure."""
    if not items:
        return "No Polymarket +EV plays cleared the configured thresholds."

    lines = [
        f"{'TIER':<12} {'SPORT':<5} {'MATCHUP':<10} {'MKT':<6} {'SELECTION':<14} {'ASK':>6} {'VWAP':>6} {'FAIR':>6} {'EV%':>7} {'MKR_BID':>8} {'TOP3_LIQ':>9} {'STAKE':>8}",
        "-" * 120,
    ]
    for item in items[:top_n]:
        p = item.play
        d = item.depth
        vwap_str = f"{d.vwap_ask * 100:>5.1f}c" if d else "  n/a "
        liq_str = f"${d.ask_depth_top3_usd:>8,.0f}" if d else "     n/a "
        tier_lbl = "HOLDING" if item.already_exposed else p.confidence_tier
        lines.append(
            f"{tier_lbl:<12} {p.sport:<5} {p.matchup:<10} {p.market_type:<6} {p.selection:<14} "
            f"{p.ask_cents:>5.1f}c {vwap_str} {p.fair_cents:>5.1f}c {p.taker_ev_pct:>+6.2f}% "
            f"{p.maker_bid_cents:>6.1f}c {liq_str} ${p.recommended_usd:>7.2f}"
        )
        slip_txt = f"Slip: {d.slippage_cents:+.1f}c | Spread: {d.spread_cents:.1f}c" if d else "Book: unprobed"
        exp_txt = f" | [SKIP: {item.exposure_reason}]" if item.already_exposed else ""
        lines.append(
            f"   -> {p.notes} | {slip_txt} | Maker EV: {p.maker_ev_pct:+.1f}%{exp_txt} | {p.url}"
        )
    return "\n".join(lines)


def stage_maker_orders(
    items: Sequence[EnrichedPolymarketPlay],
    account: PolymarketAccountClient | None,
    execute: bool = False,
    max_order_usd: float = 25.0,
    max_session_usd: float = 100.0,
    min_shares: float = 5.0,
    log_csv: Path = PROJECT_ROOT / "data" / "polymarket_bets.csv",
) -> list[dict[str, Any]]:
    """Stage Maker limit bids with hard caps; requires explicit `[y/N]` confirmation when execute=True."""
    staged: list[dict[str, Any]] = []
    session_usd = 0.0

    for item in items:
        p = item.play
        if item.already_exposed or p.confidence_tier == "CHECK INJURY" or not p.token_id:
            continue
        usd = min(p.recommended_usd, max_order_usd, max_session_usd - session_usd)
        if usd < 1.0:
            continue
        bid_price = round(p.maker_bid_cents / 100.0, 2)
        shares = round(usd / bid_price, 2)
        if shares < min_shares:
            continue

        order_plan = {
            "sport": p.sport,
            "matchup": p.matchup,
            "selection": p.selection,
            "token_id": p.token_id,
            "side": "BUY",
            "price": bid_price,
            "shares": shares,
            "cost_usd": round(bid_price * shares, 2),
            "max_payout_usd": round(shares, 2),
            "maker_ev_pct": round(polymarket_ev_pct(p.blended_prob, bid_price), 2),
            "status": "DRY_RUN",
        }

        print(
            f"\n[ORDER STAGED] {p.sport} {p.matchup} | {p.market_type} {p.selection}\n"
            f"  BUY {shares:.2f} shares @ {bid_price*100:.1f}c = ${order_plan['cost_usd']:.2f} "
            f"(Pays ${shares:.2f} on win | Fair {p.fair_cents:.1f}c | Maker EV {order_plan['maker_ev_pct']:+.2f}%)\n"
            f"  Token: {p.token_id[:16]}... | {p.url}"
        )

        if execute:
            if account is None:
                raise RuntimeError("Account client is required for --execute.")
            ans = input("  Place this REAL USDC Maker limit bid on Polymarket? [y/N]: ").strip().lower()
            if ans == "y":
                resp = account.place_maker_limit_bid(
                    token_id=p.token_id,
                    price=bid_price,
                    size_shares=shares,
                    tick_size=p.tick_size,
                    neg_risk=p.neg_risk,
                )
                order_plan["status"] = "SUBMITTED"
                order_plan["response"] = resp
                session_usd += order_plan["cost_usd"]
                print(f"  -> SUBMITTED: {resp}")
                # Log immediately as pending record with current mid as initial closing benchmark
                append_bet_record(
                    log_csv,
                    BetRecord(
                        sport=p.sport,
                        market=f"PM_{p.market_type}_{p.selection}",
                        bet_odds=prob_to_american(bid_price),
                        closing_odds=prob_to_american(max(0.01, min(0.99, p.mid_prob))),
                        stake=order_plan["cost_usd"],
                        won=False,  # Update after game settles
                        model_prob=p.blended_prob,
                        game_id=p.event_slug,
                        placed_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    ),
                )
            else:
                order_plan["status"] = "SKIPPED_BY_USER"
                print("  -> Skipped.")
        else:
            session_usd += order_plan["cost_usd"]

        staged.append(order_plan)
        if session_usd >= max_session_usd - 1e-6:
            break

    return staged


def main(argv: list[str] | None = None) -> None:
    load_project_env()
    parser = argparse.ArgumentParser(
        description="Polymarket CLOB Account Sync, Live L2 Orderbook Depth & Safe Maker Order Stager"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Verify local .env Polymarket credentials, live USDC balance, open positions & orders.")

    p_book = sub.add_parser("book", help="Inspect live L2 CLOB orderbook depth & VWAP slippage for a token ID.")
    p_book.add_argument("--token-id", type=str, required=True)
    p_book.add_argument("--usd", type=float, default=25.0)

    p_scan = sub.add_parser("scan", help="Scan live Polymarket markets with L2 orderbook depth, exposure checks & Maker staging.")
    p_scan.add_argument("--sport", choices=["NFL", "NBA", "NHL", "ALL"], default="ALL")
    p_scan.add_argument("--bankroll", type=float, default=None, help="Override bankroll USD (auto-syncs from Polymarket USDC balance if .env connected).")
    p_scan.add_argument("--min-ev", type=float, default=3.0)
    p_scan.add_argument("--min-vol", type=float, default=1000.0)
    p_scan.add_argument("--blend-weight", type=float, default=0.40)
    p_scan.add_argument("--sims", type=int, default=25_000)
    p_scan.add_argument("--top", type=int, default=15)
    p_scan.add_argument("--stage-orders", action="store_true", help="Print staged Maker limit bids (dry-run unless --execute is also passed).")
    p_scan.add_argument("--execute", action="store_true", help="Interactively confirm [y/N] and submit real Maker limit bids via py-clob-client.")
    p_scan.add_argument("--max-order-usd", type=float, default=25.0)
    p_scan.add_argument("--max-session-usd", type=float, default=100.0)

    args = parser.parse_args(argv)

    if args.cmd == "status":
        acct = PolymarketAccountClient()
        print("POLYMARKET ACCOUNT STATUS")
        print("-" * 64)
        print(f"Project .env found     : {PROJECT_ENV_PATH.exists()} ({PROJECT_ENV_PATH})")
        print(f"L2 API creds present   : {acct.has_l2_creds}")
        print(f"Signing key present    : {acct.has_signing_key}")
        print(f"Funder address         : {acct.funder or '(not set)'}")
        print(f"Signature type         : {acct.signature_type} (0=EOA, 1=Magic/Email, 2=Proxy)")
        if acct.has_l2_creds or acct.has_signing_key:
            try:
                bal = acct.get_usdc_balance()
                print(f"Live USDC Balance      : ${bal:,.2f}" if bal is not None else "Live USDC Balance      : unavailable")
            except Exception as exc:
                print(f"Live USDC Balance      : [error: {exc}]")
            try:
                orders = acct.get_open_orders()
                print(f"Open Resting Orders    : {len(orders)}")
            except Exception as exc:
                print(f"Open Resting Orders    : [error: {exc}]")
        if acct.funder:
            try:
                positions = acct.get_open_positions()
                print(f"Active Token Positions : {len(positions)}")
                for pos in positions[:8]:
                    print(f"  - {pos.get('title', pos.get('slug', 'position'))} | {pos.get('outcome')} | {pos.get('size')} sh @ avg {pos.get('avgPrice')}")
            except Exception as exc:
                print(f"Active Token Positions : [error: {exc}]")

    elif args.cmd == "book":
        d = fetch_orderbook_depth(args.token_id, target_usd=args.usd)
        print(f"\nLIVE L2 CLOB ORDERBOOK ({d.token_id[:18]}...)")
        print("-" * 64)
        print(f"Best Bid / Ask    : {d.best_bid*100:.1f}c / {d.best_ask*100:.1f}c (Spread: {d.spread_cents:.1f}c)")
        print(f"Top-3 Bid Depth   : ${d.bid_depth_top3_usd:,.2f}")
        print(f"Top-3 Ask Depth   : ${d.ask_depth_top3_usd:,.2f} (Total Ask Book: ${d.total_ask_depth_usd:,.2f})")
        print(f"VWAP for ${d.target_usd:.2f}   : {d.vwap_ask*100:.2f}c (Slippage: {d.slippage_cents:+.2f}c | Fillable: ${d.fillable_usd:.2f})")
        print(f"Liquidity Check   : {'PASS' if d.liquidity_ok else 'THIN BOOK — USE MAKER LIMIT BID'}")

    elif args.cmd == "scan":
        acct = PolymarketAccountClient()
        held_tokens: set[str] = set()
        open_order_tokens: set[str] = set()
        bankroll = args.bankroll

        if acct.has_l2_creds or acct.has_signing_key or acct.funder:
            if bankroll is None and (acct.has_l2_creds or acct.has_signing_key):
                try:
                    live_bal = acct.get_usdc_balance()
                    if live_bal and live_bal > 0:
                        bankroll = live_bal
                        print(f"[Account] Synced live Polymarket USDC balance: ${bankroll:,.2f}")
                except Exception as exc:
                    print(f"[Account] Balance sync skipped ({exc}); using default bankroll.")
            if acct.has_l2_creds or acct.has_signing_key:
                try:
                    for o in acct.get_open_orders():
                        aid = str(o.get("asset_id") or o.get("token_id") or "")
                        if aid:
                            open_order_tokens.add(aid)
                except Exception:
                    pass
            if acct.funder:
                try:
                    for pos in acct.get_open_positions():
                        aid = str(pos.get("asset") or pos.get("token_id") or "")
                        if aid:
                            held_tokens.add(aid)
                except Exception:
                    pass
            if held_tokens or open_order_tokens:
                print(f"[Account] Tracking {len(held_tokens)} held positions & {len(open_order_tokens)} open orders for deduplication.")

        if bankroll is None:
            bankroll = 1000.0

        sports = ["NFL", "NBA", "NHL"] if args.sport == "ALL" else [args.sport]
        plays = run_live_polymarket_scan(
            sports=sports,
            bankroll=bankroll,
            min_ev_pct=args.min_ev,
            min_volume_usd=args.min_vol,
            blend_weight=args.blend_weight,
            n_sims=args.sims,
        )
        enriched = enrich_plays_with_clob_and_exposure(
            plays,
            held_token_ids=held_tokens,
            open_order_token_ids=open_order_tokens,
            fetch_depth=True,
            max_plays_to_probe=args.top,
        )
        print()
        print(format_enriched_clob_card(enriched, top_n=args.top))

        if args.stage_orders or args.execute:
            mode = "LIVE INTERACTIVE EXECUTION" if args.execute else "DRY-RUN STAGING (pass --execute to confirm & place)"
            print(f"\n=== {mode} (Max Order ${args.max_order_usd:.0f} | Max Session ${args.max_session_usd:.0f}) ===")
            stage_maker_orders(
                enriched,
                account=acct if args.execute else None,
                execute=args.execute,
                max_order_usd=args.max_order_usd,
                max_session_usd=args.max_session_usd,
            )


if __name__ == "__main__":
    main()
