"""Read-Only Full-Balance EV Budget Allocator & Bot Watchlist Generator (`game` vs `slate` modes).

Takes your target budget (live Polymarket US `buyingPower` via read-only `account.balances()`, or an
explicit `--budget` USD amount), ranks the highest fee-adjusted +EV plays from our models, allocates
up to 100% of that budget proportionally by EV-tier weight (`A+=3x`, `A=2x`, `B=1x`) with concentration
caps, and generates `configs/bot_watchlist.json` + a full confirmation table.

Strictly read-only: NEVER places, modifies, or cancels any order.
"""

from __future__ import annotations

import argparse
import json
import math
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any, Sequence

from betting_analyst.pm_us_paper import (
    DEFAULT_LEDGER_DIR,
    DEFAULT_TAKER_FEE_THETA,
    _load_ledger,
    default_ledger_path,
    run_paper_snapshot,
)
from betting_analyst.pm_us_props import DEFAULT_PROPS_LEDGER, run_nfl_props_snapshot

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WATCHLIST_OUT = PROJECT_ROOT / "configs" / "bot_watchlist.json"

TIER_WEIGHTS: dict[str, float] = {
    "A+ (Strong)": 3.0,
    "A (Solid)": 2.0,
    "B (Lean)": 1.0,
    "CHECK INJURY": 0.0,
}


def _gross_fee(contracts: int, price_paid: Decimal, theta: Decimal) -> Decimal:
    raw = theta * Decimal(str(contracts)) * price_paid * (Decimal("1") - price_paid)
    return raw.quantize(Decimal("0.01"), rounding=ROUND_CEILING)


def _max_cost(contracts: int, price_paid: Decimal, theta: Decimal) -> Decimal:
    base = (Decimal(str(contracts)) * price_paid).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    return base + _gross_fee(contracts, price_paid, theta)


def _snap_down_to_tick(price: float, tick: float) -> Decimal:
    t = Decimal(str(tick))
    p = Decimal(str(round(price, 6)))
    steps = (p / t).to_integral_value(rounding=ROUND_FLOOR)
    snapped = steps * t
    return max(Decimal("0.05"), min(Decimal("0.90"), snapped))


def allocate_budget_across_plays(
    plays: Sequence[dict[str, Any]],
    total_budget_usd: float,
    mode: str = "game",
    top_n: int | None = None,
    max_single_pct: float | None = None,
    max_per_game_pct: float | None = None,
    min_play_usd: float = 50.0,
    theta: float = DEFAULT_TAKER_FEE_THETA,
) -> list[dict[str, Any]]:
    """Allocate up to 100% of `total_budget_usd` across highest-EV plays using concentrated EV-weighted sizing.

    Enforces `min_play_usd` (default $50) so bankrolls concentrate into meaningful $50-$100+ bets rather
    than scattering tiny $10-$15 scraps across a dozen games.

    - `mode="game"` : concentrates budget across top plays on one game (default max_single=35%, max_per_game=100%, top_n=5).
    - `mode="slate"`: focuses budget across top games in a slate (default max_single=25%, max_per_game=35%, top_n=8).
    """
    m = mode.strip().lower()
    if m not in {"game", "slate"}:
        raise ValueError("mode must be 'game' or 'slate'.")

    n_cap = top_n if top_n is not None else (5 if m == "game" else 8)
    single_cap_pct = max_single_pct if max_single_pct is not None else (35.0 if m == "game" else 25.0)
    game_cap_pct = max_per_game_pct if max_per_game_pct is not None else (100.0 if m == "game" else 30.0)

    budget = max(0.0, float(total_budget_usd))
    eff_min = min(float(min_play_usd), budget) if budget >= 5.0 else float(min_play_usd)
    if budget < 5.0 or budget < eff_min:
        return []

    # Filter out CHECK INJURY and non-positive EV plays, deduplicate by market_slug
    clean: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for p in sorted(plays, key=lambda x: -float(x.get("fee_adj_ev_pct", 0.0))):
        if p.get("confidence_tier") == "CHECK INJURY":
            continue
        if float(p.get("fee_adj_ev_pct", 0.0)) <= 0.0:
            continue
        ms = str(p.get("market_slug") or "")
        if not ms or ms in seen_slugs:
            continue
        seen_slugs.add(ms)
        clean.append(p)

    # Cap play count so every chosen play can meet the $50+ minimum floor
    max_by_min = max(1, int(budget // max(eff_min, 1.0)))
    selected = clean[: min(n_cap, max_by_min)]
    if not selected:
        return []

    def _waterfill(cands: list[dict[str, Any]]) -> list[float]:
        weights: list[float] = []
        for p in cands:
            tw = TIER_WEIGHTS.get(str(p.get("confidence_tier", "B (Lean)")), 1.0)
            ev_boost = min(2.0, max(0.2, float(p.get("fee_adj_ev_pct", 2.0)) / 5.0))
            weights.append(tw * ev_boost)

        # Ensure single-play cap allows full budget deployment when concentrated on <=4 plays
        eff_single_pct = max(single_cap_pct, min(100.0, round(100.0 / max(1, len(cands)) + 10.0, 1))) if len(cands) <= 4 else single_cap_pct
        max_single_usd = budget * (eff_single_pct / 100.0)
        max_game_usd = budget * (game_cap_pct / 100.0)

        alloc_vec = [0.0] * len(cands)
        rem = budget
        for _ in range(12):
            if rem <= 0.50:
                break
            game_used: dict[str, float] = {}
            for p, a in zip(cands, alloc_vec):
                eg = str(p.get("event_slug") or "")
                game_used[eg] = game_used.get(eg, 0.0) + a

            elig_idx = []
            for i, p in enumerate(cands):
                eg = str(p.get("event_slug") or "")
                headroom_single = max(0.0, max_single_usd - alloc_vec[i])
                headroom_game = max(0.0, max_game_usd - game_used.get(eg, 0.0))
                if min(headroom_single, headroom_game) > 0.25:
                    elig_idx.append(i)
            if not elig_idx:
                break

            w_sum = sum(weights[i] for i in elig_idx)
            if w_sum <= 0:
                break
            moved = 0.0
            for i in elig_idx:
                eg = str(cands[i].get("event_slug") or "")
                share = rem * (weights[i] / w_sum)
                headroom_single = max(0.0, max_single_usd - alloc_vec[i])
                headroom_game = max(0.0, max_game_usd - game_used.get(eg, 0.0))
                add = min(share, headroom_single, headroom_game)
                if add > 0:
                    alloc_vec[i] += add
                    game_used[eg] = game_used.get(eg, 0.0) + add
                    moved += add
            rem -= moved
            if moved < 0.25:
                break
        return alloc_vec

    # Prune any play that falls below `eff_min` and re-concentrate its dollars onto the stronger plays
    alloc = _waterfill(selected)
    while len(selected) > 1:
        min_idx = min(range(len(alloc)), key=lambda i: alloc[i])
        if alloc[min_idx] >= eff_min - 0.01:
            break
        selected = [p for i, p in enumerate(selected) if i != min_idx]
        alloc = _waterfill(selected)

    theta_dec = Decimal(str(theta))
    out: list[dict[str, Any]] = []
    for p, usd_raw in zip(selected, alloc):
        usd_cap = round(usd_raw, 2)
        if usd_cap < eff_min - 0.01:
            continue
        tick = float(p.get("tick") or 0.01)
        min_qty = float(p.get("min_qty") or 0.01)
        side = str(p.get("side") or "YES").upper()
        cur_px = float(p["price_paid"])
        # Trigger ceiling = current ask (snapped on tick), never chasing above blended_prob - 1.5c
        blended = float(p.get("blended_prob", cur_px + 0.03))
        max_fair_px = max(cur_px, blended - 0.015)
        trig_dec = _snap_down_to_tick(min(cur_px, max_fair_px), tick)
        usd_dec = Decimal(str(f"{usd_cap:.2f}"))

        qty = int(math.floor(float(usd_dec / trig_dec)))
        while qty > 0 and _max_cost(qty, trig_dec, theta_dec) > usd_dec:
            qty -= 1
        if qty < max(1, int(math.ceil(min_qty))):
            continue
        actual_max_cost = _max_cost(qty, trig_dec, theta_dec)
        out.append(
            {
                "slug": str(p["market_slug"]),
                "event_slug": str(p.get("event_slug") or ""),
                "sport": str(p.get("sport") or ""),
                "label": str(p.get("selection") or p["market_slug"]),
                "tier": str(p.get("confidence_tier") or ""),
                "ev_pct": float(p.get("fee_adj_ev_pct", 0.0)),
                "blended_prob": round(blended, 4),
                "side": side,
                "action": "BUY",
                "trigger_max_price": float(trig_dec),
                "max_contracts": qty,
                "max_usd_per_order": float(actual_max_cost),
                "expected_tick": tick,
                "expected_min_qty": min_qty,
                "book_depth_usd": p.get("top3_book_depth_usd"),
            }
        )
    return out


def build_watchlist_config(
    allocated_markets: Sequence[dict[str, Any]],
    total_budget_usd: float,
    mode: str,
    poll_interval_seconds: int = 30,
    min_order_interval_seconds: int = 60,
    min_book_depth_usd: float = 200.0,
) -> dict[str, Any]:
    """Build a `pm_us_bot.py`-compatible JSON config from allocated plays."""
    total_planned = round(sum(float(m["max_usd_per_order"]) for m in allocated_markets), 2)
    max_single = max((float(m["max_usd_per_order"]) for m in allocated_markets), default=0.0)
    return {
        "bot_version": "pm_us_bot_v1",
        "description": f"Auto-EV {mode.upper()} watchlist allocating ${total_planned:.2f} of ${total_budget_usd:.2f} budget",
        "execution": {
            "order_type": "ORDER_TYPE_LIMIT",
            "tif": "TIME_IN_FORCE_IMMEDIATE_OR_CANCEL",
            "manual_order_indicator": "MANUAL_ORDER_INDICATOR_AUTOMATIC",
            "max_usd_per_order": round(max_single, 2),
            "max_orders_per_run": len(allocated_markets),
            "max_total_exposure_usd": round(min(total_budget_usd, total_planned + 0.50), 2),
            "min_price": 0.05,
            "max_price": 0.90,
            "max_spread": 0.04,
            "min_book_depth_usd": float(min_book_depth_usd),
            "bbo_sanity_max_ticks": 2,
            "poll_interval_seconds": int(poll_interval_seconds),
            "min_order_interval_seconds": int(min_order_interval_seconds),
            "taker_fee_theta": float(DEFAULT_TAKER_FEE_THETA),
            "state_dir": "data/bot_state",
        },
        "markets": [
            {
                "slug": m["slug"],
                "label": m["label"],
                "side": m["side"],
                "action": m["action"],
                "trigger_max_price": m["trigger_max_price"],
                "max_contracts": m["max_contracts"],
                "max_usd_per_order": m["max_usd_per_order"],
                "expected_tick": m["expected_tick"],
                "expected_min_qty": m["expected_min_qty"],
            }
            for m in allocated_markets
        ],
    }


def format_allocation_table(allocated: Sequence[dict[str, Any]], total_budget_usd: float, mode: str) -> str:
    if not allocated:
        return "No clean +EV plays available to allocate."
    planned = sum(float(m["max_usd_per_order"]) for m in allocated)
    pct_used = (planned / total_budget_usd * 100.0) if total_budget_usd > 0 else 0.0
    lines = [
        f"\nAUTO-EV BUDGET ALLOCATION ({mode.upper()} MODE | Budget=${total_budget_usd:,.2f} | Allocated=${planned:,.2f} [{pct_used:.1f}%])",
        "=" * 116,
        f"{'TIER':<12} {'SPORT':<9} {'SELECTION':<34} {'SIDE':<4} {'TRIG':>6} {'QTY':>5} {'ALLOC$':>8} {'EV%':>7} {'TICK':>6}",
        "-" * 116,
    ]
    for m in allocated:
        lines.append(
            f"{m['tier']:<12} {m['sport']:<9} {m['label'][:34]:<34} {m['side']:<4} "
            f"{m['trigger_max_price']*100:>5.1f}c {m['max_contracts']:>5d} ${m['max_usd_per_order']:>7.2f} "
            f"{m['ev_pct']:>+6.2f}% {m['expected_tick']:>6.4g}"
        )
    lines.append("=" * 116)
    lines.append("Review every slug, trigger & allocation above before running `pm_us_bot`.")
    return "\n".join(lines)


def _load_pending_from_ledgers(sports: Sequence[str], event_slug: str | None = None) -> list[dict[str, Any]]:
    plays: list[dict[str, Any]] = []
    req = [s.strip().upper() for s in sports]
    for sp in req:
        path = DEFAULT_PROPS_LEDGER if sp == "NFL_PROPS" else default_ledger_path(sp)
        for rec in _load_ledger(path):
            if rec.get("status") != "PENDING":
                continue
            if event_slug and str(rec.get("event_slug") or "") != event_slug:
                continue
            plays.append(rec)
    return plays


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read-Only Full-Balance EV Budget Allocator & Bot Watchlist Builder")
    parser.add_argument("--mode", type=str, required=True, choices=["game", "slate"])
    parser.add_argument("--budget", type=float, required=True, help="Total USD budget to allocate (e.g. your available buyingPower)")
    parser.add_argument("--sports", nargs="+", default=["NFL", "NFL_PROPS"], help="Sports to include: NFL, NFL_PROPS, NBA, NHL, NCAAB")
    parser.add_argument("--event-slug", type=str, default=None, help="Single event slug for --mode game (e.g. nfl-min-ne-2026-12-10)")
    parser.add_argument("--top", type=int, default=None, help="Max plays to include (default 6 for game, 12 for slate)")
    parser.add_argument("--max-single-pct", type=float, default=None, help="Max % of budget on any single play (default 35% game, 20% slate)")
    parser.add_argument("--max-per-game-pct", type=float, default=None, help="Max % of budget on any single game (default 100% game, 30% slate)")
    parser.add_argument("--live-scan", action="store_true", help="Run fresh keyless live scans instead of reading today's pending ledgers")
    parser.add_argument("--overrides", type=str, default=None, help="Optional injury/weather overrides JSON for live scan")
    parser.add_argument("--write-watchlist", type=str, default=None, help="Optional path to write bot_watchlist.json (omit to preview only)")
    args = parser.parse_args(argv)

    if args.live_scan:
        plays: list[dict[str, Any]] = []
        for sp in [s.strip().upper() for s in args.sports]:
            if sp == "NFL_PROPS":
                slugs = [args.event_slug] if args.event_slug else None
                plays.extend(run_nfl_props_snapshot(event_slugs=slugs, top_n=20))
            else:
                res = run_paper_snapshot(sp, overrides_path=args.overrides, top_n=20)
                if args.event_slug:
                    res = [r for r in res if r.get("event_slug") == args.event_slug]
                plays.extend(res)
    else:
        plays = _load_pending_from_ledgers(args.sports, event_slug=args.event_slug)

    allocated = allocate_budget_across_plays(
        plays,
        total_budget_usd=args.budget,
        mode=args.mode,
        top_n=args.top,
        max_single_pct=args.max_single_pct,
        max_per_game_pct=args.max_per_game_pct,
    )
    print(format_allocation_table(allocated, total_budget_usd=args.budget, mode=args.mode))

    if args.write_watchlist and allocated:
        cfg = build_watchlist_config(allocated, total_budget_usd=args.budget, mode=args.mode)
        out_p = Path(args.write_watchlist)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"\n[Watchlist Written] {out_p} ({len(allocated)} markets). Review above before running `pm_us_bot`.")


if __name__ == "__main__":
    main()
