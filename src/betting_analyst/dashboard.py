"""Live 24/7 Betting Model Accuracy, EV, Unit Sizing & Human-Gated Order Hub.

Defaults to STRICTLY READ-ONLY / DRY-RUN mode (zero live orders unless the human explicitly
starts the server with `--with-account` AND exports `POLYMARKET_LIVE_TRADING=1` on their own server).
Every order-writing action routes through `pm_us_trade.execute_single_order_gateway` /
`cancel_single_order_gateway` and requires a live `POST /v1/order/preview` confirmation table first.
Serves an interactive dark-theme quantitative dashboard on http://127.0.0.1:8787 powered by:
  - All paper-trading ledgers (`data/paper_trades/*_paper_ledger.jsonl`)
  - Editable model configs (`configs/models/*.json`)
  - Live self-learning calibration diagnostics (`optimize_blend_weight` from settled trades)
  - 24/7 read-only tracker heartbeat & daily health snapshots (`data/reports/daily_health_*.json`)
  - Sanitized read-only bot audit feed (`data/bot_state/bot_audit.jsonl`, zero secrets)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import threading
import time
import uuid
import webbrowser
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import numpy as np

from betting_analyst.best_value import rank_best_value_bets, rank_pure_model_plays
from betting_analyst.book_edge import (
    enrich_model_plays_with_cached_pinnacle,
    load_latest_book_edge,
    scan_book_edge_all,
)
from betting_analyst.pm_us_mm import DEFAULT_MM_DIR, load_latest_mm_payload, run_mm_scan
from betting_analyst.stage6_calibrate import optimize_blend_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEDGER_DIR = PROJECT_ROOT / "data" / "paper_trades"
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
BOT_STATE_DIR = PROJECT_ROOT / "data" / "bot_state"
CONFIGS_DIR = PROJECT_ROOT / "configs" / "models"
MM_DIR = DEFAULT_MM_DIR

_MARKET_SEARCH_LOCK = threading.Lock()
_MARKET_SEARCH_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_MARKET_SEARCH_TTL_SEC = 45.0


def _quote_val(q: Any) -> float | None:
    if q is None:
        return None
    if isinstance(q, dict):
        q = q.get("value")
    try:
        return float(q)
    except Exception:
        return None


def _search_live_pm_us_markets(query: str, sport_filter: str = "ALL", limit: int = 18) -> dict[str, Any]:
    """Strictly keyless public search across open Polymarket US sports markets (cached 45s)."""
    q = str(query or "").strip().lower()
    sp_req = str(sport_filter or "ALL").strip().upper()
    now_ts = time.time()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if len(q) < 2:
        return {"ok": True, "checked_utc": now_utc, "results": []}

    from betting_analyst.pm_us_paper import fetch_live_pm_us_events

    sports = ("NFL", "NBA", "NHL", "NCAAB") if sp_req in {"ALL", ""} else ((sp_req,) if sp_req in {"NFL", "NBA", "NHL", "NCAAB"} else ("NFL",))
    matches: list[dict[str, Any]] = []

    for sp in sports:
        with _MARKET_SEARCH_LOCK:
            cached = _MARKET_SEARCH_CACHE.get(sp)
        if cached and (now_ts - cached[0]) < _MARKET_SEARCH_TTL_SEC:
            events = cached[1]
        else:
            try:
                events = fetch_live_pm_us_events(sp, max_events=12 if sp != "NCAAB" else 20)
            except Exception:
                events = []
            with _MARKET_SEARCH_LOCK:
                _MARKET_SEARCH_CACHE[sp] = (now_ts, events)

        for ev in events:
            ev_slug = str(ev.get("slug") or "")
            ev_title = str(ev.get("title") or ev_slug)
            ev_date = str(ev.get("startTime") or "")[:10]
            for m in ev.get("markets") or []:
                if m.get("status") != "MARKET_STATUS_OPEN":
                    continue
                mslug = str(m.get("slug") or "")
                question = str(m.get("question") or mslug)
                hay = f"{question} {mslug} {ev_title} {ev_slug}".lower()
                if not all(tok in hay for tok in q.split()):
                    continue
                yes_bid = _quote_val(m.get("bestBidQuote"))
                yes_ask = _quote_val(m.get("bestAskQuote"))
                tick = float(m.get("orderPriceMinTickSize") or 0.01)
                no_ask = round(1.0 - yes_bid, 4) if yes_bid is not None else None
                no_bid = round(1.0 - yes_ask, 4) if yes_ask is not None else None
                matches.append(
                    {
                        "sport": "NFL_PROPS" if (sp == "NFL" and "player" in str(m.get("sportsMarketType") or "").lower()) else sp,
                        "event_slug": ev_slug,
                        "event_date": ev_date,
                        "matchup": ev_title,
                        "market_slug": mslug,
                        "question": question,
                        "yes_bid": round(yes_bid, 4) if yes_bid is not None else None,
                        "yes_ask": round(yes_ask, 4) if yes_ask is not None else None,
                        "no_bid": no_bid,
                        "no_ask": no_ask,
                        "tick": tick,
                        "checked_utc": now_utc,
                    }
                )
                if len(matches) >= limit * 3:
                    break

    # Prioritize quoted liquid markets first
    matches.sort(key=lambda x: (0 if (x["yes_bid"] is not None and x["yes_ask"] is not None) else 1, abs((x["yes_ask"] or 0.5) - (x["yes_bid"] or 0.5))))
    return {"ok": True, "checked_utc": now_utc, "results": matches[:limit]}


def is_live_trading_armed(include_account: bool) -> bool:
    """True ONLY when server runs with --with-account AND human explicitly set POLYMARKET_LIVE_TRADING=1."""
    return bool(include_account and os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1")


_ACTIVITY_TIER_CACHE: dict[str, Any] = {
    "fetched_epoch": 0.0,
    "taker_vol_30d": None,
    "maker_vol_30d": None,
    "est_app_tier": None,
    "recent_trades": [],
}


def fetch_local_account_readonly(client: Any | None = None) -> dict[str, Any]:
    """Authenticated READ-ONLY Polymarket US account snapshot (Workflow c only, zero order code).

    Intended exclusively for local execution on the user's own machine with POLYMARKET_KEY_ID and
    POLYMARKET_SECRET_KEY exported in their shell. Never reads .env, never prints keys, and never
    calls any order-writing endpoint.
    """
    checked_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    use_tier_cache = client is None
    if client is None:
        key_id = os.environ.get("POLYMARKET_KEY_ID", "").strip()
        secret = os.environ.get("POLYMARKET_SECRET_KEY", "").strip()
        if not key_id or not secret:
            return {
                "connected": False,
                "checked_utc": checked_utc,
                "error": "POLYMARKET_KEY_ID / POLYMARKET_SECRET_KEY not set in local shell.",
            }
        from polymarket_us import PolymarketUS

        client = PolymarketUS(key_id=key_id, secret_key=secret)

    try:
        bal_resp = client.account.balances() or {}
        balances = bal_resp.get("balances") or []
        primary = balances[0] if balances else {}
        current_balance = round(float(primary.get("currentBalance", 0.0) or 0.0), 2)
        buying_power = round(float(primary.get("buyingPower", 0.0) or 0.0), 2)
        open_orders_usd = round(float(primary.get("openOrders", 0.0) or 0.0), 2)
        unsettled_usd = round(float(primary.get("unsettledFunds", 0.0) or 0.0), 2)

        raw_positions: dict[str, Any] = {}
        cursor: str | None = None
        for _ in range(20):
            pos_resp = client.portfolio.positions({"cursor": cursor} if cursor else {}) or {}
            chunk = pos_resp.get("positions") or {}
            if isinstance(chunk, dict):
                raw_positions.update(chunk)
            if pos_resp.get("eof", True) or not pos_resp.get("nextCursor"):
                break
            cursor = str(pos_resp["nextCursor"])

        active_positions: list[dict[str, Any]] = []
        for slug, info in sorted(raw_positions.items()):
            if not isinstance(info, dict):
                continue
            net_s = str(info.get("netPositionDecimal", info.get("netPosition", "0")) or "0")
            try:
                net_v = float(net_s)
            except ValueError:
                net_v = 0.0
            if abs(net_v) <= 1e-9:
                continue
            cost_val = info.get("cost")
            if isinstance(cost_val, dict):
                cost_val = cost_val.get("value")
            active_positions.append(
                {
                    "market_slug": slug,
                    "side": "YES" if net_v > 0 else "NO",
                    "contracts": round(abs(net_v), 4),
                    "net_position_decimal": net_s,
                    "cost_usd": round(float(cost_val), 2) if cost_val not in (None, "") else None,
                }
            )

        raw_orders = (client.orders.list() or {}).get("orders") or []
        open_orders: list[dict[str, Any]] = []
        for o in raw_orders:
            if not isinstance(o, dict):
                continue
            px = o.get("price")
            px_val = px.get("value") if isinstance(px, dict) else px
            open_orders.append(
                {
                    "id": o.get("id"),
                    "market_slug": o.get("marketSlug") or o.get("market_slug"),
                    "intent": o.get("intent"),
                    "price_yes": px_val,
                    "quantity": o.get("quantity"),
                    "leaves_quantity": o.get("leavesQuantity", o.get("leaves_quantity")),
                    "state": o.get("state"),
                }
            )

        taker_vol_30d: float | None = None
        maker_vol_30d: float | None = None
        est_app_tier: str | None = None
        recent_trades: list[dict[str, Any]] = []
        now_ep = time.time()
        if use_tier_cache and _ACTIVITY_TIER_CACHE["fetched_epoch"] and (now_ep - float(_ACTIVITY_TIER_CACHE["fetched_epoch"])) < 600.0:
            taker_vol_30d = _ACTIVITY_TIER_CACHE["taker_vol_30d"]
            maker_vol_30d = _ACTIVITY_TIER_CACHE["maker_vol_30d"]
            est_app_tier = _ACTIVITY_TIER_CACHE["est_app_tier"]
            recent_trades = list(_ACTIVITY_TIER_CACHE.get("recent_trades") or [])
        elif hasattr(client.portfolio, "activities"):
            try:
                cutoff = datetime.now(timezone.utc) - timedelta(days=30)
                tv, mv = 0.0, 0.0
                act_cursor: str | None = None
                for _ in range(15):
                    act_resp = client.portfolio.activities({"limit": 100, **({"cursor": act_cursor} if act_cursor else {})}) or {}
                    for a in act_resp.get("activities") or []:
                        if a.get("type") != "ACTIVITY_TYPE_TRADE":
                            continue
                        t = a.get("trade") or {}
                        ts_iso = str(t.get("createTime") or "")
                        ts_raw = ts_iso.replace("Z", "+00:00")
                        if ts_raw:
                            try:
                                if datetime.fromisoformat(ts_raw) < cutoff:
                                    continue
                            except ValueError:
                                pass
                        px_v = float(((t.get("price") or {}).get("value")) or 0.0)
                        qty_v = float(t.get("qtyDecimal") or t.get("qty") or 0.0)
                        notional = px_v * qty_v
                        is_agg = bool(t.get("isAggressor"))
                        if is_agg:
                            tv += notional
                        else:
                            mv += notional
                        if len(recent_trades) < 30:
                            recent_trades.append(
                                {
                                    "time_utc": ts_iso[:19].replace("T", " "),
                                    "market_slug": str(t.get("marketSlug") or t.get("market_slug") or ""),
                                    "side": str(t.get("side") or t.get("intent") or "").replace("ORDER_INTENT_", "").replace("BUY_", ""),
                                    "price": round(px_v, 4),
                                    "qty": round(qty_v, 2),
                                    "cost_usd": round(notional, 2),
                                    "role": "Taker" if is_agg else "Maker ($0)",
                                }
                            )
                    if act_resp.get("eof", True) or not act_resp.get("nextCursor"):
                        break
                    act_cursor = str(act_resp["nextCursor"])
                taker_vol_30d = round(tv, 2)
                maker_vol_30d = round(mv, 2)
                est_app_tier = (
                    "Tier 4 (0.0695)"
                    if tv >= 250_000
                    else ("Tier 3 (0.09)" if tv >= 50_000 else ("Tier 2 (0.10)" if tv >= 10_000 else "Tier 1 (0.11)"))
                )
                if use_tier_cache:
                    _ACTIVITY_TIER_CACHE.update(
                        {
                            "fetched_epoch": now_ep,
                            "taker_vol_30d": taker_vol_30d,
                            "maker_vol_30d": maker_vol_30d,
                            "est_app_tier": est_app_tier,
                            "recent_trades": recent_trades,
                        }
                    )
            except Exception:
                pass

        return {
            "connected": True,
            "checked_utc": checked_utc,
            "current_balance": current_balance,
            "buying_power": buying_power,
            "open_orders_usd": open_orders_usd,
            "unsettled_funds_usd": unsettled_usd,
            "taker_vol_30d": taker_vol_30d,
            "maker_vol_30d": maker_vol_30d,
            "est_app_tier": est_app_tier,
            "positions": active_positions,
            "open_orders": open_orders,
            "recent_trades": recent_trades,
        }
    except Exception as exc:
        return {
            "connected": False,
            "checked_utc": checked_utc,
            "error": f"Account read failed ({type(exc).__name__})",
        }

TIER_UNITS: dict[str, float] = {
    "A+ (Strong)": 1.5,
    "A (Solid)": 1.0,
    "B (Lean)": 0.5,
    "CHECK INJURY": 0.0,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _safe_mean(vals: list[float], ndigits: int = 4) -> float | None:
    return round(statistics.mean(vals), ndigits) if vals else None


def _trade_unit_size(trade: dict[str, Any]) -> float:
    """Assign canonical unit size (0.0u / 0.5u / 1.0u / 1.5u) from tier & Kelly sizing."""
    tier = str(trade.get("confidence_tier") or "")
    if tier == "CHECK INJURY":
        return 0.0
    if tier in TIER_UNITS:
        return TIER_UNITS[tier]
    ev = float(trade.get("fee_adj_ev_pct", 0.0))
    return 1.5 if ev >= 6.0 else (1.0 if ev >= 3.5 else (0.5 if ev >= 1.5 else 0.0))


def _summarize_bucket(items: list[dict[str, Any]]) -> dict[str, Any]:
    settled = [x for x in items if x.get("status") in {"WON", "LOST"}]
    pending = [x for x in items if x.get("status") == "PENDING"]
    with_clv = [x for x in items if x.get("clv_cents") is not None]

    staked = sum(float(x.get("paper_stake_usd", 0.0)) for x in settled)
    taker_pnl = sum(float(x.get("paper_pnl_usd", 0.0)) for x in settled)
    maker_pnl = sum(float(x.get("maker_paper_pnl_usd", x.get("paper_pnl_usd", 0.0))) for x in settled)
    wins = sum(1 for x in settled if x.get("status") == "WON")
    n_s = len(settled)

    # EV% averages (all items & settled items)
    evs_all = [float(x["fee_adj_ev_pct"]) for x in items if x.get("fee_adj_ev_pct") is not None]
    evs_settled = [float(x["fee_adj_ev_pct"]) for x in settled if x.get("fee_adj_ev_pct") is not None]
    mkr_evs = [float(x["maker_ev_pct"]) for x in items if x.get("maker_ev_pct") is not None]

    # Standardized units risked & net units won/lost (1.0u = $20 baseline on $1,000 paper bankroll)
    units_risked = 0.0
    units_net = 0.0
    for x in settled:
        u = _trade_unit_size(x)
        if u <= 0:
            continue
        eff_cost = float(x.get("effective_cost") or x.get("price_paid") or 0.5)
        units_risked += u
        if x.get("status") == "WON":
            units_net += u * ((1.0 / max(0.02, eff_cost)) - 1.0)
        else:
            units_net -= u

    win_rate = round(100.0 * wins / n_s, 2) if n_s else None
    exp_win_rate = round(100.0 * statistics.mean(float(x.get("blended_prob", 0.5)) for x in settled), 2) if n_s else None
    briers = [float(x["brier"]) for x in settled if x.get("brier") is not None]
    lls = [float(x["log_loss"]) for x in settled if x.get("log_loss") is not None]
    clvs = [float(x["clv_cents"]) for x in with_clv]
    beat_close = round(100.0 * sum(1 for c in clvs if c > 0) / len(clvs), 1) if clvs else None

    return {
        "total": len(items),
        "pending": len(pending),
        "settled": n_s,
        "wins": wins,
        "losses": n_s - wins,
        "win_rate_pct": win_rate,
        "exp_win_rate_pct": exp_win_rate,
        "calibration_gap_pct": round(win_rate - exp_win_rate, 2) if (win_rate is not None and exp_win_rate is not None) else None,
        "avg_ev_pct": _safe_mean(evs_all, 2),
        "settled_avg_ev_pct": _safe_mean(evs_settled, 2),
        "avg_maker_ev_pct": _safe_mean(mkr_evs, 2),
        "units_risked": round(units_risked, 2),
        "units_net": round(units_net, 2),
        "staked_usd": round(staked, 2),
        "taker_pnl_usd": round(taker_pnl, 2),
        "taker_roi_pct": round(100.0 * taker_pnl / staked, 2) if staked > 0 else 0.0,
        "maker_pnl_usd": round(maker_pnl, 2),
        "maker_roi_pct": round(100.0 * maker_pnl / staked, 2) if staked > 0 else 0.0,
        "brier": _safe_mean(briers),
        "log_loss": _safe_mean(lls),
        "clv_count": len(clvs),
        "mean_clv_cents": round(statistics.mean(clvs), 2) if clvs else None,
        "beat_close_pct": beat_close,
    }


def _compute_self_learning_metrics(settled: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit empirical optimal model-vs-market blend weight & Brier skill score from settled paper trades."""
    usable = [
        t
        for t in settled
        if t.get("raw_model_prob") is not None
        and t.get("market_mid_prob") is not None
        and t.get("actual_outcome") is not None
    ]
    if len(usable) < 10:
        return {
            "ready": False,
            "n_usable": len(usable),
            "optimal_blend_weight": None,
            "model_brier": None,
            "market_brier": None,
            "brier_skill_vs_market": None,
        }

    p_raw = np.array([float(t["raw_model_prob"]) for t in usable], dtype=np.float64)
    p_mkt = np.array([float(t["market_mid_prob"]) for t in usable], dtype=np.float64)
    p_bld = np.array([float(t["blended_prob"]) for t in usable], dtype=np.float64)
    y = np.array([int(t["actual_outcome"]) for t in usable], dtype=np.int64)

    opt_w, opt_ll = optimize_blend_weight(p_raw, p_mkt, y)
    brier_bld = float(np.mean((p_bld - y) ** 2))
    brier_mkt = float(np.mean((p_mkt - y) ** 2))
    brier_skill = round(brier_mkt - brier_bld, 5)  # Positive = our blended model beat market mid!

    return {
        "ready": True,
        "n_usable": len(usable),
        "optimal_blend_weight": round(float(opt_w), 3),
        "optimal_log_loss": round(float(opt_ll), 5),
        "model_brier": round(brier_bld, 5),
        "market_brier": round(brier_mkt, 5),
        "brier_skill_vs_market": brier_skill,
    }


def build_dashboard_payload(
    ledger_dir: Path = LEDGER_DIR,
    reports_dir: Path = REPORTS_DIR,
    bot_state_dir: Path = BOT_STATE_DIR,
    configs_dir: Path = CONFIGS_DIR,
    *,
    include_account: bool = False,
    account_client: Any | None = None,
) -> dict[str, Any]:
    """Aggregate all paper ledgers, EV & unit metrics, equity curves, learning diagnostics & heartbeat."""
    all_trades: list[dict[str, Any]] = []
    if ledger_dir.exists():
        for lp in sorted(ledger_dir.glob("*_paper_ledger.jsonl")):
            for r in _read_jsonl(lp):
                r.setdefault("sport", lp.stem.replace("_paper_ledger", "").upper())
                r["unit_size"] = _trade_unit_size(r)
                all_trades.append(r)

    all_trades.sort(key=lambda x: str(x.get("snapshot_utc") or x.get("event_date") or ""))

    raw_clean_trades = [t for t in all_trades if t.get("confidence_tier") != "CHECK INJURY"]
    dedup_clean: dict[tuple[str, str], dict[str, Any]] = {}
    for t in raw_clean_trades:
        k = (str(t.get("market_slug") or t.get("trade_id") or ""), str(t.get("side") or ""))
        prev = dedup_clean.get(k)
        # Prefer settled rows over pending, otherwise keep most recent snapshot
        if prev is None:
            dedup_clean[k] = t
        else:
            prev_s = prev.get("status") in {"WON", "LOST"}
            cur_s = t.get("status") in {"WON", "LOST"}
            if (cur_s and not prev_s) or (cur_s == prev_s and str(t.get("snapshot_utc") or "") >= str(prev.get("snapshot_utc") or "")):
                dedup_clean[k] = t
    clean_trades = sorted(dedup_clean.values(), key=lambda x: str(x.get("snapshot_utc") or x.get("event_date") or ""))
    quarantined = [t for t in all_trades if t.get("confidence_tier") == "CHECK INJURY"]

    overall = _summarize_bucket(all_trades)
    clean_summary = _summarize_bucket(clean_trades)
    quarantine_summary = _summarize_bucket(quarantined)

    by_sport = {
        sp: _summarize_bucket([t for t in all_trades if str(t.get("sport", "UNK")).upper() == sp])
        for sp in sorted({str(t.get("sport", "UNK")).upper() for t in all_trades})
    }
    by_model = {
        mv: _summarize_bucket([t for t in all_trades if str(t.get("model_version", "UNK")) == mv])
        for mv in sorted({str(t.get("model_version", "UNK")) for t in all_trades})
    }
    by_market = {
        mt: _summarize_bucket([t for t in all_trades if str(t.get("market_type", "UNK")) == mt])
        for mt in sorted({str(t.get("market_type", "UNK")) for t in all_trades})
    }
    by_tier = {
        tier: _summarize_bucket([t for t in all_trades if str(t.get("confidence_tier", "UNK")) == tier])
        for tier in ("A+ (Strong)", "A (Solid)", "B (Lean)", "CHECK INJURY")
        if any(t.get("confidence_tier") == tier for t in all_trades)
    }

    settled_chrono = [t for t in all_trades if t.get("status") in {"WON", "LOST"}]
    learning = _compute_self_learning_metrics(settled_chrono)
    learning_clean = _compute_self_learning_metrics([t for t in settled_chrono if t.get("confidence_tier") != "CHECK INJURY"])

    eq_curve: list[dict[str, Any]] = []
    cum_taker = 0.0
    cum_maker = 0.0
    cum_clean_taker = 0.0
    cum_clean_maker = 0.0
    cum_units = 0.0
    for idx, t in enumerate(settled_chrono, 1):
        tp = float(t.get("paper_pnl_usd", 0.0))
        mp = float(t.get("maker_paper_pnl_usd", tp))
        cum_taker += tp
        cum_maker += mp
        if t.get("confidence_tier") != "CHECK INJURY":
            cum_clean_taker += tp
            cum_clean_maker += mp
            u = float(t.get("unit_size", 0.0))
            eff_cost = float(t.get("effective_cost") or t.get("price_paid") or 0.5)
            cum_units += (u * ((1.0 / max(0.02, eff_cost)) - 1.0)) if t.get("status") == "WON" else (-u)
        eq_curve.append(
            {
                "n": idx,
                "date": str(t.get("event_date") or ""),
                "label": f"{t.get('sport')} {t.get('selection', '')[:22]}",
                "taker_cum": round(cum_taker, 2),
                "maker_cum": round(cum_maker, 2),
                "clean_taker_cum": round(cum_clean_taker, 2),
                "clean_maker_cum": round(cum_clean_maker, 2),
                "clean_units_cum": round(cum_units, 2),
            }
        )

    recommendations: list[dict[str, str]] = []
    lr_active = learning_clean if learning_clean.get("ready") else learning
    if lr_active["ready"]:
        opt_w = lr_active["optimal_blend_weight"]
        bsk = lr_active["brier_skill_vs_market"]
        sev = "good" if (bsk is not None and bsk >= 0) else "warn"
        recommendations.append(
            {
                "severity": sev,
                "title": f"Optimal Model Blend Weight = {opt_w:.2f} (N={lr_active['n_usable']} graded)",
                "detail": (
                    f"Model Brier {lr_active['model_brier']:.4f} vs Market Mid {lr_active['market_brier']:.4f} "
                    f"(Skill {bsk:+.4f})."
                ),
            }
        )
    if clean_summary["settled"] < 50:
        recommendations.append(
            {
                "severity": "info",
                "title": f"Sample Size Building ({clean_summary['settled']}/50 graded plays)",
                "detail": "Calibration metrics tighten automatically as more games finish each night.",
            }
        )
    for sp, stat in by_sport.items():
        if stat["settled"] >= 10 and stat["calibration_gap_pct"] is not None:
            if stat["calibration_gap_pct"] < -3.5:
                recommendations.append(
                    {
                        "severity": "warn",
                        "title": f"{sp} Overconfident ({stat['calibration_gap_pct']:+.1f}% Win vs Exp)",
                        "detail": f"Lower `market_blend_weight` by 0.05 in configs/models/{sp.lower()}*.json and run `model_lab --compare`.",
                    }
                )
            elif stat["calibration_gap_pct"] > 3.5:
                recommendations.append(
                    {
                        "severity": "good",
                        "title": f"{sp} Outperforming Expected Win Rate ({stat['calibration_gap_pct']:+.1f}%)",
                        "detail": f"Keep tracking CLV across 30+ more {sp} games before scaling up.",
                    }
                )
        if stat["clv_count"] >= 10 and stat["mean_clv_cents"] is not None and stat["mean_clv_cents"] < -0.5:
            recommendations.append(
                {
                    "severity": "warn",
                    "title": f"{sp} Negative Mean CLV ({stat['mean_clv_cents']:+.2f}c)",
                    "detail": f"Tighten `main_line_min_price`/`max_spread_cents` or test passive Maker bids on {sp}.",
                }
            )

    model_configs: list[dict[str, Any]] = []
    if configs_dir.exists():
        for cp in sorted(configs_dir.glob("*.json")):
            try:
                c = json.loads(cp.read_text(encoding="utf-8"))
                pt = c.get("paper_trading", {})
                model_configs.append(
                    {
                        "file": cp.name,
                        "model_version": c.get("model_version", cp.stem),
                        "sport": c.get("sport", ""),
                        "description": c.get("description", ""),
                        "n_features": len(c.get("features", [])),
                        "market_blend_weight": pt.get("market_blend_weight"),
                        "min_ev_pct": pt.get("min_fee_adj_ev_pct"),
                        "min_depth_usd": pt.get("min_book_depth_usd"),
                        "stake_check_injury": pt.get("stake_check_injury"),
                    }
                )
            except Exception:
                continue

    daemon_status: dict[str, Any] = {"running": False, "status": "NOT_STARTED_YET"}
    status_file = reports_dir / "daemon_status.json"
    if status_file.exists():
        try:
            daemon_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    bot_audit_tail: list[dict[str, Any]] = []
    audit_file = bot_state_dir / "bot_audit.jsonl"
    for row in _read_jsonl(audit_file)[-20:]:
        bot_audit_tail.append(
            {
                "timestamp_utc": row.get("timestamp_utc"),
                "event": row.get("event"),
                "slug": row.get("slug") or (row.get("order_payload") or {}).get("marketSlug"),
                "mode": row.get("mode"),
                "status": row.get("status"),
                "order_id": row.get("order_id"),
                "max_order_cost_usd": row.get("max_order_cost_usd"),
            }
        )
    bot_audit_tail.reverse()

    bot_spend: dict[str, Any] = {}
    spend_file = bot_state_dir / "spend_state.json"
    if spend_file.exists():
        try:
            bot_spend = json.loads(spend_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    account_snap: dict[str, Any] | None = (
        fetch_local_account_readonly(client=account_client) if include_account else None
    )
    sizing_balance = (
        float(account_snap["buying_power"])
        if (account_snap and account_snap.get("connected") and account_snap.get("buying_power") is not None)
        else 500.0
    )

    raw_pending = [t for t in all_trades if t.get("status") == "PENDING"]
    # Keep the most recent snapshot per (market_slug, side) so stale older model runs don't duplicate
    dedup_pending: dict[tuple[str, str], dict[str, Any]] = {}
    for t in raw_pending:
        k = (str(t.get("market_slug") or t.get("trade_id") or ""), str(t.get("side") or ""))
        prev = dedup_pending.get(k)
        if prev is None or str(t.get("snapshot_utc") or "") >= str(prev.get("snapshot_utc") or ""):
            dedup_pending[k] = t
    pending_plays = list(dedup_pending.values())
    pending_plays.sort(key=lambda x: (0 if x.get("confidence_tier") != "CHECK INJURY" else 1, -float(x.get("fee_adj_ev_pct", 0.0))))
    raw_ranked = rank_best_value_bets(
        pending_plays,
        balance_usd=sizing_balance,
        sizing_mode="units",
        unit_pct=2.0,
        min_ev_pct=0.5,
        include_quarantined=False,
        exclude_started=True,
        top_n=120,
    )
    # Keep at most 1 best line per (event_slug, market_type) on team games (no duplicate alt-totals/spreads)
    best_value_bets: list[dict[str, Any]] = []
    seen_game_mkt: set[tuple[str, str]] = set()
    for b in raw_ranked:
        sp = str(b.get("sport") or "").upper()
        if sp != "NFL_PROPS":
            gk = (str(b.get("event_slug") or b.get("matchup") or ""), str(b.get("market_type") or ""))
            if gk[0] and gk[1] and gk in seen_game_mkt:
                continue
            seen_game_mkt.add(gk)
        best_value_bets.append(b)
    for i, b in enumerate(best_value_bets, start=1):
        b["rank"] = i

    model_plays = rank_pure_model_plays(
        pending_plays,
        min_taker_ev_pct=1.0,
        max_pm_gap_pct=12.0,
        exclude_injury_flagged=True,
        exclude_started=True,
        dedupe_per_game_market=True,
        top_n=80,
    )
    enrich_model_plays_with_cached_pinnacle(model_plays)
    enrich_model_plays_with_cached_pinnacle(best_value_bets)
    pure_slugs = {str(x.get("market_slug") or "") for x in model_plays}
    for b in best_value_bets:
        b["is_pure_model_ev"] = str(b.get("market_slug") or "") in pure_slugs
    book_edge_data = load_latest_book_edge(reports_dir=reports_dir, exclude_started=True)
    book_edge_plays: list[dict[str, Any]] = list(book_edge_data.get("plays") or [])
    book_edge_meta: dict[str, Any] = {
        "generated_utc": book_edge_data.get("generated_utc"),
        "total_plays": len(book_edge_plays),
        "by_sport": book_edge_data.get("by_sport") or {},
    }

    if account_snap and account_snap.get("connected"):
        pos_by_slug = {p["market_slug"]: p for p in account_snap.get("positions", [])}
        open_order_slugs = {o["market_slug"] for o in account_snap.get("open_orders", []) if o.get("market_slug")}
        for coll in (best_value_bets, model_plays, book_edge_plays):
            for b in coll:
                slug = b.get("market_slug")
                b["held_position"] = pos_by_slug.get(slug)
                b["has_open_order"] = slug in open_order_slugs

    # Enrich all plays with Net API Taker EV (70% rebate thru Dec 31, 2026) & Smart Execution Advisor
    try:
        from betting_analyst.pm_us_paper import recommend_execution_style
        from betting_analyst.pm_us_ws_recorder import load_fresh_ws_books

        ws_live_books, _ = load_fresh_ws_books(max_age_seconds=300.0)
    except Exception:
        ws_live_books = {}
        recommend_execution_style = None

    if recommend_execution_style is not None:
        from betting_analyst.best_value import _hours_to_start

        for mode_kind, coll in (("combined", best_value_bets), ("model", model_plays), ("books", book_edge_plays)):
            for b in coll:
                slug = str(b.get("market_slug") or "")
                side_u = str(b.get("side") or "YES").upper()
                ask_px = float(b.get("price_paid") or 0.5)
                mkr_px = float(b.get("maker_bid_price") or ask_px)
                sp_c = float(b.get("spread_cents") or max(0.0, (ask_px - mkr_px) * 100.0))
                if mode_kind == "books":
                    fp = float(b.get("book_fair_prob") or b.get("combined_prob") or 0.5)
                else:
                    fp = float(b.get("raw_model_prob") or b.get("model_prob") or b.get("combined_prob") or 0.5)
                ws_bm = ws_live_books.get(slug) or {}
                obi_val = ws_bm.get("obi") if ws_bm.get("obi") is not None else b.get("book_obi")
                qa_ws = ws_bm.get("yes_top_bid_usd") if side_u == "YES" else ws_bm.get("no_top_bid_usd")
                qa_val = qa_ws if qa_ws is not None else b.get("queue_ahead_usd")
                top_ask_ws = ws_bm.get("yes_top_ask_usd") if side_u == "YES" else ws_bm.get("no_top_ask_usd")
                top_ask_val = top_ask_ws if top_ask_ws is not None else b.get("top_ask_usd")
                adv = recommend_execution_style(
                    fair_prob=fp,
                    ask_price=ask_px,
                    maker_price=mkr_px,
                    spread_cents=sp_c,
                    side=side_u,
                    obi=obi_val,
                    queue_ahead_usd=qa_val,
                    market_volume_usd=b.get("market_volume_usd"),
                    open_interest_usd=b.get("open_interest_usd"),
                    top3_book_depth_usd=b.get("top3_book_depth_usd"),
                    top_ask_usd=top_ask_val,
                    side_bid=b.get("side_bid"),
                    hours_to_start=_hours_to_start(b),
                )
                b.update(adv)

    quarantined_plays = [
        x
        for x in rank_best_value_bets(
            pending_plays,
            balance_usd=sizing_balance,
            sizing_mode="units",
            unit_pct=2.0,
            min_ev_pct=0.0,
            include_quarantined=True,
            exclude_started=True,
            top_n=120,
        )
        if x.get("signal") == "CHECK INJURY"
    ][:30]
    dedup_settled: dict[tuple[str, str], dict[str, Any]] = {}
    for t in settled_chrono:
        k = (str(t.get("market_slug") or t.get("trade_id") or ""), str(t.get("side") or ""))
        dedup_settled[k] = t
    recent_settled = list(reversed(list(dedup_settled.values())[-150:]))
    clean_settled_unique = [t for t in recent_settled if t.get("confidence_tier") != "CHECK INJURY"]
    by_sport_clean = {
        sp: _summarize_bucket([t for t in clean_trades if str(t.get("sport", "UNK")).upper() == sp])
        for sp in sorted({str(t.get("sport", "UNK")).upper() for t in clean_trades})
    }
    by_market_clean = {
        mt: _summarize_bucket([t for t in clean_trades if str(t.get("market_type", "UNK")).upper() == mt])
        for mt in sorted({str(t.get("market_type", "UNK")).upper() for t in clean_trades})
    }
    by_model_clean = {
        mv: _summarize_bucket([t for t in clean_trades if str(t.get("model_version", "UNK")) == mv])
        for mv in sorted({str(t.get("model_version", "UNK")) for t in clean_trades})
    }

    market_maker_data = load_latest_mm_payload(
        mm_dir=MM_DIR,
        account_positions=(account_snap or {}).get("positions") if (account_snap and account_snap.get("connected")) else None,
    )

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "account": account_snap,
        "trading_armed": is_live_trading_armed(include_account),
        "overall": overall,
        "clean_tiers": clean_summary,
        "quarantined": quarantine_summary,
        "learning": learning,
        "learning_clean": learning_clean,
        "by_sport": by_sport,
        "by_model": by_model,
        "by_market": by_market,
        "by_tier": by_tier,
        "by_sport_clean": by_sport_clean,
        "by_market_clean": by_market_clean,
        "by_model_clean": by_model_clean,
        "equity_curve": eq_curve,
        "recommendations": recommendations,
        "model_configs": model_configs,
        "daemon_status": daemon_status,
        "best_value_bets": best_value_bets,
        "model_plays": model_plays,
        "book_edge_plays": book_edge_plays,
        "book_edge_meta": book_edge_meta,
        "market_maker": market_maker_data,
        "quarantined_plays": quarantined_plays,
        "pending_plays": pending_plays[:60],
        "recent_settled": recent_settled,
        "graded_plays": clean_settled_unique,
        "bot_spend": bot_spend,
        "bot_audit_tail": bot_audit_tail,
    }


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Edge Model &bull; Polymarket US</title>
<style>
  :root {
    --bg:#090e1a; --surface:#111827; --card:#151f32; --hover:#1a2740;
    --border:#23314d; --border-soft:#1b263d;
    --txt:#f1f5f9; --muted:#94a3b8; --dim:#64748b;
    --green:#22c55e; --green-bg:rgba(34,197,94,0.12);
    --red:#ef4444; --amber:#f59e0b; --blue:#38bdf8; --accent:#2563eb;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif; background:var(--bg); color:var(--txt); line-height:1.45; font-size:14px; -webkit-font-smoothing:antialiased; }

  /* Slim 58px Sticky Top Bar */
  .topbar { position:sticky; top:0; z-index:40; background:rgba(9,14,26,0.92); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); }
  .topbar-in { max-width:1420px; margin:0 auto; padding:0 18px; height:58px; display:flex; align-items:center; justify-content:space-between; gap:14px; }
  .brand { display:flex; align-items:center; gap:10px; font-weight:800; font-size:15px; letter-spacing:-0.3px; white-space:nowrap; }
  .brand-dot { width:9px; height:9px; border-radius:50%; background:var(--green); box-shadow:0 0 10px rgba(34,197,94,0.75); }
  .nav-tabs { display:flex; gap:4px; align-items:center; }
  .ntab { cursor:pointer; background:transparent; border:1px solid transparent; color:var(--muted); padding:7px 14px; border-radius:9px; font-size:13px; font-weight:600; transition:all .12s; white-space:nowrap; }
  .ntab:hover { color:var(--txt); background:rgba(255,255,255,0.04); }
  .ntab.active { background:var(--card); border-color:var(--border); color:#fff; }
  .top-right { display:flex; align-items:center; gap:8px; }
  .bal-pill { cursor:pointer; display:inline-flex; align-items:center; gap:7px; background:var(--card); border:1px solid var(--border); color:var(--txt); padding:6px 12px; border-radius:999px; font-size:12.5px; font-weight:700; font-variant-numeric:tabular-nums; }
  .bal-pill:hover { border-color:var(--blue); }
  .pill { font-size:11.5px; padding:4px 9px; border-radius:999px; border:1px solid var(--border); color:var(--muted); background:var(--surface); white-space:nowrap; }
  .pill.live { border-color:rgba(34,197,94,0.45); color:#86efac; background:rgba(5,46,22,0.7); }
  .pill.warn { border-color:rgba(245,158,11,0.45); color:#fcd34d; background:rgba(69,26,3,0.7); }

  .wrap { max-width:1420px; margin:0 auto; padding:18px 18px 64px; display:grid; gap:16px; }
  .hidden { display:none !important; }
  .pos { color:var(--green); } .neg { color:var(--red); } .warn { color:var(--amber); } .blue { color:var(--blue); }

  /* 2-Column Trading Desk */
  .desk-grid { display:grid; grid-template-columns:minmax(0,1fr) 390px; gap:18px; align-items:start; }
  @media (max-width:1080px) { .desk-grid { grid-template-columns:1fr; } }
  .desk-left { display:grid; gap:12px; min-width:0; }

  /* Clean Filter Bar (Single Row) */
  .bar { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; }
  .sport-pills { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  .sp-btn { cursor:pointer; background:var(--surface); border:1px solid var(--border); color:var(--muted); padding:6px 12px; border-radius:999px; font-size:12.5px; font-weight:600; transition:all .12s; }
  .sp-btn:hover { color:var(--txt); border-color:var(--blue); }
  .sp-btn.active { background:var(--accent); border-color:var(--accent); color:#fff; }
  .ctrl-row { display:flex; gap:7px; align-items:center; flex-wrap:wrap; }
  input[type=text], input[type=number], select { background:var(--surface); border:1px solid var(--border); color:var(--txt); padding:6px 9px; border-radius:8px; font-size:12.5px; font-variant-numeric:tabular-nums; }
  input:focus, select:focus { outline:none; border-color:var(--blue); }
  .qbtn { cursor:pointer; background:var(--surface); border:1px solid var(--border); color:var(--muted); padding:5px 10px; border-radius:8px; font-size:12px; font-weight:600; }
  .qbtn:hover { color:var(--txt); border-color:var(--blue); }
  .qbtn.active { background:rgba(56,189,248,0.18); border-color:var(--blue); color:#e0f2fe; }

  /* Clean Ranked Picks Table (5 Clear Data Columns + Action) */
  .board-card { background:var(--surface); border:1px solid var(--border); border-radius:14px; overflow:hidden; }
  .pick-head { display:grid; grid-template-columns:minmax(0,1fr) 84px 76px 84px 84px 78px; gap:10px; padding:10px 16px; border-bottom:1px solid var(--border); font-size:11px; text-transform:uppercase; letter-spacing:0.6px; color:var(--dim); font-weight:700; }
  .pick-row { display:grid; grid-template-columns:minmax(0,1fr) 84px 76px 84px 84px 78px; gap:10px; padding:13px 16px; border-bottom:1px solid var(--border-soft); align-items:center; cursor:pointer; transition:background .12s; }
  .pick-row:last-child { border-bottom:none; }
  .pick-row:hover { background:var(--hover); }
  .pick-row.selected { background:rgba(37,99,235,0.14); box-shadow:inset 3px 0 0 var(--blue); }
  .pk-main { min-width:0; }
  .pk-title { font-size:15px; font-weight:700; color:#fff; display:flex; align-items:center; gap:7px; flex-wrap:wrap; }
  .pk-sub { font-size:12px; color:var(--muted); margin-top:2px; }
  .pk-intel { font-size:11.5px; color:#7dd3fc; margin-top:4px; }
  .pk-cell { text-align:right; font-variant-numeric:tabular-nums; }
  .pk-big { font-size:15px; font-weight:800; }
  .pk-tiny { font-size:11px; color:var(--muted); margin-top:1px; }
  @media (max-width:680px) {
    .pick-head { display:none; }
    .pick-row { grid-template-columns:1fr auto; gap:8px; }
    .pk-cell { text-align:left; }
  }
  .bet-btn { cursor:pointer; width:100%; background:var(--card); border:1px solid var(--border); color:#e2e8f0; padding:7px 10px; border-radius:8px; font-size:12px; font-weight:700; transition:all .12s; }
  .bet-btn:hover { border-color:var(--blue); color:#fff; }
  .bet-btn.added { background:var(--accent); border-color:var(--accent); color:#fff; }

  .badge { font-size:10.5px; padding:2px 7px; border-radius:6px; font-weight:700; display:inline-block; vertical-align:middle; }
  .b-gold { background:rgba(234,179,8,0.15); color:#facc15; border:1px solid rgba(234,179,8,0.4); }
  .b-sharp { background:rgba(16,185,129,0.15); color:#34d399; border:1px solid rgba(16,185,129,0.4); }
  .b-mod { background:rgba(99,102,241,0.15); color:#c4b5fd; border:1px solid rgba(99,102,241,0.4); }
  .b-inj { background:rgba(245,158,11,0.15); color:#fbbf24; border:1px solid rgba(245,158,11,0.4); }
  .b-ap { background:rgba(34,197,94,0.15); color:#4ade80; border:1px solid rgba(34,197,94,0.4); }
  .b-a { background:rgba(56,189,248,0.15); color:#38bdf8; border:1px solid rgba(56,189,248,0.35); }
  .b-spt { background:rgba(148,163,184,0.12); color:var(--muted); border:1px solid var(--border); }

  .show-more-bar { padding:11px 16px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; font-size:12.5px; color:var(--muted); background:rgba(255,255,255,0.02); border-top:1px solid var(--border-soft); }

  /* Sticky Right Bet Slip */
  .slip-panel { position:sticky; top:74px; background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:14px; display:grid; gap:11px; max-height:calc(100vh - 90px); overflow-y:auto; }
  @media (max-width:1080px) { .slip-panel { position:static; max-height:none; } }
  .slip-tabs { display:grid; grid-template-columns:repeat(4,1fr); gap:4px; background:var(--bg); padding:4px; border-radius:10px; border:1px solid var(--border-soft); }
  .slip-tab { cursor:pointer; background:transparent; border:none; color:var(--muted); padding:6px 4px; border-radius:7px; font-size:11.5px; font-weight:700; text-align:center; white-space:nowrap; }
  .slip-tab:hover { color:var(--txt); }
  .slip-tab.active { background:var(--accent); color:#fff; }
  .slip-item { background:var(--card); border:1px solid var(--border-soft); border-radius:10px; padding:9px 10px; display:grid; gap:6px; }
  .slip-item-top { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
  .slip-item-bot { display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:11.5px; color:var(--muted); }
  .slip-rm { background:none; border:none; color:var(--dim); cursor:pointer; font-size:16px; line-height:1; padding:0 2px; }
  .slip-rm:hover { color:#fca5a5; }
  .m-box { background:var(--card); border:1px solid var(--border-soft); border-radius:10px; padding:10px 11px; font-size:12px; }
  .m-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  .bar-row { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  .qbtns { display:flex; gap:5px; flex-wrap:wrap; }

  .btn-primary { background:var(--green); color:#052e16; border:none; border-radius:10px; padding:10px 14px; font-weight:800; font-size:13px; cursor:pointer; transition:filter .12s; }
  .btn-primary:hover { filter:brightness(1.07); }
  .btn-primary:disabled { opacity:0.4; cursor:not-allowed; }
  .btn-secondary { background:var(--card); color:var(--txt); border:1px solid var(--border); border-radius:9px; padding:8px 12px; font-weight:600; font-size:12px; cursor:pointer; }
  .btn-secondary:hover { border-color:var(--blue); }
  .btn-secondary:disabled { opacity:0.4; cursor:not-allowed; }
  .btn-live { background:#16a34a; color:#fff; border:none; border-radius:9px; padding:10px 16px; font-weight:800; font-size:13px; cursor:pointer; }
  .btn-live:hover { background:#15803d; }
  .btn-live:disabled { opacity:0.45; cursor:not-allowed; }
  .btn-dry { background:#b45309; color:#fff; border:none; border-radius:9px; padding:10px 16px; font-weight:800; font-size:13px; cursor:pointer; }
  .btn-danger { background:rgba(239,68,68,0.14); color:#fca5a5; border:1px solid rgba(239,68,68,0.35); border-radius:7px; padding:4px 9px; font-size:11px; font-weight:700; cursor:pointer; }

  /* Cards & Tables for Account / Record Tabs */
  .card { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:16px 18px; }
  .card h2 { margin:0 0 12px; font-size:14.5px; font-weight:700; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; }
  .kpi { background:var(--card); border:1px solid var(--border-soft); border-radius:12px; padding:12px 14px; }
  .kpi-l { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:0.6px; }
  .kpi-v { font-size:21px; font-weight:800; margin-top:4px; font-variant-numeric:tabular-nums; }
  .kpi-s { font-size:11.5px; color:var(--muted); margin-top:2px; }
  .two-col { display:grid; grid-template-columns:1.15fr 1fr; gap:16px; }
  @media (max-width:920px) { .two-col { grid-template-columns:1fr; } }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:8px 8px; border-bottom:1px solid var(--border-soft); }
  th { color:var(--dim); font-size:11px; text-transform:uppercase; font-weight:700; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .scroll { max-height:420px; overflow:auto; }
  svg.chart { width:100%; height:220px; background:var(--card); border-radius:10px; border:1px solid var(--border-soft); }
  .rec { padding:10px 12px; border-radius:9px; border-left:3px solid var(--blue); background:var(--card); margin-bottom:8px; }
  .rec.good { border-left-color:var(--green); } .rec.warn { border-left-color:var(--amber); }
  .rec-t { font-weight:700; font-size:13px; } .rec-d { font-size:12px; color:var(--muted); margin-top:2px; }

  /* Collapsible Under-the-Hood Drawer inside Record */
  details.hood { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:14px 18px; }
  details.hood summary { cursor:pointer; font-weight:700; font-size:13.5px; color:var(--muted); list-style:none; display:flex; justify-content:space-between; align-items:center; }
  details.hood[open] summary { color:var(--txt); margin-bottom:14px; }
  .steps4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:10px; margin-bottom:14px; }
  .step-box { background:var(--card); border:1px solid var(--border-soft); border-radius:10px; padding:11px 13px; font-size:12px; color:var(--muted); }
  .step-box b { color:var(--blue); display:block; margin-bottom:4px; }
  .calc-grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media (max-width:860px) { .calc-grid { grid-template-columns:1fr; } }
  .slider-row { display:grid; gap:4px; margin-bottom:11px; }
  .slider-row input[type=range] { width:100%; accent-color:var(--blue); }

  /* Modals */
  .modal-bg { position:fixed; inset:0; background:rgba(2,6,23,0.78); z-index:60; display:flex; align-items:center; justify-content:center; padding:16px; }
  .modal { background:var(--surface); border:1px solid var(--border); border-radius:16px; max-width:620px; width:100%; max-height:90vh; overflow-y:auto; padding:18px 20px; display:grid; gap:13px; }
  .modal-wide { max-width:900px; }
  .sub { font-size:12px; color:var(--muted); }
</style>
</head>
<body>

<!-- SLIM 58px TOP BAR -->
<header class="topbar">
  <div class="topbar-in">
    <div style="display:flex;align-items:center;gap:18px;min-width:0;">
      <div class="brand"><span class="brand-dot"></span>Edge Model</div>
      <nav class="nav-tabs">
        <button id="nt-picks" class="ntab active" onclick="showTab('picks')">Model Plays (<span id="bv-cnt">0</span>)</button>
        <button id="nt-claude" class="ntab" onclick="showTab('claude')">Claude model (<span id="cv-cnt">0</span>)</button>
        <button id="nt-books" class="ntab" onclick="showTab('books')">Pinnacle Edge (<span id="be-cnt">0</span>)</button>
        <button id="nt-mm" class="ntab" onclick="showTab('mm')">Market Maker (<span id="mm-cnt">0</span>)</button>
        <button id="nt-account" class="ntab hidden" onclick="showTab('account')">My Account (<span id="acct-pos-cnt">0</span>)</button>
        <button id="nt-record" class="ntab" onclick="showTab('record')">Record</button>
      </nav>
    </div>
    <div class="top-right">
      <button id="btn-refresh-scan" class="qbtn" onclick="triggerRefreshScan()" title="Run live read-only scan across all 4 sports + NFL props + sportsbooks">&#8635; Refresh</button>
      <span id="trade-mode-pill" class="pill hidden">DRY-RUN</span>
      <button id="hdr-bal-btn" class="bal-pill hidden" onclick="showTab('account')">
        <span style="color:var(--muted);font-weight:500;">Avail</span>
        <span id="hdr-bal-val" class="pos">$0.00</span>
      </button>
      <span id="updated-pill" class="pill">Live</span>
    </div>
  </div>
</header>

<div class="wrap">
  <!-- TAB 1 & 2: TRADING DESK (UNIFIED MODEL PLAYS OR PINNACLE EDGE BOOK SCANNER + SHARED BET SLIP) -->
  <section id="tab-picks">
    <div class="desk-grid">
      <!-- LEFT: CLEAN RANKED PLAYS -->
      <div class="desk-left">
        <div id="mode-banner" class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:8px 12px;font-size:12px;">
          <span id="mode-banner-txt"><b>Model Plays (Tracked in Record)</b> &mdash; Every play shown here is tracked &amp; graded in the Record tab. Total Edge = Our Win % &minus; Active Bid/Ask Price.</span>
          <button id="btn-scan-books" class="qbtn active hidden" onclick="triggerBookScan()" title="Fast live Pinnacle / Book Scanner sweep (zero model)">&#8635; Scan Pinnacle</button>
        </div>

        <div class="bar">
          <div id="sport-hub-tabs" class="sport-pills"></div>
          <div class="ctrl-row">
            <select id="bv-scope" onchange="renderBestValue()">
              <option value="ALL">All Tracked Plays</option>
              <option value="GOLD">&#9733; Gold Only (Model + Sharp)</option>
              <option value="PURE">Pure Model +EV Only</option>
            </select>
            <button id="btn-best-only" class="qbtn hidden" onclick="toggleBestOnly()">+ Include Other Books</button>
            <select id="bv-date" onchange="renderBestValue()">
              <option value="ALL">All Days</option>
            </select>
            <input id="bv-search" type="text" placeholder="Search team or player..." oninput="renderBestValue()" style="width:155px;"/>
            <select id="bv-sort" onchange="renderBestValue()">
              <option value="edge">Total Edge (Win% &minus; Price)</option>
              <option value="maker">Maker Edge ($0 Fee)</option>
              <option value="pinnacle">Pinnacle Edge</option>
              <option value="date">By Day (Soonest)</option>
            </select>
            <select id="bv-limit" onchange="setBoardLimit(this.value)">
              <option value="8">Show Top 8</option>
              <option value="20" selected>Show Top 20</option>
              <option value="50">Show Top 50</option>
              <option value="999">Show All</option>
            </select>
          </div>
        </div>

        <div class="board-card">
          <div class="pick-head">
            <div id="col-title-hdr">Model Plays (Tracked in Record) &bull; Click any play for exact math</div>
            <div style="text-align:right;" id="col-px-hdr">Maker ($0)</div>
            <div style="text-align:right;" id="col-fair-hdr">Our Win %</div>
            <div style="text-align:right;" id="col-edge-hdr">Total Edge</div>
            <div style="text-align:right;" id="col-pin-hdr">Pin Edge</div>
            <div style="text-align:center;">Action</div>
          </div>
          <div id="picks-list"></div>
          <div id="show-more-bar" class="show-more-bar hidden"></div>
        </div>

        <div class="bar" style="font-size:11.5px;color:var(--dim);">
          <span>Live Polymarket US BBO (<code>bestAsk</code> YES / <code>1 &minus; bestBid</code> NO). Official taker fee: <code>0.0695 &times; p &times; (1&minus;p)</code>; Maker bids: $0 fee. Informational analytics only.</span>
        </div>
      </div>

      <!-- RIGHT: STICKY INTERACTIVE BET SLIP -->
      <aside class="slip-panel">
        <div class="bar-row">
          <div>
            <div style="font-size:15px;font-weight:800;">Bet Slip</div>
            <div id="slip-bp-note" class="sub" style="font-size:11.5px;">Click + Bet on plays to build tickets</div>
          </div>
          <div class="qbtns">
            <button class="qbtn" onclick="quickPickTop(4)">Top 4</button>
            <button class="qbtn" onclick="clearSlip()">Clear (<span id="slip-cnt">0</span>)</button>
          </div>
        </div>

        <details id="mkt-lookup-box" style="background:var(--bg);border:1px solid var(--border);border-radius:9px;padding:7px 9px;">
          <summary style="cursor:pointer;font-size:11.5px;font-weight:700;color:var(--blue);list-style:none;">+ Find Any Polymarket Player / Market</summary>
          <div style="display:grid;gap:6px;margin-top:7px;">
            <div style="display:flex;gap:5px;">
              <input id="mkt-q" type="text" placeholder="e.g. Tuten, PPR, Chiefs..." style="flex:1;min-width:0;" onkeydown="if(event.key==='Enter') searchLiveMarkets()"/>
              <button class="qbtn active" onclick="searchLiveMarkets()">Go</button>
            </div>
            <div id="mkt-q-res" style="display:grid;gap:5px;max-height:175px;overflow-y:auto;font-size:11.5px;color:var(--muted);"></div>
          </div>
        </details>

        <div class="slip-tabs">
          <button id="st-straight" class="slip-tab active" onclick="switchSlipTab('straight')">Straight (<span id="st-straight-cnt">0</span>)</button>
          <button id="st-parlay" class="slip-tab" onclick="switchSlipTab('parlay')">Parlay</button>
          <button id="st-rr" class="slip-tab" onclick="switchSlipTab('rr')">Round Robin</button>
          <button id="st-ladder" class="slip-tab" onclick="switchSlipTab('ladder')">Ladder</button>
        </div>

        <!-- STRAIGHT -->
        <div id="slip-straight-body" style="display:grid;gap:9px;">
          <div class="m-box" style="display:grid;gap:7px;">
            <div class="bar-row" style="font-size:11.5px;">
              <label style="display:flex;align-items:center;gap:4px;color:var(--muted);">Budget $
                <input id="slate-budget" type="number" min="25" step="25" style="width:74px;" placeholder="Avail" oninput="renderBetSlip()"/>
              </label>
              <label style="display:flex;align-items:center;gap:4px;color:var(--muted);">Min/Bet $
                <input id="slate-min-bet" type="number" value="50" min="5" step="10" style="width:56px;" oninput="renderBestValue()"/>
              </label>
            </div>
            <div class="bar-row">
              <div class="qbtns">
                <button class="qbtn" onclick="setAllStakes(50)">$50</button>
                <button class="qbtn" onclick="setAllStakes(75)">$75</button>
                <button class="qbtn" onclick="setAllStakes(100)">$100</button>
              </div>
              <div class="qbtns">
                <button class="qbtn" onclick="autoSplitCustomStakes('ev')">EV Split</button>
                <button class="qbtn" onclick="autoSplitCustomStakes('equal')">Equal</button>
              </div>
            </div>
            <select id="slate-style" style="width:100%;" onchange="renderBestValue()">
              <option value="split">Split 50/50 (50% IOC + 50% $0 Maker)</option>
              <option value="maker" selected>Maker Limit (GTC &bull; $0 Fee)</option>
              <option value="ioc">Instant Fill (IOC &bull; 70% API Rebate)</option>
            </select>
          </div>
          <div id="straight-items" style="display:grid;gap:7px;"></div>
          <div id="straight-summary" class="m-box"></div>
          <button id="btn-preview-straight" class="btn-primary" style="width:100%;" onclick="previewStraightSlip()">Preview &amp; Place Bets &rarr;</button>
        </div>

        <!-- PARLAY -->
        <div id="slip-parlay-body" class="hidden" style="display:grid;gap:9px;">
          <div class="bar-row">
            <b style="font-size:12.5px;">Parlay / Combo Builder</b>
            <div class="qbtns">
              <button class="qbtn" onclick="quickPickTop(2)">Top 2</button>
              <button class="qbtn" onclick="quickPickTop(3)">Top 3</button>
              <button class="qbtn" onclick="quickPickTop(4)">Top 4</button>
            </div>
          </div>
          <div id="parlay-legs-list" style="display:grid;gap:5px;"></div>
          <div class="bar-row" style="font-size:12px;">
            <label style="display:flex;align-items:center;gap:6px;color:var(--muted);">Stake $
              <input id="parlay-stake" type="number" value="50" min="1" step="10" style="width:84px;" oninput="renderBetSlip()"/>
            </label>
            <span id="parlay-leg-badge" class="badge b-a">0 Legs</span>
          </div>
          <div id="parlay-metrics" class="m-grid"></div>
          <div id="parlay-corr-warn" class="m-box hidden" style="border-color:rgba(245,158,11,0.45);color:#fcd34d;font-size:11.5px;"></div>
          <button id="btn-parlay-rfq" class="btn-primary" style="width:100%;" onclick="requestParlayQuote()">Get Live Polymarket Combo Quote &rarr;</button>
          <button id="btn-parlay-straight" class="btn-secondary" style="width:100%;" onclick="previewParlayAsStraight()">Or Place Legs as $0-Fee Straight Makers &rarr;</button>
        </div>

        <!-- ROUND ROBIN -->
        <div id="slip-rr-body" class="hidden" style="display:grid;gap:9px;">
          <div class="bar-row">
            <b style="font-size:12.5px;">Round Robin</b>
            <div class="qbtns">
              <button class="qbtn" onclick="quickPickTop(3)">Top 3</button>
              <button class="qbtn" onclick="quickPickTop(4)">Top 4</button>
              <button class="qbtn" onclick="quickPickTop(5)">Top 5</button>
            </div>
          </div>
          <div class="bar-row" style="font-size:12px;">
            <div class="qbtns">
              <button id="rr-m-2" class="qbtn active" onclick="setRRMode('2')">By 2s</button>
              <button id="rr-m-3" class="qbtn" onclick="setRRMode('3')">By 3s</button>
              <button id="rr-m-23" class="qbtn" onclick="setRRMode('23')">2s &amp; 3s</button>
            </div>
            <label style="display:flex;align-items:center;gap:4px;color:var(--muted);">$/Combo
              <input id="rr-stake" type="number" value="25" min="1" step="5" style="width:66px;" oninput="renderBetSlip()"/>
            </label>
          </div>
          <div id="rr-summary" class="m-grid"></div>
          <div id="rr-scenarios" class="m-box" style="font-size:11.5px;"></div>
          <div id="rr-combos-list" class="m-box" style="max-height:160px;overflow-y:auto;font-size:11.5px;"></div>
          <button id="btn-rr-rfq" class="btn-primary" style="width:100%;" onclick="requestRoundRobinQuotes()">Get Live Quotes for Combos &rarr;</button>
          <button id="btn-rr-straight" class="btn-secondary" style="width:100%;" onclick="previewRRAsStraight()">Or Place Legs as $0-Fee Straight Makers &rarr;</button>
        </div>

        <!-- LADDER -->
        <div id="slip-ladder-body" class="hidden" style="display:grid;gap:9px;">
          <div class="bar-row">
            <b style="font-size:12.5px;">Ladder Tool</b>
            <div class="qbtns">
              <button id="lad-m-price" class="qbtn active" onclick="setLadderMode('price')">Price Entry</button>
              <button id="lad-m-prop" class="qbtn" onclick="setLadderMode('prop')">NFL Prop Alt-Lines</button>
            </div>
          </div>
          <div id="ladder-price-pane" style="display:grid;gap:8px;">
            <select id="lad-play" style="width:100%;" onchange="renderLadderTool()"></select>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;font-size:11.5px;">
              <label style="display:grid;gap:3px;color:var(--muted);">Budget ($)
                <input id="lad-budget" type="number" value="150" min="10" step="25" oninput="renderLadderTool()"/>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Rungs
                <select id="lad-rungs" onchange="renderLadderTool()">
                  <option value="2">2 Rungs</option>
                  <option value="3">3 Rungs</option>
                  <option value="4" selected>4 Rungs</option>
                  <option value="5">5 Rungs</option>
                  <option value="6">6 Rungs</option>
                </select>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Step
                <select id="lad-step" onchange="renderLadderTool()">
                  <option value="1" selected>1c step</option>
                  <option value="2">2c step</option>
                  <option value="3">3c step</option>
                </select>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Weight
                <select id="lad-curve" onchange="renderLadderTool()">
                  <option value="front" selected>Front-Loaded</option>
                  <option value="equal">Equal</option>
                  <option value="back">Dip-Weighted</option>
                </select>
              </label>
            </div>
            <div id="lad-price-preview" class="m-box" style="font-size:11.5px;"></div>
            <button id="btn-lad-price" class="btn-primary" style="width:100%;" onclick="previewPriceLadder()">Preview &amp; Place Maker Rungs &rarr;</button>
          </div>
          <div id="ladder-prop-pane" class="hidden" style="display:grid;gap:8px;">
            <select id="lad-prop-group" style="width:100%;" onchange="renderPropLadderPane()"></select>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;font-size:11.5px;">
              <label style="display:grid;gap:3px;color:var(--muted);">Budget ($)
                <input id="lad-prop-budget" type="number" value="150" min="10" step="25" oninput="renderPropLadderPane()"/>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Curve
                <select id="lad-prop-curve" onchange="renderPropLadderPane()">
                  <option value="front" selected>Safe-Heavy</option>
                  <option value="equal">Equal</option>
                  <option value="back">Longshot-Heavy</option>
                </select>
              </label>
            </div>
            <div id="lad-prop-preview" class="m-box" style="font-size:11.5px;"></div>
            <button id="btn-lad-prop" class="btn-primary" style="width:100%;" onclick="previewPropLadder()">Preview &amp; Place Prop Ladder &rarr;</button>
          </div>
        </div>
      </aside>
    </div>
  </section>

  <!-- TAB MM: QUANT MARKET MAKER V2 (CORRELATED FACTOR RISK + 2-LEVEL LADDER + FUTURES COHERENCE + HOSTILE STRESS) -->
  <section id="tab-mm" class="hidden" style="display:grid;gap:14px;">
    <div class="bar" style="background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:10px 14px;font-size:12px;">
      <span>
        <b>Quant Market Maker v2 ($0 Maker Fee &bull; Post-Only GTC)</b> &mdash;
        <span class="pos">2-Sided Spread</span> + <span class="blue">Directional Maker</span> with correlated factor skew (<code>r = p &minus; &lambda;<sub>I</sub>I &minus; &lambda;<sub>C</sub>C</code>), 2-level liquidity ladders, cross-book dispersion &amp; Sum-to-1 futures coherence.
        <span id="mm-meta-txt" style="color:var(--muted);margin-left:6px;"></span>
      </span>
      <button id="btn-scan-mm" class="qbtn active" onclick="triggerMmScan()" title="Run read-only multi-universe Market-Maker scan & shadow simulator tick">&#8635; Scan Maker Books</button>
    </div>

    <div id="mm-shadow-kpis" class="kpi-grid"></div>
    <div id="mm-factor-bar" class="card hidden" style="padding:10px 14px;"></div>

    <div class="bar">
      <div class="sport-pills" id="mm-univ-tabs">
        <button class="sp-btn active" onclick="setMmUniverse('ALL', this)">All Universes</button>
        <button class="sp-btn" onclick="setMmUniverse('GAMES_ALTS', this)">Games &amp; Alts</button>
        <button class="sp-btn" onclick="setMmUniverse('NFL_PROPS', this)">NFL Props</button>
        <button class="sp-btn" onclick="setMmUniverse('FUTURES_AWARDS', this)">Futures &amp; Awards</button>
      </div>
      <div class="ctrl-row">
        <select id="mm-mode" onchange="renderMarketMaker()">
          <option value="ALL">All Strategies</option>
          <option value="TWO_SIDED_SPREAD">2-Sided Spread Capture</option>
          <option value="DIRECTIONAL_MAKER">Directional +EV Maker</option>
        </select>
        <select id="mm-tox" onchange="renderMarketMaker()">
          <option value="50" selected>Safe Only (Tox &lt; 50)</option>
          <option value="69">Include Caution (&lt; 70)</option>
        </select>
        <select id="mm-ladder-mode" onchange="renderMarketMaker()" title="1-Level quotes full leg at touch; 2-Level splits 25% L1 (touch) + 75% L2 (1–2 ticks deeper)">
          <option value="2level" selected>2-Level Ladder (25/75%)</option>
          <option value="1level">1-Level Touch Only</option>
        </select>
        <label style="display:flex;align-items:center;gap:4px;font-size:12px;color:var(--muted);">Stake/Leg $
          <input id="mm-leg-usd" type="number" value="50" min="10" step="10" style="width:68px;" oninput="renderMarketMaker()"/>
        </label>
        <input id="mm-search" type="text" placeholder="Search team, player, award..." oninput="renderMarketMaker()" style="width:160px;"/>
      </div>
    </div>

    <div class="card" style="padding:0;overflow:hidden;">
      <div class="scroll" style="max-height:560px;">
        <table id="mm-quotes-tbl"></table>
      </div>
    </div>

    <details class="hood">
      <summary><span>Shadow MM Multi-Horizon Markouts, Hostile Stress Test &amp; Fill Log</span><span id="mm-shadow-badge" class="pill">0 fills</span></summary>
      <div id="mm-horizons-bar" style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;font-size:12px;"></div>
      <div class="sub" style="margin-bottom:10px;">
        Conservative fill model with queue hysteresis (never churns resting quotes for &lt;0.5c moves). Rewards eligibility is tagged separately and excluded from raw quoting PnL &amp; the Hostile Go/No-Go Stress Test ($0 rewards, 2x adverse markout, &minus;0.5c queue haircut).
      </div>
      <div class="scroll" style="max-height:340px;">
        <table id="mm-shadow-tbl"></table>
      </div>
    </details>
  </section>

  <!-- CLAUDE V1: READ-ONLY MODEL BOARD (no order controls) -->
  <section id="tab-claude" class="hidden" style="display:grid;gap:14px;">
    <div id="cv-note" class="card" style="padding:12px 16px;font-size:13px;"></div>
    <div id="cv-test" class="kpi-grid"></div>
    <div class="bar">
      <div class="sport-pills" id="cv-sports"></div>
      <div class="ctrl-row">
        <select id="cv-show" onchange="renderClaude()" aria-label="Which picks to show">
          <option value="ALL" selected>All markets</option>
          <option value="VALUE">Price beats fair only</option>
          <option value="LEAN">Leans only</option>
          <option value="MODEL_ONLY">Model disagrees only</option>
        </select>
      </div>
    </div>
    <div class="board-card"><div class="scroll" style="max-height:none;"><table id="cv-tbl"></table></div></div>
    <div id="cv-foot" class="sub"></div>
  </section>

  <!-- TAB 2: MY ACCOUNT (REAL POSITIONS, OPEN ORDERS & RECENT FILLS) -->
  <section id="tab-account" class="hidden" style="display:grid;gap:14px;">
    <div id="acct-kpis" class="kpi-grid"></div>
    <div class="two-col">
      <div class="card">
        <h2>Open Positions <span id="acct-pill" class="pill live"></span></h2>
        <div class="scroll"><table id="acct-pos-tbl"></table></div>
      </div>
      <div class="card">
        <h2>Open Resting Orders</h2>
        <div class="scroll"><table id="acct-ord-tbl"></table></div>
      </div>
    </div>
    <div class="card">
      <h2>Recent Executed Bets <span class="sub">Real Polymarket US fills (last 30d)</span></h2>
      <div class="scroll" style="max-height:320px;"><table id="acct-trades-tbl"></table></div>
    </div>
  </section>

  <!-- TAB 3: MODEL RECORD (CLEAN GRADED PLAYS ONLY) -->
  <section id="tab-record" class="hidden" style="display:grid;gap:14px;">
    <div class="kpi-grid" id="kpis"></div>

    <!-- Exact 1-to-1 Pending Queue Matching Tab 1 (Model Plays) -->
    <div class="card">
      <h2><span>Grading Next (<span id="pend-grade-cnt">0</span> Tracked Plays)</span> <span class="sub">Exact same list as Model Plays tab &mdash; grades automatically after final scores</span></h2>
      <div class="scroll" style="max-height:260px;"><table id="pending-grade-tbl"></table></div>
    </div>

    <!-- Front-and-center Graded Plays (Date + Sport filters only) -->
    <div class="card">
      <h2>Graded Plays
        <span class="ctrl-row">
          <select id="gr-date" onchange="renderGradedHistory()"><option value="LATEST">Latest Day</option><option value="ALL">All Dates</option></select>
          <select id="gr-sport" onchange="renderGradedHistory()"><option value="ALL">All Sports</option><option value="NBA">NBA</option><option value="NHL">NHL</option><option value="NFL">NFL</option><option value="NFL_PROPS">NFL Props</option><option value="NCAAB">NCAAB</option></select>
        </span>
      </h2>
      <div id="gr-summary" style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:10px;font-size:12px;"></div>
      <div class="scroll" style="max-height:380px;"><table id="graded-hist-tbl"></table></div>
    </div>

    <div class="two-col">
      <div class="card">
        <h2>Model Return Curve <span style="font-size:11px;font-weight:500;"><span class="pos">&#9632; Maker ($0 fee)</span> &nbsp; <span class="blue">&#9632; Instant Fill</span></span></h2>
        <svg id="eq-chart" class="chart" viewBox="0 0 700 220"></svg>
      </div>
      <div class="card">
        <h2>Model Health <span id="daemon-pill" class="pill"></span></h2>
        <div id="recs"></div>
      </div>
    </div>
    <div class="card">
      <h2>Breakdown
        <span class="qbtns">
          <button class="qbtn active" onclick="switchBreak('by_sport_clean', this)">By Sport</button>
          <button class="qbtn" onclick="switchBreak('by_market_clean', this)">By Market</button>
          <button class="qbtn" onclick="switchBreak('by_model_clean', this)">By Model</button>
        </span>
      </h2>
      <div class="scroll"><table id="break-tbl"></table></div>
    </div>

    <!-- Compact How Edge Works & Calculator Drawer -->
    <details class="hood">
      <summary>How Edge Is Calculated &amp; Active Models <span style="font-size:11.5px;color:var(--blue);">Expand &darr;</span></summary>
      <div style="display:grid;gap:14px;">
        <div class="steps4">
          <div class="step-box"><b>1. Model Plays (Pure Model)</b>Uses ONLY our calibrated prediction model win % vs. Polymarket US Ask + official taker fee <code>0.0695 &times; p &times; (1&minus;p)</code> (or Maker bid at $0 fee). Zero sportsbook blend.</div>
          <div class="step-box"><b>2. Book Scanner (Zero Model)</b>Compares power-devigged Pinnacle &amp; sharp sportsbook odds directly against Polymarket US live top-of-book (<code>bestAsk</code> YES / <code>1 &minus; bestBid</code> NO) + taker fee.</div>
          <div class="step-box"><b>3. Official Fee Math</b>Resting Maker bids pay $0 fee. Instant IOC orders pay <code>0.0695 &times; p &times; (1&minus;p)</code>. Every order requires your live Preview &amp; Confirm click.</div>
        </div>

        <div class="calc-grid">
          <div class="m-box">
            <div style="font-weight:700;margin-bottom:8px;">Interactive Edge Calculator</div>
            <div class="slider-row"><div class="bar-row"><span>Model Win %</span><b id="c-mod-v">55.0%</b></div><input id="c-mod" type="range" min="10" max="90" step="0.5" value="55.0" oninput="runCalc()"/></div>
            <div class="slider-row"><div class="bar-row"><span>Sportsbook Fair %</span><b id="c-shp-v">50.5%</b></div><input id="c-shp" type="range" min="10" max="90" step="0.5" value="50.5" oninput="runCalc()"/></div>
            <div class="slider-row"><div class="bar-row"><span>Polymarket Ask</span><b id="c-ask-v">45.0c</b></div><input id="c-ask" type="range" min="10" max="90" step="0.5" value="45.0" oninput="runCalc()"/></div>
            <div id="c-res" style="margin-top:8px;font-size:12px;color:var(--muted);"></div>
          </div>
          <div class="m-box">
            <div style="font-weight:700;margin-bottom:8px;">Live Sizing Simulator &amp; Active Models</div>
            <div class="bar-row" style="margin-bottom:8px;font-size:12px;">
              <label style="color:var(--muted);">Bankroll $ <input id="inp-bal" type="number" value="500" step="50" style="width:84px;" oninput="renderBestValue()"/></label>
              <label style="color:var(--muted);">1.0u = % <input id="inp-upct" type="number" value="2.0" step="0.5" style="width:62px;" oninput="renderBestValue()"/></label>
            </div>
            <div class="scroll" style="max-height:175px;"><table id="cfg-tbl"></table></div>
          </div>
        </div>
      </div>
    </details>
  </section>
</div>

<!-- Pick Detail ("Under the Hood") Modal -->
<div id="modal-bg" class="modal-bg hidden" onclick="if(event.target===this) closeModal()">
  <div class="modal">
    <div class="bar-row">
      <div><div id="m-badges" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:5px;"></div><div id="m-title" style="font-size:16.5px;font-weight:800;"></div><div id="m-sub" class="sub"></div></div>
      <button class="qbtn" onclick="closeModal()">Close</button>
    </div>
    <div id="m-body" style="display:grid;gap:10px;"></div>
  </div>
</div>

<!-- Order / Combo Confirmation Modal -->
<div id="order-modal-bg" class="modal-bg hidden" onclick="if(event.target===this) closeOrderModal()">
  <div class="modal modal-wide">
    <div class="bar-row">
      <div>
        <div id="om-title" style="font-size:17px;font-weight:800;">Order Preview &amp; Confirmation</div>
        <div id="om-sub" class="sub">Live Polymarket US preview (no order placed yet)</div>
      </div>
      <button class="qbtn" onclick="closeOrderModal()">Close</button>
    </div>
    <div id="om-body" style="display:grid;gap:12px;"></div>
  </div>
</div>

<script>
let DATA = null;
let CUR_TAB = 'picks';
let CUR_DESK_MODE = 'model'; // 'model' (pure prediction model) | 'books' (raw sportsbook vs Polymarket)
let CUR_BREAK = 'by_sport_clean';
let CUR_BV_SPORT = 'ALL';
let BEST_ONLY = false;
let CUR_SLIP_TAB = 'straight';
let BOARD_LIMIT = 20;
let RR_MODE = '2';
let LADDER_MODE = 'price';
let SELECTED_SLUGS = new Set();
let CUSTOM_STAKES = {};
let CUSTOM_PLAYS = {};
let LAST_SEARCH_RESULTS = [];
let LAST_VISIBLE = [];
let PROP_LADDER_GROUPS = [];
let ACCT_BAL_SYNCED = false;
let CUR_PREVIEW = null;
let CUR_COMBO_QUOTE = null;
let REFRESH_POLL_TIMER = null;
let BOOK_SCAN_POLL_TIMER = null;
let MM_SCAN_POLL_TIMER = null;
let CUR_MM_UNIV = 'ALL';
let LAST_MM_QUOTES = [];

const cleanSelection = s => String(s || '').replace(/\\s*\\((YES|NO)\\)\\s*$/i, '').replace(/\\bANYTIME_TD\\s*<1\\b/i, 'No Anytime TD').replace(/\\bANYTIME_TD\\s*>=1\\b/i, 'Anytime TD');
const escHtml = s => String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
const fmt$ = v => (v == null ? 'n/a' : (v >= 0 ? '+$' : '-$') + Math.abs(v).toFixed(2));
const fmtPct = v => (v == null ? 'n/a' : (v >= 0 ? '+' : '') + Number(v).toFixed(1) + '%');
const cls = v => (v == null ? '' : (v > 0 ? 'pos' : (v < 0 ? 'neg' : '')));
const probToAmerican = p => (!p || p <= 0 || p >= 1) ? 'n/a' : (p >= 0.5 ? '-' + Math.round((p / (1 - p)) * 100) : '+' + Math.round(((1 - p) / p) * 100));

function humanizeSlug(slug) {
  const s = String(slug || '');
  if (s.startsWith('crossd-')) return 'Polymarket Parlay Combo';
  if (s.includes('nfl-champ-')) return 'NFL Super Bowl Winner (' + s.split('-').pop().toUpperCase() + ')';
  if (s.includes('nfl-nfcchamp-')) return 'NFC Champion (' + s.split('-').pop().toUpperCase() + ')';
  if (s.includes('nfl-coty-')) return 'NFL Coach of the Year (' + s.split('-').pop().toUpperCase() + ')';
  if (s.includes('nfl-droy-')) return 'NFL Defensive Rookie of Year';
  if (s.includes('4000passyds')) return 'Season 4,000+ Passing Yards';
  if (s.includes('nfl-passyds-ou')) return 'Season Passing Yards O/U';
  if (s.includes('champq-')) return 'NFC Playoff / Champ Qualifier';
  const m = s.match(/^(aec|asc|tsc)-([a-z]+)-([a-z]+)-([a-z]+)-(\\d{4}-\\d{2}-\\d{2})(?:-(.*))?$/i);
  if (m) {
    const [, kind, sp, a, h, dt, tail] = m;
    const tag = kind === 'aec' ? 'ML' : (kind === 'asc' ? 'Spread' : 'Total');
    return `${sp.toUpperCase()} ${a.toUpperCase()} @ ${h.toUpperCase()} ${tag}${tail ? ' (' + tail.replace(/pt/g,'.') + ')' : ''}`;
  }
  return s;
}

const sigPill = p => {
  if (p.source === 'book_edge') {
    if (p.has_pinnacle && Number(p.fee_adj_ev_pct || 0) > 0) return '<span class="badge b-gold">&#9733; Pin +EV</span>';
    if (p.has_pinnacle) return '<span class="badge b-sharp">Pin Mkr</span>';
    if (p.signal_rank >= 2) return '<span class="badge b-sharp">Sharp +EV</span>';
    return '<span class="badge b-mod">Book +EV</span>';
  }
  if (p.signal_rank === 3) return '<span class="badge b-gold">&#9733; Strong</span>';
  if (p.signal_rank === 2) return '<span class="badge b-sharp">Model +EV</span>';
  return '<span class="badge b-mod">Maker +EV</span>';
};

function showTab(t) {
  CUR_TAB = t;
  const isDesk = (t === 'picks' || t === 'books');
  if (isDesk) {
    CUR_DESK_MODE = (t === 'books') ? 'books' : 'model';
    BEST_ONLY = false;
    document.getElementById('btn-best-only')?.classList.remove('active');
  }
  document.getElementById('tab-picks')?.classList.toggle('hidden', !isDesk);
  document.getElementById('tab-mm')?.classList.toggle('hidden', t !== 'mm');
  document.getElementById('tab-claude')?.classList.toggle('hidden', t !== 'claude');
  document.getElementById('tab-account')?.classList.toggle('hidden', t !== 'account');
  document.getElementById('tab-record')?.classList.toggle('hidden', t !== 'record');
  ['picks','claude','books','mm','account','record'].forEach(k => {
    document.getElementById('nt-' + k)?.classList.toggle('active', k === t);
  });
  if (isDesk) renderBestValue();
  if (t === 'mm') renderMarketMaker();
  if (t === 'claude') renderClaude();
}

// Claude v1 board: its own read-only file, its own endpoint, no order controls.
let CLAUDE = null;
let CUR_CV_SPORT = 'ALL';
const CV_LABEL = {
  VALUE: ['b-ap', 'Price beats fair', 'Polymarket is cheaper than the fair price, after the fee'],
  LEAN: ['b-a', 'Lean, unproven', 'Clears the cost only with the model moving the fair price. Promising in testing, not proven'],
  CHECK_NEWS: ['b-inj', 'Check news', 'Model and Pinnacle are more than 12 points apart, so something is probably missing from the model'],
  MODEL_ONLY: ['b-mod', 'Model only', 'Only the model likes this. In testing, these gaps were mostly the model being wrong'],
  NO_PINNACLE: ['b-spt', 'No Pinnacle price', 'Pinnacle has no price on this line, so there is no fair price'],
  NO_EDGE: ['b-spt', 'No edge', 'Costs as much as it is worth, or more'],
};
const cvPct = v => v == null ? '–' : (100 * v).toFixed(1) + '%';
const cvEdge = v => v == null ? '–' : (v >= 0 ? '+' : '−') + Math.abs(100 * v).toFixed(1) + '¢';

async function loadClaude() {
  if (window.__STATIC_OVERVIEW__) { document.getElementById('nt-claude')?.classList.add('hidden'); return; }
  try {
    const r = await fetch('/api/claude-v1');
    CLAUDE = r.ok ? await r.json() : null;
  } catch (e) { CLAUDE = null; }
  renderClaude();
}

function setCvSport(s) { CUR_CV_SPORT = s; renderClaude(); }

function renderClaude() {
  const now = Date.now();
  const games = Object.values((CLAUDE && CLAUDE.sports) || {}).flatMap(s => s.games || []).filter(g => Date.parse(g.start_utc) > now);
  const rows = games.flatMap(g => g.markets.map(m => ({ g, m })));
  document.getElementById('cv-cnt').textContent = rows.filter(r => r.m.verdict === 'VALUE').length;
  if (CUR_TAB !== 'claude') return;
  const note = document.getElementById('cv-note');
  if (!CLAUDE || !CLAUDE.sports) {
    note.innerHTML = 'The board has not been built yet. It refreshes about every 15 minutes.';
    return;
  }
  const age = Math.round((now - Date.parse(CLAUDE.generated_utc)) / 60000);
  note.innerHTML = `<b>Fair price = Pinnacle, adjusted by the Claude model on moneylines only, by the weight it earned in testing.</b> On its own, the model does not beat the closing line in any sport tested, so a model-only gap is not an edge. Read-only: this tab cannot place orders.
    <span class="${age > 40 ? 'warn' : 'sub'}">Updated ${age} min ago${age > 40 ? ': prices are stale' : ''}.</span>`;
  const names = { NFL: 'NFL', NBA: 'NBA', NHL: 'NHL', NCAAB: 'College' };
  document.getElementById('cv-test').innerHTML = Object.entries(CLAUDE.market_test || {}).map(([s, t]) => {
    const rec = ((CLAUDE.record || {})[s] || {}).moneyline;
    return `<div class="kpi"><div class="kpi-l">${names[s] || s} vs closing line</div><div class="kpi-v">${(100 * t.weight).toFixed(0)}% <span style="font-size:12px;font-weight:600;color:var(--muted);">model weight</span></div>
      <div class="kpi-s">${escHtml((((CLAUDE.sports || {})[s] || {}).version || t.version || 'claude_v1').replace('_', ' '))}${(((CLAUDE.sports || {})[s] || {}).version || t.version) !== t.version ? ' <span class="warn">(fallback: past lines missing)</span>' : t.version === 'claude_v2' ? ', learns from past closing lines' : ''}</div>
      <div class="kpi-s">Log loss ${t.model.toFixed(3)} vs ${t.close.toFixed(3)} for the line, ${Number(t.n).toLocaleString()} past games</div>
      <div class="kpi-s">${rec ? `Live: ${rec.claude_v1.toFixed(3)} vs Pinnacle ${rec.pinnacle.toFixed(3)} on ${rec.n} games` : 'Live: no finished games yet'}</div></div>`;
  }).join('');
  const inSport = r => CUR_CV_SPORT === 'ALL' || r.g.sport === CUR_CV_SPORT;
  document.getElementById('cv-sports').innerHTML = ['ALL', 'NFL', 'NBA', 'NHL', 'NCAAB'].map(s =>
    `<button class="sp-btn ${s === CUR_CV_SPORT ? 'active' : ''}" onclick="setCvSport('${s}')">${s === 'ALL' ? 'All' : names[s]} <span style="opacity:.7;">(${games.filter(g => s === 'ALL' || g.sport === s).length})</span></button>`).join('');
  const show = document.getElementById('cv-show').value;
  const best = v => v == null ? -9 : v;
  const list = rows.filter(r => inSport(r) && (show === 'ALL' || r.m.verdict === show)).sort((a, b) => best(b.m.fair_edge) - best(a.m.fair_edge));
  document.getElementById('cv-tbl').innerHTML = `<tr><th>Pick</th><th class="num">Model</th><th class="num">Pinnacle</th><th class="num">Fair</th><th class="num">Polymarket ask</th><th class="num">Edge after fee</th><th class="num">Model-only gap</th><th></th></tr>` +
    (list.map(({ g, m }) => {
      const [c, label, why] = CV_LABEL[m.verdict] || CV_LABEL.NO_EDGE;
      const when = new Date(g.start_utc).toLocaleString('en-US', { weekday: 'short', hour: 'numeric', minute: '2-digit', timeZone: 'America/New_York' });
      const lean = g.margin >= 0 ? `${g.home} by ${g.margin.toFixed(1)}` : `${g.away} by ${(-g.margin).toFixed(1)}`;
      const kp = g.kenpom_margin == null ? '' : ` · KenPom ${g.kenpom_margin >= 0 ? g.home : g.away} by ${Math.abs(g.kenpom_margin).toFixed(1)}`;
      return `<tr><td><b>${escHtml(m.pick)}</b>${m.type === 'ML' ? ' to win' : ''}<div class="sub">${escHtml(g.away)} at ${escHtml(g.home)}${g.neutral ? ' (neutral)' : ''} · ${when} ET</div><div class="sub">Model: ${escHtml(lean)}, total ${g.total.toFixed(1)}${escHtml(kp)}</div></td>
        <td class="num">${cvPct(m.model)}</td><td class="num">${cvPct(m.pinnacle)}</td><td class="num"><b>${cvPct(m.fair)}</b></td><td class="num">${(100 * m.ask).toFixed(1)}¢</td>
        <td class="num ${cls(m.fair_edge)}"><b>${cvEdge(m.fair_edge)}</b></td><td class="num" style="color:var(--muted);">${cvEdge(m.edge)}</td><td><span class="badge ${c}" title="${why}">${label}</span></td></tr>`;
    }).join('') || `<tr><td colspan="8" class="sub" style="padding:18px;">No picks match. When this is empty, Polymarket is not cheaper than fair on any main line right now.</td></tr>`);
  const quotes = Object.entries(CLAUDE.sports).map(([s, v]) => `${names[s]} ${String(v.quotes_utc || '').slice(11, 16)}`).join(', ');
  const kpd = (CLAUDE.sports.NCAAB || {}).kenpom_date;
  const errs = Object.keys(CLAUDE.errors || {});
  document.getElementById('cv-foot').innerHTML = `Polymarket best ask, read at (UTC): ${quotes}. Fee 0.0695 × price × (1 − price), the API rate before its 70% rebate; small app accounts pay 0.11. Main lines only.${kpd ? ` KenPom ratings are from ${kpd} and are shown for comparison, not used in the model.` : ''}${errs.length ? ` <span class="warn">Not refreshed: ${escHtml(errs.join(', '))}.</span>` : ''}`;
}

function _matchesSport(p, sp) {
  if (sp === 'ALL') return true;
  if (sp === 'NFL') return p.sport === 'NFL' || p.sport === 'NFL_PROPS';
  return p.sport === sp;
}

function _sportName(sp) {
  return ({ ALL:'All', NFL:'NFL (Games + Props)', NFL_PROPS:'NFL Props', NBA:'NBA', NHL:'NHL', NCAAB:'NCAAB' })[sp] || sp;
}

function _getAvailBudget() {
  const sb = parseFloat(document.getElementById('slate-budget')?.value);
  if (!isNaN(sb) && sb > 0) return sb;
  if (DATA?.account?.connected && DATA.account.buying_power != null) return Number(DATA.account.buying_power);
  return Math.max(0, parseFloat(document.getElementById('inp-bal')?.value) || 500);
}

function _getMinBetUsd() {
  const v = parseFloat(document.getElementById('slate-min-bet')?.value);
  return (!isNaN(v) && v >= 5) ? v : 50;
}

function _allKnownPlays() {
  if (CUR_DESK_MODE === 'books') {
    return [...(DATA?.book_edge_plays || []), ...(DATA?.best_value_bets || []), ...(DATA?.model_plays || [])];
  }
  return [...(DATA?.best_value_bets || []), ...(DATA?.model_plays || []), ...(DATA?.book_edge_plays || [])];
}

function _getPlayBySlug(slug) {
  return _allKnownPlays().find(p => p.market_slug === slug) || CUSTOM_PLAYS[slug] || null;
}

function _getSelectedPlays() {
  const bySlug = {};
  _allKnownPlays().forEach(p => { if (!bySlug[p.market_slug]) bySlug[p.market_slug] = p; });
  return [...SELECTED_SLUGS].map(s => bySlug[s] || CUSTOM_PLAYS[s]).filter(Boolean);
}

async function triggerBookScan() {
  if (window.__STATIC_OVERVIEW__) return;
  const btn = document.getElementById('btn-scan-books');
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  btn.textContent = 'Scanning Pinnacle...';
  try {
    const r = await fetch('/api/book-edge/scan', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    const d = await r.json();
    if (!r.ok || !d.ok) {
      btn.textContent = d.cooldown_sec ? `Wait ${d.cooldown_sec}s` : 'Scan Err';
      setTimeout(() => { btn.disabled = false; btn.innerHTML = '&#8635; Scan Pinnacle'; }, 2500);
      return;
    }
    if (BOOK_SCAN_POLL_TIMER) clearInterval(BOOK_SCAN_POLL_TIMER);
    BOOK_SCAN_POLL_TIMER = setInterval(async () => {
      try {
        const sr = await fetch('/api/book-edge/status');
        const sd = await sr.json();
        if (!sd.running) {
          clearInterval(BOOK_SCAN_POLL_TIMER);
          BOOK_SCAN_POLL_TIMER = null;
          await refresh();
          btn.disabled = false;
          btn.innerHTML = '&#8635; Scan Pinnacle';
        }
      } catch (e) {
        clearInterval(BOOK_SCAN_POLL_TIMER);
        BOOK_SCAN_POLL_TIMER = null;
        btn.disabled = false;
        btn.innerHTML = '&#8635; Scan Pinnacle';
      }
    }, 2000);
  } catch (err) {
    btn.disabled = false;
    btn.innerHTML = '&#8635; Scan Pinnacle';
  }
}

async function searchLiveMarkets() {
  if (window.__STATIC_OVERVIEW__) return;
  const q = (document.getElementById('mkt-q')?.value || '').trim();
  const resEl = document.getElementById('mkt-q-res');
  if (q.length < 2) { resEl.innerHTML = 'Type at least 2 characters (e.g. Tuten, PPR, HOU).'; return; }
  resEl.innerHTML = 'Searching live Polymarket US markets...';
  try {
    const r = await fetch(`/api/market/search?q=${encodeURIComponent(q)}&sport=${encodeURIComponent(CUR_BV_SPORT === 'NFL_PROPS' ? 'NFL' : CUR_BV_SPORT)}`);
    const d = await r.json();
    if (!r.ok || !d.ok) { resEl.innerHTML = `<span class="neg">${escHtml(d.error || 'Search failed')}</span>`; return; }
    LAST_SEARCH_RESULTS = d.results || [];
    if (!LAST_SEARCH_RESULTS.length) { resEl.innerHTML = 'No open Polymarket US markets matched.'; return; }
    resEl.innerHTML = LAST_SEARCH_RESULTS.map((m, idx) => {
      const yb = m.yes_bid != null ? (m.yes_bid*100).toFixed(0)+'c' : '-';
      const ya = m.yes_ask != null ? (m.yes_ask*100).toFixed(0)+'c' : '-';
      const na = m.no_ask != null ? (m.no_ask*100).toFixed(0)+'c' : '-';
      return `<div style="background:var(--surface);border:1px solid var(--border);border-radius:7px;padding:6px 8px;display:grid;gap:4px;">
        <div style="font-weight:700;color:var(--text);">${escHtml(m.question)}</div>
        <div class="bar-row" style="font-size:11px;">
          <span>YES ${yb}/${ya} &bull; NO ${na}</span>
          <div class="qbtns">
            <button class="qbtn" onclick="addCustomMarketToSlip(${idx},'YES')">+ YES</button>
            <button class="qbtn" onclick="addCustomMarketToSlip(${idx},'NO')">+ NO</button>
          </div>
        </div>
      </div>`;
    }).join('');
  } catch (err) { resEl.innerHTML = `<span class="neg">${escHtml(String(err))}</span>`; }
}

function addCustomMarketToSlip(idx, side) {
  const m = LAST_SEARCH_RESULTS[idx];
  if (!m) return;
  const isYes = side === 'YES';
  const ask = isYes ? Number(m.yes_ask || m.yes_bid || 0.5) : Number(m.no_ask || m.no_bid || 0.5);
  const bid = isYes ? Number(m.yes_bid || Math.max(0.01, ask - 0.02)) : Number(m.no_bid || Math.max(0.01, ask - 0.02));
  const tick = Number(m.tick || 0.01);
  const mkr = bid + tick < ask ? Number((bid + tick).toFixed(4)) : Number(bid.toFixed(4));
  const mid = Number(((bid + ask) / 2).toFixed(4));
  CUSTOM_PLAYS[m.market_slug] = {
    market_slug: m.market_slug,
    event_slug: m.event_slug,
    event_date: m.event_date,
    sport: m.sport,
    matchup: m.matchup,
    side,
    selection: `${m.question} (${side})`,
    price_paid: ask,
    effective_cost: ask,
    maker_bid_price: mkr,
    combined_prob: mid,
    raw_model_prob: mid,
    value_score: 50,
    rec_units: 1.0,
    signal_rank: 1,
    tick,
  };
  SELECTED_SLUGS.add(m.market_slug);
  if (!CUSTOM_STAKES[m.market_slug]) CUSTOM_STAKES[m.market_slug] = _defaultStakeForNewPick();
  renderBetSlip();
}

async function triggerRefreshScan() {
  if (window.__STATIC_OVERVIEW__) return;
  const btn = document.getElementById('btn-refresh-scan');
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  btn.textContent = 'Scanning...';
  try {
    const r = await fetch('/api/refresh-scan', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    const d = await r.json();
    if (!r.ok || !d.ok) {
      btn.textContent = d.cooldown_sec ? `Wait ${d.cooldown_sec}s` : 'Refresh Err';
      setTimeout(() => { btn.disabled = false; btn.innerHTML = '&#8635; Refresh'; }, 2500);
      return;
    }
    if (REFRESH_POLL_TIMER) clearInterval(REFRESH_POLL_TIMER);
    REFRESH_POLL_TIMER = setInterval(async () => {
      try {
        const sr = await fetch('/api/refresh-status');
        const sd = await sr.json();
        if (!sd.running) {
          clearInterval(REFRESH_POLL_TIMER);
          REFRESH_POLL_TIMER = null;
          await refresh();
          btn.disabled = false;
          btn.innerHTML = '&#8635; Refresh';
        }
      } catch (e) {
        clearInterval(REFRESH_POLL_TIMER);
        REFRESH_POLL_TIMER = null;
        btn.disabled = false;
        btn.innerHTML = '&#8635; Refresh';
      }
    }, 3000);
  } catch (err) {
    btn.disabled = false;
    btn.innerHTML = '&#8635; Refresh';
  }
}

function renderAccount(acct) {
  const navBtn = document.getElementById('nt-account');
  const balBtn = document.getElementById('hdr-bal-btn');
  const tradePill = document.getElementById('trade-mode-pill');
  const armed = Boolean(DATA && DATA.trading_armed);
  if (!acct) {
    navBtn.classList.add('hidden');
    balBtn.classList.add('hidden');
    tradePill.classList.add('hidden');
    return;
  }
  navBtn.classList.remove('hidden');
  balBtn.classList.remove('hidden');
  tradePill.classList.remove('hidden');
  tradePill.textContent = armed ? 'LIVE' : 'DRY-RUN';
  tradePill.className = 'pill ' + (armed ? 'live' : 'warn');

  const bp = Number(acct.buying_power || 0);
  document.getElementById('hdr-bal-val').textContent = '$' + bp.toFixed(2);
  document.getElementById('acct-pos-cnt').textContent = (acct.positions || []).length;
  const pill = document.getElementById('acct-pill');
  pill.textContent = acct.connected ? 'Synced ' + (acct.checked_utc || '').slice(11,19) + 'Z' : (acct.error || 'Disconnected');
  pill.className = 'pill ' + (acct.connected ? 'live' : 'warn');

  if (!ACCT_BAL_SYNCED && acct.connected && acct.buying_power != null) {
    const bpStr = bp.toFixed(2);
    const sb = document.getElementById('slate-budget');
    if (sb && !sb.value) sb.value = bpStr;
    const ib = document.getElementById('inp-bal');
    if (ib) ib.value = bpStr;
    ACCT_BAL_SYNCED = true;
  }

  const cards = [
    ['Buying Power', `<span class="pos">$${bp.toFixed(2)}</span>`, 'Available to deploy'],
    ['Total Cash', `$${Number(acct.current_balance||0).toFixed(2)}`, `${(acct.positions||[]).length} active position(s)`],
    ['Resting Orders', `$${Number(acct.open_orders_usd||0).toFixed(2)}`, `${(acct.open_orders||[]).length} open order(s)`],
  ];
  if (acct.est_app_tier) {
    cards.push(['Fee Tier', `<span class="blue">${acct.est_app_tier}</span>`, `30d Vol $${Math.round(Number(acct.taker_vol_30d||0)).toLocaleString()}`]);
  }
  document.getElementById('acct-kpis').innerHTML = cards.map(([l,v,s]) =>
    `<div class="kpi"><div class="kpi-l">${l}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`
  ).join('');

  document.getElementById('acct-pos-tbl').innerHTML = `<thead><tr><th>Position</th><th>Side</th><th class="num">Qty</th><th class="num">Cost</th></tr></thead>
    <tbody>${(acct.positions||[]).map(p => `<tr>
      <td><b>${escHtml(humanizeSlug(p.market_slug))}</b><div style="font-size:10.5px;color:var(--dim);">${escHtml(p.market_slug)}</div></td>
      <td><span class="badge ${p.side==='YES'?'b-ap':'b-a'}">${p.side}</span></td>
      <td class="num">${Number(p.contracts||0).toFixed(1)}</td>
      <td class="num"><b>${p.cost_usd!=null?'$'+Number(p.cost_usd).toFixed(2):'-'}</b></td>
    </tr>`).join('') || '<tr><td colspan="4" style="color:var(--muted);">No open positions.</td></tr>'}</tbody>`;

  document.getElementById('acct-ord-tbl').innerHTML = `<thead><tr><th>Market</th><th>Side</th><th class="num">YES Px</th><th class="num">Leaves</th><th></th></tr></thead>
    <tbody>${(acct.open_orders||[]).map(o => `<tr>
      <td><b>${escHtml(humanizeSlug(o.market_slug||''))}</b><div style="font-size:10.5px;color:var(--dim);">${escHtml(o.market_slug||'')}</div></td>
      <td>${(o.intent||'').replace('ORDER_INTENT_','')}</td>
      <td class="num">${o.price_yes ?? '-'}</td>
      <td class="num">${o.leaves_quantity ?? o.quantity ?? '-'}</td>
      <td class="num">${o.id && o.market_slug ? `<button class="btn-danger" onclick="cancelOpenOrder('${o.id}','${o.market_slug}')">Cancel</button>` : ''}</td>
    </tr>`).join('') || '<tr><td colspan="5" style="color:var(--muted);">No resting open orders.</td></tr>'}</tbody>`;

  const trTbl = document.getElementById('acct-trades-tbl');
  if (trTbl) {
    trTbl.innerHTML = `<thead><tr><th>Time (UTC)</th><th>Market</th><th>Side</th><th>Type</th><th class="num">Price</th><th class="num">Qty</th><th class="num">Cost</th></tr></thead>
      <tbody>${(acct.recent_trades||[]).map(t => `<tr>
        <td style="white-space:nowrap;color:var(--muted);">${escHtml(String(t.time_utc||'').replace('T',' ').slice(5,16))}</td>
        <td><b>${escHtml(humanizeSlug(t.market_slug||''))}</b><div style="font-size:10.5px;color:var(--dim);">${escHtml(t.market_slug||'')}</div></td>
        <td><span class="badge ${t.side==='YES'?'b-ap':'b-a'}">${escHtml(t.side||'')}</span></td>
        <td><span class="badge ${t.role==='Maker'?'b-sharp':'b-mod'}">${escHtml(t.role||'')}</span></td>
        <td class="num">${t.price!=null?(Number(t.price)*100).toFixed(1)+'c':'-'}</td>
        <td class="num">${t.qty!=null?Number(t.qty).toFixed(1):'-'}</td>
        <td class="num"><b>${t.cost_usd!=null?'$'+Number(t.cost_usd).toFixed(2):'-'}</b></td>
      </tr>`).join('') || '<tr><td colspan="7" style="color:var(--muted);">No recent fills found in the last 30 days.</td></tr>'}</tbody>`;
  }
}

function setBvSport(sp) { CUR_BV_SPORT = sp; renderBestValue(); }
function toggleBestOnly() { BEST_ONLY = !BEST_ONLY; document.getElementById('btn-best-only').classList.toggle('active', BEST_ONLY); renderBestValue(); }
function setBoardLimit(v) { BOARD_LIMIT = Math.max(1, parseInt(v, 10) || 8); renderBestValue(); }
function showMorePlays(n) { BOARD_LIMIT = n >= 999 ? 999 : BOARD_LIMIT + n; if (BOARD_LIMIT >= 999) document.getElementById('bv-limit').value = '999'; renderBestValue(); }

function switchSlipTab(t) {
  CUR_SLIP_TAB = t;
  ['straight','parlay','rr','ladder'].forEach(k => {
    document.getElementById('st-' + k).classList.toggle('active', k === t);
    document.getElementById('slip-' + k + '-body').classList.toggle('hidden', k !== t);
  });
  renderBetSlip();
}

function setRRMode(m) {
  RR_MODE = m;
  ['2','3','23'].forEach(k => document.getElementById('rr-m-' + k).classList.toggle('active', k === m));
  renderBetSlip();
}

function setLadderMode(m) {
  LADDER_MODE = m;
  document.getElementById('lad-m-price').classList.toggle('active', m === 'price');
  document.getElementById('lad-m-prop').classList.toggle('active', m === 'prop');
  document.getElementById('ladder-price-pane').classList.toggle('hidden', m !== 'price');
  document.getElementById('ladder-prop-pane').classList.toggle('hidden', m !== 'prop');
  renderLadderTool();
}

function _defaultStakeForNewPick() {
  const avail = _getAvailBudget();
  const minBet = Math.min(_getMinBetUsd(), Math.max(5, avail));
  const raw = Math.round((avail / Math.max(4, SELECTED_SLUGS.size || 1)) / 5) * 5;
  return Math.max(minBet, Math.min(100, raw || 75));
}

function setAllStakes(amt) {
  _getSelectedPlays().forEach(p => { CUSTOM_STAKES[p.market_slug] = Number(amt); });
  renderBetSlip();
}

function toggleSlip(slug, ev) {
  if (ev) ev.stopPropagation();
  if (SELECTED_SLUGS.has(slug)) SELECTED_SLUGS.delete(slug);
  else {
    SELECTED_SLUGS.add(slug);
    if (!CUSTOM_STAKES[slug]) CUSTOM_STAKES[slug] = _defaultStakeForNewPick();
  }
  renderBestValue();
}

function quickPickTop(n) {
  const cleanVis = LAST_VISIBLE.filter(p => p.signal_rank > 0);
  SELECTED_SLUGS.clear();
  cleanVis.slice(0, n).forEach(p => SELECTED_SLUGS.add(p.market_slug));
  autoSplitCustomStakes('ev', false);
  renderBestValue();
}

function clearSlip() { SELECTED_SLUGS.clear(); renderBestValue(); }
function setCustomStake(slug, val) { CUSTOM_STAKES[slug] = Math.max(0, parseFloat(val) || 0); renderStraightSummaryOnly(); }

function autoSplitCustomStakes(mode = 'ev', rerender = true) {
  const selected = _getSelectedPlays();
  if (!selected.length) return;
  const budget = _getAvailBudget();
  const minBet = _getMinBetUsd();
  if (mode === 'equal') {
    const each = Math.round((budget / selected.length) * 100) / 100;
    selected.forEach(p => { CUSTOM_STAKES[p.market_slug] = each; });
  } else {
    const ws = selected.map(p => Math.max(0.2, Number(p.rec_units || 1) * Math.max(0.3, Number(p.value_score || 40) / 40)));
    const sumW = ws.reduce((a, b) => a + b, 0) || 1;
    if (budget >= minBet * selected.length) {
      const surplus = budget - minBet * selected.length;
      selected.forEach((p, i) => { CUSTOM_STAKES[p.market_slug] = Math.round((minBet + surplus * (ws[i] / sumW)) * 100) / 100; });
    } else {
      selected.forEach((p, i) => { CUSTOM_STAKES[p.market_slug] = Math.round((budget * (ws[i] / sumW)) * 100) / 100; });
    }
  }
  if (rerender) renderBetSlip();
}

function _combinations(arr, k) {
  const out = [];
  function rec(start, cur) {
    if (cur.length === k) { out.push([...cur]); return; }
    for (let i = start; i < arr.length; i++) { cur.push(arr[i]); rec(i + 1, cur); cur.pop(); }
  }
  rec(0, []);
  return out;
}

function _getRRCombos(legs) {
  const sizes = RR_MODE === '2' ? [2] : (RR_MODE === '3' ? [3] : [2, 3]);
  let combos = [];
  sizes.forEach(k => { if (legs.length >= k) combos = combos.concat(_combinations(legs, k)); });
  return combos;
}

function _slipUnitPx(p, style) {
  const mkr = Number(p.maker_bid_price || p.price_paid || 0.5);
  const eff = Number(p.effective_cost || p.price_paid || 0.5);
  if (style === 'maker') return mkr;
  if (style === 'split') return 0.5 * mkr + 0.5 * eff;
  return eff;
}

function renderStraightSummaryOnly() {
  const selected = _getSelectedPlays();
  const style = document.getElementById('slate-style')?.value || 'maker';
  const avail = _getAvailBudget();
  const acctOk = Boolean(DATA?.account?.connected);
  let totalStake = 0, totalPayout = 0;
  selected.forEach(p => {
    const stk = Number(CUSTOM_STAKES[p.market_slug] || 0);
    const px = _slipUnitPx(p, style);
    const qty = stk > 0 && px > 0 ? Math.floor(stk / px) : 0;
    totalStake += stk;
    totalPayout += qty;
    const subEl = document.getElementById('st-sub-' + p.market_slug);
    if (subEl) subEl.textContent = `${qty} qty @ ${(px*100).toFixed(1)}c${style==='split'?' (50/50)':''} → $${qty} win`;
  });
  const sumEl = document.getElementById('straight-summary');
  const btn = document.getElementById('btn-preview-straight');
  if (selected.length) {
    const over = totalStake > avail + 0.01;
    sumEl.innerHTML = `<div class="bar-row"><span>Total (${selected.length} bet${selected.length>1?'s':''})</span><b class="${over?'neg':'pos'}">$${totalStake.toFixed(2)}</b></div>
      <div class="bar-row" style="color:var(--muted);margin-top:3px;"><span>Potential Payout</span><b>$${totalPayout.toFixed(2)}</b></div>
      ${over ? `<div class="neg" style="font-size:11px;margin-top:4px;">Over $${avail.toFixed(2)} budget — hit EV Split or Equal.</div>` : ''}`;
    btn.disabled = !acctOk || totalStake < 0.5;
    btn.textContent = acctOk ? `Preview & Place ${selected.length} Bet${selected.length>1?'s':''} ($${totalStake.toFixed(0)}) →` : 'Connect Account to Place Bets';
  } else {
    const cleanVis = LAST_VISIBLE.filter(p => p.signal_rank > 0);
    sumEl.innerHTML = `<div style="color:var(--muted);">Click <b>+ Bet</b> on plays on the left, or click below to auto-size <b>$${avail.toFixed(0)}</b> ($${_getMinBetUsd()}+/play) across the top <b>${_sportName(CUR_BV_SPORT)}</b> picks.</div>`;
    btn.disabled = !acctOk || cleanVis.length === 0;
    btn.textContent = acctOk ? `Preview Top ${_sportName(CUR_BV_SPORT)} Plays ($${avail.toFixed(0)}) →` : 'Connect Account to Place Bets';
  }
}

function renderBetSlip() {
  if (!DATA) return;
  const selected = _getSelectedPlays();
  const acctOk = Boolean(DATA.account && DATA.account.connected);
  const style = document.getElementById('slate-style')?.value || 'maker';
  document.getElementById('slip-cnt').textContent = selected.length;
  document.getElementById('st-straight-cnt').textContent = selected.length;
  document.getElementById('slip-bp-note').textContent = acctOk
    ? `$${Number(DATA.account.buying_power||0).toFixed(2)} avail • ${DATA.trading_armed ? 'Live Armed' : 'Dry-Run'}`
    : 'Public preview mode';

  const itemsEl = document.getElementById('straight-items');
  itemsEl.innerHTML = selected.map(p => {
    const px = _slipUnitPx(p, style);
    const stk = CUSTOM_STAKES[p.market_slug] != null ? CUSTOM_STAKES[p.market_slug] : _defaultStakeForNewPick();
    CUSTOM_STAKES[p.market_slug] = stk;
    const qty = stk > 0 && px > 0 ? Math.floor(stk / px) : 0;
    return `<div class="slip-item">
      <div class="slip-item-top">
        <div style="min-width:0;">
          <div style="font-weight:700;font-size:13px;">${escHtml(cleanSelection(p.selection))}</div>
          <div style="font-size:11px;color:var(--muted);">${p.sport} &bull; ${escHtml(p.matchup)}</div>
        </div>
        <button class="slip-rm" onclick="toggleSlip('${p.market_slug}', event)">&times;</button>
      </div>
      <div class="slip-item-bot">
        <span id="st-sub-${p.market_slug}">${qty} qty @ ${(px*100).toFixed(1)}c${style==='split'?' (50/50)':''} → $${qty} win</span>
        <label style="display:flex;align-items:center;gap:3px;color:#fff;font-weight:700;">$
          <input type="number" min="1" step="5" value="${Number(stk).toFixed(0)}" style="width:68px;padding:4px 6px;" oninput="setCustomStake('${p.market_slug}', this.value)"/>
        </label>
      </div>
    </div>`;
  }).join('');
  renderStraightSummaryOnly();

  // PARLAY
  const pLegs = selected.slice(0, 6);
  const pStake = Math.max(1, parseFloat(document.getElementById('parlay-stake')?.value) || 50);
  document.getElementById('parlay-leg-badge').textContent = `${pLegs.length} Leg${pLegs.length===1?'':'s'}`;
  const _legFair = l => l.source === 'book_edge'
    ? Number(l.book_fair_prob || l.combined_prob || 0.5)
    : Number(l.raw_model_prob || l.model_prob || l.combined_prob || 0.5);
  document.getElementById('parlay-legs-list').innerHTML = pLegs.length
    ? pLegs.map((l, i) => `<div class="slip-item" style="padding:7px 9px;"><div class="slip-item-top"><div style="font-size:12px;"><b>${i+1}. ${escHtml(cleanSelection(l.selection))}</b><div style="font-size:10.5px;color:var(--muted);">${l.sport} &bull; ${l.source==='book_edge'?'Pin':'Model'} ${(_legFair(l)*100).toFixed(1)}%</div></div><button class="slip-rm" onclick="toggleSlip('${l.market_slug}', event)">&times;</button></div></div>`).join('')
    : `<div class="m-box" style="color:var(--muted);">Click <b>+ Bet</b> on 2&ndash;6 picks (or <b>Top 2 / 3 / 4</b> above) to quote a live Polymarket US Parlay.</div>`;

  const pMet = document.getElementById('parlay-metrics');
  const pWarn = document.getElementById('parlay-corr-warn');
  const pRfq = document.getElementById('btn-parlay-rfq');
  const pStr = document.getElementById('btn-parlay-straight');
  if (pLegs.length >= 2) {
    const fairP = pLegs.reduce((a, l) => a * Math.max(0.02, Math.min(0.98, _legFair(l))), 1);
    const impP = pLegs.reduce((a, l) => a * Math.max(0.02, Math.min(0.98, Number(l.price_paid || 0.5))), 1);
    const impDec = 1 / Math.max(0.001, impP);
    const ev = ((fairP / Math.max(0.001, impP)) - 1) * 100;
    const estPay = pStake * impDec;
    pMet.innerHTML = [
      ['Fair Odds', `<span class="blue">${probToAmerican(fairP)}</span>`, `${(fairP*100).toFixed(1)}% chance`],
      ['Est. Payout', `<span class="pos">$${estPay.toFixed(0)}</span>`, `${impDec.toFixed(2)}x (${fmtPct(ev)} gross)`],
    ].map(([l,v,s]) => `<div class="m-box"><div class="kpi-l">${l}</div><div class="kpi-v" style="font-size:16px;">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
    const gc = {};
    pLegs.forEach(l => { const g = l.event_slug || l.matchup || ''; if (g) gc[g] = (gc[g] || 0) + 1; });
    const sgp = Object.entries(gc).filter(([,c]) => c >= 2);
    if (sgp.length) {
      pWarn.classList.remove('hidden');
      pWarn.innerHTML = `<b>Same-Game Parlay:</b> ${sgp.map(([g,c]) => `${c} legs in ${g}`).join(', ')}. Live RFQ price reflects correlation.`;
    } else pWarn.classList.add('hidden');
    pRfq.disabled = !acctOk;
    pRfq.textContent = acctOk ? `Get Live Combo Quote ($${pStake.toFixed(0)}) →` : 'Connect Account for Live Quote';
    pStr.disabled = !acctOk;
  } else {
    pMet.innerHTML = '';
    pWarn.classList.add('hidden');
    pRfq.disabled = true; pRfq.textContent = 'Pick 2–6 Plays for Parlay Quote';
    pStr.disabled = true;
  }

  // ROUND ROBIN
  const rrLegs = selected.slice(0, 6);
  const rrStake = Math.max(1, parseFloat(document.getElementById('rr-stake')?.value) || 25);
  const rrSum = document.getElementById('rr-summary');
  const rrScen = document.getElementById('rr-scenarios');
  const rrList = document.getElementById('rr-combos-list');
  const rrRfq = document.getElementById('btn-rr-rfq');
  const rrStr = document.getElementById('btn-rr-straight');
  if (rrLegs.length < 3) {
    rrSum.innerHTML = '';
    rrScen.innerHTML = `<div style="color:var(--muted);">Pick <b>3&ndash;6 plays</b> (or click <b>Top 3 / 4 / 5</b> above) to build a Round Robin.</div>`;
    rrList.innerHTML = '';
    rrRfq.disabled = true; rrRfq.textContent = 'Pick 3–6 Plays for Round Robin';
    rrStr.disabled = true;
  } else {
    const combos = _getRRCombos(rrLegs);
    const totalRisk = combos.length * rrStake;
    const mults = combos.map(c => 1 / c.reduce((a, l) => a * Math.max(0.02, Math.min(0.98, Number(l.price_paid || 0.5))), 1));
    const maxPay = mults.reduce((a, m) => a + rrStake * m, 0);
    const nL = rrLegs.length, minHit = RR_MODE === '3' ? 3 : 2;
    rrSum.innerHTML = [
      ['Tickets / Risk', `<b>${combos.length} &times; $${rrStake}</b>`, `$${totalRisk.toFixed(0)} total risk`],
      ['Max Payout', `<span class="pos">$${maxPay.toFixed(0)}</span>`, `If all ${nL}/${nL} hit`],
    ].map(([l,v,s]) => `<div class="m-box"><div class="kpi-l">${l}</div><div class="kpi-v" style="font-size:15.5px;">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
    const idxArr = rrLegs.map((_, i) => i);
    const sRows = [];
    for (let h = nL; h >= minHit; h--) {
      const subs = _combinations(idxArr, h);
      let minP = Infinity, maxP = 0, sumP = 0;
      subs.forEach(w => {
        const ws = new Set(w); let pay = 0;
        combos.forEach((c, ci) => { if (c.every(l => ws.has(rrLegs.indexOf(l)))) pay += rrStake * mults[ci]; });
        if (pay < minP) minP = pay; if (pay > maxP) maxP = pay; sumP += pay;
      });
      const avgNet = (sumP / Math.max(1, subs.length)) - totalRisk;
      sRows.push(`<tr><td><b>${h} of ${nL} hit</b></td><td class="num">$${minP.toFixed(0)}&ndash;$${maxP.toFixed(0)}</td><td class="num ${avgNet>=0?'pos':'neg'}">${fmt$(avgNet)}</td></tr>`);
    }
    rrScen.innerHTML = `<div style="font-weight:700;margin-bottom:4px;">Payout Matrix</div><table><thead><tr><th>Result</th><th class="num">Return</th><th class="num">Avg Net</th></tr></thead><tbody>${sRows.join('')}</tbody></table>`;
    rrList.innerHTML = combos.map((c, i) => `<div class="bar-row" style="padding:3px 0;border-bottom:1px solid var(--border-soft);"><span><b>#${i+1}</b> ${c.map(l => escHtml(cleanSelection(l.selection))).join(' + ')}</span><span class="pos">${mults[i].toFixed(1)}x</span></div>`).join('');
    const over = combos.length > 10;
    rrRfq.disabled = !acctOk || over;
    rrRfq.textContent = !acctOk ? 'Connect Account' : (over ? `${combos.length} Combos (>10 max) — Pick ≤5 Legs` : `Quote All ${combos.length} Combos ($${totalRisk.toFixed(0)}) →`);
    rrStr.disabled = !acctOk;
  }
  renderLadderTool();
}

function _buildPropLadderGroups() {
  const pool = [...(DATA?.best_value_bets || []), ...(DATA?.pending_plays || [])];
  const seen = new Set(), byKey = {};
  const rx = /^(.*?)\\s+(REC_YDS|RUSH_YDS|PASS_YDS|REC|PASS_TD|ANYTIME_TD|SCRIM_YDS|INT)\\s*(>=|<=|>|<)?\\s*(\\d+(?:\\.\\d+)?)/i;
  pool.forEach(p => {
    if (p.sport !== 'NFL_PROPS' || !p.market_slug || seen.has(p.market_slug)) return;
    seen.add(p.market_slug);
    const m = cleanSelection(p.selection).match(rx);
    if (!m) return;
    const player = m[1].trim(), stat = m[2].toUpperCase(), op = m[3] || '>=', line = parseFloat(m[4]);
    const key = `${player}__${stat}__${p.side || 'YES'}`;
    if (!byKey[key]) byKey[key] = { key, player, stat, op, side: p.side || 'YES', matchup: p.matchup || '', rungs: [] };
    byKey[key].rungs.push({ ...p, line, maker_px: Number(p.maker_bid_price || Math.max(0.01, Number(p.price_paid || 0.5) - 0.01)) });
  });
  return Object.values(byKey).filter(g => g.rungs.length >= 2).map(g => {
    g.rungs.sort((a, b) => a.line - b.line);
    g.inverted = g.rungs.some((r, i) => i > 0 && g.rungs[i - 1].price_paid < r.price_paid);
    return g;
  });
}

function renderLadderTool() {
  if (!DATA) return;
  const acctOk = Boolean(DATA.account && DATA.account.connected);
  const selected = _getSelectedPlays();
  const pool = [...selected, ...LAST_VISIBLE.filter(p => p.signal_rank > 0 && !SELECTED_SLUGS.has(p.market_slug))];
  const selEl = document.getElementById('lad-play');
  if (selEl) {
    const prev = selEl.value;
    selEl.innerHTML = pool.slice(0, 25).map(p => `<option value="${p.market_slug}">${p.sport} • ${escHtml(cleanSelection(p.selection))} (${(p.maker_bid_price*100).toFixed(0)}c)</option>`).join('') || '<option value="">No plays</option>';
    if (prev && pool.some(p => p.market_slug === prev)) selEl.value = prev;
    else if (selected.length) selEl.value = selected[0].market_slug;
  }
  const p = pool.find(x => x.market_slug === (selEl?.value || ''));
  const prevEl = document.getElementById('lad-price-preview');
  const btnP = document.getElementById('btn-lad-price');
  if (p) {
    const budget = Math.max(5, parseFloat(document.getElementById('lad-budget')?.value) || 150);
    const nR = Math.max(2, Math.min(6, parseInt(document.getElementById('lad-rungs')?.value || '4', 10)));
    const stepT = Math.max(1, parseInt(document.getElementById('lad-step')?.value || '1', 10));
    const curve = document.getElementById('lad-curve')?.value || 'front';
    const tick = Number(p.tick || 0.01);
    const topPx = Number(p.maker_bid_price || Math.max(0.01, Number(p.price_paid || 0.5) - tick));
    const ws = Array.from({length: nR}, (_, i) => curve === 'equal' ? 1 : (curve === 'back' ? i + 1 : nR - i));
    const wSum = ws.reduce((a, b) => a + b, 0);
    let totCost = 0, totQty = 0;
    const rows = ws.map((w, i) => {
      const rPx = Math.max(0.01, Math.round((topPx - i * stepT * tick) * 1000) / 1000);
      const qty = Math.floor((budget * (w / wSum)) / rPx);
      const cost = qty * rPx; totCost += cost; totQty += qty;
      return `<tr><td>Rung ${i+1}</td><td class="num blue"><b>${(rPx*100).toFixed(1)}c</b></td><td class="num">$${cost.toFixed(0)}</td><td class="num">${qty}</td></tr>`;
    }).join('');
    const avgPx = totQty > 0 ? totCost / totQty : 0;
    prevEl.innerHTML = `<div class="bar-row" style="margin-bottom:5px;"><b>${escHtml(cleanSelection(p.selection))}</b><span class="pos">Avg ${(avgPx*100).toFixed(1)}c</span></div>
      <table><thead><tr><th>Rung</th><th class="num">Bid</th><th class="num">Stake</th><th class="num">Qty</th></tr></thead><tbody>${rows}</tbody></table>`;
    btnP.disabled = !acctOk || totQty < 1;
    btnP.textContent = acctOk ? `Preview ${nR} Maker Rungs ($${totCost.toFixed(0)}) →` : 'Connect Account';
  } else {
    prevEl.innerHTML = '<div style="color:var(--muted);">Select a play to build staggered $0-fee Maker bids.</div>';
    btnP.disabled = true;
  }

  PROP_LADDER_GROUPS = _buildPropLadderGroups();
  const pgSel = document.getElementById('lad-prop-group');
  if (pgSel) {
    const prevG = pgSel.value;
    pgSel.innerHTML = PROP_LADDER_GROUPS.map(g => `<option value="${g.key}">${g.inverted?'★ INVERTED • ':''}${escHtml(g.player)} ${g.stat} (${g.rungs.length})</option>`).join('') || '<option value="">No multi-rung NFL props active</option>';
    if (prevG && PROP_LADDER_GROUPS.some(g => g.key === prevG)) pgSel.value = prevG;
  }
  renderPropLadderPane();
}

function renderPropLadderPane() {
  const acctOk = Boolean(DATA?.account?.connected);
  const grp = PROP_LADDER_GROUPS.find(g => g.key === (document.getElementById('lad-prop-group')?.value || ''));
  const outEl = document.getElementById('lad-prop-preview');
  const btn = document.getElementById('btn-lad-prop');
  if (!grp) {
    outEl.innerHTML = '<div style="color:var(--muted);">No player has 2+ open NFL alt-line prop rungs right now. Use <b>Price Entry</b> to ladder any play.</div>';
    btn.disabled = true; return;
  }
  const budget = Math.max(10, parseFloat(document.getElementById('lad-prop-budget')?.value) || 150);
  const curve = document.getElementById('lad-prop-curve')?.value || 'front';
  const n = grp.rungs.length;
  const ws = grp.rungs.map((_, i) => curve === 'equal' ? 1 : (curve === 'back' ? i + 1 : n - i));
  const wSum = ws.reduce((a, b) => a + b, 0);
  let cumPay = 0, totCost = 0;
  const rows = grp.rungs.map((r, i) => {
    const qty = Math.floor((budget * (ws[i] / wSum)) / Math.max(0.01, r.maker_px));
    const cost = qty * r.maker_px; totCost += cost; cumPay += qty;
    return `<tr><td><b>${grp.op}${r.line}</b></td><td class="num blue">${(r.maker_px*100).toFixed(0)}c</td><td class="num">$${cost.toFixed(0)}</td><td class="num pos"><b>$${cumPay}</b></td></tr>`;
  }).join('');
  outEl.innerHTML = `<div class="bar-row" style="margin-bottom:4px;"><b>${escHtml(grp.player)} ${grp.stat}</b>${grp.inverted?'<span class="badge b-gold">INVERTED</span>':''}</div>
    <table><thead><tr><th>Line</th><th class="num">Bid</th><th class="num">Stake</th><th class="num">If Hits</th></tr></thead><tbody>${rows}</tbody></table>`;
  btn.disabled = !acctOk || totCost < 1;
  btn.textContent = acctOk ? `Preview ${n}-Rung Prop Ladder ($${totCost.toFixed(0)}) →` : 'Connect Account';
}

function renderBestValue() {
  if (!DATA) return;
  const trackedList = DATA.best_value_bets || DATA.model_plays || [];
  const pureList = DATA.model_plays || trackedList.filter(p => Boolean(p.is_pure_model_ev));
  const goldCount = trackedList.filter(p => p.signal_rank === 3).length;
  const bookListRaw = DATA.book_edge_plays || [];
  const pinOnlyBooks = bookListRaw.filter(p => Boolean(p.has_pinnacle));
  const pinCount = pinOnlyBooks.length || bookListRaw.length;
  document.getElementById('bv-cnt').textContent = trackedList.length;
  const beCnt = document.getElementById('be-cnt');
  if (beCnt) beCnt.textContent = pinCount;

  const isBooks = CUR_DESK_MODE === 'books';
  const scopeEl = document.getElementById('bv-scope');
  if (scopeEl) {
    scopeEl.classList.toggle('hidden', isBooks);
    const prevScope = scopeEl.value || 'ALL';
    scopeEl.innerHTML = `<option value="ALL">All Tracked Plays (${trackedList.length})</option>` +
      `<option value="GOLD">&#9733; Gold Only (${goldCount})</option>` +
      `<option value="PURE">Pure Model +EV Only (${pureList.length})</option>`;
    if ([...scopeEl.options].some(o => o.value === prevScope)) scopeEl.value = prevScope;
  }
  const curScope = (!isBooks && scopeEl) ? (scopeEl.value || 'ALL') : 'ALL';
  const isPureMode = (!isBooks && curScope === 'PURE');
  // On Pinnacle Edge tab: default STRICTLY to verified Pinnacle lines (BEST_ONLY acts as "+ Include Other Books" toggle)
  const bookPool = (isBooks && !BEST_ONLY && pinOnlyBooks.length) ? pinOnlyBooks : bookListRaw;
  const modelPool = curScope === 'PURE'
    ? pureList
    : (curScope === 'GOLD' ? trackedList.filter(p => p.signal_rank === 3) : trackedList);
  const allPlays = isBooks ? bookPool : modelPool;

  // Update mode banner & headers cleanly
  const bannerTxt = document.getElementById('mode-banner-txt');
  const scanBtn = document.getElementById('btn-scan-books');
  const bestBtn = document.getElementById('btn-best-only');
  const titleHdr = document.getElementById('col-title-hdr');
  const fairHdr = document.getElementById('col-fair-hdr');
  const edgeHdr = document.getElementById('col-edge-hdr');
  const pinHdr = document.getElementById('col-pin-hdr');
  if (isBooks) {
    const meta = DATA.book_edge_meta || {};
    const byS = meta.by_sport || {};
    const hasDirect = Object.values(byS).some(v => v && (Number(v.pinnacle_direct_plays || 0) > 0 || String(v.source || '').includes('pinnacle_direct')));
    const pinTsList = Object.values(byS).map(v => v && v.pinnacle_fetched_utc).filter(Boolean).sort();
    const latestPinTs = pinTsList.length ? pinTsList[pinTsList.length - 1] : meta.generated_utc;
    const tsTxt = latestPinTs ? ` &bull; ${hasDirect ? 'Direct Pinnacle Live' : 'Scanned'} ${String(latestPinTs).slice(11,16)} UTC` : '';
    const scopeTxt = (!BEST_ONLY && pinOnlyBooks.length) ? `Direct Pinnacle only (${pinOnlyBooks.length} lines incl. alts)` : `All sportsbooks (${pinOnlyBooks.length} Pinnacle + ${Math.max(0, bookListRaw.length - pinOnlyBooks.length)} other)`;
    if (bannerTxt) bannerTxt.innerHTML = `<b>Pinnacle Edge (No Model &bull; Not Graded in Record)</b> &mdash; ${scopeTxt} vs. Polymarket US price${tsTxt}.`;
    if (scanBtn) scanBtn.classList.toggle('hidden', Boolean(window.__STATIC_OVERVIEW__));
    if (bestBtn) {
      bestBtn.classList.remove('hidden');
      bestBtn.innerHTML = BEST_ONLY ? '&#10003; Showing All Books' : '+ Include Other Books';
    }
    if (titleHdr) titleHdr.innerHTML = 'Pinnacle Edge (Direct Live Pinnacle &bull; No Model) &bull; Click any play for book breakdown';
    if (fairHdr) fairHdr.textContent = (!BEST_ONLY && pinOnlyBooks.length) ? 'Pin Fair %' : 'Book Fair %';
    if (pinHdr) pinHdr.textContent = 'Edge ¢';
  } else {
    if (bannerTxt) {
      bannerTxt.innerHTML = '<b>Model Plays (100% Pure Model &mdash; No Sportsbook Blend)</b> &mdash; <b>Model Edge = Pure Model % &minus; Active Bid/Ask Price</b>. Pinnacle Edge is shown separately in Column 5.';
    }
    if (scanBtn) scanBtn.classList.add('hidden');
    if (bestBtn) bestBtn.classList.add('hidden');
    if (titleHdr) titleHdr.innerHTML = `Model Plays (${allPlays.length} Tracked in Record) &bull; Click any play for exact math`;
    if (fairHdr) fairHdr.textContent = 'Model %';
    if (pinHdr) pinHdr.textContent = 'Pin Edge';
  }

  // Clean single-row Sport Pills
  const sportDefs = [
    ['ALL', 'All', allPlays.length],
    ['NFL', isBooks ? 'NFL' : 'NFL (Games + Props)', allPlays.filter(p => p.sport === 'NFL' || p.sport === 'NFL_PROPS').length],
    ['NBA', 'NBA', allPlays.filter(p => p.sport === 'NBA').length],
    ['NHL', 'NHL', allPlays.filter(p => p.sport === 'NHL').length],
    ['NCAAB', 'NCAAB', allPlays.filter(p => p.sport === 'NCAAB').length],
  ];
  document.getElementById('sport-hub-tabs').innerHTML = sportDefs.map(([k, lbl, cnt]) =>
    `<button class="sp-btn ${k===CUR_BV_SPORT?'active':''}" onclick="setBvSport('${k}')">${lbl} <span style="opacity:.7;">(${cnt})</span></button>`
  ).join('');

  // Populate Day filter dropdown with Today / Tomorrow / Weekday labels
  const dateSel = document.getElementById('bv-date');
  const sportFilteredBase = [...allPlays].filter(p => _matchesSport(p, CUR_BV_SPORT));
  if (dateSel) {
    const prevDate = dateSel.value || 'ALL';
    const countsByDate = {};
    sportFilteredBase.forEach(p => {
      const d = String(p.event_date || '').slice(0, 10);
      if (d) countsByDate[d] = (countsByDate[d] || 0) + 1;
    });
    const dates = Object.keys(countsByDate).sort();
    const nowEt = new Date(Date.now() - 5 * 3600 * 1000);
    const todayStr = nowEt.toISOString().slice(0, 10);
    const tmrwStr = new Date(nowEt.getTime() + 86400 * 1000).toISOString().slice(0, 10);
    const fmtDayLbl = d => {
      const dtObj = new Date(d + 'T12:00:00Z');
      const wd = isNaN(dtObj.getTime()) ? '' : dtObj.toLocaleDateString('en-US', { weekday: 'short', timeZone: 'UTC' });
      const mmdd = d.slice(5).replace('-', '/');
      if (d === todayStr) return `Today (${mmdd})`;
      if (d === tmrwStr) return `Tomorrow (${mmdd})`;
      return `${wd} ${mmdd}`;
    };
    dateSel.innerHTML = `<option value="ALL">All Days (${sportFilteredBase.length})</option>` +
      dates.map(d => `<option value="${d}">${fmtDayLbl(d)} (${countsByDate[d]})</option>`).join('');
    dateSel.value = (prevDate !== 'ALL' && countsByDate[prevDate]) ? prevDate : 'ALL';
  }
  const dateFilter = dateSel ? dateSel.value : 'ALL';

  const sortF = document.getElementById('bv-sort')?.value || 'edge';
  const searchQ = (document.getElementById('bv-search')?.value || '').trim().toLowerCase();
  const style = document.getElementById('slate-style')?.value || 'maker';
  const showMaker = (style === 'maker');
  const showSplit = (style === 'split');
  document.getElementById('col-px-hdr').textContent = showMaker ? 'Maker Bid ($0)' : (showSplit ? '50/50 Avg' : 'Ask + Net Fee');
  if (edgeHdr) {
    const pxMode = showMaker ? 'vs Bid' : (showSplit ? 'vs Split' : 'vs Ask');
    edgeHdr.textContent = isBooks ? `Book Edge (${pxMode})` : `Model Edge (${pxMode})`;
  }

  // Strictly pure Model % on Model Plays (ZERO sportsbook blending); strictly Book Fair % on Pinnacle Edge
  const _fairFor = p => isBooks
    ? Number(p.book_fair_prob || p.combined_prob || 0.5)
    : Number(p.raw_model_prob || p.model_prob || p.combined_prob || 0.5);
  const _pxFor = p => {
    const ask = Number(p.price_paid || 0.5);
    const net = Number(p.net_effective_cost || p.effective_cost || ask);
    const mkr = Number(p.maker_bid_price || ask);
    return showMaker ? mkr : (showSplit ? 0.5 * mkr + 0.5 * net : net);
  };

  let list = sportFilteredBase;
  if (dateFilter && dateFilter !== 'ALL') {
    list = list.filter(p => String(p.event_date || '').slice(0, 10) === dateFilter);
  }
  if (searchQ) {
    list = list.filter(p => `${p.selection||''} ${p.matchup||''} ${p.sport||''} ${p.book_label||''} ${p.pregame_notes||''}`.toLowerCase().includes(searchQ));
  }
  list.sort((a, b) => {
    if (sortF === 'pinnacle') {
      const pa = Number(a.pinnacle_prob ?? a.sharp_prob ?? 0) - _pxFor(a);
      const pb = Number(b.pinnacle_prob ?? b.sharp_prob ?? 0) - _pxFor(b);
      return pb - pa;
    }
    if (sortF === 'maker') {
      const ma = _fairFor(a) - Number(a.maker_bid_price || a.price_paid || 0.5);
      const mb = _fairFor(b) - Number(b.maker_bid_price || b.price_paid || 0.5);
      return mb - ma;
    }
    if (sortF === 'date') {
      const dCmp = String(a.event_date||'9').localeCompare(String(b.event_date||'9'));
      if (dCmp !== 0) return dCmp;
      const tCmp = String(a.start_time||'9').localeCompare(String(b.start_time||'9'));
      if (tCmp !== 0) return tCmp;
    }
    if (isBooks) return (b.has_pinnacle?1:0) - (a.has_pinnacle?1:0) || (_fairFor(b) - _pxFor(b)) - (_fairFor(a) - _pxFor(a));
    return (_fairFor(b) - _pxFor(b)) - (_fairFor(a) - _pxFor(a));
  });

  LAST_VISIBLE = list;
  const shown = list.slice(0, BOARD_LIMIT);

  document.getElementById('picks-list').innerHTML = shown.map(p => {
    const inSlip = SELECTED_SLUGS.has(p.market_slug);
    const askPx = Number(p.price_paid || 0.5);
    const effPx = Number(p.effective_cost || askPx);
    const netEffPx = Number(p.net_effective_cost || effPx);
    const netFeeC = Number(p.net_fee_cents != null ? p.net_fee_cents : (effPx - askPx) * 100);
    const mkrPx = Number(p.maker_bid_price || askPx);
    const splitPx = 0.5 * mkrPx + 0.5 * netEffPx;
    const rebPct = Number(p.api_rebate_pct || 0);
    const execPx = showMaker ? mkrPx : (showSplit ? splitPx : netEffPx);
    const pxMain = showMaker ? `${(mkrPx*100).toFixed(1)}&cent;` : (showSplit ? `${(splitPx*100).toFixed(1)}&cent;` : `${(netEffPx*100).toFixed(1)}&cent;`);
    const pxSub = showMaker
      ? `Ask ${(askPx*100).toFixed(1)}c (+${netFeeC.toFixed(2)}c net)`
      : (showSplit
          ? `50% ${(askPx*100).toFixed(1)}c / 50% ${(mkrPx*100).toFixed(1)}c`
          : `Ask ${(askPx*100).toFixed(1)}c + ${netFeeC.toFixed(2)}c${rebPct>0?' net':''}`);
    const fairP = _fairFor(p);
    // Exact Model Edge = Pure Model Probability - Active Bid/Take Price (in percentage points / cents per $1 contract)
    const edgeProbPts = (fairP - execPx) * 100;
    const roiPct = execPx > 0 ? ((fairP - execPx) / execPx) * 100 : 0;
    const mkrEdgePts = (fairP - mkrPx) * 100;
    const tkrEdgePts = (fairP - netEffPx) * 100;
    const fillP = p.maker_fill_prob != null ? Number(p.maker_fill_prob) : null;
    const fillPctTxt = fillP != null ? `${Math.round(fillP * 100)}%` : '';
    const fillAdjRoi = fillP != null ? (fillP * (mkrPx > 0 ? ((fairP - mkrPx) / mkrPx) * 100 : 0)) : null;
    const evMain = edgeProbPts;
    const evAlt = showMaker
      ? (fillP != null
          ? `~${fillPctTxt} fill &bull; E[ROI] ${fmtPct(fillAdjRoi)} &bull; Tkr ${tkrEdgePts>=0?'+':''}${tkrEdgePts.toFixed(1)}%`
          : `ROI ${fmtPct(roiPct)} &bull; Tkr ${tkrEdgePts>=0?'+':''}${tkrEdgePts.toFixed(1)}%`)
      : (fillP != null
          ? `ROI ${fmtPct(roiPct)} &bull; Mkr ${mkrEdgePts>=0?'+':''}${mkrEdgePts.toFixed(1)}% (~${fillPctTxt} fill)`
          : `ROI ${fmtPct(roiPct)} &bull; Mkr ${mkrEdgePts>=0?'+':''}${mkrEdgePts.toFixed(1)}%`);
    const fairSub = isBooks
      ? (p.has_pinnacle && p.pinnacle_quote_str
          ? `Pin ${escHtml(p.pinnacle_quote_str)} &bull; Fair ${probToAmerican(fairP)}`
          : `Non-Pin (${escHtml(p.book_label || 'Book')}) &bull; Fair ${probToAmerican(fairP)}`)
      : `Pure Model &bull; Fair ${probToAmerican(fairP)}`;

    // Column 5: Separate unblended Pinnacle/Sharp Edge = Sharp Implied % - Active Bid/Take Price
    let col5Html = '';
    if (isBooks) {
      const edgeC = (fairP - execPx) * 100;
      const revArb = showMaker ? p.reverse_maker_arb_cents : p.reverse_arb_edge_cents;
      const revSub = (revArb != null && Number(revArb) > 0)
        ? `<span class="pos">REV ARB +${Number(revArb).toFixed(1)}c</span>`
        : (showMaker ? 'vs Maker' : (rebPct>0 ? 'vs Net Ask' : 'vs Ask+Fee'));
      col5Html = `<div class="pk-cell">
        <div class="pk-big ${edgeC>=0?'pos':'neg'}">${edgeC>=0?'+':''}${edgeC.toFixed(1)}&cent;</div>
        <div class="pk-tiny">${revSub}</div>
      </div>`;
    } else if (p.pinnacle_prob != null) {
      const pinP = Number(p.pinnacle_prob);
      const pinEdgePts = (pinP - execPx) * 100;
      const pSrc = p.pinnacle_source === 'Pinnacle' ? 'Pin' : 'Shp';
      const pQ = p.pinnacle_quote_str ? ` (${escHtml(p.pinnacle_quote_str)})` : '';
      col5Html = `<div class="pk-cell">
        <div class="pk-big ${pinEdgePts>=0?'pos':'neg'}">${pinEdgePts>=0?'+':''}${pinEdgePts.toFixed(1)}%</div>
        <div class="pk-tiny">${pSrc} ${(pinP*100).toFixed(1)}%${pQ}</div>
      </div>`;
    } else if (p.sharp_prob != null) {
      const shpP = Number(p.sharp_prob);
      const shpEdgePts = (shpP - execPx) * 100;
      col5Html = `<div class="pk-cell">
        <div class="pk-big ${shpEdgePts>=0?'pos':'neg'}">${shpEdgePts>=0?'+':''}${shpEdgePts.toFixed(1)}%</div>
        <div class="pk-tiny" style="white-space:nowrap;">Shp ${(shpP*100).toFixed(1)}%</div>
      </div>`;
    } else {
      col5Html = `<div class="pk-cell"><div class="pk-big" style="color:var(--dim);">&mdash;</div><div class="pk-tiny">No Pin line</div></div>`;
    }

    const execTag = p.exec_tag || '';
    const execCls = execTag === 'TAKE NOW' ? 'b-ap' : (execTag === 'SPLIT 50/50' ? 'b-a' : (execTag === 'LOW FILL' ? 'b-inj' : 'b-sharp'));
    const execBadge = execTag
      ? `<span class="badge ${execCls}" title="${escHtml(p.exec_reason||'')}">${escHtml(execTag)}</span>`
      : '';
    const thinAskBadge = p.thin_ask_warning
      ? `<span class="badge b-inj" title="Best ask has less than $75 available — may walk the book on market/IOC orders">THIN ASK</span>`
      : '';
    const kpBadge = (!isBooks && p.kenpom_used) ? `<span class="badge b-sharp" title="Blended with 2026-27 KenPom D1 ratings">KenPom</span>` : '';
    const heldTag = p.held_position ? `<span class="badge b-ap">HELD</span>` : '';
    const revArbTag = (isBooks && p.reverse_arb_edge_cents != null && Number(p.reverse_arb_edge_cents) > 0)
      ? `<span class="badge b-ap" title="Polymarket Ask+Fee beats Pinnacle's raw opposite/reverse line outright">REV ARB</span>`
      : '';
    const extraTag = isBooks
      ? `<span class="badge ${p.has_pinnacle?'b-gold':'b-spt'}">${escHtml(p.book_label || 'Book')}</span> ${execBadge} ${thinAskBadge} ${revArbTag}`
      : `${kpBadge} ${execBadge} ${thinAskBadge} ${p.lineup_check ? `<span class="badge b-inj" title="Model differs >12% from PM mid — verify lineup/injury">Check Lineup</span>` : ''}`;
    const projTxt = !isBooks && p.proj_score ? (String(p.proj_score).startsWith('Proj ') ? p.proj_score : 'Sim ' + p.proj_score) : '';
    const _fmtK = (v) => v >= 1000 ? `$${(v/1000).toFixed(1)}k` : `$${Math.round(v)}`;
    const volPart = p.market_volume_usd != null ? `Vol ${_fmtK(Number(p.market_volume_usd))}` : (p.top3_book_depth_usd > 0 ? `Depth ${_fmtK(Number(p.top3_book_depth_usd))}` : '');
    const askSzPart = p.top_ask_usd != null ? `Ask ${_fmtK(Number(p.top_ask_usd))}` : '';
    const fillPart = fillP != null ? `<span class="${fillP < 0.35 ? 'neg' : (fillP < 0.55 ? 'warn' : 'pos')}">~${fillPctTxt} mkr fill</span>` : '';
    const bookBits = [volPart, askSzPart, fillPart].filter(Boolean).join(' &bull; ');
    const bookTxt = bookBits ? ` &bull; ${bookBits}` : '';
    const dispTxt = (isBooks && p.book_dispersion_pct != null && Number(p.book_dispersion_pct) > 0) ? ` &bull; Disp ${Number(p.book_dispersion_pct).toFixed(1)}%` : '';
    const btnHtml = `<button class="bet-btn ${inSlip?'added':''}" onclick="toggleSlip('${p.market_slug}', event)">${inSlip ? '✓ Added' : '+ Bet'}</button>`;
    return `<div class="pick-row ${inSlip?'selected':''}" onclick="openPlayModal('${p.market_slug}')">
      <div class="pk-main">
        <div class="pk-title">${sigPill(p)} <span>${escHtml(cleanSelection(p.selection))}</span> ${extraTag} ${heldTag}</div>
        <div class="pk-sub">${escHtml(p.matchup)} &bull; ${p.sport} &bull; ${(p.event_date||'').slice(5)}${projTxt ? ' &bull; ' + escHtml(projTxt) : ''}${bookTxt}${dispTxt}</div>
        ${!isBooks && p.pregame_notes ? `<div class="pk-intel">${escHtml(p.pregame_notes)}</div>` : ''}
      </div>
      <div class="pk-cell">
        <div class="pk-big blue">${pxMain}</div>
        <div class="pk-tiny">${pxSub}</div>
      </div>
      <div class="pk-cell">
        <div class="pk-big">${(fairP*100).toFixed(1)}%</div>
        <div class="pk-tiny">${fairSub}</div>
      </div>
      <div class="pk-cell">
        <div class="pk-big ${evMain>=0?'pos':'neg'}">${fmtPct(evMain)}</div>
        <div class="pk-tiny">${evAlt}</div>
      </div>
      ${col5Html}
      <div>${btnHtml}</div>
    </div>`;
  }).join('') || (isBooks
    ? '<div style="padding:28px;text-align:center;color:var(--muted);">No Pinnacle / sharp mispricings found for this filter. Click <b>&#8635; Scan Pinnacle</b> above to refresh live lines.</div>'
    : '<div style="padding:28px;text-align:center;color:var(--muted);">No model plays match this filter. Try switching to All or clearing search.</div>');

  const sm = document.getElementById('show-more-bar');
  if (list.length > shown.length) {
    sm.classList.remove('hidden');
    sm.innerHTML = `<span>Showing top <b>${shown.length}</b> of <b>${list.length}</b> plays</span>
      <div class="qbtns"><button class="qbtn" onclick="showMorePlays(8)">Show 8 More</button><button class="qbtn" onclick="showMorePlays(999)">Show All (${list.length})</button></div>`;
  } else sm.classList.add('hidden');

  renderBetSlip();
}

function openPlayModal(slug) {
  const p = _getPlayBySlug(slug);
  if (!p) return;
  const isBook = p.source === 'book_edge';
  const mkrPx = Number(p.maker_bid_price || p.price_paid || 0.5);
  const askPx = Number(p.price_paid || 0.5);
  const eff = Number(p.effective_cost || askPx);
  const netEff = Number(p.net_effective_cost || eff);
  const feeC = Number(p.gross_fee_cents != null ? p.gross_fee_cents : (eff - askPx) * 100);
  const netFeeC = Number(p.net_fee_cents != null ? p.net_fee_cents : feeC);
  const netTkrEv = Number(p.net_taker_ev_pct != null ? p.net_taker_ev_pct : (p.fee_adj_ev_pct || 0));
  const rebPct = Number(p.api_rebate_pct || 0);
  const recStyle = p.exec_style || 'split';
  const fairP = isBook ? Number(p.book_fair_prob || p.combined_prob || 0.5) : Number(p.raw_model_prob || p.model_prob || p.combined_prob || 0.5);
  const netAskEdgePts = (fairP - netEff) * 100;
  const netAskRoi = netEff > 0 ? ((fairP - netEff) / netEff) * 100 : 0;
  const grossAskRoi = eff > 0 ? ((fairP - eff) / eff) * 100 : 0;
  const mkrEdgePts = (fairP - mkrPx) * 100;
  const mkrRoi = mkrPx > 0 ? ((fairP - mkrPx) / mkrPx) * 100 : 0;
  const fillP = p.maker_fill_prob != null ? Number(p.maker_fill_prob) : null;
  const fillAdjRoi = fillP != null ? (fillP * mkrRoi) : null;
  const acctOk = Boolean(DATA?.account?.connected);
  const initPx = recStyle === 'ioc' ? askPx : (recStyle === 'split' ? (0.5 * askPx + 0.5 * mkrPx) : mkrPx);
  const qty = Math.max(1, Math.floor(75 / Math.max(0.01, initPx)));
  document.getElementById('m-badges').innerHTML = `${sigPill(p)} <span class="badge b-spt">${p.sport} &bull; ${p.market_type||''}</span>${isBook ? ' <span class="badge b-sharp">ZERO MODEL</span>' : ' <span class="badge b-mod">PURE MODEL</span>'}${p.exec_tag ? ` <span class="badge ${p.exec_tag==='TAKE NOW'?'b-ap':(p.exec_tag==='SPLIT 50/50'?'b-a':(p.exec_tag==='LOW FILL'?'b-inj':'b-sharp'))}">${escHtml(p.exec_tag)}</span>` : ''}`;
  document.getElementById('m-title').textContent = `${cleanSelection(p.selection)} — ${p.matchup}`;
  document.getElementById('m-sub').textContent = `Checked ${p.snapshot_utc||''} • ${p.side==='YES'?'bestAsk (YES)':'1 − bestBid (NO)'} • ${p.market_slug}`;
  const orderBox = acctOk ? `<div class="m-box" style="border-color:rgba(34,197,94,0.4);display:grid;gap:8px;">
    <div class="bar-row"><b class="pos">Quick Single Order</b><span class="sub">${DATA.trading_armed?'Live Armed':'Dry-Run'}</span></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
      <label style="font-size:11.5px;">Price $ <input id="so-px" type="number" step="${p.tick||0.01}" min="0.01" max="0.99" value="${(recStyle==='ioc'?askPx:mkrPx).toFixed(2)}" style="width:72px;"/></label>
      <label style="font-size:11.5px;">Qty <input id="so-qty" type="number" step="1" min="1" value="${qty}" style="width:70px;"/></label>
      <select id="so-style">
        <option value="split"${recStyle==='split'?' selected':''}>Split 50/50 (IOC + $0 Maker)</option>
        <option value="maker"${recStyle==='maker'?' selected':''}>Maker ($0 fee)</option>
        <option value="ioc"${recStyle==='ioc'?' selected':''}>Instant (IOC${rebPct>0?' • '+rebPct+'% Rebate':''})</option>
      </select>
      <button class="btn-primary" style="margin-left:auto;padding:7px 12px;" onclick="previewSingleOrder('${p.market_slug}','${p.side}')">Preview &rarr;</button>
    </div></div>` : '';
  const uncTxt = (!isBook && p.model_uncertainty != null)
    ? ` &bull; &plusmn;${(Number(p.model_uncertainty)*100).toFixed(1)}%${p.prob_edge_pos != null ? ` (P(+edge) ${(Number(p.prob_edge_pos)*100).toFixed(0)}%)` : ''}`
    : '';
  const fairSub = isBook
    ? `${p.pinnacle_quote_str ? 'Raw Pin ' + escHtml(p.pinnacle_quote_str) : escHtml(p.book_label || 'Pinnacle')}${p.consensus_prob!=null && p.has_pinnacle ? ' • Consensus ' + (p.consensus_prob*100).toFixed(1) + '%' : ''}`
    : `${escHtml(p.model_version || 'Prediction Model')}${uncTxt}`;
  const execBox = p.exec_tag
    ? `<div class="m-box" style="border-color:${p.exec_tag==='TAKE NOW'?'rgba(34,197,94,0.45)':(p.exec_tag==='SPLIT 50/50'?'rgba(56,189,248,0.45)':(p.exec_tag==='LOW FILL'?'rgba(239,68,68,0.5)':'rgba(99,102,241,0.45)'))};">
         <b>Smart Execution Advisor: <span class="${p.exec_tag==='TAKE NOW'?'pos':(p.exec_tag==='SPLIT 50/50'?'blue':(p.exec_tag==='LOW FILL'?'neg':'warn'))}">${escHtml(p.exec_tag)}</span></b>
         <div style="color:var(--muted);margin-top:4px;">${escHtml(p.exec_reason||'')}</div>
       </div>`
    : '';
  const revBox = (isBook && p.pinnacle_quote_str)
    ? `<div class="m-box" style="border-color:rgba(56,189,248,0.35);"><b>Raw Two-Way Pinnacle Line &amp; Reverse Check:</b>
       <div style="color:var(--muted);margin-top:4px;">Pinnacle Raw: <b>${escHtml(p.pinnacle_quote_str)}</b> &bull; Power-Devigged Fair: <b>${(fairP*100).toFixed(1)}% (${probToAmerican(fairP)})</b>${p.pinnacle_reverse_arb_ceiling!=null ? ` &bull; Reverse-Line Arb Ceiling: <b>${(Number(p.pinnacle_reverse_arb_ceiling)*100).toFixed(1)}c</b> (${p.reverse_arb_edge_cents>0?'<span class="pos">BEATS REVERSE +'+Number(p.reverse_arb_edge_cents).toFixed(1)+'c</span>':'Taker '+Number(p.reverse_arb_edge_cents||0).toFixed(1)+'c'})` : ''}</div></div>`
    : '';
  const pinBox = (!isBook && p.pinnacle_prob != null)
    ? `<div class="m-box" style="border-color:rgba(234,179,8,0.35);"><b>Separate ${escHtml(p.pinnacle_source||'Pinnacle')} Check (Not Blended Into Model EV):</b>
       <div style="color:var(--muted);margin-top:4px;">${escHtml(p.pinnacle_source||'Pinnacle')}${p.pinnacle_quote_str ? ' Raw <b>' + escHtml(p.pinnacle_quote_str) + '</b> &rarr;' : ''} Fair <b>${(Number(p.pinnacle_prob)*100).toFixed(1)}%</b> (${probToAmerican(Number(p.pinnacle_prob))}) &bull; Pin Edge vs Bid <b class="${((Number(p.pinnacle_prob)-mkrPx)*100)>=0?'pos':'neg'}">${fmtPct((Number(p.pinnacle_prob)-mkrPx)*100)}</b> &bull; vs Ask <b class="${((Number(p.pinnacle_prob)-netEff)*100)>=0?'pos':'neg'}">${fmtPct((Number(p.pinnacle_prob)-netEff)*100)}</b></div></div>`
    : '';
  const volLine = p.market_volume_usd != null ? `Vol <b>$${Math.round(Number(p.market_volume_usd)).toLocaleString()}</b>` : `Depth <b>$${Math.round(p.top3_book_depth_usd||0).toLocaleString()}</b>`;
  const oiLine = p.open_interest_usd != null ? ` &bull; OI $${Math.round(Number(p.open_interest_usd)).toLocaleString()}` : '';
  const askSzLine = p.top_ask_usd != null ? `Best Ask <b>$${Math.round(Number(p.top_ask_usd)).toLocaleString()}</b>` : `Top-3 $${Math.round(p.top3_book_depth_usd||0).toLocaleString()}`;
  const qLine = p.is_front_of_queue ? '#1 Queue ($0 ahead)' : (p.effective_queue_ahead_usd != null ? `Queue $${Math.round(Number(p.effective_queue_ahead_usd)).toLocaleString()}` : '');
  document.getElementById('m-body').innerHTML = `
    ${execBox}
    <div class="m-box"><b>${isBook ? 'Pinnacle vs. Polymarket Edge (No Model):' : 'Pure Model Edge Math:'}</b><div style="color:var(--muted);margin-top:4px;">${escHtml(p.reason||'')}${!isBook && p.proj_score?' Sim: '+p.proj_score+'.':''}</div></div>
    ${revBox}
    ${pinBox}
    ${!isBook && p.pregame_notes ? `<div class="m-box" style="border-color:rgba(56,189,248,0.35);"><b>Live Pre-Game Intel:</b><div style="margin-top:3px;">${escHtml(p.pregame_notes)}</div></div>` : ''}
    <div class="m-grid">
      <div class="m-box"><div class="kpi-l">${isBook ? 'Pinnacle / Book Fair' : 'Pure Model %'}</div><div class="kpi-v pos" style="font-size:18px;">${(fairP*100).toFixed(1)}%</div><div class="kpi-s">${fairSub} (${probToAmerican(fairP)})</div></div>
      <div class="m-box"><div class="kpi-l">Ask + Net API Fee (${rebPct}% Rebate)</div><div class="kpi-v" style="font-size:18px;">${(netEff*100).toFixed(2)}c</div><div class="kpi-s">Model Edge <b class="${netAskEdgePts>=0?'pos':'neg'}">${fmtPct(netAskEdgePts)}</b> (${fmtPct(netAskRoi)} ROI &bull; ${netFeeC.toFixed(2)}c net / ${feeC.toFixed(2)}c gross &rarr; ${fmtPct(grossAskRoi)} gross ROI)</div></div>
      <div class="m-box"><div class="kpi-l">Maker Bid ($0 Fee)</div><div class="kpi-v blue" style="font-size:18px;">${(mkrPx*100).toFixed(1)}c</div><div class="kpi-s">Raw <b class="${mkrEdgePts>=0?'pos':'neg'}">${fmtPct(mkrEdgePts)}</b> (${fmtPct(mkrRoi)} ROI)${fillP!=null ? ` &bull; <b class="${fillP<0.35?'neg':(fillP<0.55?'warn':'pos')}">~${Math.round(fillP*100)}% fill</b> &rarr; E[ROI] <b>${fmtPct(fillAdjRoi)}</b>` : ''}</div></div>
      <div class="m-box"><div class="kpi-l">Order Book &amp; Volume (${escHtml(p.book_quality||'BOOK')})</div><div class="kpi-v" style="font-size:18px;">${p.market_volume_usd!=null ? '$'+Math.round(Number(p.market_volume_usd)).toLocaleString() : '$'+Math.round(p.top3_book_depth_usd||0).toLocaleString()}</div><div class="kpi-s">${volLine}${oiLine} &bull; ${askSzLine}${qLine ? ' &bull; '+qLine : ''} &bull; Spread ${Number(p.spread_cents||0).toFixed(1)}c</div></div>
    </div>
    ${orderBox}`;
  document.getElementById('modal-bg').classList.remove('hidden');
}
function closeModal() { document.getElementById('modal-bg').classList.add('hidden'); }
function closeOrderModal() { document.getElementById('order-modal-bg').classList.add('hidden'); }

async function _postCustomOrdersPreview(items, orderStyle, heading, btnEl) {
  const prev = btnEl ? btnEl.textContent : '';
  if (btnEl) { btnEl.disabled = true; btnEl.textContent = `Previewing ${items.length} order(s)...`; }
  try {
    const r = await fetch('/api/order/preview-custom', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ items, order_style: orderStyle }) });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Preview error: ' + (data.error || r.statusText)); return; }
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, heading);
  } catch (err) { alert('Preview failed: ' + err); }
  finally { if (btnEl) btnEl.textContent = prev; renderBetSlip(); }
}

async function previewStraightSlip() {
  const selected = _getSelectedPlays();
  const style = document.getElementById('slate-style')?.value || 'maker';
  const btn = document.getElementById('btn-preview-straight');
  if (selected.length) {
    const items = selected.map(p => ({ market_slug:p.market_slug, side:p.side, stake_usd:Number(CUSTOM_STAKES[p.market_slug]||0), selection:p.selection, sport:p.sport, matchup:p.matchup })).filter(x => x.stake_usd >= 0.5);
    if (!items.length) { alert('Enter a stake >= $1.'); return; }
    await _postCustomOrdersPreview(items, style, `Bet Slip Preview (${items.length} Bets${style==='split'?' • Split 50/50':''})`, btn);
    return;
  }
  const cleanVis = LAST_VISIBLE.filter(p => p.signal_rank > 0).slice(0, BOARD_LIMIT);
  if (!cleanVis.length) return;
  if (style === 'split') {
    const budget = _getAvailBudget();
    const minBet = Math.max(10, _getMinBetUsd());
    const nPlays = Math.max(1, Math.min(cleanVis.length, 6, Math.floor(budget / minBet)));
    const each = Math.round((budget / nPlays) * 100) / 100;
    const items = cleanVis.slice(0, nPlays).map(p => ({ market_slug:p.market_slug, side:p.side, stake_usd:each, selection:p.selection, sport:p.sport, matchup:p.matchup }));
    await _postCustomOrdersPreview(items, 'split', `Top ${nPlays} ${_sportName(CUR_BV_SPORT)} Plays (Split 50/50)`, btn);
    return;
  }
  if (btn) { btn.disabled = true; btn.textContent = 'Previewing...'; }
  try {
    const r = await fetch('/api/order/preview-slate', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ budget_usd:_getAvailBudget(), order_style:style, sizing_strategy:'ev_weighted', selected_slugs:cleanVis.map(p=>p.market_slug), max_single_pct:25, max_per_game_pct:40, min_play_usd:_getMinBetUsd(), skip_existing:true }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Preview error: ' + (data.error || r.statusText)); return; }
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, `Top ${_sportName(CUR_BV_SPORT)} Plays Preview`);
  } catch (err) { alert('Preview failed: ' + err); }
  finally { renderBetSlip(); }
}

async function previewParlayAsStraight() {
  const legs = _getSelectedPlays().slice(0, 6); if (legs.length < 2) return;
  const stake = Math.max(2, parseFloat(document.getElementById('parlay-stake')?.value) || 50);
  const each = Math.round((stake / legs.length) * 100) / 100;
  await _postCustomOrdersPreview(legs.map(l => ({ market_slug:l.market_slug, side:l.side, stake_usd:each, selection:l.selection, sport:l.sport, matchup:l.matchup })), 'maker', `${legs.length} Parlay Legs ($0-Fee Makers)`, document.getElementById('btn-parlay-straight'));
}

async function previewRRAsStraight() {
  const legs = _getSelectedPlays().slice(0, 6); if (legs.length < 3) return;
  const tot = _getRRCombos(legs).length * Math.max(1, parseFloat(document.getElementById('rr-stake')?.value) || 25);
  const each = Math.round((tot / legs.length) * 100) / 100;
  await _postCustomOrdersPreview(legs.map(l => ({ market_slug:l.market_slug, side:l.side, stake_usd:each, selection:l.selection, sport:l.sport, matchup:l.matchup })), 'maker', `${legs.length} Round Robin Legs ($0-Fee Makers)`, document.getElementById('btn-rr-straight'));
}

async function previewPriceLadder() {
  const p = _getPlayBySlug(document.getElementById('lad-play')?.value || ''); if (!p) return;
  const btn = document.getElementById('btn-lad-price');
  const rungs = parseInt(document.getElementById('lad-rungs')?.value || '4', 10);
  if (btn) { btn.disabled = true; btn.textContent = `Previewing ${rungs} rungs...`; }
  try {
    const r = await fetch('/api/order/preview-ladder', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ market_slug:p.market_slug, side:p.side, budget_usd:parseFloat(document.getElementById('lad-budget')?.value)||150, rungs, step_ticks:parseInt(document.getElementById('lad-step')?.value||'1',10), weight_curve:document.getElementById('lad-curve')?.value||'front', selection:p.selection, sport:p.sport, matchup:p.matchup }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Ladder error: ' + (data.error || r.statusText)); return; }
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, `Maker Entry Ladder (${rungs} Rungs)`);
  } catch (err) { alert('Ladder failed: ' + err); }
  finally { renderLadderTool(); }
}

async function previewPropLadder() {
  const grp = PROP_LADDER_GROUPS.find(g => g.key === (document.getElementById('lad-prop-group')?.value || '')); if (!grp) return;
  const budget = Math.max(10, parseFloat(document.getElementById('lad-prop-budget')?.value) || 150);
  const curve = document.getElementById('lad-prop-curve')?.value || 'front';
  const n = grp.rungs.length;
  const ws = grp.rungs.map((_, i) => curve === 'equal' ? 1 : (curve === 'back' ? i + 1 : n - i));
  const wSum = ws.reduce((a, b) => a + b, 0);
  await _postCustomOrdersPreview(grp.rungs.map((r, i) => ({ market_slug:r.market_slug, side:r.side, stake_usd:Math.round((budget*(ws[i]/wSum))*100)/100, selection:r.selection, sport:r.sport, matchup:r.matchup })), 'maker', `Prop Ladder: ${grp.player} ${grp.stat}`, document.getElementById('btn-lad-prop'));
}

async function _requestComboQuotes(tickets, heading, btnEl) {
  const prev = btnEl ? btnEl.textContent : '';
  if (btnEl) { btnEl.disabled = true; btnEl.textContent = `Quoting ${tickets.length} combo(s)...`; }
  try {
    const r = await fetch('/api/combo/quote', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ tickets }) });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Combo quote error: ' + (data.error || r.statusText)); return; }
    CUR_COMBO_QUOTE = data;
    renderComboQuoteModal(data, heading);
  } catch (err) { alert('Combo RFQ failed: ' + err); }
  finally { if (btnEl) btnEl.textContent = prev; renderBetSlip(); }
}

async function requestParlayQuote() {
  const legs = _getSelectedPlays().slice(0, 6); if (legs.length < 2) return;
  const stake = Math.max(1, parseFloat(document.getElementById('parlay-stake')?.value) || 50);
  await _requestComboQuotes([{ label:`${legs.length}-Leg Parlay: ` + legs.map(l=>cleanSelection(l.selection)).join(' + '), legs:legs.map(l=>({ market_slug:l.market_slug, side:l.side, selection:cleanSelection(l.selection) })), stake_usd:stake }], `Live ${legs.length}-Leg Parlay Quote`, document.getElementById('btn-parlay-rfq'));
}

async function requestRoundRobinQuotes() {
  const legs = _getSelectedPlays().slice(0, 6); if (legs.length < 3) return;
  const combos = _getRRCombos(legs); if (!combos.length || combos.length > 10) return;
  const stk = Math.max(1, parseFloat(document.getElementById('rr-stake')?.value) || 25);
  await _requestComboQuotes(combos.map((c, i) => ({ label:`RR #${i+1}: ` + c.map(l=>cleanSelection(l.selection)).join(' + '), legs:c.map(l=>({ market_slug:l.market_slug, side:l.side, selection:cleanSelection(l.selection) })), stake_usd:stk })), `Live Round Robin Quotes (${combos.length})`, document.getElementById('btn-rr-rfq'));
}

function renderComboQuoteModal(data, heading) {
  const quoted = data.quoted || [], unq = data.unquoted || [], armed = Boolean(data.trading_armed);
  document.getElementById('om-title').textContent = heading;
  document.getElementById('om-sub').textContent = `${quoted.length} live RFQ quote(s) • Valid ~${data.expires_in_sec||30}s • Fees: https://docs.polymarket.us/fees.md`;
  const rows = quoted.map(q => `<tr><td><b>${escHtml(q.label||q.combo_id)}</b><div class="sub">${q.combo_id}</div></td><td class="num"><b>$${q.buy_price_str}</b></td><td class="num">${Number(q.contracts||0).toFixed(1)}</td><td class="num">$${Number(q.stake_usd||0).toFixed(2)}</td><td class="num pos"><b>$${Number(q.payout_usd||0).toFixed(2)}</b> (${Number(q.multiplier||0).toFixed(1)}x)</td></tr>`).join('');
  const unqHtml = unq.length ? `<div class="m-box"><b class="warn">Not Quoted (${unq.length}):</b><div class="sub" style="margin-top:4px;">${unq.map(u=>`&bull; ${escHtml(u.label)}: ${escHtml(u.reason||'No MM quote')}`).join('<br/>')}</div></div>` : '';
  const actHtml = !quoted.length
    ? `<div class="m-box"><b class="warn">No active Market-Maker quote returned.</b> You can still place these legs as $0-fee Straight Maker orders.</div>`
    : `<div class="m-box bar-row" style="border-color:${armed?'rgba(34,197,94,0.45)':'rgba(245,158,11,0.45)'};">
        <div><b>Total Stake: $${Number(data.total_stake_usd||0).toFixed(2)}</b> &rarr; <b class="pos">Est. Payout: $${Number(data.total_est_payout_usd||0).toFixed(2)}</b><div class="sub">${armed?'Executes ONCE (no auto-retry).':'Dry-run mode.'}</div></div>
        <button id="btn-confirm-combo" class="${armed?'btn-live':'btn-dry'}" onclick="acceptQuotedCombos()">${armed?`Confirm &amp; Accept ${quoted.length} Combo(s)`:`Simulate (${quoted.length})`}</button>
      </div>`;
  document.getElementById('om-body').innerHTML = `${quoted.length?`<div class="scroll"><table><thead><tr><th>Combo</th><th class="num">Quote</th><th class="num">Qty</th><th class="num">Stake</th><th class="num">Payout</th></tr></thead><tbody>${rows}</tbody></table></div>`:''}${unqHtml}${actHtml}<div id="om-results"></div>`;
  document.getElementById('order-modal-bg').classList.remove('hidden');
}

async function acceptQuotedCombos() {
  if (!CUR_COMBO_QUOTE?.combo_token) return;
  const armed = Boolean(CUR_COMBO_QUOTE.trading_armed);
  if (armed && !window.confirm(`Accept ${(CUR_COMBO_QUOTE.quoted||[]).length} LIVE Combo quote(s) for $${Number(CUR_COMBO_QUOTE.total_stake_usd||0).toFixed(2)}?`)) return;
  const btn = document.getElementById('btn-confirm-combo'); if (btn) { btn.disabled = true; btn.textContent = 'Submitting...'; }
  const tok = CUR_COMBO_QUOTE.combo_token; CUR_COMBO_QUOTE.combo_token = null;
  try {
    const r = await fetch('/api/combo/accept', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ combo_token:tok, confirm_live:true }) });
    const res = await r.json();
    if (!r.ok || !res.ok) { document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${escHtml(res.error||r.statusText)}</div>`; return; }
    document.getElementById('om-results').innerHTML = `<div class="m-box"><b>Results:</b><table><tbody>${(res.results||[]).map(x=>`<tr><td><b>${escHtml(x.label||x.combo_id)}</b></td><td><span class="badge ${x.submitted?'b-ap':'b-inj'}">${x.mode}</span></td><td class="sub">${x.submitted?(x.quote_status||'ACCEPTED')+' • '+(x.order_id||''):escHtml(x.reason||'')}</td></tr>`).join('')}</tbody></table></div>`;
    refresh();
  } catch (err) { document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${err}</div>`; }
}

async function previewSingleOrder(slug, side) {
  const p = _getPlayBySlug(slug) || {};
  const style = document.getElementById('so-style').value || 'maker';
  const pxVal = parseFloat(document.getElementById('so-px').value) || Number(p.price_paid || 0.5);
  const qtyVal = parseFloat(document.getElementById('so-qty').value) || 1;
  try {
    if (style === 'split') {
      const stakeUsd = Math.max(2, Math.round(pxVal * qtyVal * 100) / 100);
      const r = await fetch('/api/order/preview-custom', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({ items:[{ market_slug:slug, side, stake_usd:stakeUsd, selection:p.selection||slug, sport:p.sport||'', matchup:p.matchup||'' }], order_style:'split' }),
      });
      const data = await r.json();
      if (!r.ok || !data.ok) { alert('Split preview rejected: ' + (data.error || r.statusText)); return; }
      closeModal(); CUR_PREVIEW = data; renderOrderPreviewModal(data, 'Split 50/50 Preview (IOC + $0 Maker)');
      return;
    }
    const r = await fetch('/api/order/preview', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ market_slug:slug, side, price_paid:String(document.getElementById('so-px').value), quantity:qtyVal, order_style:style, selection:p.selection||slug, sport:p.sport||'', matchup:p.matchup||'' }) });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Preview rejected: ' + (data.error || r.statusText)); return; }
    closeModal(); CUR_PREVIEW = data; renderOrderPreviewModal(data, 'Single Order Preview');
  } catch (err) { alert('Preview failed: ' + err); }
}

function renderOrderPreviewModal(data, heading) {
  const orders = data.orders || [], skipped = data.skipped || [], armed = Boolean(data.trading_armed);
  document.getElementById('om-title').textContent = heading;
  document.getElementById('om-sub').textContent = `${orders.length} order(s) • Avail $${Number(data.buying_power||0).toFixed(2)} • Valid ${data.expires_in_sec||120}s • Fees: https://docs.polymarket.us/fees.md`;
  const rows = orders.map(o => `<tr><td><b>${escHtml(cleanSelection(o.selection||o.market_slug))}</b><div class="sub">${o.market_slug}</div></td><td>${o.side}</td><td class="num"><b>$${o.price_paid_str}</b></td><td class="num">${o.quantity}</td><td>${o.post_only?'<span class="badge b-ap">MAKER $0</span>':'<span class="badge b-a">IOC</span>'}</td><td class="num"><b>$${Number(o.max_total_cost||o.max_cost_before_fees||0).toFixed(2)}</b></td></tr>`).join('');
  const skHtml = skipped.length ? `<div class="m-box"><b class="warn">Skipped (${skipped.length}):</b><div class="sub" style="margin-top:4px;">${skipped.map(s=>`&bull; ${escHtml(cleanSelection(s.selection||s.market_slug))}: ${escHtml(s.reason)}`).join('<br/>')}</div></div>` : '';
  const gFee = Number(data.total_max_gross_fee || 0);
  const rebPct = Number(data.api_rebate_pct != null ? data.api_rebate_pct : 70);
  const nFee = data.est_net_fee_after_rebate != null ? Number(data.est_net_fee_after_rebate) : (gFee * (1 - rebPct / 100));
  const feeTxt = gFee > 0 && rebPct > 0
    ? `(Gross Fee $${gFee.toFixed(2)} &bull; Est. Net ~$${nFee.toFixed(2)} w/ ${rebPct}% API rebate)`
    : `(Fee $${gFee.toFixed(2)})`;
  const actHtml = !orders.length
    ? `<div class="m-box"><b class="warn">No eligible orders passed live checks.</b></div>`
    : `<div class="m-box bar-row" style="border-color:${armed?'rgba(34,197,94,0.45)':'rgba(245,158,11,0.45)'};">
        <div><b>Total Max Cost: $${Number(data.total_max_cost||0).toFixed(2)}</b> <span class="sub">${feeTxt}</span><div class="sub">${armed?'LIVE ARMED — submits real orders ONCE (no auto-retry).':'DRY-RUN MODE — simulates only.'}</div></div>
        <button id="btn-confirm-submit" class="${armed?'btn-live':'btn-dry'}" onclick="submitPreviewedOrders()">${armed?`Confirm &amp; Place ${orders.length} Order(s)`:`Simulate (${orders.length})`}</button>
      </div>`;
  document.getElementById('om-body').innerHTML = `${orders.length?`<div class="scroll"><table><thead><tr><th>Bet</th><th>Side</th><th class="num">Price</th><th class="num">Qty</th><th>Type</th><th class="num">Max Cost</th></tr></thead><tbody>${rows}</tbody></table></div>`:''}${skHtml}${actHtml}<div id="om-results"></div>`;
  document.getElementById('order-modal-bg').classList.remove('hidden');
}

async function submitPreviewedOrders() {
  if (!CUR_PREVIEW?.preview_token) return;
  const armed = Boolean(CUR_PREVIEW.trading_armed);
  if (armed && !window.confirm(`Submit ${CUR_PREVIEW.orders.length} LIVE order(s) totaling up to $${Number(CUR_PREVIEW.total_max_cost||0).toFixed(2)}?`)) return;
  const btn = document.getElementById('btn-confirm-submit'); if (btn) { btn.disabled = true; btn.textContent = 'Submitting...'; }
  const tok = CUR_PREVIEW.preview_token; CUR_PREVIEW.preview_token = null;
  try {
    const r = await fetch('/api/order/submit', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ preview_token:tok, confirm_live:true }) });
    const res = await r.json();
    if (!r.ok || !res.ok) { document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${escHtml(res.error||r.statusText)}</div>`; return; }
    document.getElementById('om-results').innerHTML = `<div class="m-box"><b>Execution Results:</b><table><tbody>${(res.results||[]).map(x => {
      const st = x.status || {};
      const detail = x.submitted ? `${st.state||'SUBMITTED'} • Filled ${st.cumQuantity ?? 0} • Leaves ${st.leavesQuantity ?? '-'}` : escHtml(x.reason||'');
      return `<tr><td><b>${escHtml(cleanSelection(x.selection||x.market_slug))}</b></td><td>${x.quantity} @ $${x.price_paid_str}</td><td><span class="badge ${x.submitted?'b-ap':'b-inj'}">${x.mode}</span></td><td class="sub">${detail}</td></tr>`;
    }).join('')}</tbody></table></div>`;
    refresh();
  } catch (err) { document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${err}. Refresh My Account before retrying.</div>`; }
}

async function cancelOpenOrder(orderId, marketSlug) {
  const armed = Boolean(DATA?.trading_armed);
  if (!window.confirm(`${armed?'CANCEL LIVE':'Simulate cancel of'} order ${orderId}?`)) return;
  const r = await fetch('/api/order/cancel', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ order_id:orderId, market_slug:marketSlug, confirm_live:true }) });
  const data = await r.json();
  if (!r.ok || !data.ok) { alert('Cancel failed: ' + (data.error||r.statusText)); return; }
  refresh();
}

function logit(p) { const c = Math.min(1-1e-6, Math.max(1e-6, p)); return Math.log(c/(1-c)); }
function sigmoid(x) { return 1/(1+Math.exp(-x)); }
function runCalc() {
  const mod = parseFloat(document.getElementById('c-mod').value)/100;
  const shp = parseFloat(document.getElementById('c-shp').value)/100;
  const ask = parseFloat(document.getElementById('c-ask').value)/100;
  document.getElementById('c-mod-v').textContent = (mod*100).toFixed(1)+'%';
  document.getElementById('c-shp-v').textContent = (shp*100).toFixed(1)+'%';
  document.getElementById('c-ask-v').textContent = (ask*100).toFixed(1)+'c';
  const fee = 0.0695 * ask * (1 - ask);
  const eff = Math.min(0.999, ask + fee);
  const mkr = Math.max(0.01, ask - 0.01);
  const modTkr = ((mod / eff) - 1) * 100, modMkr = ((mod / mkr) - 1) * 100;
  const bkTkr = ((shp / eff) - 1) * 100, bkMkr = ((shp / mkr) - 1) * 100;
  document.getElementById('c-res').innerHTML =
    `<div>Effective Ask+Fee: <b>${(eff*100).toFixed(2)}c</b> (+${(fee*100).toFixed(2)}c fee)</div>` +
    `<div>Model Edge: <b class="${modTkr>=0?'pos':'neg'}">${fmtPct(modTkr)}</b> Taker &bull; <b class="${modMkr>=0?'pos':'neg'}">${fmtPct(modMkr)}</b> Maker ($0)</div>` +
    `<div>Book Scanner Edge: <b class="${bkTkr>=0?'pos':'neg'}">${fmtPct(bkTkr)}</b> Taker &bull; <b class="${bkMkr>=0?'pos':'neg'}">${fmtPct(bkMkr)}</b> Maker ($0)</div>`;
}

function renderRecord(d) {
  const c = d.clean_tiers || d.overall || {};
  const lr = (d.learning_clean && d.learning_clean.ready) ? d.learning_clean : (d.learning || {});
  const w = c.wins ?? 0, l = c.losses ?? 0;
  document.getElementById('kpis').innerHTML = [
    ['All-Time Record (Unique)', `${w}W&ndash;${l}L`, `${c.win_rate_pct ?? 'n/a'}% win (exp ${c.exp_win_rate_pct ?? 'n/a'}%) &bull; ${c.settled || 0} plays`],
    ['All-Time Maker ($0 Fee) ROI', `<span class="${cls(c.maker_roi_pct)}">${fmtPct(c.maker_roi_pct)}</span>`, `${fmt$(c.maker_pnl_usd)} across ${c.settled || 0} graded`],
    ['All-Time Instant Fill ROI', `<span class="${cls(c.taker_roi_pct)}">${fmtPct(c.taker_roi_pct)}</span>`, `${fmt$(c.taker_pnl_usd)} after taker fees`],
    ['Closing Line Value', `<span class="${cls(c.mean_clv_cents)}">${c.mean_clv_cents!=null?(c.mean_clv_cents>=0?'+':'')+c.mean_clv_cents.toFixed(2)+'c':'n/a'}</span>`, lr.ready ? `Brier ${lr.model_brier.toFixed(4)} vs ${lr.market_brier.toFixed(4)}` : `Beat close ${c.beat_close_pct ?? 'n/a'}%`],
  ].map(([lbl,v,s]) => `<div class="kpi"><div class="kpi-l">${lbl}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`).join('');

  const curve = d.equity_curve || [];
  const svg = document.getElementById('eq-chart');
  if (curve.length < 2) {
    svg.innerHTML = `<text x="350" y="115" text-anchor="middle" fill="#94a3b8" font-size="13">Waiting for graded plays...</text>`;
  } else {
    const mKey = curve[0].clean_maker_cum != null ? 'clean_maker_cum' : 'maker_cum';
    const vals = curve.flatMap(p => [p[mKey], p.clean_taker_cum, 0]);
    const mn = Math.min(...vals)-5, mx = Math.max(...vals)+5, W=700, H=220, pad=34;
    const x = i => pad + (i/(curve.length-1))*(W-2*pad);
    const y = v => H - pad - ((v-mn)/Math.max(1,mx-mn))*(H-2*pad);
    const path = k => curve.map((p,i)=>`${i===0?'M':'L'}${x(i).toFixed(1)},${y(p[k]).toFixed(1)}`).join(' ');
    svg.innerHTML = `<line x1="${pad}" y1="${y(0).toFixed(1)}" x2="${W-pad}" y2="${y(0).toFixed(1)}" stroke="#334155" stroke-dasharray="4 4"/>
      <path d="${path(mKey)}" fill="none" stroke="#22c55e" stroke-width="2.4"/>
      <path d="${path('clean_taker_cum')}" fill="none" stroke="#38bdf8" stroke-width="2.2"/>`;
  }

  document.getElementById('recs').innerHTML = (d.recommendations||[]).map(r =>
    `<div class="rec ${r.severity}"><div class="rec-t">${escHtml(r.title)}</div><div class="rec-d">${escHtml(r.detail)}</div></div>`
  ).join('') || '<div class="sub">All models calibrated cleanly.</div>';

  const pendList = [...(d.best_value_bets || [])].sort((a, b) =>
    String(a.event_date || '9').localeCompare(String(b.event_date || '9')) || String(a.sport || '').localeCompare(String(b.sport || ''))
  );
  const pCnt = document.getElementById('pend-grade-cnt');
  if (pCnt) pCnt.textContent = pendList.length;
  const pTbl = document.getElementById('pending-grade-tbl');
  if (pTbl) {
    pTbl.innerHTML = pendList.length
      ? `<thead><tr><th>Date</th><th>Sport</th><th>Matchup</th><th>Play</th><th class="num">Maker / Ask</th><th class="num">Model %</th><th class="num">Model Edge (vs Bid)</th></tr></thead><tbody>` +
        pendList.map(p => {
          const mkr = Number(p.maker_bid_price || p.price_paid || 0.5);
          const ask = Number(p.price_paid || 0.5);
          const fair = Number(p.raw_model_prob || p.model_prob || p.combined_prob || 0.5);
          const edgePts = (fair - mkr) * 100;
          return `<tr>
            <td>${escHtml(String(p.event_date || '').slice(5))}</td>
            <td><span class="badge b-spt">${escHtml(p.sport || '')}</span></td>
            <td>${escHtml(p.matchup || '')}</td>
            <td><b>${escHtml(cleanSelection(p.selection))}</b> ${p.kenpom_used ? '<span class="badge b-sharp">KenPom</span>' : ''}</td>
            <td class="num"><span class="blue">${(mkr*100).toFixed(1)}c</span> / ${(ask*100).toFixed(1)}c</td>
            <td class="num">${(fair*100).toFixed(1)}%</td>
            <td class="num pos"><b>${edgePts>=0?'+':''}${edgePts.toFixed(1)}%</b></td>
          </tr>`;
        }).join('') + `</tbody>`
      : `<tbody><tr><td style="color:var(--muted);padding:12px;">No pending plays queued for grading right now.</td></tr></tbody>`;
  }

  renderGradedHistory();
  renderBreakdown(CUR_BREAK);
  const cfgTbl = document.getElementById('cfg-tbl');
  if (cfgTbl) {
    cfgTbl.innerHTML = `<thead><tr><th>Model</th><th>Sport</th><th class="num">Min EV</th></tr></thead>
      <tbody>${(d.model_configs||[]).map(x=>`<tr><td><b>${x.model_version}</b></td><td>${x.sport}</td><td class="num">${x.min_ev_pct??'-'}%</td></tr>`).join('')}</tbody>`;
  }
}

function renderGradedHistory() {
  const all = (DATA && DATA.graded_plays)
    ? DATA.graded_plays
    : ((DATA && DATA.recent_settled) ? DATA.recent_settled.filter(t => t.confidence_tier !== 'CHECK INJURY') : []);
  const dtSel = document.getElementById('gr-date');
  const dates = [...new Set(all.map(t => String(t.event_date || '').slice(0, 10)).filter(Boolean))].sort().reverse();
  const latestDate = dates[0] || '';
  if (dtSel) {
    const prev = dtSel.value || 'LATEST';
    dtSel.innerHTML = `<option value="LATEST">Latest Day${latestDate ? ' (' + latestDate + ')' : ''}</option><option value="ALL">All Dates (${dates.length})</option>` +
      dates.map(dt => `<option value="${dt}">${dt}</option>`).join('');
    if ([...dtSel.options].some(o => o.value === prev)) dtSel.value = prev;
  }
  const dtFilter = dtSel ? dtSel.value : 'LATEST';
  const spFilter = document.getElementById('gr-sport')?.value || 'ALL';

  const shown = all.filter(t => {
    const dt = String(t.event_date || '').slice(0, 10);
    if (dtFilter === 'LATEST' && latestDate && dt !== latestDate) return false;
    if (dtFilter !== 'LATEST' && dtFilter !== 'ALL' && dt !== dtFilter) return false;
    if (spFilter !== 'ALL' && String(t.sport || '').toUpperCase() !== spFilter) return false;
    return true;
  });

  const w = shown.filter(t => t.status === 'WON').length;
  const l = shown.length - w;
  const wr = shown.length ? (100 * w / shown.length).toFixed(1) : '0.0';
  const staked = shown.reduce((a, t) => a + Number(t.paper_stake_usd || 0), 0);
  const tPnl = shown.reduce((a, t) => a + Number(t.paper_pnl_usd || 0), 0);
  const mPnl = shown.reduce((a, t) => a + Number(t.maker_paper_pnl_usd != null ? t.maker_paper_pnl_usd : (t.paper_pnl_usd || 0)), 0);
  const mRoi = staked > 0 ? (100 * mPnl / staked) : 0;
  const tRoi = staked > 0 ? (100 * tPnl / staked) : 0;
  const scopeLabel = dtFilter === 'ALL'
    ? 'All Dates'
    : (dtFilter === 'LATEST' ? (latestDate || 'Latest Day') : dtFilter);

  const sumEl = document.getElementById('gr-summary');
  if (sumEl) {
    sumEl.innerHTML = `
      <span class="pill ${w>=l?'live':''}">${escHtml(scopeLabel)}:&nbsp;<b>${w}W&ndash;${l}L</b>&nbsp;(${wr}%)</span>
      <span class="pill">Maker ($0 fee): <b class="${cls(mPnl)}" style="margin-left:4px;">${fmtPct(mRoi)} (${fmt$(mPnl)})</b></span>
      <span class="pill">Instant Fill: <b class="${cls(tPnl)}" style="margin-left:4px;">${fmtPct(tRoi)} (${fmt$(tPnl)})</b></span>`;
  }

  const tbl = document.getElementById('graded-hist-tbl');
  if (tbl) {
    tbl.innerHTML = `<thead><tr><th>Date</th><th>Sport</th><th>Matchup</th><th>Play</th><th class="num">Mkr / Ask</th><th class="num">Fair</th><th>Final</th><th>Result</th><th class="num">Maker Return</th></tr></thead>
      <tbody>${shown.map(t => {
        const matchup = (t.away_team && t.home_team) ? `${t.away_team} @ ${t.home_team}` : (t.event_slug || '');
        const ask = Number(t.price_paid || 0) * 100;
        const mkr = Number(t.maker_bid_price != null ? t.maker_bid_price : (t.price_paid || 0)) * 100;
        const fair = Number(t.blended_prob || 0) * 100;
        const fin = t.final_score || (t.actual_away_score != null ? `${Math.round(t.actual_away_score)}-${Math.round(t.actual_home_score)}` : (t.actual_stat != null ? `Stat ${t.actual_stat}` : '-'));
        const mp = t.maker_paper_pnl_usd != null ? t.maker_paper_pnl_usd : t.paper_pnl_usd;
        return `<tr>
          <td>${(t.event_date||'').slice(5)}</td>
          <td><span class="badge b-spt">${escHtml(t.sport||'')}</span></td>
          <td>${escHtml(matchup)}</td>
          <td><b>${escHtml(cleanSelection(t.selection))}</b></td>
          <td class="num"><span class="blue">${mkr.toFixed(0)}c</span> / ${ask.toFixed(0)}c</td>
          <td class="num">${fair.toFixed(0)}%</td>
          <td>${escHtml(String(fin))}</td>
          <td><span class="badge ${t.status==='WON'?'b-ap':'b-inj'}">${t.status}</span></td>
          <td class="num ${cls(mp)}"><b>${fmt$(mp)}</b></td>
        </tr>`;
      }).join('') || '<tr><td colspan="9" style="color:var(--muted);padding:16px;text-align:center;">No graded plays match this filter.</td></tr>'}</tbody>`;
  }
}

function renderBreakdown(key) {
  CUR_BREAK = key;
  const rows = Object.entries(DATA[key] || {}).map(([k, s]) => `<tr>
    <td><b>${escHtml(k)}</b></td><td class="num">${s.wins??0}W&ndash;${s.losses??0}L</td>
    <td class="num">${s.win_rate_pct??'-'}% <span class="sub">(${s.exp_win_rate_pct??'-'}%)</span></td>
    <td class="num ${cls(s.maker_roi_pct)}">${fmtPct(s.maker_roi_pct)} <span class="sub">(${fmt$(s.maker_pnl_usd)})</span></td>
    <td class="num ${cls(s.taker_roi_pct)}">${fmtPct(s.taker_roi_pct)} <span class="sub">(${fmt$(s.taker_pnl_usd)})</span></td>
    <td class="num ${cls(s.mean_clv_cents)}">${s.mean_clv_cents!=null?(s.mean_clv_cents>=0?'+':'')+s.mean_clv_cents.toFixed(1)+'c':'-'}</td>
  </tr>`).join('');
  document.getElementById('break-tbl').innerHTML = `<thead><tr><th>Bucket</th><th class="num">W&ndash;L</th><th class="num">Win% (Exp)</th><th class="num">Maker ($0 Fee)</th><th class="num">Instant Fill</th><th class="num">CLV</th></tr></thead><tbody>${rows}</tbody>`;
}

function switchBreak(key, btn) {
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderBreakdown(key);
}

function setMmUniverse(u, btn) {
  CUR_MM_UNIV = u;
  document.querySelectorAll('#mm-univ-tabs .sp-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderMarketMaker();
}

function renderMarketMaker() {
  const mm = (DATA && DATA.market_maker) ? DATA.market_maker : {};
  const allQuotes = Array.isArray(mm.quotes) ? mm.quotes : [];
  const cntEl = document.getElementById('mm-cnt');
  if (cntEl) cntEl.textContent = allQuotes.length;

  const metaEl = document.getElementById('mm-meta-txt');
  const ws = mm.ws_status || {};
  if (metaEl) {
    const wsTxt = ws.connected
      ? `WS LIVE (${ws.l2_books_live||0} L2 • ${(ws.total_trades_seen||0).toLocaleString()} trades)`
      : (ws.l2_books_live ? `WS Cached (${ws.l2_books_live} L2)` : 'WS Standby');
    const wallTxt = (mm.wall_blocked_count || 0) > 0 ? ` • Anti-Wall filtered ${mm.wall_blocked_count}` : '';
    metaEl.textContent = mm.generated_utc
      ? `${wsTxt} • Scanned ${(mm.candidates_scanned||0).toLocaleString()} mkts • ${mm.books_verified||0} L2 verified${wallTxt} • ${String(mm.generated_utc).slice(11,16)} UTC`
      : `${wsTxt} • No Maker scan yet — click Scan Maker Books.`;
  }

  // 1. Shadow MM Live Scoreboard + Hostile Go/No-Go Stress Test KPIs
  const sh = mm.shadow_summary || {};
  const hs = sh.hostile_stress || {};
  const fd = sh.fill_diagnostics || {};
  const kpiEl = document.getElementById('mm-shadow-kpis');
  if (kpiEl) {
    const mk = sh.avg_markout_cents;
    const sc = sh.avg_spread_captured_cents;
    const vText = hs.verdict === 'PASS'
      ? `<span class="pos">PASS</span>`
      : (hs.verdict === 'FAIL' ? `<span class="neg">FAIL</span>` : `<span class="warn">WAIT (${hs.n_fills||0}/${hs.min_fills_required||15})</span>`);
    const wsFillNote = fd.ws_queue_verified_fills ? ` • ${fd.ws_queue_verified_fills} WS-queue` : '';
    kpiEl.innerHTML = [
      ['Shadow Quotes', `${sh.open_quotes ?? 0} Open`, `${sh.total_posted ?? 0} posted • ${sh.filled_quotes ?? 0} filled (${Number(sh.fill_rate_pct||0).toFixed(1)}%)${wsFillNote}`],
      ['2-Sided Round-Trips', `${sh.matched_round_trips ?? 0} Matched`, `Locked spread ${fmt$(sh.locked_round_trip_pnl_usd ?? 0)}`],
      ['Spread vs. Markout', `${sc!=null ? '+'+Number(sc).toFixed(1)+'c' : 'n/a'} <span class="sub">/</span> <span class="${cls(mk)}">${mk!=null ? (mk>=0?'+':'')+Number(mk).toFixed(1)+'c' : 'n/a'}</span>`, `Net/ct: ${fd.net_edge_per_contract_cents!=null ? (fd.net_edge_per_contract_cents>=0?'+':'')+Number(fd.net_edge_per_contract_cents).toFixed(2)+'c' : 'n/a'}`],
      ['Raw Shadow PnL', `<span class="${cls(sh.total_shadow_pnl_usd)}">${fmt$(sh.total_shadow_pnl_usd ?? 0)}</span>`, `$0 rewards • Realized ${fmt$(sh.realized_pnl_usd ?? 0)}`],
      ['Hostile Go/No-Go', vText, `2x adverse + -0.5c: ${fmt$(hs.hostile_pnl_usd ?? 0)}`],
      ['Live Stream & Shield', ws.connected ? `<span class="pos">WS LIVE</span>` : `<span class="blue">${sh.toxic_pulls_avoided ?? 0} Pulls</span>`, `${ws.l2_books_live ?? 0} L2 • ${sh.toxic_pulls_avoided ?? 0} toxic pulls • ${sh.hysteresis_holds ?? 0} holds`],
    ].map(([l,v,s]) => `<div class="kpi"><div class="kpi-l">${l}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
  }

  // 1b. Correlated Factor Exposure Strip (TEAM:* / CONF:* / EVENT:*)
  const facBar = document.getElementById('mm-factor-bar');
  const factors = Array.isArray(mm.factor_exposure) ? mm.factor_exposure : [];
  if (facBar) {
    if (factors.length) {
      facBar.classList.remove('hidden');
      facBar.innerHTML = `<div class="bar-row" style="gap:8px;">
        <b style="font-size:12px;white-space:nowrap;">Correlated Portfolio Factor Risk (&minus;&lambda;<sub>C</sub>C<sub>t</sub> Active):</b>
        <div style="display:flex;gap:7px;flex-wrap:wrap;flex:1;">
          ${factors.slice(0, 6).map(f => {
            const cCls = f.risk_level === 'HIGH' ? 'b-inj' : (f.risk_level === 'MED' ? 'b-gold' : 'b-spt');
            const dir = Number(f.net_usd) >= 0 ? 'LONG' : 'SHORT';
            return `<span class="badge ${cCls}" title="Correlated skew automatically shades quotes on all ${escHtml(f.factor)} markets">${escHtml(f.factor)}: ${dir} $${Math.round(Math.abs(Number(f.net_usd||0))).toLocaleString()} (${f.positions_count} pos)</span>`;
          }).join('')}
        </div>
      </div>`;
    } else {
      facBar.classList.add('hidden');
    }
  }

  // 2. Filter quotes
  const modeF = document.getElementById('mm-mode')?.value || 'ALL';
  const maxTox = parseInt(document.getElementById('mm-tox')?.value || '50', 10);
  const ladderMode = document.getElementById('mm-ladder-mode')?.value || '2level';
  const qStr = (document.getElementById('mm-search')?.value || '').trim().toLowerCase();
  const legUsd = Math.max(10, parseFloat(document.getElementById('mm-leg-usd')?.value || '50') || 50);

  const filtered = allQuotes.filter(q => {
    if (CUR_MM_UNIV !== 'ALL' && q.universe !== CUR_MM_UNIV) return false;
    if (modeF !== 'ALL' && q.strategy_type !== modeF) return false;
    if (Number(q.toxicity_score || 0) > maxTox) return false;
    if (qStr) {
      const hay = `${q.question||''} ${q.event_title||''} ${q.sport||''} ${q.market_slug||''}`.toLowerCase();
      if (!qStr.split(/\\s+/).every(tok => hay.includes(tok))) return false;
    }
    return true;
  });
  LAST_MM_QUOTES = filtered;

  const acctOk = Boolean(DATA && DATA.account && DATA.account.connected);
  const tbl = document.getElementById('mm-quotes-tbl');
  if (tbl) {
    tbl.innerHTML = `<thead><tr>
      <th>Market &amp; Correlated Risk</th>
      <th>Strategy &amp; Anchor</th>
      <th class="num">YES BBO / L2 Depth</th>
      <th>Suggested $0-Fee Maker Quote(s)</th>
      <th class="num">Fair &amp; Edge</th>
      <th class="num">Toxicity</th>
      <th style="text-align:center;">Action</th>
    </tr></thead><tbody>${filtered.map((q, idx) => {
      const is2 = q.strategy_type === 'TWO_SIDED_SPREAD' && q.two_sided;
      const ts = q.two_sided;
      const dm = q.directional;
      const stratBadge = is2
        ? `<span class="badge b-gold">2-SIDED SPREAD</span>`
        : `<span class="badge b-sharp">DIR MAKER +EV</span>`;
      const univTag = q.universe === 'NFL_PROPS' ? 'NFL Props' : (q.universe === 'FUTURES_AWARDS' ? 'Futures' : q.sport);
      const heldUsd = Number(q.held_net_yes_usd || 0);
      const corrUsd = Number(q.correlated_yes_usd || 0);
      const invBadge = Math.abs(heldUsd) >= 1
        ? `<span class="badge b-ap" title="Direct inventory skew ${Number(q.inventory_skew_cents||0).toFixed(2)}c">HELD ${heldUsd>0?'YES':'NO'} $${Math.round(Math.abs(heldUsd))}</span>`
        : '';
      const corrBadge = Math.abs(corrUsd) >= 50
        ? `<span class="badge b-inj" title="Correlated factor ${escHtml(q.dominant_factor||'')} skew ${Number(q.correlated_skew_cents||0).toFixed(2)}c">CORR ${escHtml(String(q.dominant_factor||'').replace('TEAM:NFL:',''))} $${Math.round(Math.abs(corrUsd))}</span>`
        : '';
      const verBadge = q.book_verified
        ? `<span class="badge ${q.book_source==='WS_L2'?'b-ap':'b-a'}" title="${q.book_source==='WS_L2'?'Real-time WebSocket L2 depth verified':'Live REST /book L2 depth verified'}">${q.book_source==='WS_L2'?'WS L2':'L2'}</span>`
        : '';
      const sweetBadge = (is2 && ts.uncrowded_sweet_spot)
        ? `<span class="badge b-ap" title="Uncrowded 3c+ spread with <=$1,500 queue ahead — ideal for small bankroll">UNCROWDED</span>`
        : (q.wall_blocked ? `<span class="badge b-gold" title="${escHtml(q.wall_block_reason||'Crowded wall filtered from 2-sided quoting')}">WALL-SKIP</span>` : '');
      const rewBadge = q.reward_eligible ? `<span class="badge b-mod" title="Polymarket US sports liquidity-reward market family (excluded from raw PnL)">REWARD</span>` : '';
      const cohBadge = (q.event_overround != null)
        ? `<span class="badge b-spt" title="Joint Sum-to-1 overround across ${q.event_outcomes_count||0} outcomes">Sum ${(Number(q.event_overround)*100).toFixed(1)}%</span>`
        : '';
      const depthTxt = q.total_depth_top3_usd != null
        ? `$${Math.round(q.total_depth_top3_usd).toLocaleString()} &bull; OBI ${(Number(q.obi||0)>=0?'+':'')}${Number(q.obi||0).toFixed(2)}`
        : `Spread ${Number(q.spread_cents||0).toFixed(1)}c`;

      let quoteHtml = '-';
      let edgeHtml = '-';
      const use2L = ladderMode === '2level';
      if (is2) {
        const yPrio = String(ts.yes_queue_priority||'').startsWith('FRONT') ? '#1' : 'Join';
        const nPrio = String(ts.no_queue_priority||'').startsWith('FRONT') ? '#1' : 'Join';
        const yL = Array.isArray(ts.yes_ladder) ? ts.yes_ladder : [];
        const nL = Array.isArray(ts.no_ladder) ? ts.no_ladder : [];
        const ladSub = (use2L && yL.length >= 2 && nL.length >= 2)
          ? `L1(25%): Y ${(yL[0].price*100).toFixed(1)}c / N ${(nL[0].price*100).toFixed(1)}c &bull; L2(75%): Y ${(yL[1].price*100).toFixed(1)}c / N ${(nL[1].price*100).toFixed(1)}c`
          : `Combined ${(ts.combined_cost*100).toFixed(1)}c &bull; $${legUsd}/leg ($0 fee)`;
        quoteHtml = `<div><b class="pos">YES ${(ts.yes_bid_quote*100).toFixed(1)}c</b> <span class="sub">(${yPrio})</span> + <b class="blue">NO ${(ts.no_bid_quote*100).toFixed(1)}c</b> <span class="sub">(${nPrio})</span></div>
          <div class="pk-tiny">${ladSub}</div>`;
        edgeHtml = `<div class="pk-big pos">+${Number(ts.spread_capture_cents||0).toFixed(1)}&cent;</div>
          <div class="pk-tiny">+${Number(ts.round_trip_roi_pct||0).toFixed(1)}% RT &bull; Fair ${(Number(q.p_fair_yes||0.5)*100).toFixed(1)}%</div>`;
      } else if (dm) {
        const prio = String(dm.queue_priority||'').startsWith('FRONT') ? '#1 Queue ($0 ahead)' : (dm.queue_ahead_usd!=null ? `Join ($${Math.round(dm.queue_ahead_usd).toLocaleString()} ahead)` : 'Join Top Bid');
        const qWarn = dm.queue_warning ? ` <span class="badge b-gold">${escHtml(dm.queue_warning)}</span>` : '';
        const dL = Array.isArray(dm.ladder) ? dm.ladder : [];
        const ladSub = (use2L && dL.length >= 2)
          ? `L1(25%): ${(dL[0].price*100).toFixed(1)}c &bull; L2(75%): ${(dL[1].price*100).toFixed(1)}c &bull; r=${(Number(dm.r_side_skewed||0)*100).toFixed(1)}%`
          : `r=${(Number(dm.r_side_skewed||0)*100).toFixed(1)}% &bull; Skew ${Number(q.total_skew_cents||0).toFixed(1)}c`;
        quoteHtml = `<div><b class="blue">${dm.side} @ ${(dm.bid_quote*100).toFixed(1)}c</b> <span class="sub">(${prio})</span>${qWarn}</div>
          <div class="pk-tiny">${ladSub}</div>`;
        edgeHtml = `<div class="pk-big pos">+${Number(dm.maker_ev_pct||0).toFixed(1)}%</div>
          <div class="pk-tiny">+${Number(dm.edge_cents||0).toFixed(1)}c vs Fair ${(Number(dm.p_side_fair||0)*100).toFixed(1)}%</div>`;
      }

      const tox = Number(q.toxicity_score || 0);
      const toxCls = tox >= 70 ? 'b-inj' : (tox >= 40 ? 'b-gold' : 'b-ap');
      const toxSub = (q.toxicity_reasons || []).slice(0,2).join(', ') || 'Clean';
      const btnLabel = is2
        ? (use2L ? `Preview 4 Rungs &rarr;` : `Preview 2 Legs &rarr;`)
        : (use2L ? `Preview 2 Rungs &rarr;` : `Preview Maker &rarr;`);
      const actBtn = acctOk
        ? `<button class="bet-btn" onclick="previewMmQuote(${idx}, this)">${btnLabel}</button>`
        : `<span class="sub">Read-Only</span>`;
      const pinNote = q.pinnacle_quote_str ? ` &bull; Pin ${escHtml(q.pinnacle_quote_str)}` : '';
      const dispNote = Number(q.book_dispersion_pct||0) > 0 ? ` &bull; Disp ${Number(q.book_dispersion_pct).toFixed(1)}%` : '';

      return `<tr>
        <td>
          <div style="font-weight:700;color:#fff;">${escHtml(q.question || q.market_slug)} ${verBadge} ${sweetBadge} ${rewBadge} ${invBadge} ${corrBadge} ${cohBadge}</div>
          <div class="pk-tiny"><span class="badge b-spt">${escHtml(univTag)}</span> &bull; Score <b>${Number(q.mm_score||0).toFixed(0)}</b>${q.minutes_to_start!=null ? ` &bull; Starts in ${Math.round(q.minutes_to_start/60*10)/10}h` : ''}${pinNote}${dispNote}</div>
        </td>
        <td>${stratBadge}<div class="pk-tiny">${escHtml(q.anchor_source||'')}</div></td>
        <td class="num">
          <div><b>${(Number(q.yes_bid||0)*100).toFixed(1)}c / ${(Number(q.yes_ask||0)*100).toFixed(1)}c</b></div>
          <div class="pk-tiny">${depthTxt}</div>
        </td>
        <td>${quoteHtml}</td>
        <td class="num">${edgeHtml}</td>
        <td class="num"><span class="badge ${toxCls}">${tox}</span><div class="pk-tiny">${escHtml(toxSub)}</div></td>
        <td style="text-align:center;min-width:136px;">${actBtn}</td>
      </tr>`;
    }).join('') || `<tr><td colspan="7" style="color:var(--muted);padding:24px;text-align:center;">No Maker quotes match this filter. Click <b>&#8635; Scan Maker Books</b> to scan Games, Alt Lines, NFL Props &amp; Futures.</td></tr>`}</tbody>`;
  }

  // 3. Multi-Horizon Markouts (+5s/+30s/+5m/+30m/+60m/Final) + Go/No-Go Fill Diagnostics
  const mh = sh.markout_horizons || {};
  const fmtMk = v => v == null ? 'n/a' : `<b class="${cls(v)}">${v>=0?'+':''}${Number(v).toFixed(2)}c</b>`;
  const hBar = document.getElementById('mm-horizons-bar');
  if (hBar) {
    const balLabel = fd.bid_ask_balance_label || 'WAIT';
    const balCls = balLabel === 'BALANCED' ? 'pos' : (balLabel === 'BUILDING_SAMPLE' ? 'sub' : 'warn');
    const pickTxt = fd.preceded_by_move_pct != null
      ? `<b class="${Number(fd.preceded_by_move_pct)>45?'neg':'pos'}">${Number(fd.preceded_by_move_pct).toFixed(0)}%</b> (${fd.preceded_by_move_count||0}/${fd.preceded_by_move_tracked||0})`
      : 'tracking via WS';
    const netCt = fd.net_edge_per_contract_cents != null
      ? `<b class="${cls(fd.net_edge_per_contract_cents)}">${fd.net_edge_per_contract_cents>=0?'+':''}${Number(fd.net_edge_per_contract_cents).toFixed(2)}c/ct</b>`
      : 'n/a';
    hBar.innerHTML = `
      <span class="pill">+5s: ${fmtMk(mh.m_5s)}</span>
      <span class="pill">+30s: ${fmtMk(mh.m_30s)}</span>
      <span class="pill">+5m: ${fmtMk(mh.m_5m)}</span>
      <span class="pill">+30m: ${fmtMk(mh.m_30m ?? mh.m_20m)}</span>
      <span class="pill">+60m: ${fmtMk(mh.m_60m)}</span>
      <span class="pill">Final: ${fmtMk(mh.terminal)}</span>
      <span class="pill">Bid/Ask Fills: <b class="${balCls}">Y ${fd.yes_fills??0} / N ${fd.no_fills??0}</b> (${escHtml(balLabel)})</span>
      <span class="pill">Picked-Off Rate: ${pickTxt}</span>
      <span class="pill">Net Edge/Contract: ${netCt}</span>
      <span class="pill">Hostile Stress (${escHtml(hs.verdict||'WAIT')}): Base <b>${fmt$(hs.base_pnl_usd??0)}</b> &rarr; <b class="${cls(hs.hostile_pnl_usd)}">${fmt$(hs.hostile_pnl_usd??0)}</b></span>`;
  }

  const shBadge = document.getElementById('mm-shadow-badge');
  if (shBadge) shBadge.textContent = `${sh.filled_quotes ?? 0} fills (${fd.ws_queue_verified_fills ?? 0} WS-queue) • ${sh.open_quotes ?? 0} open • Stress: ${hs.verdict || 'WAIT'}`;
  const shTbl = document.getElementById('mm-shadow-tbl');
  if (shTbl) {
    const rec = sh.recent_quotes || [];
    shTbl.innerHTML = `<thead><tr><th>Posted</th><th>Strategy</th><th>Market</th><th>Side @ Quote</th><th>Status</th><th class="num">Spread Cap</th><th class="num">Markout (+5s/+30s/+5m)</th><th class="num">Shadow PnL</th></tr></thead>
      <tbody>${rec.map(r => {
        const stCls = r.status==='FILLED'||r.status==='SETTLED' ? 'b-ap' : (r.status==='OPEN' ? 'b-a' : 'b-inj');
        const pnl = r.status==='SETTLED' ? r.settled_pnl_usd : r.unrealized_pnl_usd;
        const hasSub = r.markout_5s_cents != null || r.markout_30s_cents != null || r.markout_5m_cents != null;
        const mSub = hasSub
          ? `<div class="pk-tiny">${r.markout_5s_cents!=null?(r.markout_5s_cents>=0?'+':'')+Number(r.markout_5s_cents).toFixed(1)+'c':'-'} / ${r.markout_30s_cents!=null?(r.markout_30s_cents>=0?'+':'')+Number(r.markout_30s_cents).toFixed(1)+'c':'-'} / ${r.markout_5m_cents!=null?(r.markout_5m_cents>=0?'+':'')+Number(r.markout_5m_cents).toFixed(1)+'c':'-'}</div>`
          : ((r.markout_20m_cents != null || r.markout_60m_cents != null)
              ? `<div class="pk-tiny">20m ${r.markout_20m_cents!=null?(r.markout_20m_cents>=0?'+':'')+Number(r.markout_20m_cents).toFixed(1)+'c':'-'} / 60m ${r.markout_60m_cents!=null?(r.markout_60m_cents>=0?'+':'')+Number(r.markout_60m_cents).toFixed(1)+'c':'-'}</div>`
              : '');
        const flags = [
          r.ws_queue_verified ? '<span class="badge b-ap">WS-Q</span>' : '',
          r.preceded_by_price_move ? '<span class="badge b-inj">PICKED-OFF</span>' : '',
        ].filter(Boolean).join(' ');
        const qInfo = r.status === 'OPEN' && r.remaining_queue_ahead_usd != null
          ? ` • Queue left: $${Math.round(Number(r.remaining_queue_ahead_usd)).toLocaleString()}`
          : '';
        return `<tr>
          <td>${escHtml(String(r.posted_utc||'').slice(5,16).replace('T',' '))}</td>
          <td><span class="badge ${r.strategy_type==='TWO_SIDED_SPREAD'?'b-gold':'b-sharp'}">${r.strategy_type==='TWO_SIDED_SPREAD'?'2-SIDED':'DIR'}</span></td>
          <td><b>${escHtml(String(r.question||r.market_slug||'').slice(0,48))}</b> ${flags}<div class="pk-tiny">${escHtml(r.fill_reason || r.cancel_reason || (r.is_front_of_queue?'#1 Front-of-Queue':'Joined Top Bid'))}${qInfo}</div></td>
          <td><b>${r.side} @ ${(Number(r.quote_price||0)*100).toFixed(1)}c</b> <span class="sub">(${Number(r.contracts||0).toFixed(0)} qty)</span></td>
          <td><span class="badge ${stCls}">${escHtml(r.status||'')}</span></td>
          <td class="num">${r.spread_captured_cents!=null ? '+'+Number(r.spread_captured_cents).toFixed(1)+'c' : '-'}</td>
          <td class="num ${cls(r.markout_cents)}">${r.markout_cents!=null ? (r.markout_cents>=0?'+':'')+Number(r.markout_cents).toFixed(1)+'c' : '-'}${mSub}</td>
          <td class="num ${cls(pnl)}"><b>${pnl!=null ? fmt$(pnl) : '-'}</b></td>
        </tr>`;
      }).join('') || '<tr><td colspan="8" style="color:var(--muted);padding:16px;text-align:center;">Shadow MM simulator starts recording virtual Maker quotes on the first scan.</td></tr>'}</tbody>`;
  }
}

async function previewMmQuote(idx, btnEl) {
  const q = LAST_MM_QUOTES[idx];
  if (!q) return;
  const legUsd = Math.max(10, parseFloat(document.getElementById('mm-leg-usd')?.value || '50') || 50);
  const use2L = (document.getElementById('mm-ladder-mode')?.value || '2level') === '2level';
  const items = [];
  let heading = 'Maker Quote Preview ($0 Fee • Post-Only GTC)';

  const pushSide = (sideLbl, pxStr, ladderArr) => {
    if (use2L && Array.isArray(ladderArr) && ladderArr.length >= 2) {
      ladderArr.forEach(lv => {
        const sUsd = Number((legUsd * (Number(lv.weight_pct || 50) / 100)).toFixed(2));
        if (sUsd >= 1.0) {
          items.push({
            market_slug: q.market_slug,
            side: sideLbl,
            stake_usd: sUsd,
            price_paid: lv.price_str,
            selection: `${q.question} — ${sideLbl} L${lv.level} (${lv.weight_pct}%)`,
            sport: q.sport,
            matchup: q.event_title,
          });
        }
      });
    } else {
      items.push({
        market_slug: q.market_slug,
        side: sideLbl,
        stake_usd: legUsd,
        price_paid: pxStr,
        selection: `${q.question} — ${sideLbl} Maker`,
        sport: q.sport,
        matchup: q.event_title,
      });
    }
  };

  if (q.strategy_type === 'TWO_SIDED_SPREAD' && q.two_sided) {
    pushSide('YES', q.two_sided.yes_bid_str, q.two_sided.yes_ladder);
    pushSide('NO', q.two_sided.no_bid_str, q.two_sided.no_ladder);
    heading = `2-Sided ${use2L?'Ladder ':'Spread '}Preview (+${Number(q.two_sided.spread_capture_cents||0).toFixed(1)}c Capture • $0 Fee)`;
  } else if (q.directional) {
    pushSide(q.directional.side, q.directional.bid_str, q.directional.ladder);
    heading = `Directional Maker ${use2L?'Ladder ':''}Preview (+${Number(q.directional.maker_ev_pct||0).toFixed(1)}% EV • $0 Fee)`;
  }
  if (!items.length) return;
  await _postCustomOrdersPreview(items, 'maker', heading, btnEl);
}

async function triggerMmScan() {
  if (window.__STATIC_OVERVIEW__) return;
  const btn = document.getElementById('btn-scan-mm');
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  btn.textContent = 'Scanning Books...';
  try {
    const r = await fetch('/api/mm/scan', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    const d = await r.json();
    if (!r.ok || !d.ok) {
      btn.textContent = d.cooldown_sec ? `Wait ${d.cooldown_sec}s` : 'Scan Err';
      setTimeout(() => { btn.disabled = false; btn.innerHTML = '&#8635; Scan Maker Books'; }, 2500);
      return;
    }
    if (MM_SCAN_POLL_TIMER) clearInterval(MM_SCAN_POLL_TIMER);
    MM_SCAN_POLL_TIMER = setInterval(async () => {
      try {
        const sr = await fetch('/api/mm/status');
        const sd = await sr.json();
        if (!sd.running) {
          clearInterval(MM_SCAN_POLL_TIMER);
          MM_SCAN_POLL_TIMER = null;
          await refresh();
          btn.disabled = false;
          btn.innerHTML = '&#8635; Scan Maker Books';
        }
      } catch (e) {
        clearInterval(MM_SCAN_POLL_TIMER);
        MM_SCAN_POLL_TIMER = null;
        btn.disabled = false;
        btn.innerHTML = '&#8635; Scan Maker Books';
      }
    }, 2500);
  } catch (err) {
    btn.disabled = false;
    btn.innerHTML = '&#8635; Scan Maker Books';
  }
}

async function refresh() {
  if (window.__STATIC_OVERVIEW__) {
    document.getElementById('btn-refresh-scan')?.classList.add('hidden');
    document.getElementById('mkt-lookup-box')?.classList.add('hidden');
    document.getElementById('btn-scan-mm')?.classList.add('hidden');
  }
  DATA = window.__STATIC_OVERVIEW__ ? window.__STATIC_OVERVIEW__ : await (await fetch('/api/overview')).json();
  document.getElementById('updated-pill').textContent = (DATA.generated_utc || '').slice(11,16) + ' UTC';
  const dp = document.getElementById('daemon-pill');
  const ds = DATA.daemon_status || {};
  if (dp) { dp.textContent = ds.status || 'Active'; dp.className = 'pill ' + (ds.status==='IDLE_WAITING'||ds.status==='RUNNING'?'live':''); }
  renderAccount(DATA.account);
  renderBestValue();
  renderMarketMaker();
  renderRecord(DATA);
  runCalc();
  loadClaude();
}
refresh();
if (!window.__STATIC_OVERVIEW__) setInterval(refresh, 60000);
</script>
</body>
</html>
"""


def make_handler(
    ledger_dir: Path = LEDGER_DIR,
    reports_dir: Path = REPORTS_DIR,
    bot_state_dir: Path = BOT_STATE_DIR,
    configs_dir: Path = CONFIGS_DIR,
    *,
    include_account: bool = False,
    client_factory: Callable[[], Any] | None = None,
    combo_pace_seconds: float = 1.05,
    combo_poll_seconds: float = 3.5,
) -> type[BaseHTTPRequestHandler]:
    preview_lock = threading.Lock()
    preview_store: dict[str, dict[str, Any]] = {}
    combo_store: dict[str, dict[str, Any]] = {}
    refresh_lock = threading.Lock()
    refresh_state: dict[str, Any] = {"running": False, "last_started_ts": 0.0, "last_finished_utc": None, "last_error": None}
    book_scan_state: dict[str, Any] = {"running": False, "last_started_ts": 0.0, "last_finished_utc": None, "last_error": None}
    mm_scan_state: dict[str, Any] = {"running": False, "last_started_ts": 0.0, "last_finished_utc": None, "last_error": None}
    PREVIEW_TTL_SECONDS = 120.0
    COMBO_TTL_SECONDS = 30.0
    REFRESH_COOLDOWN_SECONDS = 60.0
    BOOK_SCAN_COOLDOWN_SECONDS = 25.0
    MM_SCAN_COOLDOWN_SECONDS = 45.0

    def _run_readonly_snapshot_bg() -> None:
        import subprocess
        import sys

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "betting_analyst.daemon_24x7", "--once", "--job", "snapshot"],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=240,
            )
            err = None if proc.returncode == 0 else (proc.stderr.strip()[-300:] or f"exit {proc.returncode}")
        except Exception as exc:
            err = str(exc)
        with refresh_lock:
            refresh_state["running"] = False
            refresh_state["last_finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            refresh_state["last_error"] = err

    def _run_book_edge_scan_bg() -> None:
        err: str | None = None
        try:
            scan_book_edge_all(save_path=reports_dir / "book_edge_latest.json", force_refresh_odds=True)
        except Exception as exc:
            err = str(exc)
        with refresh_lock:
            book_scan_state["running"] = False
            book_scan_state["last_finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            book_scan_state["last_error"] = err

    def _run_mm_scan_bg() -> None:
        err: str | None = None
        try:
            acct_pos = None
            if include_account:
                try:
                    snap = fetch_local_account_readonly()
                    if snap.get("connected"):
                        acct_pos = snap.get("positions")
                except Exception:
                    acct_pos = None
            run_mm_scan(
                account_positions=acct_pos,
                max_book_checks=24,
                book_pause_s=0.30,
                ledger_dir=ledger_dir,
                reports_dir=reports_dir,
                mm_dir=MM_DIR,
                update_shadow=True,
                save=True,
            )
        except Exception as exc:
            err = str(exc)
        with refresh_lock:
            mm_scan_state["running"] = False
            mm_scan_state["last_finished_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            mm_scan_state["last_error"] = err

    def _get_client() -> Any:
        if client_factory is not None:
            return client_factory()
        from betting_analyst.pm_us_trade import build_authenticated_client

        return build_authenticated_client()

    def _prune_previews(now_ts: float) -> None:
        expired = [k for k, v in preview_store.items() if (now_ts - float(v.get("created_ts", 0.0))) > PREVIEW_TTL_SECONDS]
        for k in expired:
            preview_store.pop(k, None)
        expired_c = [k for k, v in combo_store.items() if (now_ts - float(v.get("created_ts", 0.0))) > COMBO_TTL_SECONDS]
        for k in expired_c:
            combo_store.pop(k, None)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0 or length > 262_144:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/overview":
                payload = build_dashboard_payload(
                    ledger_dir,
                    reports_dir,
                    bot_state_dir,
                    configs_dir,
                    include_account=include_account,
                )
                self._send_json(200, payload)
            elif parsed.path == "/api/claude-v1":
                board = reports_dir / "claude_v1_board.json"
                try:
                    self._send_json(200, json.loads(board.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    self._send_json(404, {"ok": False, "error": "claude_v1 board not built yet"})
            elif parsed.path == "/api/market/search":
                qs = parse_qs(parsed.query)
                q = (qs.get("q") or [""])[0]
                sp = (qs.get("sport") or ["ALL"])[0]
                try:
                    res = _search_live_pm_us_markets(q, sport_filter=sp, limit=18)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif parsed.path == "/api/refresh-status":
                with refresh_lock:
                    st = dict(refresh_state)
                self._send_json(200, {"ok": True, **st})
            elif parsed.path == "/api/book-edge/status":
                with refresh_lock:
                    st = dict(book_scan_state)
                self._send_json(200, {"ok": True, **st})
            elif parsed.path == "/api/mm/status":
                with refresh_lock:
                    st = dict(mm_scan_state)
                self._send_json(200, {"ok": True, **st})
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/refresh-scan":
                now_ts = time.time()
                with refresh_lock:
                    if refresh_state["running"]:
                        self._send_json(200, {"ok": True, "status": "running"})
                        return
                    elapsed = now_ts - float(refresh_state.get("last_started_ts") or 0.0)
                    if elapsed < REFRESH_COOLDOWN_SECONDS:
                        rem = max(1, int(REFRESH_COOLDOWN_SECONDS - elapsed))
                        self._send_json(429, {"ok": False, "error": f"Refresh cooldown active ({rem}s).", "cooldown_sec": rem})
                        return
                    refresh_state["running"] = True
                    refresh_state["last_started_ts"] = now_ts
                    refresh_state["last_error"] = None
                threading.Thread(target=_run_readonly_snapshot_bg, daemon=True).start()
                self._send_json(200, {"ok": True, "status": "started"})
                return

            if parsed.path == "/api/book-edge/scan":
                now_ts = time.time()
                with refresh_lock:
                    if book_scan_state["running"]:
                        self._send_json(200, {"ok": True, "status": "running"})
                        return
                    elapsed = now_ts - float(book_scan_state.get("last_started_ts") or 0.0)
                    if elapsed < BOOK_SCAN_COOLDOWN_SECONDS:
                        rem = max(1, int(BOOK_SCAN_COOLDOWN_SECONDS - elapsed))
                        self._send_json(429, {"ok": False, "error": f"Book scan cooldown active ({rem}s).", "cooldown_sec": rem})
                        return
                    book_scan_state["running"] = True
                    book_scan_state["last_started_ts"] = now_ts
                    book_scan_state["last_error"] = None
                threading.Thread(target=_run_book_edge_scan_bg, daemon=True).start()
                self._send_json(200, {"ok": True, "status": "started"})
                return

            if parsed.path == "/api/mm/scan":
                now_ts = time.time()
                with refresh_lock:
                    if mm_scan_state["running"]:
                        self._send_json(200, {"ok": True, "status": "running"})
                        return
                    elapsed = now_ts - float(mm_scan_state.get("last_started_ts") or 0.0)
                    if elapsed < MM_SCAN_COOLDOWN_SECONDS:
                        rem = max(1, int(MM_SCAN_COOLDOWN_SECONDS - elapsed))
                        self._send_json(429, {"ok": False, "error": f"Market Maker scan cooldown active ({rem}s).", "cooldown_sec": rem})
                        return
                    mm_scan_state["running"] = True
                    mm_scan_state["last_started_ts"] = now_ts
                    mm_scan_state["last_error"] = None
                threading.Thread(target=_run_mm_scan_bg, daemon=True).start()
                self._send_json(200, {"ok": True, "status": "started"})
                return

            if not include_account:
                self._send_json(403, {"ok": False, "error": "Order preview/submit endpoints require --with-account mode."})
                return

            try:
                req = self._read_json_body()
            except Exception:
                self._send_json(400, {"ok": False, "error": "Invalid JSON request body."})
                return

            from betting_analyst.pm_us_trade import (
                accept_combo_rfq_quote_gateway,
                cancel_single_order_gateway,
                execute_single_order_gateway,
                prepare_and_preview_custom_orders,
                prepare_and_preview_order,
                prepare_and_preview_price_ladder,
                prepare_and_preview_slate_orders,
                read_account_snapshot,
                request_combo_rfq_quote,
                retrieve_order_status,
            )

            audit_path = ledger_dir / "pm_us_order_audit.jsonl"

            if parsed.path == "/api/order/preview":
                try:
                    slug = str(req.get("market_slug") or "").strip()
                    side = str(req.get("side") or "YES").strip().upper()
                    price_paid_str = str(req.get("price_paid") or "").strip()
                    qty_val = req.get("quantity")
                    style = str(req.get("order_style") or "maker").strip().lower()
                    post_only = style == "maker"
                    tif_code = "GTC" if post_only else "IOC"
                    if not slug or not price_paid_str or qty_val is None:
                        self._send_json(400, {"ok": False, "error": "market_slug, side, price_paid, and quantity are required."})
                        return
                    client = _get_client()
                    prev = prepare_and_preview_order(
                        client=client,
                        market_slug=slug,
                        side=side,
                        action="BUY",
                        price_paid_str=price_paid_str,
                        quantity=float(qty_val),
                        tif_code=tif_code,
                        post_only=post_only,
                        manual_indicator="MANUAL",
                        audit_path=audit_path,
                    )
                    prev["selection"] = str(req.get("selection") or slug)
                    prev["sport"] = str(req.get("sport") or "")
                    prev["matchup"] = str(req.get("matchup") or "")
                    token = uuid.uuid4().hex
                    now_ts = time.time()
                    with preview_lock:
                        _prune_previews(now_ts)
                        preview_store[token] = {"created_ts": now_ts, "orders": [prev]}
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "preview_token": token,
                            "expires_in_sec": int(PREVIEW_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            "order_style": style,
                            "buying_power": prev["buying_power"],
                            "total_max_cost_before_fees": prev["max_cost_before_fees"],
                            "total_max_gross_fee": prev["max_gross_fee"],
                            "total_max_cost": prev["max_total_cost"],
                            "orders": [prev],
                            "skipped": [],
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/preview-custom":
                try:
                    items_raw = req.get("items")
                    if not isinstance(items_raw, list) or not items_raw:
                        self._send_json(400, {"ok": False, "error": "items must be a non-empty list of bets."})
                        return
                    if len(items_raw) > 25:
                        self._send_json(400, {"ok": False, "error": "Maximum 25 custom orders per preview batch."})
                        return
                    style = str(req.get("order_style") or "maker").strip().lower()
                    client = _get_client()
                    batch = prepare_and_preview_custom_orders(
                        client=client,
                        items=items_raw,
                        order_style=style,
                        manual_indicator="MANUAL",
                        audit_path=audit_path,
                    )
                    token = uuid.uuid4().hex if batch.get("orders") else None
                    if token:
                        now_ts = time.time()
                        with preview_lock:
                            _prune_previews(now_ts)
                            preview_store[token] = {"created_ts": now_ts, "orders": batch["orders"]}
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "preview_token": token,
                            "expires_in_sec": int(PREVIEW_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            **batch,
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/preview-ladder":
                try:
                    slug = str(req.get("market_slug") or "").strip()
                    side = str(req.get("side") or "YES").strip().upper()
                    budget_usd = float(req.get("budget_usd") or 0.0)
                    rungs = int(req.get("rungs") or 4)
                    step_ticks = int(req.get("step_ticks") or 1)
                    weight_curve = str(req.get("weight_curve") or "front").strip().lower()
                    if not slug or budget_usd < 2.0:
                        self._send_json(400, {"ok": False, "error": "market_slug and budget_usd >= $2.00 are required."})
                        return
                    client = _get_client()
                    ladder = prepare_and_preview_price_ladder(
                        client=client,
                        market_slug=slug,
                        side=side,
                        budget_usd=budget_usd,
                        rungs=rungs,
                        step_ticks=step_ticks,
                        weight_curve=weight_curve,
                        selection=str(req.get("selection") or slug),
                        sport=str(req.get("sport") or ""),
                        matchup=str(req.get("matchup") or ""),
                        manual_indicator="MANUAL",
                        audit_path=audit_path,
                    )
                    token = uuid.uuid4().hex if ladder.get("orders") else None
                    if token:
                        now_ts = time.time()
                        with preview_lock:
                            _prune_previews(now_ts)
                            preview_store[token] = {"created_ts": now_ts, "orders": ladder["orders"]}
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "preview_token": token,
                            "expires_in_sec": int(PREVIEW_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            **ladder,
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/combo/quote":
                try:
                    tickets_raw = req.get("tickets")
                    if tickets_raw is None and isinstance(req.get("legs"), list):
                        tickets_raw = [
                            {
                                "label": str(req.get("label") or f"{len(req['legs'])}-Leg Parlay"),
                                "legs": req["legs"],
                                "stake_usd": req.get("stake_usd"),
                            }
                        ]
                    if not isinstance(tickets_raw, list) or not tickets_raw:
                        self._send_json(400, {"ok": False, "error": "Provide tickets (or legs + stake_usd) to request Polymarket US Combo RFQ quotes."})
                        return
                    if len(tickets_raw) > 10:
                        self._send_json(400, {"ok": False, "error": "Maximum 10 combo/round-robin tickets per RFQ batch (1 req/sec Polymarket US combo rate limit)."})
                        return

                    client = _get_client()
                    acct = read_account_snapshot(client)
                    buying_power = float(acct.get("buying_power", 0.0) or 0.0)
                    total_req_stake = sum(float(t.get("stake_usd") or 0.0) for t in tickets_raw)
                    if total_req_stake <= 0:
                        self._send_json(400, {"ok": False, "error": "Total combo stake must be > $0."})
                        return
                    if total_req_stake > buying_power + 1e-6:
                        self._send_json(
                            400,
                            {
                                "ok": False,
                                "error": f"Total combo stake (${total_req_stake:.2f}) exceeds available buying power (${buying_power:.2f}).",
                            },
                        )
                        return

                    quoted: list[dict[str, Any]] = []
                    unquoted: list[dict[str, Any]] = []
                    for idx, t in enumerate(tickets_raw):
                        lbl = str(t.get("label") or f"Combo #{idx + 1}")
                        legs = t.get("legs") or []
                        stk = round(float(t.get("stake_usd") or 0.0), 2)
                        if idx > 0 and combo_pace_seconds > 0:
                            time.sleep(combo_pace_seconds)
                        try:
                            q = request_combo_rfq_quote(
                                client=client,
                                legs=legs,
                                stake_usd=stk,
                                poll_seconds=combo_poll_seconds,
                                pace_seconds=combo_pace_seconds,
                                audit_path=audit_path,
                            )
                            q["label"] = lbl
                            if q.get("quoted"):
                                quoted.append(q)
                            else:
                                unquoted.append(q)
                        except Exception as exc:
                            unquoted.append(
                                {
                                    "label": lbl,
                                    "quoted": False,
                                    "stake_usd": stk,
                                    "legs": legs,
                                    "reason": str(exc),
                                }
                            )

                    token = uuid.uuid4().hex if quoted else None
                    if token:
                        now_ts = time.time()
                        with preview_lock:
                            _prune_previews(now_ts)
                            combo_store[token] = {"created_ts": now_ts, "quoted": quoted}

                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "combo_token": token,
                            "expires_in_sec": int(COMBO_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            "buying_power": buying_power,
                            "total_stake_usd": round(sum(float(q.get("stake_usd") or 0.0) for q in quoted), 2),
                            "total_est_payout_usd": round(sum(float(q.get("payout_usd") or 0.0) for q in quoted), 2),
                            "quoted": quoted,
                            "unquoted": unquoted,
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/combo/accept":
                token = str(req.get("combo_token") or "").strip()
                confirm_live = bool(req.get("confirm_live", False))
                if not token:
                    self._send_json(400, {"ok": False, "error": "combo_token is required. Request a live Combo RFQ quote first."})
                    return
                now_ts = time.time()
                with preview_lock:
                    _prune_previews(now_ts)
                    batch = combo_store.pop(token, None)
                if not batch:
                    self._send_json(409, {"ok": False, "error": "Combo quote expired (>30s) or already submitted. Request a fresh live quote."})
                    return

                try:
                    client = _get_client()
                    results: list[dict[str, Any]] = []
                    for q in batch.get("quoted") or []:
                        res = accept_combo_rfq_quote_gateway(
                            client=client,
                            rfq_id=str(q.get("rfq_id") or ""),
                            quote_id=str(q.get("quote_id") or ""),
                            combo_id=str(q.get("combo_id") or ""),
                            stake_usd=float(q.get("stake_usd") or 0.0),
                            confirm_live=confirm_live,
                            audit_path=audit_path,
                        )
                        results.append(
                            {
                                "label": q.get("label") or q.get("combo_id"),
                                "combo_id": q.get("combo_id"),
                                "rfq_id": q.get("rfq_id"),
                                "quote_id": q.get("quote_id"),
                                "buy_price_str": q.get("buy_price_str"),
                                "contracts": q.get("contracts"),
                                "stake_usd": q.get("stake_usd"),
                                "payout_usd": q.get("payout_usd"),
                                "mode": res.get("mode"),
                                "submitted": bool(res.get("submitted", False)),
                                "quote_status": res.get("quote_status"),
                                "order_id": res.get("order_id"),
                                "reason": res.get("reason") or res.get("error"),
                                "action_required": res.get("action_required"),
                            }
                        )
                        if res.get("submitted"):
                            time.sleep(0.30)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "trading_armed": is_live_trading_armed(include_account),
                            "results": results,
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/preview-slate":
                try:
                    budget_raw = req.get("budget_usd")
                    budget_usd = float(budget_raw) if budget_raw not in (None, "") else None
                    style = str(req.get("order_style") or "maker").strip().lower()
                    sig_filter = str(req.get("signal_filter") or "ALL").strip().upper()
                    sport_filter = str(req.get("sport_filter") or "ALL").strip().upper()
                    date_filter = str(req.get("date_filter") or "ALL").strip()
                    min_maker_ev = float(req.get("min_maker_ev") or 0.0)
                    sizing_strategy = str(req.get("sizing_strategy") or "ev_weighted").strip().lower()
                    selected_slugs_raw = req.get("selected_slugs")
                    selected_slugs = [str(s).strip() for s in selected_slugs_raw if str(s).strip()] if isinstance(selected_slugs_raw, list) else []
                    max_single_pct = float(req.get("max_single_pct") or 25.0)
                    max_per_game_pct = float(req.get("max_per_game_pct") or 35.0)
                    top_n = int(req.get("top_n") or 8)
                    min_play_usd = float(req.get("min_play_usd") or 50.0)
                    skip_existing = bool(req.get("skip_existing", True))

                    overview = build_dashboard_payload(
                        ledger_dir,
                        reports_dir,
                        bot_state_dir,
                        configs_dir,
                        include_account=False,
                    )
                    plays = list(overview.get("best_value_bets") or [])
                    if selected_slugs:
                        # Exact user-selected Bet Slip plays (preserve user selection order)
                        by_slug = {str(p.get("market_slug") or ""): p for p in plays}
                        plays = [by_slug[sl] for sl in selected_slugs if sl in by_slug]
                    else:
                        if sig_filter == "GOLD":
                            plays = [p for p in plays if int(p.get("signal_rank") or 0) == 3]
                        elif sig_filter == "SHARP":
                            plays = [p for p in plays if int(p.get("signal_rank") or 0) >= 2]
                        elif sig_filter == "NFL_ALL":
                            plays = [p for p in plays if p.get("sport") in {"NFL", "NFL_PROPS"}]
                        if sport_filter != "ALL":
                            if sport_filter == "NFL":
                                plays = [p for p in plays if p.get("sport") in {"NFL", "NFL_PROPS"}]
                            elif sport_filter == "NFL_GAMES":
                                plays = [p for p in plays if p.get("sport") == "NFL"]
                            else:
                                plays = [p for p in plays if p.get("sport") == sport_filter]
                        if date_filter and date_filter != "ALL":
                            plays = [p for p in plays if str(p.get("event_date") or "").startswith(date_filter)]
                        if min_maker_ev > 0:
                            plays = [p for p in plays if float(p.get("maker_ev_pct") or 0.0) >= min_maker_ev]

                    client = _get_client()
                    slate = prepare_and_preview_slate_orders(
                        client=client,
                        plays=plays,
                        budget_usd=budget_usd,
                        order_style=style,
                        manual_indicator="MANUAL",
                        max_single_pct=max_single_pct,
                        max_per_game_pct=max_per_game_pct,
                        top_n=max(top_n, len(selected_slugs)) if selected_slugs else top_n,
                        min_play_usd=min_play_usd,
                        skip_existing=skip_existing,
                        sizing_strategy=sizing_strategy,
                        audit_path=audit_path,
                    )
                    token = uuid.uuid4().hex if slate.get("orders") else None
                    if token:
                        now_ts = time.time()
                        with preview_lock:
                            _prune_previews(now_ts)
                            preview_store[token] = {"created_ts": now_ts, "orders": slate["orders"]}
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "preview_token": token,
                            "expires_in_sec": int(PREVIEW_TTL_SECONDS),
                            "trading_armed": is_live_trading_armed(include_account),
                            **slate,
                        },
                    )
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/submit":
                token = str(req.get("preview_token") or "").strip()
                confirm_live = bool(req.get("confirm_live", False))
                if not token:
                    self._send_json(400, {"ok": False, "error": "preview_token is required. Preview orders first."})
                    return
                now_ts = time.time()
                with preview_lock:
                    _prune_previews(now_ts)
                    batch = preview_store.pop(token, None)
                if not batch:
                    self._send_json(409, {"ok": False, "error": "Preview expired or already submitted. Run a fresh preview before submitting."})
                    return

                try:
                    client = _get_client()
                    results: list[dict[str, Any]] = []
                    for prev in batch.get("orders") or []:
                        sub = execute_single_order_gateway(
                            client=client,
                            preview_result=prev,
                            confirm_live=confirm_live,
                            audit_path=audit_path,
                        )
                        status_obj = None
                        if sub.get("submitted") and sub.get("order_id"):
                            try:
                                status_obj = retrieve_order_status(client, str(sub["order_id"]), audit_path=audit_path)
                            except Exception as st_exc:
                                status_obj = {"error": str(st_exc)}
                        results.append(
                            {
                                "market_slug": prev.get("market_slug"),
                                "selection": prev.get("selection") or prev.get("market_slug"),
                                "side": prev.get("side"),
                                "price_paid_str": prev.get("price_paid_str"),
                                "quantity": prev.get("quantity"),
                                "mode": sub.get("mode"),
                                "submitted": bool(sub.get("submitted", False)),
                                "order_id": sub.get("order_id"),
                                "reason": sub.get("reason") or sub.get("error"),
                                "action_required": sub.get("action_required"),
                                "status": status_obj,
                            }
                        )
                        if sub.get("submitted"):
                            time.sleep(0.30)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "trading_armed": is_live_trading_armed(include_account),
                            "results": results,
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if parsed.path == "/api/order/cancel":
                try:
                    oid = str(req.get("order_id") or "").strip()
                    slug = str(req.get("market_slug") or "").strip()
                    confirm_live = bool(req.get("confirm_live", False))
                    client = _get_client()
                    res = cancel_single_order_gateway(
                        client=client,
                        order_id=oid,
                        market_slug=slug,
                        confirm_live=confirm_live,
                        audit_path=audit_path,
                    )
                    self._send_json(200, {"ok": True, "trading_armed": is_live_trading_armed(include_account), **res})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"ok": False, "error": "Unknown endpoint."})

    return _Handler


def export_static_dashboard(
    output_path: str | Path = PROJECT_ROOT / "docs" / "index.html",
    ledger_dir: Path = LEDGER_DIR,
    reports_dir: Path = REPORTS_DIR,
    bot_state_dir: Path = BOT_STATE_DIR,
    configs_dir: Path = CONFIGS_DIR,
) -> Path:
    """Export a self-contained static HTML dashboard (for GitHub Pages / mobile viewing with PC off).

    Strictly read-only: strips local account & bot audit details and embeds only paper-ledger analytics,
    Best Value Bets, and self-learning calibration metrics (zero secrets, zero order code).
    """
    payload = build_dashboard_payload(ledger_dir, reports_dir, bot_state_dir, configs_dir, include_account=False)
    # Never leak local live account or bot audit history into a cloud-hosted static page
    payload["account"] = None
    payload["trading_armed"] = False
    payload["bot_audit_tail"] = []
    payload["bot_spend"] = {}
    safe_json = json.dumps(payload).replace("</", "<\\/")
    inject = f"<script>window.__STATIC_OVERVIEW__ = {safe_json};</script>\n<script>"
    html = DASHBOARD_HTML.replace("<script>", inject, 1)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def serve_dashboard(
    host: str = "127.0.0.1",
    port: int = 8787,
    open_browser: bool = False,
    include_account: bool = False,
) -> None:
    if include_account:
        try:
            from betting_analyst.pm_us_ws_recorder import start_ws_recorder_thread

            if start_ws_recorder_thread():
                print("[Dashboard] Started read-only Polymarket US WebSocket L2 & Trade Tape recorder.", flush=True)
        except Exception as exc:
            print(f"[Dashboard] WebSocket L2 recorder standby ({type(exc).__name__})", flush=True)
    server = ThreadingHTTPServer((host, port), make_handler(include_account=include_account))
    url = f"http://{host}:{port}"
    mode_lbl = "with local read-only Polymarket US account" if include_account else "public market data only"
    print(f"[Dashboard] Serving live read-only Quant Lab dashboard ({mode_lbl}) at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Dashboard] Stopped cleanly.")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live Read-Only Betting Model Accuracy, EV & Unit Sizing Dashboard")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--open", action="store_true", help="Open dashboard in default browser")
    parser.add_argument(
        "--with-account",
        action="store_true",
        help="Local machine only: read live Polymarket US balances, open positions & open orders from shell env vars (strictly read-only, zero orders)",
    )
    parser.add_argument("--export-static", type=str, default=None, help="Export static HTML snapshot (e.g. docs/index.html) and exit")
    args = parser.parse_args(argv)
    if args.export_static:
        out = export_static_dashboard(args.export_static)
        print(f"[Dashboard] Exported static read-only snapshot -> {out}")
        return
    serve_dashboard(host=args.host, port=args.port, open_browser=args.open, include_account=args.with_account)


if __name__ == "__main__":
    main()
