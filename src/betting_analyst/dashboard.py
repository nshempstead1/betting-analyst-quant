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
from urllib.parse import urlparse

import numpy as np

from betting_analyst.best_value import rank_best_value_bets
from betting_analyst.stage6_calibrate import optimize_blend_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEDGER_DIR = PROJECT_ROOT / "data" / "paper_trades"
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
BOT_STATE_DIR = PROJECT_ROOT / "data" / "bot_state"
CONFIGS_DIR = PROJECT_ROOT / "configs" / "models"


def is_live_trading_armed(include_account: bool) -> bool:
    """True ONLY when server runs with --with-account AND human explicitly set POLYMARKET_LIVE_TRADING=1."""
    return bool(include_account and os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1")


_ACTIVITY_TIER_CACHE: dict[str, Any] = {
    "fetched_epoch": 0.0,
    "taker_vol_30d": None,
    "maker_vol_30d": None,
    "est_app_tier": None,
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
        now_ep = time.time()
        if use_tier_cache and _ACTIVITY_TIER_CACHE["fetched_epoch"] and (now_ep - float(_ACTIVITY_TIER_CACHE["fetched_epoch"])) < 600.0:
            taker_vol_30d = _ACTIVITY_TIER_CACHE["taker_vol_30d"]
            maker_vol_30d = _ACTIVITY_TIER_CACHE["maker_vol_30d"]
            est_app_tier = _ACTIVITY_TIER_CACHE["est_app_tier"]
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
                        ts_raw = str(t.get("createTime") or "").replace("Z", "+00:00")
                        if ts_raw:
                            try:
                                if datetime.fromisoformat(ts_raw) < cutoff:
                                    continue
                            except ValueError:
                                pass
                        px_v = float(((t.get("price") or {}).get("value")) or 0.0)
                        qty_v = float(t.get("qtyDecimal") or t.get("qty") or 0.0)
                        notional = px_v * qty_v
                        if t.get("isAggressor"):
                            tv += notional
                        else:
                            mv += notional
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

    clean_trades = [t for t in all_trades if t.get("confidence_tier") != "CHECK INJURY"]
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
    cum_units = 0.0
    for idx, t in enumerate(settled_chrono, 1):
        tp = float(t.get("paper_pnl_usd", 0.0))
        mp = float(t.get("maker_paper_pnl_usd", tp))
        cum_taker += tp
        cum_maker += mp
        if t.get("confidence_tier") != "CHECK INJURY":
            cum_clean_taker += tp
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
                "clean_units_cum": round(cum_units, 2),
            }
        )

    recommendations: list[dict[str, str]] = []
    if learning["ready"]:
        opt_w = learning["optimal_blend_weight"]
        bsk = learning["brier_skill_vs_market"]
        sev = "good" if (bsk is not None and bsk >= 0) else "warn"
        recommendations.append(
            {
                "severity": sev,
                "title": f"Empirical Optimal Blend Weight = {opt_w:.2f} (N={learning['n_usable']} settled)",
                "detail": (
                    f"Blended Brier {learning['model_brier']:.4f} vs Market Mid {learning['market_brier']:.4f} "
                    f"(Skill {bsk:+.4f}). Clean-tier optimal blend = {learning_clean.get('optimal_blend_weight')}. "
                    "Edit `market_blend_weight` in configs/models/*.json and A/B test with `model_lab.py`."
                ),
            }
        )
    if overall["settled"] < 50:
        recommendations.append(
            {
                "severity": "info",
                "title": f"Sample-Size Promotion Gate ({overall['settled']}/50 settled trades)",
                "detail": "Keep running the 24/7 read-only loop until >=50 settled trades per sport confirm positive CLV and Brier skill.",
            }
        )
    if clean_summary["settled"] > 0 and quarantine_summary["settled"] > 0:
        if quarantine_summary["taker_pnl_usd"] < clean_summary["taker_pnl_usd"]:
            recommendations.append(
                {
                    "severity": "good",
                    "title": "CHECK INJURY Quarantine Protecting Edge",
                    "detail": (
                        f"Clean A+/A/B tiers: ${clean_summary['taker_pnl_usd']:+.2f} "
                        f"({clean_summary['taker_roi_pct']:+.1f}% ROI | {clean_summary['units_net']:+.2f}u) vs "
                        f"CHECK INJURY: ${quarantine_summary['taker_pnl_usd']:+.2f}."
                    ),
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

    pending_plays = [t for t in all_trades if t.get("status") == "PENDING"]
    pending_plays.sort(key=lambda x: (0 if x.get("confidence_tier") != "CHECK INJURY" else 1, -float(x.get("fee_adj_ev_pct", 0.0))))
    best_value_bets = rank_best_value_bets(
        pending_plays,
        balance_usd=sizing_balance,
        sizing_mode="units",
        unit_pct=2.0,
        min_ev_pct=0.5,
        include_quarantined=False,
        top_n=120,
    )
    if account_snap and account_snap.get("connected"):
        pos_by_slug = {p["market_slug"]: p for p in account_snap.get("positions", [])}
        open_order_slugs = {o["market_slug"] for o in account_snap.get("open_orders", []) if o.get("market_slug")}
        for b in best_value_bets:
            slug = b.get("market_slug")
            b["held_position"] = pos_by_slug.get(slug)
            b["has_open_order"] = slug in open_order_slugs

    quarantined_plays = [
        x
        for x in rank_best_value_bets(
            pending_plays,
            balance_usd=sizing_balance,
            sizing_mode="units",
            unit_pct=2.0,
            min_ev_pct=0.0,
            include_quarantined=True,
            top_n=120,
        )
        if x.get("signal") == "CHECK INJURY"
    ][:30]
    recent_settled = list(reversed(settled_chrono[-40:]))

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
        "equity_curve": eq_curve,
        "recommendations": recommendations,
        "model_configs": model_configs,
        "daemon_status": daemon_status,
        "best_value_bets": best_value_bets,
        "quarantined_plays": quarantined_plays,
        "pending_plays": pending_plays[:60],
        "recent_settled": recent_settled,
        "bot_spend": bot_spend,
        "bot_audit_tail": bot_audit_tail,
    }


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Polymarket US Edge &amp; Account Hub</title>
<style>
  :root {
    --bg:#0b1120; --surface:#111a2e; --card:#162036; --border:#24324f; --border-soft:#1c2944;
    --txt:#edf2f7; --muted:#94a3b8; --green:#22c55e; --red:#ef4444; --amber:#f59e0b;
    --blue:#38bdf8; --purple:#a78bfa; --accent:#2563eb;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--txt); line-height:1.45; font-size:14px; }
  .wrap { max-width:1460px; margin:0 auto; padding:16px 18px 64px; display:grid; gap:16px; }
  header { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:16px 18px; display:grid; gap:14px; }
  .hdr-top { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; }
  .hdr-top h1 { margin:0; font-size:19px; letter-spacing:-0.2px; display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .sub { font-size:12.5px; color:var(--muted); margin-top:4px; }
  .pills { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .pill { font-size:12px; padding:4px 10px; border-radius:999px; border:1px solid var(--border); color:var(--muted); background:var(--bg); white-space:nowrap; }
  .pill.live { border-color:#15803d; color:#86efac; background:#052e16; }
  .pill.warn { border-color:#b45309; color:#fcd34d; background:#451a03; }
  .toolbar { border-top:1px solid var(--border-soft); padding-top:12px; display:flex; gap:14px; align-items:center; flex-wrap:wrap; font-size:12.5px; }
  .toolbar label { color:var(--muted); display:flex; align-items:center; gap:6px; }
  .toolbar input, .toolbar select { background:var(--bg); border:1px solid var(--border); color:var(--txt); padding:6px 9px; border-radius:8px; font-size:12.5px; }
  .toolbar input { width:92px; font-variant-numeric:tabular-nums; }
  .qbtns { display:flex; gap:6px; flex-wrap:wrap; }
  .qbtn { cursor:pointer; background:var(--bg); border:1px solid var(--border); color:var(--muted); padding:5px 9px; border-radius:7px; font-size:12px; font-weight:600; }
  .qbtn:hover { color:var(--txt); border-color:var(--blue); }
  .qbtn.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  nav.main-tabs { display:flex; gap:8px; overflow-x:auto; padding-bottom:2px; }
  .ntab { cursor:pointer; background:var(--card); border:1px solid var(--border); color:var(--muted); padding:9px 15px; border-radius:10px; font-size:13px; font-weight:600; white-space:nowrap; }
  .ntab.active { background:var(--accent); border-color:var(--accent); color:#fff; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px 18px; }
  .acct-card { background:linear-gradient(180deg,#0f221d 0%,var(--card) 100%); border:1px solid #15803d; border-radius:14px; padding:16px 18px; }
  .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; }
  .kpi { background:var(--surface); border:1px solid var(--border-soft); border-radius:11px; padding:10px 13px; }
  .kpi-l { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:0.6px; }
  .kpi-v { font-size:20px; font-weight:700; margin-top:3px; font-variant-numeric:tabular-nums; }
  .kpi-s { font-size:11.5px; color:var(--muted); margin-top:2px; }
  .pos { color:var(--green); } .neg { color:var(--red); } .warn { color:var(--amber); } .blue { color:var(--blue); } .purp { color:var(--purple); }
  .two-col { display:grid; grid-template-columns:1.2fr 1fr; gap:16px; }
  @media (max-width:960px) { .two-col { grid-template-columns:1fr; } }
  .desk-grid { display:grid; grid-template-columns:minmax(0,1fr) 410px; gap:16px; align-items:start; }
  @media (max-width:1120px) { .desk-grid { grid-template-columns:1fr; } }
  .desk-left { display:grid; gap:12px; min-width:0; }
  .slip-panel { position:sticky; top:14px; background:linear-gradient(180deg, rgba(22,32,54,0.98), rgba(15,23,42,0.99)); border:1px solid rgba(56,189,248,0.42); border-radius:14px; padding:14px; display:grid; gap:11px; max-height:calc(100vh - 28px); overflow-y:auto; }
  @media (max-width:1120px) { .slip-panel { position:static; max-height:none; } }
  .slip-panel input[type=number], .slip-panel select { background:var(--bg); border:1px solid var(--border); color:var(--txt); padding:6px 8px; border-radius:8px; font-size:12.5px; font-variant-numeric:tabular-nums; }
  .slip-tabs { display:grid; grid-template-columns:repeat(4,1fr); gap:5px; }
  .slip-tab { cursor:pointer; background:var(--surface); border:1px solid var(--border); color:var(--muted); padding:7px 6px; border-radius:8px; font-size:11.5px; font-weight:700; text-align:center; white-space:nowrap; }
  .slip-tab:hover { border-color:var(--blue); color:var(--txt); }
  .slip-tab.active { background:var(--accent); border-color:var(--accent); color:#fff; }
  .slip-item { background:var(--surface); border:1px solid var(--border-soft); border-radius:10px; padding:9px 10px; display:grid; gap:6px; }
  .slip-item-top { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
  .slip-item-bot { display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:11.5px; color:var(--muted); }
  .slip-rm { background:none; border:none; color:#94a3b8; cursor:pointer; font-size:16px; line-height:1; padding:0 2px; }
  .slip-rm:hover { color:#fca5a5; }
  h2 { margin:0 0 12px; font-size:14px; font-weight:700; letter-spacing:0.2px; color:var(--txt); display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  .fbar { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px 14px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }
  .tabs { display:flex; gap:6px; flex-wrap:wrap; }
  .tab { cursor:pointer; background:var(--surface); border:1px solid var(--border); color:var(--muted); padding:6px 10px; border-radius:8px; font-size:12px; font-weight:600; }
  .tab.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  .plays-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:12px; }
  .play-card { background:var(--card); border:1px solid var(--border); border-radius:13px; padding:13px 14px; display:grid; gap:10px; cursor:pointer; transition:border-color 0.15s; }
  .play-card:hover { border-color:var(--blue); }
  .pc-top { display:flex; justify-content:space-between; gap:10px; align-items:flex-start; }
  .pc-title { font-size:15.5px; font-weight:700; margin-top:4px; }
  .pc-sub { font-size:12px; color:var(--muted); margin-top:2px; }
  .score-box { text-align:right; flex-shrink:0; }
  .score-num { font-size:20px; font-weight:800; font-variant-numeric:tabular-nums; }
  .bar-box { background:var(--surface); border:1px solid var(--border-soft); border-radius:10px; padding:9px 11px; display:grid; gap:6px; font-size:12px; font-variant-numeric:tabular-nums; }
  .bar-row { display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; align-items:center; }
  .meter { position:relative; height:8px; border-radius:999px; background:#24324f; overflow:hidden; }
  .meter-ask { position:absolute; top:0; left:0; height:100%; background:#64748b; opacity:0.55; }
  .meter-edge { position:absolute; top:0; height:100%; background:var(--green); }
  .pc-foot { display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; font-size:11.5px; color:var(--muted); border-top:1px solid var(--border-soft); padding-top:7px; }
  .badge { font-size:11px; padding:2px 7px; border-radius:6px; font-weight:600; display:inline-block; }
  .b-gold { background:#422006; color:#facc15; border:1px solid #eab308; }
  .b-sharp { background:#064e3b; color:#34d399; border:1px solid #10b981; }
  .b-mod { background:#1e1b4b; color:#c4b5fd; border:1px solid #6366f1; }
  .b-inj { background:#451a03; color:#fbbf24; border:1px solid #d97706; }
  .b-ap { background:#052e16; color:#4ade80; border:1px solid #16a34a; }
  .b-a { background:#082f49; color:#38bdf8; border:1px solid #0284c7; }
  .b-b { background:#1e1b4b; color:#a5b4fc; border:1px solid #4f46e5; }
  .b-spt { background:var(--surface); color:var(--muted); border:1px solid var(--border); }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:7px 7px; border-bottom:1px solid var(--border-soft); }
  th { color:var(--muted); font-size:11px; text-transform:uppercase; font-weight:600; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .scroll { max-height:380px; overflow:auto; }
  .hidden { display:none !important; }
  .rec { padding:10px 12px; border-radius:9px; border-left:3px solid var(--blue); background:var(--surface); margin-bottom:9px; }
  .rec.good { border-left-color:var(--green); } .rec.warn { border-left-color:var(--amber); }
  .rec-t { font-weight:600; font-size:13px; } .rec-d { font-size:12px; color:var(--muted); margin-top:2px; }
  svg.chart { width:100%; height:220px; background:var(--surface); border-radius:10px; border:1px solid var(--border-soft); }
  .steps4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }
  .step-box { background:var(--surface); border:1px solid var(--border-soft); border-radius:10px; padding:12px 14px; font-size:12.5px; color:var(--muted); }
  .step-box b { color:var(--blue); display:block; margin-bottom:4px; }
  .calc-grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media (max-width:860px) { .calc-grid { grid-template-columns:1fr; } }
  .slider-row { display:grid; gap:5px; margin-bottom:13px; }
  .slider-row input[type=range] { width:100%; accent-color:var(--blue); }
  .modal-bg { position:fixed; inset:0; background:rgba(2,6,23,0.72); z-index:50; display:flex; align-items:center; justify-content:center; padding:16px; }
  .modal { background:var(--card); border:1px solid var(--border); border-radius:16px; max-width:620px; width:100%; max-height:90vh; overflow-y:auto; padding:18px 20px; display:grid; gap:14px; }
  .modal-wide { max-width:900px; }
  .m-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  .m-box { background:var(--surface); border:1px solid var(--border-soft); border-radius:10px; padding:9px 11px; font-size:12px; }
  .btn-primary { background:var(--accent); color:#fff; border:none; border-radius:9px; padding:8px 13px; font-weight:700; font-size:12.5px; cursor:pointer; }
  .btn-primary:hover { filter:brightness(1.1); }
  .btn-primary:disabled { opacity:0.45; cursor:not-allowed; }
  .btn-secondary { background:var(--surface); color:var(--txt); border:1px solid var(--border); border-radius:9px; padding:7px 12px; font-weight:600; font-size:12px; cursor:pointer; }
  .btn-secondary:hover { border-color:var(--blue); }
  .btn-secondary:disabled { opacity:0.45; cursor:not-allowed; }
  .btn-live { background:#16a34a; color:#fff; border:none; border-radius:9px; padding:9px 16px; font-weight:700; font-size:13px; cursor:pointer; }
  .btn-live:hover { background:#15803d; }
  .btn-live:disabled { opacity:0.45; cursor:not-allowed; }
  .btn-dry { background:#b45309; color:#fff; border:none; border-radius:9px; padding:9px 16px; font-weight:700; font-size:13px; cursor:pointer; }
  .btn-danger { background:rgba(239,68,68,0.14); color:#fca5a5; border:1px solid rgba(239,68,68,0.35); border-radius:7px; padding:3px 8px; font-size:11px; font-weight:600; cursor:pointer; }
  .sport-hub { display:flex; gap:7px; flex-wrap:wrap; align-items:center; }
  .stab { background:var(--surface); border:1px solid var(--border); color:var(--muted); padding:7px 13px; border-radius:10px; font-weight:700; font-size:12.5px; cursor:pointer; transition:all .15s; }
  .stab:hover { border-color:var(--blue); color:var(--txt); }
  .stab.active { background:var(--accent); border-color:var(--accent); color:#fff; box-shadow:0 0 0 1px rgba(56,189,248,0.35); }
  .play-card.selected { border-color:var(--blue); box-shadow:0 0 0 1px rgba(56,189,248,0.55), 0 8px 24px rgba(56,189,248,0.12); background:linear-gradient(180deg, rgba(37,99,235,0.12), var(--card)); }
  .compact-row { cursor:pointer; transition:background .12s; }
  .compact-row:hover { background:rgba(56,189,248,0.08); }
  .compact-row.selected { background:rgba(37,99,235,0.18); }
  .slip-toggle { background:var(--surface); border:1px solid var(--border); color:var(--muted); border-radius:7px; padding:4px 9px; font-size:11px; font-weight:700; cursor:pointer; white-space:nowrap; }
  .slip-toggle:hover { border-color:var(--blue); color:#fff; }
  .slip-toggle.in-slip { background:rgba(56,189,248,0.22); border-color:var(--blue); color:#7dd3fc; }
  .filter-strip { background:var(--surface); border:1px solid var(--border-soft); border-radius:12px; padding:10px 12px; display:grid; gap:9px; }
  .filter-row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; justify-content:space-between; }
  .filter-strip input[type=text], .filter-strip select { background:var(--bg); border:1px solid var(--border); color:var(--txt); padding:5px 8px; border-radius:8px; font-size:12px; }
  .show-more-bar { background:var(--surface); border:1px dashed var(--border); border-radius:11px; padding:10px 14px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; font-size:12.5px; color:var(--muted); }
  .rung-bar { height:6px; border-radius:999px; background:var(--blue); opacity:0.8; margin-top:4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="hdr-top">
      <div>
        <h1>Polymarket US Edge &amp; Account Hub</h1>
        <div class="sub">Best Value Bets (Model + Sharp Books + Live Pre-Game Intel) &bull; Quotes from Polymarket US BBO (<code>bestAsk</code> for YES, <code>1 &minus; bestBid</code> for NO)</div>
      </div>
      <div class="pills">
        <span id="trade-mode-pill" class="pill hidden">DRY-RUN (Preview Only)</span>
        <span id="acct-status-pill" class="pill">Public Mode (No Account Keys)</span>
        <span id="daemon-pill" class="pill">24/7 Loop: checking...</span>
        <span id="updated-pill" class="pill">Updated ...</span>
      </div>
    </div>

    <div class="toolbar">
      <strong class="blue">Live Sizing Simulator:</strong>
      <label>Buying Power ($) <input id="inp-bal" type="number" value="500" step="25" oninput="renderBestValue();renderPending()"/></label>
      <label>Sizing Mode
        <select id="inp-mode" onchange="renderBestValue();renderPending()">
          <option value="full_slate" selected>Full-Balance Slate (EV-Weighted)</option>
          <option value="units">Unit Ladder (0.5u &ndash; 2.0u)</option>
          <option value="full_game">Full-Balance Single Game</option>
        </select>
      </label>
      <label>1.0u = % <input id="inp-upct" type="number" value="2.0" step="0.5" min="0.5" max="25" oninput="renderBestValue();renderPending()"/></label>
      <div class="qbtns">
        <button class="qbtn" onclick="setBal(250)">$250</button>
        <button class="qbtn" onclick="setBal(500)">$500</button>
        <button class="qbtn" onclick="setBal(1000)">$1k</button>
        <button class="qbtn" onclick="setBal(2500)">$2.5k</button>
      </div>
      <span id="unit-summary-pill" class="pill" style="margin-left:auto;">1.0u = $10.00</span>
    </div>
  </header>

  <!-- Live Polymarket US Account Panel (Shown automatically when running with --with-account on your server) -->
  <section id="account-section" class="acct-card hidden">
    <h2 style="color:#4ade80;">My Polymarket US Account <span id="acct-pill" class="pill live"></span></h2>
    <div id="acct-kpis" class="kpi-grid" style="margin-bottom:12px;"></div>
    <div class="two-col">
      <div><h2 style="font-size:12.5px;color:var(--muted);margin-bottom:6px;">OPEN POSITIONS</h2><div class="scroll"><table id="acct-pos-tbl"></table></div></div>
      <div><h2 style="font-size:12.5px;color:var(--muted);margin-bottom:6px;">OPEN ORDERS</h2><div class="scroll"><table id="acct-ord-tbl"></table></div></div>
    </div>
  </section>

  <!-- Navigation -->
  <nav class="main-tabs">
    <button id="nt-board" class="ntab active" onclick="showTab('board')">1. Today&apos;s Best Value (<span id="bv-cnt">0</span>)</button>
    <button id="nt-math" class="ntab" onclick="showTab('math')">2. How Edge Is Calculated</button>
    <button id="nt-conf" class="ntab" onclick="showTab('conf')">3. Confidence &amp; Track Record</button>
    <button id="nt-lab" class="ntab" onclick="showTab('lab')">4. Full Slate &amp; Audit Lab</button>
  </nav>

  <!-- TAB 1: 2-COLUMN INTERACTIVE TRADING DESK -->
  <section id="tab-board" style="display:grid;gap:14px;">
    <!-- One-Click Sport Focus Tabs -->
    <div id="sport-hub-tabs" class="sport-hub"></div>

    <div class="desk-grid">
      <!-- LEFT COLUMN: FOCUSED PLAY BOARD -->
      <div class="desk-left">
        <div class="kpi-grid" id="board-kpis"></div>

        <!-- Signal, Search, Date, Min-EV, Sort, Top-N Density & View Toggle -->
        <div class="filter-strip">
          <div class="filter-row">
            <div id="bv-filters" class="tabs" style="margin:0;"></div>
            <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
              <button class="qbtn" onclick="quickPickTop(4)">Pick Top 4</button>
              <button class="qbtn" onclick="quickPickTop(5)">Pick Top 5</button>
              <button class="qbtn" onclick="clearSlip()">Clear</button>
            </div>
          </div>
          <div class="filter-row">
            <div style="display:flex;gap:7px;align-items:center;flex-wrap:wrap;">
              <input id="bv-search" type="text" placeholder="Search team, player, prop..." oninput="renderBestValue()" style="width:170px;"/>
              <select id="bv-date" onchange="renderBestValue()"></select>
              <label style="display:flex;align-items:center;gap:5px;font-size:11.5px;color:var(--muted);">
                Min Maker EV <b id="bv-minev-lbl" class="blue">0%</b>
                <input id="bv-minev" type="range" min="0" max="20" step="1" value="0" oninput="document.getElementById('bv-minev-lbl').textContent=this.value+'%';renderBestValue()" style="width:74px;accent-color:var(--blue);"/>
              </label>
            </div>
            <div style="display:flex;gap:7px;align-items:center;flex-wrap:wrap;">
              <select id="bv-sort" onchange="renderBestValue()">
                <option value="score">Sort: Value Score</option>
                <option value="maker">Sort: 0%-Fee Maker EV%</option>
                <option value="ev">Sort: Taker EV%</option>
                <option value="edge">Sort: Combined Edge (c)</option>
                <option value="prob">Sort: Fair Win %</option>
                <option value="depth">Sort: Book Depth ($)</option>
                <option value="date">Sort: Game Date</option>
              </select>
              <select id="bv-limit" onchange="setBoardLimit(this.value)">
                <option value="5">Show Top 5</option>
                <option value="8" selected>Show Top 8</option>
                <option value="12">Show Top 12</option>
                <option value="999">Show All</option>
              </select>
              <div class="qbtns">
                <button id="vw-cards" class="qbtn active" onclick="setViewMode('cards')">Cards</button>
                <button id="vw-compact" class="qbtn" onclick="setViewMode('compact')">Compact</button>
              </div>
            </div>
          </div>
        </div>

        <div id="plays-grid" class="plays-grid"></div>
        <div id="plays-compact" class="card hidden" style="padding:8px 10px;"><div class="scroll" style="max-height:none;"><table id="plays-compact-tbl"></table></div></div>
        <div id="show-more-bar" class="show-more-bar hidden"></div>
        <div class="sub">Click <b>+ Add</b> on any 2&ndash;6 plays to place Straight bets, get live Polymarket US <b>Parlay / Round Robin</b> Combo quotes, or build a staggered <b>$0-Fee Maker Ladder</b>. Every live order/quote requires your explicit confirmation. Informational analytics only &mdash; not investment advice.</div>
      </div>

      <!-- RIGHT COLUMN: ALWAYS-VISIBLE STICKY INTERACTIVE BET SLIP -->
      <aside id="bet-slip-panel" class="slip-panel">
        <div class="bar-row">
          <div>
            <div style="font-size:15px;font-weight:800;letter-spacing:-0.2px;">Interactive Bet Slip</div>
            <div id="slip-bp-note" style="font-size:11.5px;color:var(--muted);">Click + Add on plays to build tickets</div>
          </div>
          <button class="qbtn" onclick="clearSlip()">Clear (<span id="slip-cnt">0</span>)</button>
        </div>

        <div class="slip-tabs">
          <button id="st-straight" class="slip-tab active" onclick="switchSlipTab('straight')">Straight (<span id="st-straight-cnt">0</span>)</button>
          <button id="st-parlay" class="slip-tab" onclick="switchSlipTab('parlay')">Parlay</button>
          <button id="st-rr" class="slip-tab" onclick="switchSlipTab('rr')">Round Robin</button>
          <button id="st-ladder" class="slip-tab" onclick="switchSlipTab('ladder')">Ladder</button>
        </div>

        <!-- TOOL 1: STRAIGHT BETS (EXACT PER-BET $ STAKES OR BUDGET SPLIT) -->
        <div id="slip-straight-body" style="display:grid;gap:9px;">
          <div class="m-box" style="display:grid;gap:7px;">
            <div class="bar-row" style="font-size:11.5px;">
              <label style="display:flex;align-items:center;gap:4px;color:var(--muted);">Budget $
                <input id="slate-budget" type="number" min="25" step="25" style="width:74px;" placeholder="Avail" oninput="renderBetSlip()"/>
              </label>
              <label style="display:flex;align-items:center;gap:4px;color:var(--muted);">Min/Bet $
                <input id="slate-min-bet" type="number" value="50" min="5" step="10" style="width:58px;" oninput="renderBestValue()"/>
              </label>
            </div>
            <div class="bar-row" style="font-size:11.5px;">
              <div class="qbtns">
                <button class="qbtn" onclick="setAllStakes(50)">$50 ea</button>
                <button class="qbtn" onclick="setAllStakes(75)">$75 ea</button>
                <button class="qbtn" onclick="setAllStakes(100)">$100 ea</button>
              </div>
              <div class="qbtns">
                <button class="qbtn" onclick="autoSplitCustomStakes('ev')">EV Split</button>
                <button class="qbtn" onclick="autoSplitCustomStakes('equal')">Equal</button>
              </div>
            </div>
            <div class="bar-row" style="font-size:11.5px;">
              <select id="slate-style" style="width:100%;" onchange="renderBetSlip()">
                <option value="maker" selected>Resting Maker Limit (GTC &bull; $0 Fee)</option>
                <option value="ioc">Instant Fill Limit (IOC)</option>
              </select>
            </div>
          </div>
          <div id="straight-items" style="display:grid;gap:7px;"></div>
          <div id="straight-summary" class="m-box" style="font-size:12px;"></div>
          <button id="btn-preview-straight" class="btn-primary" style="width:100%;padding:10px 14px;" onclick="previewStraightSlip()">Preview &amp; Place Bets &rarr;</button>
        </div>

        <!-- TOOL 2: PARLAY / COMBO BUILDER (LIVE POLYMARKET US COMBO RFQ) -->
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
            <label style="display:flex;align-items:center;gap:6px;color:var(--muted);">Parlay Stake $
              <input id="parlay-stake" type="number" value="25" min="1" step="5" style="width:84px;" oninput="renderBetSlip()"/>
            </label>
            <span id="parlay-leg-badge" class="badge b-a">0 Legs</span>
          </div>
          <div id="parlay-metrics" class="m-grid"></div>
          <div id="parlay-corr-warn" class="m-box hidden" style="border-color:rgba(245,158,11,0.45);color:#fcd34d;font-size:11.5px;"></div>
          <button id="btn-parlay-rfq" class="btn-primary" style="width:100%;padding:10px 14px;" onclick="requestParlayQuote()">Get Live Polymarket Combo Quote &rarr;</button>
          <button id="btn-parlay-straight" class="btn-secondary" style="width:100%;" onclick="previewParlayAsStraight()">Or Place Legs as $0-Fee Straight Makers &rarr;</button>
          <div style="font-size:11px;color:var(--muted);">Live Combos route through Polymarket US Retail <code>/v1/combos</code> + Market-Maker RFQ (taker fees apply; cash RFQ enforces total cost &le; stake).</div>
        </div>

        <!-- TOOL 3: ROUND ROBIN BUILDER -->
        <div id="slip-rr-body" class="hidden" style="display:grid;gap:9px;">
          <div class="bar-row">
            <b style="font-size:12.5px;">Round Robin Builder</b>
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
              <button id="rr-m-23" class="qbtn" onclick="setRRMode('23')">By 2s &amp; 3s</button>
            </div>
            <label style="display:flex;align-items:center;gap:5px;color:var(--muted);">$/Combo
              <input id="rr-stake" type="number" value="10" min="1" step="5" style="width:68px;" oninput="renderBetSlip()"/>
            </label>
          </div>
          <div id="rr-summary" class="m-grid"></div>
          <div id="rr-scenarios" class="m-box" style="font-size:11.5px;"></div>
          <div id="rr-combos-list" class="m-box" style="max-height:175px;overflow-y:auto;font-size:11.5px;"></div>
          <button id="btn-rr-rfq" class="btn-primary" style="width:100%;padding:10px 14px;" onclick="requestRoundRobinQuotes()">Get Live Polymarket Quotes for Combos &rarr;</button>
          <button id="btn-rr-straight" class="btn-secondary" style="width:100%;" onclick="previewRRAsStraight()">Or Place Legs as $0-Fee Straight Makers &rarr;</button>
        </div>

        <!-- TOOL 4: LADDER BUILDER (PRICE ENTRY LADDER + NFL PROP ALT-LINES) -->
        <div id="slip-ladder-body" class="hidden" style="display:grid;gap:9px;">
          <div class="bar-row">
            <b style="font-size:12.5px;">Ladder Tool</b>
            <div class="qbtns">
              <button id="lad-m-price" class="qbtn active" onclick="setLadderMode('price')">Price Entry</button>
              <button id="lad-m-prop" class="qbtn" onclick="setLadderMode('prop')">NFL Prop Alt-Lines</button>
            </div>
          </div>

          <!-- Mode A: Price Entry Ladder -->
          <div id="ladder-price-pane" style="display:grid;gap:8px;">
            <label style="display:grid;gap:4px;font-size:11.5px;color:var(--muted);">Target Play
              <select id="lad-play" onchange="renderLadderTool()"></select>
            </label>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;font-size:11.5px;">
              <label style="display:grid;gap:3px;color:var(--muted);">Budget ($)
                <input id="lad-budget" type="number" value="100" min="5" step="10" oninput="renderLadderTool()"/>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Rungs (2&ndash;6)
                <select id="lad-rungs" onchange="renderLadderTool()">
                  <option value="2">2 Rungs</option>
                  <option value="3">3 Rungs</option>
                  <option value="4" selected>4 Rungs</option>
                  <option value="5">5 Rungs</option>
                  <option value="6">6 Rungs</option>
                </select>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Step Size
                <select id="lad-step" onchange="renderLadderTool()">
                  <option value="1" selected>1 tick (1c)</option>
                  <option value="2">2 ticks (2c)</option>
                  <option value="3">3 ticks (3c)</option>
                </select>
              </label>
              <label style="display:grid;gap:3px;color:var(--muted);">Weight Curve
                <select id="lad-curve" onchange="renderLadderTool()">
                  <option value="front" selected>Front-Loaded</option>
                  <option value="equal">Equal</option>
                  <option value="back">Dip-Weighted</option>
                </select>
              </label>
            </div>
            <div id="lad-price-preview" class="m-box" style="font-size:11.5px;"></div>
            <button id="btn-lad-price" class="btn-primary" style="width:100%;padding:10px 14px;" onclick="previewPriceLadder()">Preview &amp; Place All Maker Rungs &rarr;</button>
          </div>

          <!-- Mode B: NFL Prop Alt-Line Ladder -->
          <div id="ladder-prop-pane" class="hidden" style="display:grid;gap:8px;">
            <label style="display:grid;gap:4px;font-size:11.5px;color:var(--muted);">Player Prop Group
              <select id="lad-prop-group" onchange="renderPropLadderPane()"></select>
            </label>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;font-size:11.5px;">
              <label style="display:grid;gap:3px;color:var(--muted);">Total Budget ($)
                <input id="lad-prop-budget" type="number" value="75" min="5" step="10" oninput="renderPropLadderPane()"/>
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
            <button id="btn-lad-prop" class="btn-primary" style="width:100%;padding:10px 14px;" onclick="previewPropLadder()">Preview &amp; Place Prop Ladder &rarr;</button>
          </div>
        </div>
      </aside>
    </div>
  </section>

  <!-- TAB 2: HOW EDGE IS CALCULATED -->
  <section id="tab-math" class="hidden" style="display:grid;gap:14px;">
    <div class="card">
      <h2>How Edge Is Calculated (4-Step Pipeline)</h2>
      <div class="steps4">
        <div class="step-box"><b>1. Live Top-of-Book BBO</b>Reads Polymarket US <code>bestAsk</code> (to buy YES) or <code>1 &minus; bestBid</code> (to buy NO). Never uses stale <code>lastTradePx</code> or <code>outcomePrices</code>.</div>
        <div class="step-box"><b>2. Log-Odds Sharp Blend</b>Combines our independent model (35%&ndash;45% weight) with devigged Pinnacle sharp fair odds (55%&ndash;65% weight) in log-odds space so outliers shrink toward reality.</div>
        <div class="step-box"><b>3. Polymarket US Fee Deduction</b>Deducts official taker fee <code>0.0695 &times; p &times; (1&minus;p)</code> before calculating Taker EV%. Passive resting Maker bids pay 0% taker fee.</div>
        <div class="step-box"><b class="warn">4. Injury / Lineup Guardrail</b>If model disagrees with Pinnacle by &gt;12% (or PM mid by &gt;15%), the play is automatically quarantined at $0 (<code>CHECK INJURY</code>).</div>
      </div>
    </div>

    <div class="card">
      <h2>Interactive Edge &amp; Fee Calculator</h2>
      <div class="calc-grid">
        <div style="background:var(--surface);border:1px solid var(--border-soft);border-radius:12px;padding:14px;">
          <div class="slider-row"><div class="bar-row"><span>Our Model Win%</span><b id="c-mod-v">52.0%</b></div><input id="c-mod" type="range" min="10" max="90" step="0.5" value="52.0" oninput="runCalc()"/></div>
          <div class="slider-row"><div class="bar-row"><span>Pinnacle Sharp Fair%</span><b id="c-shp-v">48.9%</b></div><input id="c-shp" type="range" min="10" max="90" step="0.5" value="48.9" oninput="runCalc()"/></div>
          <div class="slider-row"><div class="bar-row"><span>Model Weight vs. Sharp</span><b id="c-w-v">35% / 65%</b></div><input id="c-w" type="range" min="10" max="60" step="5" value="35" oninput="runCalc()"/></div>
          <div class="slider-row" style="margin-bottom:0;"><div class="bar-row"><span>Polymarket US Ask</span><b id="c-ask-v">45.0c</b></div><input id="c-ask" type="range" min="10" max="90" step="0.5" value="45.0" oninput="runCalc()"/></div>
        </div>
        <div style="display:grid;gap:10px;">
          <div class="kpi"><div class="bar-row"><div><div class="kpi-l">Signal</div><div id="c-sig" class="kpi-v pos" style="font-size:17px;">GOLD: MODEL+SHARP</div></div><div style="text-align:right;"><div class="kpi-l">Value Score</div><div id="c-score" class="kpi-v blue">85.7</div></div></div></div>
          <div class="m-grid">
            <div class="m-box"><div class="kpi-l">Combined Fair</div><div id="c-cmb" class="kpi-v" style="font-size:18px;">50.0%</div></div>
            <div class="m-box"><div class="kpi-l">Eff. Cost (Ask+Fee)</div><div id="c-eff" class="kpi-v" style="font-size:18px;">46.72c</div><div id="c-fee" class="kpi-s"></div></div>
            <div class="m-box"><div class="kpi-l">Taker Net EV%</div><div id="c-ev" class="kpi-v pos" style="font-size:18px;">+7.06%</div></div>
            <div class="m-box"><div class="kpi-l">0%-Fee Maker EV%</div><div id="c-mkr" class="kpi-v blue" style="font-size:18px;">+13.68%</div><div id="c-kelly" class="kpi-s"></div></div>
          </div>
          <div id="c-note" class="m-box" style="color:var(--muted);"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: CONFIDENCE & TRACK RECORD -->
  <section id="tab-conf" class="hidden" style="display:grid;gap:14px;">
    <div class="kpi-grid" id="kpis"></div>
    <div class="two-col">
      <div class="card">
        <h2>Cumulative Paper PnL Curve <span style="font-size:11.5px;font-weight:500;"><span class="blue">&#9632; Clean A+/A/B</span> &nbsp; <span class="pos">&#9632; Maker (0% Fee)</span> &nbsp; <span style="color:#94a3b8">&#9632; All Taker</span></span></h2>
        <svg id="eq-chart" class="chart" viewBox="0 0 700 220"></svg>
      </div>
      <div class="card">
        <h2>Self-Learning Calibration &amp; Confidence Alerts</h2>
        <div id="recs"></div>
      </div>
    </div>
    <div class="card">
      <h2>Calibration &amp; ROI Breakdown (Win% vs. Expected Win%)</h2>
      <div class="tabs" style="margin-bottom:10px;">
        <button class="tab active" onclick="switchBreak('by_tier', this)">By Confidence Tier</button>
        <button class="tab" onclick="switchBreak('by_sport', this)">By Sport</button>
        <button class="tab" onclick="switchBreak('by_model', this)">By Model Version</button>
        <button class="tab" onclick="switchBreak('by_market', this)">By Market Type</button>
      </div>
      <div class="scroll"><table id="break-tbl"></table></div>
    </div>
  </section>

  <!-- TAB 4: FULL SLATE & AUDIT LAB -->
  <section id="tab-lab" class="hidden" style="display:grid;gap:14px;">
    <div class="card">
      <h2>All Pending Paper Plays (<span id="pending-cnt">0</span>) <span id="sport-filters" class="tabs" style="margin:0;"></span></h2>
      <div class="scroll"><table id="pending-tbl"></table></div>
    </div>
    <div class="two-col">
      <div class="card">
        <h2>Recent Settled Paper Grades</h2>
        <div class="scroll"><table id="settled-tbl"></table></div>
      </div>
      <div class="card">
        <h2>Active Model Configs &amp; Audit <span id="bot-spend-pill" class="pill"></span></h2>
        <div class="scroll" style="margin-bottom:12px;"><table id="cfg-tbl"></table></div>
        <div class="scroll"><table id="audit-tbl"></table></div>
      </div>
    </div>
  </section>
</div>

<!-- Play Detail Modal -->
<div id="modal-bg" class="modal-bg hidden" onclick="if(event.target===this) closeModal()">
  <div class="modal">
    <div class="hdr-top">
      <div><div id="m-badges" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px;"></div><div id="m-title" style="font-size:17px;font-weight:700;"></div><div id="m-sub" class="sub"></div></div>
      <button class="qbtn" onclick="closeModal()">Close</button>
    </div>
    <div id="m-body" style="display:grid;gap:10px;"></div>
  </div>
</div>

<!-- Order Preview & Explicit Confirmation Modal -->
<div id="order-modal-bg" class="modal-bg hidden" onclick="if(event.target===this) closeOrderModal()">
  <div class="modal modal-wide">
    <div class="hdr-top">
      <div>
        <div id="om-title" style="font-size:17px;font-weight:700;">Order Preview &amp; Confirmation</div>
        <div id="om-sub" class="sub">Live Polymarket US preview (no order has been placed yet)</div>
      </div>
      <button class="qbtn" onclick="closeOrderModal()">Close</button>
    </div>
    <div id="om-body" style="display:grid;gap:12px;"></div>
  </div>
</div>

<script>
let DATA = null;
let CUR_TAB = 'board';
let CUR_BREAK = 'by_tier';
let CUR_SPORT = 'ALL';
let CUR_BV_SPORT = 'ALL';
let CUR_BV_FILTER = 'ALL';
let CUR_SLIP_TAB = 'straight';
let BOARD_LIMIT = 8;
let VIEW_MODE = 'cards';
let RR_MODE = '2';
let LADDER_MODE = 'price';
let SELECTED_SLUGS = new Set();
let CUSTOM_STAKES = {};
let LAST_VISIBLE = [];
let PROP_LADDER_GROUPS = [];
let ACCT_BAL_SYNCED = false;
let CUR_PREVIEW = null;
let CUR_COMBO_QUOTE = null;
const cleanSelection = s => String(s || '').replace(/\\s*\\((YES|NO)\\)\\s*$/i, '').replace(/\\bANYTIME_TD\\s*<1\\b/i, 'No Anytime TD').replace(/\\bANYTIME_TD\\s*>=1\\b/i, 'Anytime TD');

const fmt$ = v => (v == null ? 'n/a' : (v >= 0 ? '+$' : '-$') + Math.abs(v).toFixed(2));
const fmtU = v => (v == null ? 'n/a' : (v >= 0 ? '+' : '') + Number(v).toFixed(2) + 'u');
const fmtPct = v => (v == null ? 'n/a' : (v >= 0 ? '+' : '') + Number(v).toFixed(1) + '%');
const cls = v => (v == null ? '' : (v > 0 ? 'pos' : (v < 0 ? 'neg' : '')));
const escHtml = s => String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
const sigBadge = s => {
  if (!s) return '';
  if (s.startsWith('GOLD')) return `<span class="badge b-gold">&#9733; ${s}</span>`;
  if (s.includes('SHARP')) return `<span class="badge b-sharp">${s}</span>`;
  if (s === 'CHECK INJURY') return `<span class="badge b-inj">${s}</span>`;
  return `<span class="badge b-mod">${s}</span>`;
};
const tierBadge = t => {
  if (!t) return '';
  if (t.startsWith('A+')) return `<span class="badge b-ap">${t}</span>`;
  if (t.startsWith('A ')) return `<span class="badge b-a">${t}</span>`;
  if (t.startsWith('B ')) return `<span class="badge b-b">${t}</span>`;
  return `<span class="badge b-inj">${t}</span>`;
};
const probToAmerican = p => {
  if (!p || p <= 0 || p >= 1) return 'n/a';
  return p >= 0.5 ? '-' + Math.round((p / (1 - p)) * 100) : '+' + Math.round(((1 - p) / p) * 100);
};

function showTab(t) {
  CUR_TAB = t;
  ['board','math','conf','lab'].forEach(k => {
    document.getElementById('tab-' + k).classList.toggle('hidden', k !== t);
    document.getElementById('nt-' + k).classList.toggle('active', k === t);
  });
}

function setBal(v) {
  document.getElementById('inp-bal').value = v;
  const sb = document.getElementById('slate-budget');
  if (sb) sb.value = Number(v).toFixed(2);
  renderBestValue();
  renderPending();
}

function renderAccount(acct) {
  const sec = document.getElementById('account-section');
  const hdrPill = document.getElementById('acct-status-pill');
  const tradePill = document.getElementById('trade-mode-pill');
  const armed = Boolean(DATA && DATA.trading_armed);
  if (!acct) {
    sec.classList.add('hidden');
    tradePill.classList.add('hidden');
    hdrPill.textContent = 'Public Market Data (No Account Linked)';
    hdrPill.className = 'pill';
    return;
  }
  sec.classList.remove('hidden');
  tradePill.classList.remove('hidden');
  if (armed) {
    tradePill.textContent = 'LIVE ORDERS ARMED';
    tradePill.className = 'pill live';
  } else {
    tradePill.textContent = 'DRY-RUN (Preview Only)';
    tradePill.className = 'pill warn';
  }
  const pill = document.getElementById('acct-pill');
  if (!acct.connected) {
    pill.textContent = acct.error || 'Disconnected';
    pill.className = 'pill warn';
    hdrPill.textContent = 'Account Disconnected';
    hdrPill.className = 'pill warn';
    document.getElementById('acct-kpis').innerHTML = `<div class="kpi-s">${acct.error || 'Set POLYMARKET_KEY_ID & POLYMARKET_SECRET_KEY on your server.'}</div>`;
    document.getElementById('acct-pos-tbl').innerHTML = '';
    document.getElementById('acct-ord-tbl').innerHTML = '';
    return;
  }
  pill.textContent = 'Connected • Checked ' + (acct.checked_utc || '');
  pill.className = 'pill live';
  hdrPill.textContent = `Account Connected • $${Number(acct.buying_power||0).toFixed(2)} Buying Power`;
  hdrPill.className = 'pill live';
  if (!ACCT_BAL_SYNCED && acct.buying_power != null) {
    const bpStr = Number(acct.buying_power).toFixed(2);
    document.getElementById('inp-bal').value = bpStr;
    const sb = document.getElementById('slate-budget');
    if (sb && !sb.value) sb.value = bpStr;
    ACCT_BAL_SYNCED = true;
  }
  const cards = [
    ['Buying Power', `<span class="pos">$${Number(acct.buying_power||0).toFixed(2)}</span>`, 'Available for new orders'],
    ['Current Balance', `$${Number(acct.current_balance||0).toFixed(2)}`, 'Total cash balance'],
    ['Open Orders', `$${Number(acct.open_orders_usd||0).toFixed(2)}`, `${(acct.open_orders||[]).length} resting order(s)`],
    ['Unsettled Funds', `$${Number(acct.unsettled_funds_usd||0).toFixed(2)}`, `${(acct.positions||[]).length} open position(s)`],
  ];
  if (acct.est_app_tier) {
    cards.push(['Est. App Fee Tier', `<span class="blue" style="font-size:17px;">${acct.est_app_tier}</span>`, `30d Taker $${Number(acct.taker_vol_30d||0).toLocaleString()} • Maker $${Number(acct.maker_vol_30d||0).toLocaleString()}`]);
  }
  document.getElementById('acct-kpis').innerHTML = cards.map(([l,v,s]) =>
    `<div class="kpi"><div class="kpi-l">${l}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`
  ).join('');
  document.getElementById('acct-pos-tbl').innerHTML = `
    <thead><tr><th>Market Slug</th><th>Side</th><th class="num">Contracts</th><th class="num">Cost</th></tr></thead>
    <tbody>${(acct.positions||[]).map(p => `<tr>
      <td>${p.market_slug}</td>
      <td><span class="badge ${p.side==='YES'?'b-ap':'b-a'}">${p.side}</span></td>
      <td class="num">${p.contracts}</td>
      <td class="num">${p.cost_usd!=null?'$'+Number(p.cost_usd).toFixed(2):'-'}</td>
    </tr>`).join('') || '<tr><td colspan="4" style="color:var(--muted);">No open positions.</td></tr>'}</tbody>`;
  document.getElementById('acct-ord-tbl').innerHTML = `
    <thead><tr><th>Market Slug</th><th>Intent</th><th class="num">YES Px</th><th class="num">Leaves</th><th>State</th><th></th></tr></thead>
    <tbody>${(acct.open_orders||[]).map(o => `<tr>
      <td>${o.market_slug||''}</td><td>${(o.intent||'').replace('ORDER_INTENT_','')}</td>
      <td class="num">${o.price_yes ?? '-'}</td><td class="num">${o.leaves_quantity ?? o.quantity ?? '-'}</td>
      <td>${(o.state||'').replace('ORDER_STATE_','')}</td>
      <td>${o.id && o.market_slug ? `<button class="btn-danger" onclick="cancelOpenOrder('${o.id}','${o.market_slug}')">Cancel</button>` : ''}</td>
    </tr>`).join('') || '<tr><td colspan="6" style="color:var(--muted);">No open orders.</td></tr>'}</tbody>`;
}

function _matchesSport(p, sp) {
  if (sp === 'ALL') return true;
  if (sp === 'NFL') return p.sport === 'NFL' || p.sport === 'NFL_PROPS';
  if (sp === 'NFL_GAMES') return p.sport === 'NFL';
  return p.sport === sp;
}

function _sportDisplayName(sp) {
  const m = { ALL: 'All Sports', NFL: 'NFL (Games + Props)', NFL_GAMES: 'NFL Games', NFL_PROPS: 'NFL Props', NBA: 'NBA', NHL: 'NHL', NCAAB: 'NCAAB' };
  return m[sp] || sp;
}

function _getAvailBudget() {
  const sb = parseFloat(document.getElementById('slate-budget')?.value);
  if (!isNaN(sb) && sb > 0) return sb;
  if (DATA && DATA.account && DATA.account.connected && DATA.account.buying_power != null) {
    return Number(DATA.account.buying_power);
  }
  return Math.max(0, parseFloat(document.getElementById('inp-bal')?.value) || 500);
}

function _getPlayBySlug(slug) {
  const all = [...(DATA?.best_value_bets || []), ...(DATA?.quarantined_plays || [])];
  return all.find(p => p.market_slug === slug) || null;
}

function _getSelectedPlays() {
  const bySlug = Object.fromEntries((DATA?.best_value_bets || []).map(p => [p.market_slug, p]));
  return [...SELECTED_SLUGS].map(s => bySlug[s]).filter(Boolean);
}

function setBvSport(sp) {
  CUR_BV_SPORT = sp;
  if (sp !== 'ALL' && CUR_BV_FILTER === 'SHARP') CUR_BV_FILTER = 'ALL';
  setBvFilter(CUR_BV_FILTER);
}

function setBoardLimit(v) {
  BOARD_LIMIT = Math.max(1, parseInt(v, 10) || 8);
  const sel = document.getElementById('bv-limit');
  if (sel) {
    if ([5, 8, 12, 999].includes(BOARD_LIMIT)) sel.value = String(BOARD_LIMIT);
  }
  renderBestValue();
}

function showMorePlays(extra) {
  BOARD_LIMIT = extra >= 999 ? 999 : BOARD_LIMIT + extra;
  const sel = document.getElementById('bv-limit');
  if (sel && BOARD_LIMIT >= 999) sel.value = '999';
  renderBestValue();
}

function setViewMode(m) {
  VIEW_MODE = m;
  document.getElementById('vw-cards').classList.toggle('active', m === 'cards');
  document.getElementById('vw-compact').classList.toggle('active', m === 'compact');
  renderBestValue();
}

function switchSlipTab(t) {
  CUR_SLIP_TAB = t;
  ['straight', 'parlay', 'rr', 'ladder'].forEach(k => {
    document.getElementById('st-' + k).classList.toggle('active', k === t);
    document.getElementById('slip-' + k + '-body').classList.toggle('hidden', k !== t);
  });
  renderBetSlip();
}

function setRRMode(m) {
  RR_MODE = m;
  ['2', '3', '23'].forEach(k => {
    document.getElementById('rr-m-' + k).classList.toggle('active', k === m);
  });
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

function _getMinBetUsd() {
  const v = parseFloat(document.getElementById('slate-min-bet')?.value);
  return (!isNaN(v) && v >= 5) ? v : 50;
}

function _defaultStakeForNewPick() {
  const avail = _getAvailBudget();
  const minBet = Math.min(_getMinBetUsd(), Math.max(5, avail));
  const n = Math.max(1, SELECTED_SLUGS.size);
  const raw = Math.round((avail / Math.max(4, n)) / 5) * 5;
  return Math.max(minBet, Math.min(100, raw || 75));
}

function setAllStakes(amt) {
  const selected = _getSelectedPlays();
  if (!selected.length) return;
  selected.forEach(p => { CUSTOM_STAKES[p.market_slug] = Number(amt); });
  renderBetSlip();
}

function toggleSlip(slug, ev) {
  if (ev) ev.stopPropagation();
  if (SELECTED_SLUGS.has(slug)) {
    SELECTED_SLUGS.delete(slug);
  } else {
    SELECTED_SLUGS.add(slug);
    if (!CUSTOM_STAKES[slug]) CUSTOM_STAKES[slug] = _defaultStakeForNewPick();
  }
  renderBestValue();
}

function quickPickTop(n) {
  const cleanVis = LAST_VISIBLE.filter(p => p.signal_rank > 0);
  SELECTED_SLUGS.clear();
  cleanVis.slice(0, n).forEach(p => {
    SELECTED_SLUGS.add(p.market_slug);
  });
  autoSplitCustomStakes('ev', false);
  renderBestValue();
}

function clearSlip() {
  SELECTED_SLUGS.clear();
  renderBestValue();
}

function setCustomStake(slug, val) {
  const v = Math.max(0, parseFloat(val) || 0);
  CUSTOM_STAKES[slug] = v;
  renderStraightSummaryOnly();
}

function autoSplitCustomStakes(mode = 'ev', rerender = true) {
  const selected = _getSelectedPlays();
  if (!selected.length) return;
  const budget = _getAvailBudget();
  const minBet = _getMinBetUsd();
  if (mode === 'equal') {
    const each = Math.round((budget / selected.length) * 100) / 100;
    selected.forEach(p => { CUSTOM_STAKES[p.market_slug] = each; });
  } else {
    const ws = selected.map(p => Math.max(0.2, Number(p.rec_units || 1.0) * Math.max(0.3, Number(p.value_score || 40) / 40.0)));
    const sumW = ws.reduce((a, b) => a + b, 0) || 1;
    // If budget can cover minBet for every selected bet, guarantee the floor and EV-weight the surplus!
    if (budget >= minBet * selected.length) {
      const surplus = budget - (minBet * selected.length);
      selected.forEach((p, i) => {
        CUSTOM_STAKES[p.market_slug] = Math.round((minBet + surplus * (ws[i] / sumW)) * 100) / 100;
      });
    } else {
      selected.forEach((p, i) => {
        CUSTOM_STAKES[p.market_slug] = Math.round((budget * (ws[i] / sumW)) * 100) / 100;
      });
    }
  }
  if (rerender) renderBetSlip();
}

function _combinations(arr, k) {
  const out = [];
  function rec(start, cur) {
    if (cur.length === k) { out.push([...cur]); return; }
    for (let i = start; i < arr.length; i++) {
      cur.push(arr[i]);
      rec(i + 1, cur);
      cur.pop();
    }
  }
  rec(0, []);
  return out;
}

function _getRRCombos(legs) {
  const sizes = RR_MODE === '2' ? [2] : (RR_MODE === '3' ? [3] : [2, 3]);
  let combos = [];
  sizes.forEach(k => {
    if (legs.length >= k) combos = combos.concat(_combinations(legs, k));
  });
  return combos;
}

function renderStraightSummaryOnly() {
  const selected = _getSelectedPlays();
  const style = document.getElementById('slate-style')?.value || 'maker';
  const avail = _getAvailBudget();
  const acctOk = Boolean(DATA && DATA.account && DATA.account.connected);
  let totalStake = 0;
  let totalPayout = 0;
  selected.forEach(p => {
    const stk = Number(CUSTOM_STAKES[p.market_slug] || 0);
    const px = style === 'maker' ? Number(p.maker_bid_price || p.price_paid || 0.5) : Number(p.effective_cost || p.price_paid || 0.5);
    const qty = stk > 0 && px > 0 ? Math.floor(stk / px) : 0;
    totalStake += stk;
    totalPayout += qty;
    const subEl = document.getElementById('st-sub-' + p.market_slug);
    if (subEl) subEl.textContent = `${qty} qty @ ${(px*100).toFixed(1)}c → $${qty.toFixed(0)} payout`;
  });
  const sumEl = document.getElementById('straight-summary');
  const btn = document.getElementById('btn-preview-straight');
  if (selected.length) {
    const over = totalStake > avail + 0.01;
    if (sumEl) {
      sumEl.innerHTML = `<div class="bar-row"><span>Total Stake (${selected.length} bet${selected.length>1?'s':''})</span><b class="${over?'neg':'pos'}">$${totalStake.toFixed(2)}</b></div>
        <div class="bar-row" style="color:var(--muted);margin-top:3px;"><span>Max Payout if All Win</span><b>$${totalPayout.toFixed(2)}</b></div>
        ${over ? `<div class="neg" style="font-size:11px;margin-top:4px;">Exceeds $${avail.toFixed(2)} budget — click EV Split or Equal above.</div>` : ''}`;
    }
    if (btn) {
      btn.disabled = !acctOk || totalStake < 0.5;
      btn.textContent = acctOk ? `Preview & Place ${selected.length} Bet${selected.length>1?'s':''} ($${totalStake.toFixed(2)}) →` : 'Connect Account to Preview & Place';
    }
  } else {
    const cleanVis = LAST_VISIBLE.filter(p => p.signal_rank > 0);
    if (sumEl) {
      sumEl.innerHTML = `<div style="color:var(--muted);">No individual bets checked. Click <b>+ Add</b> on 4&ndash;5 plays on the left, or click below to auto-size your <b>$${avail.toFixed(0)}</b> budget across the top visible <b>${_sportDisplayName(CUR_BV_SPORT)}</b> plays.</div>`;
    }
    if (btn) {
      btn.disabled = !acctOk || cleanVis.length === 0;
      btn.textContent = acctOk ? `Preview Top ${Math.min(BOARD_LIMIT, cleanVis.length)} ${_sportDisplayName(CUR_BV_SPORT)} Plays ($${avail.toFixed(0)}) →` : 'Connect Account to Preview & Place';
    }
  }
}

function renderBetSlip() {
  if (!DATA) return;
  const selected = _getSelectedPlays();
  const avail = _getAvailBudget();
  const acctOk = Boolean(DATA.account && DATA.account.connected);
  document.getElementById('slip-cnt').textContent = selected.length;
  document.getElementById('st-straight-cnt').textContent = selected.length;
  const bpNote = document.getElementById('slip-bp-note');
  if (bpNote) {
    bpNote.textContent = acctOk
      ? `$${Number(DATA.account.buying_power||0).toFixed(2)} buying power • ${DATA.trading_armed ? 'LIVE ARMED' : 'Dry-Run'}`
      : `Simulating $${avail.toFixed(0)} bankroll`;
  }

  // TOOL 1: Straight Bets
  const style = document.getElementById('slate-style')?.value || 'maker';
  const itemsEl = document.getElementById('straight-items');
  if (itemsEl) {
    if (selected.length) {
      itemsEl.innerHTML = selected.map(p => {
        const px = style === 'maker' ? Number(p.maker_bid_price || p.price_paid || 0.5) : Number(p.effective_cost || p.price_paid || 0.5);
        const stk = CUSTOM_STAKES[p.market_slug] != null ? CUSTOM_STAKES[p.market_slug] : _defaultStakeForNewPick();
        CUSTOM_STAKES[p.market_slug] = stk;
        const qty = stk > 0 && px > 0 ? Math.floor(stk / px) : 0;
        return `<div class="slip-item">
          <div class="slip-item-top">
            <div style="min-width:0;">
              <div style="font-weight:700;font-size:12.5px;">${escHtml(cleanSelection(p.selection))}</div>
              <div style="font-size:11px;color:var(--muted);">${p.sport} &bull; ${escHtml(p.matchup)} &bull; <span class="pos">${fmtPct(style==='maker'?p.maker_ev_pct:p.fee_adj_ev_pct)}</span></div>
            </div>
            <button class="slip-rm" title="Remove" onclick="toggleSlip('${p.market_slug}', event)">&times;</button>
          </div>
          <div class="slip-item-bot">
            <span id="st-sub-${p.market_slug}">${qty} qty @ ${(px*100).toFixed(1)}c → $${qty.toFixed(0)} payout</span>
            <label style="display:flex;align-items:center;gap:3px;color:var(--txt);font-weight:600;">$
              <input type="number" min="1" step="5" value="${Number(stk).toFixed(2)}" style="width:70px;padding:4px 6px;font-size:12px;" oninput="setCustomStake('${p.market_slug}', this.value)"/>
            </label>
          </div>
        </div>`;
      }).join('');
    } else {
      itemsEl.innerHTML = '';
    }
  }
  renderStraightSummaryOnly();

  // TOOL 2: Parlay / Combo Builder
  const parlayLegs = selected.length >= 2 ? selected.slice(0, 6) : [];
  const pLegsEl = document.getElementById('parlay-legs-list');
  const pBadge = document.getElementById('parlay-leg-badge');
  const pMetEl = document.getElementById('parlay-metrics');
  const pWarnEl = document.getElementById('parlay-corr-warn');
  const pRfqBtn = document.getElementById('btn-parlay-rfq');
  const pStrBtn = document.getElementById('btn-parlay-straight');
  const pStake = Math.max(1, parseFloat(document.getElementById('parlay-stake')?.value) || 25);

  if (pBadge) pBadge.textContent = `${parlayLegs.length} Leg${parlayLegs.length===1?'':'s'}`;
  if (pLegsEl) {
    if (parlayLegs.length) {
      pLegsEl.innerHTML = parlayLegs.map((l, idx) => `<div class="slip-item" style="padding:7px 9px;">
        <div class="slip-item-top">
          <div style="font-size:12px;"><b>${idx+1}. ${escHtml(cleanSelection(l.selection))}</b><div style="font-size:10.5px;color:var(--muted);">${l.sport} &bull; Fair ${(l.combined_prob*100).toFixed(1)}% &bull; Ask ${(l.price_paid*100).toFixed(1)}c</div></div>
          <button class="slip-rm" onclick="toggleSlip('${l.market_slug}', event)">&times;</button>
        </div>
      </div>`).join('');
    } else {
      pLegsEl.innerHTML = `<div class="m-box" style="color:var(--muted);">Click <b>+ Add</b> on <b>2&ndash;6 plays</b> on the left, or click <b>Top 2 / Top 3 / Top 4</b> above to build a live Polymarket US Parlay Combo.</div>`;
    }
  }

  if (parlayLegs.length >= 2) {
    const fairP = parlayLegs.reduce((a, l) => a * Math.max(0.02, Math.min(0.98, Number(l.combined_prob || 0.5))), 1.0);
    const impP = parlayLegs.reduce((a, l) => a * Math.max(0.02, Math.min(0.98, Number(l.price_paid || 0.5))), 1.0);
    const fairDec = 1.0 / Math.max(0.001, fairP);
    const impDec = 1.0 / Math.max(0.001, impP);
    const parlayEv = ((fairP / Math.max(0.001, impP)) - 1.0) * 100.0;
    const estPay = pStake * impDec;
    if (pMetEl) {
      pMetEl.innerHTML = [
        ['Fair Prob / Odds', `<span class="blue">${(fairP*100).toFixed(1)}%</span>`, `${probToAmerican(fairP)} (${fairDec.toFixed(2)}x)`],
        ['Implied Odds', `${probToAmerican(impP)}`, `${impDec.toFixed(2)}x est.`],
        ['Gross Edge', `<span class="${parlayEv>=0?'pos':'neg'}">${fmtPct(parlayEv)}</span>`, 'Before RFQ spread/fee'],
        ['Est. Payout', `<span class="pos">$${estPay.toFixed(2)}</span>`, `+$${(estPay - pStake).toFixed(2)} profit`],
      ].map(([l,v,s]) => `<div class="m-box"><div class="kpi-l">${l}</div><div class="kpi-v" style="font-size:15.5px;">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
    }
    const gameCounts = {};
    parlayLegs.forEach(l => { const g = l.event_slug || l.matchup || ''; if (g) gameCounts[g] = (gameCounts[g] || 0) + 1; });
    const sgpGames = Object.entries(gameCounts).filter(([,c]) => c >= 2);
    if (pWarnEl) {
      if (sgpGames.length) {
        pWarnEl.classList.remove('hidden');
        pWarnEl.innerHTML = `<b>Same-Game Correlation:</b> ${sgpGames.map(([g,c]) => `${c} legs in <code>${g}</code>`).join(', ')}. Live RFQ market-maker price will reflect SGP correlation.`;
      } else {
        pWarnEl.classList.add('hidden');
      }
    }
    if (pRfqBtn) {
      pRfqBtn.disabled = !acctOk;
      pRfqBtn.textContent = acctOk ? `Get Live Polymarket Combo Quote ($${pStake.toFixed(0)}) →` : 'Connect Account for Live Combo Quote';
    }
    if (pStrBtn) pStrBtn.disabled = !acctOk;
  } else {
    if (pMetEl) pMetEl.innerHTML = '';
    if (pWarnEl) pWarnEl.classList.add('hidden');
    if (pRfqBtn) { pRfqBtn.disabled = true; pRfqBtn.textContent = 'Select 2–6 Plays for Parlay Quote'; }
    if (pStrBtn) pStrBtn.disabled = true;
  }

  // TOOL 3: Round Robin Builder
  const rrLegs = selected.slice(0, 6);
  const rrStake = Math.max(1, parseFloat(document.getElementById('rr-stake')?.value) || 10);
  const rrSumEl = document.getElementById('rr-summary');
  const rrScenEl = document.getElementById('rr-scenarios');
  const rrListEl = document.getElementById('rr-combos-list');
  const rrRfqBtn = document.getElementById('btn-rr-rfq');
  const rrStrBtn = document.getElementById('btn-rr-straight');

  if (rrLegs.length < 3) {
    if (rrSumEl) rrSumEl.innerHTML = '';
    if (rrScenEl) rrScenEl.innerHTML = `<div style="color:var(--muted);">Select <b>3&ndash;6 plays</b> with <b>+ Add</b> (or click <b>Top 3 / Top 4 / Top 5</b> above) to build a Round Robin ticket.</div>`;
    if (rrListEl) rrListEl.innerHTML = '';
    if (rrRfqBtn) { rrRfqBtn.disabled = true; rrRfqBtn.textContent = 'Select 3–6 Plays for Round Robin'; }
    if (rrStrBtn) rrStrBtn.disabled = true;
  } else {
    const combos = _getRRCombos(rrLegs);
    const totalRisk = combos.length * rrStake;
    const comboMults = combos.map(c => 1.0 / c.reduce((a, l) => a * Math.max(0.02, Math.min(0.98, Number(l.price_paid || 0.5))), 1.0));
    const maxPayout = comboMults.reduce((a, m) => a + rrStake * m, 0);
    const nLegs = rrLegs.length;
    const minHit = RR_MODE === '3' ? 3 : 2;
    if (rrSumEl) {
      rrSumEl.innerHTML = [
        ['Combos', `<span class="blue">${combos.length} tickets</span>`, `${nLegs} legs (${RR_MODE==='23'?'2s & 3s':'By '+RR_MODE+'s'})`],
        ['Total Risk', `<b>$${totalRisk.toFixed(2)}</b>`, `$${rrStake.toFixed(0)} / combo`],
        ['Max Payout', `<span class="pos">$${maxPayout.toFixed(2)}</span>`, `If all ${nLegs}/${nLegs} hit`],
        ['Breakeven', `<span class="blue">${minHit}+ of ${nLegs}</span>`, 'Survives 1+ missed leg'],
      ].map(([l,v,s]) => `<div class="m-box"><div class="kpi-l">${l}</div><div class="kpi-v" style="font-size:15px;">${v}</div><div class="kpi-s">${s}</div></div>`).join('');
    }
    // Exact "If X of N Hit" scenario table
    const idxArr = rrLegs.map((_, i) => i);
    const scenRows = [];
    for (let h = nLegs; h >= minHit; h--) {
      const subsets = _combinations(idxArr, h);
      let minP = Infinity, maxP = 0, sumP = 0;
      subsets.forEach(winIdx => {
        const winSet = new Set(winIdx);
        let pay = 0;
        combos.forEach((c, ci) => {
          if (c.every(l => winSet.has(rrLegs.indexOf(l)))) pay += rrStake * comboMults[ci];
        });
        if (pay < minP) minP = pay;
        if (pay > maxP) maxP = pay;
        sumP += pay;
      });
      const avgP = sumP / Math.max(1, subsets.length);
      const netAvg = avgP - totalRisk;
      scenRows.push(`<tr><td><b>${h} of ${nLegs} hit</b></td><td class="num">$${minP.toFixed(0)}&ndash;$${maxP.toFixed(0)}</td><td class="num ${netAvg>=0?'pos':'neg'}">${fmt$(netAvg)} avg</td></tr>`);
    }
    if (rrScenEl) {
      rrScenEl.innerHTML = `<div style="font-weight:700;margin-bottom:5px;">"If X of ${nLegs} Hit" Payout Matrix</div>
        <table><thead><tr><th>Outcome</th><th class="num">Return Range</th><th class="num">Avg Net</th></tr></thead><tbody>${scenRows.join('')}</tbody></table>`;
    }
    if (rrListEl) {
      rrListEl.innerHTML = `<div style="font-weight:700;margin-bottom:5px;">Generated Combos (${combos.length})${combos.length>10?' <span class="warn">(RFQ batch max 10)</span>':''}</div>`
        + combos.map((c, i) => `<div class="bar-row" style="padding:3px 0;border-bottom:1px solid var(--border-soft);">
          <span style="min-width:0;"><b>#${i+1}</b> ${c.map(l => escHtml(cleanSelection(l.selection))).join(' + ')}</span>
          <span class="pos" style="white-space:nowrap;">${comboMults[i].toFixed(2)}x ($${(rrStake*comboMults[i]).toFixed(0)})</span>
        </div>`).join('');
    }
    if (rrRfqBtn) {
      const overCap = combos.length > 10;
      rrRfqBtn.disabled = !acctOk || combos.length === 0 || overCap;
      rrRfqBtn.textContent = !acctOk
        ? 'Connect Account for Live Quotes'
        : (overCap ? `Too Many Combos (${combos.length} > 10 max) — Pick ≤5 Legs` : `Get Live Quotes for All ${combos.length} Combos ($${totalRisk.toFixed(0)}) →`);
    }
    if (rrStrBtn) rrStrBtn.disabled = !acctOk;
  }

  // TOOL 4: Ladder Tool
  renderLadderTool();
}

function _buildPropLadderGroups() {
  const pool = [...(DATA?.best_value_bets || []), ...(DATA?.pending_plays || [])];
  const seen = new Set();
  const byKey = {};
  const rx = /^(.*?)\\s+(REC_YDS|RUSH_YDS|PASS_YDS|REC|PASS_TD|ANYTIME_TD|SCRIM_YDS|INT)\\s*(>=|<=|>|<)?\\s*(\\d+(?:\\.\\d+)?)/i;
  pool.forEach(p => {
    if (p.sport !== 'NFL_PROPS' || !p.market_slug || seen.has(p.market_slug)) return;
    seen.add(p.market_slug);
    const rawSel = cleanSelection(p.selection);
    const m = rawSel.match(rx);
    if (!m) return;
    const player = m[1].trim();
    const stat = m[2].toUpperCase();
    const op = m[3] || '>=';
    const line = parseFloat(m[4]);
    const key = `${player}__${stat}__${p.side || 'YES'}`;
    if (!byKey[key]) byKey[key] = { key, player, stat, op, side: p.side || 'YES', matchup: p.matchup || p.event_slug || '', rungs: [] };
    byKey[key].rungs.push({
      ...p,
      line,
      maker_px: Number(p.maker_bid_price || Math.max(0.01, Number(p.price_paid || 0.5) - 0.01)),
      fair_p: Number(p.combined_prob || p.blended_prob || 0.5),
    });
  });
  return Object.values(byKey)
    .filter(g => g.rungs.length >= 2)
    .map(g => {
      g.rungs.sort((a, b) => a.line - b.line);
      g.inverted = false;
      for (let i = 1; i < g.rungs.length; i++) {
        if (g.rungs[i - 1].price_paid < g.rungs[i].price_paid) g.inverted = true;
      }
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
    const prevVal = selEl.value;
    selEl.innerHTML = pool.slice(0, 30).map(p =>
      `<option value="${p.market_slug}">${p.sport} • ${escHtml(cleanSelection(p.selection))} (${(p.maker_bid_price*100).toFixed(1)}c Maker)</option>`
    ).join('') || '<option value="">No plays available</option>';
    if (prevVal && pool.some(p => p.market_slug === prevVal)) selEl.value = prevVal;
    else if (selected.length) selEl.value = selected[0].market_slug;
  }

  // Mode A: Price Entry Ladder preview
  const slug = selEl?.value || '';
  const p = pool.find(x => x.market_slug === slug);
  const prevEl = document.getElementById('lad-price-preview');
  const btnPrice = document.getElementById('btn-lad-price');
  if (p && prevEl) {
    const budget = Math.max(2, parseFloat(document.getElementById('lad-budget')?.value) || 100);
    const nRungs = Math.max(2, Math.min(6, parseInt(document.getElementById('lad-rungs')?.value || '4', 10)));
    const stepT = Math.max(1, parseInt(document.getElementById('lad-step')?.value || '1', 10));
    const curve = document.getElementById('lad-curve')?.value || 'front';
    const tick = Number(p.tick || 0.01);
    const topPx = Number(p.maker_bid_price || Math.max(0.01, Number(p.price_paid || 0.5) - tick));
    const ws = Array.from({length: nRungs}, (_, i) => curve === 'equal' ? 1 : (curve === 'back' ? i + 1 : nRungs - i));
    const wSum = ws.reduce((a, b) => a + b, 0);
    let totCost = 0, totQty = 0;
    const rows = ws.map((w, i) => {
      const rPx = Math.max(0.01, Math.round((topPx - i * stepT * tick) * 1000) / 1000);
      const rUsd = budget * (w / wSum);
      const qty = Math.floor(rUsd / rPx);
      const cost = qty * rPx;
      totCost += cost;
      totQty += qty;
      const pct = Math.round((w / wSum) * 100);
      return `<tr>
        <td><b>Rung ${i+1}</b></td>
        <td class="num blue"><b>${(rPx*100).toFixed(1)}c</b></td>
        <td class="num">$${cost.toFixed(2)} <span style="color:var(--muted);">(${pct}%)</span></td>
        <td class="num">${qty}</td>
      </tr>`;
    }).join('');
    const avgPx = totQty > 0 ? totCost / totQty : 0;
    prevEl.innerHTML = `<div class="bar-row" style="margin-bottom:6px;"><b>${escHtml(cleanSelection(p.selection))}</b><span class="pos">Avg ${(avgPx*100).toFixed(2)}c vs ${(p.price_paid*100).toFixed(1)}c Ask</span></div>
      <table><thead><tr><th>Rung</th><th class="num">Maker Bid</th><th class="num">Alloc</th><th class="num">Qty</th></tr></thead><tbody>${rows}</tbody></table>
      <div class="bar-row" style="margin-top:6px;color:var(--muted);"><span>Total: <b>$${totCost.toFixed(2)}</b> ($0 fee)</span><span><b>${totQty} qty</b> ($${totQty} max payout)</span></div>`;
    if (btnPrice) {
      btnPrice.disabled = !acctOk || totQty < 1;
      btnPrice.textContent = acctOk ? `Preview & Place All ${nRungs} Maker Rungs ($${totCost.toFixed(0)}) →` : 'Connect Account to Place Ladder';
    }
  } else if (prevEl) {
    prevEl.innerHTML = '<div style="color:var(--muted);">Select a play to preview a staggered $0-fee Maker Entry Ladder.</div>';
    if (btnPrice) btnPrice.disabled = true;
  }

  // Mode B: NFL Prop Alt-Lines
  PROP_LADDER_GROUPS = _buildPropLadderGroups();
  const pgSel = document.getElementById('lad-prop-group');
  if (pgSel) {
    const prevG = pgSel.value;
    pgSel.innerHTML = PROP_LADDER_GROUPS.map(g =>
      `<option value="${g.key}">${g.inverted ? '★ INVERTED • ' : ''}${escHtml(g.player)} ${g.stat} (${g.rungs.length} rungs)</option>`
    ).join('') || '<option value="">No multi-rung NFL props active right now</option>';
    if (prevG && PROP_LADDER_GROUPS.some(g => g.key === prevG)) pgSel.value = prevG;
  }
  renderPropLadderPane();
}

function renderPropLadderPane() {
  const acctOk = Boolean(DATA && DATA.account && DATA.account.connected);
  const key = document.getElementById('lad-prop-group')?.value || '';
  const grp = PROP_LADDER_GROUPS.find(g => g.key === key);
  const outEl = document.getElementById('lad-prop-preview');
  const btn = document.getElementById('btn-lad-prop');
  if (!grp || !outEl) {
    if (outEl) outEl.innerHTML = '<div style="color:var(--muted);">No NFL player currently has 2+ open alt-line prop rungs in this snapshot. Use <b>Price Entry</b> mode to ladder any NFL game or single prop with staggered $0-fee Maker bids.</div>';
    if (btn) btn.disabled = true;
    return;
  }
  const budget = Math.max(5, parseFloat(document.getElementById('lad-prop-budget')?.value) || 75);
  const curve = document.getElementById('lad-prop-curve')?.value || 'front';
  const n = grp.rungs.length;
  const ws = grp.rungs.map((_, i) => curve === 'equal' ? 1 : (curve === 'back' ? i + 1 : n - i));
  const wSum = ws.reduce((a, b) => a + b, 0);
  let cumPayout = 0, totCost = 0;
  const rows = grp.rungs.map((r, i) => {
    const alloc = budget * (ws[i] / wSum);
    const qty = Math.floor(alloc / Math.max(0.01, r.maker_px));
    const cost = qty * r.maker_px;
    totCost += cost;
    cumPayout += qty;
    return `<tr>
      <td><b>${grp.op}${r.line}</b></td>
      <td class="num blue">${(r.maker_px*100).toFixed(1)}c</td>
      <td class="num">$${cost.toFixed(0)} (${qty})</td>
      <td class="num pos"><b>$${cumPayout.toFixed(0)}</b></td>
    </tr>`;
  }).join('');
  outEl.innerHTML = `<div class="bar-row" style="margin-bottom:5px;"><b>${escHtml(grp.player)} ${grp.stat}</b>${grp.inverted ? '<span class="badge b-gold">INVERTED RUNG</span>' : ''}</div>
    <table><thead><tr><th>Milestone</th><th class="num">Maker</th><th class="num">Stake (Qty)</th><th class="num">If Hits</th></tr></thead><tbody>${rows}</tbody></table>
    <div style="margin-top:5px;color:var(--muted);">Total Ladder Cost: <b>$${totCost.toFixed(2)}</b> ($0 Maker fee) &bull; Sweep Payout: <b class="pos">$${cumPayout.toFixed(2)}</b></div>`;
  if (btn) {
    btn.disabled = !acctOk || totCost < 1;
    btn.textContent = acctOk ? `Preview & Place ${n}-Rung Prop Ladder ($${totCost.toFixed(0)}) →` : 'Connect Account to Place Ladder';
  }
}

function setBvFilter(f) {
  CUR_BV_FILTER = f;
  const all = DATA.best_value_bets || [];
  const quar = DATA.quarantined_plays || [];

  const sportDefs = [
    ['ALL', 'All Sports', all.length],
    ['NFL', 'NFL (Games + Props)', all.filter(p => p.sport === 'NFL' || p.sport === 'NFL_PROPS').length],
    ['NFL_GAMES', 'NFL Games', all.filter(p => p.sport === 'NFL').length],
    ['NFL_PROPS', 'NFL Props', all.filter(p => p.sport === 'NFL_PROPS').length],
    ['NBA', 'NBA', all.filter(p => p.sport === 'NBA').length],
    ['NHL', 'NHL', all.filter(p => p.sport === 'NHL').length],
    ['NCAAB', 'NCAAB', all.filter(p => p.sport === 'NCAAB').length],
  ];
  document.getElementById('sport-hub-tabs').innerHTML = sportDefs.map(([k, lbl, cnt]) =>
    `<button class="stab ${k===CUR_BV_SPORT?'active':''}" onclick="setBvSport('${k}')">${lbl} <span style="opacity:0.75;font-weight:500;">(${cnt})</span></button>`
  ).join('');

  const spClean = all.filter(p => _matchesSport(p, CUR_BV_SPORT));
  const spQuar = quar.filter(p => _matchesSport(p, CUR_BV_SPORT));
  const sharpCnt = spClean.filter(p => p.signal_rank >= 2).length;
  const goldCnt = spClean.filter(p => p.signal_rank === 3).length;
  const btns = [
    ['ALL', `All Clean (${spClean.length})`],
    ['SHARP', `Sharp (${sharpCnt})`],
    ['GOLD', `★ Gold (${goldCnt})`],
    ['QUAR', `Blocked (${spQuar.length})`],
  ];
  document.getElementById('bv-filters').innerHTML = btns.map(([k,lbl]) =>
    `<button class="tab ${k===CUR_BV_FILTER?'active':''}" onclick="setBvFilter('${k}')">${lbl}</button>`
  ).join('');

  const dSel = document.getElementById('bv-date');
  const curD = dSel.value || 'ALL';
  const dates = [...new Set([...spClean, ...spQuar].map(p => p.event_date).filter(Boolean))].sort();
  dSel.innerHTML = `<option value="ALL">All Dates (${dates.length})</option>` + dates.map((d, i) =>
    `<option value="${d}" ${d===curD?'selected':''}>${d}${i===0?' (Soonest)':''}</option>`
  ).join('');

  renderBestValue();
}

function renderBestValue() {
  if (!DATA) return;
  const bal = Math.max(0, parseFloat(document.getElementById('inp-bal').value) || 0);
  const mode = document.getElementById('inp-mode').value;
  const upct = Math.max(0.1, parseFloat(document.getElementById('inp-upct').value) || 2.0);
  const oneU = bal * (upct / 100.0);

  const allClean = DATA.best_value_bets || [];
  const quarList = DATA.quarantined_plays || [];
  const sortF = document.getElementById('bv-sort')?.value || 'score';
  const dateF = document.getElementById('bv-date')?.value || 'ALL';
  const searchQ = (document.getElementById('bv-search')?.value || '').trim().toLowerCase();
  const minMakerEv = parseFloat(document.getElementById('bv-minev')?.value || '0') || 0;

  let list = CUR_BV_FILTER === 'QUAR' ? [...quarList] : allClean.filter(p => {
    if (CUR_BV_FILTER === 'GOLD') return p.signal_rank === 3;
    if (CUR_BV_FILTER === 'SHARP') return p.signal_rank >= 2;
    return true;
  });
  list = list.filter(p => _matchesSport(p, CUR_BV_SPORT));
  if (dateF !== 'ALL') list = list.filter(p => String(p.event_date || '').startsWith(dateF));
  if (minMakerEv > 0 && CUR_BV_FILTER !== 'QUAR') list = list.filter(p => Number(p.maker_ev_pct || 0) >= minMakerEv);
  if (searchQ) {
    list = list.filter(p => `${p.selection||''} ${p.matchup||''} ${p.sport||''} ${p.market_type||''} ${p.pregame_notes||''}`.toLowerCase().includes(searchQ));
  }

  list.sort((a,b) => {
    if (sortF === 'ev') return (b.fee_adj_ev_pct||0) - (a.fee_adj_ev_pct||0);
    if (sortF === 'maker') return (b.maker_ev_pct||0) - (a.maker_ev_pct||0);
    if (sortF === 'edge') return (b.combined_edge_cents||0) - (a.combined_edge_cents||0);
    if (sortF === 'prob') return (b.combined_prob||0) - (a.combined_prob||0);
    if (sortF === 'depth') return (b.top3_book_depth_usd||0) - (a.top3_book_depth_usd||0);
    if (sortF === 'date') return String(a.event_date||'9').localeCompare(String(b.event_date||'9')) || (b.value_score||0) - (a.value_score||0);
    return (b.value_score||0) - (a.value_score||0) || (b.maker_ev_pct||0) - (a.maker_ev_pct||0);
  });

  LAST_VISIBLE = list;
  const shownList = list.slice(0, BOARD_LIMIT);
  const spClean = allClean.filter(p => _matchesSport(p, CUR_BV_SPORT));
  const spQuar = quarList.filter(p => _matchesSport(p, CUR_BV_SPORT));
  document.getElementById('bv-cnt').textContent = allClean.length;

  const minBet = _getMinBetUsd();
  const maxFundedN = bal >= minBet ? Math.max(1, Math.floor(bal / minBet)) : shownList.length;
  const fundedSet = new Set(shownList.filter(p => Number(p.rec_units || 0) > 0).slice(0, maxFundedN).map(p => p.market_slug));
  const fundedList = shownList.filter(p => fundedSet.has(p.market_slug));
  const totalW = fundedList.reduce((acc, p) => acc + ((p.rec_units || 0.5) * Math.min(2.5, Math.max(0.3, (p.value_score || 30) / 40.0))), 0);
  const calcStake = p => {
    const u = Number(p.rec_units || 0);
    if (u <= 0) return 0;
    if (mode === 'units') return Math.max(minBet <= bal ? minBet : 0, u * oneU);
    if (!fundedSet.has(p.market_slug) || totalW <= 0) return 0;
    const w = u * Math.min(2.5, Math.max(0.3, (p.value_score || 30) / 40.0));
    const effMin = Math.min(minBet, bal / Math.max(1, fundedList.length));
    const surplus = Math.max(0, bal - effMin * fundedList.length);
    const cap = mode === 'full_game' ? bal * 0.35 : Math.max(bal * 0.25, effMin);
    return Math.min(cap, effMin + surplus * (w / totalW));
  };

  const avgMakerEv = shownList.length ? (shownList.reduce((a,p) => a + Number(p.maker_ev_pct||0), 0) / shownList.length) : 0;
  const goldCnt = spClean.filter(p => p.signal_rank === 3).length;
  const spLbl = _sportDisplayName(CUR_BV_SPORT);
  document.getElementById('board-kpis').innerHTML = [
    [`${spLbl}`, `<span class="blue">Top ${shownList.length} of ${list.length}</span>`, `${goldCnt} ★ Gold &bull; ${spClean.length} clean`],
    ['Avg 0%-Fee Maker EV', `<span class="pos">${fmtPct(avgMakerEv)}</span>`, 'Across shown plays'],
    ['Bet Slip', `<span class="blue">${SELECTED_SLUGS.size} selected</span>`, 'Straight / Parlay / RR / Ladder'],
    ['Guardrail Blocked', `<span class="warn">${spQuar.length} plays</span>`, 'Quarantined at $0'],
  ].map(([l,v,s]) => `<div class="kpi"><div class="kpi-l">${l}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`).join('');

  const gridEl = document.getElementById('plays-grid');
  const compWrap = document.getElementById('plays-compact');
  const compTbl = document.getElementById('plays-compact-tbl');

  if (VIEW_MODE === 'compact') {
    gridEl.classList.add('hidden');
    compWrap.classList.remove('hidden');
    compTbl.innerHTML = `<thead><tr><th>Pick</th><th>Sport</th><th>Bet / Matchup</th><th class="num">Maker ($0)</th><th class="num">Fair</th><th class="num">Maker EV</th><th class="num">Score</th><th></th></tr></thead>
      <tbody>${shownList.map(p => {
        const inSlip = SELECTED_SLUGS.has(p.market_slug);
        const sCls = p.value_score >= 70 ? 'pos' : (p.value_score > 0 ? 'blue' : 'warn');
        const btn = p.signal_rank > 0 ? `<button class="slip-toggle ${inSlip?'in-slip':''}" onclick="toggleSlip('${p.market_slug}', event)">${inSlip ? '✓ Added' : '+ Add'}</button>` : '<span class="badge b-inj">$0</span>';
        return `<tr class="compact-row ${inSlip?'selected':''}" onclick="${p.signal_rank>0?`toggleSlip('${p.market_slug}', event)`:`openPlayModal('${p.market_slug}')`}">
          <td>${btn}</td>
          <td><span class="badge b-spt">${p.sport}</span><div style="font-size:10.5px;color:var(--muted);">${(p.event_date||'').slice(5)}</div></td>
          <td><b>${escHtml(cleanSelection(p.selection))}</b><div style="font-size:11px;color:var(--muted);">${escHtml(p.matchup)}</div></td>
          <td class="num blue"><b>${(p.maker_bid_price*100).toFixed(1)}c</b></td>
          <td class="num">${(p.combined_prob*100).toFixed(1)}%</td>
          <td class="num pos"><b>${fmtPct(p.maker_ev_pct)}</b></td>
          <td class="num ${sCls}"><b>${p.value_score>0?Number(p.value_score).toFixed(1):'0'}</b></td>
          <td><button class="qbtn" style="padding:3px 7px;font-size:11px;" onclick="event.stopPropagation();openPlayModal('${p.market_slug}')">Math</button></td>
        </tr>`;
      }).join('') || '<tr><td colspan="8" style="text-align:center;color:var(--muted);padding:16px;">No plays match these filters.</td></tr>'}</tbody>`;
  } else {
    gridEl.classList.remove('hidden');
    compWrap.classList.add('hidden');
    gridEl.innerHTML = shownList.map(p => {
      const stake = calcStake(p);
      const eff = Number(p.effective_cost || p.price_paid || 0.5);
      const mkrPx = Number(p.maker_bid_price || p.price_paid || 0.5);
      const qty = stake > 0 && mkrPx > 0 ? Math.floor(stake / mkrPx) : 0;
      const feeC = ((eff - Number(p.price_paid||0)) * 100).toFixed(2);
      const askPct = Math.round(Number(p.price_paid||0) * 100);
      const cmbPct = Math.round(Number(p.combined_prob||0) * 100);
      const pxField = p.side === 'YES' ? 'bestAsk' : '1 − bestBid';
      const anchorLbl = p.anchor_source === 'ESPN_BPI' ? 'ESPN BPI' : 'KenPom';
      const kpTag = p.kenpom_used ? ` <span class="badge b-a">${anchorLbl}</span>` : '';
      const heldTag = p.held_position ? ` <span class="badge b-ap">HELD ${p.held_position.contracts} ${p.held_position.side}</span>` : '';
      const ordTag = p.has_open_order ? ' <span class="badge b-inj">OPEN ORD</span>' : '';
      const sharpLbl = p.sharp_has_tier1 ? 'Pinnacle' : ((p.sharp_books||[]).length ? (p.sharp_books[0]==='draftkings'?'DraftKings':p.sharp_books[0]) : 'Books');
      const cleanSel = cleanSelection(p.selection);
      const inSlip = SELECTED_SLUGS.has(p.market_slug);
      const slipBtn = p.signal_rank > 0 ? `<button class="slip-toggle ${inSlip?'in-slip':''}" onclick="toggleSlip('${p.market_slug}', event)">${inSlip ? '✓ Added' : '+ Add'}</button>` : '';
      const intelLine = p.pregame_notes ? `<div style="font-size:11px;color:#cbd5e1;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.22);border-radius:7px;padding:4px 7px;"><b>Pre-Game:</b> ${escHtml(p.pregame_notes)}</div>` : '';
      const sCls = p.value_score >= 70 ? 'pos' : (p.value_score > 0 ? 'blue' : 'warn');
      return `<article class="play-card ${inSlip?'selected':''}" onclick="openPlayModal('${p.market_slug}')">
        <div class="pc-top">
          <div>
            <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">${sigBadge(p.signal)} <span class="badge b-spt">${p.sport} &bull; ${(p.event_date||'').slice(5)}</span>${kpTag}${heldTag}${ordTag}</div>
            <div class="pc-title">BET: ${escHtml(cleanSel)}</div>
            <div class="pc-sub">${escHtml(p.matchup)}${p.proj_score ? ' &bull; Sim ' + p.proj_score : ''}</div>
          </div>
          <div style="display:grid;justify-items:end;gap:4px;">
            ${slipBtn}
            <div class="score-box"><div class="kpi-l">Score</div><div class="score-num ${sCls}">${p.value_score > 0 ? Number(p.value_score).toFixed(1) : '0'}</div></div>
          </div>
        </div>
        ${intelLine}
        <div class="bar-box">
          <div class="bar-row"><span><b class="blue">Maker ${(p.maker_bid_price*100).toFixed(1)}c</b> <span style="color:var(--muted)">($0 fee &bull; ${fmtPct(p.maker_ev_pct)})</span></span><span>Fair <b class="blue">${(p.combined_prob*100).toFixed(1)}%</b></span></div>
          <div class="meter"><div class="meter-ask" style="width:${askPct}%"></div><div class="meter-edge" style="left:${Math.min(askPct,cmbPct)}%;width:${Math.max(2,Math.abs(cmbPct-askPct))}%"></div></div>
          <div class="bar-row" style="color:var(--muted);font-size:11.5px;">
            <span>Mod ${(p.raw_model_prob*100).toFixed(1)}%</span>
            <span>${sharpLbl} ${p.sharp_prob!=null ? (p.sharp_prob*100).toFixed(1)+'%' : 'n/a'}</span>
            <span class="pos"><b>Ask ${(p.price_paid*100).toFixed(1)}c (${fmtPct(p.fee_adj_ev_pct)})</b></span>
          </div>
        </div>
        <div class="bar-row" style="font-size:12px;">
          <div>${stake > 0 ? `<b>$${stake.toFixed(0)}</b> <span style="color:var(--muted)">(${qty} qty)</span>` : '<b class="warn">$0</b>'}</div>
          <div style="color:var(--muted);">Taker +${feeC}c &bull; Depth $${Math.round(p.top3_book_depth_usd||0).toLocaleString()}</div>
        </div>
        <div class="pc-foot"><span>${pxField} &bull; ${(p.snapshot_utc || '').slice(11,19)}Z</span><span class="blue">Math &amp; Order &rarr;</span></div>
      </article>`;
    }).join('') || '<div class="card" style="grid-column:1/-1;text-align:center;color:var(--muted);">No plays match these filters. Try lowering Min Maker EV or switching Sport / Date.</div>';
  }

  // Show More / Density footer bar
  const smBar = document.getElementById('show-more-bar');
  if (list.length > shownList.length) {
    smBar.classList.remove('hidden');
    smBar.innerHTML = `<span>Showing focused <b>Top ${shownList.length}</b> of <b>${list.length}</b> matching plays (highest edge first).</span>
      <div class="qbtns">
        <button class="qbtn" onclick="showMorePlays(8)">Show 8 More</button>
        <button class="qbtn" onclick="showMorePlays(999)">Show All ${list.length}</button>
      </div>`;
  } else {
    smBar.classList.add('hidden');
  }

  renderBetSlip();
}

function openPlayModal(slug) {
  const p = _getPlayBySlug(slug);
  if (!p) return;
  const bal = Math.max(0, parseFloat(document.getElementById('inp-bal').value) || 0);
  const upct = Math.max(0.1, parseFloat(document.getElementById('inp-upct').value) || 2.0);
  const stake = Number(p.rec_units||0) * (bal * upct / 100.0);
  const eff = Number(p.effective_cost || p.price_paid || 0.5);
  const mkrPx = Number(p.maker_bid_price || p.price_paid || 0.5);
  const qty = stake > 0 ? Math.max(1, Math.floor(stake / mkrPx)) : 10;
  const feeC = (eff - Number(p.price_paid||0)) * 100;
  const yesLimit = p.side === 'YES' ? p.price_paid : (1 - p.price_paid);
  const cleanSel = cleanSelection(p.selection);
  const acctConnected = Boolean(DATA && DATA.account && DATA.account.connected);
  document.getElementById('m-badges').innerHTML = `${sigBadge(p.signal)} <span class="badge b-spt">${p.sport} &bull; ${p.market_type||''}</span>` + (p.held_position ? ` <span class="badge b-ap">HELD ${p.held_position.contracts} ${p.held_position.side}</span>` : '');
  document.getElementById('m-title').textContent = `BET: ${cleanSel} — ${p.matchup}`;
  document.getElementById('m-sub').textContent = `Internal contract side: ${p.side} • slug: ${p.market_slug} • snapshot: ${p.snapshot_utc || ''}`;
  const mIntel = p.pregame_notes ? `<div class="m-box" style="border-color:rgba(56,189,248,0.35);"><b>Live Pre-Game Inputs Applied:</b><div style="color:#e2e8f0;margin-top:4px;">${escHtml(p.pregame_notes)}</div></div>` : '';
  const orderBox = acctConnected ? `
    <div class="m-box" style="border-color:rgba(34,197,94,0.35);display:grid;gap:8px;">
      <div class="bar-row"><b style="color:#4ade80;">Preview Polymarket US Order</b><span style="color:var(--muted);font-size:11px;">${DATA.trading_armed ? 'Live Orders Armed' : 'Safe Dry-Run Mode'}</span></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
        <label style="font-size:11.5px;">Price ($) <input id="so-px" type="number" step="${p.tick||0.01}" min="0.01" max="0.99" value="${mkrPx.toFixed(2)}" style="width:74px;background:var(--bg);border:1px solid var(--border);color:var(--txt);padding:4px 6px;border-radius:6px;"/></label>
        <label style="font-size:11.5px;">Contracts <input id="so-qty" type="number" step="1" min="1" value="${qty}" style="width:74px;background:var(--bg);border:1px solid var(--border);color:var(--txt);padding:4px 6px;border-radius:6px;"/></label>
        <select id="so-style" style="background:var(--bg);border:1px solid var(--border);color:var(--txt);padding:5px 7px;border-radius:6px;font-size:11.5px;">
          <option value="maker" selected>Maker Limit (GTC &bull; $0 fee)</option>
          <option value="ioc">Instant Limit (IOC)</option>
        </select>
        <button class="btn-primary" style="margin-left:auto;" onclick="previewSingleOrder('${p.market_slug}','${p.side}')">Preview Order &rarr;</button>
      </div>
    </div>` : '';
  document.getElementById('m-body').innerHTML = `
    <div class="m-box"><b>Why this shows up:</b><div style="color:var(--muted);margin-top:4px;">${escHtml(p.reason || '')}${p.proj_score ? ' Monte Carlo projection: ' + p.proj_score + '.' : ''}</div></div>
    ${mIntel}
    <div class="m-grid">
      <div class="m-box"><div class="kpi-l">Polymarket US Price</div><div class="kpi-v" style="font-size:18px;">${(p.price_paid*100).toFixed(1)}c</div><div class="kpi-s">${p.side==='YES'?'bestAsk (YES)':'1 − bestBid (NO)'}</div></div>
      <div class="m-box"><div class="kpi-l">API YES price.value</div><div class="kpi-v" style="font-size:18px;">$${yesLimit.toFixed(2)}</div><div class="kpi-s">${p.side==='YES'?'ORDER_INTENT_BUY_LONG':'ORDER_INTENT_BUY_SHORT'}</div></div>
      <div class="m-box"><div class="kpi-l">Effective Cost</div><div class="kpi-v" style="font-size:18px;">${(eff*100).toFixed(2)}c</div><div class="kpi-s">Ask + ${feeC.toFixed(2)}c taker fee</div></div>
      <div class="m-box"><div class="kpi-l">Combined Fair Prob</div><div class="kpi-v blue" style="font-size:18px;">${(p.combined_prob*100).toFixed(2)}%</div><div class="kpi-s">Mod ${(p.raw_model_prob*100).toFixed(1)}% / Shp ${p.sharp_prob!=null?(p.sharp_prob*100).toFixed(1)+'%':'n/a'}</div></div>
    </div>
    <div class="m-box" style="display:grid;gap:6px;font-variant-numeric:tabular-nums;">
      <div class="bar-row"><span>Taker Net EV%</span><b class="pos">${fmtPct(p.fee_adj_ev_pct)}</b></div>
      <div class="bar-row"><span>0%-Fee Maker Bid / EV%</span><b class="blue">${(p.maker_bid_price*100).toFixed(1)}c (${fmtPct(p.maker_ev_pct)})</b></div>
      <div class="bar-row"><span>Spread / Top-3 Book Depth</span><b>${Number(p.spread_cents||0).toFixed(1)}c / $${Math.round(p.top3_book_depth_usd||0).toLocaleString()}</b></div>
      <div class="bar-row" style="border-top:1px solid var(--border-soft);padding-top:6px;"><span>Sized for $${bal.toFixed(0)} Balance</span><b>${Number(p.rec_units||0).toFixed(1)}u = $${stake.toFixed(2)} (${qty} contracts @ Maker)</b></div>
    </div>
    ${orderBox}`;
  document.getElementById('modal-bg').classList.remove('hidden');
}
function closeModal() { document.getElementById('modal-bg').classList.add('hidden'); }
function closeOrderModal() { document.getElementById('order-modal-bg').classList.add('hidden'); }

async function _postCustomOrdersPreview(items, orderStyle, heading, btnEl) {
  const prevTxt = btnEl ? btnEl.textContent : '';
  if (btnEl) { btnEl.disabled = true; btnEl.textContent = `Previewing ${items.length} order(s)...`; }
  try {
    const r = await fetch('/api/order/preview-custom', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ items, order_style: orderStyle }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      alert('Preview error: ' + (data.error || r.statusText));
      return;
    }
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, heading);
  } catch (err) {
    alert('Preview request failed: ' + err);
  } finally {
    if (btnEl) btnEl.textContent = prevTxt;
    renderBetSlip();
  }
}

async function previewStraightSlip() {
  const selected = _getSelectedPlays();
  const style = document.getElementById('slate-style')?.value || 'maker';
  const btn = document.getElementById('btn-preview-straight');
  if (selected.length) {
    const items = selected
      .map(p => ({
        market_slug: p.market_slug,
        side: p.side,
        stake_usd: Number(CUSTOM_STAKES[p.market_slug] || 0),
        selection: p.selection,
        sport: p.sport,
        matchup: p.matchup,
      }))
      .filter(x => x.stake_usd >= 0.5);
    if (!items.length) { alert('Enter at least $1 stake on your selected bet(s).'); return; }
    await _postCustomOrdersPreview(items, style, `Custom Bet Slip Preview (${items.length} Bets)`, btn);
    return;
  }
  // Fallback: preview Top N visible plays of current sport
  const cleanVis = LAST_VISIBLE.filter(p => p.signal_rank > 0).slice(0, BOARD_LIMIT);
  if (!cleanVis.length) { alert('No eligible plays visible.'); return; }
  const budget = _getAvailBudget();
  if (btn) { btn.disabled = true; btn.textContent = `Previewing ${cleanVis.length} play(s)...`; }
  try {
    const r = await fetch('/api/order/preview-slate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        budget_usd: budget,
        order_style: style,
        sizing_strategy: 'ev_weighted',
        selected_slugs: cleanVis.map(p => p.market_slug),
        max_single_pct: 25,
        max_per_game_pct: 40,
        min_play_usd: _getMinBetUsd(),
        skip_existing: true,
      }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Preview error: ' + (data.error || r.statusText)); return; }
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, `Top ${cleanVis.length} ${_sportDisplayName(CUR_BV_SPORT)} Plays Preview`);
  } catch (err) {
    alert('Preview request failed: ' + err);
  } finally {
    renderBetSlip();
  }
}

async function previewParlayAsStraight() {
  const legs = _getSelectedPlays().slice(0, 6);
  if (legs.length < 2) return;
  const stake = Math.max(2, parseFloat(document.getElementById('parlay-stake')?.value) || 25);
  const each = Math.round((stake / legs.length) * 100) / 100;
  const items = legs.map(l => ({ market_slug: l.market_slug, side: l.side, stake_usd: each, selection: l.selection, sport: l.sport, matchup: l.matchup }));
  await _postCustomOrdersPreview(items, 'maker', `${legs.length} Parlay Legs as $0-Fee Straight Maker Orders`, document.getElementById('btn-parlay-straight'));
}

async function previewRRAsStraight() {
  const legs = _getSelectedPlays().slice(0, 6);
  if (legs.length < 3) return;
  const combos = _getRRCombos(legs);
  const rrStake = Math.max(1, parseFloat(document.getElementById('rr-stake')?.value) || 10);
  const totalRisk = combos.length * rrStake;
  const each = Math.round((totalRisk / legs.length) * 100) / 100;
  const items = legs.map(l => ({ market_slug: l.market_slug, side: l.side, stake_usd: each, selection: l.selection, sport: l.sport, matchup: l.matchup }));
  await _postCustomOrdersPreview(items, 'maker', `${legs.length} Round Robin Legs as $0-Fee Straight Makers`, document.getElementById('btn-rr-straight'));
}

async function previewPriceLadder() {
  const slug = document.getElementById('lad-play')?.value || '';
  const p = _getPlayBySlug(slug);
  if (!p) return;
  const btn = document.getElementById('btn-lad-price');
  const budget = Math.max(2, parseFloat(document.getElementById('lad-budget')?.value) || 100);
  const rungs = parseInt(document.getElementById('lad-rungs')?.value || '4', 10);
  const stepTicks = parseInt(document.getElementById('lad-step')?.value || '1', 10);
  const curve = document.getElementById('lad-curve')?.value || 'front';
  if (btn) { btn.disabled = true; btn.textContent = `Previewing ${rungs} Maker rungs...`; }
  try {
    const r = await fetch('/api/order/preview-ladder', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        market_slug: p.market_slug,
        side: p.side,
        budget_usd: budget,
        rungs,
        step_ticks: stepTicks,
        weight_curve: curve,
        selection: p.selection,
        sport: p.sport,
        matchup: p.matchup,
      }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Ladder preview error: ' + (data.error || r.statusText)); return; }
    CUR_PREVIEW = data;
    const avgStr = data.avg_entry_price ? ` • Avg ${(data.avg_entry_price*100).toFixed(2)}c` : '';
    renderOrderPreviewModal(data, `Maker Entry Ladder (${rungs} Rungs${avgStr})`);
  } catch (err) {
    alert('Ladder preview failed: ' + err);
  } finally {
    renderLadderTool();
  }
}

async function previewPropLadder() {
  const key = document.getElementById('lad-prop-group')?.value || '';
  const grp = PROP_LADDER_GROUPS.find(g => g.key === key);
  if (!grp) return;
  const budget = Math.max(5, parseFloat(document.getElementById('lad-prop-budget')?.value) || 75);
  const curve = document.getElementById('lad-prop-curve')?.value || 'front';
  const n = grp.rungs.length;
  const ws = grp.rungs.map((_, i) => curve === 'equal' ? 1 : (curve === 'back' ? i + 1 : n - i));
  const wSum = ws.reduce((a, b) => a + b, 0);
  const items = grp.rungs.map((r, i) => ({
    market_slug: r.market_slug,
    side: r.side,
    stake_usd: Math.round((budget * (ws[i] / wSum)) * 100) / 100,
    selection: r.selection,
    sport: r.sport,
    matchup: r.matchup,
  }));
  await _postCustomOrdersPreview(items, 'maker', `NFL Prop Alt-Line Ladder: ${grp.player} ${grp.stat}`, document.getElementById('btn-lad-prop'));
}

async function _requestComboQuotes(tickets, heading, btnEl) {
  const prevTxt = btnEl ? btnEl.textContent : '';
  if (btnEl) { btnEl.disabled = true; btnEl.textContent = `Requesting ${tickets.length} live RFQ quote(s)...`; }
  try {
    const r = await fetch('/api/combo/quote', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ tickets }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) { alert('Combo quote error: ' + (data.error || r.statusText)); return; }
    CUR_COMBO_QUOTE = data;
    renderComboQuoteModal(data, heading);
  } catch (err) {
    alert('Combo RFQ request failed: ' + err);
  } finally {
    if (btnEl) btnEl.textContent = prevTxt;
    renderBetSlip();
  }
}

async function requestParlayQuote() {
  const legs = _getSelectedPlays().slice(0, 6);
  if (legs.length < 2) return;
  const stake = Math.max(1, parseFloat(document.getElementById('parlay-stake')?.value) || 25);
  const tickets = [{
    label: `${legs.length}-Leg Parlay: ` + legs.map(l => cleanSelection(l.selection)).join(' + '),
    legs: legs.map(l => ({ market_slug: l.market_slug, side: l.side, selection: cleanSelection(l.selection) })),
    stake_usd: stake,
  }];
  await _requestComboQuotes(tickets, `Live Polymarket US ${legs.length}-Leg Parlay Quote`, document.getElementById('btn-parlay-rfq'));
}

async function requestRoundRobinQuotes() {
  const legs = _getSelectedPlays().slice(0, 6);
  if (legs.length < 3) return;
  const combos = _getRRCombos(legs);
  if (!combos.length || combos.length > 10) return;
  const rrStake = Math.max(1, parseFloat(document.getElementById('rr-stake')?.value) || 10);
  const tickets = combos.map((c, idx) => ({
    label: `RR #${idx+1}: ` + c.map(l => cleanSelection(l.selection)).join(' + '),
    legs: c.map(l => ({ market_slug: l.market_slug, side: l.side, selection: cleanSelection(l.selection) })),
    stake_usd: rrStake,
  }));
  await _requestComboQuotes(tickets, `Live Polymarket US Round Robin Quotes (${tickets.length} Combos)`, document.getElementById('btn-rr-rfq'));
}

function renderComboQuoteModal(data, heading) {
  const quoted = data.quoted || [];
  const unquoted = data.unquoted || [];
  const armed = Boolean(data.trading_armed);
  document.getElementById('om-title').textContent = heading;
  document.getElementById('om-sub').textContent = `${quoted.length} live Market-Maker RFQ quote(s) • Valid ~${data.expires_in_sec||30}s • Buying Power: $${Number(data.buying_power||0).toFixed(2)} • Fees: https://docs.polymarket.us/fees.md`;

  const rowsHtml = quoted.map(q => `<tr>
    <td><b>${escHtml(q.label || q.combo_id)}</b><div style="font-size:11px;color:var(--muted);">combo: ${q.combo_id} &bull; rfq: ${q.rfq_id}</div></td>
    <td class="num"><b>$${q.buy_price_str}</b><div style="font-size:11px;color:var(--muted);">buyPrice</div></td>
    <td class="num"><b>${Number(q.contracts||0).toFixed(2)}</b></td>
    <td class="num"><b>$${Number(q.stake_usd||0).toFixed(2)}</b></td>
    <td class="num pos"><b>$${Number(q.payout_usd||0).toFixed(2)}</b><div style="font-size:11px;color:var(--muted);">${Number(q.multiplier||0).toFixed(2)}x</div></td>
    <td style="font-size:11px;color:var(--muted);">${q.checked_utc||''}</td>
  </tr>`).join('');

  const unqHtml = unquoted.length ? `<div class="m-box"><b class="warn">Not Quoted (${unquoted.length}):</b><div style="color:var(--muted);margin-top:4px;font-size:11.5px;">${unquoted.map(u => `&bull; ${escHtml(u.label||'Combo')}: ${escHtml(u.reason||'No active MM quote')}`).join('<br/>')}</div></div>` : '';

  const actionHtml = !quoted.length
    ? `<div class="m-box"><b class="warn">No active Market-Maker RFQ quotes returned.</b><div style="color:var(--muted);margin-top:4px;">Market makers may not currently quote this specific leg combination. You can still place these legs as $0-fee Straight Maker orders from the Bet Slip.</div></div>`
    : `<div class="m-box" style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;border-color:${armed?'rgba(34,197,94,0.45)':'rgba(245,158,11,0.45)'};">
        <div>
          <div><b>Total Stake: $${Number(data.total_stake_usd||0).toFixed(2)}</b> &rarr; <b class="pos">Est. Max Payout: $${Number(data.total_est_payout_usd||0).toFixed(2)}</b></div>
          <div style="font-size:11.5px;color:var(--muted);margin-top:3px;">${armed ? 'LIVE TRADING IS ARMED. Accepting executes real-money Polymarket US Combo RFQ quote(s) ONCE (no auto-retry). Cash RFQ includes combo taker fee inside stake.' : 'SAFE DRY-RUN MODE: POLYMARKET_LIVE_TRADING=1 is NOT set. Clicking simulates accept & logs only.'}</div>
        </div>
        <button id="btn-confirm-combo" class="${armed ? 'btn-live' : 'btn-dry'}" onclick="acceptQuotedCombos()">${armed ? `Confirm &amp; Accept ${quoted.length} Live Combo(s) ($${Number(data.total_stake_usd||0).toFixed(2)})` : `Simulate Accept (${quoted.length} Dry-Run)`}</button>
      </div>`;

  document.getElementById('om-body').innerHTML = `
    ${quoted.length ? `<div class="scroll"><table><thead><tr><th>Combo / Legs</th><th class="num">MM Quote</th><th class="num">Contracts</th><th class="num">Stake</th><th class="num">Est. Payout</th><th>Quoted UTC</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>` : ''}
    ${unqHtml}
    ${actionHtml}
    <div id="om-results"></div>`;
  document.getElementById('order-modal-bg').classList.remove('hidden');
}

async function acceptQuotedCombos() {
  if (!CUR_COMBO_QUOTE || !CUR_COMBO_QUOTE.combo_token) return;
  const armed = Boolean(CUR_COMBO_QUOTE.trading_armed);
  const cnt = (CUR_COMBO_QUOTE.quoted || []).length;
  if (armed) {
    const ok = window.confirm(`Accept ${cnt} LIVE Polymarket US Combo RFQ quote(s) totaling $${Number(CUR_COMBO_QUOTE.total_stake_usd||0).toFixed(2)}?`);
    if (!ok) return;
  }
  const btn = document.getElementById('btn-confirm-combo');
  if (btn) { btn.disabled = true; btn.textContent = armed ? 'Accepting live combo quote(s)...' : 'Running dry-run...'; }
  const token = CUR_COMBO_QUOTE.combo_token;
  CUR_COMBO_QUOTE.combo_token = null;
  try {
    const r = await fetch('/api/combo/accept', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ combo_token: token, confirm_live: true }),
    });
    const res = await r.json();
    if (!r.ok || !res.ok) {
      document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${escHtml(res.error || r.statusText)}</div>`;
      return;
    }
    const items = (res.results || []).map(x => {
      const detail = x.submitted
        ? `Status: <b>${x.quote_status||'ACCEPTED'}</b> &bull; Order ID: <code>${x.order_id||'-'}</code> &bull; ${Number(x.contracts||0).toFixed(2)} @ $${x.buy_price_str}`
        : `${x.mode}: ${escHtml(x.reason || '')} ${x.action_required ? '<br/><b class="warn">'+escHtml(x.action_required)+'</b>' : ''}`;
      return `<tr><td><b>${escHtml(x.label||x.combo_id)}</b></td><td>$${Number(x.stake_usd||0).toFixed(2)}</td><td><span class="badge ${x.submitted?'b-ap':'b-inj'}">${x.mode}</span></td><td style="font-size:11.5px;">${detail}</td></tr>`;
    }).join('');
    document.getElementById('om-results').innerHTML = `<div class="m-box"><b>Combo RFQ Execution Results:</b><div class="scroll" style="margin-top:8px;"><table><thead><tr><th>Combo</th><th>Stake</th><th>Mode</th><th>Exchange Status</th></tr></thead><tbody>${items}</tbody></table></div></div>`;
    refresh();
  } catch (err) {
    document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Network / Ambiguous Error:</b> ${err}. DO NOT resubmit blindly — refresh Open Positions first.</div>`;
  }
}

async function previewSingleOrder(slug, side) {
  const p = _getPlayBySlug(slug) || {};
  const px = document.getElementById('so-px').value;
  const qty = parseFloat(document.getElementById('so-qty').value);
  const style = document.getElementById('so-style').value || 'maker';
  try {
    const r = await fetch('/api/order/preview', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        market_slug: slug,
        side,
        price_paid: String(px),
        quantity: qty,
        order_style: style,
        selection: p.selection || slug,
        sport: p.sport || '',
        matchup: p.matchup || '',
      }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      alert('Order preview rejected: ' + (data.error || r.statusText));
      return;
    }
    closeModal();
    CUR_PREVIEW = data;
    renderOrderPreviewModal(data, 'Single Order Preview');
  } catch (err) {
    alert('Order preview failed: ' + err);
  }
}

function renderOrderPreviewModal(data, heading) {
  const orders = data.orders || [];
  const skipped = data.skipped || [];
  const armed = Boolean(data.trading_armed);
  document.getElementById('om-title').textContent = heading;
  document.getElementById('om-sub').textContent = `${orders.length} previewed order(s) • Buying Power: $${Number(data.buying_power||0).toFixed(2)} • Valid for ${data.expires_in_sec||120}s • Fees: https://docs.polymarket.us/fees.md`;

  const rowsHtml = orders.map(o => `<tr>
    <td><b>BET: ${escHtml(cleanSelection(o.selection || o.market_slug))}</b><div style="font-size:11px;color:var(--muted);">${o.market_slug} (tick ${o.tick}, min ${o.min_qty})</div></td>
    <td>${o.side} <div style="font-size:11px;color:var(--muted);">${(o.order_payload?.intent||'').replace('ORDER_INTENT_','')}</div></td>
    <td class="num"><b>$${o.price_paid_str}</b><div style="font-size:11px;color:var(--muted);">YES $${o.yes_price_sent}</div></td>
    <td class="num"><b>${o.quantity}</b></td>
    <td>${o.post_only ? '<span class="badge b-ap">MAKER GTC ($0 fee)</span>' : '<span class="badge b-a">LIMIT IOC</span>'}<div style="font-size:11px;color:var(--muted);">${o.manual_order_indicator}</div></td>
    <td class="num"><b>$${Number(o.max_cost_before_fees||0).toFixed(2)}</b><div style="font-size:11px;color:var(--muted);">Fee $${Number(o.max_gross_fee||0).toFixed(2)}</div></td>
    <td style="font-size:11px;color:var(--muted);">Bid $${o.bbo_yes_bid} / Ask $${o.bbo_yes_ask}<br/>${o.bbo_checked_utc||''}</td>
  </tr>`).join('');

  const skippedHtml = skipped.length ? `<div class="m-box"><b class="warn">Skipped (${skipped.length}):</b><div style="color:var(--muted);margin-top:4px;font-size:11.5px;">${skipped.map(s => `&bull; ${escHtml(cleanSelection(s.selection||s.market_slug))}: ${escHtml(s.reason)}`).join('<br/>')}</div></div>` : '';

  const actionHtml = !orders.length
    ? `<div class="m-box"><b class="warn">No eligible orders passed live BBO &amp; buying-power checks.</b></div>`
    : `<div class="m-box" style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;border-color:${armed?'rgba(34,197,94,0.45)':'rgba(245,158,11,0.45)'};">
        <div>
          <div><b>Total Max Cost: $${Number(data.total_max_cost||0).toFixed(2)}</b> <span style="color:var(--muted);">(Before fees $${Number(data.total_max_cost_before_fees||0).toFixed(2)} + Max fee $${Number(data.total_max_gross_fee||0).toFixed(2)})</span></div>
          <div style="font-size:11.5px;color:var(--muted);margin-top:3px;">${armed ? 'LIVE TRADING IS ARMED. Clicking confirm submits real-money Polymarket US orders ONCE (no auto-retry).' : 'SAFE DRY-RUN MODE: POLYMARKET_LIVE_TRADING=1 is NOT set on the server. Submitting will simulate & log only (zero real orders).'}</div>
        </div>
        <button id="btn-confirm-submit" class="${armed ? 'btn-live' : 'btn-dry'}" onclick="submitPreviewedOrders()">${armed ? `Confirm &amp; Place ${orders.length} Live Order(s) ($${Number(data.total_max_cost||0).toFixed(2)})` : `Simulate Submit (${orders.length} Dry-Run)`}</button>
      </div>`;

  document.getElementById('om-body').innerHTML = `
    ${orders.length ? `<div class="scroll"><table><thead><tr><th>Bet / Market</th><th>Side</th><th class="num">Pay / YES</th><th class="num">Qty</th><th>Type / Indicator</th><th class="num">Max Cost</th><th>Live YES BBO</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>` : ''}
    ${skippedHtml}
    ${actionHtml}
    <div id="om-results"></div>`;
  document.getElementById('order-modal-bg').classList.remove('hidden');
}

async function submitPreviewedOrders() {
  if (!CUR_PREVIEW || !CUR_PREVIEW.preview_token) return;
  const armed = Boolean(CUR_PREVIEW.trading_armed);
  if (armed) {
    const ok = window.confirm(`Submit ${CUR_PREVIEW.orders.length} LIVE real-money Polymarket US order(s) totaling up to $${Number(CUR_PREVIEW.total_max_cost||0).toFixed(2)}?`);
    if (!ok) return;
  }
  const btn = document.getElementById('btn-confirm-submit');
  if (btn) { btn.disabled = true; btn.textContent = armed ? 'Submitting live order(s)...' : 'Running dry-run...'; }
  const token = CUR_PREVIEW.preview_token;
  CUR_PREVIEW.preview_token = null;
  try {
    const r = await fetch('/api/order/submit', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({preview_token: token, confirm_live: true}),
    });
    const res = await r.json();
    if (!r.ok || !res.ok) {
      document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${escHtml(res.error || r.statusText)}</div>`;
      return;
    }
    const items = (res.results || []).map(x => {
      const st = x.status || {};
      const detail = x.submitted
        ? `ID: <code>${x.order_id}</code> &bull; State: <b>${st.state||'SUBMITTED'}</b> &bull; Filled: ${st.cumQuantity ?? 0} &bull; Leaves: ${st.leavesQuantity ?? '-'} &bull; AvgPx: ${st.avgPx ?? '-'}`
        : `${x.mode}: ${escHtml(x.reason || '')} ${x.action_required ? '<br/><b class="warn">'+escHtml(x.action_required)+'</b>' : ''}`;
      return `<tr><td><b>${escHtml(cleanSelection(x.selection||x.market_slug))}</b></td><td>${x.quantity} @ $${x.price_paid_str}</td><td><span class="badge ${x.submitted?'b-ap':'b-inj'}">${x.mode}</span></td><td style="font-size:11.5px;">${detail}</td></tr>`;
    }).join('');
    document.getElementById('om-results').innerHTML = `<div class="m-box"><b>Execution Results:</b><div class="scroll" style="margin-top:8px;"><table><thead><tr><th>Bet</th><th>Order</th><th>Mode</th><th>Exchange Status</th></tr></thead><tbody>${items}</tbody></table></div></div>`;
    refresh();
  } catch (err) {
    document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Network / Ambiguous Error:</b> ${err}. DO NOT resubmit blindly — refresh Account / Open Orders first.</div>`;
  }
}

async function cancelOpenOrder(orderId, marketSlug) {
  const armed = Boolean(DATA && DATA.trading_armed);
  const ok = window.confirm(`${armed ? 'CANCEL LIVE' : 'Simulate cancel (DRY-RUN) of'} open order ${orderId} on ${marketSlug}?`);
  if (!ok) return;
  try {
    const r = await fetch('/api/order/cancel', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({order_id: orderId, market_slug: marketSlug, confirm_live: true}),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      alert('Cancel failed: ' + (data.error || r.statusText));
      return;
    }
    alert(data.canceled ? `Order ${orderId} canceled (state: ${(data.status||{}).state || 'CANCELED'}).` : `DRY-RUN: ${data.reason}`);
    refresh();
  } catch (err) {
    alert('Cancel request error: ' + err);
  }
}

function logit(p) { const c = Math.min(1-1e-6, Math.max(1e-6, p)); return Math.log(c/(1-c)); }
function sigmoid(x) { return 1/(1+Math.exp(-x)); }
function runCalc() {
  const mod = parseFloat(document.getElementById('c-mod').value)/100;
  const shp = parseFloat(document.getElementById('c-shp').value)/100;
  const w = parseFloat(document.getElementById('c-w').value)/100;
  const ask = parseFloat(document.getElementById('c-ask').value)/100;
  document.getElementById('c-mod-v').textContent = (mod*100).toFixed(1)+'%';
  document.getElementById('c-shp-v').textContent = (shp*100).toFixed(1)+'%';
  document.getElementById('c-w-v').textContent = `${Math.round(w*100)}% / ${Math.round((1-w)*100)}%`;
  document.getElementById('c-ask-v').textContent = (ask*100).toFixed(1)+'c';
  const cmb = sigmoid(w*logit(mod) + (1-w)*logit(shp));
  const fee = 0.0695 * ask * (1 - ask);
  const eff = Math.min(0.999, ask + fee);
  const ev = ((cmb / eff) - 1) * 100;
  const mkrBid = Math.max(0.01, ask - 0.01);
  const mkrEv = ((cmb / mkrBid) - 1) * 100;
  const kelly = cmb > eff ? Math.min(3.0, ((cmb - eff)/(1 - eff))*25.0) : 0;
  const gap = Math.abs(mod - shp)*100;
  const modEdge = (mod - eff)*100, shpEdge = (shp - eff)*100;
  let sig = 'MODEL EDGE', rank = 1, score = 0;
  if (gap > 12) { sig = 'CHECK INJURY ($0)'; rank = 0; }
  else if (shpEdge > 0 && modEdge > 0) { sig = 'GOLD: MODEL+SHARP'; rank = 3; }
  else if (shpEdge >= 0.5 && gap <= 6) { sig = 'SHARP VALUE'; rank = 2; }
  else if (modEdge > 1.5 && shp >= ask - 0.015) { sig = 'MODEL+SHARP LEAN'; rank = 2; }
  if (rank > 0 && ev > 0) {
    score = Math.min(100, Math.max(1, Math.min(40,ev*5) + Math.min(15,Math.max(0,mkrEv)) + (rank===3?25:(rank===2?16:6)) + Math.min(12,Math.max(0,shpEdge*3)) + 3 - Math.max(0,(gap-6)*2)));
  }
  const sEl = document.getElementById('c-sig');
  sEl.textContent = sig;
  sEl.className = 'kpi-v ' + (rank===3?'pos':(rank===2?'blue':(rank===0?'warn':'')));
  document.getElementById('c-score').textContent = score.toFixed(1);
  document.getElementById('c-cmb').textContent = (cmb*100).toFixed(2)+'%';
  document.getElementById('c-eff').textContent = (eff*100).toFixed(2)+'c';
  document.getElementById('c-fee').textContent = `Fee ${(fee*100).toFixed(2)}c / contract`;
  const evEl = document.getElementById('c-ev');
  evEl.textContent = (ev>=0?'+':'')+ev.toFixed(2)+'%';
  evEl.className = 'kpi-v ' + (ev>0?'pos':'neg');
  document.getElementById('c-mkr').textContent = (mkrEv>=0?'+':'')+mkrEv.toFixed(2)+'%';
  document.getElementById('c-kelly').textContent = `0.25x Kelly: ${kelly.toFixed(2)}%`;
  document.getElementById('c-note').textContent = rank === 0
    ? `Blocked: Model vs. Pinnacle gap is ${gap.toFixed(1)}% (>12% guardrail). Likely unmodeled injury/lineup news.`
    : `Model vs. Pinnacle gap: ${gap.toFixed(1)}%. Combined fair (${(cmb*100).toFixed(1)}%) vs effective cost (${(eff*100).toFixed(2)}c) = ${((cmb-eff)*100).toFixed(2)}c net edge.`;
}

function renderKPIs(d) {
  const o = d.overall, c = d.clean_tiers, lr = d.learning || {}, lc = d.learning_clean || {};
  const cards = [
    ['Clean Tiers (A+/A/B)', `<span class="${cls(c.taker_pnl_usd)}">${fmt$(c.taker_pnl_usd)}</span>`, `${fmtU(c.units_net)} (${fmtPct(c.taker_roi_pct)} ROI) &bull; ${c.settled} settled`],
    ['Clean Win% vs Exp', `${c.win_rate_pct ?? 'n/a'}%`, `Expected ${c.exp_win_rate_pct ?? 'n/a'}% &bull; Gap ${c.calibration_gap_pct!=null?fmtPct(c.calibration_gap_pct):'n/a'}`],
    ['Avg Clean EV%', `<span class="pos">${c.avg_ev_pct!=null?fmtPct(c.avg_ev_pct):'n/a'}</span>`, `Maker EV ${c.avg_maker_ev_pct!=null?fmtPct(c.avg_maker_ev_pct):'n/a'}`],
    ['Mean CLV', `<span class="${cls(o.mean_clv_cents)}">${o.mean_clv_cents!=null?(o.mean_clv_cents>=0?'+':'')+o.mean_clv_cents.toFixed(2)+'c':'n/a'}</span>`, `${o.clv_count} closes &bull; Beat Close ${o.beat_close_pct ?? 'n/a'}%`],
    ['Clean Optimal Blend', `${lc.ready ? Math.round(lc.optimal_blend_weight*100)+'%' : 'n/a'}`, lc.ready ? `Model weight on N=${lc.n_usable} clean` : `Need 10+ clean settled`],
    ['Overall Brier', `${o.brier!=null?o.brier.toFixed(4):'n/a'}`, lr.ready ? `Market ${lr.market_brier.toFixed(4)} &bull; Skill ${lr.brier_skill_vs_market>=0?'+':''}${lr.brier_skill_vs_market}` : ''],
  ];
  document.getElementById('kpis').innerHTML = cards.map(([l,v,s]) =>
    `<div class="kpi"><div class="kpi-l">${l}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`
  ).join('');
}

function renderChart(curve) {
  const svg = document.getElementById('eq-chart');
  if (!curve || curve.length < 2) {
    svg.innerHTML = `<text x="350" y="115" text-anchor="middle" fill="#94a3b8" font-size="13">Waiting for settled trades...</text>`;
    return;
  }
  const vals = curve.flatMap(p => [p.taker_cum, p.maker_cum, p.clean_taker_cum, 0]);
  const mn = Math.min(...vals) - 5, mx = Math.max(...vals) + 5;
  const W = 700, H = 220, pad = 34;
  const x = i => pad + (i / (curve.length - 1)) * (W - 2*pad);
  const y = v => H - pad - ((v - mn) / Math.max(1, mx - mn)) * (H - 2*pad);
  const path = key => curve.map((p,i) => `${i===0?'M':'L'}${x(i).toFixed(1)},${y(p[key]).toFixed(1)}`).join(' ');
  const y0 = y(0).toFixed(1);
  svg.innerHTML = `
    <line x1="${pad}" y1="${y0}" x2="${W-pad}" y2="${y0}" stroke="#334155" stroke-dasharray="4 4"/>
    <text x="6" y="${y0}" fill="#64748b" font-size="11">$0</text>
    <text x="6" y="${pad}" fill="#64748b" font-size="11">$${mx.toFixed(0)}</text>
    <text x="6" y="${H-pad}" fill="#64748b" font-size="11">$${mn.toFixed(0)}</text>
    <path d="${path('taker_cum')}" fill="none" stroke="#94a3b8" stroke-width="1.8"/>
    <path d="${path('maker_cum')}" fill="none" stroke="#22c55e" stroke-width="2.2"/>
    <path d="${path('clean_taker_cum')}" fill="none" stroke="#38bdf8" stroke-width="2.6"/>`;
}

function renderRecs(recs) {
  document.getElementById('recs').innerHTML = (recs||[]).map(r =>
    `<div class="rec ${r.severity}"><div class="rec-t">${r.title}</div><div class="rec-d">${r.detail}</div></div>`
  ).join('') || '<div class="kpi-s">No calibration alerts.</div>';
}

function renderBreakdown(key) {
  CUR_BREAK = key;
  const map = DATA[key] || {};
  const rows = Object.entries(map).map(([k, s]) => `<tr>
    <td><b>${k}</b></td>
    <td class="num">${s.settled} / ${s.pending}p</td>
    <td class="num pos">${s.avg_ev_pct!=null?fmtPct(s.avg_ev_pct):'-'}</td>
    <td class="num ${cls(s.units_net)}">${s.units_risked>0?fmtU(s.units_net):'-'}</td>
    <td class="num">${s.win_rate_pct ?? 'n/a'}% <span style="color:var(--muted)">(${s.exp_win_rate_pct ?? '-'}%)</span></td>
    <td class="num ${cls(s.taker_pnl_usd)}">${fmt$(s.taker_pnl_usd)} (${fmtPct(s.taker_roi_pct)})</td>
    <td class="num ${cls(s.maker_pnl_usd)}">${fmt$(s.maker_pnl_usd)}</td>
    <td class="num ${cls(s.mean_clv_cents)}">${s.mean_clv_cents!=null?(s.mean_clv_cents>=0?'+':'')+s.mean_clv_cents.toFixed(2)+'c':'-'}</td>
  </tr>`).join('');
  document.getElementById('break-tbl').innerHTML = `<thead><tr><th>Bucket</th><th class="num">Set/Pend</th><th class="num">Avg EV%</th><th class="num">Units</th><th class="num">Win% (Exp)</th><th class="num">Taker PnL (ROI)</th><th class="num">Maker PnL</th><th class="num">CLV</th></tr></thead><tbody>${rows}</tbody>`;
}

function switchBreak(key, btn) {
  btn.parentElement.querySelectorAll('button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderBreakdown(key);
}

function renderConfigs(cfgs) {
  document.getElementById('cfg-tbl').innerHTML = `<thead><tr><th>Model</th><th>Sport</th><th class="num">Feats</th><th class="num">Blend</th><th class="num">Min EV</th><th class="num">Depth</th></tr></thead>
  <tbody>${(cfgs||[]).map(c => `<tr><td><b>${c.model_version}</b></td><td>${c.sport}</td><td class="num">${c.n_features}</td><td class="num">${c.market_blend_weight ?? '-'}</td><td class="num">${c.min_ev_pct ?? '-'}%</td><td class="num">$${c.min_depth_usd ?? '-'}</td></tr>`).join('')}</tbody>`;
}

function renderPending() {
  if (!DATA) return;
  const bal = Math.max(0, parseFloat(document.getElementById('inp-bal').value) || 0);
  const mode = document.getElementById('inp-mode').value;
  const upct = Math.max(0.1, parseFloat(document.getElementById('inp-upct').value) || 2.0);
  const oneU = bal * (upct / 100.0);
  document.getElementById('unit-summary-pill').textContent =
    mode === 'units' ? `1.0u = $${oneU.toFixed(2)} • 2.0u = $${(oneU*2).toFixed(2)}` : `Deploying $${bal.toFixed(2)} (${mode})`;
  const list = (DATA.pending_plays || []).filter(p => CUR_SPORT === 'ALL' || p.sport === CUR_SPORT);
  document.getElementById('pending-cnt').textContent = list.length;
  document.getElementById('pending-tbl').innerHTML = `<thead><tr><th>Tier</th><th>Sport</th><th>Selection</th><th class="num">Ask</th><th class="num">Fair</th><th class="num">Taker EV%</th><th class="num">Maker EV%</th><th class="num">Units</th><th class="num">Stake</th></tr></thead>
  <tbody>${list.map(p => {
    const u = Number(p.unit_size || 0);
    const stake = u * oneU;
    return `<tr><td>${tierBadge(p.confidence_tier)}</td><td>${p.sport}</td><td title="${p.market_slug}">${p.selection}</td>
    <td class="num">${(p.price_paid*100).toFixed(1)}c</td><td class="num">${(p.blended_prob*100).toFixed(1)}c</td>
    <td class="num pos"><b>${fmtPct(p.fee_adj_ev_pct)}</b></td><td class="num blue">${p.maker_ev_pct!=null?fmtPct(p.maker_ev_pct):'-'}</td>
    <td class="num purp">${u.toFixed(1)}u</td><td class="num"><b>$${stake.toFixed(2)}</b></td></tr>`;
  }).join('')}</tbody>`;
}

function setSportFilter(sp) {
  CUR_SPORT = sp;
  const sports = ['ALL', ...new Set((DATA.pending_plays || []).map(p => p.sport))];
  document.getElementById('sport-filters').innerHTML = sports.map(s => `<button class="tab ${s===CUR_SPORT?'active':''}" onclick="setSportFilter('${s}')">${s}</button>`).join('');
  renderPending();
}

function renderSettledAndAudit(d) {
  document.getElementById('settled-tbl').innerHTML = `<thead><tr><th>Date</th><th>Sport</th><th>Selection</th><th class="num">EV%</th><th>Res</th><th class="num">Taker</th><th class="num">CLV</th></tr></thead>
  <tbody>${(d.recent_settled||[]).map(t => `<tr><td>${t.event_date||''}</td><td>${t.sport}</td><td>${t.selection}</td>
  <td class="num pos">${t.fee_adj_ev_pct!=null?fmtPct(t.fee_adj_ev_pct):'-'}</td><td class="${t.status==='WON'?'pos':'neg'}"><b>${t.status}</b></td>
  <td class="num ${cls(t.paper_pnl_usd)}">${fmt$(t.paper_pnl_usd)}</td><td class="num ${cls(t.clv_cents)}">${t.clv_cents!=null?(t.clv_cents>=0?'+':'')+t.clv_cents.toFixed(1)+'c':'-'}</td></tr>`).join('')}</tbody>`;
  const bs = d.bot_spend || {};
  document.getElementById('bot-spend-pill').textContent = bs.total_spent_usd ? `Persisted Spend: $${bs.total_spent_usd}` : 'Read-Only';
  document.getElementById('audit-tbl').innerHTML = `<thead><tr><th>UTC</th><th>Event</th><th>Slug</th><th>Order ID</th></tr></thead>
  <tbody>${(d.bot_audit_tail||[]).map(a => `<tr><td>${(a.timestamp_utc||'').slice(11,19)}</td><td>${a.event||''}</td><td>${(a.slug||'').slice(-26)}</td><td>${a.order_id||'-'}</td></tr>`).join('') || '<tr><td colspan="4" style="color:var(--muted);">No local bot audit entries.</td></tr>'}</tbody>`;
}

async function refresh() {
  if (window.__STATIC_OVERVIEW__) {
    DATA = window.__STATIC_OVERVIEW__;
  } else {
    const res = await fetch('/api/overview');
    DATA = await res.json();
  }
  document.getElementById('updated-pill').textContent = (window.__STATIC_OVERVIEW__ ? 'Snapshot • ' : 'Live • ') + DATA.generated_utc;
  const dp = document.getElementById('daemon-pill');
  const ds = DATA.daemon_status || {};
  dp.textContent = ds.last_heartbeat_utc ? `24/7 Loop: ${ds.status}` : '24/7 Cloud Ready';
  dp.className = 'pill' + (ds.status === 'IDLE_WAITING' || ds.status === 'RUNNING' || window.__STATIC_OVERVIEW__ ? ' live' : '');
  renderAccount(DATA.account);
  renderKPIs(DATA);
  setBvFilter(CUR_BV_FILTER);
  renderChart(DATA.equity_curve);
  renderRecs(DATA.recommendations);
  renderBreakdown(CUR_BREAK);
  renderConfigs(DATA.model_configs);
  setSportFilter(CUR_SPORT);
  renderSettledAndAudit(DATA);
  runCalc();
}
refresh();
if (!window.__STATIC_OVERVIEW__) {
  setInterval(refresh, 60000);
}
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
    PREVIEW_TTL_SECONDS = 120.0
    COMBO_TTL_SECONDS = 30.0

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
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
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
