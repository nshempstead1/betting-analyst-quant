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
  .wrap { max-width:1360px; margin:0 auto; padding:16px 18px 64px; display:grid; gap:16px; }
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
  .qbtn { cursor:pointer; background:var(--bg); border:1px solid var(--border); color:var(--muted); padding:5px 9px; border-radius:7px; font-size:12px; }
  .qbtn:hover { color:var(--txt); border-color:var(--blue); }
  nav.main-tabs { display:flex; gap:8px; overflow-x:auto; padding-bottom:2px; }
  .ntab { cursor:pointer; background:var(--card); border:1px solid var(--border); color:var(--muted); padding:9px 15px; border-radius:10px; font-size:13px; font-weight:600; white-space:nowrap; }
  .ntab.active { background:var(--accent); border-color:var(--accent); color:#fff; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px 18px; }
  .acct-card { background:linear-gradient(180deg,#0f221d 0%,var(--card) 100%); border:1px solid #15803d; border-radius:14px; padding:16px 18px; }
  .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; }
  .kpi { background:var(--surface); border:1px solid var(--border-soft); border-radius:11px; padding:12px 14px; }
  .kpi-l { font-size:11.5px; color:var(--muted); text-transform:uppercase; letter-spacing:0.6px; }
  .kpi-v { font-size:22px; font-weight:700; margin-top:4px; font-variant-numeric:tabular-nums; }
  .kpi-s { font-size:12px; color:var(--muted); margin-top:3px; }
  .pos { color:var(--green); } .neg { color:var(--red); } .warn { color:var(--amber); } .blue { color:var(--blue); } .purp { color:var(--purple); }
  .two-col { display:grid; grid-template-columns:1.2fr 1fr; gap:16px; }
  @media (max-width:960px) { .two-col { grid-template-columns:1fr; } }
  h2 { margin:0 0 12px; font-size:14px; font-weight:700; letter-spacing:0.2px; color:var(--txt); display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  .fbar { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px 14px; display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }
  .tabs { display:flex; gap:6px; flex-wrap:wrap; }
  .tab { cursor:pointer; background:var(--surface); border:1px solid var(--border); color:var(--muted); padding:6px 11px; border-radius:8px; font-size:12px; font-weight:600; }
  .tab.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  .plays-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(330px,1fr)); gap:13px; }
  .play-card { background:var(--card); border:1px solid var(--border); border-radius:13px; padding:14px 16px; display:grid; gap:11px; cursor:pointer; transition:border-color 0.15s; }
  .play-card:hover { border-color:var(--blue); }
  .pc-top { display:flex; justify-content:space-between; gap:10px; align-items:flex-start; }
  .pc-title { font-size:16px; font-weight:700; margin-top:5px; }
  .pc-sub { font-size:12px; color:var(--muted); margin-top:2px; }
  .score-box { text-align:right; flex-shrink:0; }
  .score-num { font-size:22px; font-weight:800; font-variant-numeric:tabular-nums; }
  .bar-box { background:var(--surface); border:1px solid var(--border-soft); border-radius:10px; padding:10px 12px; display:grid; gap:7px; font-size:12px; font-variant-numeric:tabular-nums; }
  .bar-row { display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; }
  .meter { position:relative; height:9px; border-radius:999px; background:#24324f; overflow:hidden; }
  .meter-ask { position:absolute; top:0; left:0; height:100%; background:#64748b; opacity:0.55; }
  .meter-edge { position:absolute; top:0; height:100%; background:var(--green); }
  .pc-foot { display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; font-size:12px; color:var(--muted); border-top:1px solid var(--border-soft); padding-top:8px; }
  .badge { font-size:11px; padding:2px 8px; border-radius:6px; font-weight:600; display:inline-block; }
  .b-gold { background:#422006; color:#facc15; border:1px solid #eab308; }
  .b-sharp { background:#064e3b; color:#34d399; border:1px solid #10b981; }
  .b-mod { background:#1e1b4b; color:#c4b5fd; border:1px solid #6366f1; }
  .b-inj { background:#451a03; color:#fbbf24; border:1px solid #d97706; }
  .b-ap { background:#052e16; color:#4ade80; border:1px solid #16a34a; }
  .b-a { background:#082f49; color:#38bdf8; border:1px solid #0284c7; }
  .b-b { background:#1e1b4b; color:#a5b4fc; border:1px solid #4f46e5; }
  .b-spt { background:var(--surface); color:var(--muted); border:1px solid var(--border); }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:8px 7px; border-bottom:1px solid var(--border-soft); }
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
  .modal-wide { max-width:860px; }
  .m-grid { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  .m-box { background:var(--surface); border:1px solid var(--border-soft); border-radius:10px; padding:10px 12px; font-size:12px; }
  .btn-primary { background:var(--accent); color:#fff; border:none; border-radius:9px; padding:8px 14px; font-weight:700; font-size:12.5px; cursor:pointer; }
  .btn-primary:hover { filter:brightness(1.1); }
  .btn-primary:disabled { opacity:0.45; cursor:not-allowed; }
  .btn-live { background:#16a34a; color:#fff; border:none; border-radius:9px; padding:9px 16px; font-weight:700; font-size:13px; cursor:pointer; }
  .btn-live:hover { background:#15803d; }
  .btn-live:disabled { opacity:0.45; cursor:not-allowed; }
  .btn-dry { background:#b45309; color:#fff; border:none; border-radius:9px; padding:9px 16px; font-weight:700; font-size:13px; cursor:pointer; }
  .btn-danger { background:rgba(239,68,68,0.14); color:#fca5a5; border:1px solid rgba(239,68,68,0.35); border-radius:7px; padding:3px 8px; font-size:11px; font-weight:600; cursor:pointer; }
  .slate-bar { background:linear-gradient(135deg, rgba(37,99,235,0.14), rgba(17,26,46,0.96)); border:1px solid rgba(56,189,248,0.35); border-radius:12px; padding:12px 14px; display:grid; gap:10px; font-size:12.5px; }
  .slate-bar input, .slate-bar select { background:var(--bg); border:1px solid var(--border); color:var(--txt); padding:6px 8px; border-radius:8px; font-size:12.5px; }
  .sport-hub { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .stab { background:var(--surface); border:1px solid var(--border); color:var(--muted); padding:8px 14px; border-radius:10px; font-weight:700; font-size:13px; cursor:pointer; transition:all .15s; }
  .stab:hover { border-color:var(--blue); color:var(--txt); }
  .stab.active { background:var(--accent); border-color:var(--accent); color:#fff; box-shadow:0 0 0 1px rgba(56,189,248,0.35); }
  .play-card.selected { border-color:var(--blue); box-shadow:0 0 0 1px rgba(56,189,248,0.55), 0 8px 24px rgba(56,189,248,0.12); background:linear-gradient(180deg, rgba(37,99,235,0.12), var(--card)); }
  .slip-toggle { background:var(--surface); border:1px solid var(--border); color:var(--muted); border-radius:7px; padding:3px 9px; font-size:11px; font-weight:700; cursor:pointer; }
  .slip-toggle:hover { border-color:var(--blue); color:#fff; }
  .slip-toggle.in-slip { background:rgba(56,189,248,0.2); border-color:var(--blue); color:#7dd3fc; }
  .chip-row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  .slip-chip { background:rgba(15,23,42,0.85); border:1px solid rgba(56,189,248,0.35); color:#e2e8f0; padding:4px 9px; border-radius:999px; font-size:11.5px; display:inline-flex; align-items:center; gap:6px; }
  .slip-chip button { background:none; border:none; color:#94a3b8; cursor:pointer; font-weight:700; padding:0; font-size:13px; line-height:1; }
  .slip-chip button:hover { color:#fca5a5; }
  .filter-strip { background:var(--surface); border:1px solid var(--border-soft); border-radius:12px; padding:10px 12px; display:flex; gap:10px; align-items:center; flex-wrap:wrap; justify-content:space-between; }
  .filter-strip input[type=text], .filter-strip select { background:var(--bg); border:1px solid var(--border); color:var(--txt); padding:6px 9px; border-radius:8px; font-size:12px; }
  .parlay-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:8px; }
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

  <!-- TAB 1: INTERACTIVE SPORT HUB, BET SLIP & PARLAY BUILDER -->
  <section id="tab-board" style="display:grid;gap:14px;">
    <!-- One-Click Sport Focus Tabs -->
    <div id="sport-hub-tabs" class="sport-hub"></div>

    <div class="kpi-grid" id="board-kpis"></div>

    <!-- Interactive Bet Slip & Parlay/Combo Builder -->
    <div id="slate-order-bar" class="slate-bar">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <div class="tabs" style="margin:0;">
          <button id="st-basket" class="tab active" onclick="switchSlipTab('basket')">Straight Maker Basket ($0 Fee) &bull; <span id="slip-cnt">0</span> selected</button>
          <button id="st-parlay" class="tab" onclick="switchSlipTab('parlay')">Parlay / Combo Builder</button>
        </div>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <button class="qbtn" onclick="selectVisibleToSlip()">+ Select All Visible</button>
          <button class="qbtn" onclick="clearSlip()">Clear Slip</button>
        </div>
      </div>
      <div id="slip-chips" class="chip-row"></div>

      <!-- Sub-tab A: Straight Maker Basket -->
      <div id="slip-basket-body" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
        <label style="display:flex;align-items:center;gap:5px;">Budget $
          <input id="slate-budget" type="number" min="5" step="10" style="width:92px;" placeholder="Available"/>
        </label>
        <label style="display:flex;align-items:center;gap:5px;">Split
          <select id="slate-split">
            <option value="ev_weighted" selected>EV-Weighted</option>
            <option value="equal">Equal Per Play</option>
          </select>
        </label>
        <label style="display:flex;align-items:center;gap:5px;">Order Type
          <select id="slate-style">
            <option value="maker" selected>Resting Maker Limit (GTC &bull; $0 Fee)</option>
            <option value="ioc">Instant Fill Limit (IOC)</option>
          </select>
        </label>
        <label style="display:flex;align-items:center;gap:5px;">Max/Bet %
          <input id="slate-max-single" type="number" value="25" min="5" max="100" step="5" style="width:62px;"/>
        </label>
        <label style="display:flex;align-items:center;gap:5px;color:var(--muted);cursor:pointer;">
          <input id="slate-skip-held" type="checkbox" checked/> Skip held/open
        </label>
        <button id="btn-preview-slate" class="btn-primary" style="margin-left:auto;" onclick="previewFullSlate()">Preview &amp; Place Plays &rarr;</button>
      </div>

      <!-- Sub-tab B: Parlay / Combo Builder -->
      <div id="slip-parlay-body" class="hidden" style="display:grid;gap:10px;">
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
          <label style="display:flex;align-items:center;gap:5px;">Parlay Stake $
            <input id="parlay-stake" type="number" value="50" min="1" step="10" style="width:85px;" oninput="renderBetSlip()"/>
          </label>
          <span id="parlay-leg-note" style="color:var(--muted);font-size:12px;">Select 2&ndash;6 plays with "+ Slip" to build a custom parlay (or uses top 3 visible plays).</span>
        </div>
        <div id="parlay-metrics" class="parlay-grid"></div>
        <div id="parlay-corr-warn" class="m-box hidden" style="border-color:rgba(245,158,11,0.45);color:#fcd34d;"></div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;font-size:11.5px;color:var(--muted);">
          <span>Polymarket US multi-leg Combos execute via the in-app Combo/RFQ engine (taker fees apply). Or place these exact legs right now as $0-fee Maker straight orders:</span>
          <button id="btn-parlay-straight" class="btn-primary" onclick="previewParlayAsStraight()">Preview &amp; Place These Legs as $0-Fee Straight Orders &rarr;</button>
        </div>
      </div>
    </div>

    <!-- Interactive Signal, Date, Search, Min-EV & Sort Controls -->
    <div class="filter-strip">
      <div id="bv-filters" class="tabs" style="margin:0;"></div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <input id="bv-search" type="text" placeholder="Search team, player, prop..." oninput="renderBestValue()" style="width:175px;"/>
        <select id="bv-date" onchange="renderBestValue()"></select>
        <label style="display:flex;align-items:center;gap:5px;font-size:12px;color:var(--muted);">
          Min Maker EV <b id="bv-minev-lbl" class="blue">0%</b>
          <input id="bv-minev" type="range" min="0" max="20" step="1" value="0" oninput="document.getElementById('bv-minev-lbl').textContent=this.value+'%';renderBestValue()" style="width:82px;accent-color:var(--blue);"/>
        </label>
        <select id="bv-sort" onchange="renderBestValue()">
          <option value="score">Sort: Value Score</option>
          <option value="maker">Sort: 0%-Fee Maker EV%</option>
          <option value="ev">Sort: Taker EV%</option>
          <option value="edge">Sort: Combined Edge (c)</option>
          <option value="prob">Sort: Fair Win %</option>
          <option value="depth">Sort: Book Depth ($)</option>
          <option value="date">Sort: Game Date (Soonest)</option>
        </select>
      </div>
    </div>

    <div id="plays-grid" class="plays-grid"></div>
    <div class="sub">Click <b>+ Slip</b> on any play to build your custom Bet Slip or Parlay, or click a sport tab like <b>NFL (Games + Props)</b> and click <b>Preview &amp; Place</b> to deploy your balance across that sport. Every order is live-previewed first and requires your explicit confirmation. Informational analytics only &mdash; not investment advice.</div>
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
let CUR_SLIP_TAB = 'basket';
let SELECTED_SLUGS = new Set();
let LAST_VISIBLE = [];
let ACCT_BAL_SYNCED = false;
let CUR_PREVIEW = null;
const cleanSelection = s => String(s || '').replace(/\s*\((YES|NO)\)\s*$/i, '').replace(/\bANYTIME_TD\s*<1\b/i, 'No Anytime TD').replace(/\bANYTIME_TD\s*>=1\b/i, 'Anytime TD');

const fmt$ = v => (v == null ? 'n/a' : (v >= 0 ? '+$' : '-$') + Math.abs(v).toFixed(2));
const fmtU = v => (v == null ? 'n/a' : (v >= 0 ? '+' : '') + Number(v).toFixed(2) + 'u');
const fmtPct = v => (v == null ? 'n/a' : (v >= 0 ? '+' : '') + Number(v).toFixed(1) + '%');
const cls = v => (v == null ? '' : (v > 0 ? 'pos' : (v < 0 ? 'neg' : '')));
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

function setBvSport(sp) {
  CUR_BV_SPORT = sp;
  if (sp !== 'ALL' && CUR_BV_FILTER === 'SHARP') CUR_BV_FILTER = 'ALL';
  setBvFilter(CUR_BV_FILTER);
}

function switchSlipTab(t) {
  CUR_SLIP_TAB = t;
  document.getElementById('st-basket').classList.toggle('active', t === 'basket');
  document.getElementById('st-parlay').classList.toggle('active', t === 'parlay');
  document.getElementById('slip-basket-body').classList.toggle('hidden', t !== 'basket');
  document.getElementById('slip-parlay-body').classList.toggle('hidden', t !== 'parlay');
  renderBetSlip();
}

function toggleSlip(slug, ev) {
  if (ev) ev.stopPropagation();
  if (SELECTED_SLUGS.has(slug)) SELECTED_SLUGS.delete(slug);
  else SELECTED_SLUGS.add(slug);
  renderBestValue();
}

function selectVisibleToSlip() {
  LAST_VISIBLE.forEach(p => { if (p.signal_rank > 0) SELECTED_SLUGS.add(p.market_slug); });
  renderBestValue();
}

function clearSlip() {
  SELECTED_SLUGS.clear();
  renderBestValue();
}

function renderBetSlip() {
  if (!DATA) return;
  const allClean = DATA.best_value_bets || [];
  const bySlug = Object.fromEntries(allClean.map(p => [p.market_slug, p]));
  const selected = [...SELECTED_SLUGS].map(s => bySlug[s]).filter(Boolean);
  document.getElementById('slip-cnt').textContent = selected.length;

  const chipsEl = document.getElementById('slip-chips');
  if (selected.length) {
    chipsEl.innerHTML = selected.map(p =>
      `<span class="slip-chip"><span><b>${p.sport}</b> &bull; ${cleanSelection(p.selection)} (${(p.maker_bid_price*100).toFixed(0)}c)</span><button onclick="toggleSlip('${p.market_slug}', event)">&times;</button></span>`
    ).join('');
  } else {
    const spLbl = _sportDisplayName(CUR_BV_SPORT);
    chipsEl.innerHTML = `<span style="color:var(--muted);font-size:12px;">No individual plays checked &mdash; action will deploy across the <b>${LAST_VISIBLE.length}</b> visible <b>${spLbl}</b> play(s) below, or click <b>+ Slip</b> on specific cards.</span>`;
  }

  const acctOk = Boolean(DATA.account && DATA.account.connected);
  const budgetVal = parseFloat(document.getElementById('slate-budget')?.value) || parseFloat(document.getElementById('inp-bal')?.value) || 0;
  const targetCnt = selected.length || LAST_VISIBLE.filter(p => p.signal_rank > 0).length;
  const targetLbl = selected.length ? `${selected.length} Selected Play(s)` : `${targetCnt} Visible ${_sportDisplayName(CUR_BV_SPORT)} Play(s)`;
  const btn = document.getElementById('btn-preview-slate');
  if (btn) {
    btn.disabled = !acctOk || targetCnt === 0;
    btn.textContent = acctOk ? `Preview & Place ${targetLbl} ($${budgetVal.toFixed(0)}) →` : 'Connect Account to Preview & Place';
  }

  // Parlay / Combo Builder math
  const parlayLegs = selected.length >= 2 ? selected.slice(0, 8) : LAST_VISIBLE.filter(p => p.signal_rank > 0).slice(0, 3);
  const pBtn = document.getElementById('btn-parlay-straight');
  if (pBtn) pBtn.disabled = !acctOk || parlayLegs.length === 0;

  if (CUR_SLIP_TAB !== 'parlay') return;
  const pStake = Math.max(1, parseFloat(document.getElementById('parlay-stake')?.value) || 50);
  const noteEl = document.getElementById('parlay-leg-note');
  const metEl = document.getElementById('parlay-metrics');
  const warnEl = document.getElementById('parlay-corr-warn');

  if (parlayLegs.length < 2) {
    noteEl.textContent = 'Select at least 2 clean plays with "+ Slip" to build a Parlay / Combo ticket.';
    metEl.innerHTML = '';
    warnEl.classList.add('hidden');
    return;
  }
  noteEl.innerHTML = (selected.length >= 2 ? `<b>Custom ${parlayLegs.length}-Leg Parlay</b> from your Bet Slip:` : `<b>Auto ${parlayLegs.length}-Leg Sample</b> (top visible ${_sportDisplayName(CUR_BV_SPORT)} plays &mdash; click "+ Slip" to customize):`)
    + ' ' + parlayLegs.map(l => cleanSelection(l.selection)).join(' + ');

  const fairP = parlayLegs.reduce((acc, l) => acc * Math.max(0.02, Math.min(0.98, Number(l.combined_prob || 0.5))), 1.0);
  const impP = parlayLegs.reduce((acc, l) => acc * Math.max(0.02, Math.min(0.98, Number(l.price_paid || 0.5))), 1.0);
  const fairDec = 1.0 / Math.max(0.001, fairP);
  const impDec = 1.0 / Math.max(0.001, impP);
  const parlayEv = ((fairP / Math.max(0.001, impP)) - 1.0) * 100.0;
  const estPayout = pStake * impDec;

  metEl.innerHTML = [
    ['Combined Fair Prob', `<span class="blue">${(fairP*100).toFixed(2)}%</span>`, `Fair Odds ${probToAmerican(fairP)} (${fairDec.toFixed(2)}x)`],
    ['Implied Multi-Leg Odds', `${probToAmerican(impP)}`, `${impDec.toFixed(2)}x (${(impP*100).toFixed(2)}% implied)`],
    ['Gross Parlay Edge', `<span class="${parlayEv>=0?'pos':'neg'}">${fmtPct(parlayEv)}</span>`, 'Before Polymarket Combo/RFQ fee'],
    ['Est. Payout on $' + pStake.toFixed(0), `<span class="pos">$${estPayout.toFixed(2)}</span>`, `+$${(estPayout - pStake).toFixed(2)} profit if all ${parlayLegs.length} hit`],
  ].map(([l,v,s]) => `<div class="m-box"><div class="kpi-l">${l}</div><div class="kpi-v" style="font-size:17px;">${v}</div><div class="kpi-s">${s}</div></div>`).join('');

  // Same-Game Correlation check
  const gameCounts = {};
  parlayLegs.forEach(l => { const g = l.event_slug || l.matchup || ''; if (g) gameCounts[g] = (gameCounts[g] || 0) + 1; });
  const sgpGames = Object.entries(gameCounts).filter(([,c]) => c >= 2);
  if (sgpGames.length) {
    warnEl.classList.remove('hidden');
    warnEl.innerHTML = `<b>Same-Game Parlay (SGP) Correlation Notice:</b> ${sgpGames.map(([g,c]) => `${c} legs share <code>${g}</code>`).join(', ')}. Same-game legs are statistically correlated (e.g. QB Pass Yds + WR Rec Yds move together; Under + WR Over oppose each other), so true joint odds differ from the independent product shown above.`;
  } else {
    warnEl.classList.add('hidden');
  }
}

function setBvFilter(f) {
  CUR_BV_FILTER = f;
  const all = DATA.best_value_bets || [];
  const quar = DATA.quarantined_plays || [];

  // Render big Sport Focus Tabs with live counts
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

  // Signal filters scoped to the active sport tab
  const spClean = all.filter(p => _matchesSport(p, CUR_BV_SPORT));
  const spQuar = quar.filter(p => _matchesSport(p, CUR_BV_SPORT));
  const sharpCnt = spClean.filter(p => p.signal_rank >= 2).length;
  const goldCnt = spClean.filter(p => p.signal_rank === 3).length;
  const btns = [
    ['ALL', `All Clean (${spClean.length})`],
    ['SHARP', `Sharp Confirmed (${sharpCnt})`],
    ['GOLD', `★ Gold Only (${goldCnt})`],
    ['QUAR', `Quarantined (${spQuar.length})`],
  ];
  document.getElementById('bv-filters').innerHTML = btns.map(([k,lbl]) =>
    `<button class="tab ${k===CUR_BV_FILTER?'active':''}" onclick="setBvFilter('${k}')">${lbl}</button>`
  ).join('');

  // Dynamic date dropdown from active sport plays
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
  if (dateF !== 'ALL') {
    list = list.filter(p => String(p.event_date || '').startsWith(dateF));
  }
  if (minMakerEv > 0 && CUR_BV_FILTER !== 'QUAR') {
    list = list.filter(p => Number(p.maker_ev_pct || 0) >= minMakerEv);
  }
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
  const spClean = allClean.filter(p => _matchesSport(p, CUR_BV_SPORT));
  const spQuar = quarList.filter(p => _matchesSport(p, CUR_BV_SPORT));
  document.getElementById('bv-cnt').textContent = allClean.length;

  const totalW = list.reduce((acc, p) => acc + ((p.rec_units || 0.5) * Math.min(2.5, Math.max(0.3, (p.value_score || 30) / 40.0))), 0);
  const calcStake = p => {
    const u = Number(p.rec_units || 0);
    if (u <= 0) return 0;
    if (mode === 'units') return u * oneU;
    if (totalW <= 0) return 0;
    const w = u * Math.min(2.5, Math.max(0.3, (p.value_score || 30) / 40.0));
    const cap = mode === 'full_game' ? bal * 0.35 : bal * 0.25;
    return Math.min(cap, bal * (w / totalW));
  };

  const avgMakerEv = list.length ? (list.reduce((a,p) => a + Number(p.maker_ev_pct||0), 0) / list.length) : 0;
  const goldCnt = spClean.filter(p => p.signal_rank === 3).length;
  const spLbl = _sportDisplayName(CUR_BV_SPORT);
  document.getElementById('board-kpis').innerHTML = [
    [`${spLbl} Shown`, `<span class="blue">${list.length} plays</span>`, `${spClean.length} clean total &bull; ${goldCnt} ★ Gold`],
    ['Avg 0%-Fee Maker EV', `<span class="pos">${fmtPct(avgMakerEv)}</span>`, 'Across currently visible plays'],
    ['Bet Slip Selected', `<span class="blue">${SELECTED_SLUGS.size} plays</span>`, SELECTED_SLUGS.size ? 'Ready to preview or parlay' : 'Or deploy all visible plays'],
    ['Guardrail Blocked', `<span class="warn">${spQuar.length} plays</span>`, 'CHECK INJURY quarantined at $0'],
  ].map(([l,v,s]) => `<div class="kpi"><div class="kpi-l">${l}</div><div class="kpi-v">${v}</div><div class="kpi-s">${s}</div></div>`).join('');

  document.getElementById('plays-grid').innerHTML = list.map(p => {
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
    const slipBtn = p.signal_rank > 0 ? `<button class="slip-toggle ${inSlip?'in-slip':''}" onclick="toggleSlip('${p.market_slug}', event)">${inSlip ? '✓ In Slip' : '+ Slip'}</button>` : '';
    const intelLine = p.pregame_notes ? `<div style="font-size:11.5px;color:#cbd5e1;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.22);border-radius:7px;padding:5px 8px;margin-top:6px;"><b>Live Pre-Game:</b> ${p.pregame_notes}</div>` : '';
    const sCls = p.value_score >= 70 ? 'pos' : (p.value_score > 0 ? 'blue' : 'warn');
    return `<article class="play-card ${inSlip?'selected':''}" onclick="openPlayModal('${p.market_slug}')">
      <div class="pc-top">
        <div>
          <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">${sigBadge(p.signal)} <span class="badge b-spt">${p.sport} &bull; ${(p.event_date||'').slice(5)}</span>${kpTag}${heldTag}${ordTag}</div>
          <div class="pc-title">BET: ${cleanSel}</div>
          <div class="pc-sub">${p.matchup}${p.proj_score ? ' &bull; Sim ' + p.proj_score : ''}</div>
        </div>
        <div style="display:grid;justify-items:end;gap:5px;">
          ${slipBtn}
          <div class="score-box"><div class="kpi-l">Score</div><div class="score-num ${sCls}">${p.value_score > 0 ? Number(p.value_score).toFixed(1) : '0'}</div></div>
        </div>
      </div>
      ${intelLine}
      <div class="bar-box">
        <div class="bar-row"><span><b class="blue">Maker Limit ${(p.maker_bid_price*100).toFixed(1)}c</b> <span style="color:var(--muted)">($0 fee &bull; ${fmtPct(p.maker_ev_pct)})</span></span><span>Fair <b class="blue">${(p.combined_prob*100).toFixed(1)}%</b></span></div>
        <div class="meter"><div class="meter-ask" style="width:${askPct}%"></div><div class="meter-edge" style="left:${Math.min(askPct,cmbPct)}%;width:${Math.max(2,Math.abs(cmbPct-askPct))}%"></div></div>
        <div class="bar-row" style="color:var(--muted);">
          <span>Model ${(p.raw_model_prob*100).toFixed(1)}%</span>
          <span>${sharpLbl} ${p.sharp_prob!=null ? (p.sharp_prob*100).toFixed(1)+'%' : 'n/a'}</span>
          <span class="pos"><b>Instant ${(p.price_paid*100).toFixed(1)}c (${fmtPct(p.fee_adj_ev_pct)})</b></span>
        </div>
      </div>
      <div class="bar-row" style="font-size:12.5px;">
        <div>${stake > 0 ? `<b>$${stake.toFixed(2)}</b> <span style="color:var(--muted)">(${qty} qty @ Maker)</span>` : '<b class="warn">$0.00</b>'}</div>
        <div style="color:var(--muted);">API Taker +${feeC}c fee &bull; Depth $${Math.round(p.top3_book_depth_usd||0).toLocaleString()}</div>
      </div>
      <div class="pc-foot"><span>${pxField} &bull; ${p.snapshot_utc || ''}</span><span class="blue">Inspect math &amp; order &rarr;</span></div>
    </article>`;
  }).join('') || '<div class="card" style="grid-column:1/-1;text-align:center;color:var(--muted);">No plays match these filters. Try lowering Min Maker EV or switching to All Clean / All Dates.</div>';

  renderBetSlip();
}

function openPlayModal(slug) {
  const all = [...(DATA.best_value_bets||[]), ...(DATA.quarantined_plays||[])];
  const p = all.find(x => x.market_slug === slug);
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
  const mIntel = p.pregame_notes ? `<div class="m-box" style="border-color:rgba(56,189,248,0.35);"><b>Live Pre-Game Inputs Applied:</b><div style="color:#e2e8f0;margin-top:4px;">${p.pregame_notes}</div></div>` : '';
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
    <div class="m-box"><b>Why this shows up:</b><div style="color:var(--muted);margin-top:4px;">${p.reason || ''}${p.proj_score ? ' Monte Carlo projection: ' + p.proj_score + '.' : ''}</div></div>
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

async function previewFullSlate(forceSlugs = null, customTitle = null) {
  const btn = document.getElementById('btn-preview-slate');
  const budgetVal = parseFloat(document.getElementById('slate-budget').value);
  const style = document.getElementById('slate-style').value || 'maker';
  const splitMode = document.getElementById('slate-split')?.value || 'ev_weighted';
  const maxSingle = parseFloat(document.getElementById('slate-max-single').value) || 25;
  const skipHeld = document.getElementById('slate-skip-held').checked;
  const dateF = document.getElementById('bv-date')?.value || 'ALL';
  const minMakerEv = parseFloat(document.getElementById('bv-minev')?.value || '0') || 0;

  let chosenSlugs = Array.isArray(forceSlugs) ? forceSlugs : [...SELECTED_SLUGS];
  if (!chosenSlugs.length) {
    chosenSlugs = LAST_VISIBLE.filter(p => p.signal_rank > 0).map(p => p.market_slug);
  }
  if (!chosenSlugs.length) {
    alert('No eligible clean plays selected or visible to preview.');
    return;
  }

  btn.disabled = true;
  btn.textContent = `Previewing ${chosenSlugs.length} play(s)...`;
  try {
    const r = await fetch('/api/order/preview-slate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        budget_usd: isNaN(budgetVal) ? null : budgetVal,
        order_style: style,
        sizing_strategy: splitMode,
        selected_slugs: chosenSlugs,
        signal_filter: CUR_BV_FILTER === 'QUAR' ? 'ALL' : CUR_BV_FILTER,
        sport_filter: CUR_BV_SPORT,
        date_filter: dateF,
        min_maker_ev: minMakerEv,
        max_single_pct: maxSingle,
        max_per_game_pct: Math.min(100, maxSingle * 1.5),
        skip_existing: skipHeld,
      }),
    });
    const data = await r.json();
    if (!r.ok || !data.ok) {
      alert('Preview error: ' + (data.error || r.statusText));
      return;
    }
    CUR_PREVIEW = data;
    const title = customTitle || (SELECTED_SLUGS.size ? `Selected Bet Slip Preview (${SELECTED_SLUGS.size} plays)` : `${_sportDisplayName(CUR_BV_SPORT)} Slate Order Preview`);
    renderOrderPreviewModal(data, title);
  } catch (err) {
    alert('Preview request failed: ' + err);
  } finally {
    renderBetSlip();
  }
}

function previewParlayAsStraight() {
  const allClean = DATA?.best_value_bets || [];
  const bySlug = Object.fromEntries(allClean.map(p => [p.market_slug, p]));
  const selected = [...SELECTED_SLUGS].map(s => bySlug[s]).filter(Boolean);
  const legs = selected.length >= 2 ? selected.slice(0, 8) : LAST_VISIBLE.filter(p => p.signal_rank > 0).slice(0, 3);
  if (!legs.length) return;
  previewFullSlate(legs.map(l => l.market_slug), `${legs.length}-Leg Parlay Legs as $0-Fee Straight Maker Orders`);
}

async function previewSingleOrder(slug, side) {
  const all = [...(DATA.best_value_bets||[]), ...(DATA.quarantined_plays||[])];
  const p = all.find(x => x.market_slug === slug) || {};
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
    <td><b>BET: ${cleanSelection(o.selection || o.market_slug)}</b><div style="font-size:11px;color:var(--muted);">${o.market_slug} (tick ${o.tick}, min ${o.min_qty})</div></td>
    <td>${o.side} <div style="font-size:11px;color:var(--muted);">${(o.order_payload?.intent||'').replace('ORDER_INTENT_','')}</div></td>
    <td class="num"><b>$${o.price_paid_str}</b><div style="font-size:11px;color:var(--muted);">YES $${o.yes_price_sent}</div></td>
    <td class="num"><b>${o.quantity}</b></td>
    <td>${o.post_only ? '<span class="badge b-ap">MAKER GTC ($0 fee)</span>' : '<span class="badge b-a">LIMIT IOC</span>'}<div style="font-size:11px;color:var(--muted);">${o.manual_order_indicator}</div></td>
    <td class="num"><b>$${Number(o.max_cost_before_fees||0).toFixed(2)}</b><div style="font-size:11px;color:var(--muted);">Fee $${Number(o.max_gross_fee||0).toFixed(2)}</div></td>
    <td style="font-size:11px;color:var(--muted);">Bid $${o.bbo_yes_bid} / Ask $${o.bbo_yes_ask}<br/>${o.bbo_checked_utc||''}</td>
  </tr>`).join('');

  const skippedHtml = skipped.length ? `<div class="m-box"><b class="warn">Skipped (${skipped.length}):</b><div style="color:var(--muted);margin-top:4px;font-size:11.5px;">${skipped.map(s => `&bull; ${cleanSelection(s.selection||s.market_slug)}: ${s.reason}`).join('<br/>')}</div></div>` : '';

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
      document.getElementById('om-results').innerHTML = `<div class="m-box"><b class="neg">Error:</b> ${res.error || r.statusText}</div>`;
      return;
    }
    const items = (res.results || []).map(x => {
      const st = x.status || {};
      const detail = x.submitted
        ? `ID: <code>${x.order_id}</code> &bull; State: <b>${st.state||'SUBMITTED'}</b> &bull; Filled: ${st.cumQuantity ?? 0} &bull; Leaves: ${st.leavesQuantity ?? '-'} &bull; AvgPx: ${st.avgPx ?? '-'}`
        : `${x.mode}: ${x.reason || ''} ${x.action_required ? '<br/><b class="warn">'+x.action_required+'</b>' : ''}`;
      return `<tr><td><b>${cleanSelection(x.selection||x.market_slug)}</b></td><td>${x.quantity} @ $${x.price_paid_str}</td><td><span class="badge ${x.submitted?'b-ap':'b-inj'}">${x.mode}</span></td><td style="font-size:11.5px;">${detail}</td></tr>`;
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
) -> type[BaseHTTPRequestHandler]:
    preview_lock = threading.Lock()
    preview_store: dict[str, dict[str, Any]] = {}
    PREVIEW_TTL_SECONDS = 120.0

    def _get_client() -> Any:
        if client_factory is not None:
            return client_factory()
        from betting_analyst.pm_us_trade import build_authenticated_client

        return build_authenticated_client()

    def _prune_previews(now_ts: float) -> None:
        expired = [k for k, v in preview_store.items() if (now_ts - float(v.get("created_ts", 0.0))) > PREVIEW_TTL_SECONDS]
        for k in expired:
            preview_store.pop(k, None)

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
                cancel_single_order_gateway,
                execute_single_order_gateway,
                prepare_and_preview_order,
                prepare_and_preview_slate_orders,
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
                    max_single_pct = float(req.get("max_single_pct") or 20.0)
                    max_per_game_pct = float(req.get("max_per_game_pct") or 30.0)
                    top_n = int(req.get("top_n") or 12)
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
