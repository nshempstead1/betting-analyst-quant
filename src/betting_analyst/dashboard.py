"""Live Read-Only 24/7 Betting Model Accuracy, EV, Unit Sizing & Self-Learning Dashboard.

Strictly READ-ONLY: imports NO order code, uses NO API keys, and places ZERO orders.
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
import statistics
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from betting_analyst.best_value import rank_best_value_bets
from betting_analyst.stage6_calibrate import optimize_blend_weight

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEDGER_DIR = PROJECT_ROOT / "data" / "paper_trades"
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
BOT_STATE_DIR = PROJECT_ROOT / "data" / "bot_state"
CONFIGS_DIR = PROJECT_ROOT / "configs" / "models"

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

    pending_plays = [t for t in all_trades if t.get("status") == "PENDING"]
    pending_plays.sort(key=lambda x: (0 if x.get("confidence_tier") != "CHECK INJURY" else 1, -float(x.get("fee_adj_ev_pct", 0.0))))
    best_value_bets = rank_best_value_bets(
        pending_plays,
        balance_usd=492.18,
        sizing_mode="units",
        unit_pct=2.5,
        min_ev_pct=1.5,
        include_quarantined=False,
        top_n=30,
    )
    recent_settled = list(reversed(settled_chrono[-40:]))

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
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
<title>Polymarket US Quant Lab — 24/7 Model Accuracy, EV & Unit Sizing Dashboard</title>
<style>
  :root { --bg:#0b101b; --card:#131b2e; --border:#1f2c47; --txt:#e5ecf6; --muted:#8fa3c4; --green:#22c55e; --red:#ef4444; --amber:#f59e0b; --blue:#38bdf8; --purple:#a78bfa; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--txt); line-height:1.45; }
  header { padding:14px 24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; background:#0f172a; position:sticky; top:0; z-index:10; }
  header h1 { margin:0; font-size:17px; letter-spacing:0.3px; }
  .pill { font-size:12px; padding:4px 10px; border-radius:999px; border:1px solid var(--border); color:var(--muted); background:#0b101b; }
  .pill.live { border-color:#15803d; color:#86efac; background:#052e16; }
  .toolbar { background:#111a2e; border-bottom:1px solid var(--border); padding:10px 24px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; font-size:12.5px; }
  .toolbar label { color:var(--muted); display:flex; align-items:center; gap:6px; }
  .toolbar input, .toolbar select { background:#0b101b; border:1px solid #2b3c61; color:var(--txt); padding:4px 8px; border-radius:6px; font-size:12.5px; width:96px; }
  .toolbar select { width:auto; }
  main { max-width:1460px; margin:0 auto; padding:20px 24px 60px; display:grid; gap:18px; }
  .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:13px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }
  .kpi-label { font-size:11px; text-transform:uppercase; letter-spacing:0.8px; color:var(--muted); }
  .kpi-val { font-size:24px; font-weight:700; margin-top:4px; }
  .kpi-sub { font-size:12px; color:var(--muted); margin-top:3px; }
  .pos { color:var(--green); } .neg { color:var(--red); } .warn { color:var(--amber); } .blue { color:var(--blue); } .purp { color:var(--purple); }
  .two-col { display:grid; grid-template-columns:1.25fr 1fr; gap:18px; }
  @media (max-width: 980px) { .two-col { grid-template-columns:1fr; } }
  h2 { margin:0 0 12px; font-size:13.5px; text-transform:uppercase; letter-spacing:0.7px; color:var(--muted); display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { text-align:left; padding:8px 7px; border-bottom:1px solid #1b2540; }
  th { color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase; }
  tr:hover td { background:rgba(56,189,248,0.04); }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .badge { font-size:10.5px; padding:2px 7px; border-radius:6px; font-weight:600; display:inline-block; }
  .b-ap { background:#052e16; color:#4ade80; } .b-a { background:#082f49; color:#38bdf8; } .b-b { background:#1e1b4b; color:#a5b4fc; } .b-inj { background:#451a03; color:#fbbf24; }
  .b-gold { background:#422006; color:#facc15; border:1px solid #eab308; } .b-sharp { background:#064e3b; color:#34d399; border:1px solid #10b981; } .b-mod { background:#1e1b4b; color:#c4b5fd; }
  .hero-card { background:linear-gradient(180deg, #16223b 0%, #131b2e 100%); border:1px solid #2b4370; border-radius:12px; padding:16px 18px; }
  .rec { padding:10px 12px; border-radius:8px; border-left:3px solid var(--blue); background:#0f172a; margin-bottom:10px; }
  .rec.good { border-left-color:var(--green); } .rec.warn { border-left-color:var(--amber); } .rec.tip { border-left-color:var(--purple); }
  .rec-t { font-weight:600; font-size:13px; } .rec-d { font-size:12px; color:var(--muted); margin-top:2px; }
  .tabs { display:flex; gap:8px; margin-bottom:10px; flex-wrap:wrap; }
  .tab { cursor:pointer; background:#0f172a; border:1px solid var(--border); color:var(--muted); padding:5px 11px; border-radius:7px; font-size:12px; }
  .tab.active { background:#1d4ed8; color:#fff; border-color:#2563eb; }
  .scroll { max-height:420px; overflow:auto; }
  svg.chart { width:100%; height:220px; background:#0d1424; border-radius:8px; border:1px solid #1b2540; }
  .loop-steps { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:10px; margin-top:4px; }
  .step-box { background:#0f172a; border:1px solid #1f2c47; border-radius:8px; padding:10px 12px; font-size:12px; }
  .step-box b { color:var(--blue); display:block; margin-bottom:3px; font-size:12.5px; }
</style>
</head>
<body>
<header>
  <h1>Polymarket US Quant Lab &mdash; 24/7 Accuracy, EV &amp; Unit Sizing</h1>
  <div style="display:flex;gap:10px;align-items:center;">
    <span id="daemon-pill" class="pill">24/7 Loop: checking...</span>
    <span id="updated-pill" class="pill">Read-Only &bull; Auto-refresh 30s</span>
  </div>
</header>

<div class="toolbar">
  <strong style="color:#38bdf8;">Live Sizing Simulator:</strong>
  <label>Balance ($) <input id="inp-bal" type="number" value="492.18" step="10" oninput="renderBestValue();renderPending()"/></label>
  <label>Sizing Mode
    <select id="inp-mode" onchange="renderBestValue();renderPending()">
      <option value="units">Unit Ladder (0.5u / 1.0u / 1.5u / 2.0u)</option>
      <option value="full_slate">Full-Balance Slate (100% EV-Weighted)</option>
      <option value="full_game">Full-Balance Single Game (100% EV-Weighted)</option>
    </select>
  </label>
  <label>1.0u = % of Bal <input id="inp-upct" type="number" value="2.5" step="0.5" min="0.5" max="25" oninput="renderBestValue();renderPending()"/></label>
  <span id="unit-summary-pill" class="pill">1.0u = $12.30</span>
</div>

<main>
  <section class="hero-card">
    <h2 style="color:#facc15;">&#9733; Best Value Bets &mdash; Prediction Model + Pinnacle Sharp Combined (<span id="bv-cnt">0</span>)
      <span id="bv-filters" class="tabs" style="margin:0;"></span>
    </h2>
    <div style="font-size:12px;color:#8fa3c4;margin:-6px 0 10px;">
      Combines our independent <b>Prediction Model</b> (Elo + Ridge + XGBoost + 25k MC + KenPom) with <b>Pinnacle/Betfair Sharp Fair</b> in log-odds space. <span class="badge b-gold">GOLD: MODEL+SHARP</span> = both beat Polymarket US Ask after fees.
    </div>
    <div class="scroll"><table id="bv-tbl"></table></div>
  </section>

  <section class="kpi-grid" id="kpis"></section>

  <section class="two-col">
    <div class="card">
      <h2>Cumulative Paper PnL Curve <span><span class="blue">&#9632; Clean A+/A/B</span> &nbsp; <span class="pos">&#9632; Maker (0% Fee)</span> &nbsp; <span style="color:#94a3b8">&#9632; All Taker</span></span></h2>
      <svg id="eq-chart" class="chart" viewBox="0 0 700 220"></svg>
    </div>
    <div class="card">
      <h2>Self-Learning Calibration &amp; Auto-Improvement Diagnostics</h2>
      <div id="recs"></div>
    </div>
  </section>

  <section class="card">
    <h2>How the 24/7 Self-Learning Loop Tracks &amp; Improves Every Day</h2>
    <div class="loop-steps">
      <div class="step-box"><b>1. Scan &amp; Log EV (12:30 / 4:30 / 6:30 PM ET)</b>Runs 25k Monte Carlo + Elo/Ridge/XGB ensembles across NFL, NBA, NHL, NCAAB &amp; NFL Props. Logs raw prob, market mid, fee-adj Taker EV%, Maker EV%, unit tier &amp; top drivers.</div>
      <div class="step-box"><b>2. Capture Closing Line Value (Every 30 min)</b>Snapshots pre-game Polymarket US closing BBO to measure true CLV (cents beat close) &mdash; the fastest statistical proof of real edge before variance settles.</div>
      <div class="step-box"><b>3. Grade &amp; Refit Morning Data (9:30 AM ET)</b>Pulls official final scores &amp; player boxscores, grades Taker vs. 0%-fee Maker PnL, Units (+/-u), Brier &amp; Log-Loss, and refits Elo/Ridge/EWMA caches with last night's games.</div>
      <div class="step-box"><b>4. Optimize &amp; A/B Promote (Model Lab)</b>Computes empirical optimal <code>market_blend_weight</code> &amp; calibration gap from settled trades. Edit <code>configs/models/*.json</code> and A/B test <code>v1 vs v2</code> out-of-sample before promoting.</div>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>Performance by Sport, Model, Market &amp; Tier (with Avg EV% &amp; Units)</h2>
      <div class="tabs">
        <button class="tab active" onclick="switchBreak('by_sport', this)">By Sport</button>
        <button class="tab" onclick="switchBreak('by_model', this)">By Model Version</button>
        <button class="tab" onclick="switchBreak('by_market', this)">By Market Type</button>
        <button class="tab" onclick="switchBreak('by_tier', this)">By Tier</button>
      </div>
      <div class="scroll"><table id="break-tbl"></table></div>
    </div>
    <div class="card">
      <h2>Editable Model Configs (configs/models/*.json)</h2>
      <div class="scroll"><table id="cfg-tbl"></table></div>
    </div>
  </section>

  <section class="card">
    <h2>Live Pending Slate &mdash; EV%, Unit Size &amp; Live Dollar/Contract Sizing (<span id="pending-cnt">0</span>)
      <span id="sport-filters" class="tabs" style="margin:0;"></span>
    </h2>
    <div class="scroll"><table id="pending-tbl"></table></div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>Recent Settled Paper Grades (Entry EV%, Units &amp; CLV)</h2>
      <div class="scroll"><table id="settled-tbl"></table></div>
    </div>
    <div class="card">
      <h2>Live Bot Audit Trail (Read-Only) <span id="bot-spend-pill" class="pill"></span></h2>
      <div class="scroll"><table id="audit-tbl"></table></div>
    </div>
  </section>
</main>
<script>
let DATA = null;
let CUR_BREAK = 'by_sport';
let CUR_SPORT = 'ALL';
let CUR_BV_FILTER = 'ALL';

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

function renderKPIs(d) {
  const o = d.overall, c = d.clean_tiers, lr = d.learning || {};
  const cards = [
    ['Clean Tiers (A+/A/B) PnL', `<span class="${cls(c.taker_pnl_usd)}">${fmt$(c.taker_pnl_usd)}</span>`, `${fmtU(c.units_net)} (${fmtPct(c.taker_roi_pct)} ROI) &bull; ${c.settled} settled`],
    ['Avg Model EV% (Clean)', `<span class="pos">${c.avg_ev_pct != null ? fmtPct(c.avg_ev_pct) : 'n/a'}</span>`, `Maker EV ${c.avg_maker_ev_pct != null ? fmtPct(c.avg_maker_ev_pct) : 'n/a'} &bull; ${o.pending} pending`],
    ['Maker (0% Fee) PnL', `<span class="${cls(o.maker_pnl_usd)}">${fmt$(o.maker_pnl_usd)}</span>`, `vs All Taker ${fmt$(o.taker_pnl_usd)} &bull; ${o.total} total`],
    ['Mean CLV (All Captured)', `<span class="${cls(o.mean_clv_cents)}">${o.mean_clv_cents != null ? (o.mean_clv_cents>=0?'+':'')+o.mean_clv_cents.toFixed(2)+'c' : 'n/a'}</span>`, `${o.clv_count} closes &bull; Beat Close ${o.beat_close_pct ?? 'n/a'}%`],
    ['Calibration (Win vs Exp)', `${o.win_rate_pct ?? 'n/a'}%`, `Exp ${o.exp_win_rate_pct ?? 'n/a'}% &bull; Gap ${o.calibration_gap_pct != null ? fmtPct(o.calibration_gap_pct) : 'n/a'}`],
    ['Brier & Optimal Blend', `${o.brier != null ? o.brier.toFixed(4) : 'n/a'}`, lr.ready ? `Opt Blend=${lr.optimal_blend_weight} &bull; Skill ${lr.brier_skill_vs_market>=0?'+':''}${lr.brier_skill_vs_market}` : `Log-Loss ${o.log_loss != null ? o.log_loss.toFixed(4) : 'n/a'}`],
  ];
  document.getElementById('kpis').innerHTML = cards.map(([l,v,s]) =>
    `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-sub">${s}</div></div>`
  ).join('');
}

function renderChart(curve) {
  const svg = document.getElementById('eq-chart');
  if (!curve || curve.length < 2) {
    svg.innerHTML = `<text x="350" y="115" text-anchor="middle" fill="#8fa3c4" font-size="13">Waiting for settled trades to plot equity curve...</text>`;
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
    <text x="6" y="${y0}" fill="#64748b" font-size="10">$0</text>
    <text x="6" y="${pad}" fill="#64748b" font-size="10">$${mx.toFixed(0)}</text>
    <text x="6" y="${H-pad}" fill="#64748b" font-size="10">$${mn.toFixed(0)}</text>
    <path d="${path('taker_cum')}" fill="none" stroke="#94a3b8" stroke-width="1.8"/>
    <path d="${path('maker_cum')}" fill="none" stroke="#22c55e" stroke-width="2.2"/>
    <path d="${path('clean_taker_cum')}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>
  `;
}

function renderRecs(recs) {
  document.getElementById('recs').innerHTML = recs.map(r =>
    `<div class="rec ${r.severity}"><div class="rec-t">${r.title}</div><div class="rec-d">${r.detail}</div></div>`
  ).join('') || '<div class="kpi-sub">No alerts yet.</div>';
}

function renderBreakdown(key) {
  CUR_BREAK = key;
  const map = DATA[key] || {};
  const rows = Object.entries(map).map(([k, s]) => `
    <tr>
      <td><b>${k}</b></td>
      <td class="num">${s.settled} / ${s.pending}p</td>
      <td class="num pos">${s.avg_ev_pct != null ? fmtPct(s.avg_ev_pct) : '-'}</td>
      <td class="num ${cls(s.units_net)}">${s.units_risked > 0 ? fmtU(s.units_net) : '-'}</td>
      <td class="num">${s.win_rate_pct ?? 'n/a'}% <span style="color:#64748b">(${s.exp_win_rate_pct ?? '-'}%)</span></td>
      <td class="num ${cls(s.taker_pnl_usd)}">${fmt$(s.taker_pnl_usd)} (${fmtPct(s.taker_roi_pct)})</td>
      <td class="num ${cls(s.maker_pnl_usd)}">${fmt$(s.maker_pnl_usd)}</td>
      <td class="num ${cls(s.mean_clv_cents)}">${s.mean_clv_cents != null ? (s.mean_clv_cents>=0?'+':'')+s.mean_clv_cents.toFixed(2)+'c' : '-'}</td>
    </tr>`).join('');
  document.getElementById('break-tbl').innerHTML = `
    <thead><tr><th>Bucket</th><th class="num">Set/Pend</th><th class="num">Avg EV%</th><th class="num">Units</th><th class="num">Win% (Exp)</th><th class="num">Taker PnL (ROI)</th><th class="num">Maker PnL</th><th class="num">CLV</th></tr></thead>
    <tbody>${rows}</tbody>`;
}

function switchBreak(key, btn) {
  document.querySelectorAll('.card .tabs button').forEach(b => { if (b.parentElement === btn.parentElement) b.classList.remove('active'); });
  btn.classList.add('active');
  renderBreakdown(key);
}

function renderConfigs(cfgs) {
  document.getElementById('cfg-tbl').innerHTML = `
    <thead><tr><th>Version</th><th>Sport</th><th class="num">Feats</th><th class="num">Blend</th><th class="num">Min EV</th><th class="num">Min Depth</th><th>Inj Stake</th></tr></thead>
    <tbody>${cfgs.map(c => `<tr><td><b>${c.model_version}</b></td><td>${c.sport}</td><td class="num">${c.n_features}</td><td class="num">${c.market_blend_weight ?? '-'}</td><td class="num">${c.min_ev_pct ?? '-'}%</td><td class="num">$${c.min_depth_usd ?? '-'}</td><td>${c.stake_check_injury ? 'YES' : '$0'}</td></tr>`).join('')}</tbody>`;
}

function setBvFilter(f) {
  CUR_BV_FILTER = f;
  const all = DATA.best_value_bets || [];
  const filters = ['ALL', 'GOLD_ONLY', ...new Set(all.map(p => p.sport))];
  const labels = {ALL: 'All Clean', GOLD_ONLY: '★ Model+Pinnacle Agree'};
  document.getElementById('bv-filters').innerHTML = filters.map(k =>
    `<button class="tab ${k===CUR_BV_FILTER?'active':''}" onclick="setBvFilter('${k}')">${labels[k] || k}</button>`
  ).join('');
  renderBestValue();
}

function renderBestValue() {
  if (!DATA) return;
  const bal = Math.max(0, parseFloat(document.getElementById('inp-bal').value) || 0);
  const mode = document.getElementById('inp-mode').value;
  const upct = Math.max(0.1, parseFloat(document.getElementById('inp-upct').value) || 2.5);
  const oneU = bal * (upct / 100.0);

  const list = (DATA.best_value_bets || []).filter(p => {
    if (CUR_BV_FILTER === 'ALL') return true;
    if (CUR_BV_FILTER === 'GOLD_ONLY') return p.signal_rank >= 2;
    return p.sport === CUR_BV_FILTER;
  });
  document.getElementById('bv-cnt').textContent = list.length;

  const totalW = list.reduce((acc, p) => acc + ((p.rec_units || 0.5) * Math.min(2.5, Math.max(0.3, (p.value_score || 30) / 40.0))), 0);
  document.getElementById('bv-tbl').innerHTML = `
    <thead><tr><th class="num">Score</th><th>Signal</th><th>Sport / Date</th><th>Best Value Bet</th><th class="num">PM Ask</th><th class="num">Model%</th><th class="num">Pinnacle%</th><th class="num">Combined%</th><th class="num">Taker EV%</th><th class="num">Maker EV%</th><th class="num">Units</th><th class="num">Stake $</th><th class="num">Qty</th></tr></thead>
    <tbody>${list.map(p => {
      const u = Number(p.rec_units || 0);
      let stake = 0;
      if (u > 0) {
        if (mode === 'units') {
          stake = u * oneU;
        } else if (totalW > 0) {
          const w = u * Math.min(2.5, Math.max(0.3, (p.value_score || 30) / 40.0));
          const cap = mode === 'full_game' ? bal * 0.35 : bal * 0.20;
          stake = Math.min(cap, bal * (w / totalW));
        }
      }
      const eff = Number(p.effective_cost || p.price_paid || 0.5);
      const qty = stake > 0 && eff > 0 ? Math.floor(stake / eff) : 0;
      const effUnits = oneU > 0 ? (stake / oneU) : 0;
      const kpTag = p.kenpom_used ? ' <span class="badge b-a">KP</span>' : '';
      const simSub = p.proj_score ? `Sim ${p.proj_score} &bull; ` : '';
      return `<tr>
        <td class="num"><b>${Number(p.value_score||0).toFixed(0)}</b></td>
        <td>${sigBadge(p.signal)}</td>
        <td><b>${p.sport}</b> <span style="color:#64748b">${(p.event_date||'').slice(5)}</span></td>
        <td title="${p.market_slug}"><b>${p.selection}</b>${kpTag}<div style="font-size:11px;color:#8fa3c4">${simSub}${p.matchup} &bull; Depth $${Math.round(p.top3_book_depth_usd||0).toLocaleString()}</div></td>
        <td class="num"><b>${(p.price_paid*100).toFixed(1)}c</b><div style="font-size:10.5px;color:#64748b">Mkr ${(p.maker_bid_price*100).toFixed(1)}c</div></td>
        <td class="num">${(p.raw_model_prob*100).toFixed(1)}%</td>
        <td class="num ${p.sharp_prob!=null?'pos':''}">${p.sharp_prob!=null ? (p.sharp_prob*100).toFixed(1)+'%' : '<span style="color:#64748b">n/a</span>'}</td>
        <td class="num blue"><b>${(p.combined_prob*100).toFixed(1)}%</b></td>
        <td class="num pos"><b>${fmtPct(p.fee_adj_ev_pct)}</b></td>
        <td class="num blue">${fmtPct(p.maker_ev_pct)}</td>
        <td class="num purp"><b>${effUnits.toFixed(1)}u</b></td>
        <td class="num"><b>$${stake.toFixed(2)}</b></td>
        <td class="num">${qty}</td>
      </tr>`;
    }).join('') || '<tr><td colspan="13" style="color:#8fa3c4;text-align:center;padding:18px;">No clean plays matching this filter yet.</td></tr>'}</tbody>`;
}

function renderPending() {
  if (!DATA) return;
  const bal = Math.max(0, parseFloat(document.getElementById('inp-bal').value) || 0);
  const mode = document.getElementById('inp-mode').value;
  const upct = Math.max(0.1, parseFloat(document.getElementById('inp-upct').value) || 2.5);
  const oneU = bal * (upct / 100.0);
  document.getElementById('unit-summary-pill').textContent =
    mode === 'units'
      ? `0.5u=$${(oneU*0.5).toFixed(2)} | 1.0u=$${oneU.toFixed(2)} | 1.5u=$${(oneU*1.5).toFixed(2)}`
      : `Deploying 100% of $${bal.toFixed(2)} (${mode === 'full_game' ? 'Single-Game' : 'Full-Slate'} EV-Weighted)`;

  const list = (DATA.pending_plays || []).filter(p => CUR_SPORT === 'ALL' || p.sport === CUR_SPORT);
  document.getElementById('pending-cnt').textContent = list.length;

  // Compute live stake & contracts per play according to selected sizing mode
  const cleanList = list.filter(p => (p.unit_size || 0) > 0);
  const totalW = cleanList.reduce((acc, p) => acc + ((p.unit_size || 0) * Math.min(2.0, Math.max(0.3, (p.fee_adj_ev_pct||2)/5.0))), 0);

  document.getElementById('pending-tbl').innerHTML = `
    <thead><tr><th>Tier</th><th>Sport</th><th>Mkt</th><th>Selection</th><th class="num">Pay</th><th class="num">Fair</th><th class="num">Taker EV%</th><th class="num">Maker EV%</th><th class="num">Units</th><th class="num">Stake $</th><th class="num">Qty</th><th class="num">Depth</th></tr></thead>
    <tbody>${list.map(p => {
      const u = Number(p.unit_size || 0);
      let stake = 0;
      if (u > 0) {
        if (mode === 'units') {
          stake = u * oneU;
        } else if (totalW > 0) {
          const w = u * Math.min(2.0, Math.max(0.3, (p.fee_adj_ev_pct||2)/5.0));
          const cap = mode === 'full_game' ? bal * 0.35 : bal * 0.20;
          stake = Math.min(cap, bal * (w / totalW));
        }
      }
      const eff = Number(p.effective_cost || p.price_paid || 0.5);
      const qty = stake > 0 && eff > 0 ? Math.floor(stake / eff) : 0;
      const effUnits = oneU > 0 ? (stake / oneU) : 0;
      return `<tr>
        <td>${tierBadge(p.confidence_tier)}</td><td>${p.sport}</td><td>${p.market_type}</td>
        <td title="${p.market_slug}">${p.selection}</td>
        <td class="num">${(p.price_paid*100).toFixed(1)}c</td>
        <td class="num">${(p.blended_prob*100).toFixed(1)}c</td>
        <td class="num pos"><b>${fmtPct(p.fee_adj_ev_pct)}</b></td>
        <td class="num blue">${p.maker_ev_pct != null ? fmtPct(p.maker_ev_pct) : '-'}</td>
        <td class="num purp"><b>${u > 0 ? effUnits.toFixed(1)+'u' : '0.0u'}</b></td>
        <td class="num"><b>$${stake.toFixed(2)}</b></td>
        <td class="num">${qty}</td>
        <td class="num">${p.top3_book_depth_usd != null ? '$'+Math.round(p.top3_book_depth_usd).toLocaleString() : '-'}</td>
      </tr>`;
    }).join('')}</tbody>`;
}

function setSportFilter(sp) {
  CUR_SPORT = sp;
  const sports = ['ALL', ...new Set((DATA.pending_plays || []).map(p => p.sport))];
  document.getElementById('sport-filters').innerHTML = sports.map(s =>
    `<button class="tab ${s===CUR_SPORT?'active':''}" onclick="setSportFilter('${s}')">${s}</button>`
  ).join('');
  renderPending();
}

function renderSettledAndAudit(d) {
  document.getElementById('settled-tbl').innerHTML = `
    <thead><tr><th>Date</th><th>Sport</th><th>Selection</th><th class="num">Entry EV%</th><th class="num">Units</th><th>Res</th><th class="num">Taker</th><th class="num">CLV</th></tr></thead>
    <tbody>${(d.recent_settled||[]).map(t => `<tr>
      <td>${t.event_date||''}</td><td>${t.sport}</td><td>${t.selection}</td>
      <td class="num pos">${t.fee_adj_ev_pct != null ? fmtPct(t.fee_adj_ev_pct) : '-'}</td>
      <td class="num purp">${Number(t.unit_size||0).toFixed(1)}u</td>
      <td class="${t.status==='WON'?'pos':'neg'}"><b>${t.status}</b></td>
      <td class="num ${cls(t.paper_pnl_usd)}">${fmt$(t.paper_pnl_usd)}</td>
      <td class="num ${cls(t.clv_cents)}">${t.clv_cents != null ? (t.clv_cents>=0?'+':'')+t.clv_cents.toFixed(1)+'c' : '-'}</td>
    </tr>`).join('')}</tbody>`;

  const bs = d.bot_spend || {};
  document.getElementById('bot-spend-pill').textContent = bs.total_spent_usd ? `Persisted Spend: $${bs.total_spent_usd}` : 'No Bot Spend';
  document.getElementById('audit-tbl').innerHTML = `
    <thead><tr><th>UTC</th><th>Event</th><th>Slug</th><th>Order ID</th><th class="num">MaxCost</th></tr></thead>
    <tbody>${(d.bot_audit_tail||[]).map(a => `<tr>
      <td>${(a.timestamp_utc||'').slice(11,19)}</td><td>${a.event||''}</td><td>${(a.slug||'').slice(-26)}</td><td>${a.order_id||'-'}</td>
      <td class="num">${a.max_order_cost_usd ? '$'+a.max_order_cost_usd : '-'}</td>
    </tr>`).join('')}</tbody>`;
}

async function refresh() {
  if (window.__STATIC_OVERVIEW__) {
    DATA = window.__STATIC_OVERVIEW__;
  } else {
    const res = await fetch('/api/overview');
    DATA = await res.json();
  }
  document.getElementById('updated-pill').textContent = (window.__STATIC_OVERVIEW__ ? 'Cloud Snapshot • ' : 'Read-Only • Updated ') + DATA.generated_utc;
  const dp = document.getElementById('daemon-pill');
  const ds = DATA.daemon_status || {};
  dp.textContent = ds.last_heartbeat_utc ? `24/7 Loop: ${ds.status} (${ds.last_heartbeat_utc})` : '24/7 Cloud Ready';
  dp.className = 'pill' + (ds.status === 'IDLE_WAITING' || ds.status === 'RUNNING' || window.__STATIC_OVERVIEW__ ? ' live' : '');
  renderKPIs(DATA);
  setBvFilter(CUR_BV_FILTER);
  renderChart(DATA.equity_curve);
  renderRecs(DATA.recommendations);
  renderBreakdown(CUR_BREAK);
  renderConfigs(DATA.model_configs);
  setSportFilter(CUR_SPORT);
  renderSettledAndAudit(DATA);
}
refresh();
if (!window.__STATIC_OVERVIEW__) {
  setInterval(refresh, 30000);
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
) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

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
                payload = build_dashboard_payload(ledger_dir, reports_dir, bot_state_dir, configs_dir)
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    return _Handler


def export_static_dashboard(
    output_path: str | Path = PROJECT_ROOT / "docs" / "index.html",
    ledger_dir: Path = LEDGER_DIR,
    reports_dir: Path = REPORTS_DIR,
    bot_state_dir: Path = BOT_STATE_DIR,
    configs_dir: Path = CONFIGS_DIR,
) -> Path:
    """Export a self-contained static HTML dashboard (for GitHub Pages / mobile viewing with PC off).

    Strictly read-only: strips local bot audit details and embeds only paper-ledger analytics,
    Best Value Bets, and self-learning calibration metrics (zero secrets, zero order code).
    """
    payload = build_dashboard_payload(ledger_dir, reports_dir, bot_state_dir, configs_dir)
    # Never leak local live bot audit history into a cloud-hosted static page
    payload["bot_audit_tail"] = []
    payload["bot_spend"] = {}
    safe_json = json.dumps(payload).replace("</", "<\\/")
    inject = f"<script>window.__STATIC_OVERVIEW__ = {safe_json};</script>\n<script>"
    html = DASHBOARD_HTML.replace("<script>", inject, 1)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def serve_dashboard(host: str = "127.0.0.1", port: int = 8787, open_browser: bool = False) -> None:
    server = ThreadingHTTPServer((host, port), make_handler())
    url = f"http://{host}:{port}"
    print(f"[Dashboard] Serving live read-only Quant Lab dashboard at {url} (Ctrl+C to stop)", flush=True)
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
    parser.add_argument("--export-static", type=str, default=None, help="Export static HTML snapshot (e.g. docs/index.html) and exit")
    args = parser.parse_args(argv)
    if args.export_static:
        out = export_static_dashboard(args.export_static)
        print(f"[Dashboard] Exported static read-only snapshot -> {out}")
        return
    serve_dashboard(host=args.host, port=args.port, open_browser=args.open)


if __name__ == "__main__":
    main()
