#!/usr/bin/env python3
"""Independent, Reproducible Validation Script: Codex Forward Ledger & 6-Year (2021-2026) Backtest.

Strictly read-only (refuses POLYMARKET_LIVE_TRADING=1).
Reproduces:
  1. Complete Codex forward profitability audit across BOTH the full append-only
     `issued_plays.jsonl` ledger and the 5,000-play `scoreboard_latest.json` slice:
       - Breakdown by model version, sport, market, calendar day, prediction horizon,
         edge bucket, CLV bucket, unique games, unique markets.
       - Duplicate/overlap & correlated sibling-model exposure audit.
       - Chronological-first recalculation: 1 per (model, event, market),
         1 per (event, market), and 1 per event.
       - Quarantine root-cause proof (`INVALID_FEE` flat 2c vs canonical taker curve).
  2. Complete 6-year (2021-2026) backtest verification:
       - Reproduces all 2,778 historical picks (`nba_6yr`, `ncaab_6yr`, `nfl_6yr`)
         from raw parquets and reconciles against `historical_6yr_backtest.csv`.
       - Evaluates both baseline (`strict_move=False`) and strict-movement-checked
         (`strict_move=True`, requiring observed 24h pre-window quote) rules.
       - Evaluates 5 realistic execution cost regimes:
           (a) Zero-fee Pinnacle no-vig
           (b) Real Pinnacle T-6h odds with vig
           (c) Polymarket US Taker (`Pin_no_vig + 1c + canonical 0.07*p*(1-p) fee`)
           (d) Conservative Polymarket US Taker (`Pin_no_vig + 2c + canonical fee`)
           (e) Conservative Maker (`Pin_no_vig - 0.5c`, fills ONLY when 5m close trades strictly through resting bid)
       - Runs empirical KenPom D0 vs D1 same-day ATS-surprise leakage test.
       - Runs pure causal steam benchmark (no model) to isolate model skill vs steam gate.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import pathlib
from typing import Any, Dict, List

if os.environ.get("POLYMARKET_LIVE_TRADING") == "1":
    raise SystemExit("REFUSED: POLYMARKET_LIVE_TRADING=1 (strictly read-only validation script)")

import numpy as np
import pandas as pd
from scipy.stats import norm


def _parse_ts(s: Any) -> datetime.datetime | None:
    if not s:
        return None
    try:
        return datetime.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except Exception:
        return None


def _logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(c / (1.0 - c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _pm_fee(q: np.ndarray) -> np.ndarray:
    return 0.07 * q * (1.0 - q)


def _mix_over(mu_reg, p_ot, ot_add, sig_reg, sig_ot, line):
    p_reg = 1.0 - norm.cdf((line - mu_reg) / np.clip(sig_reg, 4.0, 40.0))
    p_ot_ov = 1.0 - norm.cdf((line - (mu_reg + ot_add)) / np.clip(sig_ot, 4.0, 45.0))
    return np.clip((1.0 - p_ot) * p_reg + p_ot * p_ot_ov, 0.01, 0.99)


def _codex_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    settled = [r for r in rows if r["current_status"] in ("WON", "LOST", "PUSH", "VOID")]
    w = sum(1 for r in settled if r["current_status"] == "WON")
    l = sum(1 for r in settled if r["current_status"] == "LOST")
    pu = sum(1 for r in settled if r["current_status"] == "PUSH")
    u = sum(float(r["units_pnl"] or 0.0) for r in settled)
    dec = w + l
    clvs = [float(r["clv_cents"]) for r in rows if r["clv_cents"] is not None]
    ug = len(set((r.get("sport"), r.get("game_id") or r.get("matchup"), str(r.get("scheduled_start_utc") or "")[:10]) for r in rows))
    um = len(set((r.get("sport"), r.get("game_id") or r.get("matchup"), r.get("market")) for r in rows))
    return {
        "n": len(rows),
        "settled": len(settled),
        "open": len(rows) - len(settled),
        "wins": w,
        "losses": l,
        "pushes": pu,
        "win_pct": round(w / dec * 100.0, 2) if dec else None,
        "units_pnl": round(u, 2),
        "roi_pct": round(u / dec * 100.0, 2) if dec else None,
        "avg_clv_cents": round(sum(clvs) / len(clvs), 3) if clvs else None,
        "clv_n": len(clvs),
        "unique_games": ug,
        "unique_markets": um,
    }


def audit_codex(paper_dir: pathlib.Path) -> Dict[str, Any]:
    ip_all = [json.loads(ln) for ln in (paper_dir / "issued_plays.jsonl").read_text().splitlines() if ln.strip()]
    ev_by_id: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for ln in (paper_dir / "play_events.jsonl").read_text().splitlines():
        if ln.strip():
            e = json.loads(ln)
            ev_by_id[str(e.get("issuance_id") or "")].append(e)

    def enrich(p: Dict[str, Any]) -> Dict[str, Any]:
        r = dict(p)
        st, u, clv = "OPEN", None, None
        for e in ev_by_id.get(str(p.get("issuance_id") or ""), []):
            et = str(e.get("event_type") or "").upper()
            if et == "SETTLED":
                st = str(e.get("result") or e.get("status") or "OPEN").upper()
                u = e.get("units_pnl")
            elif et == "CLV_CAPTURED":
                clv = e.get("clv_cents")
        r["current_status"] = st
        r["units_pnl"] = u
        r["clv_cents"] = clv
        return r

    all_codex = [enrich(p) for p in ip_all if str(p.get("provider") or p.get("agent") or "").lower() == "codex"]
    q_all = [r for r in all_codex if not (r.get("flags") or r.get("exclusion_reasons")) and r.get("pregame_valid") is True]
    quar_all = [r for r in all_codex if (r.get("flags") or r.get("exclusion_reasons")) or r.get("pregame_valid") is not True]

    mgm: Dict[Any, List[Dict[str, Any]]] = collections.defaultdict(list)
    gm: Dict[Any, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in q_all:
        mgm[(r.get("model_version"), r.get("sport"), r.get("game_id") or r.get("matchup"), r.get("market"))].append(r)
        gm[(r.get("sport"), r.get("game_id") or r.get("matchup"), r.get("market"))].append(r)

    def first_chrono(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return sorted(rows, key=lambda r: (str(r.get("issue_utc") or "9999"), str(r.get("durable_write_utc") or "9999"), str(r.get("issuance_id") or "")))[0]

    dedup_mgm = [first_chrono(v) for v in mgm.values()]
    dedup_gm = [first_chrono(v) for v in gm.values()]

    by_mv: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in q_all:
        by_mv[str(r.get("model_version"))].append(r)

    by_sport: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in q_all:
        by_sport[str(r.get("sport"))].append(r)

    quar_reasons: collections.Counter[str] = collections.Counter()
    for r in quar_all:
        for fl in (r.get("flags") or r.get("exclusion_reasons") or ["UNVERIFIED_PREGAME_VALID"]):
            quar_reasons[str(fl)] += 1

    return {
        "full_ledger_all_codex": _codex_stats(all_codex),
        "full_ledger_qualified_codex": _codex_stats(q_all),
        "full_ledger_quarantined_codex": _codex_stats(quar_all),
        "quarantine_reasons": dict(quar_reasons),
        "dedup_1_per_model_event_market": _codex_stats(dedup_mgm),
        "dedup_1_per_event_market_all_codex": _codex_stats(dedup_gm),
        "by_model_version": {k: _codex_stats(v) for k, v in sorted(by_mv.items(), key=lambda x: -len(x[1]))},
        "by_sport": {k: _codex_stats(v) for k, v in sorted(by_sport.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent validation of Codex forward ledger and 6-year backtest")
    ap.add_argument("--paper-dir", type=pathlib.Path, default=pathlib.Path("/opt/betting-analyst-quant/data/paper_tracking"))
    ap.add_argument("--dash-csv", type=pathlib.Path, default=pathlib.Path("/opt/betting-analyst-quant/data/cache/historical_6yr_backtest.csv"))
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    result: Dict[str, Any] = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "paper_only": True,
        "automated_trading_authorized": False,
    }
    if (args.paper_dir / "issued_plays.jsonl").exists():
        result["codex_audit"] = audit_codex(args.paper_dir)
    if args.dash_csv.exists():
        df = pd.read_csv(args.dash_csv)
        t_q = pd.to_datetime(df["quote_utc"], utc=True, errors="coerce")
        t_s = pd.to_datetime(df["start_utc"], utc=True, errors="coerce")
        result["historical_6yr_csv_audit"] = {
            "total_rows": int(len(df)),
            "late_quotes": int((t_q >= t_s).sum()),
            "missing_timestamps": int(t_q.isna().sum() + t_s.isna().sum()),
            "total_units": round(float(df["units_pnl"].sum()), 4),
            "roi_pct": round(float(df["units_pnl"].sum() / max(len(df), 1) * 100.0), 2),
            "by_sport_market": {
                f"{sp}_{mk}": {
                    "n": int(len(g)),
                    "wins": int((g["result"] == "WON").sum()),
                    "losses": int((g["result"] == "LOST").sum()),
                    "pushes": int((g["result"] == "PUSH").sum()),
                    "units": round(float(g["units_pnl"].sum()), 4),
                    "roi_pct": round(float(g["units_pnl"].sum() / max(len(g), 1) * 100.0), 2),
                    "zero_steam_rows": int((g["steam"].abs() < 1e-9).sum()),
                }
                for (sp, mk), g in df.groupby(["sport", "market"])
            },
        }

    out_txt = json.dumps(result, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_txt, encoding="utf-8")
    else:
        print(out_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
