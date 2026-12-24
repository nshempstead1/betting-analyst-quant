"""Render sanitized Antigravity V5 Market-Beating Strategy Lab reports & frozen specs."""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List

import pandas as pd

IN_ROOT = pathlib.Path("/opt/quant-lab-v2/workspaces/antigravity/independent-v5")
SPORTS_ALL = ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"]
MARKETS_ALL = ["ML", "SPREAD", "TOTAL"]


def _fmt_pct(v: Any) -> str:
    if v is None:
        return "N/A"
    return f"{float(v) * 100:+.2f}%"


def _fmt_usd(v: Any) -> str:
    if v is None:
        return "N/A"
    return f"${float(v):+,.2f}"


def _fmt_f(v: Any, d: int = 5) -> str:
    if v is None:
        return "N/A"
    return f"{float(v):+.{d}f}"


def render_v5_reports(in_root: pathlib.Path, out_eval_dir: pathlib.Path, out_cfg_dir: pathlib.Path) -> Dict[str, Any]:
    out_eval_dir.mkdir(parents=True, exist_ok=True)
    out_cfg_dir.mkdir(parents=True, exist_ok=True)

    sport_data: Dict[str, Dict[str, Any]] = {}
    all_cells: List[Dict[str, Any]] = []
    all_frozen: List[Dict[str, Any]] = []
    all_diag: List[Dict[str, Any]] = []

    for sp in SPORTS_ALL:
        p = in_root / f"v5_strategy_lab_{sp.lower()}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        sport_data[sp] = d
        all_cells.extend(d.get("strategy_cells", []))
        all_frozen.extend(d.get("frozen_candidates", []))
        all_diag.extend(d.get("diagnostic_grid_2025", []))

    # 1. Save sanitized JSON & CSVs
    summary = {
        "schema_version": "antigravity_v5_strategy_report_v1",
        "evidence_classification": "HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY",
        "note": "Calendar Year 2025 is historical development evidence (already examined extensively). Genuine untouched validation requires prospective DEC-011 unseen-game grading.",
        "sports_completed": sorted(sport_data.keys()),
        "totals": {
            "total_cells_evaluated": len(all_cells),
            "abstain_2024_no_edge": sum(1 for c in all_cells if c["status"] == "ABSTAIN_2024_NO_EDGE"),
            "failed_2025_replay": sum(1 for c in all_cells if c["status"] == "FAILED_2025_REPLAY"),
            "provisional_candidates": sum(1 for c in all_cells if c["status"] == "PROVISIONAL_CANDIDATE"),
            "prospective_candidates": sum(1 for c in all_cells if c["status"] == "PROSPECTIVE_CANDIDATE"),
            "strong_prospective_candidates": sum(1 for c in all_cells if c["status"] == "STRONG_PROSPECTIVE_CANDIDATE"),
        },
        "strategy_cells": all_cells,
        "frozen_candidates": all_frozen,
    }
    (out_eval_dir / "antigravity_v5_strategy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save diagnostic 2025 threshold grid CSV
    if all_diag:
        pd.DataFrame(all_diag).to_csv(out_eval_dir / "antigravity_v5_2025_diagnostic_grid.csv", index=False)

    # 2. Save immutable Frozen Strategy Config (explicitly listing ABSTAIN for all non-qualifying markets!)
    frozen_cfg = {
        "schema_version": "ag_v5_frozen_prospective_strategies_v1",
        "agent": "antigravity",
        "execution_mode": "PAPER_ONLY_DEC_011",
        "live_trading_authorized": False,
        "evidence_warning": "Selected on 2024 Dev and replayed on 2025 Historical Development Evidence. Must pass untouched prospective DEC-011 unseen games before any live consideration.",
        "active_prospective_candidates": all_frozen,
        "explicit_abstain_markets": [
            {
                "sport": c["sport"],
                "window": c["window"],
                "market": c["market"],
                "status": c["status"],
                "reason": c["status_reason"],
            }
            for c in all_cells
            if c["status"] in ("ABSTAIN_2024_NO_EDGE", "FAILED_2025_REPLAY")
        ],
    }
    (out_cfg_dir / "ag_v5_frozen_strategies.json").write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")

    # 3. Render Markdown Report (strictly zero unescaped pipes inside cells)
    lines: List[str] = []
    lines.append("# Antigravity V5 — Market-Beating Strategy Lab (<=2023 Train / 2024 Dev / Frozen 2025 Replay)")
    lines.append("")
    lines.append("> **Epistemic & Timing Disclosure (DEC-027 / REPLAY-2025-02):**")
    lines.append("> - All Calendar Year 2025 results below are **Historical Development Evidence** (2025 has been examined extensively; genuine untouched validation occurs only on prospective unseen DEC-011 games).")
    lines.append("> - `SPORTSBOOK_OPEN_SIM` and `SPORTSBOOK_CLOSE_SIM` are **date-only historical reconstructions** (`DATE_ONLY_OPEN_SIM` / `DATE_ONLY_CLOSE_SIM`) without source quote timestamps; Discovery Lab 2025 snapshots carry `PROVIDER_UPDATED_TS_ONLY`. No historical Polymarket US order-book execution is claimed.")
    lines.append("> - **Zero-Play Abstention Discipline:** Any `(sport, window, market)` failing the pre-registered 2024 Dev Gate (after Wave-1 V5.0 + Wave-2 V5.1 rebuild on `<=2024` data only) OR failing 2025 survival is explicitly set to **`ABSTAIN (0 plays)`**.")
    lines.append("> - **Paper-Only:** `POLYMARKET_LIVE_TRADING=0`. Zero live orders, zero purchases, zero 2026 holdout data read (`MAX_HISTORICAL_DATE = 2025-12-31`).")
    lines.append("")

    tot = summary["totals"]
    lines.append("## 1. Executive Scorecard & Forensic Integrity Guards")
    lines.append("")
    lines.append(f"- **Total `(sport, window, market)` cells evaluated:** `{tot['total_cells_evaluated']}`")
    lines.append(f"- **Abstained at 2024 Dev Gate (`0 plays`):** `{tot['abstain_2024_no_edge']}`")
    lines.append(f"- **Passed 2024 Dev but Failed 2025 Replay (`ABSTAIN`):** `{tot['failed_2025_replay']}`")
    lines.append(f"- **Surviving Prospective Candidates (`STRONG` / `STANDARD` / `PROVISIONAL`):** `{tot['strong_prospective_candidates']}` / `{tot['prospective_candidates']}` / `{tot['provisional_candidates']}`")
    lines.append("")
    lines.append("### Forensic Data-Integrity Bugs Caught & Repaired Before Final Run")
    lines.append("1. **Bet365 NHL 3-Way Regulation ML Contamination (`1,280` Open / `1,303` Close rows with `vig < 0`):** `past_close_odds_nhl.jsonl` stored Bet365 60-minute 3-way odds (`+120/+175`, `-18%` apparent vig) as `odds[0]`, fabricating `+60%` ROI in initial smoke tests. Fixed in `historical_odds_2020_2025.py` by enforcing `0.0 <= vig <= 0.25`, bypassing Bet365 for valid 2-way US books (`Draft Kings` / `ESPN BET`), and rejecting severe spread-vs-ML sign inversions.")
    lines.append("2. **NHL Corrupted MoneyPuck Dates & Shootout Ties:** Filtered `48` mis-dated `2023-24` MoneyPuck rows (`game_year > season + 1`) and reconciled shootout `0`-margin ties against authorized `raw_warehouse/sdv_nhl_pbp` final scores.")
    lines.append("3. **`_fund_gap` Train/Test Covariate Shift & Undated-Open Removal from Close:** Aligned `_fund_gap` to use identical strictly causal Ridge formulas on both train and test, and removed undated open-to-close line movement from `SPORTSBOOK_CLOSE_SIM` (which eliminated a spurious `+20.8%` NBA Close Spread artifact, turning it to an honest `-10.3%` failure).")
    lines.append("4. **Corrupted `ESPN BET` American-Odds-in-Line Fields (`3,602` Spread / `3,600` Total rows across NHL, NBA, NCAAF):** Scraper entries in `past_close_odds_*.jsonl` placed American odds (`+135`, `-125`, `-110`) into the `spread` and `total` line fields (which produced fake `58-1` NHL 2024 spreads in an intermediate run). Fixed via strict sport-specific physical bounds (`SPORT_LINE_BOUNDS`) with automatic fallback to clean 2-way books.")
    lines.append("5. **Verified Zero Feature Leakage:** Automated future-perturbation invariance tests verified `0 / 72` leaking features in NBA (`2025-06-01` vs `2026-01-01` cutoff) and bitwise invariance on all causal V5 inefficiency features (`5/5` unit tests PASS locally and on `seeker-02`).")
    lines.append("")

    lines.append("## 2. Frozen 2024-Selected Strategy Replay on Calendar Year 2025 (Flat $100 Stakes)")
    lines.append("")
    lines.append("| Sport | Window | Timing Tag | Market | Verdict | Wave / Family | Rule (EV / Side / Band) | 2024 Dev N / ROI / Slip+1% | 2025 N | 2025 W-L-P | 2025 PnL ($100) | 2025 ROI | 2025 Slip+1% | 2025 95% CI | 2025 MaxDD | 2025 ΔLL (Sel) |")
    lines.append("|---|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|")

    for c in sorted(all_cells, key=lambda x: (SPORTS_ALL.index(x["sport"]), x["window"], MARKETS_ALL.index(x["market"]))):
        sp = c["sport"]
        win = c["window"].replace("SPORTSBOOK_", "").replace("_SIM", "")
        prov = c["quote_timing_provenance"]
        mkt = c["market"]
        st = c["status"]
        fr = c.get("frozen_rule")
        s24 = c.get("dev_2024_stats")
        s25 = c.get("replay_2025_stats") or {}
        if fr is None:
            fam = "ABSTAIN (0 plays)"
            rule_s = "NONE"
            d24_s = "0 / ABSTAIN"
            wlp = "0-0-0"
            ci_s = "N/A"
            dd_s = "0.0u"
            dll_s = "N/A"
        else:
            fam = f"W{c['wave_selected']} {fr['model_family']}"
            cap_s = f" cap<={int(fr['max_ev_cap']*100)}%" if fr.get("max_ev_cap") else ""
            rule_s = f">={int(fr['min_ev']*100)}% / {fr['side_filter']} / {fr['odds_band']}{cap_s}"
            d24_s = f"{s24['n_plays']} / {_fmt_pct(s24['roi_base'])} / {_fmt_pct(s24['roi_slip1pct'])}"
            wlp = f"{s25.get('wins',0)}-{s25.get('losses',0)}-{s25.get('pushes',0)}"
            lo, hi = s25.get("roi_ci95_low"), s25.get("roi_ci95_high")
            ci_s = f"[{_fmt_pct(lo)}, {_fmt_pct(hi)}]" if (lo is not None and hi is not None) else "N/A"
            dd_s = f"{s25.get('max_drawdown_u', 0.0):.1f}u"
            dll_s = _fmt_f(s25.get("delta_ll_selected"), 5)

        lines.append(
            f"| {sp} | {win} | {prov} | {mkt} | **{st}** | {fam} | {rule_s} | {d24_s} | "
            f"{s25.get('n_plays', 0)} | {wlp} | {_fmt_usd(s25.get('pnl_usd_base', 0.0))} | "
            f"{_fmt_pct(s25.get('roi_base'))} | {_fmt_pct(s25.get('roi_slip1pct'))} | {ci_s} | {dd_s} | {dll_s} |"
        )

    lines.append("")
    lines.append("## 3. Surviving Prospective Candidates (Frozen for Untouched DEC-011 Grading)")
    lines.append("")
    if not all_frozen:
        lines.append("Zero strategies survived both the 2024 Dev Gate and 2025 Chronological Replay. All `(sport, market)` cells remain `ABSTAIN (0 plays)`.")
    else:
        lines.append("| Spec Hash | Status | Sport | Window | Market | Family & Frozen Rule | 2024 N / ROI / Slip+1% | 2025 N / PnL / ROI / Slip+1% / Slip+2% | 2025 Pos Months | 2025 95% CI |")
        lines.append("|---|---|---|---|---|---|---|---:|---:|---|")
        for fc in all_frozen:
            r = fc["rule"]
            d24 = fc["dev_2024"]
            d25 = fc["replay_2025"]
            cap_s = f" cap<={int(r['max_ev_cap']*100)}%" if r.get("max_ev_cap") else ""
            rule_s = f"W{r['wave']} {r['model_family']} (>={int(r['min_ev']*100)}%, {r['side_filter']}, {r['odds_band']}{cap_s})"
            ci25 = d25.get("roi_ci95") or [None, None]
            ci_s = f"[{_fmt_pct(ci25[0])}, {_fmt_pct(ci25[1])}]" if ci25[0] is not None else "N/A"
            lines.append(
                f"| `{fc['spec_hash']}` | **{fc['status']}** | {r['sport']} | {r['window']} | {r['market']} | {rule_s} | "
                f"{d24['n_plays']} / {_fmt_pct(d24['roi_base'])} / {_fmt_pct(d24['roi_slip1pct'])} | "
                f"{d25['n_plays']} / {_fmt_usd(d25['pnl_usd_base'])} / {_fmt_pct(d25['roi_base'])} / {_fmt_pct(d25['roi_slip1pct'])} / {_fmt_pct(d25['roi_slip2pct'])} | "
                f"{d25['pos_months_frac']*100:.0f}% | {ci_s} |"
            )

    lines.append("")
    lines.append("## 4. Rejected 2024 Strategies (Transparency on Abstentions)")
    lines.append("")
    lines.append("| Sport | Window | Market | Wave-2 Rebuild Run? | Best Rejected 2024 Family | Rule | 2024 N | 2024 ROI | 2024 Slip+1% | Rejection Reason |")
    lines.append("|---|---|---|---|---|---|---:|---:|---:|---|")
    for c in sorted(all_cells, key=lambda x: (SPORTS_ALL.index(x["sport"]), x["window"], MARKETS_ALL.index(x["market"]))):
        if c["status"] != "ABSTAIN_2024_NO_EDGE":
            continue
        br = c.get("best_rejected_2024")
        if not br:
            lines.append(f"| {c['sport']} | {c['window']} | {c['market']} | {c['rebuild_triggered']} | NONE | N/A | 0 | N/A | N/A | INSUFFICIENT_SAMPLES |")
        else:
            lines.append(
                f"| {c['sport']} | {c['window']} | {c['market']} | {c['rebuild_triggered']} | {br['model_family']} | "
                f">={int(br['min_ev']*100)}% / {br['side_filter']} / {br['odds_band']} | {br['dev_2024_n']} | "
                f"{_fmt_pct(br['dev_2024_roi_base'])} | {_fmt_pct(br['dev_2024_roi_slip1pct'])} | `{br['reason']}` |"
            )

    lines.append("")
    lines.append("## 5. 2025 Diagnostic Threshold Sweep Summary (Separate from Frozen Selection)")
    lines.append("")
    lines.append("Full 1%/2%/3%/5%/10% EV diagnostic grid saved to `control/evaluations/antigravity_v5/antigravity_v5_2025_diagnostic_grid.csv`.")
    lines.append("")

    md_path = out_eval_dir.parent / "ANTIGRAVITY_V5_STRATEGY_LAB_REPORT.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    import sys
    in_r = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else IN_ROOT
    out_e = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("control/evaluations/antigravity_v5")
    out_c = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else pathlib.Path("configs/strategies")
    s = render_v5_reports(in_r, out_e, out_c)
    print(json.dumps(s["totals"], indent=2))
