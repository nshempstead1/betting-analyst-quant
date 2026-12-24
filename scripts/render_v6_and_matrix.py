"""Render sanitized Antigravity V6 2025–2026 Rebuild Report & append EXPERIMENT_REGISTRY.jsonl entries.

Reads only aggregate JSON receipts (`v6_master_summary.json`). Zero game-level rows ever emitted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List


def _fmt(v: Any, digits: int = 5) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def _fmt_signed(v: Any, digits: int = 5, suffix: str = "") -> str:
    if v is None:
        return "N/A"
    return f"{float(v):+.{digits}f}{suffix}"


def render_v6_report(master: Dict[str, Any], out_md: Path, exp_jsonl: Path | None = None) -> None:
    lines: List[str] = []
    lines.append("# Antigravity V6 — Independent 5-Sport 2025 & 2026 Rebuild Report (`REBUILD-2526-01-AG`)")
    lines.append("")
    lines.append("- **Model Owner / Isolation:** Antigravity (`antigravity-research`, UID `993`, `POLYMARKET_LIVE_TRADING=0`, zero peer inputs, zero protected holdout access).")
    lines.append("- **Ordinary Historical Cutoff:** `<= 2026-12-21` (strictly BEFORE `2026-12-22` protected prospective holdout).")
    lines.append("- **Evaluation Tracks:**")
    lines.append("  - **Track A (Expanding Walk-Forward):** Quarterly chronological expanding refits (semi-annual H1/H2 for NCAAB >20k rows) with 1-day embargo across both Calendar 2025 and Completed Ordinary 2026 (reported separately).")
    lines.append("  - **Track B (Fixed End-2025 Fit on 2026):** Single frozen fit on `<= 2025-12-30` evaluated untouched on eligible 2026 games (`2026-01-01 .. 2026-12-21`).")
    lines.append("- **Classification:** `HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY` — zero production deployment or live order changes.")
    lines.append("")

    # 1. Coverage & Utilization Receipts Table
    lines.append("## 1. Programmatic Data Utilization & Coverage Receipts (`raw_v2_20261224T123054Z_622015` + 340-Date KenPom PIT)")
    lines.append("")
    lines.append("| Sport | History Window | Total Games | 2025 Games | 2026 Games | Fund Feats | Enh Feats | Files Read | Raw Rows Read | Duration | Predictions SHA-256 (12c) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    tot_files = 0
    tot_rows = 0
    for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
        if sp not in master:
            continue
        r = master[sp]
        c = r["counts"]
        ur = r.get("utilization_receipt") or {}
        nf = int(ur.get("files_consumed_count") or ur.get("unique_files_read") or 0)
        nr = int(ur.get("raw_rows_processed") or ur.get("total_rows_read") or 0)
        tot_files += nf
        tot_rows += nr
        lines.append(
            f"| **{sp}** | `{c['history_min_date']}..{c['history_max_date']}` | {c['total_history_rows']:,} | {c['games_2025']:,} | {c['games_2026']:,} | "
            f"{c['n_fund_features']} | {c['n_enh_features']} | {nf} | {nr:,} | {r['duration_seconds']:.1f}s | `{r['predictions_parquet_sha256'][:12]}` |"
        )
    lines.append(f"| **Total** | — | — | — | — | — | — | **{tot_files}** | **{tot_rows:,}** | — | — |")
    lines.append("")

    # 2. Dual-Track Accuracy, Calibration & Market Comparison
    lines.append("## 2. Dual-Track Forecasting Accuracy, Calibration & Matched Market Comparison (2025 vs. 2026)")
    lines.append("")
    lines.append("| Sport | Family | Track / Year | N Games | Acc % | Log-Loss | Brier | ECE | Margin MAE | Total MAE | Matched Mkt N | ΔLL vs Mkt | Mkt-Res Corr |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
        if sp not in master:
            continue
        acc = master[sp]["accuracy"]
        for fam, tracks in acc.items():
            for tkey, tlbl in (
                ("track_a_wf_2025", "WF 2025"),
                ("track_a_wf_2026", "WF 2026"),
                ("track_b_fixed_end2025_on_2026", "Fixed End-25 -> 2026"),
            ):
                blk = tracks.get(tkey)
                if not blk or blk.get("n_games", 0) == 0:
                    continue
                mm = blk.get("matched_market") or {}
                lines.append(
                    f"| **{sp}** | `{fam}` | {tlbl} | {blk['n_games']:,} | {_fmt(blk.get('accuracy_pct'), 2)}% | "
                    f"{_fmt(blk.get('log_loss'), 5)} | {_fmt(blk.get('brier'), 5)} | {_fmt(blk.get('ece'), 4)} | "
                    f"{_fmt(blk.get('margin_mae'), 3)} | {_fmt(blk.get('total_mae'), 3)} | "
                    f"{mm.get('n_matched', 0):,} | {_fmt_signed(mm.get('log_loss_delta_vs_mkt'), 5)} | {_fmt(mm.get('market_residual_corr'), 4)} |"
                )
    lines.append("")

    # 3. Controlled Chronological Feature Ablations (Quantifying Every Source's Incremental Contribution)
    lines.append("## 3. Controlled Chronological Feature Ablations (ΔLog-Loss Impact on 2025 & 2026)")
    lines.append("")
    lines.append("*Note: For `drop_*` ablations, **positive** `ΔLL when dropped` means dropping that feature group worsened log-loss (i.e., the feature group **helped**). For `add_official_kenpom_pit`, **negative** `ΔLL` means adding prior-day Official KenPom PIT **improved** log-loss.*")
    lines.append("")
    lines.append("| Sport | Ablation Variant | Feats | 2025 LL | ΔLL 2025 | 2026 LL | ΔLL 2026 | Verdict |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
        if sp not in master:
            continue
        ab = master[sp]["ablations"]
        for name, row in ab.items():
            if row.get("skipped"):
                continue
            if name == "add_official_kenpom_pit":
                ll25 = (row.get("all_2025") or {}).get("log_loss")
                ll26 = (row.get("all_2026") or {}).get("log_loss")
                d25 = row.get("delta_ll_all_2025")
                d26 = row.get("delta_ll_all_2026")
                verdict = "HELPED BOTH YEARS" if (d25 is not None and d26 is not None and d25 < 0 and d26 < 0) else "MIXED/NEUTRAL"
                lines.append(f"| **{sp}** | `{name}` (All) | {row['n_features']} | {_fmt(ll25, 5)} | {_fmt_signed(d25, 5)} | {_fmt(ll26, 5)} | {_fmt_signed(d26, 5)} | {verdict} |")
                p25 = row.get("paired_kp_matched_2025") or {}
                p26 = row.get("paired_kp_matched_2026") or {}
                lines.append(
                    f"| **{sp}** | `paired_kenpom_matched` (N25={p25.get('n_games', 0):,}, N26={p26.get('n_games', 0):,}) | {row['n_features']} | "
                    f"{_fmt(p25.get('enh_ll'), 5)} vs {_fmt(p25.get('fund_ll'), 5)} | {_fmt_signed(p25.get('delta_ll'), 5)} | "
                    f"{_fmt(p26.get('enh_ll'), 5)} vs {_fmt(p26.get('fund_ll'), 5)} | {_fmt_signed(p26.get('delta_ll'), 5)} | "
                    f"Margin MAE 25: {_fmt(p25.get('fund_margin_mae'), 2)}->{_fmt(p25.get('enh_margin_mae'), 2)}; 26: {_fmt(p26.get('fund_margin_mae'), 2)}->{_fmt(p26.get('enh_margin_mae'), 2)} |"
                )
            else:
                ll25 = (row.get("y2025") or {}).get("log_loss")
                ll26 = (row.get("y2026") or {}).get("log_loss")
                d25 = row.get("delta_ll_when_dropped_2025", row.get("delta_ll_2025"))
                d26 = row.get("delta_ll_when_dropped_2026", row.get("delta_ll_2026"))
                if name == "full_v6_fundamental":
                    verdict = "BASELINE"
                elif d25 is not None and d26 is not None and d25 > 0 and d26 > 0:
                    verdict = "HELPED BOTH YEARS"
                elif d25 is not None and d26 is not None and d25 < 0 and d26 < 0:
                    verdict = "HURT BOTH YEARS"
                else:
                    verdict = "MIXED"
                lines.append(f"| **{sp}** | `{name}` | {row['n_features']} | {_fmt(ll25, 5)} | {_fmt_signed(d25, 5)} | {_fmt(ll26, 5)} | {_fmt_signed(d26, 5)} | {verdict} |")
    lines.append("")

    # 4. Predeclared Primary Betting Strategy Results (2025 & 2026, Flat $100 & 1u, Slippage, DD, CLV & 95% CIs)
    lines.append("## 4. Predeclared Primary Betting Strategy Evaluation (`2024` Dev Selection -> Frozen `2025` & `2026` Replay)")
    lines.append("")
    lines.append("| Sport | Family | Market | Regime (Provenance) | Rule | Yr | Priced | Plays (Uniq) | W-L-P | Flat $100 P&L (1u) | ROI % | Slip+1% | Slip+2% | MaxDD $ | 95% CI % | CLV bps |")
    lines.append("|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|")

    new_exp_rows: List[Dict[str, Any]] = []
    for sp in ("NFL", "NBA", "NHL", "NCAAB", "NCAAF"):
        if sp not in master:
            continue
        strats = master[sp]["strategies"]
        for fam, cells in strats.items():
            for cell_key, cell in cells.items():
                dec_lbl = cell["predeclared_decision"]
                prov = cell["timing_provenance"]
                for yr_lbl, yk in (("2025", "wf_2025"), ("2026", "wf_2026"), ("2026-Fix", "fixed_end2025_on_2026")):
                    st = cell.get(yk)
                    if not st or st.get("n_priced", 0) == 0:
                        continue
                    ci = st.get("roi_ci95_pct") or [None, None]
                    ci_s = f"[{ci[0]:+.1f}, {ci[1]:+.1f}]" if (ci[0] is not None and ci[1] is not None) else "N/A"
                    clv_s = f"{st['clv_open_to_close_bps']:+.1f}" if st.get("clv_open_to_close_bps") is not None else "N/A"
                    lines.append(
                        f"| **{sp}** | `{fam}` | {cell['market']} | `{cell['price_prefix'].upper()}` (`{prov}`) | `{dec_lbl}` (EV>={cell['ev_min']*100:.0f}%) | {yr_lbl} | "
                        f"{st['n_priced']:,} | {st['n_plays']:,} ({st['unique_exposures']:,}) | {st['W']}-{st['L']}-{st['P']} | "
                        f"{st['flat_100_pnl']:+,.0f} ({st['flat_1u_pnl']:+.2f}u) | {st['roi_pct']:+.2f}% | {st['roi_after_1pct_slip_pct']:+.2f}% | "
                        f"{st['roi_after_2pct_slip_pct']:+.2f}% | {st['max_dd_usd']:,.0f} | {ci_s} | {clv_s} |"
                    )
                # Append aggregate experiment registry record (preserving ALL failed/abstained runs!)
                st25 = cell.get("wf_2025") or {}
                st26 = cell.get("wf_2026") or {}
                new_exp_rows.append({
                    "decision_id": "DEC-028",
                    "assignment_id": "REBUILD-2526-01-AG",
                    "experiment_id": f"dec028_ag_v6_{sp.lower()}_{fam.lower()}_{cell_key.lower()}",
                    "provider": "antigravity",
                    "developer": "antigravity",
                    "model_version": "antigravity_v6.0",
                    "family": fam,
                    "sport": sp,
                    "market": cell["market"],
                    "price_prefix": cell["price_prefix"],
                    "quote_timing_provenance": prov,
                    "predeclared_decision": dec_lbl,
                    "ev_min": cell["ev_min"],
                    "wf_2025_n_plays": st25.get("n_plays", 0),
                    "wf_2025_roi_pct": st25.get("roi_pct"),
                    "wf_2025_slip1pct_roi_pct": st25.get("roi_after_1pct_slip_pct"),
                    "wf_2025_pnl_usd100": st25.get("flat_100_pnl"),
                    "wf_2026_n_plays": st26.get("n_plays", 0),
                    "wf_2026_roi_pct": st26.get("roi_pct"),
                    "wf_2026_slip1pct_roi_pct": st26.get("roi_after_1pct_slip_pct"),
                    "wf_2026_pnl_usd100": st26.get("flat_100_pnl"),
                    "status": "ABSTAINED_DEV_FAIL" if dec_lbl == "ABSTAIN" else ("POSITIVE_SLIP1" if (st25.get("roi_after_1pct_slip_pct", -1) > 0 and st26.get("roi_after_1pct_slip_pct", -1) > 0) else "FAILED_OR_UNCONFIRMED"),
                    "verification_tier": "HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY",
                    "report_path": "control/evaluations/ANTIGRAVITY_V6_2025_2026_REBUILD_REPORT.md",
                    "evaluated_utc": master[sp]["generated_utc"],
                })

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md} ({len(lines)} lines)")

    if exp_jsonl is not None:
        existing_ids = set()
        if exp_jsonl.exists():
            for line in exp_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        existing_ids.add(json.loads(line).get("experiment_id"))
                    except Exception:
                        pass
        added = 0
        with exp_jsonl.open("a", encoding="utf-8") as fh:
            for rec in new_exp_rows:
                if rec["experiment_id"] not in existing_ids:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
                    added += 1
        print(f"Appended {added} new V6 experiment rows to {exp_jsonl}")


if __name__ == "__main__":
    master_path = Path(sys.argv[1])
    out_md_path = Path(sys.argv[2])
    exp_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    render_v6_report(json.loads(master_path.read_text(encoding="utf-8")), out_md_path, exp_path)
