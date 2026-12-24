"""Render historical replay reports from schema-v3 aggregate evidence only."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

DEFAULT_DIRECTORY = Path(__file__).resolve().parents[3] / "control/evaluations/replay_2025_v3"
SUMMARY = "timing_repaired_2025_summary.json"
BETTING = "timing_repaired_2025_betting.csv"
AUDIT = "REPLAY_2025_TIMING_AUDIT.md"
COMPARISON = "REPLAY_2025_TIMING_REPAIRED_COMPARISON.md"
MISSING = "—"


def _cell(value: Any) -> str:
    if value is None or pd.isna(value):
        return MISSING
    return " ".join(str(value).splitlines()).replace("|", r"\|")


def _fmt(value: Any, spec: str = ",", suffix: str = "") -> str:
    if value is None or pd.isna(value) or not math.isfinite(value):
        return MISSING
    return format(value, spec) + suffix


def _roi_interval(row: dict) -> str:
    bounds = [_fmt(row.get(f"roi_ci95_{key}_pct"), "+.2f", "%") for key in ("lo", "hi")]
    return MISSING if MISSING in bounds else " to ".join(bounds)


def _table(lines: list[str], title: str, headers: str, rows: Iterable) -> None:
    lines.extend([f"## {title}", ""])
    keys = headers.split("|")
    lines.extend(["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)])
    empty = True
    for row in rows:
        empty = False
        lines.append("| " + " | ".join(map(_cell, row)) + " |")
    if empty:
        lines[-2:] = ["No rows supplied."]
    lines.append("")


def _heading(data: dict, title: str) -> list[str]:
    if data.get("schema_version") != 3:
        raise ValueError("Require replay schema 3. Regenerate the aggregates with the current evaluator.")
    lines = [f"# {title}", ""]
    for label, field in (("Run", "decision_ref"), ("Generated UTC", "generated_utc"),
                         ("Evidence", "evidence_classification"), ("Polymarket US coverage", "polymarket_us_2025")):
        if data.get(field):
            lines.extend([f"**{label}** {_cell(data[field])}", ""])
    lines.extend(["These historical simulations do not establish executable prices, live fills or future returns. "
                  "A dash indicates unavailable evidence.", ""])
    return lines


def render_timing_audit(data: dict, df_bet: pd.DataFrame) -> str:
    lines = _heading(data, "Replay timing audit")
    audit = data["timing_audit"]
    counts = audit["timing_classification_counts"]
    total = audit["total_forecast_price_pairs_audited"]
    if total != sum(counts.values()) or any(n < 0 for n in counts.values()):
        raise ValueError("Timing counts do not reconcile with the reported pair total")
    lines.extend([f"The evaluator audited {total:,} forecast and price pairs. A game can appear "
                  "under several models and horizons. Counts include pairs without a qualifying play.", ""])
    _table(lines, "Timing classifications", "Classification|Pairs|Share", (
        (reason, _fmt(n), f"{n / total:.2%}" if total else MISSING)
        for reason, n in sorted(counts.items())
    ))
    _table(lines, "Classifications by sport and price horizon", "Sport|Horizon|Classification|Pairs", (
        (*key.split("|", 1), reason, _fmt(n))
        for key, reasons in sorted(audit.get("timing_by_sport_regime", {}).items())
        for reason, n in sorted(reasons.items())
    ))
    _table(lines, "Exclusions", "Sport|Horizon|Reason|Pairs", (
        (*key.split("|", 2), _fmt(n))
        for key, n in sorted(audit.get("hard_exclusions_by_sport_regime_reason", {}).items())
    ))
    return "\n".join(lines)


def _matched_rows(rows: list[dict]) -> list[tuple]:
    groups = {}
    for r in rows:
        key = r["sport"], r["model_family"], r["price_regime"]
        groups.setdefault(key, []).append(r)
    result = []
    for key, group in sorted(groups.items()):
        agents = {r["agent"] for r in group}
        sizes = {r["n_matched"] for r in group}
        if (agents != {"antigravity", "claude", "codex"} or len(sizes) != 1
                or not all(n is not None and n > 0 for n in sizes)):
            raise ValueError(f"Incomplete or unequal three-agent cohort for {key}")
        for r in group:
            result.append((*key, r["agent"], r["model_version"], _fmt(r["n_matched"]),
                           _fmt(r.get("log_loss"), ".5f"), _fmt(r.get("brier"), ".5f"),
                           _fmt(r.get("plays")), _fmt(r.get("net_usd"), "+,.2f"),
                           _fmt(r.get("roi_pct"), "+.2f", "%"), _roi_interval(r)))
    return result


def _pair(row: dict, metric: str, suffix: str = "", spec: str = ".5f") -> str:
    return " → ".join(_fmt(row.get(f"{metric}_{version}{suffix}"), spec)
                      for version in ("v41", "v42"))


def render_comparison(data: dict, df_bet: pd.DataFrame) -> str:
    lines = _heading(data, "Historical model comparison")
    _table(lines, "Independent rebuilds", "Sport|Reported status", sorted(data["rebuilt_status"].items()))
    matched = _matched_rows(data["matched_3agent_timing_repaired"])
    if not matched:
        lines.extend(["**No three-agent comparison is available for the rebuilt models.**", ""])
    else:
        _table(lines, "Matched rebuilds",
               "Sport|Family|Horizon|Agent|Model|Games|Log loss|Brier|Plays|Net USD|ROI|95% ROI interval",
               matched)
    _table(lines, "Candidate checks (baseline → candidate)",
           "Sport|Baseline|Candidate|Horizon|Games|Log loss|Brier|ECE|Calibration slope|ROI (%)|Drawdown USD|Verdict|Reason", (
        (g["sport"], g["v41_model"], g["v42_model"], g["price_regime"], _fmt(g["n_matched"]),
         _pair(g, "ll"), _pair(g, "brier"), _pair(g, "ece"), _pair(g, "cal_slope", spec=".3f"),
         _pair(g, "roi", "_pct", "+.2f"), _pair(g, "dd", "_usd", ",.2f"),
         g["gate_verdict"], g["gate_reason"])
        for g in data["v42_vs_v41_preregistered_gate"]
    ))
    lines.extend(["Per-model results can cover different games. Compare agents on the matched rows above. "
                  "The same play can appear in several markets, thresholds or horizons. "
                  "The [aggregate CSV](" + BETTING + ") contains the threshold breakdown.", ""])
    _table(lines, "Forecast accuracy by model",
           "Sport|Agent|Model|Horizon|Games|Eligible|Accuracy|Log loss|Brier|ECE|Margin MAE|Total MAE", (
        (r["sport"], r["agent"], r["model_version"], r.get("price_regime"), _fmt(r.get("n_games")), _fmt(r.get("eligible_games")),
         _fmt(r.get("accuracy_pct"), ".2f", "%"), _fmt(r.get("log_loss"), ".5f"),
         _fmt(r.get("brier"), ".5f"), _fmt(r.get("ece"), ".4f"),
         _fmt(r.get("margin_mae"), ".3f"), _fmt(r.get("total_mae"), ".3f"))
        for r in data["master_accuracy"]
    ))
    primary = [] if df_bet.empty else df_bet[df_bet["edge_threshold_pct"] == 3.0].to_dict("records")
    for eligible, label in ((True, "Timing-eligible simulations"), (False, "Descriptive benchmarks only")):
        _table(lines, label + " at 3% estimated edge",
               "Sport|Agent|Model|Horizon|Timing|Market|Plays|Unique exposures|W-L-P|Net units|Net USD|ROI|95% ROI interval|ROI after 1% slip|ROI after 2% slip|Drawdown USD", (
            (r["sport"], r["agent"], r["model_version"], r["price_regime"], r["timing_classification"],
             r["market"], _fmt(r["plays"]), _fmt(r.get("unique_game_market_exposures")),
             "-".join(_fmt(r.get(k)) for k in ("wins", "losses", "pushes")),
             _fmt(r.get("net_u"), "+.2f"), _fmt(r.get("net_usd"), "+,.2f"),
             _fmt(r.get("roi_pct"), "+.2f", "%"), _roi_interval(r),
             _fmt(r.get("roi_after_1pct_slip_pct"), "+.2f", "%"),
             _fmt(r.get("roi_after_2pct_slip_pct"), "+.2f", "%"), _fmt(r.get("max_dd_usd"), ",.2f"))
            for r in primary if (r.get("validated_for_profitability") is True) == eligible
        ))
        _table(lines, label + " by month at 3% estimated edge",
               "Sport|Agent|Model|Horizon|Month|Plays|Net units|Net USD|ROI", (
            (r["sport"], r["agent"], r["model_version"], r["price_regime"], r["month"],
             _fmt(r.get("plays")), _fmt(r.get("net_u"), "+.2f"), _fmt(r.get("net_usd"), "+,.2f"),
             _fmt(r.get("roi_pct"), "+.2f", "%"))
            for r in data["monthly_3pct"] if (r.get("validated_for_profitability") is True) == eligible
        ))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY,
                        help="Directory containing the v3 summary and aggregate CSV. Reports are written here.")
    directory = parser.parse_args().directory
    data = json.loads((directory / SUMMARY).read_text(encoding="utf-8"))
    try:
        df_bet = pd.read_csv(directory / BETTING)
    except pd.errors.EmptyDataError:
        df_bet = pd.DataFrame()
    reports = {AUDIT: render_timing_audit(data, df_bet), COMPARISON: render_comparison(data, df_bet)}
    for name, report in reports.items():
        (directory / name).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
