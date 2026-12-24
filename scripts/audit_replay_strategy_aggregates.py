"""Reproduce STRATEGY_2025_AGGREGATES.md from the published DEC-026 CSV only."""
import argparse
import csv
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

SOURCE = Path("control/evaluations/replay_2025_v2/timing_repaired_2025_betting.csv")
DIGEST = "6d2f720f0fde334468c592646dbe3eddebf8f0af33e4a9e0c2f883557ceebdc3"
THRESHOLDS = ("1.0", "3.0", "5.0", "10.0")
KEY = ("agent", "sport", "model_version", "price_regime")
FAMILIES = {
    "EXISTING_BASELINE": "Antigravity GLM",
    "CONTROLLED_ABLATION": "Antigravity ablations",
    "EXISTING_V40_BASELINE": "Antigravity V4.0",
    "REBUILT_V41_BASELINE": "Antigravity V4.1",
    "REBUILT_V42_NEW_DATA": "Antigravity V4.2",
    "CLAUDE_V30_BASELINE": "Claude v3.0",
    "CLAUDE_V31_REBUILT": "Claude v3.1",
    "CODEX_V31_BASELINE": "Codex V3.1",
    "CODEX_U01_REBUILT": "Codex U01 and KenPom",
}
PRICES = {
    "SPORTSBOOK_OPEN_SIM": "Sportsbook opening",
    **{"CONSENSUS_DLAB_T" + t: "Consensus T−" + t.lower()
       for t in ("24H", "6H", "60M", "15M", "5M")},
    "CONSENSUS_DLAB_PREGAME": "Consensus pregame",
    "SPORTSBOOK_CLOSE_SIM": "Sportsbook closing",
}


def by(rows, *fields):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in fields)].append(r)
    return grouped


def load(path):
    # Only the published aggregate is accepted. Normalize git's optional CRLF conversion.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Expected the unmodified aggregate CSV at e84a4a8")
    rows = list(csv.DictReader(data.decode().splitlines()))
    for r in rows:
        for field in ("plays", "wins", "losses", "pushes"):
            r[field] = int(r[field])
        for field in ("net_usd", "roi_after_1pct_slip_pct", "roi_after_2pct_slip_pct",
                      "roi_ci95_lo_pct", "roi_ci95_hi_pct"):
            r[field] = Decimal(r[field]) if r[field] else None
        lo, hi = r["roi_ci95_lo_pct"], r["roi_ci95_hi_pct"]
        if (lo is None) != (hi is None) or (lo is not None and lo > hi):
            raise ValueError("Incomplete or reversed confidence interval")
        if r["plays"] != r["wins"] + r["losses"] + r["pushes"] or r["plays"] <= 0:
            raise ValueError("Outcome counts do not reconcile")
        if abs(r["net_usd"] / r["plays"] - Decimal(r["roi_pct"])) > Decimal("0.0051"):
            raise ValueError("Flat $100 ROI does not reconcile")
    for group in by(rows, *KEY, "edge_threshold_pct").values():
        markets = {r["market"]: r for r in group}
        if len(markets) != len(group) or not set(markets) <= {"ALL", "ML", "SPREAD", "TOTAL"}:
            raise ValueError("Duplicate or unexpected market")
        combined = markets.pop("ALL")
        for field in ("plays", "wins", "losses", "pushes", "net_usd"):
            diff = combined[field] - sum(r[field] for r in markets.values())
            if abs(diff) > (Decimal("0.01") if field == "net_usd" else 0):
                raise ValueError("Combined and component rows disagree")
    return rows


def pos(r):
    # A positive dollar amount can round to 0.00% in the published ROI column.
    return r["net_usd"] > 0


def interval_above(r, floor=0):
    return r["roi_ci95_lo_pct"] is not None and r["roi_ci95_lo_pct"] > floor


def signs(rows):
    return f"{sum(map(pos, rows)):,} / {sum(r['net_usd'] < 0 for r in rows):,}"


def stress(rows, label):
    lo = sum(interval_above(r) for r in rows)
    hi = sum(r["roi_ci95_hi_pct"] is not None and r["roi_ci95_hi_pct"] < 0 for r in rows)
    missing = sum(r["roi_ci95_lo_pct"] is None for r in rows)
    slip = [sum(r[f"roi_after_{n}pct_slip_pct"] > 0 for r in rows) for n in (1, 2)]
    return (f"| {label} | {len(rows):,} | {signs(rows)} | {slip[0]} | {slip[1]} | "
            f"{lo} | {hi} | {missing} | {sum(interval_above(r, 2) for r in rows)} |")


def paths(rows, label):
    curves = by(rows, *KEY, "market")
    complete = [g for g in curves.values() if len(g) == len(THRESHOLDS)]
    metrics = (pos, lambda r: r["roi_after_2pct_slip_pct"] > 0, interval_above)
    counts = [sum(all(test(r) for r in g) for g in complete) for test in metrics]
    return (f"| {label} | {len(complete):,} | {len(curves) - len(complete)} | "
            f"{counts[0]} | {counts[1]} | {counts[2]} |")


def report(rows):
    pools = [[r for r in rows if (r["market"] == "ALL") == combined] for combined in (True, False)]
    all3, parts3 = [[r for r in pool if r["edge_threshold_pct"] == "3.0"] for pool in pools]
    wins = sum(map(pos, all3))
    provided = sum(r["roi_ci95_lo_pct"] is not None for r in all3)
    positive_ci = [r for r in parts3 if interval_above(r)]
    lines = [
        "# Calendar 2025 strategy audit · DEC-026",
        "",
        f"**{wins} of {len(all3)} combined-market simulations gained money at the 3% estimated "
        f"edge cutoff. {len(all3) - wins} lost money.** None of the {provided} published 95% "
        f"ROI intervals was wholly positive. The other {len(all3) - provided} were missing. "
        "The [timing correction](REPLAY_2025_CORRECTION.md) withdraws all previous verification. "
        "No strategy here establishes positive expected value.",
        "",
        f"The [published CSV](replay_2025_v2/{SOURCE.name}) at `e84a4a8` contains "
        f"{len(rows):,} rows covering {len(by(rows, *KEY[:3]))} agent × sport × model versions. "
        "Each combined result counts one version at one price horizon. A single-market result "
        "adds moneyline, spread or total as a separate dimension. Never add these two views. "
        "Games overlap across agents, variants, horizons and thresholds. These counts cannot "
        "measure independent trials, unique wagers or portfolio profit.",
        "",
        "## Gains and losses at the fixed 3% cutoff",
        "",
        "Each pair gives **positive / negative** counts by simulated net dollars. "
        "No result broke even. Each section partitions the same sample. Build families follow "
        "the original CSV labels, including controls. Comparisons use different game sets.",
        "",
        "| Group | Combined | Single markets |",
        "|---|---:|---:|",
        f"| **All** | **{signs(all3)}** | **{signs(parts3)}** |",
    ]
    groups = [
        ("agent", dict(antigravity="Antigravity", claude="Claude", codex="Codex")),
        ("build_class", FAMILIES),
        ("sport", {s: s for s in ("NBA", "NCAAB", "NCAAF", "NFL", "NHL")}),
        ("price_regime", PRICES),
        ("market", dict(ML="Moneyline", SPREAD="Spread", TOTAL="Total")),
    ]
    for field, labels in groups:
        for key, label in labels.items():
            both = [signs([r for r in sample if r[field] == key]) for sample in (all3, parts3)]
            lines.append(f"| {label} | {'—' if field == 'market' else both[0]} | {both[1]} |")
    lines.extend([
        "",
        "## Sensitivity across all published cutoffs",
        "",
        "Cost columns count strictly positive published ROI after subtracting one or two "
        "percentage points. CI columns count nominal 95% ROI intervals entirely above or below "
        "zero. The last column shifts the lower bound by two points under the same constant "
        "cost assumption. No interval adjusts for searching multiple strategies.",
        "",
        "| View and cutoff | Rows | Gain / loss | +1 cost | +2 cost | CI above | CI below | CI missing | CI above after +2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    labels = ("Combined", "Single")
    for label, pool in zip(labels, pools):
        for edge in THRESHOLDS:
            lines.append(stress([r for r in pool if r["edge_threshold_pct"] == edge],
                                f"{label} {int(float(edge))}%"))
    lines.extend([
        "",
        "The following counts require the same version, sport, horizon and market to satisfy "
        "each condition at **all four** cutoffs. An absent row contributes no result.",
        "",
        "| View | Complete series | Incomplete | Always positive | Always positive after +2 | CI always above zero |",
        "|---|---:|---:|---:|---:|---:|",
        *[paths(pool, label) for label, pool in zip(labels, pools)],
        "",
        "## Evidence limits",
        "",
        f"- At 3%, {len(positive_ci)} single-market intervals were wholly positive. "
        f"{sum(r['price_regime'] == 'SPORTSBOOK_OPEN_SIM' for r in positive_ci)} came from "
        "undated openings and the rest from pregame simulations with unverified input timing. "
        f"The highest lower bound was {max(r['roi_ci95_lo_pct'] for r in positive_ci)}%. "
        "A one-point cost increase removes all five nominal interval gains.",
        f"- {sum(r['plays'] < 30 for r in all3)} combined rows and "
        f"{sum(r['plays'] < 30 for r in parts3)} single-market rows had fewer than 30 "
        "selections at 3%. The CSV has no NFL opening rows or fixed-hour/minute NHL or NCAAF rows. "
        "Six component rows are absent at 3%. Missing evidence counts as unknown.",
        "- The CSV lacks game identifiers, original UTC quote and observation times, input "
        "availability, fit cutoffs and executable Polymarket US `bestAsk` or `bestBid`. "
        "It cannot establish fills, causal timing, paired comparisons, fresh peer rebuilds "
        "or live results. Historical 2025 outcomes were already known.",
        "",
        "## Reproduction",
        "",
        f"Run `python scripts/audit_replay_strategy_aggregates.py` from the repository root. "
        f"The [script](../../scripts/audit_replay_strategy_aggregates.py) checks the CSV digest, "
        f"row keys, outcomes, flat $100 ROI and all {len(pools[0]):,} combined rows against "
        "their component counts and net dollars within one cent. It reads no game records.",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=SOURCE)
    args = parser.parse_args()
    print(report(load(args.csv)), end="")
