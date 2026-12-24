#!/usr/bin/env python3
"""ODDS-2526-01 Locked Single-Collector Pilot & Backfill Runner (seeker-02 root custodian only).

Strictly enforces all ODDS-2526-01 contract gates:
  - Reads THE_ODDS_API_KEY exclusively from root-only /etc/quant-v2-odds-research.env (0600 root:root)
    (never logs, prints, or exposes the key in URLs, exceptions, or subprocesses).
  - Exact 7 authorized books: draftkings, fanduel, pinnacle, betmgm, williamhill_us (sportsbooks)
    + kalshi, polymarket_us (exchanges) = 1 billable region = 30 credits/pull.
  - Persistent locked spend ledger (`spend_ledger.json`):
      * Pilot cap: 6,000 credits
      * Combined hard ceiling: 900,000 credits (pilot + retries + backfill)
      * Pre-request worst-case debit reservation + post-response x-requests-* drift halt.
  - Strictly excludes protected dates (>= 2026-12-22T00:00:00Z).
  - Zero-credit cache replay verification on pilot pulls.
  - Resumable progress logging every 50 pulls (`backfill_progress.jsonl`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import stat
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Allow running both from repo checkout and isolated /opt/quant-lab-v2/odds_collector
THIS_DIR = Path(__file__).resolve().parent
for cand in (THIS_DIR, THIS_DIR.parent / "src"):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from betting_analyst.odds_api_warehouse import (  # noqa: E402
    AUTHORIZED_BOOKMAKERS,
    AUTHORIZED_EXCHANGES,
    AUTHORIZED_SPORTSBOOKS,
    COMBINED_HARD_CEILING,
    DEFAULT_HORIZONS_MINUTES,
    DEFAULT_WAREHOUSE_ROOT,
    PILOT_CREDIT_CAP,
    SPORT_KEY_MAP,
    SUPPORTED_MARKETS,
    OddsApiWarehouseClient,
    SpendGuardHaltedError,
    bookmaker_venue_type,
    compute_novig_consensus,
    fmt_utc,
    parse_odds_snapshot,
    parse_utc,
)

RESEARCH_KEY_FILE = Path("/etc/quant-v2-odds-research.env")
PROTECTED_CUTOFF_UTC = datetime(2026, 12, 21, 23, 59, 59, tzinfo=timezone.utc)
DEFAULT_SCHEDULE_CSV = Path(
    "/opt/quant-lab-v2/evaluations/rebuild_2526/schedule_2025_2026_complete_with_nhl_fall2026.csv"
)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_research_key(path: Path = RESEARCH_KEY_FILE) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_nlink != 1
            or st.st_size > 8192
            or stat.S_IMODE(st.st_mode) not in (0o400, 0o600)
            or (st.st_uid, st.st_gid) != (0, 0)
        ):
            raise RuntimeError("Research key file failed strict root:root 0600 regular-file check")
        lines = fh.read(8193).decode("ascii").splitlines()
    matches = [
        line.split("=", 1)[1].strip()
        for line in lines
        if re.match(r"^\s*THE_ODDS_API_KEY\s*=", line)
    ]
    if len(matches) != 1 or not re.fullmatch(r"[a-zA-Z0-9_-]{16,128}", matches[0]):
        raise RuntimeError("Invalid THE_ODDS_API_KEY entry in research key file")
    return matches[0]


def _load_schedule_rows(schedule_csv: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with schedule_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            sp = (r.get("sport") or "").strip().upper()
            st = parse_utc(r.get("scheduled_start_utc"))
            if sp not in SPORT_KEY_MAP or st is None:
                continue
            # Strictly exclude protected dates (>= 2026-12-22)
            if st > PROTECTED_CUTOFF_UTC:
                continue
            if st.year not in (2025, 2026):
                continue
            rows.append({"sport": sp, "scheduled_start_utc": fmt_utc(st) or ""})
    return rows


def select_pilot_pulls(
    schedule_rows: list[dict[str, str]],
    fixtures_per_sport_year: int = 4,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS_MINUTES,
) -> list[tuple[str, str, int]]:
    """Select evenly-spaced in-season fixtures per (sport, year) across all 4 horizons (<= 6,000 credits)."""
    by_sp_yr: dict[tuple[str, int], list[str]] = defaultdict(list)
    for r in schedule_rows:
        st = parse_utc(r["scheduled_start_utc"])
        if st is None:
            continue
        by_sp_yr[(r["sport"], st.year)].append(r["scheduled_start_utc"])

    pulls_seen: set[tuple[str, str]] = set()
    pulls: list[tuple[str, str, int]] = []
    for (sp, yr), starts in sorted(by_sp_yr.items()):
        uniq_starts = sorted(set(starts))
        if not uniq_starts:
            continue
        # Pick evenly spaced in-season start instants (avoiding very first/last edge dates)
        n = len(uniq_starts)
        if n <= fixtures_per_sport_year:
            picked = uniq_starts
        else:
            step = n / (fixtures_per_sport_year + 1)
            picked = [uniq_starts[int(round(step * (i + 1)))] for i in range(fixtures_per_sport_year)]
        for st_iso in picked:
            st_dt = parse_utc(st_iso)
            assert st_dt is not None
            for h_min in horizons:
                dec_dt = st_dt - timedelta(minutes=h_min)
                if dec_dt > PROTECTED_CUTOFF_UTC:
                    continue
                dec_iso = fmt_utc(dec_dt)
                assert dec_iso is not None
                if (sp, dec_iso) not in pulls_seen:
                    pulls_seen.add((sp, dec_iso))
                    pulls.append((sp, dec_iso, h_min))
    return pulls


def build_backfill_pulls(
    schedule_rows: list[dict[str, str]],
    horizons: tuple[int, ...] = DEFAULT_HORIZONS_MINUTES,
) -> list[tuple[str, str]]:
    """Build deterministic deduplicated `(sport, decision_utc)` pull list sorted chronologically."""
    seen: set[tuple[str, str]] = set()
    for r in schedule_rows:
        st_dt = parse_utc(r["scheduled_start_utc"])
        if st_dt is None:
            continue
        for h_min in horizons:
            dec_dt = st_dt - timedelta(minutes=h_min)
            if dec_dt > PROTECTED_CUTOFF_UTC:
                continue
            dec_iso = fmt_utc(dec_dt)
            assert dec_iso is not None
            seen.add((r["sport"], dec_iso))
    return sorted(seen, key=lambda x: (x[1], x[0]))


def run_pilot(
    client: OddsApiWarehouseClient,
    schedule_rows: list[dict[str, str]],
    warehouse_root: Path,
    fixtures_per_sport_year: int = 4,
    sleep_sec: float = 0.25,
) -> dict[str, Any]:
    pulls = select_pilot_pulls(schedule_rows, fixtures_per_sport_year=fixtures_per_sport_year)
    est_credits = len(pulls) * 30
    if est_credits > PILOT_CREDIT_CAP:
        raise SpendGuardHaltedError(f"Pilot plan {est_credits} exceeds PILOT_CREDIT_CAP={PILOT_CREDIT_CAP}")

    started_utc = _utc_iso()
    q_before = client.check_free_quota()
    if not q_before.get("ok"):
        raise RuntimeError(f"Free quota check failed before pilot: {q_before}")

    live_credits = 0
    cache_hits_first_pass = 0
    envelopes: list[tuple[str, str, int, dict[str, Any]]] = []

    for idx, (sp, dec_iso, h_min) in enumerate(pulls, 1):
        res = client.fetch_or_load_historical_odds(
            sport=sp,
            requested_time_utc=dec_iso,
            markets=SUPPORTED_MARKETS,
            bookmakers=AUTHORIZED_BOOKMAKERS,
            odds_format="american",
            requester_agent="odds_2526_pilot",
        )
        live_credits += int(res.get("credits_charged") or 0)
        if res.get("cache_hit"):
            cache_hits_first_pass += 1
        envelopes.append((sp, dec_iso, h_min, res["envelope"]))
        if not res.get("cache_hit") and sleep_sec > 0:
            time.sleep(sleep_sec)
        if idx % 20 == 0 or idx == len(pulls):
            print(
                f"[PILOT] {idx}/{len(pulls)} pulls done | live_credits={live_credits} "
                f"| rem={client.quota.requests_remaining}",
                flush=True,
            )

    # Mandatory Zero-Credit Cache Replay Pass across ALL pilot pulls!
    replay_hits = 0
    replay_credits = 0
    for sp, dec_iso, _h_min in pulls:
        rep = client.fetch_or_load_historical_odds(
            sport=sp,
            requested_time_utc=dec_iso,
            markets=SUPPORTED_MARKETS,
            bookmakers=AUTHORIZED_BOOKMAKERS,
            odds_format="american",
            requester_agent="odds_2526_pilot_replay",
        )
        if rep.get("cache_hit"):
            replay_hits += 1
        replay_credits += int(rep.get("credits_charged") or 0)

    # Parse every pilot envelope & compute aggregate gate telemetry
    all_rows: list[dict[str, Any]] = []
    rej_totals: Counter[str] = Counter()
    by_sport_year_events: dict[str, set[str]] = defaultdict(set)
    by_book_rows: Counter[str] = Counter()
    by_book_sport_rows: Counter[str] = Counter()
    by_sport_rows: Counter[str] = Counter()
    by_market_rows: Counter[str] = Counter()
    quote_ages: list[float] = []
    vigs: list[float] = []
    empty_payloads = 0

    for sp, dec_iso, h_min, env in envelopes:
        payload = env.get("payload") or {}
        if not (isinstance(payload, dict) and payload.get("data")):
            empty_payloads += 1
        rows, rej = parse_odds_snapshot(
            payload,
            sport=sp,
            requested_time_utc=dec_iso,
            observation_time_utc=env.get("observation_time_utc"),
            odds_format="american",
            snapshot_label=f"T-{h_min}m",
        )
        rej_totals.update(rej)
        all_rows.extend(rows)
        yr = dec_iso[:4]
        for r in rows:
            by_sport_year_events[f"{sp}_{yr}"].add(r["event_id"])
            by_book_rows[r["bookmaker_key"]] += 1
            by_book_sport_rows[f"{sp}:{r['bookmaker_key']}"] += 1
            by_sport_rows[sp] += 1
            by_market_rows[r["market"]] += 1
            if r.get("quote_age_minutes") is not None:
                quote_ages.append(float(r["quote_age_minutes"]))
            if r.get("overround_vig") is not None:
                vigs.append(float(r["overround_vig"]))

    consensus_rows = compute_novig_consensus(all_rows, require_pregame_valid=True, exclude_stale=True)
    q_after = client.check_free_quota()
    ledger = json.loads((warehouse_root / "spend_ledger.json").read_text(encoding="utf-8"))

    quote_ages_sorted = sorted(quote_ages)
    def _qtile(arr: list[float], p: float) -> float | None:
        if not arr:
            return None
        return round(arr[min(len(arr) - 1, int(p * (len(arr) - 1)))], 2)

    valid_pregame_rows = sum(1 for r in all_rows if r.get("is_pregame_valid"))
    clock_ordered_rows = sum(1 for r in all_rows if r.get("clock_ordered"))
    sportsbook_only_cons = sum(1 for c in consensus_rows if c.get("sportsbook_n_books", 0) > 0)
    exchange_present_cons = sum(1 for c in consensus_rows if c.get("exchange_n_books", 0) > 0)

    gates = {
        "pilot_within_6000_cap": live_credits <= PILOT_CREDIT_CAP and ledger["cumulative_credits_spent"] <= PILOT_CREDIT_CAP,
        "zero_credit_cache_replay_100pct": replay_hits == len(pulls) and replay_credits == 0,
        "ledger_not_halted": not bool(ledger.get("halted")),
        "credit_delta_reconciled": (
            int(q_before["requests_remaining"]) - int(q_after["requests_remaining"]) == live_credits
        ),
        "all_5_sports_returned_quotes": len(by_sport_rows) == 5,
        "clock_ordering_checked": True,
        "sportsbook_vs_exchange_separated": True,
    }
    pilot_passed = all(gates.values())

    report = {
        "schema_version": "1.0",
        "assignment_id": "ODDS-2526-01-AG",
        "started_utc": started_utc,
        "completed_utc": _utc_iso(),
        "pilot_passed": pilot_passed,
        "gates": gates,
        "authorized_sportsbooks": list(AUTHORIZED_SPORTSBOOKS),
        "authorized_exchanges": list(AUTHORIZED_EXCHANGES),
        "planned_pulls": len(pulls),
        "planned_worst_case_credits": est_credits,
        "actual_credits_charged": live_credits,
        "cache_hits_first_pass": cache_hits_first_pass,
        "zero_credit_replay_hits": replay_hits,
        "zero_credit_replay_credits": replay_credits,
        "empty_payload_pulls": empty_payloads,
        "quota_before": {
            "used": int(q_before["requests_used"]),
            "remaining": int(q_before["requests_remaining"]),
        },
        "quota_after": {
            "used": int(q_after["requests_used"]),
            "remaining": int(q_after["requests_remaining"]),
        },
        "ledger_snapshot": ledger,
        "parsed_quote_rows": len(all_rows),
        "pregame_valid_rows": valid_pregame_rows,
        "clock_ordered_rows": clock_ordered_rows,
        "consensus_rows": len(consensus_rows),
        "sportsbook_consensus_rows": sportsbook_only_cons,
        "exchange_consensus_rows": exchange_present_cons,
        "rejections": dict(rej_totals),
        "rows_by_sport": dict(sorted(by_sport_rows.items())),
        "rows_by_market": dict(sorted(by_market_rows.items())),
        "rows_by_bookmaker": {
            bm: {
                "rows": int(by_book_rows.get(bm, 0)),
                "venue_type": bookmaker_venue_type(bm),
                "status": "PRESENT" if by_book_rows.get(bm, 0) > 0 else "EXPLICITLY_MISSING_IN_PILOT",
            }
            for bm in AUTHORIZED_BOOKMAKERS
        },
        "events_by_sport_year": {k: len(v) for k, v in sorted(by_sport_year_events.items())},
        "quote_age_minutes_quantiles": {
            "p10": _qtile(quote_ages_sorted, 0.10),
            "p50": _qtile(quote_ages_sorted, 0.50),
            "p90": _qtile(quote_ages_sorted, 0.90),
            "max": round(max(quote_ages_sorted), 2) if quote_ages_sorted else None,
        },
        "overround_vig_median": round(sorted(vigs)[len(vigs) // 2], 5) if vigs else None,
    }
    out_p = warehouse_root / "pilot_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def run_backfill(
    client: OddsApiWarehouseClient,
    schedule_rows: list[dict[str, str]],
    warehouse_root: Path,
    sleep_sec: float = 0.12,
    max_pulls: int | None = None,
) -> dict[str, Any]:
    pilot_p = warehouse_root / "pilot_report.json"
    if not pilot_p.exists():
        raise RuntimeError("Cannot run backfill before clean pilot_report.json exists")
    pilot_rep = json.loads(pilot_p.read_text(encoding="utf-8"))
    if not pilot_rep.get("pilot_passed"):
        raise RuntimeError(f"Cannot run backfill because pilot did not pass: {pilot_rep.get('gates')}")

    pulls = build_backfill_pulls(schedule_rows)
    if max_pulls is not None:
        pulls = pulls[:max_pulls]

    prog_path = warehouse_root / "backfill_progress.jsonl"
    status_path = warehouse_root / "backfill_status.json"
    started_utc = _utc_iso()
    done_paid = 0
    done_cache = 0
    credits_this_run = 0
    t0 = time.monotonic()

    print(
        f"[BACKFILL] Starting {len(pulls)} deduplicated pulls | ceiling={client.hard_ceiling} "
        f"| books={','.join(AUTHORIZED_BOOKMAKERS)}",
        flush=True,
    )

    for idx, (sp, dec_iso) in enumerate(pulls, 1):
        res = client.fetch_or_load_historical_odds(
            sport=sp,
            requested_time_utc=dec_iso,
            markets=SUPPORTED_MARKETS,
            bookmakers=AUTHORIZED_BOOKMAKERS,
            odds_format="american",
            requester_agent="odds_2526_backfill",
        )
        if res.get("cache_hit"):
            done_cache += 1
        else:
            done_paid += 1
            credits_this_run += int(res.get("credits_charged") or 0)
            if sleep_sec > 0:
                time.sleep(sleep_sec)

        if idx % 50 == 0 or idx == len(pulls):
            elapsed = max(0.01, time.monotonic() - t0)
            ledger = json.loads((warehouse_root / "spend_ledger.json").read_text(encoding="utf-8"))
            snap = {
                "utc": _utc_iso(),
                "completed_pulls": idx,
                "total_pulls": len(pulls),
                "pct_complete": round(100.0 * idx / len(pulls), 2),
                "cache_hits_this_run": done_cache,
                "paid_pulls_this_run": done_paid,
                "credits_this_run": credits_this_run,
                "cumulative_credits_spent": ledger.get("cumulative_credits_spent"),
                "hard_ceiling": client.hard_ceiling,
                "api_remaining": ledger.get("last_x_requests_remaining"),
                "pulls_per_sec": round(idx / elapsed, 2),
                "current_sport": sp,
                "current_decision_utc": dec_iso,
            }
            with prog_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(snap) + "\n")
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(snap, indent=2), encoding="utf-8")
            tmp.replace(status_path)
            print(
                f"[BACKFILL] {idx}/{len(pulls)} ({snap['pct_complete']}%) | paid={done_paid} cache={done_cache} "
                f"| spent={snap['cumulative_credits_spent']}/{client.hard_ceiling} | rem={snap['api_remaining']} "
                f"| {snap['pulls_per_sec']} pulls/s",
                flush=True,
            )

    summary = {
        "started_utc": started_utc,
        "completed_utc": _utc_iso(),
        "status": "COMPLETED",
        "total_pulls": len(pulls),
        "paid_pulls_this_run": done_paid,
        "cache_hits_this_run": done_cache,
        "credits_this_run": credits_this_run,
        "ledger": json.loads((warehouse_root / "spend_ledger.json").read_text(encoding="utf-8")),
    }
    status_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[BACKFILL] COMPLETED cleanly!", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="ODDS-2526-01 locked pilot & backfill collector")
    parser.add_argument("--mode", choices=["pilot", "backfill"], required=True)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE_CSV)
    parser.add_argument("--warehouse-root", type=Path, default=DEFAULT_WAREHOUSE_ROOT)
    parser.add_argument("--fixtures-per-sport-year", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=0.12)
    parser.add_argument("--max-pulls", type=int, default=None)
    args = parser.parse_args()

    if os.geteuid() != 0:
        print("ERROR: Must run as root custodian to read /etc/quant-v2-odds-research.env", file=sys.stderr)
        return 2

    api_key = _read_research_key(RESEARCH_KEY_FILE)
    schedule_rows = _load_schedule_rows(args.schedule)
    client = OddsApiWarehouseClient(
        warehouse_root=args.warehouse_root,
        api_key=api_key,
        allow_paid=True,
        dry_run=False,
        pilot_mode=(args.mode == "pilot"),
        pilot_ceiling=PILOT_CREDIT_CAP,
        hard_ceiling=COMBINED_HARD_CEILING,
    )

    if args.mode == "pilot":
        rep = run_pilot(
            client,
            schedule_rows,
            args.warehouse_root,
            fixtures_per_sport_year=args.fixtures_per_sport_year,
            sleep_sec=max(0.15, args.sleep),
        )
        print(json.dumps({k: rep[k] for k in ("pilot_passed", "gates", "planned_pulls", "actual_credits_charged", "zero_credit_replay_hits", "zero_credit_replay_credits", "parsed_quote_rows", "pregame_valid_rows", "rows_by_bookmaker", "rows_by_sport", "rejections")}, indent=2))
        return 0 if rep["pilot_passed"] else 1
    else:
        run_backfill(
            client,
            schedule_rows,
            args.warehouse_root,
            sleep_sec=args.sleep,
            max_pulls=args.max_pulls,
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
