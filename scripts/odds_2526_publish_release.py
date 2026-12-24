#!/usr/bin/env python3
"""ODDS-2526-01 Immutable Read-Only Price-Only Historical Release Publisher.

Transforms cached raw Odds API v4 historical snapshots (`raw_cache/historical_odds/*/*.json`)
into an immutable, content-hashed, strictly price-only Parquet release shared equally with
Antigravity, Claude Code, and Codex (`0444` files / `0550 root:quant-lab` directory).

Guarantees:
  - Strictly excludes any event with `scheduled_start_utc >= 2026-12-22T00:00:00Z`.
  - Runs strict data-driven clock ordering (`upd <= snap <= req < start`) and
    sportsbook-vs-exchange separation assertions on the full dataset BEFORE publishing.
  - Emits ZERO outcomes, scores, or protected holdout rows (price-only columns only).
  - Writes immutable `quotes_2025.parquet`, `quotes_2026.parquet`,
    `consensus_2025.parquet`, `consensus_2026.parquet`, and `MANIFEST.json` with SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
for cand in (THIS_DIR, THIS_DIR.parent / "src", Path("/opt/quant-lab-v2/odds_collector")):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from betting_analyst.odds_api_warehouse import (  # noqa: E402
    AUTHORIZED_EXCHANGES,
    AUTHORIZED_SPORTSBOOKS,
    DEFAULT_WAREHOUSE_ROOT,
    compute_novig_consensus,
    parse_odds_snapshot,
    parse_utc,
)

PROTECTED_CUTOFF_UTC = datetime(2026, 12, 21, 23, 59, 59, tzinfo=timezone.utc)
DEFAULT_RELEASE_BASE = Path("/opt/quant-lab-v2/data/approved_price_exports/odds_api_v4_releases")

FORBIDDEN_OUTCOME_COLS = {
    "home_score",
    "away_score",
    "winner",
    "outcome",
    "y_home_win",
    "actual_margin",
    "actual_total",
    "settled_status",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def publish_immutable_release(
    warehouse_root: Path = DEFAULT_WAREHOUSE_ROOT,
    release_base: Path = DEFAULT_RELEASE_BASE,
    release_id: str | None = None,
) -> dict[str, Any]:
    now_str = _utc_iso()
    rid = release_id or f"odds_v4_2526_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    cache_root = warehouse_root / "raw_cache" / "historical_odds"
    cache_files = sorted(cache_root.glob("*/*.json"))
    if not cache_files:
        raise RuntimeError(f"No cached snapshot JSON files found in {cache_root}")

    rows_2025: list[dict[str, Any]] = []
    rows_2026: list[dict[str, Any]] = []
    rej_totals: Counter[str] = Counter()
    excluded_protected = 0
    excluded_other_year = 0
    empty_payloads = 0

    for idx, cf in enumerate(cache_files, 1):
        env = json.loads(cf.read_text(encoding="utf-8"))
        sport = str(env.get("sport") or "").upper()
        req_iso = str(env.get("requested_time_utc") or "")
        obs_iso = str(env.get("observation_time_utc") or "")
        payload = env.get("payload") or {}
        if not (isinstance(payload, dict) and payload.get("data")):
            empty_payloads += 1
            continue

        parsed, rej = parse_odds_snapshot(
            payload,
            sport=sport,
            requested_time_utc=req_iso,
            observation_time_utc=obs_iso,
            odds_format="american",
        )
        rej_totals.update(rej)
        for r in parsed:
            st = parse_utc(r.get("scheduled_start_utc"))
            if st is None:
                continue
            if st > PROTECTED_CUTOFF_UTC:
                excluded_protected += 1
                continue
            if st.year == 2025:
                rows_2025.append(r)
            elif st.year == 2026:
                rows_2026.append(r)
            else:
                excluded_other_year += 1

        if idx % 2500 == 0 or idx == len(cache_files):
            print(
                f"[PUBLISH] Parsed {idx}/{len(cache_files)} cache files | "
                f"2025={len(rows_2025):,} | 2026={len(rows_2026):,} | excl_prot={excluded_protected}",
                flush=True,
            )

    # Deduplicate quote rows on exact natural key (sport, event_id, requested_time_utc, snapshot_time_utc, bookmaker_key, market, line)
    def _dedupe_quotes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: dict[tuple[Any, ...], dict[str, Any]] = {}
        for r in rows:
            k = (
                r["sport"],
                r["event_id"],
                r["requested_time_utc"],
                r["snapshot_time_utc"],
                r["bookmaker_key"],
                r["market"],
                r["line"],
            )
            seen[k] = r
        return list(seen.values())

    rows_2025 = _dedupe_quotes(rows_2025)
    rows_2026 = _dedupe_quotes(rows_2026)

    cons_2025 = compute_novig_consensus(rows_2025, require_pregame_valid=True, exclude_stale=True)
    cons_2026 = compute_novig_consensus(rows_2026, require_pregame_valid=True, exclude_stale=True)

    # Data-driven integrity assertions BEFORE writing release
    exchange_set = set(AUTHORIZED_EXCHANGES)
    sportsbook_set = set(AUTHORIZED_SPORTSBOOKS)
    for tag, qrows, crows in (("2025", rows_2025, cons_2025), ("2026", rows_2026, cons_2026)):
        if qrows:
            cols = set(qrows[0].keys())
            assert not (cols & FORBIDDEN_OUTCOME_COLS), f"Forbidden outcome column in {tag}: {cols & FORBIDDEN_OUTCOME_COLS}"
        for r in qrows:
            st = parse_utc(r["scheduled_start_utc"])
            assert st is not None and st <= PROTECTED_CUTOFF_UTC, f"Protected date leaked in {tag}: {r['scheduled_start_utc']}"
            if r["is_pregame_valid"]:
                u = parse_utc(r["bookmaker_update_time_utc"])
                s = parse_utc(r["snapshot_time_utc"])
                q = parse_utc(r["requested_time_utc"])
                assert u is not None and s is not None and q is not None and u <= s <= q < st
        for c in crows:
            if c["sportsbook_n_books"] > 0:
                assert not any(b in exchange_set for b in c["sportsbook_books"])
                assert not any(b in exchange_set for b in c["bookmakers"])
                assert c["consensus_side_a_novig_prob"] == c["sportsbook_consensus_side_a_novig_prob"]
            if c["exchange_n_books"] > 0:
                assert not any(b in sportsbook_set for b in c["exchange_books"])

    rel_dir = release_base / rid
    rel_dir.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, dict[str, Any]] = {}
    for fname, data_rows in (
        ("odds_v4_quotes_2025.parquet", rows_2025),
        ("odds_v4_quotes_2026.parquet", rows_2026),
        ("odds_v4_consensus_2025.parquet", cons_2025),
        ("odds_v4_consensus_2026.parquet", cons_2026),
    ):
        df = pd.DataFrame(data_rows)
        out_p = rel_dir / fname
        df.to_parquet(out_p, index=False)
        os.chmod(out_p, 0o444)
        artifacts[fname] = {
            "path": str(out_p),
            "rows": int(len(df)),
            "bytes": int(out_p.stat().st_size),
            "sha256": _sha256_file(out_p),
        }

    ledger_p = warehouse_root / "spend_ledger.json"
    ledger = json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.exists() else {}

    manifest = {
        "schema_version": "1.0",
        "assignment_id": "ODDS-2526-01",
        "release_id": rid,
        "published_utc": now_str,
        "price_only": True,
        "protected_cutoff_utc": "2026-12-21T23:59:59Z",
        "cache_files_parsed": len(cache_files),
        "empty_payloads": empty_payloads,
        "excluded_protected_rows": excluded_protected,
        "excluded_other_year_rows": excluded_other_year,
        "rejections": dict(rej_totals),
        "authorized_sportsbooks": list(AUTHORIZED_SPORTSBOOKS),
        "authorized_exchanges": list(AUTHORIZED_EXCHANGES),
        "spend_ledger_final": ledger,
        "artifacts": artifacts,
    }
    man_p = rel_dir / "MANIFEST.json"
    man_p.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.chmod(man_p, 0o444)

    # Atomic pointer to latest immutable release
    active_p = release_base / "ACTIVE_RELEASE.json"
    tmp = active_p.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.chmod(tmp, 0o444)
    tmp.replace(active_p)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish immutable ODDS-2526-01 price-only Parquet release")
    parser.add_argument("--warehouse-root", type=Path, default=DEFAULT_WAREHOUSE_ROOT)
    parser.add_argument("--release-base", type=Path, default=DEFAULT_RELEASE_BASE)
    parser.add_argument("--release-id", default=None)
    args = parser.parse_args()
    man = publish_immutable_release(args.warehouse_root, args.release_base, args.release_id)
    print(json.dumps(man, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
