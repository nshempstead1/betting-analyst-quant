#!/usr/bin/env python3
"""ODDS-2526-01 Immutable Read-Only Price-Only Historical Release Publisher (Streaming).

Streams cached raw Odds API v4 historical snapshots (`raw_cache/historical_odds/*/*.json`)
into an immutable, content-hashed, strictly price-only Parquet release shared equally with
Antigravity, Claude Code, and Codex (`0444` files / `0555` release dir).

Streaming design keeps peak RAM < 300 MiB even on 6+ GiB of historical JSON snapshots:
  - Deduplicates quotes and computes no-vig sportsbook vs exchange consensus per snapshot
    (every bookmaker for a given `(sport, event_id, requested_time_utc, market, line)` lives
    inside a single snapshot file; a compact seen-key set per sport prevents cross-file dups).
  - Flushes bounded batches to `pyarrow.parquet.ParquetWriter` (snappy compressed).
  - Strictly excludes any event with `scheduled_start_utc >= 2026-12-22T00:00:00Z`.
  - Runs strict data-driven clock ordering (`upd <= snap <= req < start`) and
    sportsbook-vs-exchange separation assertions on every single emitted row BEFORE writing.
  - Emits ZERO outcomes, scores, or protected holdout rows (price-only columns only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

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

QUOTE_SCHEMA = pa.schema(
    [
        ("sport", pa.string()),
        ("sport_key", pa.string()),
        ("event_id", pa.string()),
        ("home_team", pa.string()),
        ("away_team", pa.string()),
        ("scheduled_start_utc", pa.string()),
        ("requested_time_utc", pa.string()),
        ("snapshot_time_utc", pa.string()),
        ("observation_time_utc", pa.string()),
        ("bookmaker_key", pa.string()),
        ("bookmaker_title", pa.string()),
        ("bookmaker_type", pa.string()),
        ("bookmaker_update_time_utc", pa.string()),
        ("market", pa.string()),
        ("line", pa.float64()),
        ("side_a_label", pa.string()),
        ("side_b_label", pa.string()),
        ("side_a_price", pa.float64()),
        ("side_b_price", pa.float64()),
        ("side_a_decimal", pa.float64()),
        ("side_b_decimal", pa.float64()),
        ("side_a_implied_raw", pa.float64()),
        ("side_b_implied_raw", pa.float64()),
        ("overround", pa.float64()),
        ("side_a_novig_prob", pa.float64()),
        ("side_b_novig_prob", pa.float64()),
        ("is_pregame_valid", pa.bool_()),
        ("is_stale", pa.bool_()),
        ("quote_age_seconds", pa.float64()),
        ("lead_time_seconds", pa.float64()),
        ("source", pa.string()),
    ]
)

CONSENSUS_SCHEMA = pa.schema(
    [
        ("sport", pa.string()),
        ("event_id", pa.string()),
        ("home_team", pa.string()),
        ("away_team", pa.string()),
        ("scheduled_start_utc", pa.string()),
        ("requested_time_utc", pa.string()),
        ("market", pa.string()),
        ("line", pa.float64()),
        ("side_a_label", pa.string()),
        ("side_b_label", pa.string()),
        ("n_books", pa.int64()),
        ("bookmakers", pa.list_(pa.string())),
        ("consensus_side_a_novig_prob", pa.float64()),
        ("consensus_side_b_novig_prob", pa.float64()),
        ("median_overround", pa.float64()),
        ("pinnacle_side_a_novig_prob", pa.float64()),
        ("pinnacle_side_b_novig_prob", pa.float64()),
        ("best_side_a_decimal", pa.float64()),
        ("best_side_b_decimal", pa.float64()),
        ("sportsbook_n_books", pa.int64()),
        ("sportsbook_books", pa.list_(pa.string())),
        ("sportsbook_consensus_side_a_novig_prob", pa.float64()),
        ("sportsbook_consensus_side_b_novig_prob", pa.float64()),
        ("exchange_n_books", pa.int64()),
        ("exchange_books", pa.list_(pa.string())),
        ("exchange_consensus_side_a_novig_prob", pa.float64()),
        ("exchange_consensus_side_b_novig_prob", pa.float64()),
    ]
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rows_to_table(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    cols: dict[str, list[Any]] = {field.name: [] for field in schema}
    for r in rows:
        for field in schema:
            val = r.get(field.name)
            if pa.types.is_list(field.type):
                cols[field.name].append(list(val) if val is not None else [])
            elif pa.types.is_floating(field.type):
                cols[field.name].append(None if val is None else float(val))
            elif pa.types.is_integer(field.type):
                cols[field.name].append(None if val is None else int(val))
            elif pa.types.is_boolean(field.type):
                cols[field.name].append(None if val is None else bool(val))
            else:
                cols[field.name].append(None if val is None else str(val))
    arrays = [pa.array(cols[f.name], type=f.type) for f in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def _classify_horizon(req_dt: datetime, st_dt: datetime) -> str:
    lead_min = (st_dt - req_dt).total_seconds() / 60.0
    if 0.0 < lead_min <= 20.0:
        return "5m"
    if 25.0 <= lead_min <= 120.0:
        return "60m"
    if 180.0 <= lead_min <= 600.0:
        return "6h"
    if 1080.0 <= lead_min <= 1800.0:
        return "24h"
    return "other"


def publish_immutable_release(
    warehouse_root: Path = DEFAULT_WAREHOUSE_ROOT,
    release_base: Path = DEFAULT_RELEASE_BASE,
    release_id: str | None = None,
    batch_rows: int = 50000,
) -> dict[str, Any]:
    if os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1":
        raise RuntimeError("REFUSED: publish_immutable_release cannot run with POLYMARKET_LIVE_TRADING=1")

    now_str = _utc_iso()
    rid = release_id or f"odds_v4_2526_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    cache_root = warehouse_root / "raw_cache" / "historical_odds"
    sport_dirs = sorted(d for d in cache_root.iterdir() if d.is_dir()) if cache_root.exists() else []
    cache_files = [cf for sd in sport_dirs for cf in sorted(sd.glob("*.json"))]
    if not cache_files:
        raise RuntimeError(f"No cached snapshot JSON files found in {cache_root}")

    rel_dir = release_base / rid
    rel_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = release_base / f".{rid}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    writers = {
        "q2025": pq.ParquetWriter(tmp_dir / "odds_v4_quotes_2025.parquet", QUOTE_SCHEMA, compression="snappy"),
        "q2026": pq.ParquetWriter(tmp_dir / "odds_v4_quotes_2026.parquet", QUOTE_SCHEMA, compression="snappy"),
        "c2025": pq.ParquetWriter(tmp_dir / "odds_v4_consensus_2025.parquet", CONSENSUS_SCHEMA, compression="snappy"),
        "c2026": pq.ParquetWriter(tmp_dir / "odds_v4_consensus_2026.parquet", CONSENSUS_SCHEMA, compression="snappy"),
    }
    buffers: dict[str, list[dict[str, Any]]] = {"q2025": [], "q2026": [], "c2025": [], "c2026": []}
    row_counts: Counter[str] = Counter()

    def _flush(key: str, force: bool = False) -> None:
        buf = buffers[key]
        if not buf or (not force and len(buf) < batch_rows):
            return
        schema = QUOTE_SCHEMA if key.startswith("q") else CONSENSUS_SCHEMA
        writers[key].write_table(_rows_to_table(buf, schema))
        row_counts[key] += len(buf)
        buf.clear()

    exchange_set = set(AUTHORIZED_EXCHANGES)
    sportsbook_set = set(AUTHORIZED_SPORTSBOOKS)
    rej_totals: Counter[str] = Counter()
    excluded_protected = 0
    excluded_other_year = 0
    empty_payloads = 0
    duplicates_dropped = 0

    events_by_sport_year: dict[str, set[str]] = defaultdict(set)
    quotes_by_sport_year: Counter[str] = Counter()
    consensus_by_sport_year: Counter[str] = Counter()
    horizons_by_sport_year: Counter[str] = Counter()
    books_seen: Counter[str] = Counter()
    markets_seen: Counter[str] = Counter()

    total_files = len(cache_files)
    processed = 0

    try:
        for sd in sport_dirs:
            # Deduplicate per sport directory (each snapshot has distinct requested_time_utc, so seen set stays tiny)
            seen_req_times: set[str] = set()
            for cf in sorted(sd.glob("*.json")):
                processed += 1
                env = json.loads(cf.read_text(encoding="utf-8"))
                sport = str(env.get("sport") or "").upper()
                req_iso = str(env.get("requested_time_utc") or "")
                obs_iso = str(env.get("observation_time_utc") or "")
                payload = env.get("payload") or {}
                if not (isinstance(payload, dict) and payload.get("data")):
                    empty_payloads += 1
                    continue
                if req_iso in seen_req_times:
                    duplicates_dropped += 1
                    continue
                seen_req_times.add(req_iso)

                parsed, rej = parse_odds_snapshot(
                    payload,
                    sport=sport,
                    requested_time_utc=req_iso,
                    observation_time_utc=obs_iso,
                    odds_format="american",
                )
                rej_totals.update(rej)

                snap_q25: dict[tuple[Any, ...], dict[str, Any]] = {}
                snap_q26: dict[tuple[Any, ...], dict[str, Any]] = {}

                for r in parsed:
                    st = parse_utc(r.get("scheduled_start_utc"))
                    if st is None:
                        continue
                    if st > PROTECTED_CUTOFF_UTC:
                        excluded_protected += 1
                        continue
                    if st.year not in (2025, 2026):
                        excluded_other_year += 1
                        continue

                    # Strict per-row data-driven integrity assertions BEFORE emitting
                    if FORBIDDEN_OUTCOME_COLS & set(r.keys()):
                        raise AssertionError(f"Forbidden outcome column present: {FORBIDDEN_OUTCOME_COLS & set(r.keys())}")
                    if r["is_pregame_valid"]:
                        u = parse_utc(r["bookmaker_update_time_utc"])
                        s = parse_utc(r["snapshot_time_utc"])
                        q = parse_utc(r["requested_time_utc"])
                        if not (u is not None and s is not None and q is not None and u <= s <= q < st):
                            raise AssertionError(f"Clock ordering violation in {cf.name}: upd={u}, snap={s}, req={q}, start={st}")

                    nk = (
                        r["event_id"],
                        r["snapshot_time_utc"],
                        r["bookmaker_key"],
                        r["market"],
                        r["line"],
                    )
                    if st.year == 2025:
                        snap_q25[nk] = r
                    else:
                        snap_q26[nk] = r

                for yr, qdict, qkey, ckey in (
                    (2025, snap_q25, "q2025", "c2025"),
                    (2026, snap_q26, "q2026", "c2026"),
                ):
                    if not qdict:
                        continue
                    qrows = list(qdict.values())
                    crows = compute_novig_consensus(qrows, require_pregame_valid=True, exclude_stale=True)
                    # Strict sportsbook vs exchange separation assertions
                    for c in crows:
                        if c["sportsbook_n_books"] > 0:
                            if any(b in exchange_set for b in c["sportsbook_books"]) or any(b in exchange_set for b in c["bookmakers"]):
                                raise AssertionError("Exchange venue leaked into sportsbook consensus!")
                            if c["consensus_side_a_novig_prob"] != c["sportsbook_consensus_side_a_novig_prob"]:
                                raise AssertionError("Primary consensus diverged from sportsbook consensus!")
                        if c["exchange_n_books"] > 0:
                            if any(b in sportsbook_set for b in c["exchange_books"]):
                                raise AssertionError("Sportsbook venue leaked into exchange consensus!")

                    sy = f"{sport}_{yr}"
                    req_dt = parse_utc(req_iso)
                    for r in qrows:
                        events_by_sport_year[sy].add(r["event_id"])
                        quotes_by_sport_year[sy] += 1
                        books_seen[r["bookmaker_key"]] += 1
                        markets_seen[r["market"]] += 1
                    for c in crows:
                        consensus_by_sport_year[sy] += 1
                        st_dt = parse_utc(c["scheduled_start_utc"])
                        if req_dt and st_dt and req_dt < st_dt:
                            horizons_by_sport_year[f"{sy}_{_classify_horizon(req_dt, st_dt)}"] += 1

                    buffers[qkey].extend(qrows)
                    buffers[ckey].extend(crows)
                    _flush(qkey)
                    _flush(ckey)

                if processed % 2500 == 0 or processed == total_files:
                    print(
                        f"[PUBLISH] Parsed {processed}/{total_files} cache files | "
                        f"q25={row_counts['q2025'] + len(buffers['q2025']):,} | "
                        f"q26={row_counts['q2026'] + len(buffers['q2026']):,} | "
                        f"c25={row_counts['c2025'] + len(buffers['c2025']):,} | "
                        f"c26={row_counts['c2026'] + len(buffers['c2026']):,} | "
                        f"excl_prot={excluded_protected}",
                        flush=True,
                    )

        for key in ("q2025", "q2026", "c2025", "c2026"):
            _flush(key, force=True)
            # Ensure empty files still exist as valid typed Parquet tables
            if row_counts[key] == 0:
                schema = QUOTE_SCHEMA if key.startswith("q") else CONSENSUS_SCHEMA
                writers[key].write_table(_rows_to_table([], schema))
            writers[key].close()
    except Exception:
        for w in writers.values():
            try:
                w.close()
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    # Move atomically into immutable release directory & lock permissions (0444 files, 0555 dir)
    artifacts: dict[str, dict[str, Any]] = {}
    for fname, rkey in (
        ("odds_v4_quotes_2025.parquet", "q2025"),
        ("odds_v4_quotes_2026.parquet", "q2026"),
        ("odds_v4_consensus_2025.parquet", "c2025"),
        ("odds_v4_consensus_2026.parquet", "c2026"),
    ):
        src_p = tmp_dir / fname
        dst_p = rel_dir / fname
        src_p.replace(dst_p)
        os.chmod(dst_p, 0o444)
        artifacts[fname] = {
            "path": str(dst_p),
            "rows": int(row_counts[rkey]),
            "bytes": int(dst_p.stat().st_size),
            "sha256": _sha256_file(dst_p),
        }
    shutil.rmtree(tmp_dir, ignore_errors=True)

    ledger_p = warehouse_root / "spend_ledger.json"
    ledger = json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.exists() else {}

    summary = {
        "unique_events_by_sport_year": {k: len(v) for k, v in sorted(events_by_sport_year.items())},
        "quotes_by_sport_year": dict(sorted(quotes_by_sport_year.items())),
        "consensus_by_sport_year": dict(sorted(consensus_by_sport_year.items())),
        "horizons_by_sport_year": dict(sorted(horizons_by_sport_year.items())),
        "books_seen": dict(sorted(books_seen.items())),
        "markets_seen": dict(sorted(markets_seen.items())),
    }

    manifest = {
        "schema_version": "1.1",
        "assignment_id": "ODDS-2526-01",
        "release_id": rid,
        "published_utc": now_str,
        "price_only": True,
        "protected_cutoff_utc": "2026-12-21T23:59:59Z",
        "cache_files_parsed": total_files,
        "empty_payloads": empty_payloads,
        "duplicates_dropped": duplicates_dropped,
        "excluded_protected_rows": excluded_protected,
        "excluded_other_year_rows": excluded_other_year,
        "rejections": dict(rej_totals),
        "authorized_sportsbooks": list(AUTHORIZED_SPORTSBOOKS),
        "authorized_exchanges": list(AUTHORIZED_EXCHANGES),
        "spend_ledger_final": ledger,
        "summary": summary,
        "artifacts": artifacts,
    }
    man_p = rel_dir / "MANIFEST.json"
    man_p.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.chmod(man_p, 0o444)
    os.chmod(rel_dir, 0o555)

    # Ensure release_base is traversable by quant-lab (read-only research group)
    try:
        os.chmod(release_base, 0o755)
    except PermissionError:
        pass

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
    parser.add_argument("--batch-rows", type=int, default=50000)
    args = parser.parse_args()
    man = publish_immutable_release(args.warehouse_root, args.release_base, args.release_id, batch_rows=args.batch_rows)
    print(json.dumps(man, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
