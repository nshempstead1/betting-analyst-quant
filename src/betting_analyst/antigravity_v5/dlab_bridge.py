"""Project evaluator prices into a private, price-only research file.

The original V5 reader always uses 2025. A separate, explicitly dated 2026
projection needs its own ordinary historical source and cannot feed that reader.

Provider update times alone support descriptive comparisons. Even independent
observations cannot certify model timing or executable fills. No source
forecasts, game results, model fields or parquet metadata are exported.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import pandas as pd

from betting_analyst.replay_2025.timing_contract import (
    HORIZON_LEAD_MINUTES, classify_quote_timing, compute_decision_timestamp,
    iso_utc, parse_utc,
)

DEFAULT_SOURCE = Path("/opt/quant-lab-v2/evaluations/replay_2025_v3/prices_2025.parquet")
SPORTS = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")
ET = ZoneInfo("America/New_York")
_ALIASES = {
    regime.replace("CONSENSUS_DLAB_", prefix): regime
    for regime in HORIZON_LEAD_MINUTES if regime.startswith("CONSENSUS_DLAB_")
    for prefix in ("CONSENSUS_DLAB_", "DISCOVERY_LAB_")
}
DLAB_WINDOWS = tuple(sorted(set(_ALIASES.values())))
_KEY = ("sport", "game_id", "game_date", "price_regime",
        "scheduled_start_utc", "quote_timestamp_utc")
_EXTRA = ("observation_timestamp_utc", "decision_timestamp_utc", "quote_timing_status",
          "revision_tag", "quote_source", "price_timing_version", "source_created_utc")
_MARKETS = (("ml_home", "ml_away"),
            ("spread_home", "spread_home_odds", "spread_away_odds"),
            ("total_line", "over_odds", "under_odds"))
_PRICES = tuple(field for fields in _MARKETS for field in fields)
_INPUT = _KEY + _EXTRA + _PRICES
COLUMNS = _INPUT + ("p_home_novig", "minutes_before_start", "quote_age_minutes")


def _canonical(label):
    return _ALIASES.get(str(label).strip().upper())


def is_dlab(label) -> bool:
    """Accept only the explicitly supported provider horizons and old aliases."""
    return _canonical(label) is not None


def _markets(row):
    # Use the same sport-specific line bounds and two-way checks as V5.
    # This is one snapshot only. Never borrow fields from another book/time.
    from .historical_odds_2020_2025 import _extract_past_close_book

    fields = ("ml_home", "ml_away", "spread", "spread_home", "spread_away",
              "total", "over", "under")
    sub = {key: row.get(field) for key, field in zip(fields, _PRICES)}
    for line in ("spread", "total"):
        try:
            if not (float(sub[line]) * 2).is_integer():
                sub[line] = None
        except (ValueError, TypeError, OverflowError):
            sub[line] = None
    quote = _extract_past_close_book([{"book": "Consensus", "snapshot": sub}],
                                     "snapshot", sport=row["sport"])
    return {**{k: quote[k] for k in _PRICES}, "p_home_novig": quote["p_ml_home_novig"]}


def _validated(row, cutoff=None):
    """Return a normalized row and an exclusion code. Trust no stored timing verdict."""
    regime = row["price_regime"]
    start = parse_utc(row["scheduled_start_utc"])
    quote = parse_utc(row["quote_timestamp_utc"])
    if start is None or quote is None:
        return None, "MISSING_OR_INVALID_TIME"
    day = start.astimezone(ET).date()
    if day.year != (2025 if cutoff is None else 2026) or str(row["game_date"]) != day.isoformat():
        return None, "INVALID_GAME_DATE"
    origin = str(row.get("quote_source") or "").lower()
    release = str(row.get("revision_tag") or "").lower()
    if any(term in origin + " " + release for term in ("trial", "scrambled", "holdout")):
        return None, "FORBIDDEN_SOURCE"
    if cutoff is not None:
        if start >= cutoff:
            return None, "OUTSIDE_EXTRACTION"
        if not (origin.startswith(("dlab_", "discoverylab_", "discovery_lab_")) and release.strip()):
            return None, "MISSING_DISCOVERY_RELEASE"
    observed = parse_utc(row.get("observation_timestamp_utc"))
    if observed is None and row.get("observation_timestamp_utc") is not None:
        return None, "INVALID_OBSERVATION_REJECTED"
    created = parse_utc(row.get("source_created_utc"))
    if row.get("source_created_utc") is not None and (created is None or created > quote):
        return None, "INVALID_SOURCE_CREATION"
    status = classify_quote_timing(
        price_regime=regime, scheduled_start_utc=start, quote_timestamp_utc=quote,
        observation_timestamp_utc=observed,
        decision_timestamp_override_utc=row.get("decision_timestamp_utc"),
    )
    if status not in ("QUOTE_TIMING_OK", "UNVERIFIED_QUOTE_TIMING"):
        return None, status
    if row.get("quote_timing_status") not in (None, status):
        return None, "CONFLICTING_TIMING_STATUS"
    decision = compute_decision_timestamp(
        price_regime=regime, scheduled_start_utc=start, quote_timestamp_utc=quote,
    )
    prices = _markets(row)
    if all(prices[k] is None for k in ("ml_home", "spread_home", "total_line")):
        return None, "NO_VALID_MARKET"
    return {
        **{k: row.get(k) for k in _KEY + _EXTRA}, **prices, "game_date": day.isoformat(),
        "scheduled_start_utc": iso_utc(start), "quote_timestamp_utc": iso_utc(quote),
        "observation_timestamp_utc": iso_utc(observed), "source_created_utc": iso_utc(created),
        "decision_timestamp_utc": iso_utc(decision), "quote_timing_status": status,
        "minutes_before_start": (start - quote).total_seconds() / 60,
        "quote_age_minutes": (decision - quote).total_seconds() / 60,
    }, None


def read_dlab_prices(path, sport, *, as_of_2026=None) -> tuple[pd.DataFrame, dict]:
    """Return only normalized consensus prices and aggregate diagnostics.

    Missing inputs never fall back to another path or to open/close prices.
    Timing failure excludes a snapshot. A disputed key excludes all its copies.
    """
    sport = str(sport).strip().upper()
    excluded = Counter()
    info = dict(sport=sport, status="BLOCKED", blocker=None, rows=0, provider_only_rows=0,
                by_regime={}, excluded={}, duplicates=0, candidate_rows=0)

    def fail(reason):
        info.update(blocker=reason, excluded=dict(excluded))
        return pd.DataFrame(columns=COLUMNS), info

    if sport not in SPORTS:
        return fail("INVALID_SPORT")
    cutoff = parse_utc(as_of_2026)
    if as_of_2026 is not None and (
        cutoff is None or cutoff.year != 2026 or cutoff > datetime.now(timezone.utc)
        or Path(path) == DEFAULT_SOURCE
    ):
        return fail("INVALID_2026_EXTRACTION")
    info.update(calendar_year=2026 if cutoff is not None else 2025, as_of_utc=iso_utc(cutoff))
    try:
        from pyarrow import parquet as pq
    except ImportError:
        return fail("PARQUET_ENGINE_UNAVAILABLE")
    try:
        restricted = ("holdout", "sportsdataio_trial", "blind_predictions", "private_predictions",
                      "paper_tracking", "eval_submissions", "protected_forecasts")
        if any(token in str(candidate).lower() for candidate in (path, Path(path).resolve())
               for token in restricted):
            return fail("FORBIDDEN_SOURCE")
        with Path(path).open("rb") as source:
            parquet = pq.ParquetFile(source)
            names = parquet.schema_arrow.names
            fields = [k for k in _INPUT if k in names]
            missing = sorted(set(_KEY) - set(fields))
            if (missing or len(set(names)) != len(names)
                    or not any(set(group) <= set(fields) for group in _MARKETS)):
                info["missing_columns"] = missing
                return fail("SCHEMA_MISMATCH")
            # No index recovery from custom pandas metadata or extra parquet columns.
            table = parquet.read(columns=fields, use_pandas_metadata=False)
            if any(getattr(field.type, "num_fields", 0) for field in table.schema):
                return fail("SCHEMA_MISMATCH")
            rows = table.to_pylist()
    except FileNotFoundError:
        return fail("MISSING_SOURCE")
    except PermissionError:
        return fail("PERMISSION_DENIED")
    except (ValueError, TypeError, OSError, OverflowError):
        return fail("READ_ERROR")

    snapshots = {}
    starts = {}
    conflicts = set()
    for row in rows:
        if row["sport"] != sport:
            continue
        regime = _canonical(row["price_regime"])
        if not regime:
            if str(row["price_regime"]).upper().startswith(("DISCOVERY_LAB_", "CONSENSUS_DLAB_")):
                excluded["UNKNOWN_HORIZON_REJECTED"] += 1
            continue
        info["candidate_rows"] += 1
        for field, value in row.items():
            if isinstance(value, float) and math.isnan(value):
                row[field] = None
        gid = re.sub(r"\.0$", "", str(row["game_id"]).strip())
        if gid.lower() in ("none", "nan", "null") or not re.fullmatch(r"[\w.:-]{1,128}", gid):
            excluded["INVALID_GAME_ID"] += 1
            continue
        row.update(game_id=gid, price_regime=regime)
        start = parse_utc(row["scheduled_start_utc"])
        if start is not None and starts.setdefault(gid, start) != start:
            conflicts.add(gid)
        snapshots.setdefault((gid, regime), []).append(row)
    accepted = []
    for (gid, _), group in snapshots.items():
        if gid in conflicts or any(item != group[0] for item in group[1:]):
            excluded["CONFLICTING_QUOTES"] += len(group)
            continue
        info["duplicates"] += len(group) - 1
        clean, reason = _validated(group[0], cutoff)
        if reason:
            excluded[reason] += 1
        else:
            accepted.append(clean)
    if not accepted:
        return fail("NO_ELIGIBLE_ROWS")
    frame = pd.DataFrame(accepted, columns=COLUMNS)
    info.update(status="OK", rows=len(frame), by_regime=dict(Counter(frame.price_regime)),
                provider_only_rows=int(frame.observation_timestamp_utc.isna().sum()),
                excluded=dict(excluded))
    return frame, info


def main(argv=None) -> int:
    """Evaluator CLI. Diagnostics only unless a fresh output is specified."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--as-of-2026", help="separate 2026 source only, UTC extraction timestamp")
    parser.add_argument("--output", type=Path, help="new private Parquet destination")
    parser.add_argument("--sport", choices=SPORTS, action="append")
    args = parser.parse_args(argv)
    reports, frames = {}, []
    for sport in dict.fromkeys(args.sport or SPORTS):
        frame, reports[sport] = read_dlab_prices(args.source, sport, as_of_2026=args.as_of_2026)
        if len(frame):
            frames.append(frame)
    result = {"sports": reports, "rows": sum(map(len, frames)), "exported": False}
    if not frames or any(d["blocker"] not in (None, "NO_ELIGIBLE_ROWS") for d in reports.values()):
        result["status"] = "BLOCKED"
    else:
        result["status"] = "OK" if len(frames) == len(reports) else "PARTIAL"
        if args.output:
            try:
                # Publish only a complete 0600 file. An existing destination is immutable.
                with NamedTemporaryFile(dir=args.output.parent) as tmp:
                    pd.concat(frames, ignore_index=True).to_parquet(tmp, engine="pyarrow", index=False)
                    tmp.flush()
                    os.link(tmp.name, args.output)
                    result["exported"] = True
            except (OSError, TypeError, ValueError) as exc:
                result.update(status="BLOCKED", blocker="EXPORT_FAILED", error_type=type(exc).__name__)
    print(json.dumps(result, sort_keys=True))
    return 2 if result["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
