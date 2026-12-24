"""The Odds API v4 Shared Historical & Current Bookmaker Warehouse.

Raw REST API v4 integration (NOT website widget) for NFL, NBA, NHL, NCAAB, and NCAAF.

Capabilities:
  1. Featured markets (`h2h`, `spreads`, `totals`) across named bookmakers (up to 10 books
     per billable region) or region groups (`us`, `us_ex`, `eu`).
  2. Strict timestamp preservation on every parsed record:
       - `requested_time_utc`: requested historical instant (or current poll UTC)
       - `snapshot_time_utc`: API response `timestamp` (archive snapshot instant)
       - `bookmaker_update_time_utc`: bookmaker/market `last_update`
       - `observation_time_utc`: UTC instant our warehouse observed the payload
       - `scheduled_start_utc`: event `commence_time`
       - `horizon_minutes`, `quote_age_minutes`, `is_pregame_valid`, `is_stale_quote`
  3. Exact bookmaker payouts (American + Decimal), exact lines (`spread`/`total`),
     2-way vig bounds (`0.0 <= vig <= 0.25`), no-vig probabilities, and multi-book
     no-vig consensus (separating fixed pregame horizons from true openers & closers).
  4. Line movement summaries across ordered snapshots per `(event_id, market, bookmaker)`.
  5. Cross-agent request deduplication via deterministic content-addressed cache keys
     so Antigravity, Claude, and Codex NEVER pay twice for the same sport snapshot.
  6. Hard safety guardrails:
       - `allow_paid=False` by default — refuses paid historical/current odds requests
         unless explicitly unlocked by the owner.
       - Tracks `x-requests-remaining`, `x-requests-used`, `x-requests-last` headers.
       - Reads `THE_ODDS_API_KEY` from environment only; NEVER prints, logs, or saves keys.
"""

from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import math
import os
import re
import statistics
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_API_HOST = "api.the-odds-api.com"
DEFAULT_API_BASE = "https://api.the-odds-api.com"
DEFAULT_WAREHOUSE_ROOT = Path("/opt/quant-lab-v2/data/odds_api_warehouse")

# ODDS-2526-01 exact authorized named bookmakers (7 books = 1 billable region = 30 credits/pull)
AUTHORIZED_SPORTSBOOKS: tuple[str, ...] = (
    "draftkings",
    "fanduel",
    "pinnacle",
    "betmgm",
    "williamhill_us",
)
AUTHORIZED_EXCHANGES: tuple[str, ...] = (
    "kalshi",
    "polymarket_us",
)
AUTHORIZED_BOOKMAKERS: tuple[str, ...] = AUTHORIZED_SPORTSBOOKS + AUTHORIZED_EXCHANGES
EXCHANGE_BOOKMAKER_SET: frozenset[str] = frozenset(AUTHORIZED_EXCHANGES)

# ODDS-2526-01 hard credit ceilings
PILOT_CREDIT_CAP: int = 6_000
COMBINED_HARD_CEILING: int = 900_000


class SpendGuardHaltedError(RuntimeError):
    """Raised immediately when credit reservation, drift, header, or ceiling guard triggers."""


SPORT_KEY_MAP: dict[str, str] = {
    "NFL": "americanfootball_nfl",
    "NBA": "basketball_nba",
    "NHL": "icehockey_nhl",
    "NCAAB": "basketball_ncaab",
    "NCAAF": "americanfootball_ncaaf",
}
REV_SPORT_KEY_MAP: dict[str, str] = {v: k for k, v in SPORT_KEY_MAP.items()}

SUPPORTED_MARKETS: tuple[str, ...] = ("h2h", "spreads", "totals")
DEFAULT_HORIZONS_MINUTES: tuple[int, ...] = (1440, 360, 60, 5)
DEFAULT_MAX_QUOTE_AGE_MINUTES: float = 360.0

# Guardrails matching DEC-027 forensics to reject corrupted/3-way mislabeled lines
MIN_TWO_WAY_VIG: float = 0.0
MAX_TWO_WAY_VIG: float = 0.25
SPORT_LINE_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "NFL": {"spreads": (-35.0, 35.0), "totals": (25.0, 80.0)},
    "NBA": {"spreads": (-35.0, 35.0), "totals": (170.0, 290.0)},
    "NHL": {"spreads": (-5.5, 5.5), "totals": (3.5, 10.5)},
    "NCAAB": {"spreads": (-50.0, 50.0), "totals": (95.0, 210.0)},
    "NCAAF": {"spreads": (-65.0, 65.0), "totals": (28.0, 95.0)},
}


def bookmaker_venue_type(bookmaker_key: str) -> str:
    """Classify named venue as `EXCHANGE` vs `SPORTSBOOK` (never mix in consensus)."""
    return "EXCHANGE" if (bookmaker_key or "").strip().lower() in EXCHANGE_BOOKMAKER_SET else "SPORTSBOOK"


def moneypuck_to_nhl_game_id(season: int | str, mp_game_id: int | str) -> str:
    """Deterministic 1:1 crosswalk from MoneyPuck `(season, 5-digit game_id)` to official 10-digit NHL game ID."""
    s = int(str(season).strip())
    g = int(str(mp_game_id).strip())
    if g >= 1_000_000_000:
        return str(g)
    if g < 10_000 or g > 99_999:
        raise ValueError(f"Unexpected MoneyPuck game_id: {mp_game_id!r}")
    return f"{s}0{g:05d}"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_utc(value: Any) -> datetime | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def fmt_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_sport_key(sport: str) -> tuple[str, str]:
    raw = (sport or "").strip()
    up = raw.upper()
    if up in SPORT_KEY_MAP:
        return up, SPORT_KEY_MAP[up]
    low = raw.lower()
    if low in REV_SPORT_KEY_MAP:
        return REV_SPORT_KEY_MAP[low], low
    raise ValueError(f"Unsupported sport: {sport!r}")


def american_to_decimal(american: float) -> float:
    a = float(american)
    if a == 0.0 or (-100.0 < a < 100.0):
        raise ValueError(f"Invalid American odds: {american}")
    return (1.0 + a / 100.0) if a > 0 else (1.0 + 100.0 / abs(a))


def decimal_to_american(dec: float) -> float:
    d = float(dec)
    if d <= 1.0:
        raise ValueError(f"Invalid decimal odds: {dec}")
    return round((d - 1.0) * 100.0, 2) if d >= 2.0 else round(-100.0 / (d - 1.0), 2)


def normalize_price(price: float, *, odds_format: str = "american") -> tuple[float, float]:
    """Return `(american_odds, decimal_odds)` from either American or decimal input."""
    fmt = (odds_format or "american").strip().lower()
    val = float(price)
    if fmt == "decimal":
        dec = val
        amer = decimal_to_american(dec)
    elif fmt == "american":
        amer = val
        dec = american_to_decimal(amer)
    else:
        raise ValueError(f"Unsupported odds_format: {odds_format!r}")
    return amer, round(dec, 6)


def two_way_novig(dec_a: float, dec_b: float) -> tuple[float, float, float]:
    """Compute `(p_a_novig, p_b_novig, overround_vig)` for a 2-way market.

    Enforces `MIN_TWO_WAY_VIG <= vig <= MAX_TWO_WAY_VIG` to reject corrupted quotes or
    mislabeled 3-way markets masquerading as 2-way moneylines.
    """
    if dec_a <= 1.0 or dec_b <= 1.0:
        raise ValueError("Decimal odds must exceed 1.0")
    imp_a = 1.0 / dec_a
    imp_b = 1.0 / dec_b
    overround = imp_a + imp_b
    vig = overround - 1.0
    if vig < MIN_TWO_WAY_VIG - 1e-6 or vig > MAX_TWO_WAY_VIG + 1e-6:
        raise ValueError(f"2-way vig out of bounds [{MIN_TWO_WAY_VIG}, {MAX_TWO_WAY_VIG}]: {vig:.5f}")
    return imp_a / overround, imp_b / overround, vig


def billable_regions_count(*, regions: Sequence[str] | None = None, bookmakers: Sequence[str] | None = None) -> int:
    """Official API v4 billing rule: <=10 named bookmakers = 1 region; 11..20 = 2; else len(regions)."""
    if bookmakers:
        uniq = {b.strip().lower() for b in bookmakers if b and b.strip()}
        if not uniq:
            raise ValueError("bookmakers list is empty")
        return (len(uniq) + 9) // 10
    reg = {r.strip().lower() for r in (regions or ("us",)) if r and r.strip()}
    if not reg:
        raise ValueError("regions list is empty")
    return len(reg)


def estimate_request_credits(
    *,
    endpoint_kind: str,
    markets: Sequence[str] = SUPPORTED_MARKETS,
    regions: Sequence[str] | None = None,
    bookmakers: Sequence[str] | None = None,
) -> int:
    """Compute exact API v4 credit cost for a single call."""
    kind = endpoint_kind.strip().lower()
    if kind == "sports":
        return 0
    if kind in {"historical_events", "historical_event_markets"}:
        return 1
    m_cnt = len({m.strip().lower() for m in markets if m and m.strip()})
    r_cnt = billable_regions_count(regions=regions, bookmakers=bookmakers)
    if kind == "historical_odds":
        return 10 * m_cnt * r_cnt
    if kind == "current_odds":
        return m_cnt * r_cnt
    raise ValueError(f"Unknown endpoint_kind: {endpoint_kind!r}")


def canonical_request_key(
    *,
    endpoint_kind: str,
    sport_key: str,
    requested_time_utc: str | None,
    markets: Sequence[str] = SUPPORTED_MARKETS,
    regions: Sequence[str] | None = None,
    bookmakers: Sequence[str] | None = None,
    odds_format: str = "american",
) -> str:
    """Deterministic cross-agent cache key deduplicating identical pulls across all researchers."""
    payload = {
        "endpoint_kind": endpoint_kind.strip().lower(),
        "sport_key": sport_key.strip().lower(),
        "requested_time_utc": fmt_utc(parse_utc(requested_time_utc)) if requested_time_utc else "LIVE",
        "markets": sorted({m.strip().lower() for m in markets if m and m.strip()}),
        "bookmakers": sorted({b.strip().lower() for b in bookmakers if b and b.strip()}) if bookmakers else [],
        "regions": [] if bookmakers else sorted({r.strip().lower() for r in (regions or ("us",)) if r and r.strip()}),
        "odds_format": odds_format.strip().lower(),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _validate_line_bounds(sport_code: str, market_key: str, line: float | None) -> bool:
    if market_key == "h2h":
        return True
    if line is None or not math.isfinite(line):
        return False
    bounds = SPORT_LINE_BOUNDS.get(sport_code, {}).get(market_key)
    if not bounds:
        return True
    lo, hi = bounds
    return lo <= float(line) <= hi


def parse_odds_snapshot(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    sport: str,
    requested_time_utc: str | None,
    observation_time_utc: str | None = None,
    odds_format: str = "american",
    max_quote_age_minutes: float = DEFAULT_MAX_QUOTE_AGE_MINUTES,
    snapshot_label: str = "FIXED_HORIZON",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse a raw Odds API v4 historical or current odds payload into canonical quote rows.

    Returns `(rows, rejection_counts)`. Never invents missing timestamps or fills missing quotes.
    """
    sport_code, sport_key = resolve_sport_key(sport)
    obs_dt = parse_utc(observation_time_utc) or utc_now()
    req_dt = parse_utc(requested_time_utc) if requested_time_utc else obs_dt

    if isinstance(payload, Mapping):
        snap_dt = parse_utc(payload.get("timestamp")) or obs_dt
        prev_snap = fmt_utc(parse_utc(payload.get("previous_timestamp")))
        next_snap = fmt_utc(parse_utc(payload.get("next_timestamp")))
        events = payload.get("data") or []
    else:
        snap_dt = obs_dt
        prev_snap = None
        next_snap = None
        events = list(payload)

    rows: list[dict[str, Any]] = []
    rejected: dict[str, int] = {
        "missing_commence_time": 0,
        "poststart_snapshot": 0,
        "clock_ordering_violation": 0,
        "incomplete_two_way": 0,
        "line_out_of_bounds": 0,
        "vig_out_of_bounds": 0,
        "bad_odds": 0,
        "stale_quote": 0,
    }

    for ev in events:
        if not isinstance(ev, Mapping):
            continue
        event_id = str(ev.get("id") or "").strip()
        home_team = str(ev.get("home_team") or "").strip()
        away_team = str(ev.get("away_team") or "").strip()
        start_dt = parse_utc(ev.get("commence_time"))
        if not event_id or not home_team or not away_team or start_dt is None:
            rejected["missing_commence_time"] += 1
            continue

        horizon_min = (start_dt - snap_dt).total_seconds() / 60.0
        is_pregame_snap = snap_dt < start_dt

        for bm in ev.get("bookmakers") or []:
            if not isinstance(bm, Mapping):
                continue
            bm_key = str(bm.get("key") or "").strip().lower()
            bm_title = str(bm.get("title") or bm_key).strip()
            bm_upd_dt = parse_utc(bm.get("last_update"))

            for mkt in bm.get("markets") or []:
                if not isinstance(mkt, Mapping):
                    continue
                mkey = str(mkt.get("key") or "").strip().lower()
                if mkey not in SUPPORTED_MARKETS:
                    continue
                mkt_upd_dt = parse_utc(mkt.get("last_update")) or bm_upd_dt
                outcomes = [o for o in (mkt.get("outcomes") or []) if isinstance(o, Mapping)]

                # Reject 3-way markets (e.g. soccer or NHL regulation Draw)
                if len(outcomes) != 2:
                    rejected["incomplete_two_way"] += 1
                    continue

                side_a: Mapping[str, Any] | None = None
                side_b: Mapping[str, Any] | None = None
                if mkey in {"h2h", "spreads"}:
                    for o in outcomes:
                        nm = str(o.get("name") or "").strip()
                        if nm == home_team:
                            side_a = o
                        elif nm == away_team:
                            side_b = o
                elif mkey == "totals":
                    for o in outcomes:
                        nm = str(o.get("name") or "").strip().lower()
                        if nm == "over":
                            side_a = o
                        elif nm == "under":
                            side_b = o

                if side_a is None or side_b is None:
                    rejected["incomplete_two_way"] += 1
                    continue

                try:
                    amer_a, dec_a = normalize_price(float(side_a["price"]), odds_format=odds_format)
                    amer_b, dec_b = normalize_price(float(side_b["price"]), odds_format=odds_format)
                except (KeyError, TypeError, ValueError):
                    rejected["bad_odds"] += 1
                    continue

                line_a = float(side_a["point"]) if side_a.get("point") is not None else None
                line_b = float(side_b["point"]) if side_b.get("point") is not None else None

                # Validate opposing spread symmetry or matching total line
                if mkey == "spreads":
                    if line_a is None or line_b is None or abs(line_a + line_b) > 0.05:
                        rejected["line_out_of_bounds"] += 1
                        continue
                    canon_line = line_a  # home spread
                elif mkey == "totals":
                    if line_a is None or line_b is None or abs(line_a - line_b) > 0.05:
                        rejected["line_out_of_bounds"] += 1
                        continue
                    canon_line = line_a
                else:
                    canon_line = None

                if not _validate_line_bounds(sport_code, mkey, canon_line):
                    rejected["line_out_of_bounds"] += 1
                    continue

                try:
                    p_a_novig, p_b_novig, vig = two_way_novig(dec_a, dec_b)
                except ValueError:
                    rejected["vig_out_of_bounds"] += 1
                    continue

                quote_age_min = (
                    (snap_dt - mkt_upd_dt).total_seconds() / 60.0
                    if mkt_upd_dt is not None
                    else None
                )
                # ODDS-2526-01 §5 strict clock ordering:
                # provider update <= source snapshot <= requested decision < game start
                upd_pregame = (mkt_upd_dt < start_dt) if mkt_upd_dt is not None else False
                clock_ordered = bool(
                    mkt_upd_dt is not None
                    and mkt_upd_dt <= snap_dt
                    and snap_dt <= req_dt
                    and req_dt < start_dt
                )
                if not clock_ordered:
                    rejected["clock_ordering_violation"] += 1
                is_pregame_valid = bool(is_pregame_snap and upd_pregame and clock_ordered)
                if not is_pregame_valid:
                    rejected["poststart_snapshot"] += 1
                is_stale = bool(quote_age_min is None or quote_age_min < -1.0 or quote_age_min > max_quote_age_minutes)
                if is_stale:
                    rejected["stale_quote"] += 1

                rows.append(
                    {
                        "sport": sport_code,
                        "sport_key": sport_key,
                        "event_id": event_id,
                        "home_team": home_team,
                        "away_team": away_team,
                        "scheduled_start_utc": fmt_utc(start_dt),
                        "requested_time_utc": fmt_utc(req_dt),
                        "snapshot_time_utc": fmt_utc(snap_dt),
                        "previous_snapshot_utc": prev_snap,
                        "next_snapshot_utc": next_snap,
                        "bookmaker_update_time_utc": fmt_utc(mkt_upd_dt),
                        "observation_time_utc": fmt_utc(obs_dt),
                        "snapshot_label": snapshot_label,
                        "horizon_minutes": round(horizon_min, 2),
                        "quote_age_minutes": round(quote_age_min, 2) if quote_age_min is not None else None,
                        "clock_ordered": clock_ordered,
                        "is_pregame_valid": is_pregame_valid,
                        "is_stale_quote": is_stale,
                        "bookmaker_key": bm_key,
                        "bookmaker_title": bm_title,
                        "venue_type": bookmaker_venue_type(bm_key),
                        "market": mkey,
                        "line": canon_line,
                        "side_a_label": "HOME" if mkey != "totals" else "OVER",
                        "side_b_label": "AWAY" if mkey != "totals" else "UNDER",
                        "side_a_american": amer_a,
                        "side_b_american": amer_b,
                        "side_a_decimal": dec_a,
                        "side_b_decimal": dec_b,
                        "side_a_novig_prob": round(p_a_novig, 6),
                        "side_b_novig_prob": round(p_b_novig, 6),
                        "overround_vig": round(vig, 6),
                        "timestamp_provenance": "THE_ODDS_API_V4_SNAPSHOT_AND_BOOK_UPDATE",
                    }
                )
    return rows, rejected


def compute_novig_consensus(
    rows: Sequence[Mapping[str, Any]],
    *,
    require_pregame_valid: bool = True,
    exclude_stale: bool = True,
    sharp_books: Sequence[str] = ("pinnacle", "circa", "lowvig", "betonlineag"),
) -> list[dict[str, Any]]:
    """Aggregate bookmaker rows into consensus no-vig probabilities, separating sportsbooks from exchanges.

    Groups by `(sport, event_id, snapshot_time_utc, market, line)` using UNIQUE bookmakers at identical
    terms. Sportsbook consensus (`draftkings`, `fanduel`, `pinnacle`, `betmgm`, `williamhill_us`, etc.)
    is strictly separated from prediction exchanges (`kalshi`, `polymarket_us`).
    """
    sharp_set = {b.lower() for b in sharp_books}
    buckets: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        if require_pregame_valid and not r.get("is_pregame_valid"):
            continue
        if exclude_stale and r.get("is_stale_quote"):
            continue
        key = (
            r["sport"],
            r["event_id"],
            r["snapshot_time_utc"],
            r["market"],
            r["line"],
        )
        bm = str(r.get("bookmaker_key", "")).lower()
        # Deduplicate unique bookmaker per (event, snapshot, market, exact line)
        buckets.setdefault(key, {})[bm] = r

    out: list[dict[str, Any]] = []
    for (sport, event_id, snap_utc, market, line), bm_map in sorted(buckets.items()):
        grp = list(bm_map.values())
        sb_grp = [r for r in grp if bookmaker_venue_type(str(r.get("bookmaker_key", ""))) == "SPORTSBOOK"]
        ex_grp = [r for r in grp if bookmaker_venue_type(str(r.get("bookmaker_key", ""))) == "EXCHANGE"]

        # Primary consensus strictly uses sportsbooks when available (never mixes exchanges into sportsbook consensus)
        primary_grp = sb_grp if sb_grp else grp
        p_as = [float(r["side_a_novig_prob"]) for r in primary_grp]
        vigs = [float(r["overround_vig"]) for r in primary_grp]
        best_a = max(primary_grp, key=lambda r: float(r["side_a_decimal"]))
        best_b = max(primary_grp, key=lambda r: float(r["side_b_decimal"]))
        sharp_grp = [r for r in sb_grp if str(r.get("bookmaker_key", "")).lower() in sharp_set]

        med_p_a = statistics.median(p_as)
        sb_med_p_a = statistics.median([float(r["side_a_novig_prob"]) for r in sb_grp]) if sb_grp else None
        ex_med_p_a = statistics.median([float(r["side_a_novig_prob"]) for r in ex_grp]) if ex_grp else None
        sharp_p_a = statistics.median([float(r["side_a_novig_prob"]) for r in sharp_grp]) if sharp_grp else None
        sample = primary_grp[0]
        out.append(
            {
                "sport": sport,
                "event_id": event_id,
                "home_team": sample["home_team"],
                "away_team": sample["away_team"],
                "scheduled_start_utc": sample["scheduled_start_utc"],
                "requested_time_utc": sample["requested_time_utc"],
                "snapshot_time_utc": snap_utc,
                "horizon_minutes": sample["horizon_minutes"],
                "market": market,
                "line": line,
                "n_books": len(primary_grp),
                "bookmakers": sorted({str(r["bookmaker_key"]) for r in primary_grp}),
                "sportsbook_n_books": len(sb_grp),
                "sportsbook_books": sorted({str(r["bookmaker_key"]) for r in sb_grp}),
                "sportsbook_consensus_side_a_novig_prob": round(sb_med_p_a, 6) if sb_med_p_a is not None else None,
                "exchange_n_books": len(ex_grp),
                "exchange_books": sorted({str(r["bookmaker_key"]) for r in ex_grp}),
                "exchange_consensus_side_a_novig_prob": round(ex_med_p_a, 6) if ex_med_p_a is not None else None,
                "consensus_side_a_novig_prob": round(med_p_a, 6),
                "consensus_side_b_novig_prob": round(1.0 - med_p_a, 6),
                "sharp_side_a_novig_prob": round(sharp_p_a, 6) if sharp_p_a is not None else None,
                "median_vig": round(statistics.median(vigs), 6),
                "best_side_a_decimal": float(best_a["side_a_decimal"]),
                "best_side_a_book": str(best_a["bookmaker_key"]),
                "best_side_b_decimal": float(best_b["side_b_decimal"]),
                "best_side_b_book": str(best_b["bookmaker_key"]),
            }
        )
    return out


def compute_line_movement(
    rows: Sequence[Mapping[str, Any]],
    *,
    require_pregame_valid: bool = True,
) -> list[dict[str, Any]]:
    """Compute earliest-sampled-to-latest line and no-vig probability movement per `(event_id, market, bookmaker)`."""
    buckets: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for r in rows:
        if require_pregame_valid and not r.get("is_pregame_valid"):
            continue
        k = (str(r["sport"]), str(r["event_id"]), str(r["market"]), str(r["bookmaker_key"]))
        buckets.setdefault(k, []).append(r)

    out: list[dict[str, Any]] = []
    for (sport, event_id, market, bm), grp in sorted(buckets.items()):
        ordered = sorted(grp, key=lambda r: str(r["snapshot_time_utc"]))
        first, last = ordered[0], ordered[-1]
        l0, l1 = first.get("line"), last.get("line")
        line_delta = round(float(l1) - float(l0), 4) if (l0 is not None and l1 is not None) else None
        p_delta = round(float(last["side_a_novig_prob"]) - float(first["side_a_novig_prob"]), 6)
        out.append(
            {
                "sport": sport,
                "event_id": event_id,
                "market": market,
                "bookmaker_key": bm,
                "venue_type": bookmaker_venue_type(bm),
                "n_snapshots": len(ordered),
                "first_snapshot_utc": first["snapshot_time_utc"],
                "last_snapshot_utc": last["snapshot_time_utc"],
                "first_horizon_minutes": first["horizon_minutes"],
                "last_horizon_minutes": last["horizon_minutes"],
                "open_line": l0,
                "latest_line": l1,
                "line_move": line_delta,
                "open_side_a_novig_prob": first["side_a_novig_prob"],
                "latest_side_a_novig_prob": last["side_a_novig_prob"],
                "novig_prob_move": p_delta,
            }
        )
    return out


@dataclass
class QuotaState:
    requests_remaining: int | None = None
    requests_used: int | None = None
    requests_last: int | None = None


class OddsApiWarehouseClient:
    """Shared deduplicating Odds API v4 client with persistent locked spend ledger & drift halts."""

    def __init__(
        self,
        *,
        warehouse_root: Path = DEFAULT_WAREHOUSE_ROOT,
        api_key: str | None = None,
        base_url: str = DEFAULT_API_BASE,
        allow_paid: bool = False,
        dry_run: bool = True,
        pilot_mode: bool = False,
        pilot_ceiling: int = PILOT_CREDIT_CAP,
        hard_ceiling: int = COMBINED_HARD_CEILING,
        timeout: int = 20,
    ) -> None:
        self.warehouse_root = Path(warehouse_root)
        self._api_key = (api_key if api_key is not None else os.environ.get("THE_ODDS_API_KEY", "")).strip()
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme != "https" or parsed.netloc != DEFAULT_API_HOST:
            raise ValueError(f"Only fixed official HTTPS host {DEFAULT_API_HOST} is permitted")
        self.api_host = DEFAULT_API_HOST
        self.base_url = DEFAULT_API_BASE
        self.allow_paid = bool(allow_paid)
        self.dry_run = bool(dry_run)
        self.pilot_mode = bool(pilot_mode)
        self.pilot_ceiling = int(pilot_ceiling)
        self.hard_ceiling = int(hard_ceiling)
        self.timeout = int(timeout)
        self.quota = QuotaState()

    def _cache_path(self, cache_key: str, *, sport_key: str, endpoint_kind: str) -> Path:
        return self.warehouse_root / "raw_cache" / endpoint_kind / sport_key / f"{cache_key}.json"

    def _ledger_path(self) -> Path:
        return self.warehouse_root / "spend_ledger.json"

    def _lock_path(self) -> Path:
        return self.warehouse_root / ".collector.lock"

    def _load_ledger_unlocked(self) -> dict[str, Any]:
        lp = self._ledger_path()
        if lp.exists():
            return json.loads(lp.read_text(encoding="utf-8"))
        return {
            "schema_version": "1.0",
            "cumulative_credits_spent": 0,
            "cumulative_pilot_credits_spent": 0,
            "pending_reserved_credits": 0,
            "pending_request_key": None,
            "last_x_requests_used": None,
            "last_x_requests_remaining": None,
            "total_paid_requests": 0,
            "total_cache_hits": 0,
            "halted": False,
            "halt_reason": None,
        }

    def _save_ledger_unlocked(self, ledger: Mapping[str, Any]) -> None:
        lp = self._ledger_path()
        lp.parent.mkdir(parents=True, exist_ok=True)
        tmp = lp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(lp)

    def fetch_or_load_historical_odds(
        self,
        *,
        sport: str,
        requested_time_utc: str,
        markets: Sequence[str] = SUPPORTED_MARKETS,
        regions: Sequence[str] | None = None,
        bookmakers: Sequence[str] | None = None,
        odds_format: str = "american",
        requester_agent: str = "shared",
    ) -> dict[str, Any]:
        """Deduplicated historical odds pull across all 3 agents with locked spend reservation & drift halt."""
        sport_code, sport_key = resolve_sport_key(sport)
        req_dt = parse_utc(requested_time_utc)
        if req_dt is None:
            raise ValueError(f"Invalid requested_time_utc: {requested_time_utc!r}")
        req_iso = fmt_utc(req_dt)
        assert req_iso is not None

        ckey = canonical_request_key(
            endpoint_kind="historical_odds",
            sport_key=sport_key,
            requested_time_utc=req_iso,
            markets=markets,
            regions=regions,
            bookmakers=bookmakers,
            odds_format=odds_format,
        )
        cpath = self._cache_path(ckey, sport_key=sport_key, endpoint_kind="historical_odds")
        if cpath.exists():
            envelope = json.loads(cpath.read_text(encoding="utf-8"))
            return {
                "cache_hit": True,
                "cache_key": ckey,
                "credits_charged": 0,
                "requester_agent": requester_agent,
                "envelope": envelope,
            }

        est_cost = estimate_request_credits(
            endpoint_kind="historical_odds",
            markets=markets,
            regions=regions,
            bookmakers=bookmakers,
        )
        if self.dry_run or not self.allow_paid:
            return {
                "cache_hit": False,
                "blocked": True,
                "reason": "PAID_REQUEST_BLOCKED_BY_DEFAULT_GUARD",
                "cache_key": ckey,
                "estimated_credits": est_cost,
                "credits_charged": 0,
                "sport": sport_code,
                "requested_time_utc": req_iso,
            }

        if not self._api_key:
            raise RuntimeError("THE_ODDS_API_KEY is not configured")

        # Single locked collector & persistent spend reservation before sending any paid request
        lock_p = self._lock_path()
        lock_p.parent.mkdir(parents=True, exist_ok=True)
        with lock_p.open("a+") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                # Re-check cache inside lock in case another caller completed it
                if cpath.exists():
                    envelope = json.loads(cpath.read_text(encoding="utf-8"))
                    return {
                        "cache_hit": True,
                        "cache_key": ckey,
                        "credits_charged": 0,
                        "requester_agent": requester_agent,
                        "envelope": envelope,
                    }

                ledger = self._load_ledger_unlocked()
                if ledger.get("halted"):
                    raise SpendGuardHaltedError(f"Collector halted: {ledger.get('halt_reason')}")
                if ledger.get("pending_reserved_credits", 0) > 0:
                    ledger["halted"] = True
                    ledger["halt_reason"] = f"Unresolved prior reserved request {ledger.get('pending_request_key')}"
                    self._save_ledger_unlocked(ledger)
                    raise SpendGuardHaltedError(ledger["halt_reason"])

                spent = int(ledger.get("cumulative_credits_spent", 0))
                pilot_spent = int(ledger.get("cumulative_pilot_credits_spent", 0))
                if spent + est_cost > self.hard_ceiling:
                    raise SpendGuardHaltedError(
                        f"Combined hard ceiling exceeded: spent={spent} + est={est_cost} > ceiling={self.hard_ceiling}"
                    )
                if self.pilot_mode and (pilot_spent + est_cost > self.pilot_ceiling):
                    raise SpendGuardHaltedError(
                        f"Pilot cap exceeded: pilot_spent={pilot_spent} + est={est_cost} > pilot_cap={self.pilot_ceiling}"
                    )
                last_rem = ledger.get("last_x_requests_remaining")
                if last_rem is not None and est_cost > int(last_rem):
                    raise SpendGuardHaltedError(
                        f"Insufficient remaining credits: est={est_cost} > remaining={last_rem}"
                    )

                # Reserve worst-case debit BEFORE sending network request
                prev_rem = int(last_rem) if last_rem is not None else None
                ledger["pending_reserved_credits"] = est_cost
                ledger["pending_request_key"] = ckey
                self._save_ledger_unlocked(ledger)

                params: dict[str, str] = {
                    "apiKey": self._api_key,
                    "markets": ",".join(sorted({m.strip().lower() for m in markets})),
                    "oddsFormat": odds_format,
                    "date": req_iso,
                }
                if bookmakers:
                    params["bookmakers"] = ",".join(sorted({b.strip().lower() for b in bookmakers}))
                else:
                    params["regions"] = ",".join(sorted({r.strip().lower() for r in (regions or ("us",))}))

                req_path = f"/v4/historical/sports/{sport_key}/odds?{urllib.parse.urlencode(params)}"
                try:
                    payload, hdrs = self._http_get_json_path(req_path)
                except Exception as exc:
                    ledger["halted"] = True
                    ledger["halt_reason"] = f"Request failed with unresolved debit: {type(exc).__name__}"
                    self._save_ledger_unlocked(ledger)
                    raise SpendGuardHaltedError(ledger["halt_reason"]) from None

                # Strict header verification & credit drift check
                parsed_q = self._parse_required_quota_headers(hdrs)
                if parsed_q is None:
                    ledger["halted"] = True
                    ledger["halt_reason"] = "Missing or non-numeric x-requests-* quota headers"
                    self._save_ledger_unlocked(ledger)
                    raise SpendGuardHaltedError(ledger["halt_reason"])

                actual_last = parsed_q["last"]
                actual_used = parsed_q["used"]
                actual_rem = parsed_q["remaining"]

                if actual_last > est_cost:
                    ledger["halted"] = True
                    ledger["halt_reason"] = f"Credit drift: actual_last={actual_last} > reserved={est_cost}"
                    ledger["pending_reserved_credits"] = 0
                    ledger["pending_request_key"] = None
                    ledger["cumulative_credits_spent"] = spent + actual_last
                    self._save_ledger_unlocked(ledger)
                    raise SpendGuardHaltedError(ledger["halt_reason"])

                if prev_rem is not None and (prev_rem - actual_rem) > est_cost:
                    ledger["halted"] = True
                    ledger["halt_reason"] = (
                        f"Remaining credit drop drift: prev_rem={prev_rem}, actual_rem={actual_rem}, reserved={est_cost}"
                    )
                    ledger["pending_reserved_credits"] = 0
                    ledger["pending_request_key"] = None
                    ledger["cumulative_credits_spent"] = spent + max(actual_last, prev_rem - actual_rem)
                    self._save_ledger_unlocked(ledger)
                    raise SpendGuardHaltedError(ledger["halt_reason"])

                # Persist cache atomically BEFORE releasing reservation
                obs_iso = fmt_utc(utc_now())
                envelope = {
                    "cache_key": ckey,
                    "endpoint_kind": "historical_odds",
                    "sport": sport_code,
                    "sport_key": sport_key,
                    "requested_time_utc": req_iso,
                    "observation_time_utc": obs_iso,
                    "requester_agent": requester_agent,
                    "quota_after": {
                        "requests_remaining": actual_rem,
                        "requests_used": actual_used,
                        "requests_last": actual_last,
                    },
                    "payload": payload,
                }
                cpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = cpath.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
                tmp.replace(cpath)

                ledger["pending_reserved_credits"] = 0
                ledger["pending_request_key"] = None
                ledger["cumulative_credits_spent"] = spent + actual_last
                if self.pilot_mode:
                    ledger["cumulative_pilot_credits_spent"] = pilot_spent + actual_last
                ledger["last_x_requests_used"] = actual_used
                ledger["last_x_requests_remaining"] = actual_rem
                ledger["total_paid_requests"] = int(ledger.get("total_paid_requests", 0)) + 1
                ledger["updated_utc"] = obs_iso
                self._save_ledger_unlocked(ledger)

                return {
                    "cache_hit": False,
                    "blocked": False,
                    "cache_key": ckey,
                    "credits_charged": actual_last,
                    "requester_agent": requester_agent,
                    "envelope": envelope,
                }
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def check_free_quota(self) -> dict[str, Any]:
        """Call `/v4/sports` (0 credits) to verify authentication and inspect quota headers."""
        if not self._api_key:
            return {"ok": False, "reason": "THE_ODDS_API_KEY not configured"}
        req_path = f"/v4/sports?{urllib.parse.urlencode({'apiKey': self._api_key})}"
        payload, hdrs = self._http_get_json_path(req_path)
        active_keys = [s.get("key") for s in payload if isinstance(s, Mapping) and s.get("key") in REV_SPORT_KEY_MAP]
        return {
            "ok": True,
            "credits_charged": 0,
            "requests_remaining": hdrs.get("x-requests-remaining"),
            "requests_used": hdrs.get("x-requests-used"),
            "requests_last": hdrs.get("x-requests-last"),
            "active_tracked_sports": sorted(active_keys),
        }

    def _parse_required_quota_headers(self, hdrs: Mapping[str, str]) -> dict[str, int] | None:
        out: dict[str, int] = {}
        for short, hkey in (("used", "x-requests-used"), ("remaining", "x-requests-remaining"), ("last", "x-requests-last")):
            v = str(hdrs.get(hkey, "")).strip()
            if not re.fullmatch(r"[0-9]{1,9}", v):
                return None
            out[short] = int(v)
        return out

    def _http_get_json_path(self, req_path: str) -> tuple[Any, dict[str, str]]:
        """Fixed-host HTTPS GET without redirects, proxy URL leakage, or credential logging."""
        conn = http.client.HTTPSConnection(self.api_host, timeout=self.timeout)
        try:
            conn.request(
                "GET",
                req_path,
                headers={"Accept": "application/json", "User-Agent": "BettingAnalystQuant-OddsWarehouse/2.0"},
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"The Odds API HTTP {resp.status}") from None
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            self._update_quota(hdrs)
            return json.loads(body.decode("utf-8")), hdrs
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"The Odds API request failed: {type(exc).__name__}") from None
        finally:
            conn.close()

    def _update_quota(self, hdrs: Mapping[str, str]) -> None:
        for attr, hkey in (
            ("requests_remaining", "x-requests-remaining"),
            ("requests_used", "x-requests-used"),
            ("requests_last", "x-requests-last"),
        ):
            v = hdrs.get(hkey)
            if v is not None:
                try:
                    setattr(self.quota, attr, int(float(v)))
                except ValueError:
                    pass
