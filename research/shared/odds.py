"""Phase 4 — Historical Sportsbook Odds Normalization, Horizon Bucketing & Credit Estimator.

Enforces strict research hygiene:
  - Six explicit pregame horizons:
      opening, T-24h, T-6h, T-60m, T-15m, last_valid_pregame_close
  - Both sides stored with bookmaker, exact line, decimal odds, market type, timestamp,
    and settlement rules.
  - Normalized no-vig probabilities (proportional & power methods) + overround.
  - NEVER substitutes closing odds for unavailable earlier horizons (`select_as_of_odds`
    returns None when no strictly pre-cutoff non-closing snapshot exists).
  - Pre-flight API credit estimator for The Odds API historical endpoints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

import pandas as pd

from research.shared.schema import ensure_utc

HORIZON_BUCKETS: tuple[str, ...] = (
    "opening",
    "T-24h",
    "T-6h",
    "T-60m",
    "T-15m",
    "last_valid_pregame_close",
)

# Target minutes-before-start for each horizon (opening is first observed >= 24h or earliest available)
HORIZON_TARGET_MINUTES: dict[str, float | None] = {
    "opening": None,
    "T-24h": 1440.0,
    "T-6h": 360.0,
    "T-60m": 60.0,
    "T-15m": 15.0,
    "last_valid_pregame_close": 5.0,
}

# Tolerance windows (minutes before start: [min_m, max_m]) for classifying historical snapshots
HORIZON_WINDOWS_MINUTES: dict[str, tuple[float, float]] = {
    "T-24h": (1080.0, 2160.0),         # 18h .. 36h before start
    "T-6h": (240.0, 540.0),            # 4h .. 9h before start
    "T-60m": (35.0, 105.0),            # 35m .. 105m before start
    "T-15m": (6.0, 30.0),              # 6m .. 30m before start
    "last_valid_pregame_close": (0.0, 15.0),  # strictly pregame (0m .. 15m before start)
}


def decimal_from_american(american_odds: float | int | None) -> float | None:
    """Convert American odds (e.g. -110, +150) to decimal odds (1.9091, 2.5000)."""
    if american_odds is None:
        return None
    try:
        o = float(american_odds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(o) or abs(o) < 100.0:
        return None
    if o > 0:
        return round(1.0 + (o / 100.0), 6)
    return round(1.0 + (100.0 / abs(o)), 6)


def normalize_two_way_novig(
    decimal_a: float,
    decimal_b: float,
    *,
    method: str = "proportional",
) -> dict[str, float]:
    """Compute normalized two-way no-vig probabilities and book overround from decimal odds."""
    da = float(decimal_a)
    db = float(decimal_b)
    if not (math.isfinite(da) and math.isfinite(db) and da > 1.0 and db > 1.0):
        raise ValueError(f"Invalid two-way decimal odds: ({decimal_a}, {decimal_b})")
    imp_a = 1.0 / da
    imp_b = 1.0 / db
    total = imp_a + imp_b
    overround = total - 1.0

    if method == "power" and total > 1.0:
        # Solve imp_a^k + imp_b^k = 1 for k >= 1 via bisection (Shin/power de-vig)
        lo, hi = 1.0, 5.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            s = (imp_a ** mid) + (imp_b ** mid)
            if s > 1.0:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
        prob_a = imp_a ** k
        prob_b = imp_b ** k
        norm = prob_a + prob_b
        prob_a /= norm
        prob_b /= norm
    else:
        prob_a = imp_a / total
        prob_b = imp_b / total

    return {
        "prob_a": round(float(prob_a), 6),
        "prob_b": round(float(prob_b), 6),
        "implied_a": round(float(imp_a), 6),
        "implied_b": round(float(imp_b), 6),
        "overround": round(float(overround), 6),
    }


def classify_horizon_bucket(
    event_ts: datetime | str,
    observed_ts: datetime | str,
    *,
    is_first_observed: bool = False,
) -> str | None:
    """Classify a pregame odds snapshot into one of the 6 canonical horizons.

    Returns None if `observed_ts >= event_ts` (post-tipoff / live — rejected as pregame).
    """
    ev = ensure_utc(event_ts)
    obs = ensure_utc(observed_ts)
    assert ev is not None and obs is not None
    mins_before = (ev - obs).total_seconds() / 60.0
    if mins_before <= 0.0:
        return None  # Strictly reject in-game / post-tipoff quotes
    if is_first_observed and mins_before >= 360.0:
        return "opening"
    if mins_before <= 15.0:
        return "last_valid_pregame_close" if mins_before <= 6.0 else "T-15m"
    if 35.0 <= mins_before <= 105.0:
        return "T-60m"
    if 240.0 <= mins_before <= 540.0:
        return "T-6h"
    if 1080.0 <= mins_before <= 2160.0:
        return "T-24h"
    if is_first_observed:
        return "opening"
    # Nearest pregame bucket without ever mislabeling an early line as close
    if mins_before > 720.0:
        return "T-24h"
    if mins_before > 180.0:
        return "T-6h"
    if mins_before > 30.0:
        return "T-60m"
    return "T-15m"


def select_as_of_odds(
    odds_df: pd.DataFrame,
    *,
    game_id: str,
    market_type: str,
    as_of_ts: datetime | str,
    horizon_bucket: str | None = None,
    bookmaker: str | None = None,
    allow_closing_for_earlier_horizon: bool = False,
) -> dict[str, Any] | None:
    """Return the latest valid pre-cutoff odds snapshot WITHOUT ever substituting closing lines.

    Raises ValueError if `allow_closing_for_earlier_horizon=True` (explicitly prohibited by policy).
    """
    if allow_closing_for_earlier_horizon:
        raise ValueError("Policy violation: closing odds may NEVER be substituted for unavailable earlier horizons.")
    if odds_df is None or odds_df.empty:
        return None

    cutoff = ensure_utc(as_of_ts)
    assert cutoff is not None

    sub = odds_df[
        (odds_df["game_id"] == game_id)
        & (odds_df["market_type"].str.upper() == market_type.upper())
    ].copy()
    if sub.empty:
        return None

    sub["_avail"] = pd.to_datetime(sub["available_at_ts"], utc=True)
    sub["_ev"] = pd.to_datetime(sub["event_ts"], utc=True)
    # Strict pre-cutoff AND strictly pre-game!
    sub = sub[(sub["_avail"] <= cutoff) & (sub["_avail"] < sub["_ev"])]
    if sub.empty:
        return None

    if bookmaker:
        sub = sub[sub["bookmaker"].str.lower() == bookmaker.lower()]
        if sub.empty:
            return None

    if horizon_bucket:
        hb = str(horizon_bucket)
        if hb != "last_valid_pregame_close" and "is_closing_line" in sub.columns:
            sub = sub[~sub["is_closing_line"].astype(bool)]
        sub = sub[sub["horizon_bucket"] == hb]
        if sub.empty:
            return None

    sub = sub.sort_values("_avail", ascending=False)
    row = sub.iloc[0].to_dict()
    row.pop("_avail", None)
    row.pop("_ev", None)
    return row


def compute_contemporaneous_consensus(
    odds_df: pd.DataFrame,
    *,
    game_id: str,
    market_type: str,
    as_of_ts: datetime | str,
    horizon_bucket: str | None = None,
    sharp_books: Sequence[str] = ("pinnacle", "circa", "bookmaker", "betcris"),
) -> dict[str, Any] | None:
    """Aggregate contemporaneous no-vig consensus across books available at `as_of_ts`.

    Never uses closing lines for non-closing horizons. Prefers sharp books when available
    and reports exact book count, median line, mean no-vig prob, and max available_at_ts.
    """
    if odds_df is None or odds_df.empty:
        return None
    cutoff = ensure_utc(as_of_ts)
    assert cutoff is not None

    sub = odds_df[
        (odds_df["game_id"] == game_id)
        & (odds_df["market_type"].str.upper() == market_type.upper())
    ].copy()
    if sub.empty:
        return None

    sub["_avail"] = pd.to_datetime(sub["available_at_ts"], utc=True)
    sub["_ev"] = pd.to_datetime(sub["event_ts"], utc=True)
    sub = sub[(sub["_avail"] <= cutoff) & (sub["_avail"] < sub["_ev"])]
    if horizon_bucket:
        if horizon_bucket != "last_valid_pregame_close" and "is_closing_line" in sub.columns:
            sub = sub[~sub["is_closing_line"].astype(bool)]
        sub = sub[sub["horizon_bucket"] == horizon_bucket]
    if sub.empty:
        return None

    # Take latest pre-cutoff quote per bookmaker
    latest = sub.sort_values("_avail", ascending=False).drop_duplicates(subset=["bookmaker"])
    sharp_set = {b.lower() for b in sharp_books}
    sharp_sub = latest[latest["bookmaker"].str.lower().isin(sharp_set)]
    used = sharp_sub if not sharp_sub.empty else latest

    lines = used["line"].dropna()
    return {
        "game_id": game_id,
        "market_type": market_type.upper(),
        "horizon_bucket": horizon_bucket or str(used.iloc[0]["horizon_bucket"]),
        "n_books": int(len(used)),
        "used_sharp_only": not sharp_sub.empty,
        "books": sorted(used["bookmaker"].astype(str).tolist()),
        "consensus_line": round(float(lines.median()), 2) if not lines.empty else None,
        "consensus_prob_a": round(float(used["side_a_novig_prob"].mean()), 6),
        "consensus_prob_b": round(float(used["side_b_novig_prob"].mean()), 6),
        "mean_overround": round(float(used["overround"].mean()), 6),
        "latest_available_at_ts": used["_avail"].max().to_pydatetime().isoformat(),
    }


@dataclass(frozen=True)
class HistoricalBackfillEstimate:
    sport: str
    seasons: int
    game_days_per_season: int
    horizons: tuple[str, ...]
    regions: tuple[str, ...]
    markets: tuple[str, ...]
    credits_per_snapshot: int
    total_snapshots: int
    total_credits: int
    notes: str


# Approximate active calendar days per season for bulk sport-level historical snapshot pulls
DEFAULT_GAME_DAYS_PER_SEASON: dict[str, int] = {
    "NCAAB": 150,  # Nov–Apr (~150 game days)
    "NBA": 175,    # Oct–Apr regular season + playoffs
    "NHL": 180,    # Oct–Apr regular season + playoffs
    "NFL": 42,     # ~18 weeks x ~2.3 game days (Thu/Sun/Mon) + playoffs
    "NCAAF": 30,   # ~15 weeks x ~2 game days + bowls
}


def estimate_odds_api_historical_credits(
    sports: Sequence[str] = ("NCAAB", "NFL", "NBA", "NHL"),
    *,
    seasons_by_sport: Mapping[str, int] | None = None,
    horizons: Sequence[str] = ("opening", "T-24h", "T-6h", "T-60m", "T-15m", "last_valid_pregame_close"),
    regions: Sequence[str] = ("eu",),
    markets: Sequence[str] = ("h2h", "spreads", "totals"),
    cost_per_region_market: int = 10,
) -> dict[str, Any]:
    """Estimate The Odds API v4 historical credit consumption BEFORE running any backfill.

    Verified official pricing formula (`the-odds-api.com/historical-odds-data`):
      `credits_per_snapshot = 10 * len(regions) * len(markets)` per historical timestamp call.
    Using bulk `/v4/historical/sports/{sport}/odds` calls on active game days minimizes cost
    vs per-event calls (10x–40x cheaper on dense NCAAB/NBA/NHL slates).
    """
    n_reg = max(1, len(regions))
    n_mkt = max(1, len(markets))
    per_snap = int(cost_per_region_market) * n_reg * n_mkt
    seasons_map = {k.upper(): int(v) for k, v in (seasons_by_sport or {}).items()}

    items: list[dict[str, Any]] = []
    grand_total = 0
    for sp in sports:
        sp_u = sp.upper()
        n_seasons = seasons_map.get(sp_u, 2)
        gdays = DEFAULT_GAME_DAYS_PER_SEASON.get(sp_u, 100)
        # Note: opening + T-24h + T-6h + T-60m + T-15m + close = len(horizons) snapshots/game-day
        # (T-15m and close on staggered slate start times may require 2–3 intraday pulls on heavy days;
        # we report base 1-pull-per-horizon-per-gameday AND note staggered-slate multiplier!)
        snaps = n_seasons * gdays * len(horizons)
        credits = snaps * per_snap
        grand_total += credits
        items.append(
            {
                "sport": sp_u,
                "seasons": n_seasons,
                "game_days_per_season": gdays,
                "horizons": list(horizons),
                "regions": list(regions),
                "markets": list(markets),
                "credits_per_snapshot": per_snap,
                "total_snapshots": snaps,
                "total_credits": credits,
                "staggered_tipoff_upper_bound_credits": int(credits * 1.5),
            }
        )

    return {
        "formula": f"{cost_per_region_market} credits * {n_reg} region(s) * {n_mkt} market(s) = {per_snap} credits/snapshot",
        "by_sport": items,
        "grand_total_credits": grand_total,
        "staggered_tipoff_upper_bound_credits": int(grand_total * 1.5),
        "recommended_flagship_ncaab_2seasons_3horizons_eu": (
            2 * DEFAULT_GAME_DAYS_PER_SEASON["NCAAB"] * 3 * per_snap
        ),
        "warning": "DO NOT execute paid historical backfill without explicit user budget approval.",
    }
