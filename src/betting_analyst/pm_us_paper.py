"""Read-Only Multi-Sport Polymarket US Paper-Trading, Explainability & Self-Learning CLV Ledger.

Strictly public market-data endpoints ONLY (`gateway.polymarket.us`, zero API keys, zero order code).
Supports NFL (`series_id=2`), NBA (`series_id=4`), NHL (`series_id=6`), and NCAAB (`series_id=7`),
including Moneyline, Main-Line Spreads/Puck-Lines, Main-Line Totals, and NHL Overtime Props.

Workflow:
  1. `snapshot`      — Scan live open Polymarket US markets, enforce liquidity & main-line bands,
                       log paper trades with feature explanations & Maker vs Taker dual pricing.
  2. `capture-close` — Snapshot pre-game Polymarket US closing BBO to compute true CLV.
  3. `grade`         — Fetch final scores, grade paper trades (Taker fee-adj PnL, 0%-fee Maker PnL,
                       Brier, Log-Loss, CLV).
  4. `diagnose`      — Audit performance by sport, model version, market type & tier to guide tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests
from polymarket_us import PolymarketUS

from betting_analyst.ev_scanner import TEAM_NAME_TO_ABBR, normalize_team_code
from betting_analyst.model_lab import (
    DEFAULT_CONFIGS_DIR,
    ConfigurableEnsemble,
    load_model_config,
)
from betting_analyst.models import _logit, _sigmoid
from betting_analyst.ncaab_data import (
    HIGH_ALTITUDE_NCAAB_TEAMS,
    _damp_blowout_pair,
    _reweight_by_season,
    build_team_matcher,
    compute_ncaab_closeness_weight,
    compute_ncaab_roster_prior_profile,
    fetch_and_cache_ncaab,
    fetch_espn_ncaab_bpi_cached,
    fetch_raw_ncaab_season,
    load_optional_kenpom_csv,
    load_optional_ncaab_roster_priors,
    project_kenpom_matchup,
    resolve_ncaab_team,
)
from betting_analyst.pregame_intel import (
    build_auto_game_override,
    fetch_espn_neutral_site_pairs,
    is_neutral_site_game,
    load_pregame_intel,
)
from betting_analyst.sharp_consensus import (
    load_live_sharp_consensus,
    lookup_sharp_market_prob,
)
from betting_analyst.stage3_ingest import (
    DEFAULT_CACHE_DIR,
    NBA_ARENA_GEO,
    _damp_blowout_pair_pts,
    _haversine_miles,
    _reweight_obs_by_season,
    fetch_and_cache_nba,
    fetch_and_cache_nfl,
    fetch_and_cache_nhl,
)
from betting_analyst.stage4_sports.ratings import (
    DynamicEloEngine,
    GameScoreObs,
    SportEloConfig,
    fit_ridge_efficiency,
)
from betting_analyst.stage5_sim import (
    simulate_nba_game,
    simulate_ncaab_game,
    simulate_nfl_game,
    simulate_nhl_game,
)
from betting_analyst.stage6_calibrate import blend_with_market

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER_DIR = PROJECT_ROOT / "data" / "paper_trades"
GATEWAY_BASE = "https://gateway.polymarket.us"

# Official Polymarket US API taker fee coefficient from https://docs.polymarket.us/fees.md
from betting_analyst.exchange_fees import PM_US_API_TAKER_THETA as DEFAULT_TAKER_FEE_THETA

SUPPORTED_SPORTS: tuple[str, ...] = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")

SPORT_SERIES_MAP: dict[str, str] = {
    "NFL": "2",
    "NBA": "4",
    "NHL": "6",
    "NCAAB": "7",
    "NCAAF": "225",
}

DEFAULT_SPORT_CONFIGS: dict[str, Path] = {
    "NFL": DEFAULT_CONFIGS_DIR / "nfl_v6.json",
    "NBA": DEFAULT_CONFIGS_DIR / "nba_v8.json",
    "NHL": DEFAULT_CONFIGS_DIR / "nhl_v8.json",
    "NCAAB": DEFAULT_CONFIGS_DIR / "ncaab_v12.json",
    "NCAAF": DEFAULT_CONFIGS_DIR / "ncaaf_v4.json",
}

SPORT_CACHE_FILES: dict[str, str] = {
    "NFL": "nfl_games.csv",
    "NBA": "nba_games.csv",
    "NHL": "nhl_games.csv",
    "NCAAB": "ncaab_games.csv",
    "NCAAF": "ncaaf_games.csv",
}

# Polymarket US short-code quirks -> canonical dataset codes
PM_US_PREFIX_ALIASES: dict[str, dict[str, str]] = {
    "NFL": {
        "LAR": "LA",
        "WSH": "WAS",
        "JAC": "JAX",
        "OAK": "LV",
        "SD": "LAC",
        "STL": "LA",
    },
    "NBA": {
        "GS": "GSW",
        "NO": "NOP",
        "NY": "NYK",
        "SA": "SAS",
        "PHO": "PHX",
        "BRK": "BKN",
        "CHO": "CHA",
        "UTAH": "UTA",
    },
    "NHL": {
        "MON": "MTL",
        "LAS": "VGK",
        "SJ": "SJS",
        "TB": "TBL",
        "NJ": "NJD",
        "LA": "LAK",
        "WAS": "WSH",
        "CLB": "CBJ",
        "CAL": "CGY",
        "NAS": "NSH",
        "WIN": "WPG",
        "UTAH": "UTA",
    },
}

_DATE_SUFFIX_RE = re.compile(r"-(\d{4}-\d{2}-\d{2})$")


def default_ledger_path(sport: str) -> Path:
    return DEFAULT_LEDGER_DIR / f"{sport.strip().lower()}_paper_ledger.jsonl"


def polymarket_us_gross_fee(
    contracts: float,
    price_paid: float,
    theta: float = DEFAULT_TAKER_FEE_THETA,
    round_up_cent: bool = False,
) -> float:
    """Compute official Polymarket US gross taker fee: theta * C * p * (1 - p)."""
    raw = (
        Decimal(str(theta))
        * Decimal(str(contracts))
        * Decimal(str(price_paid))
        * (Decimal("1") - Decimal(str(price_paid)))
    )
    if round_up_cent:
        return float(raw.quantize(Decimal("0.01"), rounding=ROUND_CEILING))
    return float(raw)


def polymarket_us_fee_adj_ev_pct(
    win_prob: float,
    price_paid: float,
    theta: float = DEFAULT_TAKER_FEE_THETA,
) -> tuple[float, float]:
    """Return (fee_adjusted_ev_pct, fee_per_contract) for a Polymarket US fill."""
    fee_per_c = polymarket_us_gross_fee(1.0, price_paid, theta=theta, round_up_cent=False) if theta > 0 else 0.0
    eff_cost = min(0.999, price_paid + fee_per_c)
    ev_pct = ((win_prob / eff_cost) - 1.0) * 100.0
    return round(ev_pct, 3), round(fee_per_c, 5)


def polymarket_us_kelly(
    win_prob: float,
    price_paid: float,
    theta: float = DEFAULT_TAKER_FEE_THETA,
    fraction: float = 0.25,
) -> float:
    """Fee-adjusted fractional Kelly bankroll stake for Polymarket US contracts."""
    fee_per_c = polymarket_us_gross_fee(1.0, price_paid, theta=theta, round_up_cent=False) if theta > 0 else 0.0
    eff_cost = min(0.999, price_paid + fee_per_c)
    if win_prob <= eff_cost or eff_cost >= 1.0:
        return 0.0
    full_k = (win_prob - eff_cost) / (1.0 - eff_cost)
    return max(0.0, full_k * fraction)


# Official Polymarket US API taker promotion: 70% taker fee rebate through Dec 31, 2026 UTC
API_TAKER_REBATE_RATE = 0.70
API_TAKER_REBATE_EXPIRES_UTC = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)


def polymarket_us_net_api_taker_theta(
    theta: float = DEFAULT_TAKER_FEE_THETA,
    now_utc: datetime | None = None,
) -> tuple[float, float]:
    """Return `(net_theta, active_rebate_rate)` accounting for the 70% API taker rebate through Dec 31, 2026."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    if now <= API_TAKER_REBATE_EXPIRES_UTC and theta > 0:
        return round(float(theta) * (1.0 - API_TAKER_REBATE_RATE), 6), API_TAKER_REBATE_RATE
    return float(theta), 0.0


def estimate_maker_fill_prob(
    *,
    side_bid: float | None = None,
    side_ask: float | None = None,
    maker_price: float | None = None,
    spread_cents: float | None = None,
    market_volume_usd: float | None = None,
    open_interest_usd: float | None = None,
    top3_book_depth_usd: float | None = None,
    top_ask_usd: float | None = None,
    queue_ahead_usd: float | None = None,
    side_obi: float = 0.0,
    hours_to_start: float | None = None,
    order_size_usd: float = 75.0,
) -> dict[str, Any]:
    """Estimate pre-game fill probability for a passive Maker limit bid from live order-book microstructure.

    Uses Poisson arrival clearing physics over expected remaining counterparty sell flow:
      - `is_front_of_queue`: True when stepping inside a 2c+ spread (`maker_price > side_bid`), giving $0 queue ahead.
      - `expected_remaining_flow_usd`: half of observed traded volume scaled by time remaining before start
        (with conservative depth-proxy fallback when historical snapshots lack `market_volume_usd`).
      - Low-volume damping (`vol < $500`) penalizes sporadic/dead books where few trades print all day.
      - Positive `side_obi` (buying steam on our side) applies an adverse non-fill haircut.
    """
    import math as _m

    size = max(10.0, float(order_size_usd))
    sp_c = float(spread_cents) if spread_cents is not None else (
        max(0.0, (float(side_ask) - float(side_bid)) * 100.0)
        if (side_ask is not None and side_bid is not None)
        else 1.0
    )

    if side_bid is not None and maker_price is not None:
        is_front = bool(float(maker_price) > float(side_bid) + 1e-6)
    else:
        is_front = bool(sp_c >= 1.95)

    raw_qa = max(0.0, float(queue_ahead_usd)) if queue_ahead_usd is not None else None
    if is_front:
        eff_qa = 0.0
    elif raw_qa is not None:
        eff_qa = raw_qa
    else:
        # Conservative default queue estimate when live top-bid size wasn't recorded
        depth_est = max(0.0, float(top3_book_depth_usd or 0.0))
        eff_qa = min(1200.0, 0.25 * depth_est) if depth_est > 0 else 250.0

    hrs = max(0.25, min(24.0, float(hours_to_start))) if hours_to_start is not None else 6.0
    time_mult = min(1.25, max(0.20, hrs / 6.0))

    vol_known = market_volume_usd is not None
    vol = max(0.0, float(market_volume_usd)) if vol_known else None
    oi = max(0.0, float(open_interest_usd)) if open_interest_usd is not None else 0.0
    depth = max(0.0, float(top3_book_depth_usd)) if top3_book_depth_usd is not None else 0.0

    if vol_known and vol is not None:
        source = "live_book"
        # Counterparty flow hitting resting bids ~50% of traded dollar volume scaled by remaining window
        eff_activity = vol + 0.15 * oi
        exp_flow = 0.50 * eff_activity * time_mult
        vol_reliability = min(1.0, (max(1.0, vol) / 500.0) ** 0.5) if vol < 500.0 else 1.0
    elif depth > 0:
        source = "depth_proxy"
        # Legacy records without sharesTraded: approximate activity conservatively from book depth
        exp_flow = 0.45 * depth * time_mult
        vol_reliability = min(1.0, (depth / 1000.0) ** 0.5) if depth < 1000.0 else 1.0
    else:
        source = "unknown"
        exp_flow = 250.0 * time_mult
        vol_reliability = 0.70

    # Flow required to clear queue ahead + half our resting order
    needed = max(25.0, eff_qa + 0.5 * size)
    p_clear = 1.0 - _m.exp(-exp_flow / needed) if exp_flow > 0 else 0.0
    # Wide spreads (>=4c) have slower natural crossing unless active volume is strong
    spread_drag = max(0.65, 1.0 - max(0.0, sp_c - 2.0) * 0.07)
    # Buying steam on our side pushes price away -> adverse non-fill risk
    obi_drag = max(0.45, 1.0 - 0.35 * max(0.0, float(side_obi)))
    fill_prob = p_clear * vol_reliability * spread_drag * obi_drag
    if vol_known and vol is not None and vol < 25.0:
        fill_prob = min(fill_prob, 0.12)
    fill_prob = round(max(0.05, min(0.92, fill_prob)), 3)

    if fill_prob >= 0.65:
        lbl = "HIGH"
    elif fill_prob >= 0.42:
        lbl = "MED"
    elif fill_prob >= 0.25:
        lbl = "LOW"
    else:
        lbl = "VERY LOW"

    thin_ask = bool(top_ask_usd is not None and float(top_ask_usd) < size)
    if (vol_known and vol is not None and vol < 150.0) or (depth > 0 and depth < 400.0):
        book_q = "ILLIQUID"
    elif (vol_known and vol is not None and vol < 750.0) or thin_ask or (depth > 0 and depth < 1200.0):
        book_q = "THIN"
    elif (vol_known and vol is not None and vol >= 5000.0) and depth >= 2500.0 and not thin_ask:
        book_q = "DEEP"
    else:
        book_q = "GOOD"

    return {
        "maker_fill_prob": fill_prob,
        "fill_prob_label": lbl,
        "is_front_of_queue": is_front,
        "effective_queue_ahead_usd": round(eff_qa, 2),
        "expected_remaining_flow_usd": round(exp_flow, 2),
        "fill_prob_source": source,
        "thin_ask_warning": thin_ask,
        "book_quality": book_q,
    }


def recommend_execution_style(
    *,
    fair_prob: float,
    ask_price: float,
    maker_price: float,
    spread_cents: float,
    side: str = "YES",
    obi: float | None = None,
    queue_ahead_usd: float | None = None,
    market_volume_usd: float | None = None,
    open_interest_usd: float | None = None,
    top3_book_depth_usd: float | None = None,
    top_ask_usd: float | None = None,
    side_bid: float | None = None,
    hours_to_start: float | None = None,
    order_size_usd: float = 75.0,
    theta: float = DEFAULT_TAKER_FEE_THETA,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Recommend TAKE NOW (IOC), SPLIT 50/50, MAKE #1 (GTC), or LOW FILL using live book liquidity & fill probability.

    Computes both worst-case gross taker fee (`theta = 0.0695`) and net API taker fee after the
    70% API rebate through Dec 31, 2026 (`net_theta = 0.02085`), estimates passive Maker fill
    probability from market traded volume, queue depth, and OBI steam, and compares immediate
    Net Taker EV against Fill-Adjusted Maker EV (`P(fill) * Maker EV`).
    """
    fp = max(0.01, min(0.99, float(fair_prob)))
    ask = max(0.01, min(0.99, float(ask_price)))
    mkr = max(0.01, min(0.99, float(maker_price)))
    sp_c = max(0.0, float(spread_cents))

    gross_ev_pct, gross_fee_1 = polymarket_us_fee_adj_ev_pct(fp, ask, theta=theta)
    net_theta, rebate_rate = polymarket_us_net_api_taker_theta(theta=theta, now_utc=now_utc)
    net_ev_pct, net_fee_1 = polymarket_us_fee_adj_ev_pct(fp, ask, theta=net_theta)
    maker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(fp, mkr, theta=0.0)

    side_u = str(side or "YES").upper()
    side_obi = (float(obi) if side_u == "YES" else -float(obi)) if obi is not None else 0.0
    qa = float(queue_ahead_usd) if queue_ahead_usd is not None else None
    reb_lbl = f"{int(round(rebate_rate * 100))}% API rebate" if rebate_rate > 0 else "standard API fee"

    fill_info = estimate_maker_fill_prob(
        side_bid=side_bid,
        side_ask=ask,
        maker_price=mkr,
        spread_cents=sp_c,
        market_volume_usd=market_volume_usd,
        open_interest_usd=open_interest_usd,
        top3_book_depth_usd=top3_book_depth_usd,
        top_ask_usd=top_ask_usd,
        queue_ahead_usd=qa,
        side_obi=side_obi,
        hours_to_start=hours_to_start,
        order_size_usd=order_size_usd,
    )
    fill_p = float(fill_info["maker_fill_prob"])
    fill_adj_mkr_ev = round(fill_p * maker_ev_pct, 2)
    fill_adj_mkr_edge_c = round(fill_p * (fp - mkr) * 100.0, 2)
    has_vol = market_volume_usd is not None
    vol_txt = f"${float(market_volume_usd):,.0f} vol" if has_vol else ""
    ask_txt = f"${float(top_ask_usd):,.0f} ask" if top_ask_usd is not None else ""
    thin_note = (
        f" • Thin ask (${float(top_ask_usd):,.0f} at best price)"
        if fill_info["thin_ask_warning"] and top_ask_usd is not None
        else ""
    )

    # Rule 0: Low-volume / low-fill-prob market — NEVER recommend a phantom Maker order that won't fill!
    if has_vol and fill_p < 0.40 and net_ev_pct >= 1.5 and net_ev_pct >= fill_adj_mkr_ev:
        tag = "TAKE NOW"
        style = "ioc"
        bits = [b for b in (vol_txt, f"~{fill_p*100:.0f}% maker fill", ask_txt) if b]
        reason = (
            f"Low maker fill ({' • '.join(bits)}) — TAKE NOW ({net_ev_pct:+.1f}% net EV vs "
            f"{fill_adj_mkr_ev:+.1f}% fill-adj Maker){thin_note}"
        )
    elif has_vol and net_ev_pct < 1.0 and fill_p < 0.30:
        tag = "LOW FILL"
        style = "maker"
        reason = (
            f"Low volume ({vol_txt}, ~{fill_p*100:.0f}% fill prob) & negative/thin taker EV ({net_ev_pct:+.1f}%) — "
            f"fill-adj Maker EV only {fill_adj_mkr_ev:+.1f}%; unlikely to fill{thin_note}"
        )
    # Rule 1: Wide spread (>= 2.5c) or net taker EV too thin (< 1.0%) => MAKE #1 ($0 fee)
    elif sp_c >= 2.5 and net_ev_pct < 4.0:
        tag = "MAKE #1"
        style = "maker"
        reason = (
            f"Wide {sp_c:.1f}c spread — step to #1 front-of-queue ($0 fee, {maker_ev_pct:+.1f}% raw / "
            f"{fill_adj_mkr_ev:+.1f}% E[EV] @ ~{fill_p*100:.0f}% fill){thin_note}"
        )
    elif net_ev_pct < 1.0:
        tag = "MAKE #1"
        style = "maker"
        reason = (
            f"Net taker EV ({net_ev_pct:+.1f}%) too thin after {net_fee_1*100:.2f}c fee — "
            f"rest $0-fee Maker ({maker_ev_pct:+.1f}% raw / {fill_adj_mkr_ev:+.1f}% E[EV] @ ~{fill_p*100:.0f}% fill){thin_note}"
        )
    # Rule 2: Tight spread (<= 1.5c) + strong net taker EV + steam/wall/fill-risk => TAKE NOW
    elif sp_c <= 1.5 and (
        net_ev_pct >= 4.5
        or (has_vol and net_ev_pct >= fill_adj_mkr_ev + 0.5)
        or (net_ev_pct >= 2.0 and (side_obi >= 0.25 or (qa is not None and qa >= 1500.0)))
    ):
        tag = "TAKE NOW"
        style = "ioc"
        why_bits = [f"{sp_c:.1f}c spread", f"{net_ev_pct:+.1f}% net EV ({net_fee_1*100:.2f}c net fee w/ {reb_lbl})"]
        if side_obi >= 0.25:
            why_bits.append(f"OBI {side_obi:+.2f} steam")
        if qa is not None and qa >= 1500.0:
            why_bits.append(f"${qa:,.0f} queue wall")
        if has_vol:
            why_bits.append(f"~{fill_p*100:.0f}% maker fill")
        reason = " • ".join(why_bits) + f" — cross now to avoid adverse non-fill{thin_note}"
    # Rule 3: Solid net taker EV on 1c–2.5c spread => SPLIT 50/50 (lock half now + rest half at $0 fee)
    else:
        tag = "SPLIT 50/50"
        style = "split"
        reason = (
            f"50% IOC at {ask*100:.1f}c ({net_ev_pct:+.1f}% net EV w/ {reb_lbl}) + "
            f"50% $0-fee Maker at {mkr*100:.1f}c ({maker_ev_pct:+.1f}% raw / {fill_adj_mkr_ev:+.1f}% E[EV] @ ~{fill_p*100:.0f}% fill){thin_note}"
        )

    return {
        "api_rebate_pct": int(round(rebate_rate * 100)),
        "gross_fee_cents": round(gross_fee_1 * 100.0, 2),
        "net_fee_cents": round(net_fee_1 * 100.0, 2),
        "net_effective_cost": round(min(0.999, ask + net_fee_1), 4),
        "gross_taker_ev_pct": round(gross_ev_pct, 2),
        "net_taker_ev_pct": round(net_ev_pct, 2),
        "maker_fill_prob": fill_p,
        "fill_prob_label": fill_info["fill_prob_label"],
        "fill_adj_maker_ev_pct": fill_adj_mkr_ev,
        "fill_adj_maker_edge_cents": fill_adj_mkr_edge_c,
        "is_front_of_queue": fill_info["is_front_of_queue"],
        "effective_queue_ahead_usd": fill_info["effective_queue_ahead_usd"],
        "thin_ask_warning": fill_info["thin_ask_warning"],
        "book_quality": fill_info["book_quality"],
        "exec_tag": tag,
        "exec_style": style,
        "exec_reason": reason,
    }


def _extract_event_teams(event: dict[str, Any]) -> tuple[str, str] | None:
    """Extract (away_raw, home_raw) from Polymarket US event title 'Away vs. Home'."""
    title = str(event.get("title") or "").strip()
    for sep in (" vs. ", " vs ", " at ", " @ "):
        if sep in title:
            parts = title.split(sep, 1)
            return parts[0].strip(), parts[1].strip()
    return None


def _extract_event_date(event: dict[str, Any]) -> str:
    slug = str(event.get("slug") or "")
    m = _DATE_SUFFIX_RE.search(slug)
    if m:
        return m.group(1)
    parts = slug.split("-")
    for i in range(len(parts) - 2):
        if len(parts[i]) == 4 and parts[i].isdigit() and len(parts[i + 1]) == 2 and len(parts[i + 2]) == 2:
            return f"{parts[i]}-{parts[i + 1]}-{parts[i + 2]}"
    st = str(event.get("startTime") or "")
    return st[:10] if len(st) >= 10 else datetime.now(timezone.utc).strftime("%Y-%m-%d")


def resolve_pm_us_team(
    sport: str,
    raw_name: str,
    known_teams: set[str],
    ncaab_matcher: tuple[dict[str, str], list[str]] | None = None,
) -> str | None:
    """Resolve a Polymarket US team label (e.g. 'ANA Ducks', 'GS Warriors', 'MIN Vikings') to dataset code."""
    s = sport.strip().upper()
    if s == "NCAAB":
        if ncaab_matcher is None:
            ncaab_matcher = build_team_matcher(sorted(known_teams))
        return resolve_ncaab_team(raw_name, ncaab_matcher)
    if s == "NCAAF":
        from betting_analyst.ncaaf_data import resolve_ncaaf_team

        return resolve_ncaaf_team(raw_name, known_teams)

    clean = str(raw_name or "").strip()
    if not clean:
        return None
    upper = clean.upper()
    aliases = PM_US_PREFIX_ALIASES.get(s, {})
    mapping = TEAM_NAME_TO_ABBR.get(s, {})

    # 1. Direct code or full-name lookup
    if upper in known_teams:
        return upper
    if upper in aliases and aliases[upper] in known_teams:
        return aliases[upper]
    norm = normalize_team_code(s, clean)
    if norm in known_teams:
        return norm

    # 2. Nickname / trailing-token matching FIRST for ambiguous prefixes like "LA Rams" vs "LA Chargers"
    low = clean.lower()
    tokens = low.split()
    if len(tokens) >= 2:
        # Check last 2 words (e.g., "maple leafs", "golden knights", "red wings", "trail blazers") then last 1 word
        for tail_len in (2, 1):
            if len(tokens) >= tail_len:
                tail = " ".join(tokens[-tail_len:])
                for full_name, code in mapping.items():
                    if full_name.endswith(tail) and code in known_teams:
                        return code

    # 3. Leading abbreviation prefix (e.g., "ANA Ducks" -> "ANA", "GS Warriors" -> "GS" -> "GSW")
    if tokens:
        lead = tokens[0].upper()
        if lead in aliases and aliases[lead] in known_teams:
            return aliases[lead]
        if lead in known_teams:
            return lead

    return None


def fetch_live_pm_us_events(
    sport: str,
    dates_filter: Sequence[str] | None = None,
    max_pages: int = 3,
    page_limit: int = 100,
    max_events: int = 60,
) -> list[dict[str, Any]]:
    """Fetch open single-game events for NFL/NBA/NHL/NCAAB from public `gateway.polymarket.us`.

    Paginates across offsets because futures/series events often appear before single-game events.
    Filters strictly for active, non-closed single-game slugs ending in `-YYYY-MM-DD`.
    """
    s = sport.strip().upper()
    series_id = SPORT_SERIES_MAP.get(s)
    if not series_id:
        raise ValueError(f"Unsupported Polymarket US sport: {sport}. Supported: {SUPPORTED_SPORTS}")

    raw_events: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for page in range(max_pages):
        offset = page * page_limit
        resp = requests.get(
            f"{GATEWAY_BASE}/v1/events",
            params={
                "series_id": series_id,
                "active": "true",
                "closed": "false",
                "limit": page_limit,
                "offset": offset,
            },
            timeout=20,
        )
        resp.raise_for_status()
        chunk = resp.json().get("events", [])
        if not chunk:
            break
        for ev in chunk:
            slug = str(ev.get("slug") or "")
            if slug and slug not in seen_slugs:
                seen_slugs.add(slug)
                raw_events.append(ev)
        if len(chunk) < page_limit:
            break

    out: list[dict[str, Any]] = []
    quarantined_events: list[dict[str, Any]] = []
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    client = PolymarketUS()  # Keyless public client only

    for ev in raw_events:
        if len(out) >= max_events:
            break
        if not (ev.get("active") is True and ev.get("closed") is False):
            continue
        slug = str(ev.get("slug") or "")
        # Single-game Polymarket US slugs always end with -YYYY-MM-DD; skip futures/series
        if not _DATE_SUFFIX_RE.search(slug):
            continue
        if any(tok in slug for tok in ("champ", "winner", "award", "series", "mvp")):
            continue
        ev_date = _extract_event_date(ev)
        if dates_filter and ev_date not in dates_filter:
            continue
        # STRICT PREGAME CHECK: Polymarket US leaves active=true, closed=false during live play.
        ev_start_raw = ev.get("startTime") or ev.get("startDate")
        ev_start_dt = _parse_utc_iso(ev_start_raw)
        if ev_start_dt is None:
            quarantined_events.append({
                "sport": s,
                "event_slug": slug,
                "checked_utc": now_iso,
                "start_time": ev_start_raw,
                "exclusion_reasons": ["MISSING_START_TIME"],
                "source": "fetch_live_pm_us_events",
            })
            continue
        if now_dt >= ev_start_dt:
            quarantined_events.append({
                "sport": s,
                "event_slug": slug,
                "checked_utc": now_iso,
                "start_time": ev_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exclusion_reasons": ["POST_START_MARKET"],
                "source": "fetch_live_pm_us_events",
            })
            continue
        teams = _extract_event_teams(ev)
        if not teams:
            continue
        full = client.events.retrieve_by_slug(slug).get("event", {})
        if full and full.get("markets"):
            # Re-verify authoritative startTime from full event payload before accepting.
            full_start_dt = _parse_utc_iso(full.get("startTime") or full.get("startDate"))
            check_now_dt = datetime.now(timezone.utc)
            if full_start_dt is None:
                quarantined_events.append({
                    "sport": s,
                    "event_slug": slug,
                    "checked_utc": check_now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "start_time": full.get("startTime"),
                    "exclusion_reasons": ["MISSING_START_TIME"],
                    "source": "fetch_live_pm_us_events_detail",
                })
                continue
            if check_now_dt >= full_start_dt:
                quarantined_events.append({
                    "sport": s,
                    "event_slug": slug,
                    "checked_utc": check_now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "start_time": full_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "exclusion_reasons": ["POST_START_MARKET"],
                    "source": "fetch_live_pm_us_events_detail",
                })
                continue
            out.append(full)

    if quarantined_events:
        try:
            q_path = DEFAULT_LEDGER_DIR / "quarantined_predictions.jsonl"
            q_path.parent.mkdir(parents=True, exist_ok=True)
            with q_path.open("a", encoding="utf-8") as qf:
                for qrec in quarantined_events:
                    qf.write(json.dumps(qrec, sort_keys=True) + "\n")
        except Exception:
            pass
    return out


def fetch_live_pm_us_ncaab_events(
    dates_filter: Sequence[str] | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper for NCAAB live events."""
    return fetch_live_pm_us_events("NCAAB", dates_filter=dates_filter, max_pages=2, page_limit=limit)


def parse_pm_us_event_markets(
    event: dict[str, Any],
    sport: str,
    away_canon: str,
    home_canon: str,
) -> list[dict[str, Any]]:
    """Extract open full-game ML, Spread, Total (and NHL OT prop) markets from a Polymarket US event.

    Verified Polymarket US (`ordering='away'`) YES/NO contract rules across NFL/NBA/NHL/NCAAB:
      - ML (`*_team_full_game_winner`): YES = away wins, NO = home wins.
      - SPREAD (`*_team_full_game_spread`): YES = away covers `line`, NO = home covers `-line`.
      - TOTAL (`*_team_full_game_total`): YES = Over `line`, NO = Under `line`.
      - OT_PROP (`hockey_game_overtime`, NHL only): YES = game goes to OT, NO = ends in regulation.

    Always reads live `bestBidQuote` and `bestAskQuote` (never `outcomePrices` or `lastTradePx`).
    """
    s = sport.strip().upper()
    ev_slug = str(event.get("slug") or "")
    ev_date = _extract_event_date(event)
    start_time = str(event.get("startTime") or "")
    parsed: list[dict[str, Any]] = []

    for m in event.get("markets", []):
        if m.get("status") != "MARKET_STATUS_OPEN":
            continue
        smt = str(m.get("sportsMarketType") or "").lower()

        # Skip half / period / quarter derivatives when scanning full-game markets
        if any(bad in smt for bad in ("first_half", "second_half", "first_period", "second_period", "third_period", "quarter")):
            continue

        mtype: str | None = None
        if smt.endswith("_team_full_game_winner"):
            mtype = "ML"
        elif smt.endswith("_team_full_game_spread"):
            mtype = "SPREAD"
        elif smt.endswith("_team_full_game_total"):
            mtype = "TOTAL"
        elif s == "NHL" and smt == "hockey_game_overtime":
            mtype = "OT_PROP"
        else:
            continue

        bid_q = m.get("bestBidQuote")
        ask_q = m.get("bestAskQuote")
        if not bid_q or not ask_q or bid_q.get("value") is None or ask_q.get("value") is None:
            continue
        yes_bid = float(bid_q["value"])
        yes_ask = float(ask_q["value"])
        if not (0.02 <= yes_bid < yes_ask <= 0.98):
            continue

        line = float(m["line"]) if m.get("line") is not None else None
        if mtype in {"SPREAD", "TOTAL"} and line is None:
            continue

        parsed.append(
            {
                "sport": s,
                "event_slug": ev_slug,
                "event_date": ev_date,
                "start_time": start_time,
                "market_slug": str(m.get("slug") or ""),
                "market_type": mtype,
                "line": line,
                "away_team": away_canon,
                "home_team": home_canon,
                "yes_bid": round(yes_bid, 4),
                "yes_ask": round(yes_ask, 4),
                "tick": float(m.get("orderPriceMinTickSize") or 0.01),
                "min_qty": float(m.get("minimumTradeQty") or 0.01),
            }
        )
    return parsed


def parse_pm_us_cbb_event_markets(
    event: dict[str, Any],
    away_canon: str,
    home_canon: str,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper for NCAAB market parsing."""
    return parse_pm_us_event_markets(event, "NCAAB", away_canon, home_canon)


def _build_latest_sport_state(
    df: pd.DataFrame,
    sport: str,
    config: dict[str, Any],
    *,
    precomputed_kalman_state: Any = None,
    precomputed_k3_state: Any = None,
) -> dict[str, Any]:
    """Compute up-to-date post-last-night team ratings, Ridge models & rolling snapshots for any sport."""
    s = sport.strip().upper()
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    e_cfg = config.get("elo", {})
    elo_override = SportEloConfig(
        k_factor=float(e_cfg.get("k_factor", 20.0)),
        home_advantage=float(e_cfg.get("home_advantage", 60.0)),
        season_revert=float(e_cfg.get("season_revert", 0.30)),
        margin_scale=float(e_cfg.get("margin_scale", 5.0)),
        elo_to_points=float(e_cfg.get("elo_to_points", 26.0)),
    )
    elo = DynamicEloEngine(s, config_override=elo_override)

    score_obs: list[GameScoreObs] = []
    eff_obs: list[GameScoreObs] = []
    eff_meta: dict[str, tuple[str, str, str]] = {
        "NFL": ("raw_game_epa_home", "raw_game_epa_away", "epa"),
        "NBA": ("raw_game_ortg_home", "raw_game_ortg_away", "ortg"),
        "NHL": ("raw_game_shots_home", "raw_game_shots_away", "shots"),
    }
    eff_cols = eff_meta.get(s)
    has_raw_eff = bool(eff_cols and eff_cols[0] in work.columns and eff_cols[1] in work.columns)

    ncaab_score_hist: list[tuple[int, GameScoreObs]] = []
    ortg_hist: list[tuple[int, GameScoreObs]] = []
    closeness_ortg_hist: list[tuple[int, GameScoreObs]] = []
    cur_season_ortg_obs: list[GameScoreObs] = []
    prev_season_ortg_obs: list[GameScoreObs] = []
    pace_hist: list[tuple[int, GameScoreObs]] = []
    conf_hist: list[tuple[int, GameScoreObs]] = []
    efg_hist: list[tuple[int, GameScoreObs]] = []
    tov_hist: list[tuple[int, GameScoreObs]] = []
    orb_hist: list[tuple[int, GameScoreObs]] = []
    ftr_hist: list[tuple[int, GameScoreObs]] = []

    max_season = int(work["season"].max()) if not work.empty else 2027
    has_box = {"efg_h", "efg_a", "tov_pct_h", "tov_pct_a", "orb_pct_h", "orb_pct_a", "ftr_h", "ftr_a"}.issubset(
        work.columns
    )
    team_home_res_sum: dict[str, float] = {}
    team_home_res_cnt: dict[str, int] = {}
    team_home_ftr_diff: dict[str, list[float]] = {}
    team_away_ftr_diff: dict[str, list[float]] = {}
    team_cur_season_games: dict[str, int] = {}

    nba_sd_ortg_hist: list[tuple[int, GameScoreObs]] = []
    nba_cur_ortg_obs: list[GameScoreObs] = []
    nba_pace_hist: list[tuple[int, GameScoreObs]] = []
    nba_last_loc: dict[str, str] = {}
    nba_road_streak: dict[str, int] = {}
    nba_home_streak: dict[str, int] = {}
    nba_cur_s: int | None = None

    nfl_clean_epa_hist: list[tuple[int, GameScoreObs]] = []
    nfl_pass_epa_hist: list[tuple[int, GameScoreObs]] = []

    nhl_xg_hist: list[tuple[int, GameScoreObs]] = []
    nhl_xg5_hist: list[tuple[int, GameScoreObs]] = []

    ncaaf_score_hist: list[tuple[int, GameScoreObs]] = []
    ncaaf_cur_score_obs: list[GameScoreObs] = []
    ncaaf_ppa_hist: list[tuple[int, GameScoreObs]] = []
    ncaaf_pass_ppa_hist: list[tuple[int, GameScoreObs]] = []
    ncaaf_rush_ppa_hist: list[tuple[int, GameScoreObs]] = []

    for _, r in work.iterrows():
        h_t, a_t = str(r["home_team"]), str(r["away_team"])
        h_s, a_s = float(r["home_score"]), float(r["away_score"])
        season_i = int(r["season"])
        neutral = bool(r.get("neutral_site", 0))
        h_elo_pre = elo.get_rating(h_t)
        a_elo_pre = elo.get_rating(a_t)
        elo.update(
            h_t,
            a_t,
            h_s,
            a_s,
            season=season_i,
            neutral_site=neutral,
            rest_diff_home=float(r.get("rest_diff_home", 0.0)),
        )
        if s == "NCAAB":
            if season_i == max_season:
                team_cur_season_games[h_t] = team_cur_season_games.get(h_t, 0) + 1
                team_cur_season_games[a_t] = team_cur_season_games.get(a_t, 0) + 1
            if not neutral:
                neutral_exp = (h_elo_pre - a_elo_pre) / elo.config.elo_to_points
                imp_hca = float(np.clip((h_s - a_s) - neutral_exp, -15.0, 22.0))
                team_home_res_sum[h_t] = team_home_res_sum.get(h_t, 0.0) + imp_hca
                team_home_res_cnt[h_t] = team_home_res_cnt.get(h_t, 0) + 1

            w_close = compute_ncaab_closeness_weight(
                h_elo_pre,
                a_elo_pre,
                elo.config.home_advantage,
                elo.config.elo_to_points,
                h_s - a_s,
                neutral,
            )
            pace = float(r.get("actual_pace", 68.5))
            h_o, a_o = 100.0 * h_s / max(45.0, pace), 100.0 * a_s / max(45.0, pace)
            h_sd, a_sd = _damp_blowout_pair(h_s, a_s, cap=18.0, scale=9.0)
            h_od, a_od = _damp_blowout_pair(h_o, a_o, cap=22.0, scale=10.0)
            h_o_cl, a_o_cl = float(np.clip(h_o, 55.0, 155.0)), float(np.clip(a_o, 55.0, 155.0))
            ncaab_score_hist.append((season_i, GameScoreObs(h_t, a_t, h_sd, a_sd, neutral_site=neutral)))
            o_obs = GameScoreObs(h_t, a_t, h_od, a_od, neutral_site=neutral)
            ortg_hist.append((season_i, o_obs))
            closeness_ortg_hist.append((season_i, GameScoreObs(h_t, a_t, h_o_cl, a_o_cl, neutral_site=neutral, weight=w_close)))
            if season_i == max_season:
                cur_season_ortg_obs.append(o_obs)
            elif season_i == max_season - 1:
                prev_season_ortg_obs.append(o_obs)
            pace_hist.append((season_i, GameScoreObs(h_t, a_t, pace, pace, neutral_site=True)))
            hc, ac = str(r.get("home_conf", "UNK")), str(r.get("away_conf", "UNK"))
            if hc != ac and hc != "UNK" and ac != "UNK":
                conf_hist.append((season_i, GameScoreObs(hc, ac, h_od, a_od, neutral_site=neutral)))
            if has_box:
                eh, ea = r["efg_h"], r["efg_a"]
                th, ta = r["tov_pct_h"], r["tov_pct_a"]
                oh_b, oa_b = r["orb_pct_h"], r["orb_pct_a"]
                fh, fa = r["ftr_h"], r["ftr_a"]
                if pd.notna(eh) and pd.notna(ea):
                    efg_hist.append((season_i, GameScoreObs(h_t, a_t, float(eh) * 100.0, float(ea) * 100.0, neutral_site=neutral)))
                if pd.notna(th) and pd.notna(ta):
                    tov_hist.append((season_i, GameScoreObs(h_t, a_t, float(th), float(ta), neutral_site=neutral)))
                if pd.notna(oh_b) and pd.notna(oa_b):
                    orb_hist.append((season_i, GameScoreObs(h_t, a_t, float(oh_b), float(oa_b), neutral_site=neutral)))
                if pd.notna(fh) and pd.notna(fa):
                    ftr_hist.append((season_i, GameScoreObs(h_t, a_t, float(fh) * 100.0, float(fa) * 100.0, neutral_site=neutral)))
                    if not neutral:
                        team_home_ftr_diff.setdefault(h_t, []).append(float(fh) - float(fa))
                        team_away_ftr_diff.setdefault(a_t, []).append(float(fa) - float(fh))
        else:
            score_obs.append(GameScoreObs(h_t, a_t, h_s, a_s, neutral_site=neutral))
            if has_raw_eff and eff_cols is not None:
                hm = pd.to_numeric(r.get(eff_cols[0]), errors="coerce")
                am = pd.to_numeric(r.get(eff_cols[1]), errors="coerce")
                if pd.notna(hm) and pd.notna(am):
                    eff_obs.append(GameScoreObs(h_t, a_t, float(hm), float(am), neutral_site=neutral))
            if s == "NBA":
                if nba_cur_s is not None and season_i != nba_cur_s:
                    nba_last_loc.clear()
                    nba_road_streak.clear()
                    nba_home_streak.clear()
                nba_cur_s = season_i
                nba_last_loc[h_t] = h_t
                nba_last_loc[a_t] = h_t
                nba_home_streak[h_t] = nba_home_streak.get(h_t, 0) + 1
                nba_road_streak[h_t] = 0
                nba_road_streak[a_t] = nba_road_streak.get(a_t, 0) + 1
                nba_home_streak[a_t] = 0
                ho = pd.to_numeric(r.get("raw_game_ortg_home"), errors="coerce")
                ao = pd.to_numeric(r.get("raw_game_ortg_away"), errors="coerce")
                pc = pd.to_numeric(r.get("actual_pace"), errors="coerce")
                if pd.notna(ho) and pd.notna(ao):
                    ho_d, ao_d = _damp_blowout_pair_pts(float(ho), float(ao), cap=20.0, scale=10.0)
                    oo = GameScoreObs(h_t, a_t, ho_d, ao_d, False)
                    nba_sd_ortg_hist.append((season_i, oo))
                    if season_i == max_season:
                        nba_cur_ortg_obs.append(oo)
                if pd.notna(pc):
                    nba_pace_hist.append((season_i, GameScoreObs(h_t, a_t, float(pc), float(pc), True)))
            elif s == "NFL":
                ch = pd.to_numeric(r.get("raw_clean_epa_home"), errors="coerce")
                ca = pd.to_numeric(r.get("raw_clean_epa_away"), errors="coerce")
                if pd.notna(ch) and pd.notna(ca):
                    nfl_clean_epa_hist.append((season_i, GameScoreObs(h_t, a_t, float(ch), float(ca), neutral)))
                ph_e = pd.to_numeric(r.get("raw_pass_epa_home"), errors="coerce")
                pa_e = pd.to_numeric(r.get("raw_pass_epa_away"), errors="coerce")
                if pd.notna(ph_e) and pd.notna(pa_e):
                    nfl_pass_epa_hist.append((season_i, GameScoreObs(h_t, a_t, float(ph_e), float(pa_e), neutral)))
            elif s == "NHL":
                xh = pd.to_numeric(r.get("raw_game_xg_home"), errors="coerce")
                xa = pd.to_numeric(r.get("raw_game_xg_away"), errors="coerce")
                if pd.notna(xh) and pd.notna(xa):
                    nhl_xg_hist.append((season_i, GameScoreObs(h_t, a_t, float(xh), float(xa), False)))
                x5h = pd.to_numeric(r.get("raw_game_xg5_home"), errors="coerce")
                x5a = pd.to_numeric(r.get("raw_game_xg5_away"), errors="coerce")
                if pd.notna(x5h) and pd.notna(x5a):
                    nhl_xg5_hist.append((season_i, GameScoreObs(h_t, a_t, float(x5h), float(x5a), False)))
            elif s == "NCAAF":
                tot_s = h_s + a_s
                raw_m = h_s - a_s
                damp_m = math.copysign(min(abs(raw_m), 28.0) + 0.25 * max(0.0, abs(raw_m) - 28.0), raw_m)
                dh_s = max(0.0, 0.5 * (tot_s + damp_m))
                da_s = max(0.0, 0.5 * (tot_s - damp_m))
                s_obs = GameScoreObs(h_t, a_t, dh_s, da_s, neutral_site=neutral)
                ncaaf_score_hist.append((season_i, s_obs))
                if season_i == max_season:
                    ncaaf_cur_score_obs.append(s_obs)
                ph_p = pd.to_numeric(r.get("raw_game_ppa_home"), errors="coerce")
                pa_p = pd.to_numeric(r.get("raw_game_ppa_away"), errors="coerce")
                if pd.notna(ph_p) and pd.notna(pa_p):
                    ncaaf_ppa_hist.append((season_i, GameScoreObs(h_t, a_t, float(ph_p), float(pa_p), neutral_site=neutral)))
                pph = pd.to_numeric(r.get("raw_game_pass_ppa_home"), errors="coerce")
                ppa_a = pd.to_numeric(r.get("raw_game_pass_ppa_away"), errors="coerce")
                if pd.notna(pph) and pd.notna(ppa_a):
                    ncaaf_pass_ppa_hist.append((season_i, GameScoreObs(h_t, a_t, float(pph), float(ppa_a), neutral_site=neutral)))
                rph = pd.to_numeric(r.get("raw_game_rush_ppa_home"), errors="coerce")
                rpa_a = pd.to_numeric(r.get("raw_game_rush_ppa_away"), errors="coerce")
                if pd.notna(rph) and pd.notna(rpa_a):
                    ncaaf_rush_ppa_hist.append((season_i, GameScoreObs(h_t, a_t, float(rph), float(rpa_a), neutral_site=neutral)))

    r_cfg = config.get("ridge", {})
    default_alpha = {"NFL": 12.0, "NBA": 18.0, "NHL": 26.0, "NCAAB": 10.0, "NCAAF": 18.0}[s]
    default_hl = {"NFL": 55.0, "NBA": 160.0, "NHL": 200.0, "NCAAB": 950.0, "NCAAF": 350.0}[s]
    default_win = {"NFL": 260, "NBA": 650, "NHL": 700, "NCAAB": 7000, "NCAAF": 1400}[s]

    alpha = float(r_cfg.get("alpha", default_alpha))
    hl = float(r_cfg.get("decay_half_life", default_hl))
    win = int(r_cfg.get("window", default_win))
    prior_sw = float(r_cfg.get("prior_season_weight", 0.22))

    eff_ridge = None
    eff_prefix = eff_cols[2] if eff_cols is not None else None
    sd_ortg_ridge = None
    closeness_ortg_ridge = None
    prior_season_net: dict[str, float] = {}
    clean_epa_ridge = None
    pass_epa_ridge = None
    xg_ridge = None
    xg5_ridge = None
    cur_score_ridge = None
    ppa_ridge = None
    pass_ppa_ridge = None
    rush_ppa_ridge = None
    if s == "NCAAB":
        score_ridge = fit_ridge_efficiency(_reweight_by_season(ncaab_score_hist[-win:], max_season, prior_sw), alpha=alpha, decay_half_life=hl)
        ortg_ridge = fit_ridge_efficiency(_reweight_by_season(ortg_hist[-win:], max_season, prior_sw), alpha=alpha, decay_half_life=hl) if ortg_hist else None
        closeness_ortg_ridge = fit_ridge_efficiency(_reweight_by_season(closeness_ortg_hist[-win:], max_season, prior_sw), alpha=alpha, decay_half_life=hl) if closeness_ortg_hist else None
        cur_ortg_ridge = fit_ridge_efficiency(cur_season_ortg_obs, alpha=16.0, decay_half_life=1600.0) if len(cur_season_ortg_obs) >= 80 else None
        if len(prev_season_ortg_obs) >= 80:
            prev_r = fit_ridge_efficiency(prev_season_ortg_obs, alpha=16.0, decay_half_life=1600.0)
            prior_season_net = {
                t: float(prev_r.net_rating(t))
                for t in set(prev_r.offense.keys()) | set(prev_r.defense.keys())
            }
        pace_ridge = fit_ridge_efficiency(_reweight_by_season(pace_hist[-win:], max_season, prior_sw), alpha=alpha * 1.5, decay_half_life=hl) if pace_hist else None
        conf_ridge = fit_ridge_efficiency(_reweight_by_season(conf_hist[-3000:], max_season, 0.35), alpha=14.0, decay_half_life=600.0) if conf_hist else None
        efg_ridge = fit_ridge_efficiency(_reweight_by_season(efg_hist[-win:], max_season, prior_sw), alpha=18.0, decay_half_life=hl) if len(efg_hist) >= 150 else None
        tov_ridge = fit_ridge_efficiency(_reweight_by_season(tov_hist[-win:], max_season, prior_sw), alpha=18.0, decay_half_life=hl) if len(tov_hist) >= 150 else None
        orb_ridge = fit_ridge_efficiency(_reweight_by_season(orb_hist[-win:], max_season, prior_sw), alpha=18.0, decay_half_life=hl) if len(orb_hist) >= 150 else None
        ftr_ridge = fit_ridge_efficiency(_reweight_by_season(ftr_hist[-win:], max_season, prior_sw), alpha=18.0, decay_half_life=hl) if len(ftr_hist) >= 150 else None
    else:
        if s == "NCAAF" and len(ncaaf_score_hist) >= 40:
            score_ridge = fit_ridge_efficiency(_reweight_obs_by_season(ncaaf_score_hist[-win:], max_season, 0.45), alpha=alpha, decay_half_life=hl)
        else:
            score_ridge = fit_ridge_efficiency(score_obs[-win:], alpha=alpha, decay_half_life=hl)
        if len(eff_obs) >= 24:
            eff_ridge = fit_ridge_efficiency(eff_obs[-win:], alpha=alpha, decay_half_life=hl)
        ortg_ridge = cur_ortg_ridge = pace_ridge = conf_ridge = None
        efg_ridge = tov_ridge = orb_ridge = ftr_ridge = None
        if s == "NBA":
            if len(nba_sd_ortg_hist) >= 40:
                sd_ortg_ridge = fit_ridge_efficiency(_reweight_obs_by_season(nba_sd_ortg_hist[-900:], max_season, 0.25), alpha=18.0, decay_half_life=220.0)
            if len(nba_cur_ortg_obs) >= 35:
                cur_ortg_ridge = fit_ridge_efficiency(nba_cur_ortg_obs, alpha=20.0, decay_half_life=300.0)
            if len(nba_pace_hist) >= 40:
                pace_ridge = fit_ridge_efficiency(_reweight_obs_by_season(nba_pace_hist[-900:], max_season, 0.30), alpha=24.0, decay_half_life=240.0)
        elif s == "NFL":
            if len(nfl_clean_epa_hist) >= 24:
                clean_epa_ridge = fit_ridge_efficiency(_reweight_obs_by_season(nfl_clean_epa_hist[-360:], max_season, 0.25), alpha=14.0, decay_half_life=75.0)
            if len(nfl_pass_epa_hist) >= 24:
                pass_epa_ridge = fit_ridge_efficiency(_reweight_obs_by_season(nfl_pass_epa_hist[-360:], max_season, 0.25), alpha=16.0, decay_half_life=75.0)
        elif s == "NHL":
            if len(nhl_xg_hist) >= 40:
                xg_ridge = fit_ridge_efficiency(_reweight_obs_by_season(nhl_xg_hist[-1000:], max_season, 0.25), alpha=26.0, decay_half_life=240.0)
            if len(nhl_xg5_hist) >= 40:
                xg5_ridge = fit_ridge_efficiency(_reweight_obs_by_season(nhl_xg5_hist[-1000:], max_season, 0.25), alpha=26.0, decay_half_life=240.0)
        elif s == "NCAAF":
            if len(ncaaf_cur_score_obs) >= 60:
                cur_score_ridge = fit_ridge_efficiency(ncaaf_cur_score_obs, alpha=22.0, decay_half_life=500.0)
            if len(ncaaf_ppa_hist) >= 40:
                ppa_ridge = fit_ridge_efficiency(_reweight_obs_by_season(ncaaf_ppa_hist[-1400:], max_season, 0.40), alpha=16.0, decay_half_life=350.0)
            if len(ncaaf_pass_ppa_hist) >= 40:
                pass_ppa_ridge = fit_ridge_efficiency(_reweight_obs_by_season(ncaaf_pass_ppa_hist[-1400:], max_season, 0.40), alpha=20.0, decay_half_life=350.0)
            if len(ncaaf_rush_ppa_hist) >= 40:
                rush_ppa_ridge = fit_ridge_efficiency(_reweight_obs_by_season(ncaaf_rush_ppa_hist[-1400:], max_season, 0.40), alpha=20.0, decay_half_life=350.0)

    # Build baseline snapshots from work rows, then update with final-game results so EWMAs aren't 1-game stale
    ewma_span_map = {"NFL": 10.0, "NBA": 18.0, "NHL": 22.0, "NCAAB": 14.0, "NCAAF": 7.33}
    short_span_map = {"NFL": 4.0, "NBA": 6.0, "NHL": 7.0, "NCAAB": 5.0, "NCAAF": 3.44}
    alpha_l = 2.0 / (ewma_span_map.get(s, 14.0) + 1.0)
    alpha_s = 2.0 / (short_span_map.get(s, 5.0) + 1.0)

    latest: dict[str, dict[str, Any]] = {}
    recent_dates: dict[str, list[pd.Timestamp]] = {}
    for _, r in work.iterrows():
        g_dt = pd.to_datetime(r["game_date"])
        h_s = float(r["home_score"])
        a_s = float(r["away_score"])
        for side, my_s, opp_s in (("home", h_s, a_s), ("away", a_s, h_s)):
            tm = str(r[f"{side}_team"])
            pref = f"{side}_"
            snap = {k[len(pref) :]: r[k] for k in work.columns if k.startswith(pref)}
            # Incremental post-game update on score-level EWMAs & win% (eliminates 1-game lag even without JSON)
            pg = int(snap.get("prior_games", 0) or 0)
            pwp = float(snap.get("prior_win_pct", 0.5) or 0.5)
            won_v = 1.0 if my_s > opp_s else 0.0
            snap["prior_games"] = pg + 1
            snap["prior_win_pct"] = round((pwp * pg + won_v) / (pg + 1), 6)
            diff_s = my_s - opp_s
            for stat_k, obs_v in (
                ("pts_for", my_s),
                ("pts_against", opp_s),
                ("pts_diff", diff_s),
                ("goals_for", my_s),
                ("goals_against", opp_s),
                ("goal_diff", diff_s),
            ):
                if f"{stat_k}_ewma" in snap and pd.notna(snap[f"{stat_k}_ewma"]):
                    snap[f"{stat_k}_ewma"] = round((1.0 - alpha_l) * float(snap[f"{stat_k}_ewma"]) + alpha_l * obs_v, 6)
                if f"{stat_k}_short" in snap and pd.notna(snap[f"{stat_k}_short"]):
                    snap[f"{stat_k}_short"] = round((1.0 - alpha_s) * float(snap[f"{stat_k}_short"]) + alpha_s * obs_v, 6)
            for eff_p in ("epa", "ortg", "shots"):
                col = f"{eff_p}_ridge_{side}"
                if col in work.columns:
                    snap[f"{eff_p}_ridge_rating"] = r[col]
            snap["last_game_date"] = r["game_date"]
            if s == "NCAAB":
                snap["conf"] = str(r.get(f"{side}_conf", "UNK"))
            elif s == "NCAAF":
                telo_col = f"talent_elo_{side}_pre"
                if telo_col in work.columns and pd.notna(r.get(telo_col)):
                    snap["talent_elo_pre"] = float(r[telo_col])
            latest[tm] = snap
            recent_dates.setdefault(tm, []).append(g_dt)

    # Overlay exact post-final-game snapshots saved by stage3_ingest / ncaab_data (0% drift across ALL stats!)
    state_json = DEFAULT_CACHE_DIR / f"{s.lower()}_latest_state.json"
    if state_json.exists() and not work.empty:
        try:
            st_payload = json.loads(state_json.read_text(encoding="utf-8"))
            if (
                int(st_payload.get("n_games", -1)) == int(len(work))
                and str(st_payload.get("max_game_date", "")) == str(work["game_date"].max())
            ):
                for tm, exact_snap in (st_payload.get("team_snaps") or {}).items():
                    if tm in latest and isinstance(exact_snap, dict):
                        latest[tm].update(exact_snap)
        except Exception:
            pass

    # Optional KenPom CSV hook (auto-loads if user drops data/kenpom_ratings.csv;
    # otherwise falls back automatically to free keyless ESPN BPI 365-team ratings)
    kenpom_ratings: dict[str, dict[str, float]] = {}
    kenpom_source = ""
    ncaab_roster_priors: dict[tuple[int, str], dict[str, float]] = {}
    if s == "NCAAB":
        known_ncaab = sorted(latest.keys())
        ncaab_roster_priors = load_optional_ncaab_roster_priors(known_teams=known_ncaab)
        ext_cfg = config.get("external_anchors", {})
        kp_rel = str(ext_cfg.get("kenpom_csv_path", "data/kenpom_ratings.csv"))
        kp_path = Path(kp_rel) if Path(kp_rel).is_absolute() else (PROJECT_ROOT / kp_rel)
        if kp_path.exists():
            kenpom_ratings = load_optional_kenpom_csv(kp_path, known_ncaab)
            if kenpom_ratings:
                kenpom_source = "KenPom"
        if not kenpom_ratings:
            try:
                from betting_analyst.kenpom_api import fetch_cbbd_adjusted_ratings_cached

                kenpom_ratings = fetch_cbbd_adjusted_ratings_cached(known_ncaab, cache_dir=DEFAULT_CACHE_DIR)
                if kenpom_ratings:
                    kenpom_source = "CBBD_Adj"
            except Exception:
                pass
        if not kenpom_ratings and bool(ext_cfg.get("auto_espn_bpi_fallback", True)):
            kenpom_ratings = fetch_espn_ncaab_bpi_cached(known_ncaab)
            if kenpom_ratings:
                kenpom_source = "ESPN_BPI"

    return {
        "sport": s,
        "max_season": max_season,
        "snaps": {t: pd.Series(v) for t, v in latest.items()},
        "recent_dates": recent_dates,
        "elo": elo,
        "score_ridge": score_ridge,
        "eff_ridge": eff_ridge,
        "eff_prefix": eff_prefix,
        "ortg_ridge": ortg_ridge,
        "closeness_ortg_ridge": closeness_ortg_ridge,
        "sd_ortg_ridge": sd_ortg_ridge,
        "cur_ortg_ridge": cur_ortg_ridge,
        "prior_season_net": prior_season_net,
        "pace_ridge": pace_ridge,
        "conf_ridge": conf_ridge,
        "efg_ridge": efg_ridge,
        "tov_ridge": tov_ridge,
        "orb_ridge": orb_ridge,
        "ftr_ridge": ftr_ridge,
        "clean_epa_ridge": clean_epa_ridge,
        "pass_epa_ridge": pass_epa_ridge,
        "xg_ridge": xg_ridge,
        "xg5_ridge": xg5_ridge,
        "cur_score_ridge": cur_score_ridge,
        "ppa_ridge": ppa_ridge,
        "pass_ppa_ridge": pass_ppa_ridge,
        "rush_ppa_ridge": rush_ppa_ridge,
        "nba_last_loc": nba_last_loc,
        "nba_road_streak": nba_road_streak,
        "nba_home_streak": nba_home_streak,
        "team_home_res_sum": team_home_res_sum,
        "team_home_res_cnt": team_home_res_cnt,
        "team_home_ftr_diff": team_home_ftr_diff,
        "team_away_ftr_diff": team_away_ftr_diff,
        "team_cur_season_games": team_cur_season_games,
        "ncaab_roster_priors": ncaab_roster_priors,
        "kenpom_ratings": kenpom_ratings,
        "kenpom_source": kenpom_source,
        "kalman_state": (
            precomputed_kalman_state
            if precomputed_kalman_state is not None
            else (
                (lambda: __import__("betting_analyst.ncaab_challengers", fromlist=["compute_sport_kalman_features"]).compute_sport_kalman_features(df, s, overrides=config.get("kalman"))[1])()
                if (
                    len(df) >= 2
                    and any(
                        str(c).startswith("kalman_")
                        for c in (list(config.get("features") or []) + list(config.get("total_features") or []))
                    )
                )
                else None
            )
        ),
        "k3_state": (
            precomputed_k3_state
            if precomputed_k3_state is not None
            else (
                (
                    lambda: __import__(
                        "betting_analyst.ncaab_challengers", fromlist=["compute_3sig_kalman_features"]
                    ).compute_3sig_kalman_features(df, s, cache_dir=DEFAULT_CACHE_DIR, overrides=config.get("k3_kalman"))[1]
                )()
                if (
                    len(df) >= 2
                    and any(
                        str(c).startswith("k3_")
                        for c in (list(config.get("features") or []) + list(config.get("total_features") or []))
                    )
                )
                else None
            )
        ),
    }


def _compute_schedule_fatigue(recent: list[pd.Timestamp], ev_dt: pd.Timestamp) -> tuple[int, int, int, int]:
    """Compute (rest_days, is_b2b, is_3_in_4, is_4_in_6) strictly prior to ev_dt."""
    prior = [d for d in recent if d < ev_dt]
    if not prior:
        return 4, 0, 0, 0
    rest = int(np.clip((ev_dt - prior[-1]).days, 1, 14))
    is_b2b = int(rest <= 1)
    n_prev_3d = sum(1 for d in prior[-4:] if (ev_dt - d).days <= 3)
    n_prev_5d = sum(1 for d in prior[-6:] if (ev_dt - d).days <= 5)
    return rest, is_b2b, int(n_prev_3d >= 2), int(n_prev_5d >= 3)


def load_game_overrides(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load optional JSON injury/QB/weather matchup overrides keyed by event_slug or 'AWAY@HOME'."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Overrides file not found: {p}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    raw_games = payload.get("games", payload) if isinstance(payload, dict) else {}
    return {str(k).strip().lower(): v for k, v in raw_games.items() if isinstance(v, dict)}


def _match_game_override(
    overrides: dict[str, dict[str, Any]],
    event_slug: str,
    away: str,
    home: str,
) -> dict[str, Any] | None:
    if not overrides:
        return None
    for key in (event_slug.lower(), f"{away}@{home}".lower(), f"{away}_{home}".lower()):
        if key in overrides:
            return overrides[key]
    return None


def _project_sport_matchup(
    sport: str,
    away: str,
    home: str,
    event_date: str,
    neutral_site: bool,
    df_hist: pd.DataFrame,
    ens: ConfigurableEnsemble,
    state: dict[str, Any],
    config: dict[str, Any],
    spread_lines_home: Sequence[float],
    total_lines: Sequence[float],
    seed: int = 42,
    game_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project an upcoming NFL, NBA, NHL, or NCAAB matchup with ConfigurableEnsemble + 25k Monte Carlo."""
    s = sport.strip().upper()
    snaps = state["snaps"]
    recent_dates = state["recent_dates"]
    elo: DynamicEloEngine = state["elo"]
    score_ridge = state["score_ridge"]
    ortg_ridge = state["ortg_ridge"]
    pace_ridge = state["pace_ridge"]
    conf_ridge = state["conf_ridge"]

    h_snap, a_snap = snaps[home], snaps[away]
    ev_dt = pd.to_datetime(event_date)
    h_rest, h_b2b, h_3in4, h_4in6 = _compute_schedule_fatigue(recent_dates.get(home, []), ev_dt)
    a_rest, a_b2b, a_3in4, a_4in6 = _compute_schedule_fatigue(recent_dates.get(away, []), ev_dt)
    rest_diff = float(h_rest - a_rest)

    extra_home_elo = 0.0
    if s == "NCAAB" and conf_ridge is not None:
        h_conf = str(h_snap.get("conf", "UNK"))
        a_conf = str(a_snap.get("conf", "UNK"))
        hc_r = conf_ridge.net_rating(h_conf)
        ac_r = conf_ridge.net_rating(a_conf)
        h_gp = int(h_snap.get("prior_games", 10))
        a_gp = int(a_snap.get("prior_games", 10))
        extra_home_elo = (hc_r * 9.0 * max(0.20, 1.0 - h_gp / 20.0)) - (ac_r * 9.0 * max(0.20, 1.0 - a_gp / 20.0))
    elif s == "NFL" and "qb_value_pre" in h_snap and "qb_value_pre" in a_snap:
        extra_home_elo = float(np.clip((float(h_snap["qb_value_pre"]) - float(a_snap["qb_value_pre"])) * 260.0, -180.0, 180.0))

    pre_elo = elo.predict(home, away, neutral_site=neutral_site, rest_diff_home=rest_diff, extra_home_elo=extra_home_elo)
    rh, ra = score_ridge.project_scores(home, away, neutral_site=neutral_site)

    row: dict[str, Any] = {
        "game_id": f"LIVE_{s}_{away}_{home}_{event_date}",
        "season": int(df_hist["season"].max()),
        "game_date": event_date,
        "home_team": home,
        "away_team": away,
        "home_score": 0.0,
        "away_score": 0.0,
        "home_win": 0,
        "margin_home": 0.0,
        "total_points": 0.0,
        "neutral_site": int(neutral_site),
        "rest_diff_home": rest_diff,
        "elo_home_pre": pre_elo["home_elo"],
        "elo_away_pre": pre_elo["away_elo"],
        "elo_diff_home": pre_elo["home_elo"] - pre_elo["away_elo"],
        "elo_prob_home": pre_elo["home_win_prob"],
        "elo_margin_home": pre_elo["expected_margin_home"],
        "ridge_home_exp": rh,
        "ridge_away_exp": ra,
        "ridge_margin_home": rh - ra,
        "ridge_total_exp": rh + ra,
        "ridge_net_diff": score_ridge.net_rating(home) - score_ridge.net_rating(away),
    }

    kalman_state = state.get("kalman_state")
    if kalman_state is not None:
        row.update(
            kalman_state.predict_matchup(
                away=away,
                home=home,
                neutral_site=neutral_site,
                home_conf=str(h_snap.get("conf", "")),
                away_conf=str(a_snap.get("conf", "")),
            )
        )

    k3_state = state.get("k3_state")
    if k3_state is not None:
        row.update(
            k3_state.predict_matchup(
                away=away,
                home=home,
                neutral_site=neutral_site,
                home_conf=str(h_snap.get("conf", "")),
                away_conf=str(a_snap.get("conf", "")),
            )
        )

    for k, v in h_snap.items():
        if k not in {"last_game_date", "conf"} and f"home_{k}" not in row:
            row[f"home_{k}"] = v
    for k, v in a_snap.items():
        if k not in {"last_game_date", "conf"} and f"away_{k}" not in row:
            row[f"away_{k}"] = v

    row["home_rest_days"] = h_rest
    row["away_rest_days"] = a_rest
    row["home_is_b2b"] = h_b2b
    row["away_is_b2b"] = a_b2b
    row["home_is_3_in_4"] = h_3in4
    row["away_is_3_in_4"] = a_3in4
    row["home_is_4_in_6"] = h_4in6
    row["away_is_4_in_6"] = a_4in6

    if s == "NCAAB":
        oh, oa = ortg_ridge.project_scores(home, away, neutral_site=neutral_site)
        onet = ortg_ridge.net_rating(home) - ortg_ridge.net_rating(away)
        cl_ortg_ridge = state.get("closeness_ortg_ridge")
        if cl_ortg_ridge is not None:
            clh, cla = cl_ortg_ridge.project_scores(home, away, neutral_site=neutral_site)
            clnet = cl_ortg_ridge.net_rating(home) - cl_ortg_ridge.net_rating(away)
        else:
            clh, cla, clnet = oh, oa, onet

        cur_ortg_ridge = state.get("cur_ortg_ridge")
        if cur_ortg_ridge is not None:
            coh, coa = cur_ortg_ridge.project_scores(home, away, neutral_site=neutral_site)
            conet = cur_ortg_ridge.net_rating(home) - cur_ortg_ridge.net_rating(away)
        else:
            coh, coa, conet = oh, oa, onet

        ph = pace_ridge.league_avg_score + pace_ridge.offense.get(home, 0.0)
        pa = pace_ridge.league_avg_score + pace_ridge.offense.get(away, 0.0)
        h_conf = str(h_snap.get("conf", "UNK"))
        a_conf = str(a_snap.get("conf", "UNK"))
        hc_r = conf_ridge.net_rating(h_conf) if conf_ridge is not None else 0.0
        ac_r = conf_ridge.net_rating(a_conf) if conf_ridge is not None else 0.0
        h_sos = float(h_snap.get("sos_elo", 1500.0))
        a_sos = float(a_snap.get("sos_elo", 1500.0))
        h_luck = float(h_snap.get("luck", 0.0))
        a_luck = float(a_snap.get("luck", 0.0))

        efg_r, tov_r, orb_r, ftr_r = state.get("efg_ridge"), state.get("tov_ridge"), state.get("orb_ridge"), state.get("ftr_ridge")
        efg_net = (efg_r.net_rating(home) - efg_r.net_rating(away)) if efg_r is not None else 0.0
        tov_net = -(tov_r.net_rating(home) - tov_r.net_rating(away)) if tov_r is not None else 0.0
        orb_net = (orb_r.net_rating(home) - orb_r.net_rating(away)) if orb_r is not None else 0.0
        ftr_net = (ftr_r.net_rating(home) - ftr_r.net_rating(away)) if ftr_r is not None else 0.0

        is_alt = 0 if neutral_site else int(home in HIGH_ALTITUDE_NCAAB_TEAMS)
        if neutral_site:
            v_hca = 0.0
            ftr_hca_v = 0.0
        else:
            cnt_h = state.get("team_home_res_cnt", {}).get(home, 0)
            sum_h = state.get("team_home_res_sum", {}).get(home, 0.0)
            base_hca = 4.35 if is_alt else 3.55
            v_hca = float(np.clip((sum_h + 14.0 * base_hca) / (cnt_h + 14.0), 1.0, 6.8))
            hf_l = state.get("team_home_ftr_diff", {}).get(home, [])[-50:]
            af_l = state.get("team_away_ftr_diff", {}).get(home, [])[-50:]
            n_f = min(len(hf_l), len(af_l))
            ftr_hca_v = ((float(np.mean(hf_l)) - float(np.mean(af_l))) * (n_f / (n_f + 22.0))) if n_f >= 4 else 0.0

        cur_gp = state.get("team_cur_season_games", {})
        h_sg = int(cur_gp.get(home, 0))
        a_sg = int(cur_gp.get(away, 0))
        cur_seas = int(state.get("max_season", 2027))
        prior_net = state.get("prior_season_net", {})
        roster_priors = state.get("ncaab_roster_priors", {})
        h_rp_em, h_ret, h_ht, h_ex = compute_ncaab_roster_prior_profile(
            home, cur_seas, hc_r, prior_net, roster_priors, h_sg
        )
        a_rp_em, a_ret, a_ht, a_ex = compute_ncaab_roster_prior_profile(
            away, cur_seas, ac_r, prior_net, roster_priors, a_sg
        )

        row.update(
            {
                "ortg_ridge_home": oh,
                "ortg_ridge_away": oa,
                "ortg_ridge_net_diff": onet,
                "closeness_ortg_home": round(clh, 3),
                "closeness_ortg_away": round(cla, 3),
                "closeness_ortg_net_diff": round(clnet, 3),
                "cur_ortg_ridge_home": coh,
                "cur_ortg_ridge_away": coa,
                "cur_ortg_ridge_net_diff": conet,
                "pace_ridge_home": ph,
                "pace_ridge_away": pa,
                "efg_ridge_net_diff": round(efg_net, 4),
                "tov_ridge_net_diff": round(tov_net, 4),
                "orb_ridge_net_diff": round(orb_net, 4),
                "ftr_ridge_net_diff": round(ftr_net, 4),
                "home_conf_rating": round(hc_r, 3),
                "away_conf_rating": round(ac_r, 3),
                "conf_rating_diff_home": round(hc_r - ac_r, 3),
                "home_sos_elo": round(h_sos, 2),
                "away_sos_elo": round(a_sos, 2),
                "sos_diff_home": round(h_sos - a_sos, 2),
                "home_luck": round(h_luck, 4),
                "away_luck": round(a_luck, 4),
                "luck_diff_home": round(h_luck - a_luck, 4),
                "home_venue_hca": round(v_hca, 3),
                "home_ftr_hca": round(ftr_hca_v, 5),
                "altitude_home": is_alt,
                "home_season_games": h_sg,
                "away_season_games": a_sg,
                "min_season_games": min(h_sg, a_sg),
                "roster_prior_em_diff": round(h_rp_em - a_rp_em, 4),
                "roster_continuity_diff": round(h_ret - a_ret, 4),
                "roster_height_diff": round(h_ht - a_ht, 3),
                "roster_exp_diff": round(h_ex - a_ex, 3),
            }
        )
    else:
        eff_ridge = state.get("eff_ridge")
        eff_prefix = state.get("eff_prefix")
        if eff_ridge is not None and eff_prefix:
            row[f"{eff_prefix}_ridge_home"] = round(
                eff_ridge.league_avg_score + eff_ridge.offense.get(home, 0.0) + eff_ridge.defense.get(away, 0.0), 4
            )
            row[f"{eff_prefix}_ridge_away"] = round(
                eff_ridge.league_avg_score + eff_ridge.offense.get(away, 0.0) + eff_ridge.defense.get(home, 0.0), 4
            )
            row[f"{eff_prefix}_ridge_net_diff"] = round(
                eff_ridge.net_rating(home) - eff_ridge.net_rating(away), 4
            )
        else:
            for eff_p in ("epa", "ortg", "shots"):
                rk = f"{eff_p}_ridge_rating"
                if rk in h_snap and rk in a_snap:
                    row[f"{eff_p}_ridge_home"] = float(h_snap[rk])
                    row[f"{eff_p}_ridge_away"] = float(a_snap[rk])
                    row[f"{eff_p}_ridge_net_diff"] = float(h_snap[rk]) - float(a_snap[rk])
        if s == "NFL":
            dome_teams = {"ARI", "ATL", "DAL", "DET", "HOU", "IND", "LA", "LAC", "LV", "MIN", "NO"}
            ov = game_override or {}
            row["is_dome"] = int(ov["is_dome"]) if "is_dome" in ov else int(home in dome_teams)
            row["is_divisional"] = int(ov.get("is_divisional", 0))
            row["wind_mph"] = float(ov.get("wind_mph", 0.0 if row["is_dome"] else 6.0))
            row["temp_f"] = float(ov.get("temp_f", 70.0 if row["is_dome"] else 48.0))
            if "qb_value_pre" in h_snap and "qb_value_pre" in a_snap:
                row["home_qb_value_pre"] = float(h_snap["qb_value_pre"])
                row["away_qb_value_pre"] = float(a_snap["qb_value_pre"])
                row["qb_value_diff_home"] = float(h_snap["qb_value_pre"]) - float(a_snap["qb_value_pre"])
                row["home_qb_injury_delta"] = float(ov.get("home_qb_injury_delta", 0.0))
                row["away_qb_injury_delta"] = float(ov.get("away_qb_injury_delta", 0.0))
                qb_elo_ov = (row["home_qb_injury_delta"] - row["away_qb_injury_delta"]) * 750.0
                row["qb_elo_adj_home"] = round(float(np.clip(extra_home_elo + qb_elo_ov, -180.0, 180.0)), 2)
            cepa_r = state.get("clean_epa_ridge")
            if cepa_r is not None:
                row["clean_epa_ridge_net_diff"] = round(cepa_r.net_rating(home) - cepa_r.net_rating(away), 4)
            pepa_r = state.get("pass_epa_ridge")
            if pepa_r is not None:
                row["pass_epa_ridge_home"] = round(
                    pepa_r.league_avg_score + pepa_r.offense.get(home, 0.0) + pepa_r.defense.get(away, 0.0), 4
                )
                row["pass_epa_ridge_away"] = round(
                    pepa_r.league_avg_score + pepa_r.offense.get(away, 0.0) + pepa_r.defense.get(home, 0.0), 4
                )
                row["pass_epa_ridge_net_diff"] = round(pepa_r.net_rating(home) - pepa_r.net_rating(away), 4)
        elif s == "NBA":
            row["altitude_home"] = int(home in {"DEN", "UTA"})
            har = NBA_ARENA_GEO.get(home, (39.0, -95.0, -6, 500))
            last_loc = state.get("nba_last_loc") or {}
            road_st = state.get("nba_road_streak") or {}
            home_st = state.get("nba_home_streak") or {}
            apar = NBA_ARENA_GEO.get(last_loc.get(away, away), NBA_ARENA_GEO.get(away, (39.0, -95.0, -6, 500)))
            hpar = NBA_ARENA_GEO.get(last_loc.get(home, home), har)
            am = _haversine_miles(apar[0], apar[1], har[0], har[1]) / 1000.0
            hm = _haversine_miles(hpar[0], hpar[1], har[0], har[1]) / 1000.0
            a_east, h_east = max(0, har[2] - apar[2]), max(0, har[2] - hpar[2])
            a_abs, h_abs = abs(har[2] - apar[2]), abs(har[2] - hpar[2])
            row["travel_diff_home"] = round(am - hm, 4)
            row["tz_shift_edge_home"] = float(a_east - h_east) + 0.5 * float(a_abs - h_abs)
            row["away_road_trip_len"] = float(min(8, int(road_st.get(away, 0)) + 1))
            row["home_homestand_len"] = float(min(8, int(home_st.get(home, 0)) + 1))
            row["away_b2b_travel"] = round(float(a_b2b) * am, 4)
            sd_r = state.get("sd_ortg_ridge")
            if sd_r is not None:
                sd_h, sd_a = sd_r.project_scores(home, away, neutral_site=neutral_site)
                sd_net = sd_r.net_rating(home) - sd_r.net_rating(away)
                row["sd_ortg_ridge_home"] = round(sd_h, 3)
                row["sd_ortg_ridge_away"] = round(sd_a, 3)
                row["sd_ortg_ridge_net_diff"] = round(sd_net, 3)
            cur_r = state.get("cur_ortg_ridge")
            if cur_r is not None:
                row["cur_ortg_ridge_net_diff"] = round(cur_r.net_rating(home) - cur_r.net_rating(away), 3)
            elif "sd_ortg_ridge_net_diff" in row:
                row["cur_ortg_ridge_net_diff"] = row["sd_ortg_ridge_net_diff"]
            p_r = state.get("pace_ridge")
            if p_r is not None:
                row["pace_ridge_home"] = round(p_r.league_avg_score + p_r.offense.get(home, 0.0), 2)
                row["pace_ridge_away"] = round(p_r.league_avg_score + p_r.offense.get(away, 0.0), 2)
        elif s == "NHL":
            xg_r = state.get("xg_ridge")
            if xg_r is not None:
                xh, xa = xg_r.project_scores(home, away, neutral_site=neutral_site)
                row["xg_ridge_home"] = round(xh, 4)
                row["xg_ridge_away"] = round(xa, 4)
                row["xg_ridge_net_diff"] = round(xg_r.net_rating(home) - xg_r.net_rating(away), 4)
            xg5_r = state.get("xg5_ridge")
            if xg5_r is not None:
                row["xg5_ridge_net_diff"] = round(xg5_r.net_rating(home) - xg5_r.net_rating(away), 4)
            elif "xg_ridge_net_diff" in row:
                row["xg5_ridge_net_diff"] = row["xg_ridge_net_diff"]
        elif s == "NCAAF":
            h_prior_dts = [d for d in recent_dates.get(home, []) if d < ev_dt]
            a_prior_dts = [d for d in recent_dates.get(away, []) if d < ev_dt]
            h_rest_cfb = min(21.0, float((ev_dt - h_prior_dts[-1]).days)) if h_prior_dts else 7.0
            a_rest_cfb = min(21.0, float((ev_dt - a_prior_dts[-1]).days)) if a_prior_dts else 7.0
            row["home_rest_days"] = h_rest_cfb
            row["away_rest_days"] = a_rest_cfb
            row["rest_diff_home"] = h_rest_cfb - a_rest_cfb

            eff_neutral = bool(game_override["neutral_site"]) if (game_override and "neutral_site" in game_override) else neutral_site
            hca_elo = 0.0 if eff_neutral else float(config.get("elo", {}).get("home_advantage", 58.0))
            row["elo_diff_home"] = round((float(row["elo_home_pre"]) + hca_elo) - float(row["elo_away_pre"]), 4)

            h_ew = float(row.get("home_pts_diff_ewma", 0.0) or 0.0)
            a_ew = float(row.get("away_pts_diff_ewma", 0.0) or 0.0)
            h_sh = float(row.get("home_pts_diff_short", 0.0) or 0.0)
            a_sh = float(row.get("away_pts_diff_short", 0.0) or 0.0)
            h_pk = float(row.get("home_pyth_luck_pre", 0.0) or 0.0)
            a_pk = float(row.get("away_pyth_luck_pre", 0.0) or 0.0)
            row["pts_diff_ewma_edge_home"] = round(h_ew - a_ew, 6)
            row["short_diff_edge_home"] = round(h_sh - a_sh, 6)
            row["pyth_luck_diff_home"] = round(h_pk - a_pk, 6)

            # CFBD Preseason Structural Priors & Talent-Elo
            h_tal = float(h_snap.get("talent", 6.80) if pd.notna(h_snap.get("talent", 6.80)) else 6.80)
            a_tal = float(a_snap.get("talent", 6.80) if pd.notna(a_snap.get("talent", 6.80)) else 6.80)
            h_p4 = int(h_snap.get("is_p4", 0) or 0)
            a_p4 = int(a_snap.get("is_p4", 0) or 0)
            h_sp = float(h_snap.get("prior_sp", 0.0) if pd.notna(h_snap.get("prior_sp", 0.0)) else 0.0)
            a_sp = float(a_snap.get("prior_sp", 0.0) if pd.notna(a_snap.get("prior_sp", 0.0)) else 0.0)
            h_sp_off = float(h_snap.get("prior_sp_off", 27.0) if pd.notna(h_snap.get("prior_sp_off", 27.0)) else 27.0)
            a_sp_off = float(a_snap.get("prior_sp_off", 27.0) if pd.notna(a_snap.get("prior_sp_off", 27.0)) else 27.0)
            h_sp_def = float(h_snap.get("prior_sp_def", 27.0) if pd.notna(h_snap.get("prior_sp_def", 27.0)) else 27.0)
            a_sp_def = float(a_snap.get("prior_sp_def", 27.0) if pd.notna(a_snap.get("prior_sp_def", 27.0)) else 27.0)
            h_ret = float(h_snap.get("returning_ppa", 0.50) if pd.notna(h_snap.get("returning_ppa", 0.50)) else 0.50)
            a_ret = float(a_snap.get("returning_ppa", 0.50) if pd.notna(a_snap.get("returning_ppa", 0.50)) else 0.50)
            h_sgp = int(h_snap.get("season_games", 10) if pd.notna(h_snap.get("season_games", 10)) else 10)
            a_sgp = int(a_snap.get("season_games", 10) if pd.notna(a_snap.get("season_games", 10)) else 10)
            min_sgp = min(h_sgp, a_sgp)
            sp_decay = math.exp(-min_sgp / 8.0)

            row["home_talent"] = round(h_tal, 4)
            row["away_talent"] = round(a_tal, 4)
            row["talent_diff_home"] = round(h_tal - a_tal, 4)
            row["home_is_p4"] = h_p4
            row["away_is_p4"] = a_p4
            row["p4_diff_home"] = h_p4 - a_p4
            row["home_prior_sp"] = round(h_sp, 3)
            row["away_prior_sp"] = round(a_sp, 3)
            row["prior_sp_diff_home"] = round(h_sp - a_sp, 3)
            row["prior_sp_decayed_diff_home"] = round((h_sp - a_sp) * sp_decay, 3)
            row["prior_sp_off_diff_home"] = round(h_sp_off - a_sp_off, 3)
            row["prior_sp_def_diff_home"] = round(a_sp_def - h_sp_def, 3)
            row["home_returning_ppa"] = round(h_ret, 4)
            row["away_returning_ppa"] = round(a_ret, 4)
            row["returning_ppa_diff_home"] = round(h_ret - a_ret, 4)
            row["min_season_games"] = min_sgp

            hte_raw = h_snap.get("talent_elo_pre")
            ate_raw = a_snap.get("talent_elo_pre")
            hte = float(hte_raw) if (hte_raw is not None and pd.notna(hte_raw)) else float(row["elo_home_pre"])
            ate = float(ate_raw) if (ate_raw is not None and pd.notna(ate_raw)) else float(row["elo_away_pre"])
            tediff = (hte + hca_elo) - ate
            teprob = 1.0 / (1.0 + 10.0 ** (-tediff / 400.0))
            row["talent_elo_home_pre"] = round(hte, 2)
            row["talent_elo_away_pre"] = round(ate, 2)
            row["talent_elo_diff_home"] = round(tediff, 2)
            row["talent_elo_prob_home"] = round(teprob, 6)

            # CFBD Play-by-Play PPA EWMAs & Live Opponent-Adjusted Ridges
            h_po = float(h_snap.get("ppa_off_ewma", 0.05) if pd.notna(h_snap.get("ppa_off_ewma", 0.05)) else 0.05)
            h_pd = float(h_snap.get("ppa_def_ewma", 0.05) if pd.notna(h_snap.get("ppa_def_ewma", 0.05)) else 0.05)
            a_po = float(a_snap.get("ppa_off_ewma", 0.05) if pd.notna(a_snap.get("ppa_off_ewma", 0.05)) else 0.05)
            a_pd = float(a_snap.get("ppa_def_ewma", 0.05) if pd.notna(a_snap.get("ppa_def_ewma", 0.05)) else 0.05)
            h_pp = float(h_snap.get("pass_ppa_ewma", 0.05) if pd.notna(h_snap.get("pass_ppa_ewma", 0.05)) else 0.05)
            a_pp = float(a_snap.get("pass_ppa_ewma", 0.05) if pd.notna(a_snap.get("pass_ppa_ewma", 0.05)) else 0.05)
            h_rp = float(h_snap.get("rush_ppa_ewma", 0.05) if pd.notna(h_snap.get("rush_ppa_ewma", 0.05)) else 0.05)
            a_rp = float(a_snap.get("rush_ppa_ewma", 0.05) if pd.notna(a_snap.get("rush_ppa_ewma", 0.05)) else 0.05)
            row["home_ppa_off_ewma"] = round(h_po, 5)
            row["home_ppa_def_ewma"] = round(h_pd, 5)
            row["away_ppa_off_ewma"] = round(a_po, 5)
            row["away_ppa_def_ewma"] = round(a_pd, 5)
            row["ppa_net_ewma_diff_home"] = round((h_po - h_pd) - (a_po - a_pd), 5)
            row["pass_ppa_ewma_diff_home"] = round(h_pp - a_pp, 5)
            row["rush_ppa_ewma_diff_home"] = round(h_rp - a_rp, 5)

            cur_sr = state.get("cur_score_ridge")
            if cur_sr is not None and home in cur_sr.offense and away in cur_sr.offense:
                row["cur_ridge_net_diff"] = round(cur_sr.net_rating(home) - cur_sr.net_rating(away), 4)
            else:
                row["cur_ridge_net_diff"] = row["ridge_net_diff"]

            ppa_r = state.get("ppa_ridge")
            if ppa_r is not None:
                h_ppa_hca = 0.0 if eff_neutral else 0.5 * float(ppa_r.home_advantage_pts)
                prh = (
                    float(ppa_r.league_avg_score)
                    + float(ppa_r.offense.get(home, 0.0))
                    + float(ppa_r.defense.get(away, 0.0))
                    + h_ppa_hca
                )
                pra = (
                    float(ppa_r.league_avg_score)
                    + float(ppa_r.offense.get(away, 0.0))
                    + float(ppa_r.defense.get(home, 0.0))
                    - h_ppa_hca
                )
                row["ppa_ridge_home"] = round(prh, 5)
                row["ppa_ridge_away"] = round(pra, 5)
                row["ppa_ridge_net_diff"] = round(ppa_r.net_rating(home) - ppa_r.net_rating(away), 5)
            else:
                row["ppa_ridge_home"] = 0.08
                row["ppa_ridge_away"] = 0.08
                row["ppa_ridge_net_diff"] = 0.0

            pass_pr = state.get("pass_ppa_ridge")
            row["pass_ppa_ridge_net_diff"] = (
                round(pass_pr.net_rating(home) - pass_pr.net_rating(away), 5) if pass_pr is not None else 0.0
            )
            rush_pr = state.get("rush_ppa_ridge")
            row["rush_ppa_ridge_net_diff"] = (
                round(rush_pr.net_rating(home) - rush_pr.net_rating(away), 5) if rush_pr is not None else 0.0
            )

            ov_cfb = game_override or {}
            # Bowl season / CFP runs mid-December through January
            is_bowl_window = (ev_dt.month == 12 and ev_dt.day >= 13) or ev_dt.month == 1
            row["is_postseason"] = int(ov_cfb.get("is_postseason", 1 if is_bowl_window else 0))
            row["is_conference_game"] = int(ov_cfb.get("is_conference_game", 0))

    if game_override and "neutral_site" in game_override:
        row["neutral_site"] = int(bool(game_override["neutral_site"]))

    eval_df = pd.DataFrame([row])
    pred = ens.predict_frame(eval_df).iloc[0]
    drivers = ens.explain_single_row(eval_df, top_k=4)

    sim_cfg = config.get("simulation", {})
    n_sims = int(sim_cfg.get("n_sims", 25_000))
    ov_dict = game_override or {}
    h_adj = float(ov_dict.get("home_score_adj_pts", 0.0))
    a_adj = float(ov_dict.get("away_score_adj_pts", 0.0))
    has_score_adj = abs(h_adj) > 1e-6 or abs(a_adj) > 1e-6

    # Use OOS-fitted residual std when ensemble provides it, else config/default
    fit_team_std = getattr(ens, "sim_team_std", None)
    fit_corr = getattr(ens, "sim_score_corr", None)

    def _run_sport_sim(eh_v: float, ea_v: float, sp_lines: Sequence[float], tot_lines: Sequence[float], n_s: int, use_stoch: bool) -> dict[str, Any]:
        if s == "NCAAB":
            t_std = float(fit_team_std) if fit_team_std else float(sim_cfg.get("team_std_base", 10.6))
            s_corr = float(fit_corr) if fit_corr is not None else float(sim_cfg.get("score_corr", 0.22))
            return simulate_ncaab_game(
                eh_v,
                ea_v,
                projected_pace=proj_pace,
                std_home=t_std,
                std_away=t_std,
                pace_std=float(sim_cfg.get("pace_std", 3.4)),
                corr=s_corr,
                ot_scale=float(sim_cfg.get("ot_scale", 0.125)),
                spread_lines_home=sp_lines,
                total_lines=tot_lines,
                n_sims=n_s,
                seed=seed,
            )
        if s in {"NFL", "NCAAF"}:
            def_std = 11.8 if s == "NCAAF" else 9.9
            def_corr = 0.10 if s == "NCAAF" else 0.12
            def_df = 6.0 if s == "NCAAF" else 8.0
            t_std = float(fit_team_std) if fit_team_std else float(sim_cfg.get("team_std_base", def_std))
            s_corr = float(fit_corr) if fit_corr is not None else float(sim_cfg.get("score_corr", def_corr))
            df_t_val = sim_cfg.get("student_t_df", def_df)
            return simulate_nfl_game(
                eh_v,
                ea_v,
                std_home=t_std,
                std_away=t_std,
                corr=s_corr,
                spread_lines_home=sp_lines,
                total_lines=tot_lines,
                n_sims=n_s,
                seed=seed,
                df_t=float(df_t_val) if df_t_val else None,
            )
        if s == "NBA":
            t_std = float(fit_team_std) if fit_team_std else float(sim_cfg.get("team_std_base", 11.97))
            s_corr = float(fit_corr) if fit_corr is not None else float(sim_cfg.get("score_corr", 0.26))
            ex_h = float(ov_dict.get("home_injury_pts_std", 0.0)) if use_stoch else 0.0
            ex_a = float(ov_dict.get("away_injury_pts_std", 0.0)) if use_stoch else 0.0
            return simulate_nba_game(
                eh_v,
                ea_v,
                projected_pace=proj_pace,
                std_home=t_std,
                std_away=t_std,
                corr=s_corr,
                spread_lines_home=sp_lines,
                total_lines=tot_lines,
                n_sims=n_s,
                seed=seed,
                extra_std_home=ex_h,
                extra_std_away=ex_a,
            )
        # NHL
        return simulate_nhl_game(
            max(1.3, eh_v - 0.13),
            max(1.3, ea_v - 0.13),
            total_lines=tot_lines,
            puck_lines_home=sp_lines,
            n_sims=n_s,
            seed=seed,
            shared_log_sigma=float(sim_cfg.get("shared_log_sigma", 0.12)),
            home_goalie_mixture=ov_dict.get("home_goalie_mixture") if use_stoch else None,
            away_goalie_mixture=ov_dict.get("away_goalie_mixture") if use_stoch else None,
        )

    kp_proj: dict[str, float] | None = None
    proj_pace = 99.0 if s == "NBA" else 68.5
    if s == "NCAAB":
        base_h = max(38.0, float(pred["exp_home_score"]))
        base_a = max(38.0, float(pred["exp_away_score"]))
        proj_pace = 0.5 * (float(row["pace_ridge_home"]) + float(row["pace_ridge_away"]))

        # Optional KenPom / ESPN BPI Tempo-Free blend
        kp_map = state.get("kenpom_ratings") or {}
        kp_src = str(state.get("kenpom_source") or "")
        if home in kp_map and away in kp_map:
            kp_proj = project_kenpom_matchup(
                kp_map[home],
                kp_map[away],
                neutral_site=neutral_site,
                venue_hca_pts=float(row.get("home_venue_hca", 3.55)),
            )
            if kp_proj is not None:
                kp_w = float(config.get("external_anchors", {}).get("kenpom_blend_weight", 0.45))
                if kp_src == "ESPN_BPI":
                    kp_w = min(kp_w, 0.35)
                base_h = max(38.0, (1.0 - kp_w) * base_h + kp_w * kp_proj["kp_exp_home"])
                base_a = max(38.0, (1.0 - kp_w) * base_a + kp_w * kp_proj["kp_exp_away"])
                proj_pace = (1.0 - kp_w) * proj_pace + kp_w * kp_proj["kp_exp_tempo"]
        exp_h = max(38.0, base_h + h_adj)
        exp_a = max(38.0, base_a + a_adj)
    elif s in {"NFL", "NCAAF"}:
        base_h = max(6.0, float(pred["exp_home_score"]))
        base_a = max(6.0, float(pred["exp_away_score"]))
        exp_h = max(6.0, base_h + h_adj)
        exp_a = max(6.0, base_a + a_adj)
    elif s == "NBA":
        base_h = max(75.0, float(pred["exp_home_score"]))
        base_a = max(75.0, float(pred["exp_away_score"]))
        proj_pace = 0.5 * (float(row.get("home_pace_ewma", 99.0)) + float(row.get("away_pace_ewma", 99.0)))
        exp_h = max(75.0, base_h + h_adj)
        exp_a = max(75.0, base_a + a_adj)
    else:  # NHL
        base_h = max(1.4, float(pred["exp_home_score"]))
        base_a = max(1.4, float(pred["exp_away_score"]))
        exp_h = max(1.4, base_h + h_adj)
        exp_a = max(1.4, base_a + a_adj)

    sim = _run_sport_sim(exp_h, exp_a, spread_lines_home, total_lines, n_sims, use_stoch=True)

    # Apply OOS-calibrated temperature scaling to Spread/Total MC cover probabilities (curbs overconfidence)
    sp_temp = float(sim_cfg["spread_cal_temp"]) if "spread_cal_temp" in sim_cfg else float(getattr(ens, "spread_cal_temp", 1.0))
    tot_temp = float(sim_cfg["total_cal_temp"]) if "total_cal_temp" in sim_cfg else float(getattr(ens, "total_cal_temp", 1.0))
    if abs(sp_temp - 1.0) > 1e-4 and isinstance(sim.get("spreads"), dict):
        for sp_k, sp_v in sim["spreads"].items():
            raw_hc = float(sp_v["home_cover_no_push"])
            cal_hc = float(_sigmoid(sp_temp * _logit(np.array([raw_hc]))[0]))
            sp_v["home_cover_no_push"] = round(cal_hc, 5)
            sp_v["away_cover_no_push"] = round(1.0 - cal_hc, 5)
    if abs(tot_temp - 1.0) > 1e-4 and isinstance(sim.get("totals"), dict):
        for tk, tv in sim["totals"].items():
            raw_ov = float(tv["over_no_push"])
            cal_ov = float(_sigmoid(tot_temp * _logit(np.array([raw_ov]))[0]))
            tv["over_no_push"] = round(cal_ov, 5)
            tv["under_no_push"] = round(1.0 - cal_ov, 5)

    # Always preserve the calibrated ML ensemble (never discard it when h_adj/a_adj fires!)
    mc_w = float(config.get("ensemble", {}).get("mc_blend_weight", 0.35))
    base_ens_p = float(pred["prob_ensemble"])
    if kp_proj is not None:
        kp_w = float(config.get("external_anchors", {}).get("kenpom_blend_weight", 0.45))
        if state.get("kenpom_source") == "ESPN_BPI":
            kp_w = min(kp_w, 0.35)
        base_ens_p = float(
            _sigmoid((1.0 - kp_w) * _logit(np.array([base_ens_p]))[0] + kp_w * _logit(np.array([float(kp_proj["kp_prob_home"])]))[0])
        )

    p_mc_adj = float(np.clip(sim["home_win_prob"], 0.01, 0.99))
    ens_logit = float(_logit(np.array([base_ens_p]))[0])
    mc_logit = float(_logit(np.array([p_mc_adj]))[0])
    if has_score_adj:
        sim_base = _run_sport_sim(base_h, base_a, (), (), min(6_000, n_sims), use_stoch=False)
        p_mc_base = float(np.clip(sim_base["home_win_prob"], 0.01, 0.99))
        delta_logit = mc_logit - float(_logit(np.array([p_mc_base]))[0])
        ens_logit = ens_logit + delta_logit

    # Log-odds fusion matching model_lab.py:622 (exact train/serve parity)
    hyb_logit = (1.0 - mc_w) * ens_logit + mc_w * mc_logit
    hybrid_home = round(float(np.clip(_sigmoid(np.array([hyb_logit]))[0], 0.01, 0.99)), 5)

    # Pillar dispersion uncertainty (std across independent model pillars + GTD/goalie mixture uncertainty)
    pillars = [
        float(pred["prob_structural"]),
        float(pred["prob_linear"]),
        float(pred["prob_xgb"]),
        p_mc_adj,
    ]
    pillar_std = float(np.std(pillars))
    gtd_extra = 0.0
    if s == "NBA":
        gtd_pts = math.hypot(float(ov_dict.get("home_injury_pts_std", 0.0)), float(ov_dict.get("away_injury_pts_std", 0.0)))
        gtd_extra = min(0.04, gtd_pts * 0.008)
    elif s == "NHL":
        for gm_k in ("home_goalie_mixture", "away_goalie_mixture"):
            gm = ov_dict.get(gm_k)
            if isinstance(gm, dict):
                bp = float(gm.get("backup_prob", 0.0))
                diff_g = abs(float(gm.get("starter_gsax", 0.0)) - float(gm.get("backup_gsax", 0.0)))
                gtd_extra += math.sqrt(max(0.0, bp * (1.0 - bp))) * diff_g * 0.08
    model_uncertainty = round(float(np.clip(math.hypot(pillar_std, gtd_extra), 0.005, 0.15)), 4)

    return {
        "hybrid_home_prob": hybrid_home,
        "hybrid_away_prob": round(1.0 - hybrid_home, 5),
        "model_uncertainty": model_uncertainty,
        "pillar_probs": {
            "elo": round(float(pred["prob_structural"]), 4),
            "linear": round(float(pred["prob_linear"]), 4),
            "xgb": round(float(pred["prob_xgb"]), 4),
            "mc": round(p_mc_adj, 4),
        },
        "exp_home": round(exp_h, 2),
        "exp_away": round(exp_a, 2),
        "proj_margin_home": round(exp_h - exp_a, 2),
        "proj_total": round(exp_h + exp_a, 2),
        "elo_away": pre_elo["away_elo"],
        "elo_home": pre_elo["home_elo"],
        "rest_away": a_rest,
        "rest_home": h_rest,
        "ot_prob": float(sim.get("ot_rate", 0.0)),
        "kenpom_used": kp_proj is not None,
        "anchor_source": str(state.get("kenpom_source") or "") if kp_proj is not None else "",
        "kp_prob_home": kp_proj["kp_prob_home"] if kp_proj is not None else None,
        "override_applied": bool(game_override),
        "override_notes": str(ov_dict.get("notes", "")),
        "drivers": drivers,
        "simulation": sim,
    }


def _load_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _save_ledger(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """Atomically persist JSONL ledger under an exclusive file lock, preserving concurrent appends."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    try:
        import fcntl
    except Exception:
        fcntl = None  # type: ignore[assignment]

    with lock_path.open("a+", encoding="utf-8") as lf:
        if fcntl is not None:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            merged: list[dict[str, Any]] = list(records)
            by_id = {str(r.get("trade_id")): idx for idx, r in enumerate(merged) if r.get("trade_id")}
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        disk_rec = json.loads(line)
                    except Exception:
                        continue
                    tid = str(disk_rec.get("trade_id") or "")
                    if tid and tid not in by_id:
                        by_id[tid] = len(merged)
                        merged.append(disk_rec)
            tmp_path = path.with_suffix(path.suffix + ".tmp")
            tmp_path.write_text(
                "\n".join(json.dumps(r) for r in merged) + ("\n" if merged else ""),
                encoding="utf-8",
            )
            os.replace(tmp_path, path)
        finally:
            if fcntl is not None:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _fetch_pm_us_book_snapshot(
    client: PolymarketUS,
    slug: str,
    pause_s: float = 0.20,
) -> dict[str, Any]:
    """Public keyless BBO + L2 order-book microstructure snapshot on Polymarket US.

    Captures exact traded volume (`sharesTraded`), open interest (`openInterest`), last trade
    timestamp, level-1 immediate taker size (`*_top_ask_usd`), level-1 resting bid queue
    (`*_top_bid_usd`), top-3 bid/ask depth, and Order Book Imbalance (`book_obi`).
    """
    if pause_s > 0:
        time.sleep(pause_s)
    bbo = client.markets.bbo(slug).get("marketData", {})
    bb = (bbo.get("bestBid") or {}).get("value")
    ba = (bbo.get("bestAsk") or {}).get("value")
    cur_px_raw = (bbo.get("currentPx") or {}).get("value")
    yes_bid = float(bb) if bb is not None else None
    yes_ask = float(ba) if ba is not None else None
    ref_px = float(cur_px_raw) if cur_px_raw is not None else (
        0.5 * (yes_bid + yes_ask) if (yes_bid is not None and yes_ask is not None) else 0.5
    )
    shares_traded = float(bbo.get("sharesTraded") or 0.0) if bbo.get("sharesTraded") is not None else None
    oi_shares = float(bbo.get("openInterest") or 0.0) if bbo.get("openInterest") is not None else None
    last_ts = str((bbo.get("lastPriceSample") or {}).get("ts") or "") or None
    mkt_vol_usd = round(shares_traded * max(0.05, min(0.95, ref_px)), 2) if shares_traded is not None else None
    oi_usd = round(oi_shares * max(0.05, min(0.95, ref_px)), 2) if oi_shares is not None else None

    yes_ask_depth = 0.0
    no_ask_depth = 0.0
    yes_bid_depth = 0.0
    no_bid_depth = 0.0
    yes_top_ask_usd: float | None = None
    no_top_ask_usd: float | None = None
    yes_top_bid_usd: float | None = None
    no_top_bid_usd: float | None = None
    try:
        if pause_s > 0:
            time.sleep(pause_s)
        bk = client.markets.book(slug).get("marketData", {})
        offers = bk.get("offers") or []
        bids = bk.get("bids") or []
        for i, lv in enumerate(offers[:3]):
            px = float((lv.get("px") or {}).get("value") or 0.0)
            qty = float(lv.get("qty") or 0.0)
            y_ask_not = px * qty
            n_bid_not = max(0.0, 1.0 - px) * qty
            yes_ask_depth += y_ask_not
            no_bid_depth += n_bid_not
            if i == 0:
                yes_top_ask_usd = round(y_ask_not, 2)
                no_top_bid_usd = round(n_bid_not, 2)
        for i, lv in enumerate(bids[:3]):
            px = float((lv.get("px") or {}).get("value") or 0.0)
            qty = float(lv.get("qty") or 0.0)
            n_ask_not = max(0.0, 1.0 - px) * qty
            y_bid_not = px * qty
            no_ask_depth += n_ask_not
            yes_bid_depth += y_bid_not
            if i == 0:
                no_top_ask_usd = round(n_ask_not, 2)
                yes_top_bid_usd = round(y_bid_not, 2)
    except Exception:
        pass

    tot_y_depth = yes_bid_depth + yes_ask_depth
    book_obi = round((yes_bid_depth - yes_ask_depth) / tot_y_depth, 4) if tot_y_depth > 0 else 0.0
    return {
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "yes_ask_depth_usd": round(yes_ask_depth, 2),
        "no_ask_depth_usd": round(no_ask_depth, 2),
        "yes_bid_depth_usd": round(yes_bid_depth, 2),
        "no_bid_depth_usd": round(no_bid_depth, 2),
        "yes_top_ask_usd": yes_top_ask_usd,
        "no_top_ask_usd": no_top_ask_usd,
        "yes_top_bid_usd": yes_top_bid_usd,
        "no_top_bid_usd": no_top_bid_usd,
        "book_obi": book_obi,
        "shares_traded": round(shares_traded, 2) if shares_traded is not None else None,
        "market_volume_usd": mkt_vol_usd,
        "open_interest_shares": round(oi_shares, 2) if oi_shares is not None else None,
        "open_interest_usd": oi_usd,
        "last_trade_utc": last_ts,
    }


def _fetch_pm_us_bbo_and_depth(
    client: PolymarketUS,
    slug: str,
    pause_s: float = 0.20,
) -> tuple[float | None, float | None, float, float]:
    """Backward-compatible BBO & side-specific top-3 book depth lookup on Polymarket US."""
    snap = _fetch_pm_us_book_snapshot(client, slug, pause_s=pause_s)
    return snap["yes_bid"], snap["yes_ask"], snap["yes_ask_depth_usd"], snap["no_ask_depth_usd"]


def _compute_maker_bid(side_bid: float, side_ask: float, tick: float = 0.01) -> float:
    """Passive Maker limit bid: step 1 tick inside ask (or sit on best bid if 1-tick wide), 0% maker fee."""
    t = max(0.001, float(tick))
    improved = round(side_ask - t, 4)
    bid = max(side_bid, improved) if improved > side_bid else side_bid
    return round(min(side_ask - t, max(0.01, bid)), 4)


def run_paper_snapshot(
    sport: str,
    config_path: str | Path | None = None,
    ledger_path: Path | None = None,
    dates_filter: Sequence[str] | None = None,
    top_n: int = 15,
    max_events: int = 50,
    overrides_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run live read-only Polymarket US scan for one sport, enforce liquidity/main-line filters & log paper trades."""
    s = sport.strip().upper()
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_SPORT_CONFIGS[s]
    ldg_path = ledger_path if ledger_path is not None else default_ledger_path(s)
    overrides = load_game_overrides(overrides_path)

    cfg = load_model_config(cfg_path)
    pt = cfg.get("paper_trading", {})
    model_ver = str(cfg["model_version"])
    theta = float(pt.get("taker_fee_theta", DEFAULT_TAKER_FEE_THETA))
    blend_w = float(pt.get("market_blend_weight", 0.30))
    min_ev = float(pt.get("min_fee_adj_ev_pct", 2.0))
    min_edge_c = float(pt.get("min_edge_cents", 1.5))
    max_spread_c = float(pt.get("max_spread_cents", 5.0))
    main_min_p = float(pt.get("main_line_min_price", 0.28))
    main_max_p = float(pt.get("main_line_max_price", 0.72))
    ml_min_p = float(pt.get("ml_min_price", 0.15))
    ml_max_p = float(pt.get("ml_max_price", 0.85))
    min_depth_usd = float(pt.get("min_book_depth_usd", 400.0))
    max_gap_pct = float(pt.get("max_raw_disagreement_pct", 18.0 if s == "NCAAB" else 20.0))
    stake_check_inj = bool(pt.get("stake_check_injury", False))
    quarantined_mtypes = {str(x).strip().upper() for x in (pt.get("quarantined_market_types") or []) if str(x).strip()}
    quarantine_taker = bool(pt.get("quarantine_taker", False))
    max_abs_spread = float(pt["max_abs_spread"]) if pt.get("max_abs_spread") not in (None, "") else None
    bankroll = float(pt.get("default_bankroll_usd", 1000.0))
    k_mult = float(pt.get("kelly_fraction", 0.25))
    max_bet = float(pt.get("max_bet_pct", 0.03))
    max_exp = float(pt.get("max_slate_exposure", 0.15))

    cache_file = DEFAULT_CACHE_DIR / SPORT_CACHE_FILES[s]
    if not cache_file.exists():
        print(f"[Polymarket US {s}] Historical cache missing ({cache_file.name}); auto-fetching now...", flush=True)
        if s == "NFL":
            fetch_and_cache_nfl(force_refresh=False)
        elif s == "NBA":
            fetch_and_cache_nba(force_refresh=False)
        elif s == "NHL":
            fetch_and_cache_nhl(force_refresh=False)
        elif s == "NCAAB":
            fetch_and_cache_ncaab(force_refresh=False)
        elif s == "NCAAF":
            from betting_analyst.ncaaf_data import fetch_and_cache_ncaaf

            fetch_and_cache_ncaaf(force_refresh=False)
    if not cache_file.exists():
        raise FileNotFoundError(f"Historical dataset cache missing: {cache_file}. Refresh data first.")
    df_hist = pd.read_csv(cache_file)
    ens = ConfigurableEnsemble(cfg).fit(df_hist)
    state = _build_latest_sport_state(df_hist, s, cfg)
    known_teams = set(state["snaps"].keys())
    ncaab_matcher = build_team_matcher(sorted(known_teams)) if s == "NCAAB" else None
    ext_cfg = cfg.get("external_anchors", {})
    sharp_injury_gap_pct = float(ext_cfg.get("sharp_injury_gap_pct", 28.0 if s == "NCAAB" else 20.0))
    sharp_map, sharp_src = load_live_sharp_consensus(
        s,
        known_ncaab_teams=sorted(known_teams) if s in {"NCAAB", "NCAAF"} else None,
    )

    events = fetch_live_pm_us_events(s, dates_filter=dates_filter, max_events=max_events)
    pregame_intel = load_pregame_intel(s)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    anchor_tags: list[str] = []
    if s == "NCAAB" and state.get("kenpom_ratings"):
        kp_lbl = state.get("kenpom_source") or "KenPom"
        anchor_tags.append(f"{kp_lbl}={len(state['kenpom_ratings'])} teams")
    if sharp_map:
        anchor_tags.append(f"SharpConsensus={len(sharp_map)} games ({sharp_src})")
    if s == "NBA" and pregame_intel.get("nba_injuries"):
        anchor_tags.append(f"NBAInj={len(pregame_intel['nba_injuries'])} teams")
    elif s == "NHL" and pregame_intel.get("nhl_goalies"):
        n_conf = sum(1 for v in (pregame_intel.get("nhl_confirmed_starters") or {}).values() if float(v.get("prob", 0.0)) >= 0.70)
        anchor_tags.append(f"NHLGoalies={len(pregame_intel['nhl_goalies'])} teams ({n_conf} conf/likely)")
    elif s == "NFL":
        anchor_tags.append(f"NFLWeather+Inj={len(pregame_intel.get('nfl_injuries') or {})} teams")
    elif s == "NCAAF":
        n_wx = len(pregame_intel.get("ncaaf_weather") or {}) // 2
        n_opt = len(pregame_intel.get("ncaaf_bowl_optouts") or {})
        anchor_tags.append(f"NCAAFWeather={n_wx} games, BowlOptOuts={n_opt} teams")
    anchor_str = f" | Anchors: {', '.join(anchor_tags)}" if anchor_tags else ""
    print(f"\n[Polymarket US {s}] Model={model_ver} | Fetched {len(events)} live upcoming game events @ {now_utc}{anchor_str}")

    espn_neutral_pairs = fetch_espn_neutral_site_pairs(
        s,
        {_extract_event_date(ev) for ev in events if _extract_event_date(ev)},
        known_teams=known_teams,
    )

    def _detect_neutral_event(
        ev_obj: dict[str, Any],
        manual_ov_d: dict[str, Any] | None,
        event_date_str: str | None = None,
        away_name: str = "",
        home_name: str = "",
    ) -> bool:
        if manual_ov_d and "neutral_site" in manual_ov_d:
            return bool(manual_ov_d["neutral_site"])
        if ev_obj.get("neutralSite") or ev_obj.get("isNeutralSite"):
            return True
        if is_neutral_site_game(s, event_date_str, away_name, home_name, espn_neutral_pairs):
            return True
        txt = " ".join(
            str(ev_obj.get(k) or "") for k in ("title", "description", "slug", "subtitle")
        ).lower()
        for kw in ("neutral site", "neutral court", "invitational", "classic", "tournament", "championship", "london", "munich", "madrid", "mexico city", "super bowl"):
            if kw in txt:
                return True
        return False

    candidates: list[dict[str, Any]] = []
    full_slate_archive: list[dict[str, Any]] = []
    matched_games = 0
    unmatched: list[str] = []

    for idx, ev in enumerate(events):
        teams = _extract_event_teams(ev)
        if not teams:
            continue
        away_c = resolve_pm_us_team(s, teams[0], known_teams, ncaab_matcher=ncaab_matcher)
        home_c = resolve_pm_us_team(s, teams[1], known_teams, ncaab_matcher=ncaab_matcher)
        if not away_c or not home_c or away_c == home_c:
            unmatched.append(f"{teams[0]} vs {teams[1]}")
            continue
        matched_games += 1
        mkts = parse_pm_us_event_markets(ev, s, away_c, home_c)
        if not mkts:
            continue

        sp_home_lines = sorted({-float(m["line"]) for m in mkts if m["market_type"] == "SPREAD" and m["line"] is not None})
        tot_lines = sorted({float(m["line"]) for m in mkts if m["market_type"] == "TOTAL" and m["line"] is not None})

        manual_ov = _match_game_override(overrides, mkts[0]["event_slug"], away_c, home_c)
        is_neutral = _detect_neutral_event(ev, manual_ov, mkts[0].get("event_date"), away_c, home_c)
        ev_dt_ts = pd.Timestamp(mkts[0]["event_date"])
        h_rest_est, _, _, _ = _compute_schedule_fatigue(state["recent_dates"].get(home_c, []), ev_dt_ts)
        a_rest_est, _, _, _ = _compute_schedule_fatigue(state["recent_dates"].get(away_c, []), ev_dt_ts)
        game_ov = build_auto_game_override(
            sport=s,
            away_team=away_c,
            home_team=home_c,
            game_start_utc=mkts[0].get("start_time"),
            home_rest=float(h_rest_est),
            away_rest=float(a_rest_est),
            intel=pregame_intel,
            manual_override=manual_ov,
        ) or None
        proj = _project_sport_matchup(
            sport=s,
            away=away_c,
            home=home_c,
            event_date=mkts[0]["event_date"],
            neutral_site=is_neutral,
            df_hist=df_hist,
            ens=ens,
            state=state,
            config=cfg,
            spread_lines_home=sp_home_lines,
            total_lines=tot_lines,
            seed=1000 + idx,
            game_override=game_ov,
        )
        sim = proj["simulation"]
        drivers_txt = ", ".join(f"{d['feature']}({d['logit_contribution_home']:+.2f})" for d in proj["drivers"][:3])

        # Play the regular main line for SPREAD & TOTAL (closest to 50c midpoint -> deepest liquidity & Pinnacle match)
        main_line_by_mtype: dict[str, tuple[float, dict[str, Any]]] = {}
        for m in mkts:
            mt_check = m.get("market_type")
            if mt_check not in {"SPREAD", "TOTAL"}:
                continue
            sp_c = (m["yes_ask"] - m["yes_bid"]) * 100.0
            if sp_c > max_spread_c:
                continue
            mid_y = 0.5 * (m["yes_bid"] + m["yes_ask"])
            if not (main_min_p <= mid_y <= main_max_p):
                continue
            dist = abs(mid_y - 0.5) + (0.0 if (0.38 <= mid_y <= 0.62) else 1.0)
            prev_ml = main_line_by_mtype.get(mt_check)
            if prev_ml is None or dist < prev_ml[0]:
                main_line_by_mtype[mt_check] = (dist, m)
        allowed_main_slugs = {
            mt_k: str(mkt_v.get("market_slug") or "")
            for mt_k, (_, mkt_v) in main_line_by_mtype.items()
            if mkt_v.get("market_slug")
        }

        # Immutable point-in-time archive row for EVERY matched game (powers Full Projections Explorer + unbiased audits)
        ml_mkt = next((m for m in mkts if m["market_type"] == "ML"), None)
        sp_mkt = main_line_by_mtype["SPREAD"][1] if "SPREAD" in main_line_by_mtype else None
        tot_mkt = main_line_by_mtype["TOTAL"][1] if "TOTAL" in main_line_by_mtype else None
        sp_away_prob = None
        if sp_mkt and sp_mkt.get("line") is not None:
            sp_info_a = (sim.get("spreads") or {}).get(f"{-float(sp_mkt['line']):+.1f}")
            if sp_info_a:
                sp_away_prob = round(float(sp_info_a["away_cover_no_push"]), 4)
        tot_over_prob = None
        if tot_mkt and tot_mkt.get("line") is not None:
            tot_info_a = (sim.get("totals") or {}).get(f"{float(tot_mkt['line']):.1f}")
            if tot_info_a:
                tot_over_prob = round(float(tot_info_a["over_no_push"]), 4)

        ml_sharp = (
            lookup_sharp_market_prob(
                sharp_map, away_c, home_c, market_type="ML", side="NO", line=None, yes_is_home=False, event_date=mkts[0]["event_date"]
            )
            if sharp_map
            else None
        )
        full_slate_archive.append(
            {
                "as_of_utc": now_utc,
                "sport": s,
                "model_version": model_ver,
                "event_slug": mkts[0]["event_slug"],
                "event_date": mkts[0]["event_date"],
                "start_time": mkts[0].get("start_time"),
                "away_team": away_c,
                "home_team": home_c,
                "neutral_site": is_neutral,
                "model_home_prob": proj["hybrid_home_prob"],
                "model_uncertainty": proj.get("model_uncertainty"),
                "pillar_probs": proj.get("pillar_probs"),
                "exp_home": proj["exp_home"],
                "exp_away": proj["exp_away"],
                "margin_std": round(float(getattr(ens, "margin_std", 0.0) or 0.0), 3) or None,
                "total_std": round(float(getattr(ens, "total_std", 0.0) or 0.0), 3) or None,
                "ml_market_slug": ml_mkt["market_slug"] if ml_mkt else None,
                "pm_ml_yes_bid": ml_mkt["yes_bid"] if ml_mkt else None,
                "pm_ml_yes_ask": ml_mkt["yes_ask"] if ml_mkt else None,
                "sharp_home_prob": round(float(ml_sharp["sharp_prob"]), 4) if ml_sharp else None,
                "spread_market_slug": sp_mkt["market_slug"] if sp_mkt else None,
                "main_spread_away_line": sp_mkt["line"] if sp_mkt else None,
                "main_spread_yes_bid": sp_mkt["yes_bid"] if sp_mkt else None,
                "main_spread_yes_ask": sp_mkt["yes_ask"] if sp_mkt else None,
                "main_spread_away_prob": sp_away_prob,
                "total_market_slug": tot_mkt["market_slug"] if tot_mkt else None,
                "main_total_line": tot_mkt["line"] if tot_mkt else None,
                "main_total_yes_bid": tot_mkt["yes_bid"] if tot_mkt else None,
                "main_total_yes_ask": tot_mkt["yes_ask"] if tot_mkt else None,
                "main_total_over_prob": tot_over_prob,
                "drivers_summary": drivers_txt,
                "pregame_notes": proj.get("override_notes", ""),
            }
        )

        # Keep at most the single best regular-line candidate per (game, market_type)
        best_per_game_mtype: dict[str, dict[str, Any]] = {}

        for m in mkts:
            spread_c = (m["yes_ask"] - m["yes_bid"]) * 100.0
            if spread_c > max_spread_c:
                continue
            mid_yes = 0.5 * (m["yes_bid"] + m["yes_ask"])
            mt = m["market_type"]
            line = m["line"]
            if mt in {"SPREAD", "TOTAL"}:
                req_slug = allowed_main_slugs.get(mt)
                if not req_slug or str(m.get("market_slug") or "") != req_slug:
                    continue
            if mt == "SPREAD" and line is not None and max_abs_spread is not None and abs(float(line)) > max_abs_spread + 1e-9:
                continue

            if mt == "ML":
                raw_yes = proj["hybrid_away_prob"]
                yes_lbl, no_lbl = f"{away_c} ML (YES)", f"{home_c} ML (NO)"
            elif mt == "SPREAD" and line is not None:
                sp_key = f"{-line:+.1f}"
                sp_info = sim["spreads"].get(sp_key)
                if not sp_info:
                    continue
                raw_yes = float(sp_info["away_cover_no_push"])
                yes_lbl = f"{away_c} {line:+.1f} (YES)"
                no_lbl = f"{home_c} {-line:+.1f} (NO)"
            elif mt == "TOTAL" and line is not None:
                t_key = f"{line:.1f}"
                t_info = sim["totals"].get(t_key)
                if not t_info:
                    continue
                raw_yes = float(t_info["over_no_push"])
                yes_lbl = f"Over {line:.1f} (YES)"
                no_lbl = f"Under {line:.1f} (NO)"
            elif mt == "OT_PROP":
                raw_yes = float(proj["ot_prob"])
                yes_lbl, no_lbl = "Overtime YES", "Regulation NO"
            else:
                continue

            lo_px, hi_px = (main_min_p, main_max_p) if mt in {"SPREAD", "TOTAL"} else (ml_min_p, ml_max_p)

            for side, sel_lbl, side_bid, price_paid, mid_side, raw_p in (
                ("YES", yes_lbl, m["yes_bid"], m["yes_ask"], mid_yes, raw_yes),
                (
                    "NO",
                    no_lbl,
                    round(1.0 - m["yes_ask"], 4),
                    round(1.0 - m["yes_bid"], 4),
                    round(1.0 - mid_yes, 4),
                    round(1.0 - raw_yes, 5),
                ),
            ):
                if not (lo_px <= price_paid <= hi_px):
                    continue
                sharp_line = (-float(line) if (mt == "SPREAD" and line is not None) else line)
                sharp_info = (
                    lookup_sharp_market_prob(
                        sharp_map,
                        away_c,
                        home_c,
                        market_type=mt,
                        side=side,
                        line=sharp_line,
                        yes_is_home=False,
                        event_date=m["event_date"],
                    )
                    if sharp_map
                    else None
                )
                sharp_prob = float(sharp_info["sharp_prob"]) if sharp_info else None
                sharp_has_t1 = bool(sharp_info["has_tier1"]) if sharp_info else False
                # Anchor to Tier-1 sharp consensus (Pinnacle/Circa) when available, else PM US midpoint
                if sharp_prob is not None:
                    market_anchor = sharp_prob if sharp_has_t1 else (0.65 * sharp_prob + 0.35 * mid_side)
                else:
                    market_anchor = mid_side

                blended_p = blend_with_market(raw_p, market_anchor, model_weight=blend_w)
                ev_pct, fee_c = polymarket_us_fee_adj_ev_pct(blended_p, price_paid, theta=theta)
                edge_c = (blended_p - (price_paid + fee_c)) * 100.0
                if ev_pct < min_ev or edge_c < min_edge_c:
                    continue

                maker_bid = _compute_maker_bid(side_bid, price_paid, tick=m["tick"])
                maker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(blended_p, maker_bid, theta=0.0)
                raw_gap = abs(raw_p - mid_side) * 100.0
                sharp_gap = abs(raw_p - sharp_prob) * 100.0 if sharp_prob is not None else 0.0
                sharp_edge_c = round((sharp_prob - (price_paid + fee_c)) * 100.0, 2) if sharp_prob is not None else None
                min_prior_gp = min(
                    int((state.get("snaps") or {}).get(home_c, {}).get("prior_games", 0) or 0),
                    int((state.get("snaps") or {}).get(away_c, {}).get("prior_games", 0) or 0),
                )
                is_low_sample = s in {"NCAAF", "NCAAB"} and min_prior_gp < 5
                is_bowl_blind_gap = (
                    s == "NCAAF"
                    and raw_gap > 12.0
                    and not bool((game_ov or {}).get("has_bowl_optouts"))
                )
                is_injury_flag = (
                    (raw_gap > max_gap_pct)
                    or (sharp_prob is not None and sharp_gap > sharp_injury_gap_pct)
                    or is_low_sample
                    or is_bowl_blind_gap
                )
                quarantine_reason = ""
                if quarantine_taker:
                    quarantine_reason = f"{s} Taker quarantined (monitor-only; $0 stake)"
                elif mt in quarantined_mtypes:
                    quarantine_reason = f"{s} {mt} quarantined (monitor-only; $0 stake)"
                elif is_low_sample:
                    quarantine_reason = f"Low {s} sample ({min_prior_gp} prior games; FCS/unrated mismatch)"
                elif is_bowl_blind_gap:
                    quarantine_reason = f"Bowl game >12% gap ({raw_gap:.1f}%) without opt-out feed"
                elif is_injury_flag:
                    quarantine_reason = f"Raw model vs market/sharp gap ({raw_gap:.1f}%)"
                tier = (
                    "CHECK INJURY"
                    if (is_injury_flag or bool(quarantine_reason))
                    else ("A+ (Strong)" if ev_pct >= 6.0 else ("A (Solid)" if ev_pct >= 3.5 else "B (Lean)"))
                )

                cand = {
                    "trade_id": f"{model_ver}__{m['market_slug']}__{side}",
                    "model_version": model_ver,
                    "sport": s,
                    "snapshot_utc": now_utc,
                    "event_slug": m["event_slug"],
                    "event_date": m["event_date"],
                    "start_time": m["start_time"],
                    "market_slug": m["market_slug"],
                    "market_type": mt,
                    "line": line,
                    "away_team": away_c,
                    "home_team": home_c,
                    "neutral_site": is_neutral,
                    "side": side,
                    "selection": sel_lbl,
                    "yes_bid": m["yes_bid"],
                    "yes_ask": m["yes_ask"],
                    "spread_cents": round(spread_c, 2),
                    "price_paid": price_paid,
                    "fee_per_contract": fee_c,
                    "effective_cost": round(price_paid + fee_c, 4),
                    "maker_bid_price": maker_bid,
                    "maker_ev_pct": round(maker_ev_pct, 2),
                    "market_mid_prob": round(mid_side, 4),
                    "raw_model_prob": round(raw_p, 4),
                    "model_uncertainty": proj.get("model_uncertainty", 0.02),
                    "pillar_probs": proj.get("pillar_probs"),
                    "blended_prob": round(blended_p, 4),
                    "sharp_prob": round(sharp_prob, 4) if sharp_prob is not None else None,
                    "sharp_books": sharp_info["books"] if sharp_info else [],
                    "sharp_has_tier1": sharp_has_t1,
                    "sharp_edge_cents": sharp_edge_c,
                    "kenpom_used": bool(proj.get("kenpom_used", False)),
                    "anchor_source": str(proj.get("anchor_source") or ""),
                    "pregame_notes": str(proj.get("override_notes") or ""),
                    "edge_cents": round(edge_c, 2),
                    "fee_adj_ev_pct": round(ev_pct, 2),
                    "sim_away_score": proj["exp_away"],
                    "sim_home_score": proj["exp_home"],
                    "elo_away": proj["elo_away"],
                    "elo_home": proj["elo_home"],
                    "rest_away": proj["rest_away"],
                    "rest_home": proj["rest_home"],
                    "confidence_tier": tier,
                    "quarantine_reason": quarantine_reason or None,
                    "drivers_summary": drivers_txt,
                    "drivers": proj["drivers"],
                    "tick": m["tick"],
                    "status": "PENDING",
                }
                prev = best_per_game_mtype.get(mt)
                if prev is None or cand["fee_adj_ev_pct"] > prev["fee_adj_ev_pct"]:
                    best_per_game_mtype[mt] = cand

        candidates.extend(best_per_game_mtype.values())

    # Persist append-only full-slate point-in-time archive (all games, including non-bets)
    if full_slate_archive:
        try:
            snap_dir = PROJECT_ROOT / "data" / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_file = snap_dir / f"slate_snapshots_{now_utc[:10]}.jsonl"
            with snap_file.open("a", encoding="utf-8") as fh:
                for rec_s in full_slate_archive:
                    fh.write(json.dumps(rec_s) + "\n")
        except Exception:
            pass

    print(
        f"[Polymarket US {s}] Matched {matched_games}/{len(events)} games to cache"
        + (f" (unmatched: {unmatched[:4]})" if unmatched else "")
    )

    if not candidates:
        print(f"No Polymarket US {s} paper trades cleared main-line & fee-adjusted EV filters.")
        return []

    # Live keyless /bbo + side-specific /book liquidity verification
    candidates.sort(key=lambda c: (0 if c["confidence_tier"] != "CHECK INJURY" else 1, -c["fee_adj_ev_pct"]))
    client = PolymarketUS()
    verified: list[dict[str, Any]] = []
    skipped_thin = 0

    for c in candidates:
        try:
            bsnap = _fetch_pm_us_book_snapshot(client, c["market_slug"])
            bb, ba = bsnap["yes_bid"], bsnap["yes_ask"]
            is_yes = c["side"] == "YES"
            side_depth = bsnap["yes_ask_depth_usd"] if is_yes else bsnap["no_ask_depth_usd"]
            side_bid_depth = bsnap["yes_bid_depth_usd"] if is_yes else bsnap["no_bid_depth_usd"]
            top_ask_usd = bsnap["yes_top_ask_usd"] if is_yes else bsnap["no_top_ask_usd"]
            top_bid_usd = bsnap["yes_top_bid_usd"] if is_yes else bsnap["no_top_bid_usd"]
            c["top3_book_depth_usd"] = side_depth
            c["top3_bid_depth_usd"] = side_bid_depth
            c["top_ask_usd"] = top_ask_usd
            c["top_bid_usd"] = top_bid_usd
            c["book_obi"] = bsnap["book_obi"]
            c["shares_traded"] = bsnap["shares_traded"]
            c["market_volume_usd"] = bsnap["market_volume_usd"]
            c["open_interest_shares"] = bsnap["open_interest_shares"]
            c["open_interest_usd"] = bsnap["open_interest_usd"]
            c["last_trade_utc"] = bsnap["last_trade_utc"]
            if bb is not None and ba is not None and 0.02 <= bb < ba <= 0.98:
                c["yes_bid"] = round(bb, 4)
                c["yes_ask"] = round(ba, 4)
                live_spread_c = (ba - bb) * 100.0
                if live_spread_c > max_spread_c:
                    skipped_thin += 1
                    continue
                live_px = ba if is_yes else round(1.0 - bb, 4)
                live_bid = bb if is_yes else round(1.0 - ba, 4)
                live_mid = 0.5 * (bb + ba) if is_yes else round(1.0 - 0.5 * (bb + ba), 4)
                sp_p = c.get("sharp_prob")
                if sp_p is not None:
                    live_anchor = float(sp_p) if c.get("sharp_has_tier1") else (0.65 * float(sp_p) + 0.35 * live_mid)
                else:
                    live_anchor = live_mid
                blended_p = blend_with_market(c["raw_model_prob"], live_anchor, model_weight=blend_w)
                ev_pct, fee_c = polymarket_us_fee_adj_ev_pct(blended_p, live_px, theta=theta)
                edge_c = (blended_p - (live_px + fee_c)) * 100.0
                if ev_pct < min_ev or edge_c < min_edge_c:
                    continue
                maker_bid = _compute_maker_bid(live_bid, live_px, tick=c.get("tick", 0.01))
                maker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(blended_p, maker_bid, theta=0.0)
                c["side_bid"] = round(live_bid, 4)
                c["queue_ahead_usd"] = 0.0 if maker_bid > live_bid + 1e-6 else (top_bid_usd if top_bid_usd is not None else 0.0)
                c["spread_cents"] = round(live_spread_c, 2)
                c["price_paid"] = live_px
                c["fee_per_contract"] = fee_c
                c["effective_cost"] = round(live_px + fee_c, 4)
                c["maker_bid_price"] = maker_bid
                c["maker_ev_pct"] = round(maker_ev_pct, 2)
                c["market_mid_prob"] = round(live_mid, 4)
                c["blended_prob"] = round(blended_p, 4)
                c["edge_cents"] = round(edge_c, 2)
                c["fee_adj_ev_pct"] = round(ev_pct, 2)
                if sp_p is not None:
                    c["sharp_edge_cents"] = round((float(sp_p) - (live_px + fee_c)) * 100.0, 2)
            if min_depth_usd > 0 and side_depth < min_depth_usd:
                skipped_thin += 1
                continue
        except Exception:
            c["top3_book_depth_usd"] = None
        verified.append(c)

    if skipped_thin:
        print(f"[Liquidity Filter] Filtered out {skipped_thin} thin/wide-spread markets (<${min_depth_usd:.0f} top-3 depth or >{max_spread_c:.1f}c spread)")

    if not verified:
        print(f"No Polymarket US {s} candidates passed live /book liquidity verification.")
        return []

    verified.sort(key=lambda c: (0 if c["confidence_tier"] != "CHECK INJURY" else 1, -c["fee_adj_ev_pct"]))

    # Portfolio Kelly sizing (CHECK INJURY gets $0 stake when stake_check_injury is False)
    staked_candidates = [c for c in verified if stake_check_inj or c["confidence_tier"] != "CHECK INJURY"]
    game_counts: dict[str, int] = {}
    for c in staked_candidates:
        game_counts[c["event_slug"]] = game_counts.get(c["event_slug"], 0) + 1

    raw_k: list[float] = []
    for c in staked_candidates:
        k = polymarket_us_kelly(c["blended_prob"], c["price_paid"], theta=theta, fraction=k_mult)
        if game_counts[c["event_slug"]] > 1:
            k /= 1.0 + 0.35 * (game_counts[c["event_slug"]] - 1)
        raw_k.append(min(k, max_bet))
    tot_k = sum(raw_k)
    if tot_k > max_exp and tot_k > 0:
        raw_k = [x * (max_exp / tot_k) for x in raw_k]

    k_by_id = {c["trade_id"]: k for c, k in zip(staked_candidates, raw_k)}
    for c in verified:
        k = k_by_id.get(c["trade_id"], 0.0)
        stake = round(bankroll * k, 2)
        c["kelly_pct"] = round(k * 100.0, 2)
        c["paper_stake_usd"] = stake
        c["paper_contracts"] = round(stake / c["effective_cost"], 2) if (stake > 0 and c["effective_cost"] > 0) else 0.0
        c["maker_contracts"] = round(stake / c["maker_bid_price"], 2) if (stake > 0 and c["maker_bid_price"] > 0) else 0.0

    # Enforce strict pregame check immediately before append & never mutate original persisted records.
    existing = _load_ledger(ldg_path)
    existing_idx = {r["trade_id"]: idx for idx, r in enumerate(existing) if r.get("trade_id")}
    added = 0
    quarantined_late: list[dict[str, Any]] = []
    persist_now_dt = datetime.now(timezone.utc)
    persist_now_iso = persist_now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    for c in verified:
        st_dt = _parse_utc_iso(c.get("start_time"))
        if st_dt is None or persist_now_dt >= st_dt:
            q_copy = dict(c)
            q_copy["first_persisted_utc"] = persist_now_iso
            q_copy["qualification_status"] = "QUARANTINED"
            q_copy["exclusion_reasons"] = ["MISSING_START_TIME" if st_dt is None else "LATE_PERSISTENCE"]
            quarantined_late.append(q_copy)
            continue
        tid = c["trade_id"]
        if tid not in existing_idx:
            c.setdefault("first_persisted_utc", persist_now_iso)
            c.setdefault("qualification_status", "QUALIFIED_PREGAME")
            existing.append(c)
            existing_idx[tid] = len(existing) - 1
            added += 1
    if quarantined_late:
        try:
            q_path = ldg_path.parent / "quarantined_predictions.jsonl"
            q_path.parent.mkdir(parents=True, exist_ok=True)
            with q_path.open("a", encoding="utf-8") as qf:
                for qrec in quarantined_late:
                    qf.write(json.dumps(qrec, sort_keys=True) + "\n")
        except Exception:
            pass
    _save_ledger(ldg_path, existing)
    print(f"[Paper Ledger] Logged {added} new {s} paper trades (quarantined {len(quarantined_late)} late; total in ledger: {len(existing)}) -> {ldg_path}\n")
    print(format_paper_card(verified, top_n=top_n))
    return verified


def run_ncaab_paper_snapshot(
    config_path: str | Path = DEFAULT_SPORT_CONFIGS["NCAAB"],
    ledger_path: Path = DEFAULT_LEDGER_DIR / "ncaab_paper_ledger.jsonl",
    dates_filter: Sequence[str] | None = None,
    top_n: int = 20,
    max_events: int = 40,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper for NCAAB paper snapshot."""
    return run_paper_snapshot(
        sport="NCAAB",
        config_path=config_path,
        ledger_path=ledger_path,
        dates_filter=dates_filter,
        top_n=top_n,
        max_events=max_events,
    )


def format_paper_card(trades: Sequence[dict[str, Any]], top_n: int = 15) -> str:
    if not trades:
        return "No qualifying paper trades."
    lines = [
        f"{'TIER':<12} {'SPT':<5} {'MKT':<7} {'MATCHUP':<24} {'SELECTION':<22} {'PAY':>6} {'MKR':>6} {'FAIR':>6} {'EV%':>7} {'PAPER$':>7}",
        "-" * 116,
    ]
    for t in trades[:top_n]:
        mu = f"{t['away_team'][:10]} @ {t['home_team'][:10]}"
        mkr = float(t.get("maker_bid_price", t["price_paid"]))
        lines.append(
            f"{t['confidence_tier']:<12} {t['sport']:<5} {t['market_type']:<7} {mu:<24} {t['selection'][:22]:<22} "
            f"{t['price_paid']*100:>5.1f}c {mkr*100:>5.1f}c {t['blended_prob']*100:>5.1f}c "
            f"{t['fee_adj_ev_pct']:>+6.2f}% ${t['paper_stake_usd']:>6.2f}"
        )
        depth_txt = f"BookTop3: ${t['top3_book_depth_usd']:,.0f}" if t.get("top3_book_depth_usd") is not None else "Book: n/a"
        mkr_ev = f"MakerEV: {t['maker_ev_pct']:+.1f}%" if t.get("maker_ev_pct") is not None else ""
        badges: list[str] = []
        if t.get("kenpom_used"):
            badges.append("KenPom")
        if t.get("sharp_prob") is not None:
            badges.append(f"Sharp:{float(t['sharp_prob'])*100:.1f}c")
        badge_txt = f" | [{' + '.join(badges)}]" if badges else ""
        lines.append(
            f"   -> Sim: {t['sim_away_score']:.1f}-{t['sim_home_score']:.1f} | Elo {t['elo_away']:.0f}@{t['elo_home']:.0f} | "
            f"Drivers: {t['drivers_summary']} | {depth_txt} | {mkr_ev}{badge_txt} | slug={t['market_slug']}"
        )
    return "\n".join(lines)


def _parse_utc_iso(ts: Any) -> datetime | None:
    s = str(ts or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def capture_closing_prices(ledger_path: Path = DEFAULT_LEDGER_DIR / "ncaab_paper_ledger.jsonl") -> int:
    """Refresh live Polymarket US /bbo for pre-tipoff PENDING paper trades to record Closing Line Value (CLV)."""
    records = _load_ledger(ledger_path)
    if not records:
        print(f"No paper trades found in {ledger_path}.")
        return 0
    client = PolymarketUS()
    now_dt = datetime.now(timezone.utc)
    now_utc = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    updated = 0
    skipped_started = 0
    for r in records:
        if r.get("status") != "PENDING":
            continue
        start_dt = _parse_utc_iso(r.get("start_time"))
        if start_dt is not None and now_dt >= start_dt:
            skipped_started += 1
            continue
        try:
            bb, ba, _, _ = _fetch_pm_us_bbo_and_depth(client, r["market_slug"])
            if bb is None or ba is None:
                continue
            close_mid_yes = 0.5 * (bb + ba)
            close_mid_side = close_mid_yes if r["side"] == "YES" else (1.0 - close_mid_yes)
            clv_cents = (close_mid_side - float(r["effective_cost"])) * 100.0
            maker_bid = float(r.get("maker_bid_price", r["price_paid"]))
            maker_clv_cents = (close_mid_side - maker_bid) * 100.0
            r["closing_yes_bid"] = round(bb, 4)
            r["closing_yes_ask"] = round(ba, 4)
            r["closing_mid_prob"] = round(close_mid_side, 4)
            r["clv_cents"] = round(clv_cents, 2)
            r["maker_clv_cents"] = round(maker_clv_cents, 2)
            r["closing_captured_utc"] = now_utc
            updated += 1
        except Exception:
            continue
    _save_ledger(ledger_path, records)
    print(
        f"[CLV Capture] Updated pre-tipoff closing BBO for {updated} pending trades "
        f"(skipped {skipped_started} already started) ({ledger_path.name}) @ {now_utc}"
    )
    return updated


def _fetch_espn_nfl_recent_scores(
    days_back: int = 5,
    timeout_s: float = 8.0,
) -> dict[tuple[str, str, str], tuple[float, float, int]]:
    """Free keyless ESPN NFL scoreboard gap-fill for recent completed games (bridges 24h nflverse lag)."""
    import requests

    aliases = PM_US_PREFIX_ALIASES.get("NFL", {})
    out: dict[tuple[str, str, str], tuple[float, float, int]] = {}
    today_utc = datetime.now(timezone.utc).date()
    for d_off in range(0, max(1, int(days_back)) + 1):
        day = today_utc - timedelta(days=d_off)
        ymd = day.strftime("%Y%m%d")
        try:
            resp = requests.get(
                "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
                params={"dates": ymd},
                timeout=timeout_s,
            )
            if resp.status_code != 200:
                continue
            payload = resp.json() or {}
        except Exception:
            continue
        for ev in payload.get("events") or []:
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            st = comp.get("status") or {}
            st_type = st.get("type") or {}
            if not st_type.get("completed"):
                continue
            cs = comp.get("competitors") or []
            hm = next((c for c in cs if c.get("homeAway") == "home"), None)
            aw = next((c for c in cs if c.get("homeAway") == "away"), None)
            if not hm or not aw:
                continue
            try:
                h_sc = float(hm.get("score"))
                a_sc = float(aw.get("score"))
            except (TypeError, ValueError):
                continue
            raw_a = str((aw.get("team") or {}).get("abbreviation") or "").strip().upper()
            raw_h = str((hm.get("team") or {}).get("abbreviation") or "").strip().upper()
            if not raw_a or not raw_h:
                continue
            a_code = aliases.get(raw_a, raw_a)
            h_code = aliases.get(raw_h, raw_h)
            ev_dt_raw = str(ev.get("date") or "")[:10]
            g_date = ev_dt_raw if len(ev_dt_raw) == 10 else day.strftime("%Y-%m-%d")
            went_ot = 1 if int(st.get("period") or 4) > 4 else 0
            out[(g_date, a_code, h_code)] = (a_sc, h_sc, went_ot)
            # Also store query day key for late Sunday night UTC rollover games
            out[(day.strftime("%Y-%m-%d"), a_code, h_code)] = (a_sc, h_sc, went_ot)
    return out


def _load_score_lookup(
    sport: str,
    season: int = 2027,
    refresh_scores: bool = False,
) -> dict[tuple[str, str, str], tuple[float, float, int]]:
    """Return {(game_date, away_team, home_team): (away_score, home_score, went_ot)} for grading."""
    s = sport.strip().upper()
    lookup: dict[tuple[str, str, str], tuple[float, float, int]] = {}
    if s == "NCAAB":
        completed = fetch_raw_ncaab_season(season)
        for g in completed:
            lookup[(g["game_date"], g["away_team"], g["home_team"])] = (
                float(g["away_score"]),
                float(g["home_score"]),
                0,
            )
        return lookup

    if s == "NFL":
        df = fetch_and_cache_nfl(force_refresh=refresh_scores)
    elif s == "NBA":
        df = fetch_and_cache_nba(force_refresh=refresh_scores)
    elif s == "NHL":
        df = fetch_and_cache_nhl(force_refresh=refresh_scores)
    elif s == "NCAAF":
        from betting_analyst.ncaaf_data import fetch_and_cache_ncaaf

        df = fetch_and_cache_ncaaf(force_refresh=refresh_scores)
    else:
        return lookup

    for _, row in df.iterrows():
        went_ot = int(row["went_ot"]) if "went_ot" in df.columns and pd.notna(row["went_ot"]) else 0
        lookup[(str(row["game_date"]), str(row["away_team"]), str(row["home_team"]))] = (
            float(row["away_score"]),
            float(row["home_score"]),
            went_ot,
        )

    if s == "NFL":
        try:
            for k_espn, v_espn in _fetch_espn_nfl_recent_scores(days_back=5).items():
                if k_espn not in lookup:
                    lookup[k_espn] = v_espn
        except Exception:
            pass

    return lookup


def _lookup_game_result(
    lookup: dict[tuple[str, str, str], tuple[float, float, int]],
    event_date: str,
    away: str,
    home: str,
) -> tuple[float, float, int] | None:
    """Exact date lookup with +/-1 day tolerance and reversed neutral-site (home, away) swap fallback."""
    cand_dates = [event_date]
    try:
        dt = datetime.strptime(event_date, "%Y-%m-%d")
        for delta in (-1, 1):
            cand_dates.append((dt + timedelta(days=delta)).strftime("%Y-%m-%d"))
    except ValueError:
        pass

    for d_str in cand_dates:
        res = lookup.get((d_str, away, home))
        if res is not None:
            return res
    # Neutral-site / provider home-away ordering flip: swap scores back to (away, home) orientation
    for d_str in cand_dates:
        rev = lookup.get((d_str, home, away))
        if rev is not None:
            return (float(rev[1]), float(rev[0]), int(rev[2]))
    return None


def grade_paper_trades(
    ledger_path: Path = DEFAULT_LEDGER_DIR / "ncaab_paper_ledger.jsonl",
    sport: str | None = None,
    season: int = 2027,
    refresh_scores: bool = False,
) -> int:
    """Fetch completed scores and grade all settled PENDING paper trades (Taker & Maker PnL)."""
    records = _load_ledger(ledger_path)
    pending = [r for r in records if r.get("status") == "PENDING"]
    if not pending:
        print(f"No pending paper trades to grade in {ledger_path.name}.")
        return 0

    inferred_sport = (sport or str(pending[0].get("sport") or "NCAAB")).strip().upper()
    score_lookup = _load_score_lookup(inferred_sport, season=season, refresh_scores=refresh_scores)

    graded = 0
    for r in records:
        if r.get("status") != "PENDING":
            continue
        res = _lookup_game_result(score_lookup, r["event_date"], r["away_team"], r["home_team"])
        if res is None:
            continue
        a_s, h_s, went_ot = res
        mt = r["market_type"]
        side = r["side"]
        line = r.get("line")

        outcome: int | None = None
        if mt == "ML":
            yes_won = a_s > h_s
            outcome = int(yes_won if side == "YES" else (not yes_won))
        elif mt == "SPREAD" and line is not None:
            diff = (a_s - h_s) + float(line)
            if abs(diff) <= 1e-9:
                r["status"] = "PUSH"
                r["paper_pnl_usd"] = 0.0
                r["maker_paper_pnl_usd"] = 0.0
                graded += 1
                continue
            yes_won = diff > 0
            outcome = int(yes_won if side == "YES" else (not yes_won))
        elif mt == "TOTAL" and line is not None:
            diff = (a_s + h_s) - float(line)
            if abs(diff) <= 1e-9:
                r["status"] = "PUSH"
                r["paper_pnl_usd"] = 0.0
                r["maker_paper_pnl_usd"] = 0.0
                graded += 1
                continue
            yes_won = diff > 0
            outcome = int(yes_won if side == "YES" else (not yes_won))
        elif mt == "OT_PROP":
            yes_won = bool(went_ot)
            outcome = int(yes_won if side == "YES" else (not yes_won))

        if outcome is None:
            continue

        stake = float(r.get("paper_stake_usd", 0.0))
        contracts = float(r.get("paper_contracts", 0.0))
        pnl = (contracts * 1.0 - stake) if outcome == 1 else -stake

        maker_bid = float(r.get("maker_bid_price", r["price_paid"]))
        maker_c = float(r.get("maker_contracts", (stake / maker_bid) if (stake > 0 and maker_bid > 0) else 0.0))
        maker_pnl = (maker_c * 1.0 - stake) if outcome == 1 else -stake

        p_mod = float(np.clip(r["blended_prob"], 1e-4, 1.0 - 1e-4))
        r["actual_away_score"] = a_s
        r["actual_home_score"] = h_s
        r["actual_went_ot"] = went_ot
        r["actual_outcome"] = outcome
        r["status"] = "WON" if outcome == 1 else "LOST"
        r["paper_pnl_usd"] = round(pnl, 2)
        r["maker_paper_pnl_usd"] = round(maker_pnl, 2)
        r["brier"] = round((p_mod - outcome) ** 2, 5)
        r["log_loss"] = round(-(outcome * math.log(p_mod) + (1 - outcome) * math.log(1.0 - p_mod)), 5)
        graded += 1

    _save_ledger(ledger_path, records)
    print(f"[Grade] Graded {graded} completed {inferred_sport} paper trades in {ledger_path.name}.")
    return graded


def diagnose_paper_ledger(
    ledger_path: Path | Sequence[Path] = DEFAULT_LEDGER_DIR / "ncaab_paper_ledger.jsonl",
) -> str:
    """Produce a post-game error, Taker-vs-Maker PnL & CLV diagnosis across one or multiple ledgers."""
    paths = [ledger_path] if isinstance(ledger_path, (Path, str)) else list(ledger_path)
    records: list[dict[str, Any]] = []
    for p in paths:
        records.extend(_load_ledger(Path(p)))
    label_hdr = Path(paths[0]).name if len(paths) == 1 else f"ALL SPORTS ({len(paths)} ledgers)"

    if not records:
        return f"No paper trades logged yet ({label_hdr})."

    settled_all = [r for r in records if r.get("status") in {"WON", "LOST"}]
    quarantined_post_start = [
        r for r in settled_all
        if (
            (_parse_utc_iso(r.get("snapshot_utc")) is None)
            or (_parse_utc_iso(r.get("start_time")) is None)
            or (_parse_utc_iso(r.get("snapshot_utc")) >= _parse_utc_iso(r.get("start_time")))
        )
    ]
    settled = [r for r in settled_all if r not in quarantined_post_start]
    pending = [r for r in records if r.get("status") == "PENDING"]
    with_clv = [r for r in records if r.get("clv_cents") is not None]

    lines = [
        f"\nPOLYMARKET US PAPER-TRADING DIAGNOSIS ({label_hdr})",
        "=" * 96,
        f"Total logged: {len(records)} | Pending: {len(pending)} | Settled Pregame (W/L): {len(settled)} | Quarantined Post-Start/Missing-TS: {len(quarantined_post_start)} | With CLV: {len(with_clv)}",
    ]
    if with_clv:
        avg_clv = statistics.mean(float(r["clv_cents"]) for r in with_clv)
        pct_pos = 100.0 * sum(1 for r in with_clv if float(r["clv_cents"]) > 0) / len(with_clv)
        lines.append(f"Closing Line Value (Taker vs Close): Mean CLV = {avg_clv:+.2f}c | Beat Close = {pct_pos:.1f}%")

    if not settled:
        lines.append("No games have settled yet — run `capture-close` before tipoff and `grade` after games finish.")
        return "\n".join(lines)

    def _bucket_summary(label: str, items: list[dict[str, Any]]) -> str:
        staked = sum(float(x.get("paper_stake_usd", 0.0)) for x in items)
        pnl = sum(float(x.get("paper_pnl_usd", 0.0)) for x in items)
        mkr_pnl = sum(float(x.get("maker_paper_pnl_usd", x.get("paper_pnl_usd", 0.0))) for x in items)
        roi = (pnl / staked) * 100.0 if staked > 0 else 0.0
        mkr_roi = (mkr_pnl / staked) * 100.0 if staked > 0 else 0.0
        wr = 100.0 * sum(1 for x in items if x["status"] == "WON") / len(items)
        avg_p = 100.0 * statistics.mean(float(x["blended_prob"]) for x in items)
        brier = statistics.mean(float(x["brier"]) for x in items)
        clvs = [float(x["clv_cents"]) for x in items if x.get("clv_cents") is not None]
        clv_s = f"{statistics.mean(clvs):+.2f}c" if clvs else "n/a"
        return (
            f"  {label:<16} | N={len(items):>3d} | Win={wr:>5.1f}% (Exp {avg_p:>5.1f}%) | "
            f"Taker=${pnl:>+7.2f} ({roi:>+6.1f}%) | Maker=${mkr_pnl:>+7.2f} ({mkr_roi:>+6.1f}%) | "
            f"Brier={brier:.4f} | CLV={clv_s}"
        )

    sports_present = sorted({str(r.get("sport", "NCAAB")) for r in settled})
    if len(sports_present) > 1:
        lines.append("\nBy Sport:")
        for sp in sports_present:
            lines.append(_bucket_summary(sp, [r for r in settled if str(r.get("sport", "NCAAB")) == sp]))

    lines.append("\nBy Model Version:")
    for ver in sorted({str(r["model_version"]) for r in settled}):
        lines.append(_bucket_summary(ver, [r for r in settled if r["model_version"] == ver]))

    lines.append("\nBy Market Type:")
    for mt in ("ML", "SPREAD", "TOTAL", "OT_PROP"):
        sub = [r for r in settled if r["market_type"] == mt]
        if sub:
            lines.append(_bucket_summary(mt, sub))

    lines.append("\nBy Confidence Tier:")
    for tier in ("A+ (Strong)", "A (Solid)", "B (Lean)", "CHECK INJURY"):
        sub = [r for r in settled if r["confidence_tier"] == tier]
        if sub:
            lines.append(_bucket_summary(tier, sub))

    avg_pred = statistics.mean(float(r["blended_prob"]) for r in settled)
    avg_hit = statistics.mean(float(r["actual_outcome"]) for r in settled)
    lines.append("\nTuning Diagnosis:")
    if avg_pred - avg_hit > 0.03:
        lines.append(f"  - Model is overconfident by {(avg_pred - avg_hit)*100:+.1f}% -> LOWER `market_blend_weight` in configs/models/*.json.")
    elif avg_hit - avg_pred > 0.03:
        lines.append(f"  - Model is underconfident by {(avg_hit - avg_pred)*100:+.1f}% -> consider nudging `market_blend_weight` up slightly.")
    else:
        lines.append("  - Overall win-rate calibration is within +/-3% of predicted probability.")
    return "\n".join(lines)


def _resolve_sports_arg(sport_arg: str) -> list[str]:
    s = sport_arg.strip().upper()
    if s == "ALL":
        return list(SUPPORTED_SPORTS)
    if s not in SUPPORTED_SPORTS:
        raise ValueError(f"Invalid --sport '{sport_arg}'. Choose one of {SUPPORTED_SPORTS} or ALL.")
    return [s]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read-Only Multi-Sport Polymarket US Paper-Trading & CLV CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_snap = sub.add_parser("snapshot", help="Scan live Polymarket US games & log paper trades (zero orders).")
    p_snap.add_argument("--sport", type=str, default="ALL", help="NFL, NBA, NHL, NCAAB, or ALL")
    p_snap.add_argument("--config", type=str, default=None, help="Optional config JSON (single-sport mode only)")
    p_snap.add_argument("--ledger", type=str, default=None, help="Optional custom ledger path (single-sport mode only)")
    p_snap.add_argument("--date", nargs="*", default=None, help="Optional YYYY-MM-DD date filter(s).")
    p_snap.add_argument("--overrides", type=str, default=None, help="Optional JSON injury/QB/weather overrides file.")
    p_snap.add_argument("--top", type=int, default=15)

    p_close = sub.add_parser("capture-close", help="Capture Polymarket US closing BBO for pending paper trades.")
    p_close.add_argument("--sport", type=str, default="ALL", help="NFL, NBA, NHL, NCAAB, or ALL")
    p_close.add_argument("--ledger", type=str, default=None)

    p_grade = sub.add_parser("grade", help="Grade settled paper trades from completed scores.")
    p_grade.add_argument("--sport", type=str, default="ALL", help="NFL, NBA, NHL, NCAAB, or ALL")
    p_grade.add_argument("--ledger", type=str, default=None)
    p_grade.add_argument("--season", type=int, default=2027, help="NCAAB season year (default 2027)")
    p_grade.add_argument("--refresh-scores", action="store_true", help="Refresh NFL/NBA/NHL caches before grading")

    p_diag = sub.add_parser("diagnose", help="Print sport, model-version, market-type & Maker-vs-Taker diagnosis.")
    p_diag.add_argument("--sport", type=str, default="ALL", help="NFL, NBA, NHL, NCAAB, or ALL")
    p_diag.add_argument("--ledger", type=str, default=None)

    args = parser.parse_args(argv)
    sports = _resolve_sports_arg(args.sport)

    if args.cmd == "snapshot":
        for sp in sports:
            cfg_p = Path(args.config) if (args.config and len(sports) == 1) else DEFAULT_SPORT_CONFIGS[sp]
            ldg_p = Path(args.ledger) if (args.ledger and len(sports) == 1) else default_ledger_path(sp)
            run_paper_snapshot(
                sp,
                config_path=cfg_p,
                ledger_path=ldg_p,
                dates_filter=args.date,
                top_n=args.top,
                overrides_path=args.overrides,
            )
    elif args.cmd == "capture-close":
        if args.ledger and len(sports) == 1:
            capture_closing_prices(Path(args.ledger))
        else:
            for sp in sports:
                ldg_p = default_ledger_path(sp)
                if ldg_p.exists():
                    capture_closing_prices(ldg_p)
    elif args.cmd == "grade":
        if args.ledger and len(sports) == 1:
            grade_paper_trades(Path(args.ledger), sport=sports[0], season=args.season, refresh_scores=args.refresh_scores)
        else:
            for sp in sports:
                ldg_p = default_ledger_path(sp)
                if ldg_p.exists():
                    grade_paper_trades(ldg_p, sport=sp, season=args.season, refresh_scores=args.refresh_scores)
    elif args.cmd == "diagnose":
        if args.ledger and len(sports) == 1:
            print(diagnose_paper_ledger(Path(args.ledger)))
        else:
            paths = [default_ledger_path(sp) for sp in sports if default_ledger_path(sp).exists()]
            print(diagnose_paper_ledger(paths if paths else [default_ledger_path(sports[0])]))


if __name__ == "__main__":
    main()
