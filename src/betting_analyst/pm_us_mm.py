"""Institutional-Style Polymarket US Sports Market-Making Engine & Shadow Simulator.

STRICTLY READ-ONLY / DRY-RUN MODULE:
  - Uses ONLY public keyless `gateway.polymarket.us` market-data endpoints + local cached model/sharp data.
  - Imports ZERO order-creation or trading-key code, and NEVER places, modifies, or cancels any real order.
  - Designed for human-confirmed `$0`-fee Post-Only Maker quoting (via the dashboard preview modal) and
    24/7 queue-aware shadow fill + adverse-selection simulation.

Core Quantitative Components:
  1. Multi-Anchor Fair Value & Epistemic Uncertainty:
     Combines Pinnacle/sharp consensus (`book_edge_latest.json` / local Odds API cache), calibrated v4/v6
     prediction models (`data/paper_trades/*_paper_ledger.jsonl`), and depth-weighted order-book microprice.
  2. Adverse-Selection & Toxicity Shield (0–100):
     Penalizes pre-game lineup/injury cutoffs (<45m NBA/NHL/NCAAB, <90m NFL, live in-play), heavy
     one-sided order-book imbalance (OBI), anchor disagreement, and injury flags. Pulls quotes at >=70.
  3. Avellaneda-Stoikov Binary Event-Contract Quoter:
     - Reservation price with live account inventory skew + OBI drift adjustment:
         r = clip(p_fair - gamma * inv_ratio * sigma_eff + k_obi * obi, 0.02, 0.98)
     - Dynamic half-spread widening with uncertainty & toxicity.
     - Emits TWO strategy types simultaneously:
         * `TWO_SIDED_SPREAD`  — Market-neutral YES & NO `$0`-fee Maker quotes on wide-spread books
                                 (`yes_bid + no_bid <= 0.985`, locking >=1.5c–6c+ spread per round-trip).
         * `DIRECTIONAL_MAKER` — Skewed +EV front-of-queue (`bestBid + tick`) or queue-joining Maker bids
                                 anchored to sharp/model fair value with queue-ahead depth estimates.
  4. Multi-Universe Rate-Limit-Safe Scanner:
     Covers (a) Core 4-Sport Games & Wide Alt Lines, (b) NFL Player Props, and (c) NFL Futures & Awards.
     Pre-filters from paginated `/v1/events` BBO quotes first, then enriches only top candidates via `/book`
     with polite `0.30s` pacing so Cloudflare 1015 rate limits are never triggered.
  5. Queue-Aware Shadow MM Simulator (`data/mm/shadow_mm_ledger.jsonl`):
     Tracks virtual resting Maker orders across ticks with conservative crossing/queue-fill rules,
     auto-cancels toxic/stale quotes, and measures Spread Captured vs. Adverse-Selection Markout & PnL.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any, Mapping, Sequence

import requests

from betting_analyst.pm_us_paper import (
    DEFAULT_LEDGER_DIR,
    DEFAULT_TAKER_FEE_THETA,
    GATEWAY_BASE,
    SPORT_SERIES_MAP,
    SUPPORTED_SPORTS,
    _DATE_SUFFIX_RE,
    _extract_event_date,
    polymarket_us_fee_adj_ev_pct,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MM_DIR = PROJECT_ROOT / "data" / "mm"
DEFAULT_MM_QUOTES_PATH = DEFAULT_MM_DIR / "mm_quotes_latest.json"
DEFAULT_SHADOW_LEDGER_PATH = DEFAULT_MM_DIR / "shadow_mm_ledger.jsonl"
DEFAULT_SHADOW_SUMMARY_PATH = DEFAULT_MM_DIR / "shadow_mm_summary.json"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "data" / "reports"

# Pre-game toxicity cutoffs (minutes before scheduled start where informed lineup/injury flow spikes)
PREGAME_HARD_CUTOFF_MIN: dict[str, float] = {
    "NFL": 90.0,
    "NFL_PROPS": 90.0,
    "NBA": 45.0,
    "NHL": 45.0,
    "NCAAB": 45.0,
    "NFL_FUTURES": 0.0,
}

PREGAME_WARN_WINDOW_MIN: dict[str, float] = {
    "NFL": 180.0,
    "NFL_PROPS": 180.0,
    "NBA": 120.0,
    "NHL": 120.0,
    "NCAAB": 120.0,
    "NFL_FUTURES": 0.0,
}

# Target NFL futures & awards slugs / prefixes worth scanning for wide-spread market making
FUTURES_PRIORITY_TOKENS: tuple[str, ...] = (
    "champ",
    "nfcchamp",
    "afcchamp",
    "nfcnorth",
    "nfcsouth",
    "nfceast",
    "nfcwest",
    "afcnorth",
    "afcsouth",
    "afceast",
    "afcwest",
    "mvp",
    "coty",
    "opoy",
    "dpoy",
    "oroy",
    "droy",
    "cbpoty",
    "1seed",
    "playoff",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_utc(raw: str | None) -> datetime | None:
    txt = str(raw or "").strip()
    if not txt:
        return None
    try:
        dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _quote_float(q: Any) -> float | None:
    if q is None:
        return None
    if isinstance(q, dict):
        q = q.get("value")
    try:
        v = float(q)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _logit(p: float) -> float:
    pc = _clip(p, 0.005, 0.995)
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


# ---------------------------------------------------------------------------
# 1. Exact Decimal Tick Math (Polymarket US tick sizes: 0.01, 0.005, 0.0025, 0.001)
# ---------------------------------------------------------------------------
def normalize_tick(tick: float | Decimal | str | None) -> Decimal:
    try:
        d = Decimal(str(tick if tick not in (None, "", 0) else "0.01"))
        if d <= Decimal("0") or d > Decimal("0.10"):
            return Decimal("0.01")
        return d.normalize()
    except Exception:
        return Decimal("0.01")


def floor_to_tick(price: float | Decimal, tick: float | Decimal = Decimal("0.01")) -> Decimal:
    t = normalize_tick(tick)
    p = Decimal(str(price))
    steps = (p / t).to_integral_value(rounding=ROUND_FLOOR)
    val = steps * t
    return max(t, min(Decimal("1") - t, val))


def ceil_to_tick(price: float | Decimal, tick: float | Decimal = Decimal("0.01")) -> Decimal:
    t = normalize_tick(tick)
    p = Decimal(str(price))
    steps = (p / t).to_integral_value(rounding=ROUND_CEILING)
    val = steps * t
    return max(t, min(Decimal("1") - t, val))


def format_tick_price(price: float | Decimal, tick: float | Decimal = Decimal("0.01")) -> str:
    t = normalize_tick(tick)
    exp = max(2, -t.as_tuple().exponent)
    q = Decimal(str(price)).quantize(Decimal("1." + "0" * exp))
    txt = f"{q:.{exp}f}"
    # Keep at least 2 decimals, strip unnecessary trailing zeros beyond 2 decimals
    if exp > 2:
        while len(txt.split(".")[1]) > 2 and txt.endswith("0"):
            txt = txt[:-1]
    return txt


# ---------------------------------------------------------------------------
# 2. Multi-Anchor Fair Value, Uncertainty & Toxicity Shield
# ---------------------------------------------------------------------------
def compute_mm_fair_value(
    *,
    yes_bid: float,
    yes_ask: float,
    sharp_prob_yes: float | None = None,
    has_pinnacle: bool = False,
    model_prob_yes: float | None = None,
    model_sd: float | None = None,
    microprice_yes: float | None = None,
    futures_coherent_yes: float | None = None,
    book_dispersion: float = 0.0,
) -> dict[str, Any]:
    """Compute precision-weighted composite YES fair probability & epistemic uncertainty (`sigma_fair`)."""
    pm_mid = _clip(0.5 * (yes_bid + yes_ask), 0.01, 0.99)
    spread = max(0.0, yes_ask - yes_bid)
    mkt_anchor = (
        _clip(0.5 * pm_mid + 0.5 * float(microprice_yes), 0.01, 0.99)
        if microprice_yes is not None
        else pm_mid
    )

    has_sharp = sharp_prob_yes is not None and 0.01 <= float(sharp_prob_yes) <= 0.99
    has_model = model_prob_yes is not None and 0.01 <= float(model_prob_yes) <= 0.99
    has_coherent = futures_coherent_yes is not None and 0.01 <= float(futures_coherent_yes) <= 0.99
    disp = max(0.0, float(book_dispersion))

    disagreement = 0.0
    anchor_source = "PM_MICROPRICE"

    if has_sharp and has_model:
        sp = _clip(float(sharp_prob_yes), 0.01, 0.99)
        mp = _clip(float(model_prob_yes), 0.01, 0.99)
        # Market-referenced base + controlled model residual (alpha = 0.30 Pinnacle / 0.35 Sharp)
        w_s, w_m, w_pm = (0.60, 0.30, 0.10) if has_pinnacle else (0.50, 0.35, 0.15)
        fair_yes = _sigmoid(w_s * _logit(sp) + w_m * _logit(mp) + w_pm * _logit(mkt_anchor))
        disagreement = abs(sp - mp)
        sd_base = float(model_sd) if (model_sd is not None and model_sd > 0) else 0.025
        sigma_fair = _clip(math.hypot(sd_base * 0.70, 0.45 * disagreement) + 0.20 * spread + 0.35 * disp, 0.012, 0.16)
        anchor_source = "PINNACLE+MODEL" if has_pinnacle else "SHARP+MODEL"
    elif has_sharp:
        sp = _clip(float(sharp_prob_yes), 0.01, 0.99)
        w_s = 0.85 if has_pinnacle else 0.75
        fair_yes = _sigmoid(w_s * _logit(sp) + (1.0 - w_s) * _logit(mkt_anchor))
        disagreement = abs(sp - pm_mid)
        sigma_fair = _clip(0.014 + 0.35 * disagreement + 0.25 * spread + 0.40 * disp, 0.012, 0.15)
        anchor_source = "PINNACLE" if has_pinnacle else "SHARP_CONSENSUS"
    elif has_model:
        mp = _clip(float(model_prob_yes), 0.01, 0.99)
        fair_yes = _sigmoid(0.55 * _logit(mp) + 0.45 * _logit(mkt_anchor))
        disagreement = abs(mp - pm_mid)
        sd_base = float(model_sd) if (model_sd is not None and model_sd > 0) else 0.032
        sigma_fair = _clip(math.hypot(sd_base, 0.40 * disagreement) + 0.20 * spread, 0.018, 0.15)
        anchor_source = "MODEL+PM"
    elif has_coherent:
        cp = _clip(float(futures_coherent_yes), 0.01, 0.99)
        fair_yes = _sigmoid(0.65 * _logit(cp) + 0.35 * _logit(mkt_anchor))
        disagreement = abs(cp - pm_mid)
        sigma_fair = _clip(max(0.015, 0.45 * spread + 0.30 * disagreement), 0.015, 0.12)
        anchor_source = "FUTURES_COHERENT"
    else:
        fair_yes = mkt_anchor
        sigma_fair = _clip(max(0.015, 0.50 * spread), 0.015, 0.12)
        anchor_source = "PM_MICROPRICE" if microprice_yes is not None else "PM_MID"

    return {
        "p_fair_yes": round(float(_clip(fair_yes, 0.015, 0.985)), 4),
        "p_fair_no": round(float(_clip(1.0 - fair_yes, 0.015, 0.985)), 4),
        "pm_mid_yes": round(pm_mid, 4),
        "microprice_yes": round(float(microprice_yes), 4) if microprice_yes is not None else None,
        "futures_coherent_yes": round(float(futures_coherent_yes), 4) if has_coherent else None,
        "sigma_fair": round(float(sigma_fair), 4),
        "anchor_source": anchor_source,
        "has_external_anchor": bool(has_sharp or has_model or has_coherent),
        "anchor_disagreement": round(float(disagreement), 4),
    }


def compute_toxicity_score(
    *,
    sport_group: str,
    minutes_to_start: float | None,
    obi: float = 0.0,
    anchor_disagreement: float = 0.0,
    injury_flagged: bool = False,
    spread_cents: float = 1.0,
    book_depth_usd: float | None = None,
    book_dispersion: float = 0.0,
    feed_age_min: float | None = None,
    line_gap_vs_consensus: float = 0.0,
) -> dict[str, Any]:
    """Compute institutional adverse-selection Toxicity Score (0–100) and human-readable reasons.

    Includes cross-book dispersion, stale-feed age, and consensus line-gap guards:
      - `< 40`  : SAFE (green)
      - `40-69` : CAUTION (amber — half-spread widens automatically)
      - `>= 70` : TOXIC / PULL (red — never quotes in shadow book; pull resting orders!)
    """
    sg = str(sport_group or "NBA").strip().upper()
    hard_cut = PREGAME_HARD_CUTOFF_MIN.get(sg, 45.0)
    warn_win = PREGAME_WARN_WINDOW_MIN.get(sg, 120.0)

    score = 0.0
    reasons: list[str] = []

    # 1. Time-to-start / live in-play toxicity
    if sg != "NFL_FUTURES" and minutes_to_start is not None:
        if minutes_to_start <= 0.0:
            score += 60.0
            reasons.append("LIVE_IN_PLAY")
        elif hard_cut > 0 and minutes_to_start < hard_cut:
            score += 42.0
            reasons.append(f"PREGAME_CUTOFF (<{int(hard_cut)}m)")
        elif warn_win > 0 and minutes_to_start < warn_win:
            score += 14.0
            reasons.append(f"NEAR_START ({int(minutes_to_start)}m)")

    # 2. Order-book imbalance (one-sided wall / steam pressure)
    abs_obi = abs(float(obi))
    if abs_obi >= 0.80:
        score += 24.0
        reasons.append(f"EXTREME_OBI ({obi:+.2f})")
    elif abs_obi >= 0.60:
        score += 14.0
        reasons.append(f"HIGH_OBI ({obi:+.2f})")

    # 3. Anchor disagreement / sharp-vs-PM dislocation
    if anchor_disagreement >= 0.10:
        score += 24.0
        reasons.append(f"LARGE_GAP ({anchor_disagreement*100:.1f}c)")
    elif anchor_disagreement >= 0.06:
        score += 12.0
        reasons.append(f"MOD_GAP ({anchor_disagreement*100:.1f}c)")

    # 4. Cross-book dispersion & stale reference feed gate
    disp = float(book_dispersion or 0.0)
    if disp >= 0.06:
        score += 22.0
        reasons.append(f"HIGH_BOOK_DISP ({disp*100:.1f}%)")
    elif disp >= 0.04:
        score += 12.0
        reasons.append(f"MOD_BOOK_DISP ({disp*100:.1f}%)")

    if feed_age_min is not None and feed_age_min >= 90.0:
        score += 24.0
        reasons.append(f"STALE_FEED ({int(feed_age_min)}m)")
    elif feed_age_min is not None and feed_age_min >= 45.0:
        score += 10.0
        reasons.append(f"AGING_FEED ({int(feed_age_min)}m)")

    if float(line_gap_vs_consensus or 0.0) >= 1.0:
        score += 30.0
        reasons.append(f"OFF_CONSENSUS_LINE ({line_gap_vs_consensus:.1f}pt)")

    # 5. Injury / lineup uncertainty flag
    if injury_flagged:
        score += 28.0
        reasons.append("INJURY_FLAG")

    # 6. Ultra-thin or broken book
    if book_depth_usd is not None and book_depth_usd < 100.0:
        score += 14.0
        reasons.append(f"THIN_BOOK (${book_depth_usd:.0f})")
    if spread_cents > 12.0:
        score += 12.0
        reasons.append(f"WIDE_ILLIQUID ({spread_cents:.1f}c)")

    score_i = int(round(_clip(score, 0.0, 100.0)))
    if score_i >= 70:
        status = "TOXIC"
    elif score_i >= 40:
        status = "CAUTION"
    else:
        status = "SAFE"

    return {
        "toxicity_score": score_i,
        "toxicity_status": status,
        "toxicity_reasons": reasons,
        "pull_quotes": score_i >= 70,
    }


# ---------------------------------------------------------------------------
# 3. Avellaneda-Stoikov Binary Event-Contract Quoter (with Correlated Risk + 2-Level Ladder)
# ---------------------------------------------------------------------------
def _build_two_level_ladder(
    q_l1: Decimal,
    tick: Decimal,
    r_side: float,
    max_post: Decimal,
) -> list[dict[str, Any]]:
    """Build 2-level institutional liquidity ladder: Q(d) = Q_0 exp(k*d) -> 25% L1 (touch) / 75% L2 (1–2 ticks deeper)."""
    t = normalize_tick(tick)
    l1 = min(max_post, max(t, q_l1))
    # Place L2 1 tick deeper (or 2 ticks deeper on ultra-fine sub-cent ticks)
    step = (Decimal("2") * t) if t <= Decimal("0.005") else t
    l2 = max(t, l1 - step)
    if l2 >= l1:
        return [
            {
                "level": 1,
                "price": float(l1),
                "price_str": format_tick_price(l1, t),
                "weight_pct": 100,
                "edge_cents": round((r_side - float(l1)) * 100.0, 2),
            }
        ]
    return [
        {
            "level": 1,
            "price": float(l1),
            "price_str": format_tick_price(l1, t),
            "weight_pct": 25,
            "edge_cents": round((r_side - float(l1)) * 100.0, 2),
        },
        {
            "level": 2,
            "price": float(l2),
            "price_str": format_tick_price(l2, t),
            "weight_pct": 75,
            "edge_cents": round((r_side - float(l2)) * 100.0, 2),
        },
    ]


def compute_avellaneda_stoikov_quotes(
    *,
    p_fair_yes: float,
    sigma_fair: float,
    yes_bid: float,
    yes_ask: float,
    tick: float | Decimal = Decimal("0.01"),
    toxicity_score: int = 0,
    obi: float = 0.0,
    net_yes_usd: float = 0.0,
    correlated_yes_usd: float = 0.0,
    max_inventory_usd: float = 250.0,
    max_correlated_usd: float = 1000.0,
    gamma: float = 1.25,
    lambda_corr: float = 0.75,
    base_half_spread: float = 0.008,
    book_dispersion: float = 0.0,
    has_external_anchor: bool = True,
    yes_top_bid_usd: float | None = None,
    no_top_bid_usd: float | None = None,
    min_two_sided_capture_cents: float = 1.5,
    min_directional_ev_pct: float = 2.0,
    min_directional_edge_cents: float = 1.2,
    max_two_sided_queue_ahead_usd: float = 1500.0,
    min_uncrowded_two_sided_spread_cents: float = 3.0,
) -> dict[str, Any]:
    """Compute Avellaneda-Stoikov reservation price (with correlated factor skew), dynamic half-spread & 2-level Maker ladder.

    Formula:
      r_t = clip(p_fair - lambda_I * I_t * sigma - lambda_C * C_t * sigma + k_obi * OBI, 0.02, 0.98)
      h_t = max(tick, h_0 + 0.42 * sigma + 0.015 * tox_norm + 0.30 * book_dispersion)

    Includes Small-Bankroll Anti-Wall Queue Gate: blocks TWO_SIDED_SPREAD on tight 1c–2c books when
    queue ahead exceeds `max_two_sided_queue_ahead_usd` ($1,500), routing to +EV Directional Maker or
    uncrowded 3c–6c spreads instead.
    """
    t = normalize_tick(tick)
    t_f = float(t)
    yb = Decimal(str(round(yes_bid, 6)))
    ya = Decimal(str(round(yes_ask, 6)))
    no_bid_mkt = Decimal("1") - ya
    no_ask_mkt = Decimal("1") - yb
    spread_f = max(0.0, float(ya - yb))
    spread_ticks = int(round(spread_f / t_f)) if t_f > 0 else 1

    # --- A. Direct Inventory + Correlated Factor Skew + OBI Drift ---
    inv_cap = max(25.0, float(max_inventory_usd))
    corr_cap = max(100.0, float(max_correlated_usd))
    inv_ratio = _clip(float(net_yes_usd) / inv_cap, -2.0, 2.0)
    corr_ratio = _clip(float(correlated_yes_usd) / corr_cap, -2.5, 2.5)
    sigma_eff = max(float(sigma_fair), 0.035)

    inv_skew = _clip(float(gamma) * inv_ratio * sigma_eff, -0.045, 0.045)
    corr_skew = _clip(float(lambda_corr) * corr_ratio * sigma_eff, -0.045, 0.045)
    total_skew = _clip(inv_skew + corr_skew, -0.075, 0.075)
    obi_shift = _clip(0.008 * float(obi), -0.008, 0.008)

    r_yes = _clip(float(p_fair_yes) - total_skew + obi_shift, 0.02, 0.98)
    r_no = 1.0 - r_yes

    # --- B. Dynamic Optimal Half-Spread (widens with uncertainty, dispersion & toxicity) ---
    tox_norm = _clip(float(toxicity_score) / 100.0, 0.0, 1.0)
    disp = max(0.0, float(book_dispersion or 0.0))
    half_spread = max(t_f, float(base_half_spread) + 0.42 * float(sigma_fair) + 0.015 * tox_norm + 0.30 * disp)

    # Hard post-only ceilings (1 tick strictly inside opposing ask)
    max_yes_post = max(t, floor_to_tick(ya - t, t))
    max_no_post = max(t, floor_to_tick(no_ask_mkt - t, t))

    # --- C. Evaluate TWO_SIDED_SPREAD (Market-Neutral Quoting + 2-Level Ladder + Anti-Wall Gate) ---
    two_sided: dict[str, Any] | None = None
    wall_blocked = False
    wall_block_reason: str | None = None
    if spread_ticks >= 2 and toxicity_score < 70 and 0.06 <= r_yes <= 0.94:
        eff_hs = min(half_spread, max(t_f, 0.45 * spread_f))
        raw_q_yes = min(float(max_yes_post), r_yes - eff_hs)
        raw_q_no = min(float(max_no_post), r_no - eff_hs)

        penny_yes = yb + t
        penny_no = no_bid_mkt + t
        if penny_yes <= max_yes_post and float(penny_yes) <= r_yes - 0.5 * t_f:
            q_yes = max(floor_to_tick(raw_q_yes, t), penny_yes)
        else:
            q_yes = floor_to_tick(raw_q_yes, t)
        if penny_no <= max_no_post and float(penny_no) <= r_no - 0.5 * t_f:
            q_no = max(floor_to_tick(raw_q_no, t), penny_no)
        else:
            q_no = floor_to_tick(raw_q_no, t)

        q_yes = min(q_yes, max_yes_post)
        q_no = min(q_no, max_no_post)

        min_comp_yes = max(t, yb - Decimal("2") * t)
        min_comp_no = max(t, no_bid_mkt - Decimal("2") * t)
        if q_yes < min_comp_yes and min_comp_yes <= max_yes_post and float(min_comp_yes) <= r_yes:
            q_yes = min_comp_yes
        if q_no < min_comp_no and min_comp_no <= max_no_post and float(min_comp_no) <= r_no:
            q_no = min_comp_no

        combined = float(q_yes + q_no)
        capture_cents = round((1.0 - combined) * 100.0, 2)
        if capture_cents >= float(min_two_sided_capture_cents) and float(q_yes) <= r_yes + 0.012 and float(q_no) <= r_no + 0.012:
            yes_jumps = q_yes > yb
            no_jumps = q_no > no_bid_mkt
            yes_q_ahead = 0.0 if yes_jumps else (float(yes_top_bid_usd) if yes_top_bid_usd is not None else None)
            no_q_ahead = 0.0 if no_jumps else (float(no_top_bid_usd) if no_top_bid_usd is not None else None)
            max_q_ahead = max(yes_q_ahead or 0.0, no_q_ahead or 0.0)

            if spread_f * 100.0 < float(min_uncrowded_two_sided_spread_cents) and max_q_ahead > float(max_two_sided_queue_ahead_usd):
                wall_blocked = True
                wall_block_reason = f"CROWDED_WALL (${max_q_ahead:,.0f} ahead on {spread_f*100.0:.1f}c spread)"
            else:
                rt_roi_pct = round(((1.0 / combined) - 1.0) * 100.0, 2) if combined > 0 else 0.0
                uncrowded = (spread_f * 100.0 >= float(min_uncrowded_two_sided_spread_cents)) and (max_q_ahead <= float(max_two_sided_queue_ahead_usd))
                two_sided = {
                    "yes_bid_quote": float(q_yes),
                    "yes_bid_str": format_tick_price(q_yes, t),
                    "no_bid_quote": float(q_no),
                    "no_bid_str": format_tick_price(q_no, t),
                    "yes_ladder": _build_two_level_ladder(q_yes, t, r_yes, max_yes_post),
                    "no_ladder": _build_two_level_ladder(q_no, t, r_no, max_no_post),
                    "combined_cost": round(combined, 4),
                    "spread_capture_cents": capture_cents,
                    "round_trip_roi_pct": rt_roi_pct,
                    "yes_queue_priority": "FRONT_OF_QUEUE (#1)" if yes_jumps else "JOIN_TOP_BID",
                    "no_queue_priority": "FRONT_OF_QUEUE (#1)" if no_jumps else "JOIN_TOP_BID",
                    "yes_queue_ahead_usd": round(yes_q_ahead, 2) if yes_q_ahead is not None else None,
                    "no_queue_ahead_usd": round(no_q_ahead, 2) if no_q_ahead is not None else None,
                    "uncrowded_sweet_spot": uncrowded,
                    "yes_ev_pct": round(((p_fair_yes / float(q_yes)) - 1.0) * 100.0, 2),
                    "no_ev_pct": round((((1.0 - p_fair_yes) / float(q_no)) - 1.0) * 100.0, 2),
                }

    # --- D. Evaluate DIRECTIONAL_MAKER (Skewed +EV Liquidity Provision + 2-Level Ladder) ---
    directional: dict[str, Any] | None = None
    if has_external_anchor and toxicity_score < 70:
        best_dir: dict[str, Any] | None = None
        for side_lbl, p_side, r_side, mkt_bid_d, max_post_d, top_q_usd in (
            ("YES", float(p_fair_yes), r_yes, yb, max_yes_post, yes_top_bid_usd),
            ("NO", 1.0 - float(p_fair_yes), r_no, no_bid_mkt, max_no_post, no_top_bid_usd),
        ):
            if not (0.04 <= p_side <= 0.96):
                continue
            penny_d = mkt_bid_d + t
            min_e_f = float(min_directional_edge_cents) / 100.0
            if spread_ticks >= 2 and penny_d <= max_post_d and float(penny_d) <= (r_side - min_e_f):
                q_d = penny_d
                jumps = True
            else:
                target_d = min(max_post_d, mkt_bid_d)
                if float(target_d) > r_side - min_e_f:
                    shaded = floor_to_tick(r_side - min_e_f, t)
                    if shaded < mkt_bid_d - t:
                        continue
                    q_d = min(max_post_d, shaded)
                else:
                    q_d = target_d
                jumps = q_d > mkt_bid_d

            q_f = float(q_d)
            if q_f <= 0.01 or q_f >= 0.99:
                continue
            edge_cents = (p_side - q_f) * 100.0
            res_edge_cents = (r_side - q_f) * 100.0
            maker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(p_side, q_f, theta=0.0)
            res_ev_pct, _ = polymarket_us_fee_adj_ev_pct(r_side, q_f, theta=0.0)
            taker_ask_f = float(ya) if side_lbl == "YES" else float(no_ask_mkt)
            taker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(p_side, taker_ask_f, theta=DEFAULT_TAKER_FEE_THETA)

            if maker_ev_pct >= float(min_directional_ev_pct) and edge_cents >= float(min_directional_edge_cents) and res_edge_cents >= 0.5:
                full_k = max(0.0, (r_side - q_f) / max(0.02, 1.0 - q_f))
                unc_shrink = 1.0 / (1.0 + (float(sigma_fair) / max(0.01, abs(r_side - q_f))) ** 2)
                kelly_pct = round(min(12.0, full_k * 0.25 * unc_shrink * 100.0), 2)
                q_ahead = 0.0 if jumps else (float(top_q_usd) if top_q_usd is not None else None)
                deep_q_warn = q_ahead is not None and q_ahead > 3500.0
                cand = {
                    "side": side_lbl,
                    "bid_quote": q_f,
                    "bid_str": format_tick_price(q_d, t),
                    "yes_price_sent": format_tick_price(q_d if side_lbl == "YES" else (Decimal("1") - q_d), t),
                    "ladder": _build_two_level_ladder(q_d, t, r_side, max_post_d),
                    "p_side_fair": round(p_side, 4),
                    "r_side_skewed": round(r_side, 4),
                    "edge_cents": round(edge_cents, 2),
                    "res_edge_cents": round(res_edge_cents, 2),
                    "maker_ev_pct": round(maker_ev_pct, 2),
                    "res_ev_pct": round(res_ev_pct, 2),
                    "taker_ev_pct": round(taker_ev_pct, 2),
                    "maker_advantage_pct": round(maker_ev_pct - taker_ev_pct, 2),
                    "kelly_pct": kelly_pct,
                    "queue_priority": "FRONT_OF_QUEUE (#1)" if jumps else "JOIN_TOP_BID",
                    "queue_ahead_usd": round(q_ahead, 2) if q_ahead is not None else None,
                    "queue_warning": f"DEEP_QUEUE (${q_ahead:,.0f} ahead)" if deep_q_warn else None,
                }
                if best_dir is None or cand["res_ev_pct"] > best_dir["res_ev_pct"]:
                    best_dir = cand
        directional = best_dir

    # Choose primary strategy mode & MM Quality Score (0–100)
    def _spread_velocity_bonus(cap_cents: float, sp_cents: float) -> float:
        if sp_cents <= 6.0:
            return min(34.0, cap_cents * 8.5)
        if sp_cents <= 8.0:
            return min(28.0, cap_cents * 5.0)
        return max(6.0, 22.0 - (sp_cents - 8.0) * 3.0)

    strategy_type = "NONE"
    mm_score = 0.0
    anchor_bonus = 10.0 if has_external_anchor else 0.0
    if two_sided is not None and directional is not None:
        ts_sweet = 6.0 if two_sided.get("uncrowded_sweet_spot") else 0.0
        ts_score = min(99.0, 38.0 + _spread_velocity_bonus(two_sided["spread_capture_cents"], spread_f * 100.0) + anchor_bonus + ts_sweet - toxicity_score * 0.45)
        dm_q_adj = 8.0 if directional["queue_priority"].startswith("FRONT") else (-8.0 if directional.get("queue_warning") else 0.0)
        dm_score = min(99.0, 36.0 + directional["res_ev_pct"] * 4.2 + dm_q_adj - toxicity_score * 0.45)
        if two_sided["spread_capture_cents"] >= 2.0 and spread_f * 100.0 <= 7.0 and ts_score >= dm_score - 3.0:
            strategy_type = "TWO_SIDED_SPREAD"
            mm_score = round(min(99.0, max(ts_score, dm_score) + 5.0), 1)
        else:
            strategy_type = "DIRECTIONAL_MAKER"
            mm_score = round(min(99.0, dm_score + 5.0), 1)
    elif two_sided is not None:
        ts_sweet = 6.0 if two_sided.get("uncrowded_sweet_spot") else 0.0
        strategy_type = "TWO_SIDED_SPREAD"
        mm_score = round(_clip(36.0 + _spread_velocity_bonus(two_sided["spread_capture_cents"], spread_f * 100.0) + anchor_bonus + ts_sweet - toxicity_score * 0.45, 5.0, 99.0), 1)
    elif directional is not None:
        dm_q_adj = 8.0 if directional["queue_priority"].startswith("FRONT") else (-8.0 if directional.get("queue_warning") else 0.0)
        strategy_type = "DIRECTIONAL_MAKER"
        mm_score = round(
            _clip(
                36.0 + directional["res_ev_pct"] * 4.2 + dm_q_adj - toxicity_score * 0.45,
                5.0,
                99.0,
            ),
            1,
        )

    return {
        "strategy_type": strategy_type,
        "mm_score": round(min(99.0, mm_score), 1),
        "reservation_yes": round(r_yes, 4),
        "reservation_no": round(r_no, 4),
        "inventory_skew_cents": round(inv_skew * 100.0, 2),
        "correlated_skew_cents": round(corr_skew * 100.0, 2),
        "total_skew_cents": round(total_skew * 100.0, 2),
        "obi_shift_cents": round(obi_shift * 100.0, 2),
        "optimal_half_spread_cents": round(half_spread * 100.0, 2),
        "spread_cents": round(spread_f * 100.0, 2),
        "spread_ticks": spread_ticks,
        "wall_blocked": wall_blocked,
        "wall_block_reason": wall_block_reason,
        "two_sided": two_sided,
        "directional": directional,
    }


# ---------------------------------------------------------------------------
# 4. Local Anchor Loaders, Correlated Factor Risk & Joint Futures Coherence
# ---------------------------------------------------------------------------
_NFL_TEAM_CONFERENCE: dict[str, str] = {
    # NFC
    "ARI": "NFC", "ATL": "NFC", "CAR": "NFC", "CHI": "NFC", "DAL": "NFC", "DET": "NFC",
    "GB": "NFC", "LA": "NFC", "LAR": "NFC", "MIN": "NFC", "NO": "NFC", "NYG": "NFC",
    "PHI": "NFC", "SEA": "NFC", "SF": "NFC", "TB": "NFC", "WAS": "NFC",
    # AFC
    "BAL": "AFC", "BUF": "AFC", "CIN": "AFC", "CLE": "AFC", "DEN": "AFC", "HOU": "AFC",
    "IND": "AFC", "JAX": "AFC", "JAC": "AFC", "KC": "AFC", "LAC": "AFC", "LV": "AFC",
    "MIA": "AFC", "NE": "AFC", "NYJ": "AFC", "PIT": "AFC", "TEN": "AFC",
}

_FUTURES_SUFFIX_TO_TEAM: dict[str, str] = {
    "chibea": "CHI", "chi": "CHI", "bears": "CHI", "benjoh": "CHI", "calewil": "CHI",
    "sffor": "SF", "sf": "SF", "49ers": "SF",
    "bufbil": "BUF", "buf": "BUF", "bills": "BUF",
    "detlio": "DET", "det": "DET", "lions": "DET",
    "phieag": "PHI", "phi": "PHI", "eagles": "PHI",
    "gbpac": "GB", "gb": "GB", "packers": "GB",
    "kcche": "KC", "kc": "KC", "chiefs": "KC",
    "balrav": "BAL", "bal": "BAL", "ravens": "BAL",
    "seasea": "SEA", "sea": "SEA", "seahawks": "SEA",
    "denbro": "DEN", "den": "DEN", "broncos": "DEN",
    "pitste": "PIT", "pit": "PIT", "steelers": "PIT",
    "cinben": "CIN", "cin": "CIN", "bengals": "CIN",
    "houtex": "HOU", "hou": "HOU", "texans": "HOU",
    "minvik": "MIN", "min": "MIN", "vikings": "MIN",
    "tbuc": "TB", "tbbuc": "TB", "tb": "TB", "buccaneers": "TB",
    "laram": "LA", "lar": "LA", "rams": "LA",
    "lach": "LAC", "lac": "LAC", "chargers": "LAC",
    "wascom": "WAS", "was": "WAS", "commanders": "WAS",
    "dalcow": "DAL", "dal": "DAL", "cowboys": "DAL",
    "carpan": "CAR", "car": "CAR", "panthers": "CAR",
    "atlfal": "ATL", "atl": "ATL", "falcons": "ATL",
    "jaxjag": "JAX", "jac": "JAX", "jax": "JAX", "jaguars": "JAX",
    "nepat": "NE", "ne": "NE", "patriots": "NE",
    "indcol": "IND", "ind": "IND", "colts": "IND",
    "miadol": "MIA", "mia": "MIA", "dolphins": "MIA",
    "nyg": "NYG", "nyj": "NYJ", "ari": "ARI", "cle": "CLE", "lv": "LV", "no": "NO", "ten": "TEN",
}


def extract_market_factors(
    market_slug: str,
    *,
    event_slug: str = "",
    question: str = "",
) -> list[str]:
    """Extract correlated latent risk factors (`TEAM:*`, `CONF:*`, `EVENT:*`) for a Polymarket US market."""
    import re

    slug_l = str(market_slug or "").lower().strip()
    ev_l = str(event_slug or "").lower().strip()
    q_l = str(question or "").lower().strip()
    factors: list[str] = []
    seen: set[str] = set()

    def _add(f: str) -> None:
        if f and f not in seen:
            seen.add(f)
            factors.append(f)

    if ev_l:
        _add(f"EVENT:{ev_l}")

    # 0. Game Totals (Over/Under) do not carry directional team/conference exposure
    if slug_l.startswith("tsc-"):
        return factors

    # 1. Single-game slug pattern: aec/asc/astatc/aachc/aqc-<sport>-<away>-<home>-YYYY-MM-DD...
    # Single-game ML/spreads/props attach exact participating TEAM:* factors (not broad CONF:* futures factors).
    m = re.match(r"^(?:aec|asc|astatc|aachc|aqc)-(nfl|nba|nhl|cbb)-([a-z]+)-([a-z]+)-(\d{4}-\d{2}-\d{2})", slug_l)
    if m:
        sp, t1, t2, _ = m.groups()
        if sp == "nfl":
            t1c = _FUTURES_SUFFIX_TO_TEAM.get(t1, t1.upper())
            t2c = _FUTURES_SUFFIX_TO_TEAM.get(t2, t2.upper())
            if t1c in _NFL_TEAM_CONFERENCE and t2c in _NFL_TEAM_CONFERENCE:
                _add(f"TEAM:NFL:{t1c}")
                _add(f"TEAM:NFL:{t2c}")
                return factors
        elif sp in {"nba", "nhl"}:
            _add(f"TEAM:{sp.upper()}:{t1.upper()}")
            _add(f"TEAM:{sp.upper()}:{t2.upper()}")
            return factors

    # 2. Futures / award / season-long prop slug tokens (e.g. tec-nfl-champ-2027-02-14-w-chibea, benjoh, calewil)
    if "nfl" in slug_l or "nfl" in ev_l:
        toks = [t for t in re.split(r"[^a-z0-9]+", slug_l) if t]
        for tok in toks:
            tm = _FUTURES_SUFFIX_TO_TEAM.get(tok)
            if tm:
                _add(f"TEAM:NFL:{tm}")
                conf = _NFL_TEAM_CONFERENCE.get(tm)
                if conf:
                    _add(f"CONF:{conf}")
        if "nfc" in slug_l or "nfc" in ev_l:
            _add("CONF:NFC")
        if "afc" in slug_l or "afc" in ev_l:
            _add("CONF:AFC")
        # Also catch explicit team mentions in question text for futures
        for kw, tm in (("bears", "CHI"), ("49ers", "SF"), ("bills", "BUF"), ("lions", "DET"), ("eagles", "PHI"), ("packers", "GB"), ("chiefs", "KC"), ("ravens", "BAL"), ("seahawks", "SEA"), ("broncos", "DEN"), ("steelers", "PIT"), ("bengals", "CIN"), ("panthers", "CAR")):
            if kw in q_l:
                _add(f"TEAM:NFL:{tm}")
                conf = _NFL_TEAM_CONFERENCE.get(tm)
                if conf:
                    _add(f"CONF:{conf}")

    return factors


def compute_correlated_factor_exposure(
    positions: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Aggregate signed portfolio exposure across latent factors (`TEAM:*`, `CONF:*`, `EVENT:*`).

    Returns `(factor_net_usd_map, sorted_summary_rows)` so the quoter applies `-lambda_C * C_t`
    and the dashboard displays correlated risk concentration transparently.
    """
    factor_net: dict[str, float] = {}
    factor_cnt: dict[str, int] = {}
    factor_slugs: dict[str, list[str]] = {}
    if not positions:
        return factor_net, []

    for p in positions:
        slug = str(p.get("market_slug") or p.get("slug") or "").strip()
        if not slug:
            continue
        side = str(p.get("side") or "YES").upper()
        cost = p.get("cost_usd") if p.get("cost_usd") is not None else p.get("cost")
        try:
            usd = abs(float(cost or 0.0))
        except Exception:
            usd = 0.0
        if usd <= 0.0:
            try:
                usd = abs(float(p.get("contracts") or 0.0)) * 0.25
            except Exception:
                usd = 0.0
        if usd <= 0.0:
            continue
        signed = usd if side == "YES" else -usd
        for fac in extract_market_factors(slug):
            factor_net[fac] = factor_net.get(fac, 0.0) + signed
            factor_cnt[fac] = factor_cnt.get(fac, 0) + 1
            factor_slugs.setdefault(fac, []).append(slug)

    summary_rows: list[dict[str, Any]] = []
    for fac, net_v in sorted(factor_net.items(), key=lambda kv: -abs(kv[1])):
        abs_v = abs(net_v)
        if abs_v < 10.0:
            continue
        lvl = "HIGH" if abs_v >= 1000.0 else ("MED" if abs_v >= 300.0 else "LOW")
        summary_rows.append(
            {
                "factor": fac,
                "net_usd": round(net_v, 2),
                "abs_usd": round(abs_v, 2),
                "positions_count": factor_cnt.get(fac, 1),
                "risk_level": lvl,
                "sample_slugs": factor_slugs.get(fac, [])[:4],
            }
        )
    return factor_net, summary_rows[:12]


def compute_futures_coherence_map(
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute Joint Sum-to-1 Coherence fair probabilities across all outcomes of multi-way futures events.

    For any futures/awards event with >=3 open markets and sensible overround (0.85–1.28),
    normalizes `p_coherent_i = mid_i / sum_j(mid_j)` so overpriced books (sum > 1.04) highlight NO
    Maker edges and underpriced books (sum < 0.98) highlight YES Maker edges.
    """
    by_event: dict[str, list[Mapping[str, Any]]] = {}
    for c in candidates:
        if c.get("universe") != "FUTURES_AWARDS":
            continue
        es = str(c.get("event_slug") or "")
        if es:
            by_event.setdefault(es, []).append(c)

    out: dict[str, dict[str, Any]] = {}
    for es, rows in by_event.items():
        if len(rows) < 3:
            continue
        mids = [0.5 * (float(r["yes_bid"]) + float(r["yes_ask"])) for r in rows]
        overround = sum(mids)
        if not (0.85 <= overround <= 1.28):
            continue
        for r, mid in zip(rows, mids):
            p_coh = _clip(mid / overround, 0.01, 0.99)
            out[str(r["market_slug"])] = {
                "futures_coherent_yes": round(p_coh, 4),
                "event_overround": round(overround, 4),
                "event_outcomes_count": len(rows),
            }
    return out


def _load_local_anchors(
    ledger_dir: Path = DEFAULT_LEDGER_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    now_utc: datetime | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load local Pinnacle/sharp book-edge probabilities (with dispersion & feed age) and calibrated model probabilities."""
    now = now_utc or datetime.now(timezone.utc)
    sharp_by_slug: dict[str, dict[str, Any]] = {}
    model_by_slug: dict[str, dict[str, Any]] = {}

    # 1. Book Edge (Pinnacle / sharp consensus + dispersion + feed staleness)
    be_path = reports_dir / "book_edge_latest.json"
    if be_path.exists():
        try:
            data = json.loads(be_path.read_text(encoding="utf-8"))
            gen_dt = _parse_iso_utc(data.get("generated_utc"))
            feed_age_min = max(0.0, (now - gen_dt).total_seconds() / 60.0) if gen_dt else None
            for p in data.get("plays") or []:
                slug = str(p.get("market_slug") or "").strip()
                if not slug:
                    continue
                bf = p.get("book_fair_prob")
                if bf is None:
                    continue
                side = str(p.get("side") or "YES").upper()
                p_yes = float(bf) if side == "YES" else (1.0 - float(bf))
                has_pin = bool(p.get("has_pinnacle"))
                # Always orient raw two-way Pinnacle odds to YES (matching sharp_prob_yes & yes_bid/yes_ask)
                so = p.get("pinnacle_side_odds")
                oo = p.get("pinnacle_opp_odds")
                if so is not None and oo is not None:
                    yes_o, no_o = (int(so), int(oo)) if side == "YES" else (int(oo), int(so))
                    yes_pin_quote = f"{yes_o:+d} / Opp {no_o:+d}"
                else:
                    yes_pin_quote = str(p.get("pinnacle_quote_str") or "") if side == "YES" else ""
                pin_dt = _parse_iso_utc(p.get("pinnacle_fetched_utc"))
                row_age_min = max(0.0, (now - pin_dt).total_seconds() / 60.0) if pin_dt else feed_age_min
                prev = sharp_by_slug.get(slug)
                if prev is None or (has_pin and not prev.get("has_pinnacle")):
                    sharp_by_slug[slug] = {
                        "sharp_prob_yes": _clip(p_yes, 0.01, 0.99),
                        "has_pinnacle": has_pin,
                        "pinnacle_direct": bool(p.get("pinnacle_direct", False)),
                        "book_label": str(p.get("book_label") or "Sportsbook"),
                        "pinnacle_quote_str": yes_pin_quote,
                        "book_dispersion": float(p.get("book_dispersion_pct") or 0.0) / 100.0,
                        "line_gap_vs_consensus": float(p.get("line_gap_vs_consensus") or 0.0),
                        "feed_age_min": round(row_age_min, 1) if row_age_min is not None else None,
                        "selection": str(p.get("selection") or ""),
                    }
        except Exception:
            pass

    # 2. Pending paper ledgers (pure calibrated model probabilities + uncertainty + injury flags)
    if ledger_dir.exists():
        for lp in sorted(ledger_dir.glob("*_paper_ledger.jsonl")):
            try:
                with lp.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if row.get("status") != "PENDING":
                            continue
                        slug = str(row.get("market_slug") or "").strip()
                        if not slug:
                            continue
                        ts = str(row.get("snapshot_utc") or "")
                        prev = model_by_slug.get(slug)
                        if prev is not None and ts < str(prev.get("snapshot_utc") or ""):
                            continue
                        side = str(row.get("side") or "YES").upper()
                        mp_raw = row.get("raw_model_prob")
                        if mp_raw is None:
                            mp_raw = row.get("model_prob")
                        if mp_raw is None:
                            continue
                        p_yes = float(mp_raw) if side == "YES" else (1.0 - float(mp_raw))
                        sd = row.get("model_uncertainty_sd")
                        if slug not in sharp_by_slug and row.get("sharp_prob") is not None:
                            sp_v = float(row["sharp_prob"])
                            sp_yes = sp_v if side == "YES" else (1.0 - sp_v)
                            sharp_by_slug[slug] = {
                                "sharp_prob_yes": _clip(sp_yes, 0.01, 0.99),
                                "has_pinnacle": "pinnacle" in str(row.get("sharp_source") or "").lower(),
                                "book_label": str(row.get("sharp_source") or "Sharp"),
                                "pinnacle_quote_str": "",
                                "book_dispersion": 0.0,
                                "line_gap_vs_consensus": 0.0,
                                "feed_age_min": None,
                                "selection": str(row.get("selection") or ""),
                            }
                        model_by_slug[slug] = {
                            "model_prob_yes": _clip(p_yes, 0.01, 0.99),
                            "model_sd": float(sd) if sd is not None else None,
                            "model_version": str(row.get("model_version") or ""),
                            "confidence_tier": str(row.get("confidence_tier") or ""),
                            "injury_flagged": str(row.get("confidence_tier") or "") == "CHECK INJURY",
                            "pregame_notes": str(row.get("pregame_notes") or ""),
                            "snapshot_utc": ts,
                        }
            except Exception:
                continue

    return sharp_by_slug, model_by_slug


def _inventory_map_from_positions(positions: Sequence[Mapping[str, Any]] | None) -> dict[str, float]:
    """Build `{market_slug: signed_net_yes_usd}` from read-only Polymarket US account positions."""
    inv: dict[str, float] = {}
    if not positions:
        return inv
    for p in positions:
        slug = str(p.get("market_slug") or p.get("slug") or "").strip()
        if not slug:
            continue
        side = str(p.get("side") or "YES").upper()
        cost = p.get("cost_usd")
        if cost is None:
            cost = p.get("cost")
        try:
            usd = abs(float(cost or 0.0))
        except Exception:
            usd = 0.0
        if usd <= 0.0:
            try:
                usd = abs(float(p.get("contracts") or 0.0)) * 0.25
            except Exception:
                usd = 0.0
        signed = usd if side == "YES" else -usd
        inv[slug] = inv.get(slug, 0.0) + signed
    return inv


# ---------------------------------------------------------------------------
# 5. Rate-Limit-Safe Public Order-Book Depth & Multi-Universe Fetcher
# ---------------------------------------------------------------------------
def fetch_public_book_metrics(slug: str, client: Any | None = None, timeout: float = 12.0) -> dict[str, Any] | None:
    """Fetch public top-5 YES order-book depth & OBI via keyless `PolymarketUS().markets.book`."""
    try:
        if client is None:
            from polymarket_us import PolymarketUS

            client = PolymarketUS()
        resp = client.markets.book(slug) or {}
    except Exception as exc:
        txt = str(exc).lower()
        if "429" in txt or "1015" in txt or "rate limit" in txt:
            raise RuntimeError("RATE_LIMIT_BOOK") from exc
        return None

    md = resp.get("marketData") or {}
    bids = md.get("bids") or []
    offers = md.get("offers") or []

    def _lv(entry: dict[str, Any]) -> tuple[float, float]:
        px = _quote_float(entry.get("px")) or 0.0
        qty = float(entry.get("qty") or 0.0)
        return px, qty

    bid_depth_usd = 0.0
    ask_depth_usd = 0.0
    top_bid_px, top_bid_qty = (0.0, 0.0)
    top_ask_px, top_ask_qty = (0.0, 0.0)

    for i, b in enumerate(bids[:5]):
        px, qty = _lv(b)
        if i == 0:
            top_bid_px, top_bid_qty = px, qty
        if i < 3:
            bid_depth_usd += px * qty
    for i, a in enumerate(offers[:5]):
        px, qty = _lv(a)
        if i == 0:
            top_ask_px, top_ask_qty = px, qty
        if i < 3:
            ask_depth_usd += max(0.01, 1.0 - px) * qty

    total_depth = bid_depth_usd + ask_depth_usd
    obi = ((bid_depth_usd - ask_depth_usd) / total_depth) if total_depth > 1e-6 else 0.0

    microprice: float | None = None
    if top_bid_px > 0 and top_ask_px > top_bid_px and (top_bid_qty + top_ask_qty) > 0:
        microprice = (top_bid_px * top_ask_qty + top_ask_px * top_bid_qty) / (top_bid_qty + top_ask_qty)

    stats = md.get("stats") if isinstance(md.get("stats"), dict) else {}
    shares_traded = _quote_float(stats.get("sharesTraded")) if stats else None
    open_interest = _quote_float(stats.get("openInterest")) if stats else None

    return {
        "yes_bid": top_bid_px if top_bid_px > 0 else None,
        "yes_ask": top_ask_px if top_ask_px > 0 else None,
        "yes_top_bid_usd": round(top_bid_px * top_bid_qty, 2) if top_bid_px > 0 else 0.0,
        "no_top_bid_usd": round(max(0.01, 1.0 - top_ask_px) * top_ask_qty, 2) if top_ask_px > 0 else 0.0,
        "bid_depth_top3_usd": round(bid_depth_usd, 2),
        "ask_depth_top3_usd": round(ask_depth_usd, 2),
        "total_depth_top3_usd": round(total_depth, 2),
        "shares_traded": round(float(shares_traded), 2) if shares_traded is not None else None,
        "open_interest": round(float(open_interest), 2) if open_interest is not None else None,
        "obi": round(float(_clip(obi, -1.0, 1.0)), 4),
        "microprice_yes": round(float(microprice), 4) if microprice is not None else None,
    }


def evaluate_ghost_book(
    *,
    book_verified: bool,
    has_external_anchor: bool,
    bid_depth_top3_usd: float | None = None,
    ask_depth_top3_usd: float | None = None,
    total_depth_top3_usd: float | None = None,
    shares_traded: float | None = None,
    min_side_depth_usd: float = 25.0,
    min_total_depth_usd: float = 100.0,
) -> tuple[bool, str | None]:
    """Detect paper-thin / $0-volume / unverified unanchored ghost books so MM never badges them UNCROWDED."""
    if book_verified:
        bd = float(bid_depth_top3_usd or 0.0)
        ad = float(ask_depth_top3_usd or 0.0)
        td = float(total_depth_top3_usd if total_depth_top3_usd is not None else (bd + ad))
        if min(bd, ad) < float(min_side_depth_usd) or td < float(min_total_depth_usd):
            return True, f"GHOST_BOOK (Bid ${bd:,.0f} / Ask ${ad:,.0f} top-3 depth)"
        if (
            shares_traded is not None
            and float(shares_traded) <= 0.0
            and td < 250.0
            and not has_external_anchor
        ):
            return True, f"GHOST_BOOK (0 shares traded & thin unanchored book ${td:,.0f})"
        return False, None

    if not has_external_anchor:
        return True, "UNVERIFIED_UNANCHORED (L2 depth unverified & no sharp/model anchor)"
    return False, None


def _classify_market_universe(sport: str, event_slug: str, smt: str, is_single_game: bool) -> tuple[str, str]:
    """Return `(universe, market_label)` in {GAMES_ALTS, NFL_PROPS, FUTURES_AWARDS}."""
    s = str(sport or "").strip().upper()
    smt_l = str(smt or "").lower()
    if "player" in smt_l:
        if s == "NFL" or "football_player" in smt_l:
            return "NFL_PROPS", "NFL_PROP"
        return "GAMES_ALTS", f"{s or 'OTHER'}_PROP"
    if not is_single_game:
        return "FUTURES_AWARDS", "FUTURES"
    if smt_l.endswith("_team_full_game_winner"):
        return "GAMES_ALTS", "ML"
    if smt_l.endswith("_team_full_game_spread"):
        return "GAMES_ALTS", "SPREAD"
    if smt_l.endswith("_team_full_game_total"):
        return "GAMES_ALTS", "TOTAL"
    if any(k in smt_l for k in ("half", "period", "quarter", "overtime", "alternate", "alt")):
        return "GAMES_ALTS", "ALT_DERIV"
    return "GAMES_ALTS", "GAME_MKT"


def _build_display_title(ev_title: str, market: Mapping[str, Any], universe: str, mtype: str) -> str:
    """Build a crisp, human-readable market label (never generic 'Who will win in the upcoming...')."""
    q = str(market.get("question") or "").strip()
    t_short = str(market.get("titleShort") or market.get("title") or "").strip()
    sub = str(market.get("subtitle") or "").strip()
    line = market.get("line")

    if universe == "NFL_PROPS" or str(mtype).endswith("_PROP"):
        return q or f"{ev_title} • {t_short}"
    if universe == "FUTURES_AWARDS":
        # Extract the team/player subject cleanly from titleShort/question
        subj = t_short or sub or q
        if subj and ev_title and subj.lower() != ev_title.lower() and ev_title.lower() not in subj.lower():
            return f"{ev_title} — {subj}"
        return subj or ev_title
    # Single-game market
    if mtype == "ML":
        return f"{ev_title} — Moneyline"
    if mtype == "SPREAD" and line is not None:
        return f"{ev_title} — Spread ({float(line):+g})"
    if mtype == "TOTAL" and line is not None:
        return f"{ev_title} — Total ({float(line):g})"
    if t_short and not t_short.lower().startswith("who will win"):
        return f"{ev_title} — {t_short}"
    return f"{ev_title} — {mtype}"


def _fetch_universe_candidates(
    *,
    sports: Sequence[str] = SUPPORTED_SPORTS,
    include_futures: bool = True,
    include_props: bool = True,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Fetch open markets across all 3 universes cleanly (rate-limit safe, zero `/book` calls yet).

    Uses paginated `/v1/events` for Futures & core game listings, and calls `events.retrieve_by_slug`
    on the nearest upcoming NFL/NBA/NHL games so wide-spread Alt Lines and 250+ NFL Player Props
    are included!
    """
    from polymarket_us import PolymarketUS
    from betting_analyst.pm_us_paper import _extract_event_teams

    now = now_utc or datetime.now(timezone.utc)
    checked_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    candidates: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    client = PolymarketUS()

    def _ingest_event(ev: dict[str, Any], s: str, is_single_game: bool) -> None:
        ev_slug = str(ev.get("slug") or "")
        ev_title = str(ev.get("title") or ev_slug)
        ev_date = _extract_event_date(ev)
        ev_start_raw = str(ev.get("startTime") or ev.get("gameStartTime") or "")
        for m in ev.get("markets") or []:
            if m.get("status") != "MARKET_STATUS_OPEN":
                continue
            mslug = str(m.get("slug") or "").strip()
            if not mslug or mslug in seen_slugs:
                continue
            smt = str(m.get("sportsMarketType") or "")
            universe, mtype = _classify_market_universe(s, ev_slug, smt, is_single_game=is_single_game)
            if (universe == "NFL_PROPS" or mtype.endswith("_PROP")) and not include_props:
                continue
            if universe == "FUTURES_AWARDS" and not include_futures:
                continue

            yb = _quote_float(m.get("bestBidQuote"))
            ya = _quote_float(m.get("bestAskQuote"))
            if yb is None or ya is None or not (0.03 <= yb < ya <= 0.97):
                continue
            tick = float(normalize_tick(m.get("orderPriceMinTickSize")))
            spread_f = ya - yb
            # Filter out totally broken/empty >10c books (sweet spot for active MM is 1c–8c)
            if spread_f > 0.10:
                continue

            start_raw = str(m.get("gameStartTime") or ev_start_raw or "")
            start_dt = _parse_iso_utc(start_raw)
            mins_to_start = ((start_dt - now).total_seconds() / 60.0) if (start_dt and universe != "FUTURES_AWARDS") else None
            if mins_to_start is not None and mins_to_start < -20.0:
                continue

            question = _build_display_title(ev_title, m, universe, mtype)
            title_short = str(m.get("titleShort") or m.get("title") or question)
            seen_slugs.add(mslug)
            if universe == "FUTURES_AWARDS":
                sport_group = f"{s}_FUTURES" if s else "NFL_FUTURES"
            elif universe == "NFL_PROPS":
                sport_group = "NFL_PROPS"
            elif mtype.endswith("_PROP"):
                sport_group = f"{s}_PROPS" if s else "OTHER_PROPS"
            else:
                sport_group = s
            candidates.append(
                {
                    "universe": universe,
                    "sport": sport_group,
                    "base_sport": s,
                    "market_type": mtype,
                    "event_slug": ev_slug,
                    "event_title": ev_title,
                    "event_date": ev_date,
                    "start_time": start_raw,
                    "minutes_to_start": round(mins_to_start, 1) if mins_to_start is not None else None,
                    "market_slug": mslug,
                    "question": question,
                    "title_short": title_short,
                    "yes_bid": round(yb, 4),
                    "yes_ask": round(ya, 4),
                    "no_bid": round(1.0 - ya, 4),
                    "no_ask": round(1.0 - yb, 4),
                    "tick": tick,
                    "min_qty": float(m.get("minimumTradeQty") or 0.01),
                    "checked_utc": checked_utc,
                }
            )

    for sp in sports:
        s = sp.strip().upper()
        series_id = SPORT_SERIES_MAP.get(s)
        if not series_id:
            continue
        max_pages = 3 if s in {"NFL", "NCAAB"} else 2
        raw_events: list[dict[str, Any]] = []
        seen_ev_slugs: set[str] = set()
        for page in range(max_pages):
            try:
                resp = requests.get(
                    f"{GATEWAY_BASE}/v1/events",
                    params={
                        "series_id": series_id,
                        "active": "true",
                        "closed": "false",
                        "limit": 100,
                        "offset": page * 100,
                    },
                    timeout=18,
                )
                resp.raise_for_status()
                chunk = resp.json().get("events") or []
            except Exception:
                break
            if not chunk:
                break
            for ev in chunk:
                es = str(ev.get("slug") or "")
                if es and es not in seen_ev_slugs:
                    seen_ev_slugs.add(es)
                    raw_events.append(ev)
            if len(chunk) < 100:
                break

        # Separate real single games ("Away vs. Home" + date suffix) from Futures/Awards
        single_games: list[dict[str, Any]] = []
        for ev in raw_events:
            if not (ev.get("active") is True and ev.get("closed") is False):
                continue
            ev_slug = str(ev.get("slug") or "")
            is_single_game = bool(_DATE_SUFFIX_RE.search(ev_slug)) and (_extract_event_teams(ev) is not None)
            if is_single_game:
                single_games.append(ev)
            elif include_futures and s == "NFL" and any(tok in ev_slug.lower() for tok in FUTURES_PRIORITY_TOKENS):
                _ingest_event(ev, s, is_single_game=False)

        # Sort single games soonest-first; fetch full market tree (alt lines + NFL props!) for top games
        single_games.sort(key=lambda e: str(e.get("startTime") or e.get("slug") or ""))
        expand_limit = 5 if s == "NFL" else (4 if s in {"NBA", "NHL"} else 0)
        for idx, ev in enumerate(single_games):
            if idx < expand_limit:
                try:
                    full = (client.events.retrieve_by_slug(str(ev["slug"])) or {}).get("event") or ev
                    _ingest_event(full, s, is_single_game=True)
                    time.sleep(0.10)
                    continue
                except Exception:
                    pass
            _ingest_event(ev, s, is_single_game=True)

    return candidates


def _is_reward_eligible_market(cand: Mapping[str, Any]) -> bool:
    """Detect Polymarket US sports liquidity-reward eligible market families (tracked separately from raw PnL)."""
    u = str(cand.get("universe") or "")
    sp = str(cand.get("base_sport") or cand.get("sport") or "").upper()
    mt = str(cand.get("market_type") or "").upper()
    if u == "FUTURES_AWARDS":
        return True
    if u == "NFL_PROPS":
        return True
    if sp in {"NFL", "NBA", "NHL"} and mt in {"ML", "SPREAD", "TOTAL"}:
        return True
    return False


def _score_candidate_row(
    cand: dict[str, Any],
    *,
    sharp_by_slug: Mapping[str, dict[str, Any]],
    model_by_slug: Mapping[str, dict[str, Any]],
    inv_by_slug: Mapping[str, float],
    factor_net_map: Mapping[str, float] | None = None,
    futures_coherence_map: Mapping[str, dict[str, Any]] | None = None,
    book_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine candidate BBO, anchors, futures coherence, correlated factor risk, live `/book` depth, Toxicity Shield & AS quotes."""
    slug = cand["market_slug"]
    yb = float((book_metrics or {}).get("yes_bid") or cand["yes_bid"])
    ya = float((book_metrics or {}).get("yes_ask") or cand["yes_ask"])
    if not (0.01 <= yb < ya <= 0.99):
        yb, ya = float(cand["yes_bid"]), float(cand["yes_ask"])

    s_anc = sharp_by_slug.get(slug) or {}
    m_anc = model_by_slug.get(slug) or {}
    f_coh = (futures_coherence_map or {}).get(slug) or {}
    book_disp = float(s_anc.get("book_dispersion") or 0.0)
    line_gap = float(s_anc.get("line_gap_vs_consensus") or 0.0)
    feed_age_min = s_anc.get("feed_age_min")

    fair_info = compute_mm_fair_value(
        yes_bid=yb,
        yes_ask=ya,
        sharp_prob_yes=s_anc.get("sharp_prob_yes"),
        has_pinnacle=bool(s_anc.get("has_pinnacle", False)),
        model_prob_yes=m_anc.get("model_prob_yes"),
        model_sd=m_anc.get("model_sd"),
        microprice_yes=(book_metrics or {}).get("microprice_yes"),
        futures_coherent_yes=f_coh.get("futures_coherent_yes"),
        book_dispersion=book_disp,
    )

    obi = float((book_metrics or {}).get("obi") or 0.0)
    depth_usd = (book_metrics or {}).get("total_depth_top3_usd")
    tox = compute_toxicity_score(
        sport_group=cand["sport"],
        minutes_to_start=cand.get("minutes_to_start"),
        obi=obi,
        anchor_disagreement=fair_info["anchor_disagreement"],
        injury_flagged=bool(m_anc.get("injury_flagged", False)),
        spread_cents=(ya - yb) * 100.0,
        book_depth_usd=float(depth_usd) if depth_usd is not None else None,
        book_dispersion=book_disp,
        feed_age_min=float(feed_age_min) if feed_age_min is not None else None,
        line_gap_vs_consensus=line_gap,
    )

    net_yes_usd = float(inv_by_slug.get(slug, 0.0))
    # Correlated factor exposure excluding direct single-ticker position so we don't double-count
    factors = extract_market_factors(slug, event_slug=str(cand.get("event_slug") or ""), question=str(cand.get("question") or ""))
    corr_yes_usd = 0.0
    dom_factor: str | None = None
    if factor_net_map and factors:
        # Use the largest correlated factor (prioritizing TEAM > EVENT > CONF)
        best_abs = 0.0
        for f in factors:
            raw_f = float(factor_net_map.get(f, 0.0))
            excl_self = raw_f - net_yes_usd if abs(net_yes_usd) > 0 else raw_f
            # Conference factor gets 0.45 weight relative to direct team factor
            w = 0.45 if f.startswith("CONF:") else 1.0
            eff_f = excl_self * w
            if abs(eff_f) > best_abs:
                best_abs = abs(eff_f)
                corr_yes_usd = eff_f
                dom_factor = f

    max_inv = 500.0 if cand["universe"] == "FUTURES_AWARDS" else 250.0
    as_q = compute_avellaneda_stoikov_quotes(
        p_fair_yes=fair_info["p_fair_yes"],
        sigma_fair=fair_info["sigma_fair"],
        yes_bid=yb,
        yes_ask=ya,
        tick=cand["tick"],
        toxicity_score=tox["toxicity_score"],
        obi=obi,
        net_yes_usd=net_yes_usd,
        correlated_yes_usd=corr_yes_usd,
        max_inventory_usd=max_inv,
        book_dispersion=book_disp,
        has_external_anchor=fair_info["has_external_anchor"],
        yes_top_bid_usd=(book_metrics or {}).get("yes_top_bid_usd") if (book_metrics or {}).get("yes_top_bid_usd") is not None else (book_metrics or {}).get("top_bid_usd"),
        no_top_bid_usd=(book_metrics or {}).get("no_top_bid_usd") if (book_metrics or {}).get("no_top_bid_usd") is not None else (book_metrics or {}).get("top_ask_usd"),
    )

    book_verified = book_metrics is not None
    bid_d3 = (book_metrics or {}).get("bid_depth_top3_usd")
    ask_d3 = (book_metrics or {}).get("ask_depth_top3_usd")
    sh_tr = (book_metrics or {}).get("shares_traded")
    is_ghost, ghost_reason = evaluate_ghost_book(
        book_verified=book_verified,
        has_external_anchor=bool(fair_info["has_external_anchor"]),
        bid_depth_top3_usd=bid_d3,
        ask_depth_top3_usd=ask_d3,
        total_depth_top3_usd=depth_usd,
        shares_traded=sh_tr,
    )
    if is_ghost and isinstance(as_q.get("two_sided"), dict):
        as_q["two_sided"]["uncrowded_sweet_spot"] = False

    return {
        **cand,
        "yes_bid": round(yb, 4),
        "yes_ask": round(ya, 4),
        "no_bid": round(1.0 - ya, 4),
        "no_ask": round(1.0 - yb, 4),
        "book_verified": book_verified,
        "book_source": (book_metrics or {}).get("book_source") or ("REST_L2" if book_verified else "EVENT_BBO"),
        "bid_depth_top3_usd": bid_d3,
        "ask_depth_top3_usd": ask_d3,
        "total_depth_top3_usd": depth_usd,
        "shares_traded": sh_tr,
        "ghost_book": is_ghost,
        "ghost_book_reason": ghost_reason,
        "obi": round(obi, 4),
        "sharp_prob_yes": round(float(s_anc["sharp_prob_yes"]), 4) if s_anc.get("sharp_prob_yes") is not None else None,
        "sharp_label": s_anc.get("book_label"),
        "pinnacle_quote_str": s_anc.get("pinnacle_quote_str") or "",
        "book_dispersion_pct": round(book_disp * 100.0, 2),
        "feed_age_min": feed_age_min,
        "event_overround": f_coh.get("event_overround"),
        "event_outcomes_count": f_coh.get("event_outcomes_count"),
        "reward_eligible": _is_reward_eligible_market(cand),
        "model_prob_yes": round(float(m_anc["model_prob_yes"]), 4) if m_anc.get("model_prob_yes") is not None else None,
        "model_version": m_anc.get("model_version"),
        "pregame_notes": m_anc.get("pregame_notes") or "",
        "held_net_yes_usd": round(net_yes_usd, 2),
        "correlated_yes_usd": round(corr_yes_usd, 2),
        "dominant_factor": dom_factor,
        "factors": factors,
        **fair_info,
        **tox,
        **as_q,
    }


def run_mm_scan(
    *,
    sports: Sequence[str] = SUPPORTED_SPORTS,
    include_futures: bool = True,
    include_props: bool = True,
    account_positions: Sequence[Mapping[str, Any]] | None = None,
    max_book_checks: int = 24,
    book_pause_s: float = 0.30,
    ledger_dir: Path = DEFAULT_LEDGER_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    mm_dir: Path = DEFAULT_MM_DIR,
    update_shadow: bool = True,
    save: bool = True,
) -> dict[str, Any]:
    """Run full read-only Multi-Universe Market-Making Scan + optional Shadow Fill Simulation tick."""
    from betting_analyst.pm_us_ws_recorder import load_fresh_ws_books

    now_utc = datetime.now(timezone.utc)
    generated_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    sharp_by_slug, model_by_slug = _load_local_anchors(ledger_dir=ledger_dir, reports_dir=reports_dir, now_utc=now_utc)
    inv_by_slug = _inventory_map_from_positions(account_positions)
    factor_net_map, factor_exposure_summary = compute_correlated_factor_exposure(account_positions)
    ws_books, ws_status = load_fresh_ws_books(ws_books_path=mm_dir / "ws_books_latest.json", max_age_seconds=300.0, now_utc=now_utc)

    candidates = _fetch_universe_candidates(
        sports=sports,
        include_futures=include_futures,
        include_props=include_props,
        now_utc=now_utc,
    )
    futures_coherence_map = compute_futures_coherence_map(candidates)

    # Pass 1: Fast scoring across ALL open markets (already enriched with live WS L2 where available!)
    scored_pass1: list[dict[str, Any]] = []
    live_bbo_by_slug: dict[str, dict[str, Any]] = {}
    wall_blocked_count = 0
    ws_books_used = 0
    for c in candidates:
        slug = c["market_slug"]
        ws_bm = ws_books.get(slug)
        if ws_bm is not None:
            ws_books_used += 1
        row = _score_candidate_row(
            c,
            sharp_by_slug=sharp_by_slug,
            model_by_slug=model_by_slug,
            inv_by_slug=inv_by_slug,
            factor_net_map=factor_net_map,
            futures_coherence_map=futures_coherence_map,
            book_metrics=ws_bm,
        )
        if row.get("wall_blocked"):
            wall_blocked_count += 1
        live_bbo_by_slug[slug] = {
            "yes_bid": row["yes_bid"],
            "yes_ask": row["yes_ask"],
            "p_fair_yes": row["p_fair_yes"],
            "toxicity_score": row["toxicity_score"],
            "checked_utc": generated_utc,
        }
        if row["strategy_type"] != "NONE":
            scored_pass1.append(row)

    # Select balanced top unverified candidates across all 3 universes for polite REST `/book` fallback
    scored_pass1.sort(key=lambda r: (-float(r["mm_score"]), r["toxicity_score"], -float(r["spread_cents"])))
    quotas = {"GAMES_ALTS": 10, "NFL_PROPS": 7, "FUTURES_AWARDS": 7}
    to_verify: list[dict[str, Any]] = []
    seen_verify: set[str] = set()
    for univ, q_lim in quotas.items():
        cnt = 0
        for r in scored_pass1:
            if r["universe"] == univ and not r.get("book_verified") and r["market_slug"] not in seen_verify:
                to_verify.append(r)
                seen_verify.add(r["market_slug"])
                cnt += 1
                if cnt >= q_lim:
                    break
    for r in scored_pass1:
        if len(to_verify) >= int(max_book_checks):
            break
        if not r.get("book_verified") and r["market_slug"] not in seen_verify:
            to_verify.append(r)
            seen_verify.add(r["market_slug"])

    # Pass 2: Polite REST `/book` fallback ONLY for top candidates missing from live WebSocket L2 stream
    from polymarket_us import PolymarketUS

    pub_client = PolymarketUS()
    book_by_slug: dict[str, dict[str, Any]] = dict(ws_books)
    rate_limited = False
    for idx, r in enumerate(to_verify[: int(max_book_checks)]):
        slug = r["market_slug"]
        if slug in book_by_slug:
            continue
        if idx > 0 and book_pause_s > 0:
            time.sleep(book_pause_s)
        try:
            bm = fetch_public_book_metrics(slug, client=pub_client)
            if bm:
                bm["book_source"] = "REST_L2"
                book_by_slug[slug] = bm
        except RuntimeError as exc:
            if "RATE_LIMIT" in str(exc):
                rate_limited = True
                break
        except Exception:
            continue

    # Re-score REST-verified candidates with true `/book` depth, OBI, microprice & Anti-Wall / Ghost-Book checks
    cand_by_slug = {c["market_slug"]: c for c in candidates}
    final_all: list[dict[str, Any]] = []
    ghost_blocked_count = 0
    for r in scored_pass1:
        slug = r["market_slug"]
        bm = book_by_slug.get(slug)
        cand_row = r
        if bm is not None and not r.get("book_verified"):
            r2 = _score_candidate_row(
                cand_by_slug[slug],
                sharp_by_slug=sharp_by_slug,
                model_by_slug=model_by_slug,
                inv_by_slug=inv_by_slug,
                factor_net_map=factor_net_map,
                futures_coherence_map=futures_coherence_map,
                book_metrics=bm,
            )
            if r2.get("wall_blocked") and not r.get("wall_blocked"):
                wall_blocked_count += 1
            live_bbo_by_slug[slug] = {
                "yes_bid": r2["yes_bid"],
                "yes_ask": r2["yes_ask"],
                "p_fair_yes": r2["p_fair_yes"],
                "toxicity_score": r2["toxicity_score"],
                "checked_utc": generated_utc,
            }
            cand_row = r2
        if cand_row["strategy_type"] == "NONE":
            continue
        # Block paper-thin / unverified unanchored ghost books from TWO_SIDED_SPREAD recommendations & Shadow MM
        if cand_row.get("ghost_book") and cand_row.get("strategy_type") == "TWO_SIDED_SPREAD":
            ghost_blocked_count += 1
            continue
        final_all.append(cand_row)

    final_all.sort(
        key=lambda r: (
            -(1 if r["book_verified"] else 0),
            -(1 if r["has_external_anchor"] else 0),
            -float(r["mm_score"]),
            r["toxicity_score"],
        )
    )

    u_caps = {"GAMES_ALTS": 35, "NFL_PROPS": 30, "FUTURES_AWARDS": 25}
    u_seen = {"GAMES_ALTS": 0, "NFL_PROPS": 0, "FUTURES_AWARDS": 0}
    final_quotes: list[dict[str, Any]] = []
    for q in final_all:
        u = str(q.get("universe") or "GAMES_ALTS")
        if u_seen.get(u, 0) < u_caps.get(u, 25):
            final_quotes.append(q)
            u_seen[u] = u_seen.get(u, 0) + 1
    for i, q in enumerate(final_quotes, start=1):
        q["rank"] = i

    by_universe = {
        u: sum(1 for q in final_quotes if q["universe"] == u)
        for u in ("GAMES_ALTS", "NFL_PROPS", "FUTURES_AWARDS")
    }
    by_strategy = {
        st: sum(1 for q in final_quotes if q["strategy_type"] == st)
        for st in ("TWO_SIDED_SPREAD", "DIRECTIONAL_MAKER")
    }

    shadow_summary: dict[str, Any] = {}
    if update_shadow:
        shadow_summary = update_shadow_mm_book(
            quotes=final_quotes,
            live_bbo_by_slug=live_bbo_by_slug,
            ledger_path=mm_dir / "shadow_mm_ledger.jsonl",
            summary_path=mm_dir / "shadow_mm_summary.json",
            now_utc=now_utc,
        )

    payload = {
        "generated_utc": generated_utc,
        "mode": "READ_ONLY_MAKER_SCAN_V3",
        "candidates_scanned": len(candidates),
        "books_verified": sum(1 for q in final_quotes if q.get("book_verified")),
        "ws_books_used": ws_books_used,
        "wall_blocked_count": wall_blocked_count,
        "ghost_blocked_count": ghost_blocked_count,
        "rate_limited": rate_limited,
        "ws_status": ws_status,
        "total_quotes": len(final_quotes),
        "by_universe": by_universe,
        "by_strategy": by_strategy,
        "factor_exposure": factor_exposure_summary,
        "quotes": final_quotes,
        "shadow_summary": shadow_summary,
    }

    if save:
        mm_dir.mkdir(parents=True, exist_ok=True)
        out_fp = mm_dir / "mm_quotes_latest.json"
        tmp = out_fp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(out_fp)

    return payload


# ---------------------------------------------------------------------------
# 6. 24/7 Queue-Aware Shadow Market-Maker Simulator & Adverse-Selection Tracker
# ---------------------------------------------------------------------------
def _load_shadow_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception:
        return []
    return rows


def _save_shadow_ledger(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(path)


def _check_conservative_maker_fill(
    quote: Mapping[str, Any],
    *,
    live_yes_bid: float,
    live_yes_ask: float,
    age_minutes: float,
) -> tuple[bool, str | None]:
    """Conservative, realistic queue-aware Maker fill model (zero fantasy fills).

    A resting bid at `q_px` fills ONLY if:
      1. Market crossed through our quote (`live_side_ask <= q_px`), OR
      2. Market traded down past our level (`live_side_bid < q_px`), OR
      3. We penny-jumped to #1 in queue (`queue_ahead_usd == 0`), rested >= 20 min,
         and live mid softened to within `1.5c` of our quote while top bid stayed at our level.
    """
    side = str(quote.get("side") or "YES").upper()
    q_px = float(quote.get("quote_price") or 0.0)
    if q_px <= 0.0:
        return False, None

    if side == "YES":
        s_bid = float(live_yes_bid)
        s_ask = float(live_yes_ask)
    else:
        s_bid = 1.0 - float(live_yes_ask)
        s_ask = 1.0 - float(live_yes_bid)
    s_mid = 0.5 * (s_bid + s_ask)

    if s_ask <= q_px + 1e-6:
        return True, "ASK_CROSSED"
    if s_bid < q_px - 1e-6:
        return True, "TRADED_THROUGH"
    if (
        bool(quote.get("is_front_of_queue"))
        and age_minutes >= 20.0
        and abs(s_bid - q_px) <= 1e-6
        and s_mid <= q_px + 0.015
    ):
        return True, "FRONT_QUEUE_PASSIVE"
    return False, None


def compute_hostile_stress_test(
    rows: Sequence[Mapping[str, Any]],
    *,
    adverse_multiplier: float = 2.0,
    queue_haircut_cents: float = 0.5,
    min_fills_for_pass: int = 15,
) -> dict[str, Any]:
    """Hostile Go/No-Go Stress Test (per institutional MM validation standards).

    Re-scores all filled Shadow MM trades under deliberately hostile assumptions:
      - $0 liquidity rewards / $0 maker rebates (raw quoting alpha only)
      - 2.0x adverse-selection multiplier on any negative post-fill markout
      - -0.5c extra queue-degradation / latency slippage haircut on every fill
    """
    filled = [r for r in rows if r.get("status") in {"FILLED", "SETTLED"}]
    n = len(filled)
    if n == 0:
        return {
            "verdict": "BUILDING_SAMPLE",
            "n_fills": 0,
            "min_fills_required": int(min_fills_for_pass),
            "base_pnl_usd": 0.0,
            "hostile_pnl_usd": 0.0,
            "hostile_avg_markout_cents": None,
            "assumptions": f"$0 rewards • {adverse_multiplier:.1f}x adverse markout • -{queue_haircut_cents:.1f}c queue haircut",
        }

    base_pnl = 0.0
    hostile_pnl = 0.0
    hostile_markouts: list[float] = []
    for r in filled:
        contracts = float(r.get("contracts") or 0.0)
        pnl = float(r.get("settled_pnl_usd") or 0.0) if r.get("status") == "SETTLED" else float(r.get("unrealized_pnl_usd") or 0.0)
        base_pnl += pnl

        mk = r.get("markout_cents")
        mk_f = float(mk) if mk is not None else 0.0
        # Hostile markout: amplify negative markouts by adverse_multiplier and subtract queue_haircut_cents
        h_mk = (mk_f * float(adverse_multiplier) if mk_f < 0 else mk_f) - float(queue_haircut_cents)
        hostile_markouts.append(h_mk)

        # Apply the incremental penalty in USD to base PnL
        extra_pen_cents = (mk_f - h_mk) if mk is not None else float(queue_haircut_cents)
        hostile_pnl += pnl - contracts * (max(0.0, extra_pen_cents) / 100.0)

    h_avg_mk = sum(hostile_markouts) / len(hostile_markouts)
    if n < int(min_fills_for_pass):
        verdict = "BUILDING_SAMPLE"
    elif hostile_pnl > 0.0 and h_avg_mk > -0.30:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    return {
        "verdict": verdict,
        "n_fills": n,
        "min_fills_required": int(min_fills_for_pass),
        "base_pnl_usd": round(base_pnl, 2),
        "hostile_pnl_usd": round(hostile_pnl, 2),
        "hostile_avg_markout_cents": round(h_avg_mk, 2),
        "assumptions": f"$0 rewards • {adverse_multiplier:.1f}x adverse markout • -{queue_haircut_cents:.1f}c queue haircut",
    }


def summarize_shadow_mm_ledger(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Shadow MM Scoreboard: Fill Rate, Multi-Horizon Markouts, Spread Captured, Hostile Stress & Net PnL."""
    open_q = [r for r in rows if r.get("status") == "OPEN"]
    filled_q = [r for r in rows if r.get("status") in {"FILLED", "SETTLED"}]
    settled_q = [r for r in rows if r.get("status") == "SETTLED"]
    canceled_toxic = [r for r in rows if r.get("status") == "CANCELED_TOXIC"]
    canceled_stale = [r for r in rows if r.get("status") == "CANCELED_STALE"]

    total_posted = len(rows)
    fill_rate = (len(filled_q) / total_posted * 100.0) if total_posted > 0 else 0.0

    spread_caps = [float(r["spread_captured_cents"]) for r in filled_q if r.get("spread_captured_cents") is not None]
    markouts = [float(r["markout_cents"]) for r in filled_q if r.get("markout_cents") is not None]

    # Multi-horizon post-fill markout averages (+5s, +30s, +5m, +20m, +30m, +60m, +4h, terminal)
    def _avg_h(key: str) -> float | None:
        vals = [float(r[key]) for r in filled_q if r.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    markout_horizons = {
        "m_5s": _avg_h("markout_5s_cents"),
        "m_30s": _avg_h("markout_30s_cents"),
        "m_5m": _avg_h("markout_5m_cents"),
        "m_20m": _avg_h("markout_20m_cents"),
        "m_30m": _avg_h("markout_30m_cents"),
        "m_60m": _avg_h("markout_60m_cents"),
        "m_240m": _avg_h("markout_240m_cents"),
        "terminal": _avg_h("markout_terminal_cents"),
    }

    hysteresis_holds = sum(int(r.get("hysteresis_holds") or 0) for r in rows)

    pair_sides: dict[str, list[Mapping[str, Any]]] = {}
    for r in filled_q:
        pid = str(r.get("pair_id") or "")
        if pid:
            pair_sides.setdefault(pid, []).append(r)
    matched_pairs = 0
    locked_pair_pnl = 0.0
    for pid, legs in pair_sides.items():
        sides = {str(x.get("side")) for x in legs}
        if {"YES", "NO"}.issubset(sides):
            matched_pairs += 1
            yes_l = next(x for x in legs if x.get("side") == "YES")
            no_l = next(x for x in legs if x.get("side") == "NO")
            c_min = min(float(yes_l.get("contracts") or 0.0), float(no_l.get("contracts") or 0.0))
            locked_pair_pnl += c_min * (1.0 - float(yes_l.get("quote_price") or 0.5) - float(no_l.get("quote_price") or 0.5))

    realized_pnl = sum(float(r.get("settled_pnl_usd") or 0.0) for r in settled_q)
    unrealized_pnl = sum(float(r.get("unrealized_pnl_usd") or 0.0) for r in filled_q if r.get("status") == "FILLED")
    total_pnl = realized_pnl + unrealized_pnl

    # Go/No-Go Fill Diagnostics: Bid/Ask asymmetry, picked-off rate, net edge/ct, WS queue verification
    yes_fills = sum(1 for r in filled_q if str(r.get("side") or "").upper() == "YES")
    no_fills = sum(1 for r in filled_q if str(r.get("side") or "").upper() == "NO")
    total_filled_contracts = sum(float(r.get("contracts") or 0.0) for r in filled_q)
    net_edge_per_ct = round((total_pnl / total_filled_contracts) * 100.0, 2) if total_filled_contracts > 0 else None

    if len(filled_q) < 4:
        bal_label = "BUILDING_SAMPLE"
    else:
        yes_share = yes_fills / len(filled_q)
        if yes_share >= 0.72:
            bal_label = "YES_HEAVY"
        elif yes_share <= 0.28:
            bal_label = "NO_HEAVY"
        else:
            bal_label = "BALANCED"

    move_tracked = [r for r in filled_q if r.get("preceded_by_price_move") is not None]
    move_hits = sum(1 for r in move_tracked if bool(r.get("preceded_by_price_move")))
    move_pct = round((move_hits / len(move_tracked)) * 100.0, 1) if move_tracked else None
    ws_verified_fills = sum(1 for r in filled_q if bool(r.get("ws_queue_verified")))
    wait_secs = [float(r["queue_wait_sec"]) for r in filled_q if r.get("queue_wait_sec") is not None]
    avg_wait_min = round((sum(wait_secs) / len(wait_secs)) / 60.0, 1) if wait_secs else None

    fill_diagnostics = {
        "yes_fills": yes_fills,
        "no_fills": no_fills,
        "bid_ask_balance_label": bal_label,
        "preceded_by_move_count": move_hits,
        "preceded_by_move_tracked": len(move_tracked),
        "preceded_by_move_pct": move_pct,
        "ws_queue_verified_fills": ws_verified_fills,
        "net_edge_per_contract_cents": net_edge_per_ct,
        "total_filled_contracts": round(total_filled_contracts, 1),
        "avg_queue_wait_min": avg_wait_min,
    }

    by_strategy: dict[str, dict[str, Any]] = {}
    for st in ("TWO_SIDED_SPREAD", "DIRECTIONAL_MAKER"):
        sub = [r for r in rows if r.get("strategy_type") == st]
        sub_f = [r for r in sub if r.get("status") in {"FILLED", "SETTLED"}]
        sub_mk = [float(r["markout_cents"]) for r in sub_f if r.get("markout_cents") is not None]
        sub_pnl = sum(
            float(r.get("settled_pnl_usd") or 0.0) if r.get("status") == "SETTLED" else float(r.get("unrealized_pnl_usd") or 0.0)
            for r in sub_f
        )
        by_strategy[st] = {
            "posted": len(sub),
            "filled": len(sub_f),
            "fill_rate_pct": round((len(sub_f) / len(sub) * 100.0), 1) if sub else 0.0,
            "avg_markout_cents": round(sum(sub_mk) / len(sub_mk), 2) if sub_mk else None,
            "net_pnl_usd": round(sub_pnl, 2),
        }

    hostile_stress = compute_hostile_stress_test(rows)
    recent = list(reversed(list(rows)[-25:]))
    return {
        "updated_utc": _utc_now(),
        "total_posted": total_posted,
        "open_quotes": len(open_q),
        "filled_quotes": len(filled_q),
        "settled_quotes": len(settled_q),
        "fill_rate_pct": round(fill_rate, 1),
        "matched_round_trips": matched_pairs,
        "locked_round_trip_pnl_usd": round(locked_pair_pnl, 2),
        "toxic_pulls_avoided": len(canceled_toxic),
        "stale_cancels": len(canceled_stale),
        "hysteresis_holds": hysteresis_holds,
        "avg_spread_captured_cents": round(sum(spread_caps) / len(spread_caps), 2) if spread_caps else None,
        "avg_markout_cents": round(sum(markouts) / len(markouts), 2) if markouts else None,
        "markout_horizons": markout_horizons,
        "fill_diagnostics": fill_diagnostics,
        "hostile_stress": hostile_stress,
        "realized_pnl_usd": round(realized_pnl, 2),
        "unrealized_pnl_usd": round(unrealized_pnl, 2),
        "total_shadow_pnl_usd": round(total_pnl, 2),
        "by_strategy": by_strategy,
        "recent_quotes": recent,
    }


def update_shadow_mm_book(
    *,
    quotes: Sequence[Mapping[str, Any]],
    live_bbo_by_slug: Mapping[str, Mapping[str, Any]],
    ledger_path: Path = DEFAULT_SHADOW_LEDGER_PATH,
    summary_path: Path = DEFAULT_SHADOW_SUMMARY_PATH,
    notional_per_leg_usd: float = 50.0,
    max_open_quotes: int = 24,
    max_new_per_tick: int = 6,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Advance the strictly read-only Shadow MM book by 1 tick: fills, multi-horizon markouts, hysteresis & toxic pulls."""
    from betting_analyst.pm_us_ws_recorder import shadow_ledger_lock

    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    lock_path = Path(ledger_path).parent / "shadow_mm.lock"

    with shadow_ledger_lock(lock_path):
        rows = _load_shadow_ledger(ledger_path)

        # 1. Update existing OPEN and FILLED shadow quotes against current live BBO
        for r in rows:
            st = r.get("status")
            if st not in {"OPEN", "FILLED"}:
                continue
            slug = str(r.get("market_slug") or "")
            side = str(r.get("side") or "YES").upper()
            q_px = float(r.get("quote_price") or 0.5)
            contracts = float(r.get("contracts") or 0.0)

            bbo = live_bbo_by_slug.get(slug)
            if not bbo:
                if st == "OPEN":
                    posted_dt = _parse_iso_utc(r.get("posted_utc"))
                    if posted_dt and (now - posted_dt).total_seconds() > 36 * 3600:
                        r["status"] = "EXPIRED"
                        r["closed_utc"] = now_iso
                continue

            yb = float(bbo["yes_bid"])
            ya = float(bbo["yes_ask"])
            live_mid_side = 0.5 * (yb + ya) if side == "YES" else (1.0 - 0.5 * (yb + ya))
            live_fair_side = float(bbo.get("p_fair_yes", 0.5)) if side == "YES" else (1.0 - float(bbo.get("p_fair_yes", 0.5)))
            tox_score = int(bbo.get("toxicity_score") or 0)

            if st == "OPEN":
                posted_dt = _parse_iso_utc(r.get("posted_utc"))
                age_min = ((now - posted_dt).total_seconds() / 60.0) if posted_dt else 0.0

                # Auto-pull BEFORE checking fills if Toxicity Shield tripped (>=70)
                if tox_score >= 70:
                    r["status"] = "CANCELED_TOXIC"
                    r["cancel_reason"] = f"Toxicity Shield ({tox_score})"
                    r["closed_utc"] = now_iso
                    continue

                # Queue Hysteresis: hold queue priority for small fair moves (0.5c–2.5c), cancel only if >2.5c underwater
                if live_fair_side < q_px - 0.025:
                    r["status"] = "CANCELED_STALE"
                    r["cancel_reason"] = f"Fair moved to {live_fair_side*100:.1f}c (< bid {q_px*100:.1f}c)"
                    r["closed_utc"] = now_iso
                    continue
                elif live_fair_side < q_px - 0.005:
                    r["hysteresis_holds"] = int(r.get("hysteresis_holds") or 0) + 1

                filled, reason = _check_conservative_maker_fill(
                    r,
                    live_yes_bid=yb,
                    live_yes_ask=ya,
                    age_minutes=age_min,
                )
                if filled:
                    mk_now = round((live_mid_side - q_px) * 100.0, 2)
                    wait_sec = round(max(0.0, (now - posted_dt).total_seconds()), 1) if posted_dt else None
                    r["status"] = "FILLED"
                    r["filled_utc"] = now_iso
                    r["fill_reason"] = reason
                    r["ws_queue_verified"] = bool(r.get("ws_queue_verified", False))
                    r["fill_mid_side"] = round(live_mid_side, 4)
                    r["spread_captured_cents"] = round((float(r.get("entry_mid_side") or live_mid_side) - q_px) * 100.0, 2)
                    r["latest_mid_side"] = round(live_mid_side, 4)
                    r["markout_cents"] = mk_now
                    r["unrealized_pnl_usd"] = round(contracts * (live_mid_side - q_px), 2)
                    r["queue_wait_sec"] = wait_sec
            elif st == "FILLED":
                mk_now = round((live_mid_side - q_px) * 100.0, 2)
                r["latest_mid_side"] = round(live_mid_side, 4)
                r["markout_cents"] = mk_now
                r["unrealized_pnl_usd"] = round(contracts * (live_mid_side - q_px), 2)

                # Stamp multi-horizon post-fill markout checkpoints (+20m, +30m, +60m, +4h)
                filled_dt = _parse_iso_utc(r.get("filled_utc"))
                since_fill_min = ((now - filled_dt).total_seconds() / 60.0) if filled_dt else 0.0
                if since_fill_min >= 18.0 and r.get("markout_20m_cents") is None:
                    r["markout_20m_cents"] = mk_now
                if since_fill_min >= 28.0 and r.get("markout_30m_cents") is None:
                    r["markout_30m_cents"] = mk_now
                if since_fill_min >= 55.0 and r.get("markout_60m_cents") is None:
                    r["markout_60m_cents"] = mk_now
                if since_fill_min >= 220.0 and r.get("markout_240m_cents") is None:
                    r["markout_240m_cents"] = mk_now

                if live_mid_side >= 0.99:
                    r["status"] = "SETTLED"
                    r["settled_utc"] = now_iso
                    r["markout_terminal_cents"] = round((1.0 - q_px) * 100.0, 2)
                    r["settled_pnl_usd"] = round(contracts * (1.0 - q_px), 2)
                    r["unrealized_pnl_usd"] = 0.0
                elif live_mid_side <= 0.01:
                    r["status"] = "SETTLED"
                    r["settled_utc"] = now_iso
                    r["markout_terminal_cents"] = round(-q_px * 100.0, 2)
                    r["settled_pnl_usd"] = round(-contracts * q_px, 2)
                    r["unrealized_pnl_usd"] = 0.0

        # 2. Post new safe virtual resting Maker quotes (strictly read-only shadow ledger)
        active_keys = {
            (str(r.get("market_slug")), str(r.get("side")))
            for r in rows
            if r.get("status") in {"OPEN", "FILLED"}
        }
        cur_open = sum(1 for r in rows if r.get("status") == "OPEN")
        added = 0

        for q in quotes:
            if cur_open >= int(max_open_quotes) or added >= int(max_new_per_tick):
                break
            if int(q.get("toxicity_score") or 0) >= 60:
                continue
            slug = str(q.get("market_slug") or "")
            st = str(q.get("strategy_type") or "")
            mid_yes = float(q.get("pm_mid_yes") or 0.5)

            if st == "TWO_SIDED_SPREAD" and q.get("two_sided"):
                ts = q["two_sided"]
                if (slug, "YES") in active_keys or (slug, "NO") in active_keys:
                    continue
                pair_id = f"mm_{uuid.uuid4().hex[:10]}"
                for side_lbl, px_key, prio_key, qa_key, entry_mid in (
                    ("YES", "yes_bid_quote", "yes_queue_priority", "yes_queue_ahead_usd", mid_yes),
                    ("NO", "no_bid_quote", "no_queue_priority", "no_queue_ahead_usd", 1.0 - mid_yes),
                ):
                    q_px = float(ts[px_key])
                    contracts = round(float(notional_per_leg_usd) / max(0.02, q_px), 2)
                    is_front = str(ts.get(prio_key) or "").startswith("FRONT")
                    qa_val = ts.get(qa_key)
                    rem_qa = 0.0 if is_front else (float(qa_val) if qa_val is not None else 500.0)
                    rows.append(
                        {
                            "shadow_id": f"{pair_id}_{side_lbl.lower()}",
                            "pair_id": pair_id,
                            "posted_utc": now_iso,
                            "status": "OPEN",
                            "strategy_type": "TWO_SIDED_SPREAD",
                            "universe": q.get("universe"),
                            "sport": q.get("sport"),
                            "event_title": q.get("event_title"),
                            "question": q.get("question"),
                            "market_slug": slug,
                            "side": side_lbl,
                            "quote_price": round(q_px, 4),
                            "contracts": contracts,
                            "notional_usd": round(contracts * q_px, 2),
                            "entry_mid_side": round(entry_mid, 4),
                            "is_front_of_queue": is_front,
                            "queue_ahead_usd": qa_val,
                            "remaining_queue_ahead_usd": round(rem_qa, 2),
                            "traded_through_usd": 0.0,
                            "expected_capture_cents": ts.get("spread_capture_cents"),
                            "reward_eligible": bool(q.get("reward_eligible", False)),
                        }
                    )
                    active_keys.add((slug, side_lbl))
                    cur_open += 1
                    added += 1
            elif st == "DIRECTIONAL_MAKER" and q.get("directional"):
                dm = q["directional"]
                side_lbl = str(dm["side"]).upper()
                if (slug, side_lbl) in active_keys:
                    continue
                q_px = float(dm["bid_quote"])
                contracts = round(float(notional_per_leg_usd) / max(0.02, q_px), 2)
                entry_mid = mid_yes if side_lbl == "YES" else (1.0 - mid_yes)
                is_front = str(dm.get("queue_priority") or "").startswith("FRONT")
                qa_val = dm.get("queue_ahead_usd")
                rem_qa = 0.0 if is_front else (float(qa_val) if qa_val is not None else 500.0)
                rows.append(
                    {
                        "shadow_id": f"mm_{uuid.uuid4().hex[:10]}_{side_lbl.lower()}",
                        "pair_id": None,
                        "posted_utc": now_iso,
                        "status": "OPEN",
                        "strategy_type": "DIRECTIONAL_MAKER",
                        "universe": q.get("universe"),
                        "sport": q.get("sport"),
                        "event_title": q.get("event_title"),
                        "question": q.get("question"),
                        "market_slug": slug,
                        "side": side_lbl,
                        "quote_price": round(q_px, 4),
                        "contracts": contracts,
                        "notional_usd": round(contracts * q_px, 2),
                        "entry_mid_side": round(entry_mid, 4),
                        "is_front_of_queue": is_front,
                        "queue_ahead_usd": qa_val,
                        "remaining_queue_ahead_usd": round(rem_qa, 2),
                        "traded_through_usd": 0.0,
                        "expected_ev_pct": dm.get("maker_ev_pct"),
                        "reward_eligible": bool(q.get("reward_eligible", False)),
                    }
                )
                active_keys.add((slug, side_lbl))
                cur_open += 1
                added += 1

        rows = rows[-500:]
        _save_shadow_ledger(rows, ledger_path)
        summary = summarize_shadow_mm_ledger(rows)

        summary_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = summary_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp.replace(summary_path)
        return summary


def load_latest_mm_payload(
    *,
    mm_dir: Path = DEFAULT_MM_DIR,
    account_positions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load persisted MM quotes & shadow summary (recomputing live direct + correlated factor skew and WS status)."""
    from betting_analyst.pm_us_ws_recorder import load_fresh_ws_books

    q_path = mm_dir / "mm_quotes_latest.json"
    s_path = mm_dir / "shadow_mm_summary.json"
    _, ws_status = load_fresh_ws_books(ws_books_path=mm_dir / "ws_books_latest.json", max_age_seconds=300.0)
    payload: dict[str, Any] = {
        "generated_utc": None,
        "candidates_scanned": 0,
        "books_verified": 0,
        "ws_books_used": 0,
        "wall_blocked_count": 0,
        "ws_status": ws_status,
        "total_quotes": 0,
        "by_universe": {"GAMES_ALTS": 0, "NFL_PROPS": 0, "FUTURES_AWARDS": 0},
        "by_strategy": {"TWO_SIDED_SPREAD": 0, "DIRECTIONAL_MAKER": 0},
        "factor_exposure": [],
        "quotes": [],
        "shadow_summary": summarize_shadow_mm_ledger([]),
    }
    if q_path.exists():
        try:
            payload = json.loads(q_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    if s_path.exists():
        try:
            payload["shadow_summary"] = json.loads(s_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    payload["ws_status"] = ws_status
    if "fill_diagnostics" not in (payload.get("shadow_summary") or {}):
        ledger_p = mm_dir / "shadow_mm_ledger.jsonl"
        if ledger_p.exists():
            payload["shadow_summary"] = summarize_shadow_mm_ledger(_load_shadow_ledger(ledger_p))

    # Refresh direct + correlated factor exposure & skew live against current account positions!
    if account_positions:
        inv_map = _inventory_map_from_positions(account_positions)
        factor_net, factor_summary = compute_correlated_factor_exposure(account_positions)
        payload["factor_exposure"] = factor_summary
        if (inv_map or factor_net) and payload.get("quotes"):
            updated: list[dict[str, Any]] = []
            for q in payload["quotes"]:
                slug = str(q.get("market_slug") or "")
                net_usd = float(inv_map.get(slug, 0.0))
                factors = q.get("factors") or extract_market_factors(
                    slug,
                    event_slug=str(q.get("event_slug") or ""),
                    question=str(q.get("question") or ""),
                )
                corr_usd = 0.0
                dom_factor = None
                best_abs = 0.0
                for f in factors:
                    raw_f = float(factor_net.get(f, 0.0))
                    excl_self = raw_f - net_usd if abs(net_usd) > 0 else raw_f
                    w = 0.45 if f.startswith("CONF:") else 1.0
                    eff_f = excl_self * w
                    if abs(eff_f) > best_abs:
                        best_abs = abs(eff_f)
                        corr_usd = eff_f
                        dom_factor = f
                if abs(net_usd - float(q.get("held_net_yes_usd") or 0.0)) > 0.5 or abs(corr_usd - float(q.get("correlated_yes_usd") or 0.0)) > 1.0:
                    max_inv = 500.0 if q.get("universe") == "FUTURES_AWARDS" else 250.0
                    as_q = compute_avellaneda_stoikov_quotes(
                        p_fair_yes=float(q.get("p_fair_yes") or 0.5),
                        sigma_fair=float(q.get("sigma_fair") or 0.03),
                        yes_bid=float(q.get("yes_bid") or 0.49),
                        yes_ask=float(q.get("yes_ask") or 0.51),
                        tick=float(q.get("tick") or 0.01),
                        toxicity_score=int(q.get("toxicity_score") or 0),
                        obi=float(q.get("obi") or 0.0),
                        net_yes_usd=net_usd,
                        correlated_yes_usd=corr_usd,
                        max_inventory_usd=max_inv,
                        book_dispersion=float(q.get("book_dispersion_pct") or 0.0) / 100.0,
                        has_external_anchor=bool(q.get("has_external_anchor", False)),
                    )
                    q = {
                        **q,
                        "held_net_yes_usd": round(net_usd, 2),
                        "correlated_yes_usd": round(corr_usd, 2),
                        "dominant_factor": dom_factor,
                        "factors": factors,
                        **as_q,
                    }
                updated.append(q)
            payload["quotes"] = updated
    return payload


def format_mm_table(payload: Mapping[str, Any], top_n: int = 20) -> str:
    quotes = list(payload.get("quotes") or [])[:top_n]
    ts = payload.get("generated_utc") or ""
    lines = [
        f"\nPOLYMARKET US QUANT MARKET-MAKER SCAN (Strictly Read-Only, $0 Maker Fee) @ {ts}",
        f"Scanned {payload.get('candidates_scanned', 0)} markets | Verified {payload.get('books_verified', 0)} live books | Found {payload.get('total_quotes', 0)} Maker quotes",
        "=" * 134,
        f"{'#':>2} {'MODE':<13} {'UNIV':<10} {'SPT':<10} {'MARKET':<34} {'BBO (YES)':<13} {'MAKER QUOTE(S)':<24} {'EDGE/CAP':>9} {'TOX':>4}",
        "-" * 134,
    ]
    for q in quotes:
        mode = "2-SIDED" if q["strategy_type"] == "TWO_SIDED_SPREAD" else "DIR MAKER"
        bbo_s = f"{q['yes_bid']*100:.1f}/{q['yes_ask']*100:.1f}c"
        if q["strategy_type"] == "TWO_SIDED_SPREAD" and q.get("two_sided"):
            ts_q = q["two_sided"]
            mq_s = f"Y@{ts_q['yes_bid_quote']*100:.1f}c + N@{ts_q['no_bid_quote']*100:.1f}c"
            ec_s = f"+{ts_q['spread_capture_cents']:.1f}c"
        elif q.get("directional"):
            dm = q["directional"]
            mq_s = f"{dm['side']}@{dm['bid_quote']*100:.1f}c ({'#' if dm['queue_priority'].startswith('FRONT') else 'J'})"
            ec_s = f"+{dm['maker_ev_pct']:.1f}%"
        else:
            mq_s, ec_s = "-", "-"
        lines.append(
            f"{q.get('rank', 0):>2} {mode:<13} {str(q.get('universe',''))[:10]:<10} {str(q.get('sport',''))[:10]:<10} "
            f"{str(q.get('question',''))[:34]:<34} {bbo_s:<13} {mq_s:<24} {ec_s:>9} {int(q.get('toxicity_score',0)):>4}"
        )
    lines.append("-" * 134)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read-Only Polymarket US Avellaneda-Stoikov Market-Maker Scanner & Shadow Simulator")
    parser.add_argument("--top", type=int, default=20, help="Rows to display")
    parser.add_argument("--max-books", type=int, default=24, help="Max live /book depth checks (rate-limit safe)")
    parser.add_argument("--no-shadow", action="store_true", help="Skip updating shadow MM ledger")
    parser.add_argument("--no-save", action="store_true", help="Do not write data/mm/mm_quotes_latest.json")
    args = parser.parse_args(argv)

    res = run_mm_scan(
        max_book_checks=args.max_books,
        update_shadow=not args.no_shadow,
        save=not args.no_save,
    )
    print(format_mm_table(res, top_n=args.top))
    sh = res.get("shadow_summary") or {}
    if sh:
        print(
            f"[Shadow MM] Open={sh.get('open_quotes', 0)} | Filled={sh.get('filled_quotes', 0)} "
            f"({sh.get('fill_rate_pct', 0):.1f}%) | Round-Trips={sh.get('matched_round_trips', 0)} | "
            f"Toxic Pulls={sh.get('toxic_pulls_avoided', 0)} | Shadow PnL=${sh.get('total_shadow_pnl_usd', 0):+.2f}"
        )


if __name__ == "__main__":
    main()
