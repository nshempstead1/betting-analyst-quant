"""Polymarket Free Public Sports Scanner (NFL, NBA, NHL) — Zero API Key Required.

Pulls live moneyline, spread/alt-spread, and total/alt-total markets directly from
Polymarket's public Gamma API (`gamma-api.polymarket.com`), runs the Stage 4/5/6
ML + 25,000-sim Monte Carlo projection engine, and outputs exact share-price EV%,
Taker Ask vs Maker Bid pricing, and correlation-capped Kelly stakes.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from betting_analyst.ev_scanner import (
    _build_latest_team_state,
    _load_cached_sport,
    normalize_team_code,
    project_upcoming_matchup,
)
from betting_analyst.models import MultiSportEnsemble
from betting_analyst.stage1_odds import prob_to_american
from betting_analyst.stage6_calibrate import blend_with_market

GAMMA_API_BASE = "https://gamma-api.polymarket.com"

# Default series IDs from https://gamma-api.polymarket.com/sports (auto-refreshed when online)
DEFAULT_POLYMARKET_SERIES: dict[str, str] = {
    "NFL": "12185",
    "NBA": "10345",
    "NHL": "10346",
}

# Polymarket slug-specific team code aliases
_POLY_SLUG_ALIASES: dict[str, dict[str, str]] = {
    "NHL": {
        "las": "VGK",
        "mon": "MTL",
        "sj": "SJS",
        "tb": "TBL",
        "nj": "NJD",
        "la": "LAK",
        "was": "WSH",
        "cal": "CGY",
        "utah": "UTA",
        "clb": "CBJ",
        "cbj": "CBJ",
        "fla": "FLA",
        "wpg": "WPG",
    },
    "NFL": {
        "lar": "LA",
        "jac": "JAX",
        "was": "WAS",
        "wsh": "WAS",
        "gb": "GB",
        "kc": "KC",
        "ne": "NE",
        "no": "NO",
        "sf": "SF",
        "tb": "TB",
        "lv": "LV",
    },
    "NBA": {
        "gs": "GSW",
        "no": "NOP",
        "ny": "NYK",
        "sa": "SAS",
        "utah": "UTA",
        "pho": "PHX",
        "bkn": "BKN",
        "brk": "BKN",
    },
}

_EXCLUDED_PERIOD_PATTERN = re.compile(
    r"\b(1h|2h|1q|2q|3q|4q|1p|2p|3p|(?:1st|2nd|3rd|4th|first|second|third|fourth)\s+(?:half|quarter|period)|player|props?|td|yards|points scored|rebounds|assists|shots on goal|both teams|team total)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PolymarketMarketQuote:
    event_id: str
    event_slug: str
    event_title: str
    end_date: str
    sport: str
    away_team: str
    home_team: str
    market_type: str  # "ML", "SPREAD", "TOTAL"
    question: str
    line: float | None  # Home spread for SPREAD, game total for TOTAL, None for ML
    outcome_a_label: str
    outcome_b_label: str
    outcome_a_is_home: bool | None  # True if outcome_a = home (ML/SPREAD), None for TOTAL (Over/Under)
    price_a_mid: float
    price_b_mid: float
    ask_a: float
    bid_a: float
    ask_b: float
    bid_b: float
    volume_usd: float
    token_id_a: str = ""
    token_id_b: str = ""
    condition_id: str = ""
    tick_size: str = "0.01"
    neg_risk: bool = False


@dataclass(frozen=True)
class PolymarketEVPlay:
    sport: str
    matchup: str
    event_slug: str
    market_type: str
    selection: str
    line: float | None
    ask_cents: float
    bid_cents: float
    maker_bid_cents: float
    mid_prob: float
    raw_model_prob: float
    blended_prob: float
    fair_cents: float
    edge_pts: float
    taker_ev_pct: float
    maker_ev_pct: float
    kelly_pct: float
    recommended_usd: float
    est_shares: float
    volume_usd: float
    sim_away_score: float
    sim_home_score: float
    confidence_tier: str
    notes: str = ""
    token_id: str = ""
    tick_size: str = "0.01"
    neg_risk: bool = False

    @property
    def url(self) -> str:
        return f"https://polymarket.com/event/{self.event_slug}"


def _parse_json_list(val: Any) -> list[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _resolve_poly_team(sport: str, raw: str) -> str:
    s = sport.strip().upper()
    low = raw.strip().lower()
    if low in _POLY_SLUG_ALIASES.get(s, {}):
        return _POLY_SLUG_ALIASES[s][low]
    return normalize_team_code(s, raw)


def polymarket_ev_pct(win_prob: float, share_price: float) -> float:
    """Exact expected return (%) buying a Polymarket share at `share_price` (0..1) paying $1.00."""
    if not 0.0 < share_price < 1.0:
        raise ValueError("share_price must be strictly between 0 and 1.")
    return ((win_prob / share_price) - 1.0) * 100.0


def polymarket_kelly_fraction(
    win_prob: float,
    share_price: float,
    fraction: float = 0.25,
) -> float:
    """Exact fractional Kelly bankroll stake for a Polymarket binary share priced at `share_price`.

    Full Kelly f* = (p - c) / (1 - c) since net profit ratio b = (1 - c) / c.
    """
    if not 0.0 < share_price < 1.0:
        raise ValueError("share_price must be strictly between 0 and 1.")
    full_kelly = (win_prob - share_price) / (1.0 - share_price)
    return max(0.0, full_kelly * fraction)


def fetch_polymarket_series_ids(timeout: int = 15) -> dict[str, str]:
    """Fetch live NFL/NBA/NHL series IDs from Polymarket `/sports` (with safe fallback)."""
    import requests

    out = dict(DEFAULT_POLYMARKET_SERIES)
    try:
        resp = requests.get(f"{GAMMA_API_BASE}/sports", timeout=timeout)
        resp.raise_for_status()
        for item in resp.json():
            sp = str(item.get("sport", "")).upper()
            series = item.get("series")
            if sp in out and series:
                out[sp] = str(series)
    except Exception:
        pass
    return out


def fetch_polymarket_events(
    sport: str,
    limit: int = 40,
    series_id: str | None = None,
    timeout: int = 20,
) -> list[dict[str, Any]]:
    """Fetch active upcoming game events for NFL, NBA, or NHL from Polymarket Gamma API (FREE)."""
    import requests

    s = sport.strip().upper()
    if s not in DEFAULT_POLYMARKET_SERIES:
        raise ValueError(f"Unsupported sport '{sport}'. Expected NFL, NBA, or NHL.")

    sid = series_id or fetch_polymarket_series_ids(timeout=timeout).get(s, DEFAULT_POLYMARKET_SERIES[s])
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    resp = requests.get(
        f"{GAMMA_API_BASE}/events",
        params={
            "series_id": sid,
            "active": "true",
            "closed": "false",
            "end_date_min": now_iso,
            "limit": limit,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data if isinstance(data, list) else []


def parse_polymarket_events(
    events: Sequence[dict[str, Any]],
    sport: str,
    min_volume_usd: float = 0.0,
) -> list[PolymarketMarketQuote]:
    """Parse Polymarket sports events into structured full-game ML, Spread, and Total quotes."""
    s = sport.strip().upper()
    quotes: list[PolymarketMarketQuote] = []

    for ev in events:
        ev_id = str(ev.get("id", ""))
        slug = str(ev.get("slug", ""))
        title = str(ev.get("title", ""))
        end_date = str(ev.get("endDate", ""))
        markets = ev.get("markets", [])
        if not markets:
            continue

        # Identify (away_team, home_team) from moneyline outcomes first (Polymarket ordering = "away"),
        # falling back to event slug `{sport}-{away}-{home}-{date}`
        away_code = ""
        home_code = ""
        ml_market = next(
            (
                m
                for m in markets
                if str(m.get("sportsMarketType", "")).lower() == "moneyline"
                and not _EXCLUDED_PERIOD_PATTERN.search(str(m.get("question", "")))
            ),
            None,
        )
        if ml_market is not None:
            ml_outs = _parse_json_list(ml_market.get("outcomes"))
            if len(ml_outs) == 2:
                away_code = _resolve_poly_team(s, str(ml_outs[0]))
                home_code = _resolve_poly_team(s, str(ml_outs[1]))

        if not away_code or not home_code:
            parts = slug.split("-")
            if len(parts) >= 4 and parts[0].lower() == s.lower():
                away_code = _resolve_poly_team(s, parts[1])
                home_code = _resolve_poly_team(s, parts[2])
        if not away_code or not home_code or away_code == home_code:
            continue

        for m in markets:
            if m.get("closed") is True or m.get("active") is False:
                continue
            mtype_raw = str(m.get("sportsMarketType", "")).lower()
            question = str(m.get("question", ""))
            if mtype_raw not in {"moneyline", "spreads", "totals"}:
                continue
            if _EXCLUDED_PERIOD_PATTERN.search(question):
                continue

            outs = _parse_json_list(m.get("outcomes"))
            prices_raw = _parse_json_list(m.get("outcomePrices"))
            if len(outs) != 2 or len(prices_raw) != 2:
                continue
            try:
                p0 = float(prices_raw[0])
                p1 = float(prices_raw[1])
            except (TypeError, ValueError):
                continue

            # Filter already-settled or extreme non-actionable markets
            if not (0.025 <= p0 <= 0.975 and 0.025 <= p1 <= 0.975):
                continue

            vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
            if vol < min_volume_usd:
                continue

            # Polymarket Gamma bestBid/bestAsk apply to outcome 0; outcome 1 is the complement book
            raw_bid0 = m.get("bestBid")
            raw_ask0 = m.get("bestAsk")
            bid_a = float(raw_bid0) if raw_bid0 is not None and 0.01 <= float(raw_bid0) <= 0.99 else max(0.01, p0 - 0.01)
            ask_a = float(raw_ask0) if raw_ask0 is not None and 0.01 <= float(raw_ask0) <= 0.99 else min(0.99, p0 + 0.01)
            # Ensure sane bid <= ask ordering
            if ask_a < bid_a:
                bid_a, ask_a = min(bid_a, p0), max(ask_a, p0)
            bid_b = round(max(0.01, 1.0 - ask_a), 4)
            ask_b = round(min(0.99, 1.0 - bid_a), 4)
            mid_a = round(0.5 * (bid_a + ask_a), 4) if (raw_bid0 is not None and raw_ask0 is not None) else round(p0, 4)
            mid_b = round(1.0 - mid_a, 4)

            out0_str = str(outs[0]).strip()
            out1_str = str(outs[1]).strip()
            clob_ids = _parse_json_list(m.get("clobTokenIds"))
            tok_a = str(clob_ids[0]) if len(clob_ids) >= 2 else ""
            tok_b = str(clob_ids[1]) if len(clob_ids) >= 2 else ""
            cond_id = str(m.get("conditionId") or "")
            tick_sz = str(m.get("orderPriceMinTickSize") or "0.01")
            neg_risk_flag = bool(m.get("negRisk", ev.get("negRisk", False)))

            if mtype_raw == "moneyline":
                c0 = _resolve_poly_team(s, out0_str)
                is_home_a = c0 == home_code
                quotes.append(
                    PolymarketMarketQuote(
                        event_id=ev_id,
                        event_slug=slug,
                        event_title=title,
                        end_date=end_date,
                        sport=s,
                        away_team=away_code,
                        home_team=home_code,
                        market_type="ML",
                        question=question,
                        line=None,
                        outcome_a_label=home_code if is_home_a else away_code,
                        outcome_b_label=away_code if is_home_a else home_code,
                        outcome_a_is_home=is_home_a,
                        price_a_mid=mid_a,
                        price_b_mid=mid_b,
                        ask_a=round(ask_a, 4),
                        bid_a=round(bid_a, 4),
                        ask_b=round(ask_b, 4),
                        bid_b=round(bid_b, 4),
                        volume_usd=round(vol, 2),
                        token_id_a=tok_a,
                        token_id_b=tok_b,
                        condition_id=cond_id,
                        tick_size=tick_sz,
                        neg_risk=neg_risk_flag,
                    )
                )

            elif mtype_raw == "spreads":
                raw_line = m.get("line")
                if raw_line is None:
                    continue
                line_val = float(raw_line)
                c0 = _resolve_poly_team(s, out0_str)
                c1 = _resolve_poly_team(s, out1_str)
                # Polymarket spread `line` is the handicap applied to outcomes[0] (usually negative favorite)
                # Verify against question text e.g. "Spread: Hornets (-2.5)" -> outcomes[0] gets -2.5
                if c0 == home_code:
                    is_home_a = True
                    home_spread = line_val
                    label_a = f"{home_code} {line_val:+.1f}"
                    label_b = f"{away_code} {-line_val:+.1f}"
                elif c1 == home_code:
                    is_home_a = False
                    home_spread = -line_val
                    label_a = f"{away_code} {line_val:+.1f}"
                    label_b = f"{home_code} {-line_val:+.1f}"
                else:
                    continue

                quotes.append(
                    PolymarketMarketQuote(
                        event_id=ev_id,
                        event_slug=slug,
                        event_title=title,
                        end_date=end_date,
                        sport=s,
                        away_team=away_code,
                        home_team=home_code,
                        market_type="SPREAD",
                        question=question,
                        line=home_spread,
                        outcome_a_label=label_a,
                        outcome_b_label=label_b,
                        outcome_a_is_home=is_home_a,
                        price_a_mid=mid_a,
                        price_b_mid=mid_b,
                        ask_a=round(ask_a, 4),
                        bid_a=round(bid_a, 4),
                        ask_b=round(ask_b, 4),
                        bid_b=round(bid_b, 4),
                        volume_usd=round(vol, 2),
                        token_id_a=tok_a,
                        token_id_b=tok_b,
                        condition_id=cond_id,
                        tick_size=tick_sz,
                        neg_risk=neg_risk_flag,
                    )
                )

            elif mtype_raw == "totals":
                raw_line = m.get("line")
                if raw_line is None:
                    continue
                tot_line = float(raw_line)
                if out0_str.lower() != "over":
                    continue
                quotes.append(
                    PolymarketMarketQuote(
                        event_id=ev_id,
                        event_slug=slug,
                        event_title=title,
                        end_date=end_date,
                        sport=s,
                        away_team=away_code,
                        home_team=home_code,
                        market_type="TOTAL",
                        question=question,
                        line=tot_line,
                        outcome_a_label=f"Over {tot_line:.1f}",
                        outcome_b_label=f"Under {tot_line:.1f}",
                        outcome_a_is_home=None,
                        price_a_mid=mid_a,
                        price_b_mid=mid_b,
                        ask_a=round(ask_a, 4),
                        bid_a=round(bid_a, 4),
                        ask_b=round(ask_b, 4),
                        bid_b=round(bid_b, 4),
                        volume_usd=round(vol, 2),
                        token_id_a=tok_a,
                        token_id_b=tok_b,
                        condition_id=cond_id,
                        tick_size=tick_sz,
                        neg_risk=neg_risk_flag,
                    )
                )

    return quotes


def scan_polymarket_quotes(
    sport: str,
    quotes: Sequence[PolymarketMarketQuote],
    df_history: pd.DataFrame,
    ensemble: MultiSportEnsemble,
    bankroll: float = 1000.0,
    min_ev_pct: float = 2.5,
    min_edge_pts: float = 1.5,
    max_spread_cents: float = 8.0,
    max_raw_disagreement_pct: float = 15.0,
    market_blend_weight: float = 0.45,
    kelly_mult: float = 0.25,
    max_bet_pct: float = 0.03,
    max_slate_exposure: float = 0.15,
    n_sims: int = 25_000,
) -> list[PolymarketEVPlay]:
    """Run ML + 25k Monte Carlo across ALL Polymarket ML, Spread/Alt-Spread, and Total/Alt-Total quotes."""
    s = sport.strip().upper()
    if not quotes:
        return []

    cached_state = _build_latest_team_state(df_history, s)

    # Group quotes by game so we run ONE 25,000-sim Monte Carlo per game evaluating ALL alt lines at once!
    by_game: dict[tuple[str, str, str], list[PolymarketMarketQuote]] = {}
    for q in quotes:
        by_game.setdefault((q.event_slug, q.away_team, q.home_team), []).append(q)

    candidates: list[dict[str, Any]] = []
    for idx, ((slug, away, home), game_quotes) in enumerate(by_game.items()):
        spread_lines = sorted({q.line for q in game_quotes if q.market_type == "SPREAD" and q.line is not None})
        total_lines = sorted({q.line for q in game_quotes if q.market_type == "TOTAL" and q.line is not None})

        try:
            proj = project_upcoming_matchup(
                sport=s,
                home_team=home,
                away_team=away,
                df_history=df_history,
                ensemble=ensemble,
                spread_lines_home=spread_lines,
                total_lines=total_lines,
                rest_home=7 if s == "NFL" else 2,
                rest_away=7 if s == "NFL" else 2,
                n_sims=n_sims,
                seed=500 + idx,
                _cached_state=cached_state,
            )
        except ValueError:
            continue

        sim = proj["simulation"]
        matchup = f"{away} @ {home}"

        for q in game_quotes:
            if q.market_type == "ML":
                raw_p_home = proj["hybrid_prob_home"]
                raw_p_a = raw_p_home if q.outcome_a_is_home else (1.0 - raw_p_home)
                raw_p_b = 1.0 - raw_p_a
                extra = f"Elo {proj['elo_away']:.0f} @ {proj['elo_home']:.0f}"
            elif q.market_type == "SPREAD" and q.line is not None:
                sp_info = sim["spreads"].get(f"{q.line:+.1f}")
                if not sp_info:
                    continue
                p_home_cov = float(sp_info["home_cover_no_push"])
                raw_p_a = p_home_cov if q.outcome_a_is_home else float(sp_info["away_cover_no_push"])
                raw_p_b = 1.0 - raw_p_a
                extra = f"Proj margin {proj['projected_margin_home']:+.1f}"
            elif q.market_type == "TOTAL" and q.line is not None:
                t_info = sim["totals"].get(f"{q.line:.1f}")
                if not t_info:
                    continue
                raw_p_a = float(t_info["over_no_push"])
                raw_p_b = float(t_info["under_no_push"])
                extra = f"Proj total {proj['projected_total']:.1f}"
            else:
                continue

            sides = (
                (q.outcome_a_label, q.ask_a, q.bid_a, q.price_a_mid, raw_p_a, q.token_id_a),
                (q.outcome_b_label, q.ask_b, q.bid_b, q.price_b_mid, raw_p_b, q.token_id_b),
            )
            for label, ask, bid, mid, raw_p, tok_id in sides:
                spread_cents = (ask - bid) * 100.0
                if spread_cents > max_spread_cents:
                    continue
                blended_p = blend_with_market(raw_p, mid, model_weight=market_blend_weight)
                edge_pts = (blended_p - ask) * 100.0
                taker_ev = polymarket_ev_pct(blended_p, ask)

                # Suggest a smart passive Maker limit bid inside the spread (zero taker fee!)
                maker_bid = max(bid, min(ask - 0.01, round(blended_p - 0.02, 2)))
                maker_bid = max(0.02, min(0.98, round(maker_bid, 2)))
                maker_ev = polymarket_ev_pct(blended_p, maker_bid)

                if taker_ev >= min_ev_pct and edge_pts >= min_edge_pts:
                    raw_gap_pct = abs(raw_p - mid) * 100.0
                    tier = "A+ (Strong)" if taker_ev >= 6.0 else ("A (Solid)" if taker_ev >= 3.5 else "B (Lean)")
                    notes = extra
                    if raw_gap_pct > max_raw_disagreement_pct:
                        tier = "CHECK INJURY"
                        notes = f"{extra} | [!] Raw gap {raw_gap_pct:.1f}% > {max_raw_disagreement_pct:.0f}%: verify lineup/injuries"
                    candidates.append(
                        {
                            "sport": s,
                            "matchup": matchup,
                            "event_slug": slug,
                            "market_type": q.market_type,
                            "selection": label,
                            "line": q.line,
                            "ask": ask,
                            "bid": bid,
                            "maker_bid": maker_bid,
                            "mid_prob": mid,
                            "raw_model_prob": raw_p,
                            "blended_prob": blended_p,
                            "edge_pts": edge_pts,
                            "taker_ev_pct": taker_ev,
                            "maker_ev_pct": maker_ev,
                            "volume_usd": q.volume_usd,
                            "sim_away_score": float(sim["mean_away_score"]),
                            "sim_home_score": float(sim["mean_home_score"]),
                            "confidence_tier": tier,
                            "notes": notes,
                            "token_id": tok_id,
                            "tick_size": q.tick_size,
                            "neg_risk": q.neg_risk,
                        }
                    )

    if not candidates:
        return []

    # Correlation-discounted Portfolio Kelly across the Polymarket slate
    game_counts: dict[str, int] = {}
    for c in candidates:
        game_counts[c["matchup"]] = game_counts.get(c["matchup"], 0) + 1

    raw_fracs: list[float] = []
    for c in candidates:
        k = polymarket_kelly_fraction(c["blended_prob"], c["ask"], fraction=kelly_mult)
        g_sz = game_counts[c["matchup"]]
        if g_sz > 1:
            k /= 1.0 + 0.35 * (g_sz - 1)
        raw_fracs.append(min(k, max_bet_pct))

    total_exp = sum(raw_fracs)
    if total_exp > max_slate_exposure and total_exp > 0:
        scale = max_slate_exposure / total_exp
        raw_fracs = [f * scale for f in raw_fracs]

    plays: list[PolymarketEVPlay] = []
    for c, k_frac in zip(candidates, raw_fracs):
        usd = round(bankroll * k_frac, 2)
        shares = round(usd / c["ask"], 2) if c["ask"] > 0 else 0.0
        plays.append(
            PolymarketEVPlay(
                sport=c["sport"],
                matchup=c["matchup"],
                event_slug=c["event_slug"],
                market_type=c["market_type"],
                selection=c["selection"],
                line=c["line"],
                ask_cents=round(c["ask"] * 100.0, 1),
                bid_cents=round(c["bid"] * 100.0, 1),
                maker_bid_cents=round(c["maker_bid"] * 100.0, 1),
                mid_prob=round(c["mid_prob"], 4),
                raw_model_prob=round(c["raw_model_prob"], 4),
                blended_prob=round(c["blended_prob"], 4),
                fair_cents=round(c["blended_prob"] * 100.0, 1),
                edge_pts=round(c["edge_pts"], 2),
                taker_ev_pct=round(c["taker_ev_pct"], 2),
                maker_ev_pct=round(c["maker_ev_pct"], 2),
                kelly_pct=round(k_frac * 100.0, 2),
                recommended_usd=usd,
                est_shares=shares,
                volume_usd=c["volume_usd"],
                sim_away_score=c["sim_away_score"],
                sim_home_score=c["sim_home_score"],
                confidence_tier=c["confidence_tier"],
                notes=c["notes"],
                token_id=c["token_id"],
                tick_size=c["tick_size"],
                neg_risk=c["neg_risk"],
            )
        )

    # Sort clean A+/A/B plays first by EV%, then CHECK INJURY plays by EV%
    plays.sort(key=lambda p: (0 if p.confidence_tier != "CHECK INJURY" else 1, -p.taker_ev_pct))
    return plays


def format_polymarket_card(plays: Sequence[PolymarketEVPlay], top_n: int = 25) -> str:
    """Format Polymarket +EV plays with cents-per-share Ask/Fair/Maker Bid, Shares, and URLs."""
    if not plays:
        return "No Polymarket +EV plays cleared the configured thresholds."
    shown = list(plays[:top_n])
    lines = [
        f"{'TIER':<12} {'SPORT':<5} {'MATCHUP':<10} {'MKT':<6} {'SELECTION':<14} {'ASK':>6} {'FAIR':>6} {'EDGE':>6} {'EV%':>7} {'MKR_BID':>8} {'STAKE':>8} {'SHARES':>7}",
        "-" * 116,
    ]
    for p in shown:
        lines.append(
            f"{p.confidence_tier:<12} {p.sport:<5} {p.matchup:<10} {p.market_type:<6} {p.selection:<14} "
            f"{p.ask_cents:>5.1f}c {p.fair_cents:>5.1f}c {p.edge_pts:>+5.1f}c {p.taker_ev_pct:>+6.2f}% "
            f"{p.maker_bid_cents:>6.1f}c ${p.recommended_usd:>7.2f} {p.est_shares:>7.1f}"
        )
        lines.append(
            f"   -> {p.notes} | Sim: {p.sim_away_score:.1f}-{p.sim_home_score:.1f} | "
            f"Vol: ${p.volume_usd:,.0f} | Maker EV: {p.maker_ev_pct:+.1f}% | {p.url}"
        )
    if len(plays) > top_n:
        lines.append(f"... ({len(plays) - top_n} additional lower-EV plays omitted; pass --top {len(plays)} to view all)")
    return "\n".join(lines)


def run_live_polymarket_scan(
    sports: Sequence[str],
    bankroll: float = 1000.0,
    min_ev_pct: float = 2.5,
    min_edge_pts: float = 1.5,
    min_volume_usd: float = 500.0,
    max_spread_cents: float = 6.0,
    blend_weight: float = 0.45,
    n_sims: int = 25_000,
    limit: int = 40,
) -> list[PolymarketEVPlay]:
    """End-to-end free live scan across Polymarket NFL, NBA, and/or NHL markets."""
    all_plays: list[PolymarketEVPlay] = []
    for sp in sports:
        s = sp.strip().upper()
        events = fetch_polymarket_events(s, limit=limit)
        quotes = parse_polymarket_events(events, s, min_volume_usd=min_volume_usd)
        print(f"[Polymarket {s}] Fetched {len(events)} live upcoming events -> {len(quotes)} liquid full-game markets (vol >= ${min_volume_usd:,.0f})")
        if not quotes:
            continue
        df_hist = _load_cached_sport(s)
        ens = MultiSportEnsemble(s).fit(df_hist)
        plays = scan_polymarket_quotes(
            s,
            quotes,
            df_hist,
            ens,
            bankroll=bankroll,
            min_ev_pct=min_ev_pct,
            min_edge_pts=min_edge_pts,
            max_spread_cents=max_spread_cents,
            market_blend_weight=blend_weight,
            n_sims=n_sims,
        )
        all_plays.extend(plays)
    all_plays.sort(key=lambda p: (0 if p.confidence_tier != "CHECK INJURY" else 1, -p.taker_ev_pct))
    return all_plays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Free Live Polymarket Sports +EV Scanner (NFL, NBA, NHL)")
    parser.add_argument("--sport", choices=["NFL", "NBA", "NHL", "ALL"], default="ALL")
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--min-ev", type=float, default=2.5, help="Minimum Taker EV%% at current Ask price.")
    parser.add_argument("--min-edge", type=float, default=1.5, help="Minimum edge in cents (fair - ask).")
    parser.add_argument("--min-vol", type=float, default=500.0, help="Minimum Polymarket market volume ($ USD).")
    parser.add_argument("--max-spread", type=float, default=6.0, help="Skip markets with bid-ask spread wider than N cents.")
    parser.add_argument("--blend-weight", type=float, default=0.45, help="Model weight vs Polymarket mid price (0-1).")
    parser.add_argument("--sims", type=int, default=25_000)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    target_sports = ["NFL", "NBA", "NHL"] if args.sport == "ALL" else [args.sport]
    plays = run_live_polymarket_scan(
        sports=target_sports,
        bankroll=args.bankroll,
        min_ev_pct=args.min_ev,
        min_edge_pts=args.min_edge,
        min_volume_usd=args.min_vol,
        max_spread_cents=args.max_spread,
        blend_weight=args.blend_weight,
        n_sims=args.sims,
    )
    print()
    print(format_polymarket_card(plays, top_n=args.top))
