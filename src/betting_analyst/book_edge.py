"""Standalone Sportsbook vs. Polymarket US Edge Scanner (Zero Prediction Model).

Strictly read-only (zero trading API keys, zero order placement).
Compares live Polymarket US top-of-book pricing (`bestAsk` for YES, `1 - bestBid` for NO,
plus $0-fee resting Maker bid) directly against power-devigged Pinnacle / sharp sportsbook
consensus probabilities across NBA, NHL, NFL, and NCAAB.

No prediction model probabilities are blended or used anywhere in this module.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from polymarket_us import PolymarketUS

from betting_analyst.best_value import is_upcoming_play
from betting_analyst.ev_scanner import normalize_team_code
from betting_analyst.ncaab_data import build_team_matcher, resolve_ncaab_team
from betting_analyst.pm_us_paper import (
    DEFAULT_TAKER_FEE_THETA,
    _compute_maker_bid,
    _extract_event_teams,
    _fetch_pm_us_bbo_and_depth,
    _fetch_pm_us_book_snapshot,
    fetch_live_pm_us_events,
    parse_pm_us_event_markets,
    polymarket_us_fee_adj_ev_pct,
    polymarket_us_kelly,
    resolve_pm_us_team,
)
from betting_analyst.sharp_consensus import (
    TIER1_SHARP_BOOKS,
    load_live_sharp_consensus,
    lookup_sharp_market_prob,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOOK_EDGE_REPORT = REPO_ROOT / "data" / "reports" / "book_edge_latest.json"
DEFAULT_KENPOM_CSV = REPO_ROOT / "data" / "kenpom_ratings.csv"
BOOK_EDGE_SPORTS: tuple[str, ...] = ("NBA", "NHL", "NFL", "NCAAB")

# Canonical team codes per pro league (so Book Scanner never depends on historical model caches)
PRO_TEAM_CODES: dict[str, set[str]] = {
    "NFL": {
        "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN",
        "DET", "GB", "HOU", "IND", "JAX", "KC", "LA", "LAC", "LV", "MIA",
        "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB",
        "TEN", "WAS",
    },
    "NBA": {
        "ATL", "BKN", "BOS", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
        "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
        "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
    },
    "NHL": {
        "ANA", "BOS", "BUF", "CAR", "CBJ", "CGY", "CHI", "COL", "DAL", "DET",
        "EDM", "FLA", "LAK", "MIN", "MTL", "NJD", "NSH", "NYI", "NYR", "OTT",
        "PHI", "PIT", "SEA", "SJS", "STL", "TBL", "TOR", "UTA", "VAN", "VGK",
        "WPG", "WSH",
    },
}


def _load_ncaab_team_universe(kenpom_csv: Path = DEFAULT_KENPOM_CSV) -> list[str]:
    """Load D1 team names from local kenpom_ratings.csv (no BartTorvik network call needed)."""
    teams: set[str] = set()
    if kenpom_csv.exists():
        try:
            with kenpom_csv.open("r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    t = str(row.get("team") or row.get("Team") or "").strip()
                    if t:
                        teams.add(t)
        except Exception:
            pass
    return sorted(teams)


def _format_books_label(books: Sequence[str], has_tier1: bool) -> str:
    bks = [str(b).lower() for b in books if b]
    if not bks:
        return "Sportsbook"
    if "pinnacle" in bks:
        return "Pinnacle" if len(bks) == 1 else f"Pinnacle +{len(bks) - 1}"
    pretty = {
        "circa": "Circa",
        "betfair_ex_eu": "Betfair",
        "bookmaker": "BookMaker",
        "lowvig": "LowVig",
        "betonlineag": "BetOnline",
        "draftkings": "DraftKings",
        "fanduel": "FanDuel",
        "betmgm": "BetMGM",
        "espnbet": "ESPN Bet",
        "marathonbet": "Marathonbet",
        "onexbet": "1xBet",
        "betsson": "Betsson",
        "coolbet": "Coolbet",
        "tipico_de": "Tipico",
        "codere_it": "Codere",
    }
    first = pretty.get(bks[0], bks[0].title())
    return first if len(bks) == 1 else f"{first} +{len(bks) - 1}"


_COLLEGE_ALIASES: dict[str, str] = {
    "uconn": "uconn",
    "connecticut": "uconn",
    "ole miss": "ole miss",
    "mississippi": "ole miss",
    "nc st": "nc st",
    "north carolina st": "nc st",
    "pitt": "pittsburgh",
    "pittsburgh": "pittsburgh",
    "utrgv": "ut rio grande valley",
    "ut rio grande valley": "ut rio grande valley",
    "vcu": "vcu",
    "virginia commonwealth": "vcu",
    "ucf": "ucf",
    "central florida": "ucf",
    "unlv": "unlv",
    "smu": "smu",
    "lsu": "lsu",
    "tcu": "tcu",
    "byu": "byu",
    "usc": "usc",
    "southern california": "usc",
    "unc": "north carolina",
    "umass": "massachusetts",
    "fau": "florida atlantic",
    "fiu": "florida international",
    "miami oh": "miami oh",
    "miami fl": "miami",
    "st johns": "st johns",
    "saint johns": "st johns",
    "st marys": "st marys",
    "saint marys": "st marys",
    "st josephs": "st josephs",
    "saint josephs": "st josephs",
    "wisc milwaukee": "milwaukee",
    "wisconsin milwaukee": "milwaukee",
    "arkansas little rock": "little rock",
    "charlotte u": "charlotte",
    "seattle u": "seattle",
    "cal poly slo": "cal poly",
    "nc greensboro": "unc greensboro",
    "middle tennessee st": "middle tennessee",
}


def _norm_college(name: str) -> str:
    import re
    s = re.sub(r"[^a-z0-9\s]", " ", str(name or "").lower())
    toks = [t for t in s.split() if t]
    out: list[str] = []
    for t in toks:
        if t in {"state", "saint"}:
            out.append("st")
        else:
            out.append(t)
    joined = " ".join(out)
    return _COLLEGE_ALIASES.get(joined, joined)


def _match_ncaab_to_sharp_team(pm_name: str, sharp_names: Sequence[str]) -> str | None:
    """Match a Polymarket US school name ('Morehead State') to an Odds API name ('Morehead St Eagles')."""
    target = _norm_college(pm_name)
    if not target:
        return None
    target_toks = target.split()

    best_name: str | None = None
    best_score = -1
    for cand in sharp_names:
        cn = _norm_college(cand)
        if not cn:
            continue
        if cn == target:
            return cand
        cand_toks = cn.split()
        # Word-boundary prefix match: 'morehead st' matches 'morehead st eagles' (not 'north carolina' -> 'north carolina st')
        if len(cand_toks) > len(target_toks) and cand_toks[: len(target_toks)] == target_toks:
            next_tok = cand_toks[len(target_toks)]
            # Reject when next token is 'st' or 'state' (e.g. 'North Carolina' must not match 'North Carolina St Wolfpack')
            if next_tok in {"st", "state", "tech", "am", "central", "southern", "northern", "eastern", "western", "international", "atlantic"}:
                continue
            # Prefer fewer trailing mascot words (exact school + 1-2 word mascot)
            score = 100 - (len(cand_toks) - len(target_toks))
            if score > best_score:
                best_score = score
                best_name = cand
        # Reverse prefix match in case sharp_names has shorter name
        elif len(target_toks) > len(cand_toks) and target_toks[: len(cand_toks)] == cand_toks:
            score = 80 - (len(target_toks) - len(cand_toks))
            if score > best_score:
                best_score = score
                best_name = cand
    return best_name


def evaluate_book_edge_side(
    *,
    market: dict[str, Any],
    side: str,
    selection: str,
    side_bid: float,
    price_paid: float,
    sharp_info: dict[str, Any],
    snapshot_utc: str,
    theta: float = DEFAULT_TAKER_FEE_THETA,
    depth_usd: float = 0.0,
) -> dict[str, Any]:
    """Compute pure Sportsbook vs. Polymarket US edge (NO prediction model involved).

    When Pinnacle posts the line (`pinnacle_prob`), uses pure Pinnacle devigged fair probability
    directly so softer books never dilute Pinnacle's line.
    """
    consensus_fair = float(sharp_info["sharp_prob"])
    pin_prob = sharp_info.get("pinnacle_prob")
    has_pinnacle = pin_prob is not None
    book_fair = float(pin_prob) if has_pinnacle else consensus_fair
    books = list(sharp_info.get("books") or [])
    has_tier1 = has_pinnacle or bool(sharp_info.get("has_tier1", False)) or any(b in TIER1_SHARP_BOOKS for b in books)

    tick = float(market.get("tick") or 0.01)
    maker_bid = _compute_maker_bid(side_bid, price_paid, tick=tick)
    taker_ev_pct, fee_c = polymarket_us_fee_adj_ev_pct(book_fair, price_paid, theta=theta)
    maker_ev_pct, _ = polymarket_us_fee_adj_ev_pct(book_fair, maker_bid, theta=0.0)
    eff_cost = round(price_paid + fee_c, 4)

    taker_edge_c = round((book_fair - eff_cost) * 100.0, 2)
    maker_edge_c = round((book_fair - maker_bid) * 100.0, 2)
    spread_c = round((float(market["yes_ask"]) - float(market["yes_bid"])) * 100.0, 2)
    mid_side = round(0.5 * (side_bid + price_paid), 4)

    pin_taker_ev = round(taker_ev_pct, 2) if has_pinnacle else None
    pin_maker_ev = round(maker_ev_pct, 2) if has_pinnacle else None

    k_frac = polymarket_us_kelly(book_fair, price_paid, theta=theta, fraction=0.25)
    k_maker = polymarket_us_kelly(book_fair, maker_bid, theta=0.0, fraction=0.25)
    k_capped = min(0.03, k_frac if taker_ev_pct > 0 else k_maker)

    away = str(market.get("away_team") or "")
    home = str(market.get("home_team") or "")
    matchup = f"{away} @ {home}" if away and home else str(market.get("event_slug") or "")
    book_lbl = "Pinnacle" if has_pinnacle else _format_books_label(books, has_tier1)

    if has_pinnacle and taker_ev_pct > 0.0:
        tier_lbl = "PINNACLE +EV"
        signal_rank = 3
    elif has_pinnacle:
        tier_lbl = "PINNACLE MKR"
        signal_rank = 2
    elif has_tier1 and taker_ev_pct > 0.0:
        tier_lbl = "SHARP +EV"
        signal_rank = 2
    elif taker_ev_pct > 0.0:
        tier_lbl = "BOOK +EV"
        signal_rank = 1
    else:
        tier_lbl = "MAKER +EV"
        signal_rank = 1

    pin_side_odds = sharp_info.get("pinnacle_side_odds")
    pin_opp_odds = sharp_info.get("pinnacle_opp_odds")
    pin_rev_mirror = sharp_info.get("pinnacle_reverse_mirror_odds")
    pin_rev_ceil = sharp_info.get("pinnacle_reverse_arb_ceiling")
    book_disp = float(sharp_info.get("book_dispersion") or 0.0)
    line_gap = float(sharp_info.get("line_gap_vs_consensus") or 0.0)
    cons_med_line = sharp_info.get("consensus_median_line")
    pin_direct = bool(sharp_info.get("pinnacle_direct", False)) and has_pinnacle
    pin_fetched_utc = sharp_info.get("pinnacle_fetched_utc")
    # Reject non-Pinnacle books >=0.5 pts off consensus OR non-direct single-book cached outliers >=1.0 pt off.
    # Direct real-time Pinnacle alt lines are live two-way sharp markets, never stale lines.
    stale_line_flag = bool(
        (not pin_direct)
        and (((not has_pinnacle) and line_gap >= 0.5) or (len(books) == 1 and line_gap >= 1.0))
    )
    rev_arb_edge_c = round((float(pin_rev_ceil) - eff_cost) * 100.0, 2) if pin_rev_ceil is not None else None
    rev_maker_arb_c = round((float(pin_rev_ceil) - maker_bid) * 100.0, 2) if pin_rev_ceil is not None else None

    def _fmt_am(o: int | None) -> str:
        if o is None:
            return ""
        return f"{int(o):+d}"

    pin_quote_str = (
        f"{_fmt_am(pin_side_odds)} / Opp {_fmt_am(pin_opp_odds)}"
        if (pin_side_odds is not None and pin_opp_odds is not None)
        else ""
    )

    reason = (
        f"{book_lbl}{(' (' + pin_quote_str + ')') if pin_quote_str else ''} devigged fair {book_fair*100:.1f}% "
        f"vs PM Ask {price_paid*100:.1f}c (+{fee_c*100:.2f}c fee = {eff_cost*100:.2f}c) | Maker {maker_bid*100:.1f}c ($0 fee)"
    )
    if rev_arb_edge_c is not None and rev_arb_edge_c > 0:
        reason += f" | BEATS REVERSE LINE (+{rev_arb_edge_c:.1f}c pure cross-book arb vs Opp {_fmt_am(pin_opp_odds)})"
    if stale_line_flag:
        reason += f" | [STALE LINE: non-Pinnacle book off consensus {cons_med_line} by {line_gap:.1f} pts]"

    return {
        "source": "book_edge",
        "sport": str(market.get("sport") or "").upper(),
        "event_slug": str(market.get("event_slug") or ""),
        "event_date": str(market.get("event_date") or ""),
        "start_time": str(market.get("start_time") or ""),
        "market_slug": str(market.get("market_slug") or ""),
        "market_type": str(market.get("market_type") or ""),
        "line": market.get("line"),
        "away_team": away,
        "home_team": home,
        "matchup": matchup,
        "side": side,
        "selection": selection,
        "yes_bid": round(float(market["yes_bid"]), 4),
        "yes_ask": round(float(market["yes_ask"]), 4),
        "price_paid": round(price_paid, 4),
        "fee_per_contract": round(fee_c, 5),
        "effective_cost": eff_cost,
        "maker_bid_price": round(maker_bid, 4),
        "market_mid_prob": mid_side,
        "spread_cents": spread_c,
        "top3_book_depth_usd": round(float(depth_usd), 2),
        "book_fair_prob": round(book_fair, 4),
        "consensus_prob": round(consensus_fair, 4),
        "has_pinnacle": has_pinnacle,
        "pinnacle_direct": pin_direct,
        "pinnacle_fetched_utc": pin_fetched_utc,
        "pinnacle_prob": round(float(pin_prob), 4) if has_pinnacle else None,
        "pinnacle_side_odds": int(pin_side_odds) if pin_side_odds is not None else None,
        "pinnacle_opp_odds": int(pin_opp_odds) if pin_opp_odds is not None else None,
        "pinnacle_reverse_mirror_odds": int(pin_rev_mirror) if pin_rev_mirror is not None else None,
        "pinnacle_quote_str": pin_quote_str,
        "pinnacle_reverse_arb_ceiling": round(float(pin_rev_ceil), 4) if pin_rev_ceil is not None else None,
        "reverse_arb_edge_cents": rev_arb_edge_c,
        "reverse_maker_arb_cents": rev_maker_arb_c,
        "book_dispersion_pct": round(book_disp * 100.0, 2),
        "line_gap_vs_consensus": round(line_gap, 2),
        "consensus_median_line": cons_med_line,
        "stale_line_flag": stale_line_flag,
        "pinnacle_taker_ev_pct": pin_taker_ev,
        "pinnacle_maker_ev_pct": pin_maker_ev,
        "sharp_books": books,
        "num_books": len(books),
        "book_label": book_lbl,
        "sharp_has_tier1": has_tier1,
        "taker_edge_cents": taker_edge_c,
        "maker_edge_cents": maker_edge_c,
        "fee_adj_ev_pct": round(taker_ev_pct, 2),
        "maker_ev_pct": round(maker_ev_pct, 2),
        "kelly_pct": round(k_capped * 100.0, 2),
        "rec_units": 1.5 if (taker_ev_pct >= 2.0 and has_pinnacle) else (1.0 if taker_ev_pct >= 0.5 else 0.5),
        "signal": tier_lbl,
        "signal_rank": signal_rank,
        "value_score": round(min(100.0, max(1.0, (max(0.0, taker_ev_pct) * 8.0) + (max(0.0, maker_ev_pct) * 2.5) + (20.0 if has_pinnacle else (10.0 if has_tier1 else 0.0)))), 1),
        "reason": reason,
        "tick": tick,
        "min_qty": float(market.get("min_qty") or 0.01),
        "snapshot_utc": snapshot_utc,
        # Aliases so Bet Slip / Modal work seamlessly with both Model Plays and Book Scanner plays
        "combined_prob": round(book_fair, 4),
        "sharp_prob": round(book_fair, 4),
        "raw_model_prob": None,
    }


def scan_book_edge_sport(
    sport: str,
    *,
    min_taker_ev_pct: float = -0.5,
    min_maker_ev_pct: float = 1.5,
    max_spread_cents: float = 6.0,
    min_book_depth_usd: float = 200.0,
    verify_live_book: bool = True,
    dedupe_per_market_type: bool = True,
    max_events: int = 60,
    theta: float = DEFAULT_TAKER_FEE_THETA,
    force_refresh_odds: bool = False,
    pm_events: Sequence[dict[str, Any]] | None = None,
    sharp_map_override: dict[tuple[str, str], dict[str, Any]] | None = None,
    now_utc: datetime | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan one sport comparing live Polymarket US prices directly against devigged sportsbooks."""
    s = sport.strip().upper()
    now_dt = now_utc or datetime.now(timezone.utc)
    snapshot_utc = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    ncaab_teams = _load_ncaab_team_universe() if s == "NCAAB" else None
    if sharp_map_override is not None:
        sharp_map = sharp_map_override
        sharp_src = "injected"
    else:
        sharp_map, sharp_src = load_live_sharp_consensus(
            s,
            known_ncaab_teams=ncaab_teams,
            force_refresh=force_refresh_odds,
        )

    if not sharp_map:
        return [], {
            "sport": s,
            "source": sharp_src,
            "events_scanned": 0,
            "matched_games": 0,
            "plays_found": 0,
        }

    # Build team matcher from known pro codes OR sharp_map team universe for NCAAB
    sharp_team_list = sorted({t for pair in sharp_map.keys() for t in pair})
    if s == "NCAAB":
        all_ncaab = set(ncaab_teams or []) | set(sharp_team_list)
        known_teams = all_ncaab
        ncaab_matcher = build_team_matcher(sorted(all_ncaab))
    else:
        known_teams = set(PRO_TEAM_CODES.get(s, set())) | set(sharp_team_list)
        ncaab_matcher = None

    # Filter Polymarket US fetches strictly to ET game dates present in sportsbook odds (5x faster)
    sharp_dates: set[str] = set()
    for rec in sharp_map.values():
        ct = str(rec.get("commence_time") or "").strip()
        if ct:
            try:
                from datetime import timedelta
                dt = datetime.fromisoformat(ct.replace("Z", "+00:00"))
                et_d = (dt - timedelta(hours=5)).strftime("%Y-%m-%d")
                sharp_dates.add(et_d)
            except Exception:
                pass

    events = (
        list(pm_events)
        if pm_events is not None
        else fetch_live_pm_us_events(
            s,
            dates_filter=sorted(sharp_dates) if sharp_dates else None,
            max_events=max_events,
        )
    )
    ws_live_books: dict[str, dict[str, Any]] = {}
    if pm_events is None:
        try:
            from betting_analyst.pm_us_ws_recorder import load_fresh_ws_books

            ws_live_books, _ = load_fresh_ws_books(max_age_seconds=300.0, now_utc=now_dt)
        except Exception:
            ws_live_books = {}

    candidates: list[dict[str, Any]] = []
    matched_games = 0

    for ev in events:
        teams = _extract_event_teams(ev)
        if not teams:
            continue
        if s == "NCAAB":
            away_c = _match_ncaab_to_sharp_team(teams[0], sharp_team_list) or (resolve_ncaab_team(teams[0], ncaab_matcher) if ncaab_matcher else None)
            home_c = _match_ncaab_to_sharp_team(teams[1], sharp_team_list) or (resolve_ncaab_team(teams[1], ncaab_matcher) if ncaab_matcher else None)
            disp_away, disp_home = teams[0], teams[1]
        else:
            away_c = resolve_pm_us_team(s, teams[0], known_teams) or normalize_team_code(s, teams[0])
            home_c = resolve_pm_us_team(s, teams[1], known_teams) or normalize_team_code(s, teams[1])
            disp_away, disp_home = away_c or teams[0], home_c or teams[1]
        if not away_c or not home_c or away_c == home_c:
            continue

        mkts = parse_pm_us_event_markets(ev, s, disp_away, disp_home)
        if not mkts:
            continue
        if not is_upcoming_play(mkts[0], now_utc=now_dt):
            continue
        if (away_c, home_c) not in sharp_map and (home_c, away_c) not in sharp_map:
            continue
        matched_games += 1

        best_per_mtype: dict[str, dict[str, Any]] = {}
        for m in mkts:
            mt = m["market_type"]
            if mt not in {"ML", "SPREAD", "TOTAL"}:
                continue
            ws_b = ws_live_books.get(str(m.get("market_slug") or ""))
            ws_yes_depth = 0.0
            ws_no_depth = 0.0
            if ws_b is not None:
                wb = ws_b.get("yes_bid")
                wa = ws_b.get("yes_ask")
                if wb is not None and wa is not None and 0.02 <= float(wb) < float(wa) <= 0.98:
                    m = {**m, "yes_bid": round(float(wb), 4), "yes_ask": round(float(wa), 4)}
                    ws_yes_depth = float(ws_b.get("yes_depth_top3_usd") or ws_b.get("yes_depth_usd") or 0.0)
                    ws_no_depth = float(ws_b.get("no_depth_top3_usd") or ws_b.get("no_depth_usd") or 0.0)
            spread_c = (m["yes_ask"] - m["yes_bid"]) * 100.0
            if spread_c > max_spread_cents:
                continue

            line = m["line"]
            if mt == "ML":
                yes_lbl, no_lbl = f"{disp_away} ML (YES)", f"{disp_home} ML (NO)"
            elif mt == "SPREAD" and line is not None:
                yes_lbl = f"{disp_away} {line:+.1f} (YES)"
                no_lbl = f"{disp_home} {-line:+.1f} (NO)"
            elif mt == "TOTAL" and line is not None:
                yes_lbl = f"Over {line:.1f} (YES)"
                no_lbl = f"Under {line:.1f} (NO)"
            else:
                continue

            sharp_line = (-float(line) if (mt == "SPREAD" and line is not None) else line)
            for side, sel_lbl, side_bid, price_paid in (
                ("YES", yes_lbl, m["yes_bid"], m["yes_ask"]),
                ("NO", no_lbl, round(1.0 - m["yes_ask"], 4), round(1.0 - m["yes_bid"], 4)),
            ):
                if not (0.04 <= price_paid <= 0.96):
                    continue
                s_info = lookup_sharp_market_prob(
                    sharp_map,
                    away_c,
                    home_c,
                    market_type=mt,
                    side=side,
                    line=sharp_line,
                    yes_is_home=False,
                    event_date=m["event_date"],
                )
                if not s_info:
                    continue
                side_ws_depth = ws_yes_depth if side == "YES" else ws_no_depth
                item = evaluate_book_edge_side(
                    market=m,
                    side=side,
                    selection=sel_lbl,
                    side_bid=side_bid,
                    price_paid=price_paid,
                    sharp_info=s_info,
                    snapshot_utc=snapshot_utc,
                    theta=theta,
                    depth_usd=side_ws_depth,
                )
                # Reject stale non-Pinnacle outlier lines (>=0.5 pts off consensus)
                if item.get("stale_line_flag"):
                    continue
                # Keep if either Taker beats ask+fee OR $0-fee Maker has clean positive edge
                if item["fee_adj_ev_pct"] < min_taker_ev_pct and item["maker_ev_pct"] < min_maker_ev_pct:
                    continue
                if item["fee_adj_ev_pct"] <= 0.0 and item["maker_ev_pct"] < min_maker_ev_pct:
                    continue

                if dedupe_per_market_type:
                    prev = best_per_mtype.get(mt)
                    rank_k = (1 if item["has_pinnacle"] else 0, item["fee_adj_ev_pct"], item["maker_ev_pct"])
                    prev_k = (1 if prev["has_pinnacle"] else 0, prev["fee_adj_ev_pct"], prev["maker_ev_pct"]) if prev else None
                    if prev is None or rank_k > prev_k:
                        best_per_mtype[mt] = item
                else:
                    candidates.append(item)

        if dedupe_per_market_type:
            candidates.extend(best_per_mtype.values())

    # Polite live BBO + depth verification on top 18 Pinnacle/Sharp candidates per sport
    verified: list[dict[str, Any]] = []
    if verify_live_book and candidates:
        client = PolymarketUS()
        candidates.sort(key=lambda x: (-(1 if x.get("has_pinnacle") else 0), -x["signal_rank"], -x["fee_adj_ev_pct"], -x["maker_ev_pct"]))
        for idx, item in enumerate(candidates[:18]):
            if idx > 0 and idx % 6 == 0:
                time.sleep(0.20)
            try:
                bsnap = _fetch_pm_us_book_snapshot(client, item["market_slug"])
                bb, ba = bsnap["yes_bid"], bsnap["yes_ask"]
                is_yes = item["side"] == "YES"
                side_depth = bsnap["yes_ask_depth_usd"] if is_yes else bsnap["no_ask_depth_usd"]
                top_ask_usd = bsnap["yes_top_ask_usd"] if is_yes else bsnap["no_top_ask_usd"]
                top_bid_usd = bsnap["yes_top_bid_usd"] if is_yes else bsnap["no_top_bid_usd"]
                item["top3_book_depth_usd"] = round(side_depth, 2)
                if bb is not None and ba is not None and 0.02 <= bb < ba <= 0.98:
                    live_spread = (ba - bb) * 100.0
                    if live_spread > max_spread_cents:
                        continue
                    s_bid = bb if is_yes else round(1.0 - ba, 4)
                    s_ask = ba if is_yes else round(1.0 - bb, 4)
                    recomputed = evaluate_book_edge_side(
                        market={
                            **item,
                            "yes_bid": bb,
                            "yes_ask": ba,
                        },
                        side=item["side"],
                        selection=item["selection"],
                        side_bid=s_bid,
                        price_paid=s_ask,
                        sharp_info={
                            "sharp_prob": item["consensus_prob"],
                            "pinnacle_prob": item["pinnacle_prob"],
                            "pinnacle_direct": item.get("pinnacle_direct", False),
                            "pinnacle_fetched_utc": item.get("pinnacle_fetched_utc"),
                            "pinnacle_side_odds": item.get("pinnacle_side_odds"),
                            "pinnacle_opp_odds": item.get("pinnacle_opp_odds"),
                            "pinnacle_reverse_mirror_odds": item.get("pinnacle_reverse_mirror_odds"),
                            "pinnacle_reverse_arb_ceiling": item.get("pinnacle_reverse_arb_ceiling"),
                            "book_dispersion": float(item.get("book_dispersion_pct") or 0.0) / 100.0,
                            "line_gap_vs_consensus": item.get("line_gap_vs_consensus", 0.0),
                            "consensus_median_line": item.get("consensus_median_line"),
                            "books": item["sharp_books"],
                            "has_tier1": item["sharp_has_tier1"],
                        },
                        snapshot_utc=snapshot_utc,
                        theta=theta,
                        depth_usd=side_depth,
                    )
                    if recomputed["fee_adj_ev_pct"] < min_taker_ev_pct and recomputed["maker_ev_pct"] < min_maker_ev_pct:
                        continue
                    if recomputed["fee_adj_ev_pct"] <= 0.0 and recomputed["maker_ev_pct"] < min_maker_ev_pct:
                        continue
                    item = recomputed
                    item["side_bid"] = round(s_bid, 4)
                    item["queue_ahead_usd"] = 0.0 if float(item["maker_bid_price"]) > s_bid + 1e-6 else (top_bid_usd if top_bid_usd is not None else 0.0)
                item["top_ask_usd"] = top_ask_usd
                item["top_bid_usd"] = top_bid_usd
                item["book_obi"] = bsnap["book_obi"]
                item["shares_traded"] = bsnap["shares_traded"]
                item["market_volume_usd"] = bsnap["market_volume_usd"]
                item["open_interest_usd"] = bsnap["open_interest_usd"]
                item["last_trade_utc"] = bsnap["last_trade_utc"]
                if min_book_depth_usd > 0 and item["top3_book_depth_usd"] > 0 and item["top3_book_depth_usd"] < min_book_depth_usd:
                    continue
            except Exception:
                pass
            verified.append(item)
    else:
        verified = candidates

    verified.sort(key=lambda x: (-(1 if x.get("has_pinnacle") else 0), -x["signal_rank"], -x["fee_adj_ev_pct"], -x["maker_ev_pct"]))
    pin_direct_cnt = sum(1 for x in verified if x.get("pinnacle_direct"))
    pin_ts = next((x.get("pinnacle_fetched_utc") for x in verified if x.get("pinnacle_fetched_utc")), None)
    return verified, {
        "sport": s,
        "source": sharp_src,
        "events_scanned": len(events),
        "matched_games": matched_games,
        "plays_found": len(verified),
        "pinnacle_direct_plays": pin_direct_cnt,
        "pinnacle_fetched_utc": pin_ts,
    }


def scan_book_edge_all(
    sports: Sequence[str] = BOOK_EDGE_SPORTS,
    *,
    min_taker_ev_pct: float = -0.5,
    min_maker_ev_pct: float = 1.5,
    max_spread_cents: float = 6.0,
    min_book_depth_usd: float = 200.0,
    verify_live_book: bool = False,
    dedupe_per_market_type: bool = True,
    save_path: Path | None = DEFAULT_BOOK_EDGE_REPORT,
    theta: float = DEFAULT_TAKER_FEE_THETA,
    force_refresh_odds: bool = False,
) -> dict[str, Any]:
    """Run pure Sportsbook vs. Polymarket US scan across all requested sports and persist JSON."""
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    all_plays: list[dict[str, Any]] = []
    by_sport_meta: dict[str, Any] = {}
    errors: list[str] = []

    for sp in sports:
        s = sp.strip().upper()
        try:
            plays, meta = scan_book_edge_sport(
                s,
                min_taker_ev_pct=min_taker_ev_pct,
                min_maker_ev_pct=min_maker_ev_pct,
                max_spread_cents=max_spread_cents,
                min_book_depth_usd=min_book_depth_usd,
                verify_live_book=verify_live_book,
                dedupe_per_market_type=dedupe_per_market_type,
                theta=theta,
                force_refresh_odds=force_refresh_odds,
            )
            all_plays.extend(plays)
            by_sport_meta[s] = meta
        except Exception as exc:
            errors.append(f"{s}: {exc}")
            by_sport_meta[s] = {"sport": s, "source": "error", "events_scanned": 0, "matched_games": 0, "plays_found": 0}

    all_plays.sort(key=lambda x: (-(1 if x.get("has_pinnacle") else 0), -x["signal_rank"], -x["fee_adj_ev_pct"], -x["maker_ev_pct"]))
    for i, p in enumerate(all_plays, start=1):
        p["rank"] = i

    payload = {
        "generated_utc": generated_utc,
        "taker_fee_theta": theta,
        "total_plays": len(all_plays),
        "by_sport": by_sport_meta,
        "errors": errors,
        "plays": all_plays,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(save_path)
    return payload


def load_latest_book_edge(
    reports_dir: Path | None = None,
    *,
    exclude_started: bool = True,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Load the latest persisted Sportsbook vs. Polymarket US scan, filtering out started games."""
    fp = (reports_dir / "book_edge_latest.json") if reports_dir is not None else DEFAULT_BOOK_EDGE_REPORT
    if not fp.exists():
        return {"generated_utc": None, "total_plays": 0, "by_sport": {}, "plays": []}
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except Exception:
        return {"generated_utc": None, "total_plays": 0, "by_sport": {}, "plays": []}
    plays = list(data.get("plays") or [])
    if exclude_started:
        plays = [p for p in plays if is_upcoming_play(p, now_utc=now_utc)]
    for i, p in enumerate(plays, start=1):
        p["rank"] = i
    data["plays"] = plays
    data["total_plays"] = len(plays)
    return data


def enrich_model_plays_with_cached_pinnacle(
    model_plays: Sequence[dict[str, Any]],
    *,
    cache_dir: Path | None = None,
    theta: float = DEFAULT_TAKER_FEE_THETA,
) -> None:
    """Attach unblended Pinnacle Edge & raw two-way Pinnacle odds onto pure Model Plays from local disk cache.

    Prioritizes direct Pinnacle Arcadia cache (`pinnacle_direct_{sport}.json`, main + ALL alternates)
    merged over `sharp_consensus_{sport}.json`. NEVER modifies `model_prob`, `fee_adj_ev_pct`, or `maker_ev_pct`.
    """
    from betting_analyst.sharp_consensus import (
        merge_direct_pinnacle_into_consensus,
        parse_pinnacle_direct_to_consensus,
        parse_sharp_consensus,
    )
    from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR

    cdir = Path(cache_dir) if cache_dir is not None else Path(DEFAULT_CACHE_DIR)
    ncaab_universe = _load_ncaab_team_universe()
    maps_by_sport: dict[str, tuple[dict[tuple[str, str], dict[str, Any]], list[str]]] = {}

    for p in model_plays:
        sp = str(p.get("sport") or "").upper()
        if sp not in {"NBA", "NHL", "NFL", "NCAAB"}:
            continue
        if sp not in maps_by_sport:
            known_t = ncaab_universe if sp == "NCAAB" else None
            base_map: dict[tuple[str, str], dict[str, Any]] = {}
            cp = cdir / f"sharp_consensus_{sp.lower()}.json"
            if cp.exists():
                try:
                    cached = json.loads(cp.read_text(encoding="utf-8"))
                    evs = cached.get("events") or []
                    if isinstance(evs, list) and evs:
                        base_map = parse_sharp_consensus(evs, sp, known_ncaab_teams=known_t)
                except Exception:
                    base_map = {}

            direct_map: dict[tuple[str, str], dict[str, Any]] = {}
            dp_path = cdir / f"pinnacle_direct_{sp.lower()}.json"
            if dp_path.exists():
                try:
                    dp_raw = json.loads(dp_path.read_text(encoding="utf-8"))
                    if isinstance(dp_raw, dict):
                        direct_map = parse_pinnacle_direct_to_consensus(
                            dp_raw.get("matchups") or [],
                            dp_raw.get("markets") or [],
                            sport=sp,
                            known_ncaab_teams=known_t,
                            fetched_utc=dp_raw.get("fetched_utc"),
                        )
                except Exception:
                    direct_map = {}

            if direct_map and base_map:
                smap = merge_direct_pinnacle_into_consensus(base_map, direct_map)
            else:
                smap = direct_map or base_map
            maps_by_sport[sp] = (smap, sorted({t for pair in smap.keys() for t in pair}))

        smap, sharp_team_list = maps_by_sport[sp]
        if not smap:
            continue
        away = str(p.get("away_team") or "")
        home = str(p.get("home_team") or "")
        if not away or not home:
            continue
        if sp == "NCAAB":
            a_key = _match_ncaab_to_sharp_team(away, sharp_team_list) or away
            h_key = _match_ncaab_to_sharp_team(home, sharp_team_list) or home
        else:
            a_key = away
            h_key = home
        mt = str(p.get("market_type") or "").upper()
        if mt not in {"ML", "SPREAD", "TOTAL"}:
            continue
        line = p.get("line")
        sharp_line = (-float(line) if (mt == "SPREAD" and line is not None) else (float(line) if line is not None else None))
        s_info = lookup_sharp_market_prob(
            smap,
            a_key,
            h_key,
            market_type=mt,
            side=str(p.get("side") or "YES"),
            line=sharp_line,
            yes_is_home=False,
            event_date=str(p.get("event_date") or "") or None,
        )
        if not s_info:
            game_rec = smap.get((a_key, h_key)) or smap.get((h_key, a_key))
            if game_rec and mt in {"TOTAL", "SPREAD"}:
                book_dict = game_rec.get("totals" if mt == "TOTAL" else "spreads") or {}
                if book_dict:
                    prob_key = "over_prob" if mt == "TOTAL" else "home_prob"
                    main_ln = min(
                        book_dict.keys(),
                        key=lambda ln: abs(float((book_dict[ln] or {}).get(prob_key, 0.5)) - 0.5),
                    )
                    p["pinnacle_prob"] = None
                    p["sharp_prob"] = None
                    p["sharp_edge_cents"] = None
                    p["pinnacle_taker_ev_pct"] = None
                    p["pinnacle_maker_ev_pct"] = None
                    p["pinnacle_line_moved"] = True
                    p["pinnacle_main_line"] = float(main_ln)
                    p["pinnacle_fetched_utc"] = game_rec.get("pinnacle_fetched_utc")
            continue
        pin_p = s_info.get("pinnacle_prob")
        # Skip non-Pinnacle stale outlier lines (>=0.5 pts off consensus)
        if pin_p is None and float(s_info.get("line_gap_vs_consensus") or 0.0) >= 0.5:
            continue
        if pin_p is not None:
            prob_use = float(pin_p)
            src = "Pinnacle"
        elif s_info.get("has_tier1"):
            prob_use = float(s_info["sharp_prob"])
            src = "Sharp"
        else:
            continue

        ask = float(p.get("price_paid") or 0.5)
        mkr = float(p.get("maker_bid_price") or ask)
        pt_ev, fee_c = polymarket_us_fee_adj_ev_pct(prob_use, ask, theta=theta)
        pm_ev, _ = polymarket_us_fee_adj_ev_pct(prob_use, mkr, theta=0.0)
        eff_c = ask + fee_c
        so = s_info.get("pinnacle_side_odds")
        oo = s_info.get("pinnacle_opp_odds")
        p["pinnacle_prob"] = round(prob_use, 4)
        p["sharp_prob"] = round(prob_use, 4)
        p["sharp_edge_cents"] = round((prob_use - eff_c) * 100.0, 2)
        p["pinnacle_line_moved"] = False
        p["pinnacle_taker_ev_pct"] = round(pt_ev, 2)
        p["pinnacle_maker_ev_pct"] = round(pm_ev, 2)
        p["pinnacle_source"] = src
        p["pinnacle_direct"] = bool(s_info.get("pinnacle_direct", False)) and pin_p is not None
        p["pinnacle_fetched_utc"] = s_info.get("pinnacle_fetched_utc")
        p["pinnacle_side_odds"] = int(so) if so is not None else None
        p["pinnacle_opp_odds"] = int(oo) if oo is not None else None
        p["pinnacle_quote_str"] = f"{int(so):+d} / Opp {int(oo):+d}" if (so is not None and oo is not None) else ""
        p["book_dispersion_pct"] = round(float(s_info.get("book_dispersion") or 0.0) * 100.0, 2)


def format_book_edge_table(payload: dict[str, Any], top_n: int = 25) -> str:
    plays = (payload.get("plays") or [])[:top_n]
    ts = payload.get("generated_utc") or ""
    if not plays:
        return f"\nSPORTSBOOK VS. POLYMARKET US SCANNER (No Model) @ {ts}\nNo +EV mispricings found."
    lines = [
        f"\nSPORTSBOOK VS. POLYMARKET US SCANNER (Zero Model — Pure Book Fair vs. PM Fee) @ {ts}",
        "=" * 124,
        f"{'#':>2} {'TAG':<10} {'SPT':<6} {'DATE':<5} {'MATCHUP':<18} {'PLAY':<22} {'ASK+FEE':>9} {'MKR':>6} {'BOOK%':>6} {'TKR EV':>8} {'MKR EV':>8} {'BOOKS':<16}",
        "-" * 124,
    ]
    for p in plays:
        lines.append(
            f"{p.get('rank', 0):>2} {p['signal']:<10} {p['sport']:<6} {str(p.get('event_date',''))[5:10]:<5} "
            f"{p['matchup'][:18]:<18} {p['selection'][:22]:<22} "
            f"{p['effective_cost']*100:>8.2f}c {p['maker_bid_price']*100:>5.1f}c {p['book_fair_prob']*100:>5.1f}% "
            f"{p['fee_adj_ev_pct']:>+7.2f}% {p['maker_ev_pct']:>+7.1f}% {p['book_label'][:16]:<16}"
        )
    lines.append("-" * 124)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Sportsbook vs. Polymarket US Edge Scanner (No Model)")
    parser.add_argument("--sports", nargs="+", default=list(BOOK_EDGE_SPORTS), help="Sports to scan (NBA NHL NFL NCAAB)")
    parser.add_argument("--min-taker-ev", type=float, default=-0.5, help="Minimum taker EV% after Polymarket fee")
    parser.add_argument("--min-maker-ev", type=float, default=1.5, help="Minimum $0-fee maker EV%")
    parser.add_argument("--max-spread", type=float, default=6.0, help="Max PM US spread in cents")
    parser.add_argument("--all-lines", action="store_true", help="Show all matching lines instead of 1 best line per game market")
    parser.add_argument("--no-verify", action="store_true", help="Skip per-market /bbo + /book depth verification")
    parser.add_argument("--no-save", action="store_true", help="Do not write data/reports/book_edge_latest.json")
    parser.add_argument("--top", type=int, default=25, help="Max rows to print")
    args = parser.parse_args()

    res = scan_book_edge_all(
        sports=args.sports,
        min_taker_ev_pct=args.min_taker_ev,
        min_maker_ev_pct=args.min_maker_ev,
        max_spread_cents=args.max_spread,
        verify_live_book=not args.no_verify,
        dedupe_per_market_type=not args.all_lines,
        save_path=None if args.no_save else DEFAULT_BOOK_EDGE_REPORT,
    )
    print(format_book_edge_table(res, top_n=args.top))


if __name__ == "__main__":
    main()
