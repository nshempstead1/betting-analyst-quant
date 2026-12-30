"""Live 5-Venue Line-Shopping Comparator: Polymarket US, Kalshi, DraftKings, FanDuel & BetMGM.

Compares every upcoming model play and Games-board market across the owner's 5 accounts
on an identical net-of-fee break-even probability scale (`net_edge = p_at_line - breakeven`):
  1. Polymarket US (API Taker): `breakeven = ask + round(0.0695 * ask * (1 - ask), 4)`
  2. Kalshi (Taker):            `breakeven = ask + round(0.0700 * ask * (1 - ask), 4)`
  3. DraftKings (Sportsbook):   `breakeven = 1 / decimal_odds` (vig embedded, $0 extra fee)
  4. FanDuel (Sportsbook):      `breakeven = 1 / decimal_odds`
  5. BetMGM (Sportsbook):       `breakeven = 1 / decimal_odds`

Strictly read-only:
  - Never places, modifies, or cancels any order on any venue.
  - Reads `THE_ODDS_API_KEY` from environment or `/etc/quant-v2-odds-research.env` without
    ever logging, printing, or exposing key material or full request URLs.
  - Caches per-sport Odds API responses on disk (`data/cache/venue_odds_{sport}.json`,
    10-minute default TTL, 3 credits per refresh, hard 250k remaining-credits safety floor).
"""
from __future__ import annotations

import json
import os
import pathlib
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

from betting_analyst.paper_tracking import (
    _V8_NBA_TEAM_TO_CODE,
    _V8_NHL_TEAM_TO_CODE,
    _float_or_none,
    _v4_side_matches,
    _v7_team_side_matches,
    _v8_logit,
    _v8_norm_pro_code,
    _v8_sigmoid,
    parse_utc,
    pm_taker_fee,
)

SPORT_TO_ODDS_API_KEY: Dict[str, str] = {
    "NBA": "basketball_nba",
    "NHL": "icehockey_nhl",
    "NFL": "americanfootball_nfl",
    "NCAAB": "basketball_ncaab",
    "NCAAF": "americanfootball_ncaaf",
}

SHOP_BOOKMAKERS: Tuple[str, ...] = ("kalshi", "draftkings", "fanduel", "betmgm")
VENUE_META: Dict[str, Tuple[str, str]] = {
    "polymarket": ("Polymarket", "PM"),
    "kalshi": ("Kalshi", "Kalshi"),
    "draftkings": ("DraftKings", "DK"),
    "fanduel": ("FanDuel", "FD"),
    "betmgm": ("BetMGM", "MGM"),
}

_NFL_TEAM_TO_CODE: Dict[str, str] = {
    "ARI": "ARI", "ARIZONA": "ARI", "ARIZONA CARDINALS": "ARI", "CARDINALS": "ARI",
    "ATL": "ATL", "ATLANTA": "ATL", "ATLANTA FALCONS": "ATL", "FALCONS": "ATL",
    "BAL": "BAL", "BALTIMORE": "BAL", "BALTIMORE RAVENS": "BAL", "RAVENS": "BAL",
    "BUF": "BUF", "BUFFALO": "BUF", "BUFFALO BILLS": "BUF", "BILLS": "BUF",
    "CAR": "CAR", "CAROLINA": "CAR", "CAROLINA PANTHERS": "CAR", "PANTHERS": "CAR",
    "CHI": "CHI", "CHICAGO": "CHI", "CHICAGO BEARS": "CHI", "BEARS": "CHI",
    "CIN": "CIN", "CINCINNATI": "CIN", "CINCINNATI BENGALS": "CIN", "BENGALS": "CIN",
    "CLE": "CLE", "CLEVELAND": "CLE", "CLEVELAND BROWNS": "CLE", "BROWNS": "CLE",
    "DAL": "DAL", "DALLAS": "DAL", "DALLAS COWBOYS": "DAL", "COWBOYS": "DAL",
    "DEN": "DEN", "DENVER": "DEN", "DENVER BRONCOS": "DEN", "BRONCOS": "DEN",
    "DET": "DET", "DETROIT": "DET", "DETROIT LIONS": "DET", "LIONS": "DET",
    "GB": "GB", "GNB": "GB", "GREEN BAY": "GB", "GREEN BAY PACKERS": "GB", "PACKERS": "GB",
    "HOU": "HOU", "HOUSTON": "HOU", "HOUSTON TEXANS": "HOU", "TEXANS": "HOU",
    "IND": "IND", "INDIANAPOLIS": "IND", "INDIANAPOLIS COLTS": "IND", "COLTS": "IND",
    "JAX": "JAX", "JAC": "JAX", "JACKSONVILLE": "JAX", "JACKSONVILLE JAGUARS": "JAX", "JAGUARS": "JAX",
    "KC": "KC", "KAN": "KC", "KANSAS CITY": "KC", "KANSAS CITY CHIEFS": "KC", "CHIEFS": "KC",
    "LAC": "LAC", "LA CHARGERS": "LAC", "LOS ANGELES CHARGERS": "LAC", "CHARGERS": "LAC",
    "LAR": "LAR", "LA": "LAR", "LA RAMS": "LAR", "LOS ANGELES RAMS": "LAR", "RAMS": "LAR",
    "LV": "LV", "LVR": "LV", "OAK": "LV", "LAS VEGAS": "LV", "LAS VEGAS RAIDERS": "LV", "RAIDERS": "LV",
    "MIA": "MIA", "MIAMI": "MIA", "MIAMI DOLPHINS": "MIA", "DOLPHINS": "MIA",
    "MIN": "MIN", "MINNESOTA": "MIN", "MINNESOTA VIKINGS": "MIN", "VIKINGS": "MIN",
    "NE": "NE", "NWE": "NE", "NEW ENGLAND": "NE", "NEW ENGLAND PATRIOTS": "NE", "PATRIOTS": "NE",
    "NO": "NO", "NOR": "NO", "NEW ORLEANS": "NO", "NEW ORLEANS SAINTS": "NO", "SAINTS": "NO",
    "NYG": "NYG", "NY GIANTS": "NYG", "NEW YORK GIANTS": "NYG", "GIANTS": "NYG",
    "NYJ": "NYJ", "NY JETS": "NYJ", "NEW YORK JETS": "NYJ", "JETS": "NYJ",
    "PHI": "PHI", "PHILADELPHIA": "PHI", "PHILADELPHIA EAGLES": "PHI", "EAGLES": "PHI",
    "PIT": "PIT", "PITTSBURGH": "PIT", "PITTSBURGH STEELERS": "PIT", "STEELERS": "PIT",
    "SEA": "SEA", "SEATTLE": "SEA", "SEATTLE SEAHAWKS": "SEA", "SEAHAWKS": "SEA",
    "SF": "SF", "SFO": "SF", "SAN FRANCISCO": "SF", "SAN FRANCISCO 49ERS": "SF", "49ERS": "SF",
    "TB": "TB", "TAM": "TB", "TAMPA BAY": "TB", "TAMPA BAY BUCCANEERS": "TB", "BUCCANEERS": "TB",
    "TEN": "TEN", "TENNESSEE": "TEN", "TENNESSEE TITANS": "TEN", "TITANS": "TEN",
    "WAS": "WAS", "WSH": "WAS", "WASHINGTON": "WAS", "WASHINGTON COMMANDERS": "WAS", "COMMANDERS": "WAS",
}

_SPREAD_PTS_TO_LOGIT: Dict[str, float] = {
    "NCAAB": 0.145,
    "NBA": 0.125,
    "NFL": 0.135,
    "NCAAF": 0.095,
    "NHL": 0.550,
}

_TOTAL_PTS_TO_LOGIT: Dict[str, float] = {
    "NCAAB": 0.110,
    "NBA": 0.095,
    "NFL": 0.105,
    "NCAAF": 0.085,
    "NHL": 0.350,
}

_RESEARCH_ENV_PATH = pathlib.Path("/etc/quant-v2-odds-research.env")
_MIN_REMAINING_CREDITS_FLOOR = 250_000
_DEFAULT_CACHE_TTL_SECONDS = 180


def kalshi_taker_fee(price: float) -> float:
    """Kalshi standard taker fee curve (`0.07 * p * (1 - p)`, rounded to 4 decimals)."""
    p = max(0.0, min(1.0, float(price)))
    return round(0.0700 * p * (1.0 - p), 4)


def decimal_to_american_str(dec: float) -> str:
    """Convert decimal odds (`>= 1.01`) to standard American odds string (`-110`, `+145`)."""
    d = float(dec)
    if d >= 2.0:
        return f"+{int(round((d - 1.0) * 100.0))}"
    if d <= 1.0001:
        return "-9999"
    return f"-{int(round(100.0 / (d - 1.0)))}"


def _resolve_odds_api_key() -> str:
    """Resolve THE_ODDS_API_KEY from root-only research env file (preferred) or env without logging it."""
    try:
        if _RESEARCH_ENV_PATH.exists():
            for raw_line in _RESEARCH_ENV_PATH.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "THE_ODDS_API_KEY":
                    val = v.strip().strip("'").strip('"')
                    if val and not val.startswith("<"):
                        return val
    except OSError:
        pass
    env_k = os.environ.get("THE_ODDS_API_KEY", "").strip()
    if env_k and not env_k.startswith("<"):
        return env_k
    return ""


def load_cached_venue_odds_meta(
    sport: str,
    cache_dir: pathlib.Path,
    *,
    max_age_seconds: int = 900,
    now_dt: Optional[datetime] = None,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Load cached multi-venue Odds API events and fetched_utc from disk if strictly live."""
    sp = str(sport or "").upper()
    path = cache_dir / f"venue_odds_{sp.lower()}.json"
    if not path.exists():
        return [], None
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], None
    if not isinstance(blob, dict):
        return [], None
    fetched_str = str(blob.get("fetched_utc") or "").strip() or None
    fetched = parse_utc(fetched_str)
    now = now_dt or datetime.now(timezone.utc)
    if fetched is None or (now - fetched).total_seconds() > max_age_seconds:
        return [], None
    events = blob.get("events")
    return (events if isinstance(events, list) else []), fetched_str


def load_cached_venue_odds(
    sport: str,
    cache_dir: pathlib.Path,
    *,
    max_age_seconds: int = 900,
    now_dt: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Load cached multi-venue Odds API events from disk if fresh."""
    events, _ = load_cached_venue_odds_meta(sport, cache_dir, max_age_seconds=max_age_seconds, now_dt=now_dt)
    return events


def fetch_live_venue_odds_cached(
    sport: str,
    cache_dir: pathlib.Path,
    *,
    ttl_seconds: int = _DEFAULT_CACHE_TTL_SECONDS,
    timeout_seconds: float = 12.0,
) -> Tuple[List[Dict[str, Any]], str]:
    """Fetch or return disk-cached Kalshi + DK + FanDuel + BetMGM odds (3 credits/refresh)."""
    sp = str(sport or "").upper()
    sp_key = SPORT_TO_ODDS_API_KEY.get(sp)
    if not sp_key:
        return [], "unsupported_sport"

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"venue_odds_{sp.lower()}.json"
    now = datetime.now(timezone.utc)

    if cache_path.exists():
        try:
            blob = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(blob, dict):
                fetched = parse_utc(blob.get("fetched_utc"))
                rem_prev = blob.get("remaining_credits")
                if isinstance(rem_prev, (int, float)) and rem_prev < _MIN_REMAINING_CREDITS_FLOOR:
                    events = blob.get("events")
                    return (events if isinstance(events, list) else []), "quota_floor_guard"
                if fetched is not None and (now - fetched).total_seconds() < ttl_seconds:
                    events = blob.get("events")
                    return (events if isinstance(events, list) else []), "cache_hit"
        except (OSError, ValueError):
            pass

    api_key = _resolve_odds_api_key()
    if not api_key:
        return load_cached_venue_odds(sp, cache_dir, max_age_seconds=6 * 3600, now_dt=now), "no_api_key"

    url = f"https://api.the-odds-api.com/v4/sports/{sp_key}/odds"
    params = {
        "apiKey": api_key,
        "markets": "h2h,spreads,totals",
        "bookmakers": ",".join(SHOP_BOOKMAKERS),
        "oddsFormat": "decimal",
    }
    try:
        resp = requests.get(url, params=params, timeout=timeout_seconds)
    except requests.RequestException as exc:
        # Never format `exc` directly because requests exceptions may embed the query URL.
        return load_cached_venue_odds(sp, cache_dir, max_age_seconds=6 * 3600, now_dt=now), f"network_err:{type(exc).__name__}"

    if resp.status_code != 200:
        return load_cached_venue_odds(sp, cache_dir, max_age_seconds=6 * 3600, now_dt=now), f"http_{resp.status_code}"

    try:
        events = resp.json()
    except ValueError:
        return load_cached_venue_odds(sp, cache_dir, max_age_seconds=6 * 3600, now_dt=now), "invalid_json"
    if not isinstance(events, list):
        return [], "unexpected_payload"

    rem_hdr = _float_or_none(resp.headers.get("x-requests-remaining"))
    last_hdr = _float_or_none(resp.headers.get("x-requests-last"))
    out_blob = {
        "sport": sp,
        "sport_key": sp_key,
        "fetched_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bookmakers": list(SHOP_BOOKMAKERS),
        "last_credits": (int(last_hdr) if last_hdr is not None else None),
        "remaining_credits": (int(rem_hdr) if rem_hdr is not None else None),
        "events": events,
    }
    tmp_path = cache_path.with_suffix(".json.tmp")
    try:
        tmp_path.write_text(json.dumps(out_blob, separators=(",", ":")), encoding="utf-8")
        tmp_path.replace(cache_path)
    except OSError:
        pass
    return events, "fetched_live"


def _known_cfb_set() -> Optional[set[str]]:
    try:
        from betting_analyst.ncaaf_data import _STATIC_NCAAF_ALIASES
        return set(_STATIC_NCAAF_ALIASES.values())
    except Exception:
        return None


def match_venue_odds_event(
    *,
    sport: str,
    away_candidates: Sequence[str],
    home_candidates: Sequence[str],
    start_dt: Optional[datetime],
    events: Sequence[Dict[str, Any]],
    known_cfb: Optional[set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Match a Polymarket game/play against a multi-book Odds API event list."""
    sp = str(sport or "").upper()
    away_clean = [str(x).strip() for x in away_candidates if str(x or "").strip()]
    home_clean = [str(x).strip() for x in home_candidates if str(x or "").strip()]
    if not away_clean or not home_clean or not events:
        return None

    pro_table: Optional[Dict[str, str]] = None
    if sp == "NBA":
        pro_table = _V8_NBA_TEAM_TO_CODE
    elif sp == "NHL":
        pro_table = _V8_NHL_TEAM_TO_CODE
    elif sp == "NFL":
        pro_table = _NFL_TEAM_TO_CODE

    away_code = ""
    home_code = ""
    if pro_table is not None:
        away_code = next((_v8_norm_pro_code(x, pro_table) for x in away_clean if _v8_norm_pro_code(x, pro_table) in pro_table.values()), "")
        home_code = next((_v8_norm_pro_code(x, pro_table) for x in home_clean if _v8_norm_pro_code(x, pro_table) in pro_table.values()), "")

    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev_start = parse_utc(ev.get("commence_time"))
        if start_dt is not None and ev_start is not None:
            if abs((ev_start - start_dt).total_seconds()) > 18 * 3600:
                continue
        ev_away = str(ev.get("away_team") or "").strip()
        ev_home = str(ev.get("home_team") or "").strip()
        if not ev_away or not ev_home:
            continue

        if pro_table is not None and away_code and home_code:
            ea_code = _v8_norm_pro_code(ev_away, pro_table)
            eh_code = _v8_norm_pro_code(ev_home, pro_table)
            if ea_code == away_code and eh_code == home_code:
                return ev
            continue

        a_ok = any(
            _v4_side_matches(a, ev_away, ev_away, ev_away)
            or _v7_team_side_matches(sp, a, ev_away, known_cfb)
            for a in away_clean
        )
        if not a_ok:
            continue
        h_ok = any(
            _v4_side_matches(h, ev_home, ev_home, ev_home)
            or _v7_team_side_matches(sp, h, ev_home, known_cfb)
            for h in home_clean
        )
        if h_ok:
            return ev
    return None


def _norm_team_eq(a: str, b: str) -> bool:
    s1 = re.sub(r"\s+", " ", str(a or "").strip().lower())
    s2 = re.sub(r"\s+", " ", str(b or "").strip().lower())
    return bool(s1 and s1 == s2)


def evaluate_5_venues_for_side(
    *,
    sport: str,
    market_type: str,
    side: str,
    line: Optional[float],
    model_prob: Optional[float],
    pm_ask: Optional[float],
    matched_event: Optional[Dict[str, Any]],
    pm_updated_utc: Optional[str] = None,
    now_dt: Optional[datetime] = None,
    max_book_age_seconds: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Compare Polymarket (API Taker), Kalshi (Taker), DraftKings, FanDuel & BetMGM for one side."""
    if model_prob is None or not (0.005 < float(model_prob) < 0.995):
        return None
    sp = str(sport or "").upper()
    mtype = str(market_type or "").upper()
    sd = str(side or "YES").upper()
    if mtype not in ("ML", "SPREAD", "TOTAL") or sd not in ("YES", "NO"):
        return None
    if mtype in ("SPREAD", "TOTAL") and line is None:
        return None

    p_base = float(model_prob)
    quotes: List[Dict[str, Any]] = []
    pm_edge: Optional[float] = None

    # 1. Polymarket US (API Taker: 0.0695 * p * (1 - p))
    if pm_ask is not None and 0.01 <= float(pm_ask) <= 0.99:
        ask_f = round(float(pm_ask), 4)
        fee_pm = pm_taker_fee(ask_f)
        be_pm = round(ask_f + fee_pm, 4)
        pm_edge = round(p_base - be_pm, 4)
        ev_pm = round((p_base / be_pm) - 1.0, 4) if be_pm > 0 else 0.0
        px_s = f"{ask_f * 100.0:.1f}".rstrip("0").rstrip(".") + "¢"
        target_ln = None
        if mtype == "SPREAD" and line is not None:
            target_ln = round(float(line) if sd == "YES" else -float(line), 2)
        elif mtype == "TOTAL" and line is not None:
            target_ln = round(float(line), 2)
        quotes.append(
            {
                "venue": "polymarket",
                "label": "Polymarket",
                "short": "PM",
                "price_display": px_s,
                "raw_ask": ask_f,
                "fee": fee_pm,
                "breakeven": be_pm,
                "model_prob": round(p_base, 4),
                "net_edge": pm_edge,
                "ev_roi": ev_pm,
                "venue_line": target_ln,
                "differs_line": False,
                "updated_utc": pm_updated_utc,
            }
        )

    # 2. Kalshi + DraftKings + FanDuel + BetMGM from matched Odds API event
    if isinstance(matched_event, dict):
        ev_away = str(matched_event.get("away_team") or "").strip()
        ev_home = str(matched_event.get("home_team") or "").strip()
        oa_mkt_key = {"ML": "h2h", "SPREAD": "spreads", "TOTAL": "totals"}[mtype]
        target_team = ev_away if sd == "YES" else ev_home
        target_sp = (float(line) if sd == "YES" else -float(line)) if (mtype == "SPREAD" and line is not None) else None
        target_tot = float(line) if (mtype == "TOTAL" and line is not None) else None
        max_sp_diff = 0.0 if sp in ("NFL", "NHL") else 1.5
        max_tot_diff = 0.5 if sp in ("NFL", "NHL") else 2.0

        for bm in matched_event.get("bookmakers") or []:
            if not isinstance(bm, dict):
                continue
            bkey = str(bm.get("key") or "").strip().lower()
            if bkey not in VENUE_META or bkey == "polymarket":
                continue
            lbl, sh = VENUE_META[bkey]
            b_upd = bm.get("last_update")
            if now_dt is not None and max_book_age_seconds is not None:
                upd_dt = parse_utc(b_upd)
                if upd_dt is not None and (now_dt - upd_dt).total_seconds() > max_book_age_seconds:
                    continue
            mkt_obj = next(
                (m for m in (bm.get("markets") or []) if isinstance(m, dict) and str(m.get("key") or "") == oa_mkt_key),
                None,
            )
            if not mkt_obj:
                continue
            outcomes = mkt_obj.get("outcomes") or []
            chosen: Optional[Dict[str, Any]] = None
            if mtype in ("ML", "SPREAD"):
                for oc in outcomes:
                    if isinstance(oc, dict) and _norm_team_eq(str(oc.get("name") or ""), target_team):
                        chosen = oc
                        break
            else:
                want_ou = "over" if sd == "YES" else "under"
                for oc in outcomes:
                    if isinstance(oc, dict) and str(oc.get("name") or "").strip().lower() == want_ou:
                        chosen = oc
                        break
            if not chosen:
                continue

            dec = _float_or_none(chosen.get("price"))
            if dec is None or dec <= 1.005:
                continue

            p_venue = p_base
            v_line: Optional[float] = None
            differs_ln = False
            ln_prefix = ""

            if mtype == "SPREAD" and target_sp is not None:
                v_pt = _float_or_none(chosen.get("point"))
                if v_pt is None:
                    continue
                line_diff = float(v_pt) - float(target_sp)
                if abs(line_diff) > max_sp_diff + 1e-6:
                    continue
                v_line = round(float(v_pt), 2)
                if abs(line_diff) >= 0.25:
                    differs_ln = True
                    slope = _SPREAD_PTS_TO_LOGIT.get(sp, 0.125)
                    p_venue = max(0.01, min(0.99, _v8_sigmoid(_v8_logit(p_base) + slope * line_diff)))
                    ln_prefix = f"{v_pt:+.1f} "
            elif mtype == "TOTAL" and target_tot is not None:
                v_pt = _float_or_none(chosen.get("point"))
                if v_pt is None:
                    continue
                tot_diff = float(v_pt) - float(target_tot)
                if abs(tot_diff) > max_tot_diff + 1e-6:
                    continue
                v_line = round(float(v_pt), 2)
                if abs(tot_diff) >= 0.25:
                    differs_ln = True
                    slope = _TOTAL_PTS_TO_LOGIT.get(sp, 0.095)
                    sign = -1.0 if sd == "YES" else 1.0
                    p_venue = max(0.01, min(0.99, _v8_sigmoid(_v8_logit(p_base) + sign * slope * tot_diff)))
                    ou_ch = "O" if sd == "YES" else "U"
                    ln_prefix = f"{ou_ch}{v_pt:g} "

            if bkey == "kalshi":
                # Odds API reports Kalshi contract Ask price as `1 / ask` before Kalshi's 0.07*p*(1-p) taker fee.
                kal_ask = max(0.01, min(0.99, round(1.0 / float(dec), 2)))
                fee_k = kalshi_taker_fee(kal_ask)
                be_v = round(kal_ask + fee_k, 4)
                ne_v = round(p_venue - be_v, 4)
                ev_v = round((p_venue / be_v) - 1.0, 4) if be_v > 0 else 0.0
                px_base = f"{int(round(kal_ask * 100.0))}¢"
                px_disp = f"{ln_prefix.strip()} · {px_base}" if ln_prefix else px_base
                quotes.append(
                    {
                        "venue": "kalshi",
                        "label": lbl,
                        "short": sh,
                        "price_display": px_disp,
                        "raw_ask": kal_ask,
                        "fee": fee_k,
                        "breakeven": be_v,
                        "model_prob": round(p_venue, 4),
                        "net_edge": ne_v,
                        "ev_roi": ev_v,
                        "venue_line": v_line,
                        "differs_line": differs_ln,
                        "updated_utc": b_upd,
                    }
                )
            else:
                be_v = round(1.0 / float(dec), 4)
                ne_v = round(p_venue - be_v, 4)
                ev_v = round(p_venue * float(dec) - 1.0, 4)
                am_s = decimal_to_american_str(float(dec))
                px_disp = f"{ln_prefix}({am_s})" if ln_prefix else am_s
                quotes.append(
                    {
                        "venue": bkey,
                        "label": lbl,
                        "short": sh,
                        "price_display": px_disp,
                        "decimal_odds": round(float(dec), 4),
                        "american_odds": am_s,
                        "fee": 0.0,
                        "breakeven": be_v,
                        "model_prob": round(p_venue, 4),
                        "net_edge": ne_v,
                        "ev_roi": ev_v,
                        "venue_line": v_line,
                        "differs_line": differs_ln,
                        "updated_utc": b_upd,
                    }
                )

    if not quotes:
        return None

    # Sort highest net_edge first; break exact ties in favor of Polymarket so we don't churn on 0.0% ties
    quotes.sort(
        key=lambda q: (
            round(float(q.get("net_edge") or -9.0), 4),
            1 if q.get("venue") == "polymarket" else 0,
            round(float(q.get("ev_roi") or -9.0), 4),
        ),
        reverse=True,
    )
    best = dict(quotes[0])
    best["edge_gain_vs_pm"] = round(float(best["net_edge"]) - float(pm_edge), 4) if pm_edge is not None else None
    return {
        "best_venue": best,
        "venues": quotes,
    }


def enrich_paper_plays_with_venues(
    plays: Sequence[Dict[str, Any]],
    *,
    cache_dir: pathlib.Path,
    live_pm_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
    allow_live_fetch_on_miss: bool = True,
    now_dt: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Return shallow-copied plays where upcoming OPEN plays carry `best_venue` & `venue_quotes`."""
    now = now_dt or datetime.now(timezone.utc)
    known_cfb = _known_cfb_set()
    events_by_sport: Dict[str, List[Dict[str, Any]]] = {}

    # Pre-load (or lazy-warm once per active sport) venue caches needed for upcoming OPEN plays
    needed_sports = {
        str(p.get("sport") or "").upper()
        for p in plays
        if isinstance(p, dict)
        and str(p.get("current_status") or p.get("status") or "OPEN").upper() in ("OPEN", "PENDING")
        and str(p.get("sport") or "").upper() in SPORT_TO_ODDS_API_KEY
    }
    for sp in sorted(needed_sports):
        evs = load_cached_venue_odds(sp, cache_dir, max_age_seconds=900, now_dt=now)
        if not evs and allow_live_fetch_on_miss:
            evs, _ = fetch_live_venue_odds_cached(sp, cache_dir, ttl_seconds=180)
        events_by_sport[sp] = evs

    out: List[Dict[str, Any]] = []
    for p in plays:
        if not isinstance(p, dict):
            continue
        st = str(p.get("current_status") or p.get("status") or "OPEN").upper()
        sp = str(p.get("sport") or "").upper()
        start_dt = parse_utc(p.get("scheduled_start_utc"))
        if st not in ("OPEN", "PENDING") or sp not in SPORT_TO_ODDS_API_KEY:
            out.append(p)
            continue
        if start_dt is not None and start_dt <= now:
            out.append(p)
            continue

        matchup = str(p.get("matchup") or "")
        away_m, home_m = ("", "")
        if " @ " in matchup:
            away_m, home_m = [x.strip() for x in matchup.split(" @ ", 1)]
        away_cands = [x for x in (away_m, str(p.get("away_team") or "")) if x]
        home_cands = [x for x in (home_m, str(p.get("home_team") or "")) if x]

        matched_ev = match_venue_odds_event(
            sport=sp,
            away_candidates=away_cands,
            home_candidates=home_cands,
            start_dt=start_dt,
            events=events_by_sport.get(sp) or [],
            known_cfb=known_cfb,
        )

        side = str(p.get("side") or "YES").upper()
        slug = str(p.get("market_slug") or "")
        pm_ask = _float_or_none(p.get("best_ask") or p.get("displayed_price"))
        pm_ts = str(p.get("quote_utc") or p.get("issue_utc") or "")
        if live_pm_quotes and slug in live_pm_quotes:
            lq = live_pm_quotes[slug]
            yb = _float_or_none(lq.get("yes_bid"))
            ya = _float_or_none(lq.get("yes_ask"))
            if yb is not None and ya is not None and 0.01 <= yb < ya <= 0.99:
                pm_ask = ya if side == "YES" else round(1.0 - yb, 4)
                pm_ts = str(lq.get("checked_utc") or pm_ts)

        comp = evaluate_5_venues_for_side(
            sport=sp,
            market_type=str(p.get("market") or ""),
            side=side,
            line=_float_or_none(p.get("line")),
            model_prob=_float_or_none(p.get("probability")),
            pm_ask=pm_ask,
            matched_event=matched_ev,
            pm_updated_utc=pm_ts or None,
            now_dt=now,
            max_book_age_seconds=1200,
        )
        if not comp:
            out.append(p)
            continue
        cp = dict(p)
        cp["best_venue"] = comp["best_venue"]
        cp["venue_quotes"] = comp["venues"]
        out.append(cp)
    return out
