"""Sharp Sportsbook Consensus Anchor (Pinnacle / Circa / BookMaker Devigging).

Fetches optional live sharp odds from The Odds API v4 (`THE_ODDS_API_KEY`) for NFL, NBA,
NHL, and NCAAB, caches responses locally (default 15m TTL) to protect API quota, devigs
each sportsbook using Power Devig (`stage1_odds.remove_vig_power`), and computes sharp-weighted
fair probabilities for Moneyline, Spread, and Total markets.

Degrades gracefully to an empty dict when `THE_ODDS_API_KEY` is unset or placeholder.
Strictly read-only; never prints or logs API keys.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import requests

from betting_analyst.ev_scanner import normalize_team_code
from betting_analyst.ncaab_data import build_team_matcher, resolve_ncaab_team
from betting_analyst.stage1_odds import remove_vig_power
from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR

ODDS_API_SPORT_KEYS: dict[str, str] = {
    "NFL": "americanfootball_nfl",
    "NBA": "basketball_nba",
    "NHL": "icehockey_nhl",
    "NCAAB": "basketball_ncaab",
}

# Higher weight on true market-making / sharp books
SHARP_BOOK_WEIGHTS: dict[str, float] = {
    "pinnacle": 3.5,
    "circa": 3.0,
    "betfair_ex_eu": 3.0,
    "bookmaker": 2.5,
    "lowvig": 2.0,
    "betonlineag": 1.8,
    "draftkings": 1.2,
    "fanduel": 1.2,
    "betmgm": 1.0,
    "williamhill": 1.0,
    "williamhill_us": 1.0,
    "betrivers": 0.9,
    "espnbet": 0.9,
    "bovada": 0.8,
}

TIER1_SHARP_BOOKS: frozenset[str] = frozenset({"pinnacle", "circa", "betfair_ex_eu", "bookmaker", "lowvig", "betonlineag"})


def _get_user_env_setting(name: str, default: str = "") -> str:
    """Read a read-only Odds API config value from process env or Windows User env registry.

    Allows long-running read-only daemons & terminals started before `SetEnvironmentVariable(..., 'User')`
    to pick up `THE_ODDS_API_KEY` / `ODDS_API_*` without restarting. Never prints or logs values.
    """
    val = os.environ.get(name, "").strip()
    if val:
        return val
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as reg_key:
                reg_val, _ = winreg.QueryValueEx(reg_key, name)
                if isinstance(reg_val, str) and reg_val.strip():
                    return reg_val.strip()
        except Exception:
            pass
    return default


def _get_odds_api_key() -> str | None:
    """Read THE_ODDS_API_KEY from environment/Windows User env without ever logging it."""
    key = _get_user_env_setting("THE_ODDS_API_KEY", "")
    if not key or key.lower() in {"your_api_key_here", "placeholder", "none", "changeme"}:
        return None
    return key


def fetch_odds_api_events_cached(
    sport: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int | None = None,
    regions: str | None = None,
    markets: str | None = None,
    timeout: int = 20,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch live Odds API events with disk TTL caching. Returns (events, source_label).

    Optional env tuning (for free 500-credit tier conservation):
      - `ODDS_API_REGIONS` (default 'eu,us'; set 'eu' for Pinnacle-only at half credit cost)
      - `ODDS_API_MARKETS` (default 'h2h,spreads,totals'; set 'h2h' for 1 credit/pull)
      - `ODDS_API_CACHE_TTL_SECONDS` (default 1800 = 30m disk cache)
    """
    s = sport.strip().upper()
    sport_key = ODDS_API_SPORT_KEYS.get(s)
    if not sport_key:
        return [], "unsupported_sport"

    eff_ttl = int(ttl_seconds if ttl_seconds is not None else _get_user_env_setting("ODDS_API_CACHE_TTL_SECONDS", "1800"))
    eff_regions = (regions if regions is not None else _get_user_env_setting("ODDS_API_REGIONS", "eu,us")).strip()
    eff_markets = (markets if markets is not None else _get_user_env_setting("ODDS_API_MARKETS", "h2h,spreads,totals")).strip()

    cache_path = Path(cache_dir) / f"sharp_consensus_{s.lower()}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    now_ts = time.time()

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            fetched_ts = float(cached.get("fetched_epoch", 0.0))
            if (now_ts - fetched_ts) <= eff_ttl and isinstance(cached.get("events"), list):
                rem = cached.get("requests_remaining")
                rem_txt = f", {rem} credits left" if rem is not None else ""
                return cached["events"], f"cache {int(now_ts - fetched_ts)}s old{rem_txt}"
        except Exception:
            pass

    api_key = _get_odds_api_key()
    if not api_key:
        return [], "no_api_key"

    url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
    params = {
        "apiKey": api_key,
        "regions": eff_regions,
        "markets": eff_markets,
        "oddsFormat": "american",
    }
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        events = resp.json()
        if not isinstance(events, list):
            return [], "invalid_response"
        rem = resp.headers.get("x-requests-remaining")
        payload = {
            "sport": s,
            "fetched_epoch": now_ts,
            "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "requests_remaining": rem,
            "events": events,
        }
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        rem_txt = f", {rem} credits left" if rem is not None else ""
        return events, f"live_odds_api{rem_txt}"
    except Exception:
        # Never expose URL/query params (which contain apiKey) in error strings
        return [], "fetch_error"


def _weighted_avg(pairs: Sequence[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    w_sum = sum(w for _, w in pairs)
    if w_sum <= 0:
        return None
    return sum(v * w for v, w in pairs) / w_sum


def parse_sharp_consensus(
    events: Sequence[dict[str, Any]],
    sport: str,
    known_ncaab_teams: Sequence[str] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Build sharp-weighted devigged consensus probabilities keyed by `(away_team, home_team)`."""
    s = sport.strip().upper()
    ncaab_matcher = build_team_matcher(known_ncaab_teams) if (s == "NCAAB" and known_ncaab_teams) else None
    out: dict[tuple[str, str], dict[str, Any]] = {}

    for ev in events:
        raw_home = str(ev.get("home_team") or "").strip()
        raw_away = str(ev.get("away_team") or "").strip()
        if not raw_home or not raw_away:
            continue

        if s == "NCAAB" and ncaab_matcher is not None:
            home = resolve_ncaab_team(raw_home, ncaab_matcher)
            away = resolve_ncaab_team(raw_away, ncaab_matcher)
        else:
            home = normalize_team_code(s, raw_home)
            away = normalize_team_code(s, raw_away)
        if not home or not away or home == away:
            continue

        ml_home_pairs: list[tuple[float, float]] = []
        ml_books: set[str] = set()
        spread_by_line: dict[float, list[tuple[float, float, str]]] = {}
        total_by_line: dict[float, list[tuple[float, float, str]]] = {}

        for bm in ev.get("bookmakers", []) or []:
            bkey = str(bm.get("key") or "").lower().strip()
            weight = SHARP_BOOK_WEIGHTS.get(bkey, 0.5)
            for mk in bm.get("markets", []) or []:
                mkey = str(mk.get("key") or "").lower().strip()
                outcomes = mk.get("outcomes", []) or []
                if len(outcomes) != 2:
                    continue

                if mkey == "h2h":
                    o_home = next((o for o in outcomes if str(o.get("name", "")).strip() == raw_home), None)
                    o_away = next((o for o in outcomes if str(o.get("name", "")).strip() == raw_away), None)
                    if o_home and o_away:
                        try:
                            p_h, _, _ = remove_vig_power(int(round(float(o_home["price"]))), int(round(float(o_away["price"]))))
                            ml_home_pairs.append((p_h, weight))
                            ml_books.add(bkey)
                        except Exception:
                            pass

                elif mkey == "spreads":
                    o_home = next((o for o in outcomes if str(o.get("name", "")).strip() == raw_home), None)
                    o_away = next((o for o in outcomes if str(o.get("name", "")).strip() == raw_away), None)
                    if o_home and o_away and o_home.get("point") is not None:
                        try:
                            line_h = round(float(o_home["point"]), 2)
                            p_h, _, _ = remove_vig_power(int(round(float(o_home["price"]))), int(round(float(o_away["price"]))))
                            spread_by_line.setdefault(line_h, []).append((p_h, weight, bkey))
                        except Exception:
                            pass

                elif mkey == "totals":
                    o_over = next((o for o in outcomes if str(o.get("name", "")).lower().strip() == "over"), None)
                    o_under = next((o for o in outcomes if str(o.get("name", "")).lower().strip() == "under"), None)
                    if o_over and o_under and o_over.get("point") is not None:
                        try:
                            line_t = round(float(o_over["point"]), 2)
                            p_o, _, _ = remove_vig_power(int(round(float(o_over["price"]))), int(round(float(o_under["price"]))))
                            total_by_line.setdefault(line_t, []).append((p_o, weight, bkey))
                        except Exception:
                            pass

        spread_fair: dict[float, dict[str, Any]] = {}
        for ln, rows in spread_by_line.items():
            p_avg = _weighted_avg([(p, w) for p, w, _ in rows])
            if p_avg is not None:
                bks = sorted({b for _, _, b in rows})
                spread_fair[ln] = {
                    "home_cover_prob": round(p_avg, 5),
                    "books": bks,
                    "has_tier1": any(b in TIER1_SHARP_BOOKS for b in bks),
                }

        total_fair: dict[float, dict[str, Any]] = {}
        for ln, rows in total_by_line.items():
            p_avg = _weighted_avg([(p, w) for p, w, _ in rows])
            if p_avg is not None:
                bks = sorted({b for _, _, b in rows})
                total_fair[ln] = {
                    "over_prob": round(p_avg, 5),
                    "books": bks,
                    "has_tier1": any(b in TIER1_SHARP_BOOKS for b in bks),
                }

        ml_p = _weighted_avg(ml_home_pairs)
        ml_books_sorted = sorted(ml_books)
        out[(away, home)] = {
            "away_team": away,
            "home_team": home,
            "commence_time": ev.get("commence_time"),
            "ml_home_prob": round(ml_p, 5) if ml_p is not None else None,
            "ml_books": ml_books_sorted,
            "ml_has_tier1": any(b in TIER1_SHARP_BOOKS for b in ml_books_sorted),
            "spreads": spread_fair,
            "totals": total_fair,
        }
    return out


def lookup_sharp_market_prob(
    consensus_map: dict[tuple[str, str], dict[str, Any]],
    away_team: str,
    home_team: str,
    market_type: str,
    side: str,
    line: float | None = None,
    yes_is_home: bool = True,
    event_date: str | None = None,
) -> dict[str, Any] | None:
    """Look up devigged sharp-book fair probability for a specific Polymarket US market & side.

    When `event_date` (YYYY-MM-DD) is provided, rejects quotes whose UTC commence date is >1 day away
    so multi-game back-to-back series (e.g., Dec 14 vs Dec 16) never cross-match.
    """
    rec = consensus_map.get((away_team, home_team))
    if not rec:
        return None
    if event_date and rec.get("commence_time"):
        try:
            ev_d = datetime.strptime(str(event_date)[:10], "%Y-%m-%d").date()
            cm_raw = str(rec["commence_time"]).replace("Z", "+00:00")
            cm_dt = datetime.fromisoformat(cm_raw)
            # Polymarket US event dates are US Eastern game dates; convert UTC tipoff to EST (UTC-5)
            cm_et_d = (cm_dt - timedelta(hours=5)).date()
            if cm_et_d != ev_d:
                return None
        except Exception:
            pass
    mk = market_type.strip().upper()
    sd = side.strip().upper()

    if mk == "ML":
        p_h = rec.get("ml_home_prob")
        if p_h is None:
            return None
        p_yes = float(p_h) if yes_is_home else (1.0 - float(p_h))
        p_side = p_yes if sd == "YES" else (1.0 - p_yes)
        return {
            "sharp_prob": round(p_side, 5),
            "books": rec.get("ml_books", []),
            "has_tier1": bool(rec.get("ml_has_tier1", False)),
        }

    if mk == "SPREAD" and line is not None:
        # Match exact home-team line (within 0.05 tolerance)
        target_ln = round(float(line), 2)
        spreads = rec.get("spreads", {})
        best_ln = min(spreads.keys(), key=lambda x: abs(x - target_ln)) if spreads else None
        if best_ln is None or abs(best_ln - target_ln) > 0.05:
            return None
        info = spreads[best_ln]
        p_h = float(info["home_cover_prob"])
        p_yes = p_h if yes_is_home else (1.0 - p_h)
        p_side = p_yes if sd == "YES" else (1.0 - p_yes)
        return {
            "sharp_prob": round(p_side, 5),
            "books": info.get("books", []),
            "has_tier1": bool(info.get("has_tier1", False)),
        }

    if mk == "TOTAL" and line is not None:
        target_ln = round(float(line), 2)
        totals = rec.get("totals", {})
        best_ln = min(totals.keys(), key=lambda x: abs(x - target_ln)) if totals else None
        if best_ln is None or abs(best_ln - target_ln) > 0.05:
            return None
        info = totals[best_ln]
        p_o = float(info["over_prob"])
        p_side = p_o if sd == "YES" else (1.0 - p_o)
        return {
            "sharp_prob": round(p_side, 5),
            "books": info.get("books", []),
            "has_tier1": bool(info.get("has_tier1", False)),
        }

    return None


def load_live_sharp_consensus(
    sport: str,
    known_ncaab_teams: Sequence[str] | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int | None = None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], str]:
    """Convenience helper: fetch (with TTL cache) & parse sharp consensus for a sport."""
    events, source = fetch_odds_api_events_cached(
        sport=sport,
        cache_dir=cache_dir,
        ttl_seconds=ttl_seconds,
    )
    if not events:
        return {}, source
    return parse_sharp_consensus(events, sport=sport, known_ncaab_teams=known_ncaab_teams), source
