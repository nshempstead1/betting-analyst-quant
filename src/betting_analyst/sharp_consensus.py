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
    if s == "NCAAB":
        if known_ncaab_teams:
            ncaab_matcher = build_team_matcher(known_ncaab_teams)
        else:
            ev_teams = sorted(
                {
                    str(ev.get(k) or "").strip()
                    for ev in events
                    for k in ("home_team", "away_team")
                    if str(ev.get(k) or "").strip()
                }
            )
            ncaab_matcher = build_team_matcher(ev_teams) if ev_teams else None
    else:
        ncaab_matcher = None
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
        ml_pin_prob: float | None = None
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
                            if bkey == "pinnacle":
                                ml_pin_prob = p_h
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
                pin_p = next((p for p, _, b in rows if b == "pinnacle"), None)
                spread_fair[ln] = {
                    "home_cover_prob": round(p_avg, 5),
                    "pinnacle_prob": round(pin_p, 5) if pin_p is not None else None,
                    "books": bks,
                    "has_tier1": any(b in TIER1_SHARP_BOOKS for b in bks),
                }

        total_fair: dict[float, dict[str, Any]] = {}
        for ln, rows in total_by_line.items():
            p_avg = _weighted_avg([(p, w) for p, w, _ in rows])
            if p_avg is not None:
                bks = sorted({b for _, _, b in rows})
                pin_p = next((p for p, _, b in rows if b == "pinnacle"), None)
                total_fair[ln] = {
                    "over_prob": round(p_avg, 5),
                    "pinnacle_prob": round(pin_p, 5) if pin_p is not None else None,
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
            "ml_pinnacle_home_prob": round(ml_pin_prob, 5) if ml_pin_prob is not None else None,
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
        pin_h = rec.get("ml_pinnacle_home_prob")
        pin_side = None
        if pin_h is not None:
            pin_yes = float(pin_h) if yes_is_home else (1.0 - float(pin_h))
            pin_side = round(pin_yes if sd == "YES" else (1.0 - pin_yes), 5)
        return {
            "sharp_prob": round(p_side, 5),
            "pinnacle_prob": pin_side,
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
        pin_h = info.get("pinnacle_prob")
        pin_side = None
        if pin_h is not None:
            pin_yes = float(pin_h) if yes_is_home else (1.0 - float(pin_h))
            pin_side = round(pin_yes if sd == "YES" else (1.0 - pin_yes), 5)
        return {
            "sharp_prob": round(p_side, 5),
            "pinnacle_prob": pin_side,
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
        pin_o = info.get("pinnacle_prob")
        pin_side = round(float(pin_o) if sd == "YES" else (1.0 - float(pin_o)), 5) if pin_o is not None else None
        return {
            "sharp_prob": round(p_side, 5),
            "pinnacle_prob": pin_side,
            "books": info.get("books", []),
            "has_tier1": bool(info.get("has_tier1", False)),
        }

    return None


ESPN_SCOREBOARD_PATHS: dict[str, str] = {
    "NFL": "football/nfl",
    "NBA": "basketball/nba",
    "NHL": "hockey/nhl",
    "NCAAB": "basketball/mens-college-basketball",
}


def _parse_american_str(val: Any) -> int | None:
    s = str(val or "").strip().upper()
    if not s:
        return None
    if s == "EVEN":
        return 100
    try:
        return int(round(float(s.replace("+", ""))))
    except ValueError:
        return None


def _parse_line_str(val: Any) -> float | None:
    s = str(val or "").strip().lower().lstrip("ou")
    if not s:
        return None
    try:
        return float(s.replace("+", ""))
    except ValueError:
        return None


def fetch_espn_scoreboard_odds_cached(
    sport: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 900,
    timeout: int = 12,
) -> tuple[list[dict[str, Any]], str]:
    """Keyless fallback: pull live DraftKings ML/Spread/Total odds from ESPN public scoreboards.

    Converts ESPN's scoreboard `odds` array into The Odds API event format so `parse_sharp_consensus`
    works seamlessly when `THE_ODDS_API_KEY` is unset (always tagged `has_tier1=False`).
    """
    s = sport.strip().upper()
    path = ESPN_SCOREBOARD_PATHS.get(s)
    if not path:
        return [], "unsupported_sport"

    cache_path = Path(cache_dir) / f"espn_odds_{s.lower()}.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    now_ts = time.time()
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (now_ts - float(cached.get("fetched_epoch", 0.0))) <= ttl_seconds and isinstance(cached.get("events"), list):
                return cached["events"], f"espn_dk_cache {int(now_ts - float(cached['fetched_epoch']))}s old"
        except Exception:
            pass

    now_utc = datetime.now(timezone.utc)
    # Fetch today and tomorrow ET dates (plus full current week for NFL)
    date_params: list[str | None] = [None]
    if s in {"NBA", "NHL", "NCAAB"}:
        d0 = (now_utc - timedelta(hours=5)).strftime("%Y%m%d")
        d1 = (now_utc + timedelta(hours=19)).strftime("%Y%m%d")
        date_params = [d0, d1]

    events_out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard"
    for dparam in date_params:
        params: dict[str, Any] = {"limit": 200}
        if dparam:
            params["dates"] = dparam
        if s == "NCAAB":
            params["groups"] = 50
        try:
            resp = requests.get(url, params=params, headers={"User-Agent": "betting-analyst-quant/1.0"}, timeout=timeout)
            resp.raise_for_status()
            data = resp.json() or {}
        except Exception:
            continue

        for ev in data.get("events") or []:
            eid = str(ev.get("id") or "")
            if eid in seen_ids:
                continue
            comp = (ev.get("competitions") or [{}])[0]
            competitors = comp.get("competitors") or []
            home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue
            home_name = str((home_c.get("team") or {}).get("displayName") or "").strip()
            away_name = str((away_c.get("team") or {}).get("displayName") or "").strip()
            if not home_name or not away_name:
                continue

            odds_list = comp.get("odds") or []
            if not odds_list:
                continue
            od = odds_list[0]
            markets: list[dict[str, Any]] = []

            # Moneyline
            ml = od.get("moneyline") or {}
            h_ml = _parse_american_str(((ml.get("home") or {}).get("close") or {}).get("odds"))
            a_ml = _parse_american_str(((ml.get("away") or {}).get("close") or {}).get("odds"))
            if h_ml is not None and a_ml is not None:
                markets.append(
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": home_name, "price": h_ml},
                            {"name": away_name, "price": a_ml},
                        ],
                    }
                )

            # Spread
            sp = od.get("pointSpread") or {}
            h_sp_close = (sp.get("home") or {}).get("close") or {}
            a_sp_close = (sp.get("away") or {}).get("close") or {}
            h_sp_ln = _parse_line_str(h_sp_close.get("line"))
            h_sp_px = _parse_american_str(h_sp_close.get("odds"))
            a_sp_px = _parse_american_str(a_sp_close.get("odds"))
            if h_sp_ln is not None and h_sp_px is not None and a_sp_px is not None:
                markets.append(
                    {
                        "key": "spreads",
                        "outcomes": [
                            {"name": home_name, "point": h_sp_ln, "price": h_sp_px},
                            {"name": away_name, "point": -h_sp_ln, "price": a_sp_px},
                        ],
                    }
                )

            # Total
            tot = od.get("total") or {}
            ov_close = (tot.get("over") or {}).get("close") or {}
            un_close = (tot.get("under") or {}).get("close") or {}
            tot_ln = _parse_line_str(ov_close.get("line"))
            ov_px = _parse_american_str(ov_close.get("odds"))
            un_px = _parse_american_str(un_close.get("odds"))
            if tot_ln is not None and ov_px is not None and un_px is not None:
                markets.append(
                    {
                        "key": "totals",
                        "outcomes": [
                            {"name": "Over", "point": tot_ln, "price": ov_px},
                            {"name": "Under", "point": tot_ln, "price": un_px},
                        ],
                    }
                )

            if not markets:
                continue
            seen_ids.add(eid)
            bkey = str(((od.get("provider") or {}).get("name") or "draftkings")).lower().replace(" ", "")
            if "draftkings" in bkey:
                bkey = "draftkings"
            elif "espn" in bkey:
                bkey = "espnbet"
            events_out.append(
                {
                    "id": eid,
                    "commence_time": ev.get("date"),
                    "home_team": home_name,
                    "away_team": away_name,
                    "bookmakers": [{"key": bkey, "markets": markets}],
                }
            )

    if events_out:
        try:
            cache_path.write_text(
                json.dumps(
                    {
                        "sport": s,
                        "fetched_epoch": now_ts,
                        "fetched_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "events": events_out,
                    }
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
        return events_out, "espn_dk_live"
    return [], "no_api_key"


def load_live_sharp_consensus(
    sport: str,
    known_ncaab_teams: Sequence[str] | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int | None = None,
    allow_espn_fallback: bool = True,
) -> tuple[dict[tuple[str, str], dict[str, Any]], str]:
    """Convenience helper: fetch (with TTL cache) & parse sharp consensus for a sport.

    Uses Pinnacle/Circa via The Odds API v4 when `THE_ODDS_API_KEY` is configured, and
    gracefully falls back to keyless ESPN DraftKings scoreboard lines when no key is set.
    """
    events, source = fetch_odds_api_events_cached(
        sport=sport,
        cache_dir=cache_dir,
        ttl_seconds=ttl_seconds,
    )
    if not events and allow_espn_fallback and source in {"no_api_key", "fetch_error"}:
        events, source = fetch_espn_scoreboard_odds_cached(
            sport=sport,
            cache_dir=cache_dir,
            ttl_seconds=min(900, ttl_seconds) if ttl_seconds is not None else 900,
        )
    if not events:
        return {}, source
    return parse_sharp_consensus(events, sport=sport, known_ncaab_teams=known_ncaab_teams), source


# Polymarket US NFL prop_type -> The Odds API v4 player-prop market key
ODDS_API_NFL_PROP_MARKETS: dict[str, str] = {
    "PASS_YDS": "player_pass_yds",
    "PASS_TD": "player_pass_tds",
    "INT": "player_pass_interceptions",
    "RUSH_YDS": "player_rush_yds",
    "REC_YDS": "player_reception_yds",
    "REC": "player_receptions",
    "ANYTIME_TD": "player_anytime_td",
    "SCRIM_YDS": "player_rush_reception_yds",
}
_ODDS_API_MARKET_TO_PROP: dict[str, str] = {v: k for k, v in ODDS_API_NFL_PROP_MARKETS.items()}


def _norm_prop_player(name: str) -> str:
    import re
    import unicodedata

    clean = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    clean = re.sub(r"\b(jr\.?|sr\.?|ii|iii|iv|v)\b", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"[^a-zA-Z0-9\s]", "", clean).lower()
    return re.sub(r"\s+", " ", clean).strip()


def parse_sharp_nfl_player_props(
    event_prop_payloads: Sequence[dict[str, Any]],
) -> dict[tuple[str, str, float], dict[str, Any]]:
    """Devig sportsbook NFL player-prop Over/Under & Anytime TD markets into sharp fair probabilities.

    Returns map keyed by `(player_norm, prop_type, pm_us_threshold_line)`:
      - Sportsbook `Over 59.5` maps to Polymarket US `>= 60` (`point + 0.5`).
      - Sportsbook `player_anytime_td` Yes/No maps to `>= 1` (`line = 1.0`).
    """
    buckets: dict[tuple[str, str, float], list[tuple[float, float, str]]] = {}

    for ev in event_prop_payloads:
        for bm in ev.get("bookmakers") or []:
            bkey = str(bm.get("key") or "").lower()
            weight = SHARP_BOOK_WEIGHTS.get(bkey, 0.7)
            for mkt in bm.get("markets") or []:
                mkey = str(mkt.get("key") or "").lower()
                prop_type = _ODDS_API_MARKET_TO_PROP.get(mkey)
                if not prop_type:
                    continue
                # Group outcomes by (player_norm, point)
                grouped: dict[tuple[str, float], dict[str, int]] = {}
                for o in mkt.get("outcomes") or []:
                    desc = str(o.get("description") or o.get("name") or "").strip()
                    side_nm = str(o.get("name") or "").strip().lower()
                    price_raw = o.get("price")
                    if not desc or price_raw is None:
                        continue
                    try:
                        am_odds = int(round(float(price_raw)))
                    except Exception:
                        continue
                    pnorm = _norm_prop_player(desc)
                    if not pnorm:
                        continue
                    if prop_type == "ANYTIME_TD":
                        if side_nm in {"yes", "over"}:
                            grouped.setdefault((pnorm, 1.0), {})["over"] = am_odds
                        elif side_nm in {"no", "under"}:
                            grouped.setdefault((pnorm, 1.0), {})["under"] = am_odds
                    else:
                        pt = o.get("point")
                        if pt is None:
                            continue
                        try:
                            # Sportsbook Over 59.5 == Polymarket US >= 60 (ceil / +0.5 for half-lines)
                            pt_f = float(pt)
                            pm_line = round(pt_f + 0.5, 2) if abs((pt_f % 1.0) - 0.5) < 1e-6 else round(pt_f, 2)
                        except Exception:
                            continue
                        if side_nm == "over":
                            grouped.setdefault((pnorm, pm_line), {})["over"] = am_odds
                        elif side_nm == "under":
                            grouped.setdefault((pnorm, pm_line), {})["under"] = am_odds

                for (pnorm, pm_line), pair in grouped.items():
                    if "over" in pair and "under" in pair:
                        try:
                            p_yes, _, _ = remove_vig_power(pair["over"], pair["under"])
                            buckets.setdefault((pnorm, prop_type, pm_line), []).append((p_yes, weight, bkey))
                        except Exception:
                            continue

    out: dict[tuple[str, str, float], dict[str, Any]] = {}
    for key, rows in buckets.items():
        p_avg = _weighted_avg([(p, w) for p, w, _ in rows])
        if p_avg is None:
            continue
        bks = sorted({b for _, _, b in rows})
        out[key] = {
            "yes_prob": round(p_avg, 5),
            "books": bks,
            "has_tier1": any(b in TIER1_SHARP_BOOKS for b in bks),
        }
    return out


def fetch_odds_api_nfl_props_cached(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int | None = None,
    regions: str | None = None,
    markets: Sequence[str] | None = None,
    max_events: int = 8,
    timeout: int = 20,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch live NFL player-prop odds per upcoming event from The Odds API v4 with disk TTL caching."""
    api_key = _get_odds_api_key()
    if not api_key:
        return [], "DISABLED (THE_ODDS_API_KEY not set)"

    eff_ttl = int(ttl_seconds if ttl_seconds is not None else int(_get_user_env_setting("ODDS_API_CACHE_TTL_SECONDS", "3600") or "3600"))
    eff_regions = (regions or _get_user_env_setting("ODDS_API_PROP_REGIONS", "us,eu")).strip() or "us,eu"
    eff_markets = ",".join(markets) if markets else ",".join(ODDS_API_NFL_PROP_MARKETS.values())

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cache_file = cdir / "sharp_odds_nfl_props.json"

    if cache_file.exists() and eff_ttl > 0:
        age = time.time() - cache_file.stat().st_mtime
        if age <= eff_ttl:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached, list):
                    return cached, f"CACHE ({int(age)}s old)"
            except Exception:
                pass

    # Reuse cached/live NFL events list to discover Odds API event IDs
    nfl_events, _ = fetch_odds_api_events_cached("NFL", cache_dir=cdir, ttl_seconds=eff_ttl)
    if not nfl_events:
        return [], "NO_NFL_EVENTS"

    payloads: list[dict[str, Any]] = []
    for ev in nfl_events[:max_events]:
        ev_id = ev.get("id")
        if not ev_id:
            continue
        url = f"https://api.the-odds-api.com/v4/sports/americanfootball_nfl/events/{ev_id}/odds"
        try:
            resp = requests.get(
                url,
                params={
                    "apiKey": api_key,
                    "regions": eff_regions,
                    "markets": eff_markets,
                    "oddsFormat": "american",
                },
                timeout=timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    payloads.append(data)
        except Exception:
            continue

    if payloads:
        try:
            cache_file.write_text(json.dumps(payloads), encoding="utf-8")
        except Exception:
            pass
    return payloads, f"LIVE ({len(payloads)} NFL prop events)"


def lookup_sharp_player_prop_prob(
    prop_map: dict[tuple[str, str, float], dict[str, Any]],
    player_norm: str,
    prop_type: str,
    line: float,
    side: str,
) -> dict[str, Any] | None:
    """Look up devigged sharp-book fair probability for a Polymarket US NFL player prop."""
    pnorm = _norm_prop_player(player_norm)
    pt = prop_type.strip().upper()
    sd = side.strip().upper()
    target = round(float(line), 2)

    best_key: tuple[str, str, float] | None = None
    best_diff = 999.0
    for k in prop_map:
        if k[0] == pnorm and k[1] == pt:
            diff = abs(k[2] - target)
            if diff <= 0.15 and diff < best_diff:
                best_diff = diff
                best_key = k

    if best_key is None:
        return None
    info = prop_map[best_key]
    p_yes = float(info["yes_prob"])
    p_side = p_yes if sd == "YES" else (1.0 - p_yes)
    return {
        "sharp_prob": round(p_side, 5),
        "books": info.get("books", []),
        "has_tier1": bool(info.get("has_tier1", False)),
    }


def load_live_sharp_nfl_props(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int | None = None,
) -> tuple[dict[tuple[str, str, float], dict[str, Any]], str]:
    """Convenience helper: fetch (with TTL cache) & parse devigged NFL player-prop sharp consensus."""
    payloads, source = fetch_odds_api_nfl_props_cached(cache_dir=cache_dir, ttl_seconds=ttl_seconds)
    if not payloads:
        return {}, source
    return parse_sharp_nfl_player_props(payloads), source
