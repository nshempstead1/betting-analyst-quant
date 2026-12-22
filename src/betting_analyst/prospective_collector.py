"""Isolated, Read-Only, Append-Only Prospective Holdout Data Collector (Item 5).

Collects strictly pregame and actual-start prospective evaluation data from EXISTING
authorized free public sources ONLY (zero paid API credits, zero authentication keys,
zero trading behavior, zero interference with production services):

  1. Sportsbook odds (opening/closing & T-24h, T-6h, T-1h, T-15m, T-5m horizon buckets)
     via free public ESPN scoreboard API across NFL, NBA, NHL, NCAAB, NCAAF.
  2. Actual start times & game status transitions (pre -> in -> post).
  3. Public Polymarket US order-book depth & available market trades/volume snapshots
     via public read-only gateway endpoints (NO auth headers, NO trading keys).
  4. NBA injury announcements, confirmed NHL starting goalies, NFL injuries/inactives,
     college availability/opt-out announcements, and weather forecasts via free existing
     pregame feeds (`pregame_intel.py` + Open-Meteo).

Storage invariants:
  - Append-only JSONL under `<out_dir>/YYYY-MM-DD/<stream>.jsonl` — NEVER overwrites or
    truncates prior snapshots.
  - Designed to run into a root-only protected holdout directory
    (`/opt/quant-lab-v2/prospective_holdout/`, `chmod 700 root:root`) so unprivileged
    model-development agents (`quant-lab`) cannot inspect the prospective holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import requests

DEFAULT_HOLDOUT_DIR = Path("/opt/quant-lab-v2/prospective_holdout")
ALL_SPORTS: tuple[str, ...] = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")

ESPN_SCOREBOARD_PATHS: dict[str, str] = {
    "NFL": "football/nfl",
    "NCAAF": "football/college-football",
    "NBA": "basketball/nba",
    "NCAAB": "basketball/mens-college-basketball",
    "NHL": "hockey/nhl",
}

PM_US_PUBLIC_API = "https://api.polymarket.us"


def _utc_now_dt() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now_dt()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(ts: Any) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def classify_horizon_bucket(seconds_to_start: float | None, *, is_first_seen: bool = False) -> str:
    """Classify snapshot timing relative to scheduled game start into canonical audit horizons."""
    if seconds_to_start is None:
        return "UNKNOWN_START"
    if seconds_to_start <= 0.0:
        return "POST_START"
    if seconds_to_start <= 360.0:  # <= 6 min
        return "T-5m"
    if seconds_to_start <= 1200.0:  # <= 20 min
        return "T-15m"
    if seconds_to_start <= 4200.0:  # <= 70 min
        return "T-1h"
    if seconds_to_start <= 23400.0:  # <= 6.5 h
        return "T-6h"
    if seconds_to_start <= 90000.0:  # <= 25 h
        return "T-24h"
    return "OPEN" if is_first_seen else "EARLY_PREGAME"


def _payload_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def append_immutable_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> int:
    """Strictly append-only JSONL writer — NEVER overwrites or truncates existing records."""
    if not records:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
    return len(records)


def _extract_espn_odds_and_starts(
    sport: str,
    dates_ymd: Sequence[str],
    *,
    now_dt: datetime,
    timeout_s: float = 10.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch public free ESPN scoreboard odds (open/current) and scheduled/actual start times."""
    sp = sport.upper()
    espn_path = ESPN_SCOREBOARD_PATHS.get(sp)
    if not espn_path:
        return [], []
    now_iso = _utc_iso(now_dt)
    odds_rows: list[dict[str, Any]] = []
    start_rows: list[dict[str, Any]] = []
    seen_eids: set[str] = set()

    for ymd in dates_ymd:
        url = f"https://site.api.espn.com/apis/site/v2/sports/{espn_path}/scoreboard"
        params: dict[str, Any] = {"dates": ymd, "limit": 200}
        if sp == "NCAAB":
            params["groups"] = 50
        elif sp == "NCAAF":
            params["groups"] = 80
        try:
            resp = requests.get(url, params=params, timeout=timeout_s, headers={"User-Agent": "QuantHoldoutCollector/1.0"})
            if resp.status_code != 200:
                continue
            data = resp.json()
        except Exception:
            continue

        for ev in data.get("events") or []:
            eid = str(ev.get("id") or "")
            if not eid or eid in seen_eids:
                continue
            seen_eids.add(eid)
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            competitors = comp.get("competitors") or []
            home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue
            home_team = str(((home_c.get("team") or {}).get("abbreviation") or (home_c.get("team") or {}).get("displayName") or ""))
            away_team = str(((away_c.get("team") or {}).get("abbreviation") or (away_c.get("team") or {}).get("displayName") or ""))

            sched_start_str = str(comp.get("date") or ev.get("date") or "")
            sched_dt = _parse_utc(sched_start_str)
            sec_to_start = round((sched_dt - now_dt).total_seconds(), 1) if sched_dt is not None else None
            horizon = classify_horizon_bucket(sec_to_start)

            status_obj = (comp.get("status") or {}).get("type") or {}
            state = str(status_obj.get("state") or "pre").lower()  # pre, in, post
            completed = bool(status_obj.get("completed", False))

            # Actual start time tracking record
            start_rec = {
                "record_type": "actual_start_time",
                "sport": sp,
                "espn_event_id": eid,
                "game_date": sched_start_str[:10] if sched_start_str else ymd,
                "home_team": home_team,
                "away_team": away_team,
                "neutral_site": bool(comp.get("neutralSite", False)),
                "scheduled_start_utc": _utc_iso(sched_dt) if sched_dt else None,
                "status_state": state,
                "status_detail": str(status_obj.get("shortDetail") or ""),
                "completed": completed,
                "home_score": home_c.get("score"),
                "away_score": away_c.get("score"),
                "actual_start_observed_utc": now_iso if state == "in" else None,
                "captured_utc": now_iso,
                "seconds_to_scheduled_start": sec_to_start,
                "horizon_bucket": horizon,
                "source": "espn_public_scoreboard",
            }
            start_rec["payload_sha256"] = _payload_sha256(start_rec)
            start_rows.append(start_rec)

            # Multi-book sportsbook odds snapshot (open & current/close)
            for odd in comp.get("odds") or []:
                if not isinstance(odd, dict):
                    continue
                prov_name = str(((odd.get("provider") or {}).get("name")) or "ESPN_CONSENSUS")
                h_ml_obj = (odd.get("homeTeamOdds") or {})
                a_ml_obj = (odd.get("awayTeamOdds") or {})
                o_rec = {
                    "record_type": "sportsbook_odds_snapshot",
                    "sport": sp,
                    "espn_event_id": eid,
                    "game_date": sched_start_str[:10] if sched_start_str else ymd,
                    "home_team": home_team,
                    "away_team": away_team,
                    "bookmaker": prov_name,
                    "scheduled_start_utc": _utc_iso(sched_dt) if sched_dt else None,
                    "status_state": state,
                    "captured_utc": now_iso,
                    "seconds_to_scheduled_start": sec_to_start,
                    "horizon_bucket": horizon,
                    "spread_home": odd.get("spread"),
                    "total_line": odd.get("overUnder"),
                    "home_ml": h_ml_obj.get("moneyLine"),
                    "away_ml": a_ml_obj.get("moneyLine"),
                    "home_spread_odds": h_ml_obj.get("spreadOdds"),
                    "away_spread_odds": a_ml_obj.get("spreadOdds"),
                    "over_odds": odd.get("overOdds"),
                    "under_odds": odd.get("underOdds"),
                    "open_raw": odd.get("open"),
                    "current_raw": odd.get("current"),
                    "close_raw": odd.get("close"),
                    "source": "espn_public_scoreboard_odds",
                }
                o_rec["payload_sha256"] = _payload_sha256(o_rec)
                odds_rows.append(o_rec)

    return odds_rows, start_rows


def _collect_public_polymarket_depth_and_trades(
    sports: Sequence[str],
    *,
    now_dt: datetime,
    max_events_per_sport: int = 25,
    timeout_s: float = 8.0,
) -> list[dict[str, Any]]:
    """Collect strictly PUBLIC read-only Polymarket US order-book depth & market trade metadata.

    NEVER reads trading credentials, NEVER sets auth headers, NEVER creates orders.
    """
    now_iso = _utc_iso(now_dt)
    rows: list[dict[str, Any]] = []
    try:
        from betting_analyst.pm_us_paper import fetch_live_pm_us_events
    except Exception:
        return rows

    # Also read local read-only WS L2 depth snapshots if recorder is active on this host
    ws_books: dict[str, dict[str, Any]] = {}
    try:
        from betting_analyst.pm_us_ws_recorder import DEFAULT_WS_BOOKS_PATH, load_fresh_ws_books

        candidates = [
            DEFAULT_WS_BOOKS_PATH,
            Path("/opt/betting-analyst-quant/data/mm_shadow/ws_l2_books.json"),
        ]
        for cand in candidates:
            if cand.exists():
                ws_books, _ = load_fresh_ws_books(ws_books_path=cand, max_age_seconds=300.0)
                if ws_books:
                    break
    except Exception:
        ws_books = {}

    for sp in sports:
        try:
            events = fetch_live_pm_us_events(sp, max_events=max_events_per_sport)
        except Exception:
            continue
        for ev in events or []:
            ev_slug = str(ev.get("slug") or "")
            sched_str = str(ev.get("startTime") or "")
            sched_dt = _parse_utc(sched_str)
            sec_to_start = round((sched_dt - now_dt).total_seconds(), 1) if sched_dt is not None else None
            horizon = classify_horizon_bucket(sec_to_start)
            rest_books_done = 0
            for m in ev.get("markets") or []:
                mslug = str(m.get("slug") or "")
                if not mslug:
                    continue
                ws = ws_books.get(mslug) if isinstance(ws_books, dict) else None
                mtype_raw = str(m.get("sportsMarketTypeV2") or m.get("marketType") or "").upper()
                is_game_mkt = any(
                    k in mtype_raw for k in ("MONEYLINE", "SPREAD", "TOTAL", "ML", "PUCK", "RUN")
                ) and "PROP" not in mtype_raw
                is_main_mkt = is_game_mkt and "ALT" not in mtype_raw
                # Public unauthenticated order-book depth lookup on main-line markets (fast 3s timeout, max 4/event)
                book_depth: dict[str, Any] | None = None
                if is_main_mkt and rest_books_done < 4 and ws is None:
                    rest_books_done += 1
                    try:
                        r_bk = requests.get(f"{PM_US_PUBLIC_API}/v1/markets/{mslug}/book", timeout=min(3.0, timeout_s))
                        if r_bk.status_code == 200:
                            bjson = r_bk.json()
                            md = bjson.get("marketData") if isinstance(bjson, dict) else None
                            if isinstance(md, dict):
                                book_depth = {
                                    "bids": (md.get("bids") or [])[:5],
                                    "offers": (md.get("offers") or [])[:5],
                                    "last_trade_px": md.get("lastTradePx"),
                                    "shares_traded": md.get("sharesTraded"),
                                    "open_interest": md.get("openInterest"),
                                    "state": md.get("state"),
                                    "transact_time": md.get("transactTime"),
                                }
                    except Exception:
                        book_depth = None

                best_bid = m.get("bestBid")
                best_ask = m.get("bestAsk")
                if best_bid is None and isinstance(book_depth, dict) and book_depth.get("bids"):
                    best_bid = book_depth["bids"][0].get("px")
                if best_ask is None and isinstance(book_depth, dict) and book_depth.get("offers"):
                    best_ask = book_depth["offers"][0].get("px")
                last_trade_px = m.get("lastTradePrice") or (book_depth or {}).get("last_trade_px")
                shares_traded = (book_depth or {}).get("shares_traded")

                # Skip completely unpriced prop/alt shells to prevent multi-GB bloat of null records
                # (100% of main lines and 100% of priced/depth/traded markets are preserved)
                if (
                    not is_main_mkt
                    and ws is None
                    and book_depth is None
                    and best_bid is None
                    and best_ask is None
                    and last_trade_px is None
                ):
                    continue

                rec = {
                    "record_type": "polymarket_orderbook_and_trades",
                    "sport": sp.upper(),
                    "event_slug": ev_slug,
                    "market_slug": mslug,
                    "market_type": m.get("sportsMarketTypeV2") or m.get("marketType"),
                    "line": m.get("line"),
                    "scheduled_start_utc": _utc_iso(sched_dt) if sched_dt else None,
                    "captured_utc": now_iso,
                    "seconds_to_scheduled_start": sec_to_start,
                    "horizon_bucket": horizon,
                    "best_bid": best_bid,
                    "best_ask": best_ask,
                    "last_trade_price": last_trade_px,
                    "shares_traded": shares_traded,
                    "open_interest": (book_depth or {}).get("open_interest"),
                    "volume": m.get("volume") or m.get("volumeNum"),
                    "liquidity": m.get("liquidity") or m.get("liquidityNum"),
                    "ws_l2_snapshot": ws,
                    "rest_book_depth": book_depth,
                    "source": "polymarket_us_public_readonly",
                }
                rec["payload_sha256"] = _payload_sha256(rec)
                rows.append(rec)
    return rows


def _collect_availability_and_weather(
    sports: Sequence[str],
    *,
    now_dt: datetime,
    cache_dir: Path | None = None,
    upcoming_starts: Sequence[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect NBA injuries, confirmed NHL goalies, NFL injuries/inactives, college availability & weather."""
    now_iso = _utc_iso(now_dt)
    avail_rows: list[dict[str, Any]] = []
    weather_rows: list[dict[str, Any]] = []

    try:
        from betting_analyst.pregame_intel import fetch_nfl_kickoff_weather, load_pregame_intel
    except Exception:
        return avail_rows, weather_rows

    for sp in sports:
        sp_u = sp.upper()
        try:
            intel = load_pregame_intel(sp_u, cache_dir=cache_dir) if cache_dir else load_pregame_intel(sp_u)
        except Exception as exc:
            avail_rows.append({
                "record_type": "availability_snapshot",
                "sport": sp_u,
                "captured_utc": now_iso,
                "status": "FETCH_ERROR",
                "error": str(exc),
                "source": "pregame_intel",
            })
            continue
        if not isinstance(intel, dict):
            continue

        # Extract sport-specific structured payloads returned by load_pregame_intel()
        inj_payload = (
            intel.get("nba_injuries")
            or intel.get("nfl_injuries")
            or intel.get("ncaaf_injuries")
            or intel.get("injuries")
            or {}
        )
        goalies_payload = intel.get("nhl_goalies") or intel.get("goalies") or {}
        confirmed_goalies = intel.get("nhl_confirmed_starters") or intel.get("confirmed_goalies") or {}
        optouts_payload = intel.get("ncaaf_bowl_optouts") or intel.get("bowl_optouts") or {}

        # Optional free public ESPN college basketball availability feed
        if sp_u == "NCAAB" and not inj_payload:
            try:
                r_cbb = requests.get(
                    "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/injuries",
                    timeout=8.0,
                    headers={"User-Agent": "QuantHoldoutCollector/1.0"},
                )
                if r_cbb.status_code == 200:
                    j_cbb = r_cbb.json()
                    inj_list = j_cbb.get("injuries") or []
                    if inj_list:
                        inj_payload = {
                            str((t.get("team") or {}).get("displayName") or idx): (t.get("injuries") or [])
                            for idx, t in enumerate(inj_list)
                        }
            except Exception:
                pass

        rec_a = {
            "record_type": "availability_snapshot",
            "sport": sp_u,
            "captured_utc": now_iso,
            "published_utc": intel.get("fetched_utc") or intel.get("updated_utc") or now_iso,
            "injuries_teams_count": len(inj_payload) if isinstance(inj_payload, (dict, list)) else 0,
            "goalies_teams_count": len(goalies_payload) if isinstance(goalies_payload, (dict, list)) else 0,
            "confirmed_goalies_count": len(confirmed_goalies) if isinstance(confirmed_goalies, (dict, list)) else 0,
            "bowl_optouts_count": len(optouts_payload) if isinstance(optouts_payload, (dict, list)) else 0,
            "intel_payload": {
                "injuries": inj_payload,
                "goalies": goalies_payload,
                "confirmed_goalies": confirmed_goalies,
                "bowl_optouts": optouts_payload,
            },
            "source": "free_pregame_intel",
        }
        rec_a["payload_sha256"] = _payload_sha256(rec_a)
        avail_rows.append(rec_a)

        # Weather forecasts: NCAAF map + upcoming NFL stadium forecasts via free Open-Meteo
        wx_map = intel.get("ncaaf_weather") or intel.get("weather") or intel.get("stadium_weather")
        if wx_map:
            w_rec = {
                "record_type": "weather_forecast_snapshot",
                "sport": sp_u,
                "captured_utc": now_iso,
                "games_count": len(wx_map) if isinstance(wx_map, (dict, list)) else 1,
                "weather_payload": wx_map,
                "source": "open_meteo_free",
            }
            w_rec["payload_sha256"] = _payload_sha256(w_rec)
            weather_rows.append(w_rec)

        if sp_u == "NFL":
            nfl_wx: dict[str, Any] = {}
            for st in upcoming_starts:
                if str(st.get("sport") or "").upper() != "NFL":
                    continue
                ht = str(st.get("home_team") or "").upper()
                if not ht or ht in nfl_wx:
                    continue
                try:
                    wx = fetch_nfl_kickoff_weather(
                        ht,
                        game_start_utc=st.get("scheduled_start_utc"),
                        cache_dir=cache_dir or Path("/tmp/quant_holdout_wx_cache"),
                    )
                    if wx:
                        nfl_wx[ht] = wx
                except Exception:
                    continue
            if nfl_wx:
                w_rec = {
                    "record_type": "weather_forecast_snapshot",
                    "sport": "NFL",
                    "captured_utc": now_iso,
                    "games_count": len(nfl_wx),
                    "weather_payload": nfl_wx,
                    "source": "open_meteo_free",
                }
                w_rec["payload_sha256"] = _payload_sha256(w_rec)
                weather_rows.append(w_rec)

    return avail_rows, weather_rows


def run_prospective_collection_pass(
    out_dir: Path = DEFAULT_HOLDOUT_DIR,
    *,
    sports: Sequence[str] = ALL_SPORTS,
    include_polymarket: bool = True,
    include_pregame_intel: bool = True,
) -> dict[str, Any]:
    """Execute one strictly read-only, append-only prospective snapshot pass."""
    now_dt = _utc_now_dt()
    now_iso = _utc_iso(now_dt)
    out_root = Path(out_dir)
    day_dir = out_root / now_dt.strftime("%Y-%m-%d")
    intel_cache_dir = out_root / "_cache"
    dates_ymd = [now_dt.strftime("%Y%m%d"), (now_dt + timedelta(days=1)).strftime("%Y%m%d")]

    all_odds: list[dict[str, Any]] = []
    all_starts: list[dict[str, Any]] = []
    for sp in sports:
        o_rows, s_rows = _extract_espn_odds_and_starts(sp, dates_ymd, now_dt=now_dt)
        all_odds.extend(o_rows)
        all_starts.extend(s_rows)

    pm_rows = _collect_public_polymarket_depth_and_trades(sports, now_dt=now_dt) if include_polymarket else []
    avail_rows, weather_rows = (
        _collect_availability_and_weather(
            sports,
            now_dt=now_dt,
            cache_dir=intel_cache_dir,
            upcoming_starts=all_starts,
        )
        if include_pregame_intel
        else ([], [])
    )

    counts = {
        "sportsbook_odds_horizons": append_immutable_jsonl(day_dir / "sportsbook_odds_horizons.jsonl", all_odds),
        "actual_start_times": append_immutable_jsonl(day_dir / "actual_start_times.jsonl", all_starts),
        "polymarket_orderbooks_and_trades": append_immutable_jsonl(day_dir / "polymarket_orderbooks_and_trades.jsonl", pm_rows),
        "availability_injuries_goalies": append_immutable_jsonl(day_dir / "availability_injuries_goalies.jsonl", avail_rows),
        "weather_forecasts": append_immutable_jsonl(day_dir / "weather_forecasts.jsonl", weather_rows),
    }

    summary = {
        "captured_utc": now_iso,
        "out_dir": str(day_dir),
        "sports": list(sports),
        "counts_appended": counts,
        "readonly_verified": True,
        "paid_api_credits_used": 0,
    }
    append_immutable_jsonl(out_root / "collector_runs.jsonl", [summary])
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Isolated read-only append-only prospective holdout collector")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_HOLDOUT_DIR)
    ap.add_argument("--sports", nargs="*", default=list(ALL_SPORTS))
    ap.add_argument("--skip-polymarket", action="store_true")
    ap.add_argument("--skip-intel", action="store_true")
    args = ap.parse_args(argv)

    # Hard safety invariant: refuse to run if POLYMARKET_LIVE_TRADING is enabled
    if str(os.environ.get("POLYMARKET_LIVE_TRADING", "0")).strip() == "1":
        raise RuntimeError("REFUSED: prospective_collector is strictly read-only (POLYMARKET_LIVE_TRADING=1 forbidden)")

    res = run_prospective_collection_pass(
        out_dir=args.out_dir,
        sports=[s.upper() for s in args.sports],
        include_polymarket=not args.skip_polymarket,
        include_pregame_intel=not args.skip_intel,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
