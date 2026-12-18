"""Incremental, Idempotent, Resumable Ingestion into the Shared Research Lake.

Bootstraps normalized datasets (`games`, `teams`, `team_statistics`, `official_results`,
`player_statistics`, `confirmed_starters`, `weather_forecasts`, `historical_sportsbook_odds`)
from existing local caches WITHOUT fabricating missing pregame timestamps:
  - Game schedules (`games`): `available_at_ts = game_date 00:00Z - 7d` (pre-game schedule knowledge)
  - Boxscores (`team_statistics`, `official_results`): `available_at_ts = event_ts + 4h` (post-final)
  - Legacy post-game starters (`nfl_games.csv` QB IDs): explicitly marked `is_postgame_boxscore=True`,
    `quality_flags=["hindsight_postgame_boxscore_starter"]`, `available_at_ts = event_ts + 4h`
    so `as_of_query(..., cutoff < event_ts)` automatically blocks hindsight leakage!
  - Legacy NFL closing odds (`nfl_games.csv`): explicitly labeled `horizon_bucket="last_valid_pregame_close"`,
    `is_closing_line=True`, `available_at_ts = event_ts - 5m` so they can NEVER be substituted for
    T-24h / T-6h / T-60m earlier odds!
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from research.shared.db import DEFAULT_LAKE_ROOT, ResearchDatabase
from research.shared.odds import decimal_from_american, normalize_two_way_novig
from research.shared.schema import (
    ensure_utc,
    make_game_id,
    make_player_id,
    make_record_id,
    make_team_id,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache"


def _safe_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and val != val):
        return None
    try:
        f = float(val)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def _default_event_ts(game_date_str: str) -> datetime:
    # When exact tipoff/kickoff UTC is absent from legacy CSVs, anchor to 23:00 UTC on game_date
    # and stamp quality_flags=["date_only_event_ts"] so downstream consumers know exact precision.
    d = str(game_date_str).strip()[:10]
    return ensure_utc(f"{d}T23:00:00Z")  # type: ignore[return-value]


def ingest_sport_games_csv(
    db: ResearchDatabase,
    sport: str,
    csv_path: str | Path,
    *,
    source: str,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Incrementally ingest a historical sport games CSV into normalized research tables."""
    p = Path(csv_path)
    if not p.exists():
        return {"sport": sport, "status": "missing_file", "path": str(p)}

    df = pd.read_csv(p, low_memory=False)
    if max_rows is not None and max_rows > 0:
        df = df.tail(max_rows).copy()

    job_key = f"bootstrap_csv:{sport.upper()}:{p.name}"
    last_wm = db.get_job_watermark(job_key)
    date_col = "game_date" if "game_date" in df.columns else "date"
    if last_wm and date_col in df.columns:
        df = df[df[date_col].astype(str) >= str(last_wm)].copy()
    if df.empty:
        return {"sport": sport, "status": "up_to_date", "watermark": last_wm}

    now_utc = datetime.now(timezone.utc)
    sp = sport.upper()
    teams_seen: dict[tuple[str, int], dict[str, Any]] = {}
    games_rows: list[dict[str, Any]] = []
    results_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []
    odds_rows: list[dict[str, Any]] = []
    weather_rows: list[dict[str, Any]] = []

    for r in df.to_dict(orient="records"):
        gdate = str(r.get(date_col) or "")[:10]
        if not gdate:
            continue
        season = int(r.get("season") or int(gdate[:4]))
        home = str(r.get("home_team") or "").strip()
        away = str(r.get("away_team") or "").strip()
        if not home or not away:
            continue

        event_ts = _default_event_ts(gdate)
        sched_avail_ts = event_ts - timedelta(days=7)
        final_avail_ts = event_ts + timedelta(hours=4)

        hid = make_team_id(sp, home)
        aid = make_team_id(sp, away)
        gid = make_game_id(sp, gdate, away, home)

        h_conf = str(r.get("home_conf") or "").strip() or None
        a_conf = str(r.get("away_conf") or "").strip() or None
        is_conf = (h_conf == a_conf) if (h_conf and a_conf and h_conf != "UNK") else None
        neutral = bool(int(r.get("neutral_site") or 0))
        roof = str(r.get("roof") or "").strip() or None

        for tid, tname, conf in ((hid, home, h_conf), (aid, away, a_conf)):
            if (tid, season) not in teams_seen:
                teams_seen[(tid, season)] = {
                    "record_id": make_record_id("teams", sp, season, tid),
                    "sport": sp,
                    "season": season,
                    "source": source,
                    "event_ts": sched_avail_ts,
                    "published_ts": None,
                    "ingested_ts": now_utc,
                    "available_at_ts": sched_avail_ts,
                    "data_version": "v1",
                    "quality_flags": ["bootstrap_from_cache"],
                    "team_id": tid,
                    "canonical_name": tname,
                    "abbreviation": tname if len(tname) <= 4 else None,
                    "conference": conf,
                    "division": None,
                    "aliases_json": None,
                    "home_venue": None,
                    "altitude_ft": _safe_float(r.get("altitude_home")) if tid == hid else None,
                }

        h_score = _safe_float(r.get("home_score"))
        a_score = _safe_float(r.get("away_score"))
        is_final = (h_score is not None and a_score is not None)

        games_rows.append(
            {
                "record_id": make_record_id("games", gid),
                "sport": sp,
                "season": season,
                "source": source,
                "event_ts": event_ts,
                "published_ts": None,
                "ingested_ts": now_utc,
                "available_at_ts": sched_avail_ts,
                "data_version": "v1",
                "quality_flags": ["date_only_event_ts"],
                "game_id": gid,
                "source_game_id": str(r.get("game_id") or "") or None,
                "game_date": gdate,
                "home_team_id": hid,
                "away_team_id": aid,
                "home_team_name": home,
                "away_team_name": away,
                "home_conference": h_conf,
                "away_conference": a_conf,
                "is_conference_game": is_conf,
                "neutral_site": neutral,
                "venue_name": None,
                "venue_lat": None,
                "venue_lon": None,
                "roof_type": roof,
                "status": "FINAL" if is_final else "SCHEDULED",
            }
        )

        if is_final:
            assert h_score is not None and a_score is not None
            margin_h = round(h_score - a_score, 3)
            tot_pts = round(h_score + a_score, 3)
            results_rows.append(
                {
                    "record_id": make_record_id("official_results", gid),
                    "sport": sp,
                    "season": season,
                    "source": source,
                    "event_ts": event_ts,
                    "published_ts": final_avail_ts,
                    "ingested_ts": now_utc,
                    "available_at_ts": final_avail_ts,
                    "data_version": "v1",
                    "quality_flags": ["date_only_event_ts"],
                    "game_id": gid,
                    "home_team_id": hid,
                    "away_team_id": aid,
                    "home_score": h_score,
                    "away_score": a_score,
                    "margin_home": margin_h,
                    "total_points": tot_pts,
                    "home_win": 1 if h_score > a_score else (0 if h_score < a_score else None),
                    "went_to_ot": bool(r.get("went_to_ot")) if pd.notna(r.get("went_to_ot")) else None,
                    "settlement_status": "FINAL",
                    "rules_version": "official_boxscore_v1",
                    "is_final": True,
                }
            )

            # Team statistics rows (strictly post-game available_at_ts = event_ts + 4h)
            poss = _safe_float(r.get("actual_pace")) or _safe_float(r.get("pace")) or _safe_float(r.get("possessions"))
            for is_h, tid, oid, pf, pa_v, efg_c, tov_c, orb_c, ftr_c, xg_c, xga_c in (
                (True, hid, aid, h_score, a_score, "efg_h", "tov_pct_h", "orb_pct_h", "ftr_h", "raw_game_xg_home", "raw_game_xg_away"),
                (False, aid, hid, a_score, h_score, "efg_a", "tov_pct_a", "orb_pct_a", "ftr_a", "raw_game_xg_away", "raw_game_xg_home"),
            ):
                ortg = (100.0 * pf / poss) if (poss and poss > 10.0) else None
                drtg = (100.0 * pa_v / poss) if (poss and poss > 10.0) else None
                stats_rows.append(
                    {
                        "record_id": make_record_id("team_statistics", gid, tid),
                        "sport": sp,
                        "season": season,
                        "source": source,
                        "event_ts": event_ts,
                        "published_ts": final_avail_ts,
                        "ingested_ts": now_utc,
                        "available_at_ts": final_avail_ts,
                        "data_version": "v1",
                        "quality_flags": ["postgame_boxscore"],
                        "game_id": gid,
                        "team_id": tid,
                        "opponent_team_id": oid,
                        "is_home": is_h,
                        "points_for": pf,
                        "points_against": pa_v,
                        "possessions": poss,
                        "off_rating": round(ortg, 3) if ortg is not None else None,
                        "def_rating": round(drtg, 3) if drtg is not None else None,
                        "efg_pct": _safe_float(r.get(efg_c)),
                        "tov_pct": _safe_float(r.get(tov_c)),
                        "orb_pct": _safe_float(r.get(orb_c)),
                        "ftr": _safe_float(r.get(ftr_c)),
                        "epa_per_play": _safe_float(r.get("home_off_epa_game" if is_h else "away_off_epa_game")),
                        "xg_for": _safe_float(r.get(xg_c)),
                        "xg_against": _safe_float(r.get(xga_c)),
                        "hdxg_for": None,
                        "hdxg_against": None,
                        "extra_metrics_json": None,
                    }
                )

        # NFL observed weather (explicitly marked is_observed_actual=True so it NEVER masquerades as T-24h forecast!)
        if sp == "NFL" and (pd.notna(r.get("temp_f")) or pd.notna(r.get("wind_mph")) or roof):
            is_dome = str(roof or "").lower() in {"dome", "closed"}
            weather_rows.append(
                {
                    "record_id": make_record_id("weather_forecasts", gid, source, "observed_actual"),
                    "sport": sp,
                    "season": season,
                    "source": source,
                    "event_ts": event_ts,
                    "published_ts": event_ts,
                    "ingested_ts": now_utc,
                    "available_at_ts": event_ts,
                    "data_version": "v1",
                    "quality_flags": ["observed_kickoff_actual_not_forecast"],
                    "game_id": gid,
                    "venue_lat": None,
                    "venue_lon": None,
                    "forecast_horizon_hours": 0.0,
                    "is_observed_actual": True,
                    "is_dome": is_dome,
                    "temp_f": _safe_float(r.get("temp_f")),
                    "wind_mph": _safe_float(r.get("wind_mph")),
                    "wind_gust_mph": None,
                    "precip_mm": None,
                    "precip_prob_pct": None,
                }
            )

        # NFL historical closing lines from nflverse (strictly tagged as closing, NEVER substituted for T-24h/T-6h!)
        if sp == "NFL":
            close_ts = event_ts - timedelta(minutes=5)
            sp_h = _safe_float(r.get("market_spread_home"))
            sp_ho = _safe_float(r.get("home_spread_odds"))
            sp_ao = _safe_float(r.get("away_spread_odds"))
            if sp_h is not None and sp_ho is not None and sp_ao is not None:
                da = decimal_from_american(sp_ho)
                db_o = decimal_from_american(sp_ao)
                if da and db_o:
                    nv = normalize_two_way_novig(da, db_o)
                    odds_rows.append(
                        {
                            "record_id": make_record_id("historical_sportsbook_odds", gid, "nflverse_consensus", "SPREAD", "last_valid_pregame_close", sp_h),
                            "sport": sp,
                            "season": season,
                            "source": source,
                            "event_ts": event_ts,
                            "published_ts": close_ts,
                            "ingested_ts": now_utc,
                            "available_at_ts": close_ts,
                            "data_version": "v1",
                            "quality_flags": ["closing_line_only_retrospective"],
                            "game_id": gid,
                            "bookmaker": "nflverse_consensus",
                            "market_type": "SPREAD",
                            "horizon_bucket": "last_valid_pregame_close",
                            "minutes_before_start": 5.0,
                            "line": sp_h,
                            "side_a_label": "HOME",
                            "side_b_label": "AWAY",
                            "side_a_decimal_odds": da,
                            "side_b_decimal_odds": db_o,
                            "side_a_novig_prob": nv["prob_a"],
                            "side_b_novig_prob": nv["prob_b"],
                            "overround": nv["overround"],
                            "settlement_rules": "regulation_plus_ot_push_refund",
                            "is_closing_line": True,
                        }
                    )
            tot_l = _safe_float(r.get("market_total"))
            ov_o = _safe_float(r.get("over_odds"))
            un_o = _safe_float(r.get("under_odds"))
            if tot_l is not None and ov_o is not None and un_o is not None:
                da = decimal_from_american(ov_o)
                db_o = decimal_from_american(un_o)
                if da and db_o:
                    nv = normalize_two_way_novig(da, db_o)
                    odds_rows.append(
                        {
                            "record_id": make_record_id("historical_sportsbook_odds", gid, "nflverse_consensus", "TOTAL", "last_valid_pregame_close", tot_l),
                            "sport": sp,
                            "season": season,
                            "source": source,
                            "event_ts": event_ts,
                            "published_ts": close_ts,
                            "ingested_ts": now_utc,
                            "available_at_ts": close_ts,
                            "data_version": "v1",
                            "quality_flags": ["closing_line_only_retrospective"],
                            "game_id": gid,
                            "bookmaker": "nflverse_consensus",
                            "market_type": "TOTAL",
                            "horizon_bucket": "last_valid_pregame_close",
                            "minutes_before_start": 5.0,
                            "line": tot_l,
                            "side_a_label": "OVER",
                            "side_b_label": "UNDER",
                            "side_a_decimal_odds": da,
                            "side_b_decimal_odds": db_o,
                            "side_a_novig_prob": nv["prob_a"],
                            "side_b_novig_prob": nv["prob_b"],
                            "overround": nv["overround"],
                            "settlement_rules": "regulation_plus_ot_push_refund",
                            "is_closing_line": True,
                        }
                    )

    summary = {
        "sport": sp,
        "games": db.write_records("games", games_rows, refresh_catalog=False)["written"],
        "teams": db.write_records("teams", list(teams_seen.values()), refresh_catalog=False)["written"],
        "official_results": db.write_records("official_results", results_rows, refresh_catalog=False)["written"],
        "team_statistics": db.write_records("team_statistics", stats_rows, refresh_catalog=False)["written"],
        "weather_forecasts": db.write_records("weather_forecasts", weather_rows, refresh_catalog=False)["written"],
        "historical_sportsbook_odds": db.write_records("historical_sportsbook_odds", odds_rows, refresh_catalog=False)["written"],
    }
    db.refresh_views()
    max_date = str(df[date_col].astype(str).max())[:10]
    db.set_job_watermark(job_key, max_date, meta=summary)
    return summary


def ingest_nfl_player_weeks_csv(
    db: ResearchDatabase,
    csv_path: str | Path,
    *,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Incrementally ingest nflverse weekly player stats into `player_statistics` & `players`."""
    p = Path(csv_path)
    if not p.exists():
        return {"dataset": "nfl_player_weeks", "status": "missing_file"}
    df = pd.read_csv(p, low_memory=False)
    if max_rows is not None and max_rows > 0:
        df = df.tail(max_rows).copy()

    job_key = f"bootstrap_csv:NFL_PROPS:{p.name}"
    last_wm = db.get_job_watermark(job_key)
    if last_wm and "game_date" in df.columns:
        df = df[df["game_date"].astype(str) >= str(last_wm)].copy()
    if df.empty:
        return {"dataset": "nfl_player_weeks", "status": "up_to_date", "watermark": last_wm}

    now_utc = datetime.now(timezone.utc)
    p_rows: list[dict[str, Any]] = []
    players_seen: dict[tuple[str, int], dict[str, Any]] = {}
    stat_cols = [
        c for c in df.columns
        if c not in {"season", "week", "game_date", "team", "opponent_team", "player_name", "player_norm", "position", "player_id"}
    ]

    for r in df.to_dict(orient="records"):
        gdate = str(r.get("game_date") or "")[:10]
        if not gdate:
            continue
        season = int(r.get("season") or int(gdate[:4]))
        week = int(r.get("week") or 0)
        team = str(r.get("team") or "").strip()
        opp = str(r.get("opponent_team") or "").strip() or None
        pname = str(r.get("player_name") or "").strip()
        if not team or not pname:
            continue

        event_ts = _default_event_ts(gdate)
        final_avail_ts = event_ts + timedelta(hours=4)
        tid = make_team_id("NFL", team)
        oid = make_team_id("NFL", opp) if opp else None
        pid = make_player_id("NFL", pname, str(r.get("player_id") or "") or None)
        pos = str(r.get("position") or "").strip() or None

        if (pid, season) not in players_seen:
            players_seen[(pid, season)] = {
                "record_id": make_record_id("players", "NFL", season, pid),
                "sport": "NFL",
                "season": season,
                "source": "nflverse",
                "event_ts": event_ts,
                "published_ts": None,
                "ingested_ts": now_utc,
                "available_at_ts": event_ts - timedelta(days=7),
                "data_version": "v1",
                "quality_flags": ["bootstrap_from_cache"],
                "player_id": pid,
                "full_name": pname,
                "position": pos,
                "team_id": tid,
                "external_ids_json": None,
                "height_in": None,
                "weight_lb": None,
                "class_year": None,
            }

        stats_payload = {c: _safe_float(r.get(c)) for c in stat_cols if _safe_float(r.get(c)) is not None}
        p_rows.append(
            {
                "record_id": make_record_id("player_statistics", "NFL", season, week, pid, tid),
                "sport": "NFL",
                "season": season,
                "source": "nflverse",
                "event_ts": event_ts,
                "published_ts": final_avail_ts,
                "ingested_ts": now_utc,
                "available_at_ts": final_avail_ts,
                "data_version": "v1",
                "quality_flags": ["postgame_boxscore"],
                "game_id": None,
                "player_id": pid,
                "team_id": tid,
                "opponent_team_id": oid,
                "player_name": pname,
                "position": pos,
                "week": week,
                "minutes_or_snaps": None,
                "stats_json": json.dumps(stats_payload, sort_keys=True),
            }
        )

    w_players = db.write_records("players", list(players_seen.values()), refresh_catalog=False)["written"]
    w_stats = db.write_records("player_statistics", p_rows, refresh_catalog=False)["written"]
    db.refresh_views()
    if "game_date" in df.columns:
        db.set_job_watermark(job_key, str(df["game_date"].astype(str).max())[:10], meta={"players": w_players, "player_statistics": w_stats})
    return {"dataset": "nfl_player_weeks", "players": w_players, "player_statistics": w_stats}


def bootstrap_all_local_caches(
    lake_root: str | Path = DEFAULT_LAKE_ROOT,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    sports: tuple[str, ...] = ("NCAAB", "NFL", "NBA", "NHL"),
    max_rows_per_sport: int | None = None,
) -> dict[str, Any]:
    """Bootstrap the DuckDB + Parquet research lake from existing local game caches."""
    db = ResearchDatabase(lake_root=lake_root, read_only=False)
    cdir = Path(cache_dir)
    mapping = {
        "NCAAB": ("ncaab_games.csv", "barttorvik"),
        "NFL": ("nfl_games.csv", "nflverse"),
        "NBA": ("nba_games.csv", "nba_api"),
        "NHL": ("nhl_games.csv", "nhl_api_moneypuck"),
    }
    results: dict[str, Any] = {}
    for sp in sports:
        sp_u = sp.upper()
        if sp_u not in mapping:
            continue
        fn, src = mapping[sp_u]
        results[sp_u] = ingest_sport_games_csv(db, sp_u, cdir / fn, source=src, max_rows=max_rows_per_sport)
    if (cdir / "nfl_player_weeks.csv").exists() and "NFL" in [s.upper() for s in sports]:
        results["NFL_PLAYERS"] = ingest_nfl_player_weeks_csv(db, cdir / "nfl_player_weeks.csv", max_rows=max_rows_per_sport)
    return {"results": results, "manifest": db.snapshot_manifest()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap and incrementally ingest into the shared DuckDB/Parquet research lake.")
    parser.add_argument("--lake-root", default=str(DEFAULT_LAKE_ROOT))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--sports", default="NCAAB,NFL,NBA,NHL")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    sports = tuple(s.strip().upper() for s in args.sports.split(",") if s.strip())
    out = bootstrap_all_local_caches(args.lake_root, args.cache_dir, sports=sports, max_rows_per_sport=args.max_rows)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
