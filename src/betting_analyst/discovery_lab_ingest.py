"""Verified Unscrambled SportsDataIO Discovery Lab 5-Sport Ingestion & Parquet Normalization.

Consumes strictly authorized personal-use Discovery Lab keys from
`/etc/polymarket-quant-sportsdataio-discovery.env` (`0600 root:root`) via
`/api/{sport}/{fantasy,odds}/json/...`.

Strict governance & isolation guarantees:
1. NEVER falls back to the scrambled trial `SPORTSDATAIO_API_KEY`.
2. Calls `assert_not_scrambled_trial_data()` on EVERY API response — refuses to save
   or normalize any payload showing scrambling markers.
3. Explicitly classifies every normalized Parquet output by true data class:
   - `projections/` -> `VENDOR_DERIVED` (allowed in ENHANCED family ONLY; blocked from FUNDAMENTAL)
   - `odds/`        -> `MARKET_PRICE`   (allowed in MARKET_INFORMED / evaluation ONLY; blocked from FUNDAMENTAL)
   - `reference/`   -> `SCHEDULE_VENUE` (stadiums, games, teams)
4. Converts all SportsDataIO naive US Eastern timestamps (`DateTime`, `Created`, `Updated`)
   into explicit UTC ISO-8601 (`*_utc`) companions.
5. Resumable raw JSON archival + Zstd Parquet output + SHA-256 `manifest.json` under
   `/opt/quant-lab-v2/data/sportsdataio_discovery/` (`0750 root:quant-lab`, read-only for
   Claude Code, Codex, and Antigravity; NEVER committed to public GitHub).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import polars as pl

from betting_analyst.sportsdataio_isolated import (
    DEFAULT_DISCOVERY_DIR,
    DEFAULT_DISCOVERY_ENV_PATH,
    PROVENANCE_DISCOVERY_LAB,
    assert_not_scrambled_trial_data,
    eastern_to_utc_iso,
    load_discovery_lab_key,
)

USER_AGENT = "QuantLabV2-DiscoveryLabIngest/1.0 (personal-research)"


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_QUOTA_EXHAUSTED_SPORTS: set[str] = set()


def _dlab_fetch_cached(
    sport: str,
    url: str,
    cache_path: pathlib.Path,
    *,
    env_path: pathlib.Path = DEFAULT_DISCOVERY_ENV_PATH,
    delay_sec: float = 0.08,
) -> Tuple[Optional[Any], str]:
    """Resumable, scrambling-checked Discovery Lab JSON fetch (never prints keys)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 2:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            assert_not_scrambled_trial_data(data, provenance=PROVENANCE_DISCOVERY_LAB, purpose="training")
            return data, "cached"
        except (OSError, json.JSONDecodeError):
            pass

    sp_u = sport.upper()
    if sp_u in _QUOTA_EXHAUSTED_SPORTS:
        return None, "quota_deferred"

    key = load_discovery_lab_key(sport, env_path=env_path)
    if not key:
        raise RuntimeError(f"Missing Discovery Lab key for {sport}")

    if delay_sec > 0:
        time.sleep(delay_sec)

    req = urllib.request.Request(
        url,
        headers={
            "Ocp-Apim-Subscription-Key": key,
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                raw = r.read()
                data = json.loads(raw.decode("utf-8", errors="ignore"))
            assert_not_scrambled_trial_data(data, provenance=PROVENANCE_DISCOVERY_LAB, purpose="training")
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, cache_path)
            return data, "fetched"
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(3.0 * (attempt + 1))
                continue
            if e.code == 403:
                _QUOTA_EXHAUSTED_SPORTS.add(sp_u)
                return None, "http_403_quota"
            if e.code in (401, 404):
                return None, f"http_{e.code}"
            time.sleep(1.0 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None, "failed"


def _flatten_rows(rows: Sequence[Dict[str, Any]], *, extra: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    ts_keys = {"DateTime", "Created", "Updated", "LastSeen", "Day"}
    out: List[Dict[str, Any]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        r: Dict[str, Any] = {}
        if extra:
            r.update(extra)
        for k, v in item.items():
            if isinstance(v, (dict, list)):
                r[k] = json.dumps(v, sort_keys=True)
            else:
                r[k] = v
                if k in ts_keys and isinstance(v, str):
                    u = eastern_to_utc_iso(v)
                    if u:
                        r[f"{k}_utc"] = u
        out.append(r)
    return out


def _flatten_game_odds(games: Sequence[Dict[str, Any]], *, sport: str, season: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("GameId") or g.get("GameID") or g.get("ScoreId") or g.get("ScoreID")
        dt_raw = g.get("DateTime") or g.get("Day")
        dt_utc = eastern_to_utc_iso(dt_raw) if isinstance(dt_raw, str) else None
        base = {
            "sport": sport.upper(),
            "season": int(season),
            "game_id": gid,
            "date_time_et": dt_raw,
            "date_time_utc": dt_utc,
            "status": g.get("Status"),
            "home_team": g.get("HomeTeamName") or g.get("HomeTeam"),
            "away_team": g.get("AwayTeamName") or g.get("AwayTeam"),
            "home_score": g.get("HomeTeamScore") if g.get("HomeTeamScore") is not None else g.get("HomeScore"),
            "away_score": g.get("AwayTeamScore") if g.get("AwayTeamScore") is not None else g.get("AwayScore"),
        }
        pregame = g.get("PregameOdds") or []
        if not pregame:
            continue
        for o in pregame:
            if not isinstance(o, dict):
                continue
            cr = o.get("Created")
            up = o.get("Updated")
            row = dict(base)
            row.update(
                {
                    "game_odd_id": o.get("GameOddId"),
                    "sportsbook": o.get("Sportsbook"),
                    "sportsbook_id": o.get("SportsbookId"),
                    "odd_type": o.get("OddType"),
                    "created_et": cr,
                    "created_utc": eastern_to_utc_iso(cr) if isinstance(cr, str) else None,
                    "updated_et": up,
                    "updated_utc": eastern_to_utc_iso(up) if isinstance(up, str) else None,
                    "home_moneyline": o.get("HomeMoneyLine"),
                    "away_moneyline": o.get("AwayMoneyLine"),
                    "home_point_spread": o.get("HomePointSpread"),
                    "away_point_spread": o.get("AwayPointSpread"),
                    "home_point_spread_payout": o.get("HomePointSpreadPayout"),
                    "away_point_spread_payout": o.get("AwayPointSpreadPayout"),
                    "over_under": o.get("OverUnder"),
                    "over_payout": o.get("OverPayout"),
                    "under_payout": o.get("UnderPayout"),
                }
            )
            out.append(row)
    return out


def _write_parquet(rows: List[Dict[str, Any]], dest: pathlib.Path, *, sport: str, season: Any, dataset: str, category: str, data_class: str) -> Optional[Dict[str, Any]]:
    if not rows:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows, infer_schema_length=None)
    tmp = dest.with_suffix(".staging.parquet")
    df.write_parquet(tmp, compression="zstd")
    n = int(pl.scan_parquet(tmp).select(pl.len()).collect().item())
    os.replace(tmp, dest)
    return {
        "sport": sport.upper(),
        "season": season,
        "dataset": dataset,
        "category": category,
        "data_class": data_class,
        "provenance": PROVENANCE_DISCOVERY_LAB,
        "unscrambled_verified": True,
        "path": str(dest),
        "rows": n,
        "cols": len(df.columns),
        "bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "ingested_utc": now_utc_iso(),
    }


def _extract_game_dates(games: Sequence[Dict[str, Any]]) -> List[str]:
    dates = set()
    for g in games:
        if not isinstance(g, dict):
            continue
        day = str(g.get("Day") or g.get("DateTime") or "")[:10]
        if len(day) == 10 and day[4] == "-":
            dates.add(day)
    return sorted(dates)


def _iso_to_sdio_date(iso_date: str) -> str:
    dt = datetime.strptime(iso_date, "%Y-%m-%d")
    return dt.strftime("%Y-%b-%d").upper()


def run_discovery_lab_ingestion(
    *,
    root: pathlib.Path = DEFAULT_DISCOVERY_DIR,
    env_path: pathlib.Path = DEFAULT_DISCOVERY_ENV_PATH,
    include_nfl_line_movement: bool = True,
) -> Dict[str, Any]:
    """Ingest all verified unscrambled last-completed-season Discovery Lab datasets across all 5 sports."""
    raw_dir = root / "raw_json"
    pq_dir = root / "parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pq_dir.mkdir(parents=True, exist_ok=True)

    entries: List[Dict[str, Any]] = []
    call_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"fetched": 0, "cached": 0, "errors": 0})

    def _track(sp: str, status: str) -> None:
        if status == "fetched":
            call_stats[sp]["fetched"] += 1
        elif status == "cached":
            call_stats[sp]["cached"] += 1
        else:
            call_stats[sp]["errors"] += 1

    # ===================== 1. NFL (2025 Completed Season) =====================
    print("=== [NFL 2025] Ingesting Discovery Lab (Projections + Odds + Line Movement + Reference) ===", flush=True)
    nfl_scores, st = _dlab_fetch_cached("NFL", "https://api.sportsdata.io/api/nfl/odds/json/Scores/2025", raw_dir / "nfl/2025/scores.json", env_path=env_path)
    _track("NFL", st)
    if isinstance(nfl_scores, list):
        e = _write_parquet(_flatten_rows(nfl_scores), pq_dir / "reference/sport=NFL/season=2025/scores.parquet", sport="NFL", season=2025, dataset="scores", category="reference", data_class="SCHEDULE_VENUE")
        if e: entries.append(e)

    nfl_stad, st = _dlab_fetch_cached("NFL", "https://api.sportsdata.io/api/nfl/odds/json/Stadiums", raw_dir / "nfl/2025/stadiums.json", env_path=env_path)
    _track("NFL", st)
    if isinstance(nfl_stad, list):
        e = _write_parquet(_flatten_rows(nfl_stad), pq_dir / "reference/sport=NFL/season=2025/stadiums.parquet", sport="NFL", season=2025, dataset="stadiums", category="reference", data_class="SCHEDULE_VENUE")
        if e: entries.append(e)

    nfl_proj_rows: List[Dict[str, Any]] = []
    nfl_odds_rows: List[Dict[str, Any]] = []
    nfl_score_ids: List[int] = []
    nfl_weeks = [("2025REG", w) for w in range(1, 19)] + [("2025POST", w) for w in range(1, 5)]
    for season_tag, wk in nfl_weeks:
        pd_data, st = _dlab_fetch_cached("NFL", f"https://api.sportsdata.io/api/nfl/fantasy/json/PlayerGameProjectionStatsByWeek/{season_tag}/{wk}", raw_dir / f"nfl/2025/projections/{season_tag}_w{wk}.json", env_path=env_path)
        _track("NFL", st)
        if isinstance(pd_data, list):
            nfl_proj_rows.extend(_flatten_rows(pd_data, extra={"season_tag": season_tag, "week_query": wk}))

        od_data, st = _dlab_fetch_cached("NFL", f"https://api.sportsdata.io/api/nfl/odds/json/GameOddsByWeek/{season_tag}/{wk}", raw_dir / f"nfl/2025/odds/{season_tag}_w{wk}.json", env_path=env_path)
        _track("NFL", st)
        if isinstance(od_data, list):
            nfl_odds_rows.extend(_flatten_game_odds(od_data, sport="NFL", season=2025))
            for g in od_data:
                sid = g.get("ScoreId") or g.get("ScoreID")
                if sid and g.get("PregameOdds"):
                    nfl_score_ids.append(int(sid))

    e = _write_parquet(nfl_proj_rows, pq_dir / "projections/sport=NFL/season=2025/player_game_projections.parquet", sport="NFL", season=2025, dataset="player_game_projections", category="projections", data_class="VENDOR_DERIVED")
    if e: entries.append(e)
    e = _write_parquet(nfl_odds_rows, pq_dir / "odds/sport=NFL/season=2025/game_odds.parquet", sport="NFL", season=2025, dataset="game_odds", category="odds", data_class="MARKET_PRICE")
    if e: entries.append(e)

    if include_nfl_line_movement and nfl_score_ids:
        nfl_lm_rows: List[Dict[str, Any]] = []
        for sid in sorted(set(nfl_score_ids)):
            lm, st = _dlab_fetch_cached("NFL", f"https://api.sportsdata.io/api/nfl/odds/json/GameOddsLineMovement/{sid}", raw_dir / f"nfl/2025/line_movement/score_{sid}.json", env_path=env_path, delay_sec=0.06)
            _track("NFL", st)
            if isinstance(lm, list):
                nfl_lm_rows.extend(_flatten_game_odds(lm, sport="NFL", season=2025))
        e = _write_parquet(nfl_lm_rows, pq_dir / "odds/sport=NFL/season=2025/game_odds_line_movement.parquet", sport="NFL", season=2025, dataset="game_odds_line_movement", category="odds", data_class="MARKET_PRICE")
        if e: entries.append(e)
    print(f"  NFL done: {dict(call_stats['NFL'])}", flush=True)

    # ===================== 2. NBA (2025-26 = API Season 2026) =====================
    print("=== [NBA 2026 (2025-26)] Ingesting Expected Player Minutes + Odds + Reference ===", flush=True)
    nba_games, st = _dlab_fetch_cached("NBA", "https://api.sportsdata.io/api/nba/odds/json/Games/2026", raw_dir / "nba/2026/games.json", env_path=env_path)
    _track("NBA", st)
    if isinstance(nba_games, list):
        e = _write_parquet(_flatten_rows(nba_games), pq_dir / "reference/sport=NBA/season=2026/games.parquet", sport="NBA", season=2026, dataset="games", category="reference", data_class="SCHEDULE_VENUE")
        if e: entries.append(e)
    nba_dates = _extract_game_dates(nba_games or [])
    nba_proj_rows: List[Dict[str, Any]] = []
    nba_odds_rows: List[Dict[str, Any]] = []
    for d_iso in nba_dates:
        sd = _iso_to_sdio_date(d_iso)
        pr, st = _dlab_fetch_cached("NBA", f"https://api.sportsdata.io/api/nba/fantasy/json/PlayerGameProjectionStatsByDate/{sd}", raw_dir / f"nba/2026/projections/{d_iso}.json", env_path=env_path, delay_sec=0.05)
        _track("NBA", st)
        if isinstance(pr, list):
            nba_proj_rows.extend(_flatten_rows(pr, extra={"query_date": d_iso}))
        od, st = _dlab_fetch_cached("NBA", f"https://api.sportsdata.io/api/nba/odds/json/GameOddsByDate/{sd}", raw_dir / f"nba/2026/odds/{d_iso}.json", env_path=env_path, delay_sec=0.05)
        _track("NBA", st)
        if isinstance(od, list):
            nba_odds_rows.extend(_flatten_game_odds(od, sport="NBA", season=2026))
    e = _write_parquet(nba_proj_rows, pq_dir / "projections/sport=NBA/season=2026/player_game_projections.parquet", sport="NBA", season=2026, dataset="player_game_projections", category="projections", data_class="VENDOR_DERIVED")
    if e: entries.append(e)
    e = _write_parquet(nba_odds_rows, pq_dir / "odds/sport=NBA/season=2026/game_odds.parquet", sport="NBA", season=2026, dataset="game_odds", category="odds", data_class="MARKET_PRICE")
    if e: entries.append(e)
    print(f"  NBA done ({len(nba_dates)} game dates): {dict(call_stats['NBA'])}", flush=True)

    # ===================== 3. NHL (2025-26 = API Season 2026) =====================
    print("=== [NHL 2026 (2025-26)] Ingesting Projected Goalies & Skaters + Odds + Reference ===", flush=True)
    nhl_games, st = _dlab_fetch_cached("NHL", "https://api.sportsdata.io/api/nhl/odds/json/Games/2026", raw_dir / "nhl/2026/games.json", env_path=env_path)
    _track("NHL", st)
    if isinstance(nhl_games, list):
        e = _write_parquet(_flatten_rows(nhl_games), pq_dir / "reference/sport=NHL/season=2026/games.parquet", sport="NHL", season=2026, dataset="games", category="reference", data_class="SCHEDULE_VENUE")
        if e: entries.append(e)
    nhl_dates = _extract_game_dates(nhl_games or [])
    nhl_proj_rows: List[Dict[str, Any]] = []
    nhl_odds_rows: List[Dict[str, Any]] = []
    for d_iso in nhl_dates:
        sd = _iso_to_sdio_date(d_iso)
        pr, st = _dlab_fetch_cached("NHL", f"https://api.sportsdata.io/api/nhl/fantasy/json/PlayerGameProjectionStatsByDate/{sd}", raw_dir / f"nhl/2026/projections/{d_iso}.json", env_path=env_path, delay_sec=0.05)
        _track("NHL", st)
        if isinstance(pr, list):
            nhl_proj_rows.extend(_flatten_rows(pr, extra={"query_date": d_iso}))
        od, st = _dlab_fetch_cached("NHL", f"https://api.sportsdata.io/api/nhl/odds/json/GameOddsByDate/{sd}", raw_dir / f"nhl/2026/odds/{d_iso}.json", env_path=env_path, delay_sec=0.05)
        _track("NHL", st)
        if isinstance(od, list):
            nhl_odds_rows.extend(_flatten_game_odds(od, sport="NHL", season=2026))
    e = _write_parquet(nhl_proj_rows, pq_dir / "projections/sport=NHL/season=2026/player_game_projections.parquet", sport="NHL", season=2026, dataset="player_game_projections", category="projections", data_class="VENDOR_DERIVED")
    if e: entries.append(e)
    e = _write_parquet(nhl_odds_rows, pq_dir / "odds/sport=NHL/season=2026/game_odds.parquet", sport="NHL", season=2026, dataset="game_odds", category="odds", data_class="MARKET_PRICE")
    if e: entries.append(e)
    print(f"  NHL done ({len(nhl_dates)} game dates): {dict(call_stats['NHL'])}", flush=True)

    # ===================== 4. CBB (2025-26 = API Season 2026) =====================
    print("=== [CBB 2026 (2025-26)] Ingesting Consensus Odds + Games + Season Stats + Stadiums ===", flush=True)
    cbb_games, st = _dlab_fetch_cached("CBB", "https://api.sportsdata.io/api/cbb/odds/json/Games/2026", raw_dir / "cbb/2026/games.json", env_path=env_path)
    _track("CBB", st)
    if isinstance(cbb_games, list):
        e = _write_parquet(_flatten_rows(cbb_games), pq_dir / "reference/sport=NCAAB/season=2026/games.parquet", sport="NCAAB", season=2026, dataset="games", category="reference", data_class="SCHEDULE_VENUE")
        if e: entries.append(e)
    for ds_name, ep, cat, dcls in [
        ("stadiums", "odds/json/Stadiums", "reference", "SCHEDULE_VENUE"),
        ("team_season_stats", "odds/json/TeamSeasonStats/2026", "reference", "RAW_BOX_STATS"),
        ("player_season_stats", "fantasy/json/PlayerSeasonStats/2026", "reference", "RAW_BOX_STATS"),
    ]:
        rows_b, st = _dlab_fetch_cached("CBB", f"https://api.sportsdata.io/api/cbb/{ep}", raw_dir / f"cbb/2026/{ds_name}.json", env_path=env_path)
        _track("CBB", st)
        if isinstance(rows_b, list):
            e = _write_parquet(_flatten_rows(rows_b), pq_dir / f"{cat}/sport=NCAAB/season=2026/{ds_name}.parquet", sport="NCAAB", season=2026, dataset=ds_name, category=cat, data_class=dcls)
            if e: entries.append(e)
    cbb_dates = _extract_game_dates(cbb_games or [])
    cbb_odds_rows: List[Dict[str, Any]] = []
    for d_iso in cbb_dates:
        sd = _iso_to_sdio_date(d_iso)
        od, st = _dlab_fetch_cached("CBB", f"https://api.sportsdata.io/api/cbb/odds/json/GameOddsByDate/{sd}", raw_dir / f"cbb/2026/odds/{d_iso}.json", env_path=env_path, delay_sec=0.05)
        _track("CBB", st)
        if isinstance(od, list):
            cbb_odds_rows.extend(_flatten_game_odds(od, sport="NCAAB", season=2026))
    e = _write_parquet(cbb_odds_rows, pq_dir / "odds/sport=NCAAB/season=2026/game_odds.parquet", sport="NCAAB", season=2026, dataset="game_odds", category="odds", data_class="MARKET_PRICE")
    if e: entries.append(e)
    print(f"  CBB done ({len(cbb_dates)} game dates): {dict(call_stats['CBB'])}", flush=True)

    # ===================== 5. CFB (2025 Completed Season) =====================
    print("=== [CFB 2025] Ingesting Consensus Odds + Games + Season Stats + Stadiums ===", flush=True)
    cfb_games, st = _dlab_fetch_cached("CFB", "https://api.sportsdata.io/api/cfb/odds/json/Games/2025", raw_dir / "cfb/2025/games.json", env_path=env_path)
    _track("CFB", st)
    if isinstance(cfb_games, list):
        e = _write_parquet(_flatten_rows(cfb_games), pq_dir / "reference/sport=NCAAF/season=2025/games.parquet", sport="NCAAF", season=2025, dataset="games", category="reference", data_class="SCHEDULE_VENUE")
        if e: entries.append(e)
    for ds_name, ep, cat, dcls in [
        ("stadiums", "odds/json/Stadiums", "reference", "SCHEDULE_VENUE"),
        ("team_season_stats", "odds/json/TeamSeasonStats/2025", "reference", "RAW_BOX_STATS"),
        ("player_season_stats", "fantasy/json/PlayerSeasonStats/2025", "reference", "RAW_BOX_STATS"),
    ]:
        rows_b, st = _dlab_fetch_cached("CFB", f"https://api.sportsdata.io/api/cfb/{ep}", raw_dir / f"cfb/2025/{ds_name}.json", env_path=env_path)
        _track("CFB", st)
        if isinstance(rows_b, list):
            e = _write_parquet(_flatten_rows(rows_b), pq_dir / f"{cat}/sport=NCAAF/season=2025/{ds_name}.parquet", sport="NCAAF", season=2025, dataset=ds_name, category=cat, data_class=dcls)
            if e: entries.append(e)
    cfb_odds_rows: List[Dict[str, Any]] = []
    for season_tag, wk in [("2025REG", w) for w in range(1, 17)] + [("2025POST", 1)]:
        od, st = _dlab_fetch_cached("CFB", f"https://api.sportsdata.io/api/cfb/odds/json/GameOddsByWeek/{season_tag}/{wk}", raw_dir / f"cfb/2025/odds/{season_tag}_w{wk}.json", env_path=env_path, delay_sec=0.05)
        _track("CFB", st)
        if isinstance(od, list):
            cfb_odds_rows.extend(_flatten_game_odds(od, sport="NCAAF", season=2025))
    e = _write_parquet(cfb_odds_rows, pq_dir / "odds/sport=NCAAF/season=2025/game_odds.parquet", sport="NCAAF", season=2025, dataset="game_odds", category="odds", data_class="MARKET_PRICE")
    if e: entries.append(e)
    print(f"  CFB done: {dict(call_stats['CFB'])}", flush=True)

    manifest = {
        "schema_version": "1.0",
        "provenance": PROVENANCE_DISCOVERY_LAB,
        "license_scope": "Personal non-commercial research use only; NO redistribution or public repo commits.",
        "published_utc": now_utc_iso(),
        "dataset_count": len(entries),
        "total_rows": sum(int(x["rows"]) for x in entries),
        "total_mb": round(sum(int(x["bytes"]) for x in entries) / (1024 * 1024), 2),
        "call_stats": {k: dict(v) for k, v in call_stats.items()},
        "datasets": entries,
    }
    mf_path = root / "manifest.json"
    tmp = mf_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, mf_path)
    return manifest


if __name__ == "__main__":
    mf = run_discovery_lab_ingestion()
    print("\n=== DISCOVERY LAB INGESTION MANIFEST COMMITTED ===", flush=True)
    print(json.dumps({
        "published_utc": mf["published_utc"],
        "dataset_count": mf["dataset_count"],
        "total_rows": mf["total_rows"],
        "total_mb": mf["total_mb"],
        "call_stats": mf["call_stats"],
        "datasets": [{k: d[k] for k in ("sport", "season", "dataset", "data_class", "rows", "bytes", "sha256")} for d in mf["datasets"]],
    }, indent=2), flush=True)
