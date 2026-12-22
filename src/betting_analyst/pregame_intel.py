"""Automatic Keyless Pre-Game Intelligence (Weather, Injuries, Starting Goalies).

Fetches free, public, disk-cached pre-game context with ZERO API keys:
  1. NFL Kickoff Weather (Open-Meteo hourly forecast at all 32 NFL stadium coordinates).
  2. NBA Live Injuries + Player Impact (ESPN NBA injuries + SportsDataverse player boxscores,
     with recency freshness decay to avoid double-counting long-term absences).
  3. NHL Starting Goalie GSAx + Injury Detection (official NHL goalie stats API + ESPN NHL
     injuries + B2B backup goalie projection).
  4. NFL Live QB & Key Skill-Player Injuries (ESPN NFL injuries cross-referenced against
     recent NFL player weekly usage to prevent double-counting long-term IR players).

Strictly read-only. Degrades gracefully to empty adjustments on any network error so scans
never block or fail.
"""

from __future__ import annotations

import html
import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from betting_analyst.ev_scanner import normalize_team_code
from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR

HTTP_HEADERS = {"User-Agent": "betting-analyst-quant/1.0 (read-only)"}

# (latitude, longitude, is_dome_or_retractable_closed)
NFL_STADIUMS: dict[str, tuple[float, float, bool]] = {
    "ARI": (33.5276, -112.2626, True),
    "ATL": (33.7554, -84.4008, True),
    "BAL": (39.2780, -76.6227, False),
    "BUF": (42.7738, -78.7870, False),
    "CAR": (35.2258, -80.8528, False),
    "CHI": (41.8623, -87.6167, False),
    "CIN": (39.0954, -84.5160, False),
    "CLE": (41.5061, -81.6995, False),
    "DAL": (32.7473, -97.0945, True),
    "DEN": (39.7439, -105.0201, False),
    "DET": (42.3400, -83.0456, True),
    "GB": (44.5013, -88.0622, False),
    "HOU": (29.6847, -95.4107, True),
    "IND": (39.7601, -86.1639, True),
    "JAX": (30.3239, -81.6373, False),
    "KC": (39.0489, -94.4839, False),
    "LA": (33.9535, -118.3390, True),
    "LAC": (33.9535, -118.3390, True),
    "LV": (36.0909, -115.1833, True),
    "MIA": (25.9580, -80.2389, False),
    "MIN": (44.9736, -93.2575, True),
    "NE": (42.0909, -71.2643, False),
    "NO": (29.9511, -90.0812, True),
    "NYG": (40.8135, -74.0745, False),
    "NYJ": (40.8135, -74.0745, False),
    "PHI": (39.9008, -75.1675, False),
    "PIT": (40.4468, -80.0158, False),
    "SEA": (47.5952, -122.3316, False),
    "SF": (37.4032, -121.9698, False),
    "TB": (27.9759, -82.5033, False),
    "TEN": (36.1665, -86.7713, False),
    "WAS": (38.9076, -76.8645, False),
}

ESPN_INJURY_URLS: dict[str, str] = {
    "NBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
    "NFL": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
    "NHL": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries",
}


def _norm_player_name(name: str) -> str:
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", str(name or "").lower())
    return re.sub(r"[^a-z]", "", s)


def _read_json_cache(path: Path, ttl_seconds: float) -> Any | None:
    if not path.exists():
        return None
    try:
        age = time.time() - path.stat().st_mtime
        if age <= ttl_seconds:
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


def _write_json_cache(path: Path, data: Any) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass


def _current_sports_season_year(sport: str, now_utc: datetime | None = None) -> int:
    """Return season end year (NBA/NHL: e.g. Dec 2026 -> 2027; NFL: Dec 2026 -> 2026)."""
    dt = now_utc or datetime.now(timezone.utc)
    s = sport.upper()
    if s == "NFL":
        return dt.year if dt.month >= 8 else dt.year - 1
    return dt.year + 1 if dt.month >= 9 else dt.year


def _status_miss_probability(status: str, comment: str = "") -> float:
    """Estimate probability a listed player misses the upcoming game."""
    st = str(status or "").strip().lower()
    cm = str(comment or "").strip().lower()
    if st in {"active", "probable"}:
        return 0.0
    if "ruled out" in cm or "will not play" in cm or "expected to miss" in cm or "out for" in cm:
        return 1.0
    if st in {"out", "injured reserve", "suspension", "suspended"}:
        if "questionable" in cm:
            return 0.35
        return 1.0
    if st == "doubtful" or "doubtful" in cm:
        return 0.75
    if "probable" in cm or "expected to play" in cm or "available" in cm:
        return 0.08
    if st in {"questionable", "day-to-day"} or "questionable" in cm or "game-time decision" in cm:
        return 0.30
    return 0.0


def _fetch_espn_injuries_cached(
    sport: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 1200,
    timeout: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch ESPN official injuries keyed by canonical team code."""
    s = sport.strip().upper()
    url = ESPN_INJURY_URLS.get(s)
    if not url:
        return {}
    cache_path = Path(cache_dir) / f"pregame_injuries_{s.lower()}.json"
    cached = _read_json_cache(cache_path, ttl_seconds=ttl_seconds)
    if isinstance(cached, dict):
        return cached

    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return {}

    out: dict[str, list[dict[str, Any]]] = {}
    for team_blk in payload.get("injuries") or []:
        tname = str(team_blk.get("displayName") or "").strip()
        tcode = normalize_team_code(s, tname)
        if not tcode:
            continue
        rows: list[dict[str, Any]] = []
        for item in team_blk.get("injuries") or []:
            ath = item.get("athlete") or {}
            pos = (ath.get("position") or {}).get("abbreviation") or ""
            st = str(item.get("status") or "").strip()
            cm = str(item.get("shortComment") or "").strip()
            rows.append(
                {
                    "name": str(ath.get("displayName") or "").strip(),
                    "norm_name": _norm_player_name(ath.get("displayName") or ""),
                    "pos": str(pos).upper().strip(),
                    "status": st,
                    "comment": cm,
                    "miss_prob": _status_miss_probability(st, cm),
                }
            )
        out[tcode] = rows

    _write_json_cache(cache_path, out)
    return out


# ---------------------------------------------------------------------------
# 1. NFL Live Kickoff Weather (Open-Meteo, 100% Free & Keyless)
# ---------------------------------------------------------------------------
def _fetch_open_meteo_hourly(
    lat: float,
    lon: float,
    cache_key: str,
    *,
    game_start_utc: str | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 3600,
    timeout: int = 10,
) -> dict[str, Any]:
    """Fetch free Open-Meteo hourly forecast at (lat, lon) closest to game_start_utc."""
    safe_key = re.sub(r"[^a-z0-9_]+", "_", str(cache_key).lower()).strip("_") or "loc"
    cache_path = Path(cache_dir) / f"pregame_weather_{safe_key}.json"
    hourly = _read_json_cache(cache_path, ttl_seconds=ttl_seconds)
    if not isinstance(hourly, dict):
        try:
            url = (
                "https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat:.4f}&longitude={lon:.4f}"
                "&hourly=temperature_2m,wind_speed_10m,precipitation"
                "&temperature_unit=fahrenheit&wind_speed_unit=mph"
                "&forecast_days=7&timezone=UTC"
            )
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            hourly = (resp.json() or {}).get("hourly") or {}
            if hourly.get("time"):
                _write_json_cache(cache_path, hourly)
        except Exception:
            return {}

    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    winds = hourly.get("wind_speed_10m") or []
    precips = hourly.get("precipitation") or []
    if not times or len(temps) != len(times) or len(winds) != len(times):
        return {}

    target_dt = datetime.now(timezone.utc)
    if game_start_utc:
        try:
            ts = str(game_start_utc).strip().replace("Z", "+00:00")
            target_dt = datetime.fromisoformat(ts).astimezone(timezone.utc)
        except Exception:
            pass
    target_key = target_dt.strftime("%Y-%m-%dT%H:00")

    idx = 0
    best_diff = float("inf")
    for i, t_str in enumerate(times):
        if t_str == target_key:
            idx = i
            best_diff = 0.0
            break
        try:
            t_dt = datetime.fromisoformat(str(t_str)).replace(tzinfo=timezone.utc)
            diff = abs((t_dt - target_dt).total_seconds())
            if diff < best_diff:
                best_diff = diff
                idx = i
        except Exception:
            continue

    # If kickoff is > 7 days away and outside forecast horizon, skip live weather
    if best_diff > 18 * 3600:
        return {}

    temp_f = round(float(temps[idx]), 1)
    wind_mph = round(float(winds[idx]), 1)
    precip_mm = round(float(precips[idx]) if idx < len(precips) and precips[idx] is not None else 0.0, 2)
    note_parts = [f"{wind_mph:.0f}mph wind", f"{temp_f:.0f}F"]
    if precip_mm >= 0.5:
        note_parts.append(f"{precip_mm:.1f}mm precip")
    return {
        "is_dome": 0,
        "wind_mph": wind_mph,
        "temp_f": temp_f,
        "precip_mm": precip_mm,
        "source": "open_meteo",
        "note": "Weather: " + ", ".join(note_parts),
    }


def fetch_nfl_kickoff_weather(
    home_team: str,
    game_start_utc: str | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 3600,
    timeout: int = 10,
) -> dict[str, Any]:
    """Fetch live hourly kickoff temperature (F), wind (mph), and precip (mm) for an NFL stadium."""
    h = normalize_team_code("NFL", home_team)
    info = NFL_STADIUMS.get(h)
    if not info:
        return {}
    lat, lon, is_dome = info
    if is_dome:
        return {
            "is_dome": 1,
            "wind_mph": 0.0,
            "temp_f": 70.0,
            "precip_mm": 0.0,
            "source": "dome",
            "note": "Dome",
        }
    return _fetch_open_meteo_hourly(
        lat,
        lon,
        f"nfl_{h.lower()}",
        game_start_utc=game_start_utc,
        cache_dir=cache_dir,
        ttl_seconds=ttl_seconds,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# 2. NBA Live Injuries & Player Value Impact (ESPN + SportsDataverse)
# ---------------------------------------------------------------------------
def _load_nba_player_impact_table(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 43200,
    timeout: int = 20,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute per-team NBA player impact & recency from SportsDataverse current-season player boxscores."""
    season = _current_sports_season_year("NBA")
    cache_path = Path(cache_dir) / f"pregame_nba_player_impacts_{season}.json"
    cached = _read_json_cache(cache_path, ttl_seconds=ttl_seconds)
    if isinstance(cached, dict) and cached:
        return cached

    try:
        import polars as pl

        url = (
            "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
            f"espn_nba_player_boxscores/player_box_{season}.parquet"
        )
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        df = pd.DataFrame(pl.read_parquet(io.BytesIO(resp.content)).to_dict(as_series=False))
    except Exception:
        return {}

    if df.empty or "athlete_display_name" not in df.columns:
        return {}

    # Filter to regular season & non-All-Star games
    if "season_type" in df.columns:
        df = df[pd.to_numeric(df["season_type"], errors="coerce").fillna(2).astype(int) == 2]
    df["team_code"] = df["team_display_name"].map(lambda x: normalize_team_code("NBA", str(x or "")))
    df = df[df["team_code"].astype(str).str.len() == 3].copy()
    df["game_date_str"] = df["game_date"].astype(str).str.slice(0, 10)

    for c in ("minutes", "points", "rebounds", "assists", "steals", "blocks", "turnovers", "field_goals_made", "field_goals_attempted"):
        df[c] = pd.to_numeric(df.get(c, 0.0), errors="coerce").fillna(0.0)
    df["played"] = (df["minutes"] > 0.0).astype(int)

    # Team recent game dates (last 8 games) for freshness weighting
    team_recent_dates: dict[str, list[str]] = {}
    for tc, grp in df.groupby("team_code"):
        dates = sorted(grp["game_date_str"].unique())
        team_recent_dates[str(tc)] = dates[-8:]

    played_df = df[df["played"] == 1].copy()
    if played_df.empty:
        return {}

    played_df["gmsc"] = (
        played_df["points"]
        + 0.7 * played_df["rebounds"]
        + 0.7 * played_df["assists"]
        + played_df["steals"]
        + 0.7 * played_df["blocks"]
        - 0.7 * played_df["turnovers"]
        - 0.4 * np.maximum(0.0, played_df["field_goals_attempted"] - played_df["field_goals_made"])
    )
    played_df["norm_name"] = played_df["athlete_display_name"].map(_norm_player_name)

    out: dict[str, dict[str, dict[str, float]]] = {}
    for (tc, nname), grp in played_df.groupby(["team_code", "norm_name"]):
        tc_s = str(tc)
        gp = int(len(grp))
        if gp < 2:
            continue
        mpg = float(grp["minutes"].mean())
        gmsc = float(grp["gmsc"].mean())
        ppg = float(grp["points"].mean())

        # Count how many of the team's last 8 games this player missed (recency decay prevents double-counting)
        recent_dates = team_recent_dates.get(tc_s, [])
        p_dates = set(grp["game_date_str"].tolist())
        missed_recent = sum(1 for d in recent_dates if d not in p_dates)
        if missed_recent <= 2:
            freshness = 1.0
        elif missed_recent <= 4:
            freshness = 0.60
        elif missed_recent <= 6:
            freshness = 0.30
        else:
            freshness = 0.10

        # Empirical point-spread value above replacement (star ~3.5-4.5 pts, solid starter ~1.5-2.5 pts, bench ~0.3-0.8)
        raw_pts = max(0.0, (gmsc - 7.5) * 0.21 + max(0.0, mpg - 18.0) * 0.055)
        pts_value = round(min(4.5, raw_pts), 2)
        if pts_value < 0.25:
            continue
        out.setdefault(tc_s, {})[str(nname)] = {
            "pts_value": pts_value,
            "freshness": freshness,
            "mpg": round(mpg, 1),
            "ppg": round(ppg, 1),
            "gp": float(gp),
            "missed_recent": float(missed_recent),
        }

    _write_json_cache(cache_path, out)
    return out


def fetch_nba_injury_impacts(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> dict[str, dict[str, Any]]:
    """Return per-team NBA injury point impact and summary notes."""
    injuries = _fetch_espn_injuries_cached("NBA", cache_dir=cache_dir)
    if not injuries:
        return {}
    impacts = _load_nba_player_impact_table(cache_dir=cache_dir)
    if not impacts:
        return {}

    out: dict[str, dict[str, Any]] = {}
    for tc, plist in injuries.items():
        team_imp = impacts.get(tc) or {}
        total_loss = 0.0
        q_var = 0.0
        notes: list[str] = []
        for p in plist:
            mp = float(p.get("miss_prob", 0.0))
            if mp <= 0.05:
                continue
            stat = team_imp.get(p.get("norm_name", ""))
            if not stat:
                continue
            eff_val = float(stat["pts_value"]) * float(stat["freshness"])
            loss = eff_val * mp
            if loss < 0.20:
                continue
            total_loss += loss
            if 0.05 < mp < 0.95:
                # Bernoulli variance of play/sit outcome widens score distribution
                q_var += mp * (1.0 - mp) * (eff_val ** 2)
            tag = "Out" if mp >= 0.9 else ("Dbt" if mp >= 0.65 else "Q")
            notes.append(f"{p['name']} ({tag}, -{loss:.1f})")

        total_loss = round(min(7.0, total_loss), 2)
        if total_loss >= 0.30 or q_var > 0.04:
            out[tc] = {
                "net_loss_pts": total_loss,
                "off_adj_pts": round(-0.65 * total_loss, 2),
                "def_allow_pts": round(0.35 * total_loss, 2),
                "questionable_pts_std": round(float(np.sqrt(q_var)), 3),
                "notes": "; ".join(notes[:3]),
            }
    return out


# ---------------------------------------------------------------------------
# 3. NHL Starting Goalie GSAx + Injury Detection (NHL Official API + ESPN)
# ---------------------------------------------------------------------------
def fetch_nhl_goalie_impacts(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 7200,
    timeout: int = 15,
) -> dict[str, dict[str, Any]]:
    """Fetch current-season NHL goalie stats, compute Bayesian GSAx/game, and map healthy starter/backup."""
    season_end = _current_sports_season_year("NHL")
    season_id = f"{season_end - 1}{season_end}"
    cache_path = Path(cache_dir) / f"pregame_nhl_goalies_{season_id}.json"
    raw_goalies = _read_json_cache(cache_path, ttl_seconds=ttl_seconds)

    if not isinstance(raw_goalies, list):
        try:
            collected: list[dict[str, Any]] = []
            start = 0
            while True:
                resp = requests.get(
                    "https://api.nhle.com/stats/rest/en/goalie/summary",
                    params={
                        "isAggregate": "false",
                        "isGame": "false",
                        "sort": '[{"property":"wins","direction":"DESC"},{"property":"savePct","direction":"DESC"},{"property":"playerId","direction":"ASC"}]',
                        "start": start,
                        "limit": 100,
                        "cayenneExp": f"gameTypeId=2 and seasonId<={season_id} and seasonId>={season_id}",
                    },
                    headers=HTTP_HEADERS,
                    timeout=timeout,
                )
                resp.raise_for_status()
                payload = resp.json() or {}
                chunk = payload.get("data") or []
                if not chunk:
                    break
                collected.extend(chunk)
                total = int(payload.get("total", len(chunk)))
                start += len(chunk)
                if start >= total:
                    break
            raw_goalies = collected
            if raw_goalies:
                _write_json_cache(cache_path, raw_goalies)
        except Exception:
            return {}

    if not raw_goalies:
        return {}

    # Dynamic league average save percentage
    tot_saves = sum(float(g.get("saves") or 0.0) for g in raw_goalies if float(g.get("shotsAgainst") or 0.0) >= 80)
    tot_shots = sum(float(g.get("shotsAgainst") or 0.0) for g in raw_goalies if float(g.get("shotsAgainst") or 0.0) >= 80)
    league_sv = (tot_saves / tot_shots) if tot_shots > 0 else 0.903

    # Check ESPN NHL injured goalies
    inj = _fetch_espn_injuries_cached("NHL", cache_dir=cache_dir)
    injured_goalies: dict[str, set[str]] = {}
    for tc, plist in inj.items():
        for p in plist:
            if p.get("pos") == "G" and float(p.get("miss_prob", 0.0)) >= 0.70:
                injured_goalies.setdefault(tc, set()).add(str(p.get("norm_name") or ""))

    by_team: dict[str, list[dict[str, Any]]] = {}
    for g in raw_goalies:
        abbrevs = str(g.get("teamAbbrevs") or "").split(",")
        tc = normalize_team_code("NHL", abbrevs[-1].strip()) if abbrevs else ""
        if not tc:
            continue
        gp = float(g.get("gamesPlayed") or 0.0)
        gs = float(g.get("gamesStarted") or 0.0)
        saves = float(g.get("saves") or 0.0)
        sa = float(g.get("shotsAgainst") or 0.0)
        # Empirical Bayes shrinkage toward league average (12-game prior)
        gsax_total = saves - league_sv * sa
        gsax_pg = float(np.clip(gsax_total / (gp + 12.0), -0.38, 0.38))
        name = str(g.get("goalieFullName") or "").strip()
        nname = _norm_player_name(name)
        is_out = nname in injured_goalies.get(tc, set())
        by_team.setdefault(tc, []).append(
            {
                "name": name,
                "gs": gs,
                "gp": gp,
                "save_pct": round(float(g.get("savePct") or league_sv), 4),
                "gsax_pg": round(gsax_pg, 3),
                "is_out": is_out,
            }
        )

    out: dict[str, dict[str, Any]] = {}
    for tc, glist in by_team.items():
        glist.sort(key=lambda x: (x["gs"], x["gp"]), reverse=True)
        top_out = glist[0] if (glist and glist[0]["is_out"]) else None
        healthy = [g for g in glist if not g["is_out"]]
        if not healthy:
            continue
        starter = healthy[0]
        backup = healthy[1] if len(healthy) > 1 else {"name": "Backup", "gsax_pg": -0.10, "gp": 0.0, "save_pct": league_sv - 0.006}
        out[tc] = {
            "starter": starter,
            "backup": backup,
            "all_goalies": { _norm_player_name(g["name"]): g for g in glist },
            "top_goalie_out": top_out["name"] if top_out else None,
            "baseline_starter_gsax": round(float(top_out["gsax_pg"] if top_out else starter["gsax_pg"]), 3),
            "league_sv": round(league_sv, 4),
        }
    return out


def fetch_nhl_confirmed_starters(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 900,
    timeout: int = 12,
) -> dict[str, dict[str, Any]]:
    """Fetch live Confirmed/Likely NHL starting goalies from DailyFaceoff's public Next.js payload.

    Returns mapping keyed by canonical NHL team code ->
      {goalie, norm_name, status ('Confirmed'|'Likely'|'Unconfirmed'), prob, opponent, date_gmt}.
    Gracefully returns {} on any network or parsing error.
    """
    cache_path = Path(cache_dir) / "pregame_nhl_confirmed_starters.json"
    cached = _read_json_cache(cache_path, ttl_seconds=ttl_seconds)
    if isinstance(cached, dict):
        return cached

    try:
        hdr = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
            "Accept": "text/html,application/json",
        }
        resp = requests.get("https://www.dailyfaceoff.com/starting-goalies", headers=hdr, timeout=timeout)
        resp.raise_for_status()
        m = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', resp.text, flags=re.S)
        if not m:
            return {}
        nd = json.loads(m.group(1))
        games = ((nd.get("props") or {}).get("pageProps") or {}).get("data") or []
    except Exception:
        return {}

    out: dict[str, dict[str, Any]] = {}
    for g in games:
        if not isinstance(g, dict):
            continue
        h_raw = str(g.get("homeTeamAbbreviation") or g.get("homeTeamName") or "").strip()
        a_raw = str(g.get("awayTeamAbbreviation") or g.get("awayTeamName") or "").strip()
        ht = normalize_team_code("NHL", h_raw)
        at = normalize_team_code("NHL", a_raw)
        if not ht or not at:
            continue
        date_gmt = str(g.get("dateGmt") or "").strip()
        for side_tc, opp_tc, name_k, status_k in (
            (ht, at, "homeGoalieName", "homeNewsStrengthName"),
            (at, ht, "awayGoalieName", "awayNewsStrengthName"),
        ):
            gname = str(g.get(name_k) or "").strip()
            if not gname:
                continue
            st_raw = str(g.get(status_k) or "").strip()
            st_low = st_raw.lower()
            if "confirm" in st_low:
                prob, status_lbl = 0.98, "Confirmed"
            elif "likely" in st_low or "expect" in st_low:
                prob, status_lbl = 0.82, "Likely"
            else:
                prob, status_lbl = 0.0, st_raw or "Unconfirmed"
            out[side_tc] = {
                "goalie": gname,
                "norm_name": _norm_player_name(gname),
                "status": status_lbl,
                "prob": prob,
                "opponent": opp_tc,
                "date_gmt": date_gmt,
            }

    if out:
        _write_json_cache(cache_path, out)
    return out


# ---------------------------------------------------------------------------
# 3b. NCAAF Live Kickoff Weather (ESPN Venues + Open-Meteo) & ESPN Injuries
# ---------------------------------------------------------------------------
def _geocode_city_cached(
    city: str,
    state: str = "",
    country: str = "US",
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    timeout: int = 10,
) -> tuple[float, float] | None:
    """Resolve (city, state, country) -> (lat, lon) via free Open-Meteo geocoding (permanently cached)."""
    c_clean = str(city or "").strip()
    s_clean = str(state or "").strip().upper()
    if not c_clean:
        return None
    key = f"{c_clean.lower()}|{s_clean.lower()}|{str(country or 'US').strip().lower()}"
    cache_path = Path(cache_dir) / "pregame_city_coords.json"
    coords_db: dict[str, list[float]] = {}
    if cache_path.exists():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                coords_db = loaded
        except Exception:
            coords_db = {}

    if key in coords_db and isinstance(coords_db[key], list) and len(coords_db[key]) == 2:
        return float(coords_db[key][0]), float(coords_db[key][1])

    try:
        params: dict[str, Any] = {"name": c_clean, "count": 6, "language": "en"}
        if str(country or "").strip().upper() in {"", "US", "USA", "UNITED STATES"}:
            params["countryCode"] = "US"
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params=params,
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        results = (resp.json() or {}).get("results") or []
    except Exception:
        return None

    if not results:
        return None

    chosen = results[0]
    if s_clean:
        for cand in results:
            admin1 = str(cand.get("admin1") or "").upper()
            if s_clean == admin1 or s_clean in admin1:
                chosen = cand
                break
    lat = chosen.get("latitude")
    lon = chosen.get("longitude")
    if lat is None or lon is None:
        return None
    coords_db[key] = [round(float(lat), 4), round(float(lon), 4)]
    _write_json_cache(cache_path, coords_db)
    return float(lat), float(lon)


def fetch_ncaaf_pregame_weather_map(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 3600,
    timeout: int = 12,
) -> dict[str, dict[str, Any]]:
    """Fetch upcoming NCAAF kickoff weather (including neutral-site Bowl/CFP stadiums) via ESPN + Open-Meteo.

    Keyed by both `AWAY@HOME` and `HOME@AWAY` (canonical NCAAF team codes) so neutral-site
    team ordering mismatches still resolve cleanly.
    """
    cache_path = Path(cache_dir) / "pregame_ncaaf_weather_map.json"
    cached = _read_json_cache(cache_path, ttl_seconds=ttl_seconds)
    if isinstance(cached, dict):
        return cached

    try:
        resp = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard",
            params={"limit": 100},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        events = (resp.json() or {}).get("events") or []
    except Exception:
        return {}

    out: dict[str, dict[str, Any]] = {}
    for ev in events:
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        status_state = str(((comp.get("status") or {}).get("type") or {}).get("state") or "").lower()
        if status_state == "post":
            continue
        teams: dict[str, str] = {}
        for c in comp.get("competitors") or []:
            ha = str(c.get("homeAway") or "").lower()
            ab = str((c.get("team") or {}).get("abbreviation") or "").upper().strip()
            if ha in {"home", "away"} and ab:
                teams[ha] = ab
        if "home" not in teams or "away" not in teams:
            continue

        venue = comp.get("venue") or {}
        indoor = bool(venue.get("indoor", False))
        vname = str(venue.get("fullName") or "").strip()
        kick_utc = str(comp.get("date") or ev.get("date") or "").strip()

        if indoor:
            wx: dict[str, Any] = {
                "is_dome": 1,
                "wind_mph": 0.0,
                "temp_f": 70.0,
                "precip_mm": 0.0,
                "venue": vname,
                "source": "dome",
                "note": f"Dome ({vname})" if vname else "Dome",
            }
        else:
            addr = venue.get("address") or {}
            city = str(addr.get("city") or "").strip()
            state = str(addr.get("state") or "").strip()
            country = str(addr.get("country") or "US").strip()
            latlon = _geocode_city_cached(city, state, country, cache_dir=cache_dir, timeout=timeout)
            if not latlon:
                continue
            lat, lon = latlon
            wx = _fetch_open_meteo_hourly(
                lat,
                lon,
                f"ncaaf_{city}_{state}",
                game_start_utc=kick_utc,
                cache_dir=cache_dir,
                ttl_seconds=ttl_seconds,
                timeout=timeout,
            )
            if not wx:
                continue
            wx["venue"] = vname

        out[f"{teams['away']}@{teams['home']}"] = wx
        out[f"{teams['home']}@{teams['away']}"] = wx

    if out:
        _write_json_cache(cache_path, out)
    return out


def fetch_ncaaf_injury_notes(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 1800,
    timeout: int = 12,
) -> dict[str, str]:
    """Fetch ESPN NCAAF injury notes keyed by canonical team abbreviation."""
    cache_path = Path(cache_dir) / "pregame_injuries_ncaaf.json"
    cached = _read_json_cache(cache_path, ttl_seconds=ttl_seconds)
    if isinstance(cached, dict):
        return cached

    try:
        resp = requests.get(
            "https://site.api.espn.com/apis/site/v2/sports/football/college-football/injuries",
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json() or {}
    except Exception:
        return {}

    out: dict[str, str] = {}
    for blk in payload.get("injuries") or []:
        t_ab = str(((blk.get("team") or {}).get("abbreviation")) or "").upper().strip()
        if not t_ab:
            continue
        notes: list[str] = []
        for item in blk.get("injuries") or []:
            ath = item.get("athlete") or {}
            name = str(ath.get("displayName") or "").strip()
            pos = str((ath.get("position") or {}).get("abbreviation") or "").upper().strip()
            st = str(item.get("status") or "").strip()
            cm = str(item.get("shortComment") or "").strip()
            mp = _status_miss_probability(st, cm)
            if name and mp >= 0.30:
                tag = "Out" if mp >= 0.90 else ("Dbt" if mp >= 0.65 else "Q")
                notes.append(f"{pos + ' ' if pos else ''}{name} ({tag})")
        if notes:
            out[t_ab] = "; ".join(notes[:3])

    _write_json_cache(cache_path, out)
    return out


def _strip_html_tags(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(raw or "")))).strip()


def _bowl_absence_freshness(status: str, notes: str) -> float:
    """Prevent double-counting old regular-season injuries already baked into team ratings."""
    st = str(status or "").lower()
    nt = str(notes or "").lower()
    if any(k in st for k in ("playing", "plans to play", "cleared", "available", "active")):
        return 0.0
    if any(k in nt for k in ("since october", "since september", "since august")):
        return 0.0
    m_wk = re.search(r"since\s+week\s+(\d+)", nt)
    if m_wk:
        wk = int(m_wk.group(1))
        if wk <= 9:
            return 0.0
        if wk <= 11:
            return 0.20
        if wk == 12:
            return 0.55
        return 0.85
    if any(k in nt for k in ("regular-season finale", "missed ", "left ", "championship")):
        return 0.90
    return 1.0


def _bowl_absence_miss_prob(status: str) -> float:
    st = str(status or "").lower()
    if any(k in st for k in ("playing", "plans to play", "cleared", "available", "active")):
        return 0.0
    if "questionable" in st or "game-time" in st or "gtd" in st:
        return 0.35
    if "doubtful" in st:
        return 0.75
    if any(
        k in st
        for k in (
            "transfer portal",
            "opt-out",
            "opt out",
            "injured",
            "out",
            "hired",
            "fired",
            "dismissed",
            "suspended",
            "draft",
            "retired",
        )
    ):
        return 1.0
    return 0.0


def _parse_covers_bowl_optouts_html(
    raw_html: str,
    known_teams: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Parse Covers 2026-27 Bowl Opt-Out Tracker HTML into snap-weighted per-team point impacts."""
    from betting_analyst.ncaaf_data import resolve_ncaaf_team

    known = set(known_teams or set())
    pat = re.compile(r"<h3[^>]*>(.*?)</h3>\s*<div[^>]*>\s*<table[^>]*>(.*?)</table>", re.S | re.I)
    out: dict[str, dict[str, Any]] = {}

    for h3_raw, tbl_raw in pat.findall(raw_html or ""):
        title = _strip_html_tags(h3_raw)
        if "opt-out" not in title.lower():
            continue
        # Extract team label right before "opt-outs, injuries" (handles headings preceded by bowl metadata)
        m_team = re.search(
            r"(?:TV:\s*[A-Za-z0-9\s\.\-\/]+?\s+)?([A-Za-z0-9\.\'\-\(\)&\s]{2,45}?)\s+opt-outs",
            title,
            re.I,
        )
        team_label = ""
        if m_team:
            cand = m_team.group(1).strip()
            # Strip leftover "ESPN " / "ABC " / "FOX " / "CBS " / "The CW " prefix if attached
            cand = re.sub(
                r"^(?:.*?\b(?:ESPN2?|ESPNU|ABC|FOX|FS1|CBS|NBC|The CW|CBSSN|NFLN|Prime Video|TNT)\b\s+)",
                "",
                cand,
                flags=re.I,
            ).strip()
            team_label = cand

        svg_m = re.search(r"/ncaaf/([a-z0-9\-]+)\.svg", h3_raw, re.I)
        svg_code = svg_m.group(1).upper() if svg_m else ""

        tcode = ""
        if team_label:
            tcode = resolve_ncaaf_team(team_label, known) or ""
        if not tcode and svg_code:
            tcode = resolve_ncaaf_team(svg_code, known) or svg_code
        if not tcode:
            continue

        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tbl_raw, re.S | re.I)
        off_loss = 0.0
        def_loss = 0.0
        qb_loss = 0.0
        qb_out = False
        q_var = 0.0
        impacts_log: list[tuple[float, str]] = []

        for tr in rows[1:]:
            tds = [_strip_html_tags(td) for td in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]
            if len(tds) < 2:
                continue
            who_pos = tds[0]
            status = tds[1]
            snaps_str = tds[2] if len(tds) >= 3 else ""
            notes = tds[3] if len(tds) >= 4 else ""

            mp = _bowl_absence_miss_prob(status)
            if mp <= 0.05:
                continue
            fresh = _bowl_absence_freshness(status, notes)
            if fresh <= 0.05:
                continue

            parts = [p.strip() for p in who_pos.rsplit(",", 1)]
            name = parts[0]
            pos = parts[1].upper() if len(parts) == 2 else ""

            snaps_num: float | None = None
            m_sn = re.search(r"\d+", snaps_str.replace(",", ""))
            if m_sn:
                snaps_num = float(m_sn.group(0))

            short_tag = (
                "Portal"
                if "portal" in status.lower()
                else ("Draft" if "draft" in status.lower() else ("Opt-Out" if "opt" in status.lower() else ("Coach" if pos in {"HC", "OC", "DC", "STC"} else "Inj")))
            )

            # Coaching departures
            if pos in {"HC", "OC", "DC", "STC"}:
                if pos == "HC":
                    val = 1.30 * mp * fresh
                    off_loss += 0.5 * val
                    def_loss += 0.5 * val
                elif pos == "OC":
                    val = 0.70 * mp * fresh
                    off_loss += val
                elif pos == "DC":
                    val = 0.70 * mp * fresh
                    def_loss += val
                else:
                    val = 0.20 * mp * fresh
                    off_loss += val
                impacts_log.append((val, f"{pos} {name} ({short_tag})"))
                continue

            # Player absences weighted by actual season snaps (ignore <120-snap bench depth)
            snaps_val = snaps_num if snaps_num is not None else 400.0
            if snaps_val < 120.0:
                continue
            snap_mult = float(np.clip(snaps_val / 600.0, 0.30, 1.30))

            if pos == "QB":
                if snaps_val >= 250.0:
                    raw_val = min(5.6, 4.4 * snap_mult) * fresh
                else:
                    # Backup / early-injured QB (already partially priced in)
                    raw_val = 0.85 * fresh
                val = raw_val * mp
                qb_loss += val
                if mp >= 0.75 and snaps_val >= 250.0:
                    qb_out = True
                if 0.05 < mp < 0.95:
                    q_var += mp * (1.0 - mp) * (raw_val ** 2)
                impacts_log.append((val, f"QB {name} ({short_tag})"))
            elif pos in {"OT", "IOL", "C", "OG", "G", "T", "OL"}:
                raw_val = 0.95 * snap_mult * fresh
                val = raw_val * mp
                off_loss += val
                impacts_log.append((val, f"{pos} {name} ({short_tag})"))
            elif pos in {"WR", "RB", "TE", "FB"}:
                raw_val = 0.90 * snap_mult * fresh
                val = raw_val * mp
                off_loss += val
                impacts_log.append((val, f"{pos} {name} ({short_tag})"))
            elif pos in {"EDGE", "DE", "DT", "DL", "IDL", "NT", "LB", "ILB", "OLB", "MLB", "CB", "SAF", "S", "FS", "SS", "DB"}:
                raw_val = 0.85 * snap_mult * fresh
                val = raw_val * mp
                def_loss += val
                impacts_log.append((val, f"{pos} {name} ({short_tag})"))
            elif pos in {"K", "P"}:
                val = 0.25 * snap_mult * fresh * mp
                off_loss += val
                impacts_log.append((val, f"{pos} {name} ({short_tag})"))

        qb_loss_capped = min(6.0, qb_loss)
        off_total = min(9.5, off_loss + qb_loss_capped)
        def_total = min(6.0, def_loss)
        net_loss = min(12.5, off_total + def_total)
        if net_loss < 0.40 and not impacts_log:
            continue

        # Scale off/def proportionally if total hit the 12.5 cap
        if off_total + def_total > net_loss and (off_total + def_total) > 1e-6:
            scale = net_loss / (off_total + def_total)
            off_total *= scale
            def_total *= scale

        impacts_log.sort(key=lambda x: -x[0])
        top_notes = [lbl for _, lbl in impacts_log[:4]]
        extra_n = max(0, len(impacts_log) - 4)
        note_str = ", ".join(top_notes) + (f" +{extra_n} more" if extra_n else "")

        out[tcode] = {
            "off_adj_pts": round(-off_total, 2),
            "def_allow_pts": round(def_total, 2),
            "net_loss_pts": round(net_loss, 2),
            "optout_pts_std": round(float(np.sqrt(q_var + (0.18 * net_loss) ** 2)), 3),
            "qb_out": qb_out,
            "n_absences": len(impacts_log),
            "notes": note_str,
        }
    return out


def fetch_ncaaf_bowl_optouts(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 1800,
    timeout: int = 15,
) -> dict[str, dict[str, Any]]:
    """Fetch snap-weighted 2026-27 NCAAF Bowl opt-outs, transfers, injuries & coaching departures."""
    cache_path = Path(cache_dir) / "pregame_ncaaf_bowl_optouts.json"
    cached = _read_json_cache(cache_path, ttl_seconds=ttl_seconds)
    if isinstance(cached, dict):
        return cached

    known_teams: set[str] = set()
    csv_p = Path(cache_dir) / "ncaaf_games.csv"
    if csv_p.exists():
        try:
            df_t = pd.read_csv(csv_p, usecols=["home_team", "away_team"])
            known_teams = set(df_t["home_team"].dropna().astype(str)) | set(df_t["away_team"].dropna().astype(str))
        except Exception:
            known_teams = set()

    try:
        hdr = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
            "Accept": "text/html",
        }
        resp = requests.get("https://www.covers.com/ncaaf/bowl-game-opt-out-tracker", headers=hdr, timeout=timeout)
        resp.raise_for_status()
        parsed = _parse_covers_bowl_optouts_html(resp.text, known_teams=known_teams)
    except Exception:
        return {}

    if parsed:
        _write_json_cache(cache_path, parsed)
    return parsed


# ---------------------------------------------------------------------------
# 4. NFL Live QB & Skill-Player Injury Impact (ESPN + Recent Usage)
# ---------------------------------------------------------------------------
def _load_nfl_recent_usage(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> dict[str, dict[str, dict[str, float]]]:
    """Read recent per-team NFL player usage from local nfl_player_weeks.csv (auto-fetches if absent)."""
    p = Path(cache_dir) / "nfl_player_weeks.csv"
    if not p.exists():
        try:
            from betting_analyst.pm_us_props import fetch_and_cache_nfl_player_weeks

            fetch_and_cache_nfl_player_weeks(cache_dir=cache_dir, force_refresh=False)
        except Exception:
            return {}
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p)
        name_col = "player_name" if "player_name" in df.columns else ("player_display_name" if "player_display_name" in df.columns else "")
        if df.empty or not name_col or "team" not in df.columns:
            return {}
        latest_season = int(df["season"].max())
        df = df[df["season"] == latest_season].copy()
        df["team_code"] = df["team"].map(lambda x: normalize_team_code("NFL", str(x or "")))
        df["norm_name"] = df[name_col].map(_norm_player_name)
        max_wk = int(df["week"].max())

        out: dict[str, dict[str, dict[str, float]]] = {}
        for tc, tgrp in df.groupby("team_code"):
            tc_s = str(tc)
            t_max_wk = int(tgrp["week"].max())
            recent = tgrp[tgrp["week"] >= max(1, t_max_wk - 5)]
            for nname, pgrp in recent.groupby("norm_name"):
                att = float(pd.to_numeric(pgrp.get("attempts", 0), errors="coerce").fillna(0).sum())
                tgts = float(pd.to_numeric(pgrp.get("targets", 0), errors="coerce").fillna(0).sum())
                car = float(pd.to_numeric(pgrp.get("carries", 0), errors="coerce").fillna(0).sum())
                last_wk = int(pgrp["week"].max())
                weeks_missed = max(0, t_max_wk - last_wk)
                out.setdefault(tc_s, {})[str(nname)] = {
                    "attempts": att,
                    "targets": tgts,
                    "carries": car,
                    "games": float(len(pgrp)),
                    "weeks_missed": float(weeks_missed),
                    "season_max_wk": float(max_wk),
                }
        return out
    except Exception:
        return {}


def fetch_nfl_injury_impacts(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> dict[str, dict[str, Any]]:
    """Return per-team NFL starting QB delta and skill-player injury adjustments."""
    inj = _fetch_espn_injuries_cached("NFL", cache_dir=cache_dir)
    if not inj:
        return {}
    usage = _load_nfl_recent_usage(cache_dir=cache_dir)

    out: dict[str, dict[str, Any]] = {}
    for tc, plist in inj.items():
        t_usage = usage.get(tc) or {}
        # Identify team's primary recent starter QB (highest recent pass attempts)
        top_qb_name = ""
        top_qb_att = 0.0
        for nname, u in t_usage.items():
            if u["attempts"] > top_qb_att:
                top_qb_att = u["attempts"]
                top_qb_name = nname

        qb_delta = 0.0
        skill_loss = 0.0
        notes: list[str] = []

        for p in plist:
            mp = float(p.get("miss_prob", 0.0))
            if mp <= 0.05:
                continue
            pos = str(p.get("pos") or "").upper()
            nname = str(p.get("norm_name") or "")
            u = t_usage.get(nname)
            if not u:
                # Skip long-term/depth players who haven't played in recent 6 weeks (already in ratings)
                continue
            wk_miss = float(u.get("weeks_missed", 0.0))
            if wk_miss >= 4:
                continue
            freshness = 1.0 if wk_miss <= 1 else (0.60 if wk_miss == 2 else 0.30)
            tag = "Out" if mp >= 0.9 else ("Dbt" if mp >= 0.65 else "Q")

            if pos == "QB" and nname == top_qb_name and u["attempts"] >= 20:
                qb_delta = round(-0.11 * mp * freshness, 4)
                notes.append(f"QB {p['name']} ({tag})")
            elif pos in {"WR", "RB", "TE"}:
                touches_pg = (u["targets"] + u["carries"]) / max(1.0, u["games"])
                if touches_pg >= 6.5:
                    loss = min(1.35, (touches_pg - 4.0) * 0.14) * mp * freshness
                    if loss >= 0.25:
                        skill_loss += loss
                        notes.append(f"{pos} {p['name']} ({tag}, -{loss:.1f})")

        skill_loss = round(min(2.5, skill_loss), 2)
        if abs(qb_delta) > 1e-4 or skill_loss >= 0.25:
            out[tc] = {
                "qb_injury_delta": qb_delta,
                "skill_loss_pts": skill_loss,
                "notes": "; ".join(notes[:3]),
            }
    return out


# ---------------------------------------------------------------------------
# Unified Auto-Override Builder
# ---------------------------------------------------------------------------
def load_pregame_intel(
    sport: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Load sport-specific live pre-game intelligence bundle once per snapshot."""
    s = sport.strip().upper()
    if s == "NBA":
        return {"sport": s, "nba_injuries": fetch_nba_injury_impacts(cache_dir=cache_dir)}
    if s == "NHL":
        return {
            "sport": s,
            "nhl_goalies": fetch_nhl_goalie_impacts(cache_dir=cache_dir),
            "nhl_confirmed_starters": fetch_nhl_confirmed_starters(cache_dir=cache_dir),
        }
    if s == "NFL":
        return {"sport": s, "nfl_injuries": fetch_nfl_injury_impacts(cache_dir=cache_dir)}
    if s == "NCAAF":
        return {
            "sport": s,
            "ncaaf_weather": fetch_ncaaf_pregame_weather_map(cache_dir=cache_dir),
            "ncaaf_injuries": fetch_ncaaf_injury_notes(cache_dir=cache_dir),
            "ncaaf_bowl_optouts": fetch_ncaaf_bowl_optouts(cache_dir=cache_dir),
        }
    return {"sport": s}


def _resolve_nhl_side_goalie(
    team_code: str,
    opp_code: str,
    rest_days: float,
    g_info: dict[str, Any],
    confirmed_map: dict[str, dict[str, Any]],
) -> tuple[float, float, dict[str, Any], str]:
    """Resolve expected NHL goalie GSAx, delta vs baseline starter, mixture dict, and note label."""
    st_g = float(g_info["starter"]["gsax_pg"])
    bk_g = float(g_info["backup"]["gsax_pg"])
    base_g = float(g_info.get("baseline_starter_gsax", st_g))
    all_g = g_info.get("all_goalies") or {}

    conf = confirmed_map.get(team_code)
    conf_prob = float(conf.get("prob", 0.0)) if isinstance(conf, dict) else 0.0
    conf_opp = str(conf.get("opponent") or "").upper() if isinstance(conf, dict) else ""
    if conf and conf_prob >= 0.70 and (not conf_opp or conf_opp == opp_code):
        c_norm = str(conf.get("norm_name") or "")
        c_name = str(conf.get("goalie") or "Goalie")
        c_stat = all_g.get(c_norm)
        c_gsax = float(c_stat["gsax_pg"]) if isinstance(c_stat, dict) else -0.12
        # Alternative goalie for the remaining (1 - conf_prob) probability mass
        alt_gsax = bk_g if c_norm == _norm_player_name(g_info["starter"]["name"]) else st_g
        exp_gsax = conf_prob * c_gsax + (1.0 - conf_prob) * alt_gsax
        mix = {
            "starter_gsax": round(c_gsax, 3),
            "backup_gsax": round(alt_gsax, 3),
            "backup_prob": round(1.0 - conf_prob, 3),
        }
        g_label = f"{c_name} ({conf.get('status', 'Confirmed')})"
        return exp_gsax, exp_gsax - base_g, mix, g_label

    if rest_days <= 1.0:
        bk_prob = 0.80
        exp_gsax = bk_prob * bk_g + (1.0 - bk_prob) * st_g
        g_label = f"{g_info['backup']['name']} (B2B)"
    else:
        bk_prob = 0.0
        exp_gsax = st_g
        g_label = str(g_info["starter"]["name"])
    mix = {"starter_gsax": round(st_g, 3), "backup_gsax": round(bk_g, 3), "backup_prob": bk_prob}
    return exp_gsax, exp_gsax - base_g, mix, g_label


def build_auto_game_override(
    sport: str,
    away_team: str,
    home_team: str,
    game_start_utc: str | None = None,
    home_rest: float = 2.0,
    away_rest: float = 2.0,
    intel: dict[str, Any] | None = None,
    manual_override: dict[str, Any] | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Merge automatic pre-game intelligence (weather, injuries, goalies) with manual overrides.

    Manual overrides always take precedence over auto-fetched values.
    """
    s = sport.strip().upper()
    auto: dict[str, Any] = {}
    note_parts: list[str] = []
    bundle = intel or {}

    if s == "NFL":
        wx = fetch_nfl_kickoff_weather(home_team, game_start_utc=game_start_utc, cache_dir=cache_dir)
        if wx:
            auto["is_dome"] = int(wx["is_dome"])
            auto["wind_mph"] = float(wx["wind_mph"])
            auto["temp_f"] = float(wx["temp_f"])
            if wx.get("source") == "open_meteo":
                note_parts.append(str(wx.get("note") or ""))

        nfl_inj = bundle.get("nfl_injuries") or {}
        h_inj = nfl_inj.get(home_team) or {}
        a_inj = nfl_inj.get(away_team) or {}
        h_adj = 0.0
        a_adj = 0.0
        if h_inj:
            if abs(float(h_inj.get("qb_injury_delta", 0.0))) > 1e-4:
                # Feeds directly into trained NFL features (`home_qb_injury_delta` + `qb_elo_adj_home`)
                # Do NOT also add score_adj_pts here (would double-count QB injury!)
                auto["home_qb_injury_delta"] = float(h_inj["qb_injury_delta"])
            h_adj -= float(h_inj.get("skill_loss_pts", 0.0))
            if h_inj.get("notes"):
                note_parts.append(f"{home_team} Inj: {h_inj['notes']}")
        if a_inj:
            if abs(float(a_inj.get("qb_injury_delta", 0.0))) > 1e-4:
                auto["away_qb_injury_delta"] = float(a_inj["qb_injury_delta"])
            a_adj -= float(a_inj.get("skill_loss_pts", 0.0))
            if a_inj.get("notes"):
                note_parts.append(f"{away_team} Inj: {a_inj['notes']}")
        if abs(h_adj) >= 0.25:
            auto["home_score_adj_pts"] = round(h_adj, 2)
        if abs(a_adj) >= 0.25:
            auto["away_score_adj_pts"] = round(a_adj, 2)

    elif s == "NCAAF":
        h_adj = 0.0
        a_adj = 0.0
        wx_map = bundle.get("ncaaf_weather") or {}
        wx = wx_map.get(f"{away_team}@{home_team}") or wx_map.get(f"{home_team}@{away_team}")
        if isinstance(wx, dict):
            auto["is_dome"] = int(wx.get("is_dome", 0))
            auto["wind_mph"] = float(wx.get("wind_mph", 0.0))
            auto["temp_f"] = float(wx.get("temp_f", 65.0))
            if wx.get("note"):
                note_parts.append(str(wx["note"]))
            if not auto["is_dome"]:
                w_mph = float(wx.get("wind_mph", 0.0))
                t_f = float(wx.get("temp_f", 60.0))
                p_mm = float(wx.get("precip_mm", 0.0))
                wind_drag = max(0.0, w_mph - 13.0) * 0.16
                precip_drag = min(1.5, p_mm * 0.35) if p_mm >= 1.0 else 0.0
                cold_drag = 0.45 if t_f <= 25.0 else 0.0
                per_team_drag = round(min(3.5, wind_drag + precip_drag + cold_drag), 2)
                if per_team_drag >= 0.30:
                    h_adj -= per_team_drag
                    a_adj -= per_team_drag

        opt_map = bundle.get("ncaaf_bowl_optouts") or {}
        h_opt = opt_map.get(home_team) or {}
        a_opt = opt_map.get(away_team) or {}
        if opt_map:
            auto["has_bowl_optouts"] = True
        if h_opt:
            h_adj += float(h_opt.get("off_adj_pts", 0.0))
            a_adj += float(h_opt.get("def_allow_pts", 0.0))
            if float(h_opt.get("optout_pts_std", 0.0)) > 0.0:
                auto["home_injury_pts_std"] = float(h_opt["optout_pts_std"])
            if h_opt.get("notes"):
                note_parts.append(f"{home_team} Opt-Outs (-{float(h_opt.get('net_loss_pts', 0.0)):.1f}): {h_opt['notes']}")
        if a_opt:
            a_adj += float(a_opt.get("off_adj_pts", 0.0))
            h_adj += float(a_opt.get("def_allow_pts", 0.0))
            if float(a_opt.get("optout_pts_std", 0.0)) > 0.0:
                auto["away_injury_pts_std"] = float(a_opt["optout_pts_std"])
            if a_opt.get("notes"):
                note_parts.append(f"{away_team} Opt-Outs (-{float(a_opt.get('net_loss_pts', 0.0)):.1f}): {a_opt['notes']}")

        if abs(h_adj) >= 0.25:
            auto["home_score_adj_pts"] = round(h_adj, 2)
        if abs(a_adj) >= 0.25:
            auto["away_score_adj_pts"] = round(a_adj, 2)

        cfb_inj = bundle.get("ncaaf_injuries") or {}
        if cfb_inj.get(home_team) and not h_opt:
            note_parts.append(f"{home_team} Inj: {cfb_inj[home_team]}")
        if cfb_inj.get(away_team) and not a_opt:
            note_parts.append(f"{away_team} Inj: {cfb_inj[away_team]}")

    elif s == "NBA":
        nba_inj = bundle.get("nba_injuries") or {}
        h_inj = nba_inj.get(home_team) or {}
        a_inj = nba_inj.get(away_team) or {}
        h_adj = float(h_inj.get("off_adj_pts", 0.0)) + float(a_inj.get("def_allow_pts", 0.0))
        a_adj = float(a_inj.get("off_adj_pts", 0.0)) + float(h_inj.get("def_allow_pts", 0.0))
        if abs(h_adj) >= 0.25:
            auto["home_score_adj_pts"] = round(h_adj, 2)
        if abs(a_adj) >= 0.25:
            auto["away_score_adj_pts"] = round(a_adj, 2)
        # Pass questionable-player uncertainty variance for stochastic MC (widens distribution when stars are GTD)
        q_std_h = float(h_inj.get("questionable_pts_std", 0.0))
        q_std_a = float(a_inj.get("questionable_pts_std", 0.0))
        if q_std_h > 0.0:
            auto["home_injury_pts_std"] = round(q_std_h, 3)
        if q_std_a > 0.0:
            auto["away_injury_pts_std"] = round(q_std_a, 3)
        if h_inj.get("notes"):
            note_parts.append(f"{home_team} Inj: {h_inj['notes']}")
        if a_inj.get("notes"):
            note_parts.append(f"{away_team} Inj: {a_inj['notes']}")

    elif s == "NHL":
        nhl_g = bundle.get("nhl_goalies") or {}
        confirmed_map = bundle.get("nhl_confirmed_starters") or {}
        hg_info = nhl_g.get(home_team)
        ag_info = nhl_g.get(away_team)
        g_notes: list[str] = []
        if hg_info:
            h_gsax, h_delta_gsax, h_mix, g_label = _resolve_nhl_side_goalie(
                home_team, away_team, home_rest, hg_info, confirmed_map
            )
            auto["home_goalie_mixture"] = h_mix
            if abs(h_delta_gsax) >= 0.03:
                # Positive goalie upgrade lowers away expected goals; backup downgrade raises away expected goals
                auto["away_score_adj_pts"] = round(float(np.clip(-h_delta_gsax, -0.38, 0.38)), 3)
            g_notes.append(f"{home_team}:{g_label} ({h_gsax:+.2f}" + (f", Δ{h_delta_gsax:+.2f})" if abs(h_delta_gsax) >= 0.03 else ")"))
            if hg_info.get("top_goalie_out"):
                g_notes.append(f"{home_team} #1G {hg_info['top_goalie_out']} OUT")
        if ag_info:
            a_gsax, a_delta_gsax, a_mix, g_label = _resolve_nhl_side_goalie(
                away_team, home_team, away_rest, ag_info, confirmed_map
            )
            auto["away_goalie_mixture"] = a_mix
            if abs(a_delta_gsax) >= 0.03:
                auto["home_score_adj_pts"] = round(float(np.clip(-a_delta_gsax, -0.38, 0.38)), 3)
            g_notes.append(f"{away_team}:{g_label} ({a_gsax:+.2f}" + (f", Δ{a_delta_gsax:+.2f})" if abs(a_delta_gsax) >= 0.03 else ")"))
            if ag_info.get("top_goalie_out"):
                g_notes.append(f"{away_team} #1G {ag_info['top_goalie_out']} OUT")
        if g_notes:
            note_parts.append("Goalies: " + " | ".join(g_notes))

    if note_parts:
        auto["notes"] = " | ".join(p for p in note_parts if p)
        auto["auto_intel"] = True

    if manual_override:
        merged = dict(auto)
        merged.update(manual_override)
        if auto.get("notes") and manual_override.get("notes"):
            merged["notes"] = f"{manual_override['notes']} | {auto['notes']}"
        return merged

    return auto


# ---------------------------------------------------------------------------
# 5. Live Neutral-Site Detection (ESPN Public Scoreboard, 100% Free & Keyless)
# ---------------------------------------------------------------------------

ESPN_SCOREBOARD_URLS: dict[str, str] = {
    "NCAAB": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard",
    "NCAAF": "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard",
    "NBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
    "NFL": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
    "NHL": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
}

_NEUTRAL_MEM_CACHE: dict[tuple[str, str], tuple[float, list[list[str]]]] = {}


def fetch_espn_neutral_site_pairs(
    sport: str,
    dates: Any,
    known_teams: Any | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: float = 3600.0,
    timeout: int = 12,
) -> set[tuple[str, frozenset[str]]]:
    """Fetch canonical neutral-site team pairs from ESPN's free public scoreboard API.

    Returns a set of `(YYYY-MM-DD, frozenset({team_a, team_b}))` for games where
    ESPN marks `competitions[0].neutralSite == True`. Safely degrades to an empty
    set on any network or read-only-cache error.
    """
    s = str(sport or "").upper()
    url = ESPN_SCOREBOARD_URLS.get(s)
    if not url:
        return set()

    clean_dates: list[str] = []
    seen_d: set[str] = set()
    for raw_d in (dates or []):
        d_str = str(raw_d or "").strip()[:10]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d_str) and d_str not in seen_d:
            seen_d.add(d_str)
            clean_dates.append(d_str)
    if not clean_dates:
        return set()

    ncaab_matcher = None
    if s == "NCAAB" and known_teams:
        try:
            from betting_analyst.ncaab_data import build_team_matcher

            ncaab_matcher = build_team_matcher(sorted({str(t) for t in known_teams if t}))
        except Exception:
            ncaab_matcher = None

    def _resolve_espn_team(team_obj: dict[str, Any]) -> str | None:
        cands = [
            team_obj.get("location"),
            team_obj.get("shortDisplayName"),
            team_obj.get("displayName"),
            team_obj.get("abbreviation"),
        ]
        if s == "NCAAB":
            if ncaab_matcher is not None:
                from betting_analyst.ncaab_data import resolve_ncaab_team

                for raw_n in cands:
                    if not raw_n:
                        continue
                    hit = resolve_ncaab_team(str(raw_n), ncaab_matcher)
                    if hit:
                        return hit
            return str(cands[0] or cands[2] or "").strip() or None
        if s == "NCAAF":
            abbr = str(team_obj.get("abbreviation") or "").upper().strip()
            if abbr:
                return abbr
            if known_teams:
                from betting_analyst.ncaaf_data import resolve_ncaaf_team

                for raw_n in cands:
                    if raw_n:
                        hit = resolve_ncaaf_team(str(raw_n), known_teams)
                        if hit:
                            return hit
            return None
        for raw_n in cands:
            if not raw_n:
                continue
            code = normalize_team_code(s, str(raw_n))
            if code:
                return code
        return None

    now_ep = time.time()
    out: set[tuple[str, frozenset[str]]] = set()
    for d_str in sorted(clean_dates)[:12]:
        ymd = d_str.replace("-", "")
        mem_key = (s, ymd)
        raw_pairs: list[list[str]] | None = None
        mem_hit = _NEUTRAL_MEM_CACHE.get(mem_key)
        if mem_hit and (now_ep - mem_hit[0]) <= ttl_seconds:
            raw_pairs = mem_hit[1]
        if raw_pairs is None:
            cache_path = Path(cache_dir) / f"espn_neutral_{s.lower()}_{ymd}.json"
            cached = _read_json_cache(cache_path, ttl_seconds=ttl_seconds)
            if isinstance(cached, list):
                raw_pairs = cached
                _NEUTRAL_MEM_CACHE[mem_key] = (now_ep, raw_pairs)
        if raw_pairs is None:
            try:
                params: dict[str, Any] = {"dates": ymd, "limit": 500}
                if s == "NCAAB":
                    params["groups"] = 50
                elif s == "NCAAF":
                    params["groups"] = 80
                resp = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json() or {}
                extracted: list[list[str]] = []
                for ev in payload.get("events") or []:
                    comp = (ev.get("competitions") or [{}])[0]
                    if not bool(comp.get("neutralSite")):
                        continue
                    comps = comp.get("competitors") or []
                    if len(comps) != 2:
                        continue
                    pair_raw: list[str] = []
                    for c in comps:
                        t_obj = c.get("team") or {}
                        pair_raw.append(
                            json.dumps(
                                {
                                    "location": t_obj.get("location"),
                                    "shortDisplayName": t_obj.get("shortDisplayName"),
                                    "displayName": t_obj.get("displayName"),
                                    "abbreviation": t_obj.get("abbreviation"),
                                }
                            )
                        )
                    extracted.append(pair_raw)
                raw_pairs = extracted
                _NEUTRAL_MEM_CACHE[mem_key] = (now_ep, raw_pairs)
                try:
                    cache_path = Path(cache_dir) / f"espn_neutral_{s.lower()}_{ymd}.json"
                    _write_json_cache(cache_path, raw_pairs)
                except Exception:
                    pass
            except Exception:
                continue

        for pair_raw in raw_pairs or []:
            if len(pair_raw) != 2:
                continue
            resolved: list[str] = []
            for item in pair_raw:
                try:
                    t_obj = json.loads(item) if isinstance(item, str) and item.startswith("{") else {"location": item}
                except Exception:
                    t_obj = {"location": str(item)}
                r_name = _resolve_espn_team(t_obj)
                if r_name:
                    resolved.append(r_name)
            if len(resolved) == 2 and resolved[0] != resolved[1]:
                out.add((d_str, frozenset(resolved)))
    return out


def is_neutral_site_game(
    sport: str,
    event_date: str | None,
    away_team: str,
    home_team: str,
    neutral_pairs: set[tuple[str, frozenset[str]]] | None,
) -> bool:
    """Return True if `(event_date, {away_team, home_team})` matches a live ESPN neutral-site game."""
    if not neutral_pairs or not away_team or not home_team:
        return False
    s = str(sport or "").upper()
    a_key = away_team if s in {"NCAAB", "NCAAF"} else (normalize_team_code(s, away_team) or away_team)
    h_key = home_team if s in {"NCAAB", "NCAAF"} else (normalize_team_code(s, home_team) or home_team)
    pair = frozenset({a_key, h_key})
    d_str = str(event_date or "").strip()[:10]
    if (d_str, pair) in neutral_pairs:
        return True
    # Allow ±1 day tolerance for late-night tipoffs crossing UTC midnight
    try:
        dt = pd.Timestamp(d_str)
        for delta in (-1, 1):
            alt_d = (dt + pd.Timedelta(days=delta)).strftime("%Y-%m-%d")
            if (alt_d, pair) in neutral_pairs:
                return True
    except Exception:
        pass
    return False
