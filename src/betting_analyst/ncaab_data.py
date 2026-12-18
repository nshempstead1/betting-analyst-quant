"""NCAAB (Men's D1 College Basketball) Real Historical Data & KenPom-Equivalent Feature Pipeline.

Pulls multi-season Division I game logs & boxscores from BartTorvik's public `super_sked.csv`
(360+ D1 teams, exact possessions/tempo, Four Factors, conference matchups, neutral-site flags)
and builds strictly leak-free pre-game chronological features:
  - Opponent-adjusted KenPom-style Ridge ORtg, DRtg & Pace (long multi-season cross-conf graph)
  - Conference Power Ratings (non-conference Ridge strength across all ~32 D1 conferences)
  - Strength of Schedule (SOS: pre-game mean opponent Elo & AdjNet)
  - Pythagorean Luck Index (actual win% minus 11.5-exponent expected win%)
  - Margin-of-victory Dynamic Elo (with conference-anchored season regression)
  - Multi-horizon EWMA Four Factors (eFG%, TOV%, ORB%, FTr) & 3P% defense luck regression
  - Optional local KenPom CSV merge hook (`data/kenpom_ratings.csv`) for future subscription use
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests

from betting_analyst.stage3_ingest import (
    DEFAULT_CACHE_DIR,
    _compute_post_final_team_snapshots,
    _compute_team_ewma_features,
    _merge_home_away_features,
    _save_latest_state_json,
)
from betting_analyst.stage4_sports.ratings import (
    DynamicEloEngine,
    GameScoreObs,
    SportEloConfig,
    fit_ridge_efficiency,
)

# Common Polymarket US / broadcast name -> BartTorvik canonical D1 team name
NCAAB_TEAM_ALIASES: dict[str, str] = {
    "uml": "UMass Lowell",
    "umass lowell": "UMass Lowell",
    "umass lowell river hawks": "UMass Lowell",
    "umass": "Massachusetts",
    "uconn": "Connecticut",
    "connecticut huskies": "Connecticut",
    "unc": "North Carolina",
    "pitt": "Pittsburgh",
    "ole miss": "Mississippi",
    "eiu": "Eastern Illinois",
    "kansas city": "UMKC",
    "umkc": "UMKC",
    "ga tech": "Georgia Tech",
    "ga. tech": "Georgia Tech",
    "georgia tech": "Georgia Tech",
    "ut martin": "Tennessee Martin",
    "tenn martin": "Tennessee Martin",
    "tenn-martin": "Tennessee Martin",
    "tennessee martin": "Tennessee Martin",
    "n colorado": "Northern Colorado",
    "northern colorado": "Northern Colorado",
    "uca": "Central Arkansas",
    "central arkansas": "Central Arkansas",
    "omaha": "Nebraska Omaha",
    "nebraska omaha": "Nebraska Omaha",
    "east texas a&m": "East Texas A&M",
    "texas a&m commerce": "East Texas A&M",
    "csun": "Cal St. Northridge",
    "siue": "SIU Edwardsville",
    "lsu new orleans": "New Orleans",
    "the citadel": "The Citadel",
    "citadel": "The Citadel",
    "western michigan": "Western Michigan",
    "north alabama": "North Alabama",
    "purdue fort wayne": "Purdue Fort Wayne",
    "queens": "Queens University",
    "stephen f austin": "Stephen F. Austin",
    "stephen f. austin": "Stephen F. Austin",
    "prairie view": "Prairie View A&M",
    "prairie view a&m": "Prairie View A&M",
    "south florida": "South Florida",
    "coastal carolina": "Coastal Carolina",
    "east carolina": "East Carolina",
    "smu": "SMU",
    "tcu": "TCU",
    "ucf": "UCF",
    "unlv": "UNLV",
    "utep": "UTEP",
    "utsa": "UTSA",
    "vcu": "VCU",
    "byu": "BYU",
    "lsu": "LSU",
    "usc": "USC",
    "ucla": "UCLA",
    "uab": "UAB",
    "uic": "Illinois Chicago",
    "ut arlington": "UT Arlington",
    "sam houston": "Sam Houston St.",
    "sam houston state": "Sam Houston St.",
    "washington state": "Washington St.",
    "weber state": "Weber St.",
    "michigan state": "Michigan St.",
    "ohio state": "Ohio St.",
    "penn state": "Penn St.",
    "iowa state": "Iowa St.",
    "kansas state": "Kansas St.",
    "oklahoma state": "Oklahoma St.",
    "oregon state": "Oregon St.",
    "ore. state": "Oregon St.",
    "tennessee state": "Tennessee St.",
    "tenn. state": "Tennessee St.",
    "arizona state": "Arizona St.",
    "florida state": "Florida St.",
    "mississippi state": "Mississippi St.",
    "colorado state": "Colorado St.",
    "san diego state": "San Diego St.",
    "utah state": "Utah St.",
    "boise state": "Boise St.",
    "fresno state": "Fresno St.",
    "wichita state": "Wichita St.",
    "georgia state": "Georgia St.",
    "appalachian state": "App St.",
    "nc state": "N.C. State",
    "north carolina state": "N.C. State",
    "nm state": "New Mexico St.",
    "new mexico state": "New Mexico St.",
    "saint marys": "Saint Mary's",
    "st johns": "St. John's",
    "saint johns": "St. John's",
    "miami fl": "Miami",
    "miami (fl)": "Miami",
    "miami oh": "Miami OH",
    "loyola chicago": "Loyola Chicago",
    "cal baptist": "Cal Baptist",
    "california baptist": "Cal Baptist",
    "texas a&m": "Texas A&M",
    "texas am": "Texas A&M",
    "south carolina state": "South Carolina St.",
    "east tennessee state": "East Tennessee St.",
    "middle tennessee": "Middle Tennessee",
    "kent state": "Kent St.",
    "ball state": "Ball St.",
    "wright state": "Wright St.",
    "cleveland state": "Cleveland St.",
    "morehead state": "Morehead St.",
    "murray state": "Murray St.",
    "illinois state": "Illinois St.",
    "indiana state": "Indiana St.",
    "missouri state": "Missouri St.",
    "sacred heart": "Sacred Heart",
    "west virginia": "West Virginia",
    "georgia southern": "Georgia Southern",
    "wofford": "Wofford",
    "denver": "Denver",
    "nau": "Northern Arizona",
    "northern arizona": "Northern Arizona",
    "fsu": "Florida St.",
    "louisiana-monroe": "UL Monroe",
    "louisiana monroe": "UL Monroe",
    "ulm": "UL Monroe",
    "liu": "Long Island University",
    "liu brooklyn": "Long Island University",
    "long island": "Long Island University",
    # KenPom <-> ESPN/BartTorvik disambiguation & missing D1 aliases
    "grambling st": "Grambling",
    "grambling st.": "Grambling",
    "grambling state": "Grambling",
    "texas a&m corpus chris": "Texas A&M-Corpus Christi",
    "texas a&m corpus christi": "Texas A&M-Corpus Christi",
    "texas a&m-corpus christi": "Texas A&M-Corpus Christi",
    "usc upstate": "South Carolina Upstate",
    "south carolina upstate": "South Carolina Upstate",
    "penn": "Pennsylvania",
    "penn quakers": "Pennsylvania",
    "pennsylvania": "Pennsylvania",
    "albany": "UAlbany",
    "ualbany": "UAlbany",
    "american": "American University",
    "american university": "American University",
    "app st": "App St.",
    "app state": "App St.",
    "appalachian st": "App St.",
    "appalachian st.": "App St.",
    "fiu": "Florida International",
    "florida international": "Florida International",
    "hawaii": "Hawai'i",
    "hawai'i": "Hawai'i",
    "iu indy": "IU Indianapolis",
    "iupui": "IU Indianapolis",
    "iu indianapolis": "IU Indianapolis",
    "loyola md": "Loyola Maryland",
    "loyola (md)": "Loyola Maryland",
    "loyola maryland": "Loyola Maryland",
    "queens university": "Queens University",
    "queens (nc)": "Queens University",
    "san jose st": "San José St.",
    "san jose st.": "San José St.",
    "san jose state": "San José St.",
    "seattle": "Seattle U",
    "seattle u": "Seattle U",
    "seattle university": "Seattle U",
    "southeastern louisiana": "SE Louisiana",
    "se louisiana": "SE Louisiana",
}


def _norm_key(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip()
    s = s.replace("'", "").replace("’", "")
    s = s.replace("&", "and")
    s = re.sub(r"\bstate\b", "st", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def build_team_matcher(known_teams: Sequence[str]) -> dict[str, str]:
    """Build normalized lookup dictionary from arbitrary sportsbook/KenPom names to canonical D1 names."""
    lookup: dict[str, str] = {}
    for t in known_teams:
        lookup[t.lower().strip()] = t
        lookup[_norm_key(t)] = t

    known_set = set(known_teams)
    # Register explicit aliases BEFORE dropping "st" so e.g. "Penn" -> "Pennsylvania" (not "Penn St.")
    for alias, canon in NCAAB_TEAM_ALIASES.items():
        target = None
        if canon in known_set:
            target = canon
        elif _norm_key(canon) in lookup:
            target = lookup[_norm_key(canon)]
        elif _norm_key(alias) in lookup:
            # Handle caches using the alternate spelling (e.g. "Queens" vs "Queens University", "Appalachian St." vs "App St.")
            target = lookup[_norm_key(alias)]
        if target is not None:
            lookup[alias.lower().strip()] = target
            lookup[_norm_key(alias)] = target
            if canon not in known_set:
                lookup.setdefault(canon.lower().strip(), target)
                lookup.setdefault(_norm_key(canon), target)

    # Secondary fallback: "Sam Houston" -> "Sam Houston St." ONLY when the base name isn't already another school
    for t in known_teams:
        no_st = re.sub(r"\bst\b", "", _norm_key(t)).strip()
        if no_st and no_st not in lookup:
            lookup[no_st] = t
    return lookup


def resolve_ncaab_team(raw_name: str, matcher: dict[str, str], *, allow_prefix: bool = True) -> str | None:
    """Resolve a Polymarket US / broadcast / KenPom team name to the canonical D1 team name in cache."""
    raw_low = raw_name.lower().strip()
    if raw_low in matcher:
        return matcher[raw_low]
    nk = _norm_key(raw_name)
    if nk in matcher:
        return matcher[nk]
    if allow_prefix:
        words = nk.split()
        for cut in range(len(words) - 1, 0, -1):
            prefix = " ".join(words[:cut])
            if prefix in matcher:
                return matcher[prefix]
    return None


def _parse_bt_date(date_str: str) -> str | None:
    parts = date_str.strip().split("/")
    if len(parts) != 3:
        return None
    try:
        m, d, y = int(parts[0]), int(parts[1]), int(parts[2])
        year = 2000 + y if y < 100 else y
        return f"{year:04d}-{m:02d}-{d:02d}"
    except ValueError:
        return None


def _parse_conferences(conf_str: str) -> tuple[str, str]:
    """Parse BartTorvik col[2] like 'BW at B12', 'ACC vs. BE', or 'SEC' into (away_conf, home_conf)."""
    s = conf_str.strip()
    for sep in (" at ", " vs. ", " vs "):
        if sep in s:
            a, h = s.split(sep, 1)
            return a.strip(), h.strip()
    return s, s


def fetch_raw_ncaab_season(season: int, timeout: int = 25) -> list[dict[str, Any]]:
    """Fetch completed D1-vs-D1 NCAAB games + boxscores + conferences (BartTorvik with SportsDataverse+ESPN fallback)."""
    url = f"https://barttorvik.com/{season}_super_sked.csv"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
        resp.raise_for_status()
    except Exception as exc:
        print(
            f"[NCAAB Fallback] BartTorvik {season} unavailable ({exc}); "
            "using SportsDataverse ESPN + live ESPN scoreboard gap-fill."
        )
        return fetch_raw_ncaab_season_sdv(season, timeout=max(timeout, 35))

    games: list[dict[str, Any]] = []
    reader = csv.reader(io.StringIO(resp.text))
    for row in reader:
        if len(row) < 54:
            continue
        if row[6].strip() == "99" or "D2" in row[2] or "NAIA" in row[2]:
            continue
        if row[23].strip() != "1":
            continue
        iso_date = _parse_bt_date(row[1])
        if not iso_date:
            continue
        try:
            away_score = float(row[27])
            home_score = float(row[28])
            tempo = float(row[25])
        except (TypeError, ValueError):
            continue
        if away_score <= 0 or home_score <= 0 or tempo < 45.0 or tempo > 110.0:
            continue

        away_team = row[8].strip()
        home_team = row[14].strip()
        if not away_team or not home_team:
            continue

        away_conf, home_conf = _parse_conferences(row[2])
        neutral = 1 if row[7].strip() == "1" else 0

        a_fgm = a_fga = a_3pm = a_3pa = a_ftm = a_fta = a_orb = a_drb = a_tov = np.nan
        h_fgm = h_fga = h_3pm = h_3pa = h_ftm = h_fta = h_orb = h_drb = h_tov = np.nan
        raw_box = row[50].strip()
        if raw_box.startswith("["):
            try:
                box = ast.literal_eval(raw_box)
                if isinstance(box, list) and len(box) >= 35:
                    a_fgm, a_fga, a_3pm, a_3pa = float(box[4]), float(box[5]), float(box[6]), float(box[7])
                    a_ftm, a_fta, a_orb, a_drb = float(box[8]), float(box[9]), float(box[10]), float(box[11])
                    a_tov = float(box[16])
                    h_fgm, h_fga, h_3pm, h_3pa = float(box[19]), float(box[20]), float(box[21]), float(box[22])
                    h_ftm, h_fta, h_orb, h_drb = float(box[23]), float(box[24]), float(box[25]), float(box[26])
                    h_tov = float(box[31])
            except Exception:
                pass

        # True pre-game BartTorvik win probability (col[53], NEVER overwritten by final result; benchmark only!)
        bt_pre_home_prob = np.nan
        try:
            if row[53].strip() != "":
                val = float(row[53])
                if 0.001 <= val <= 0.999:
                    bt_pre_home_prob = val
        except ValueError:
            pass

        games.append(
            {
                "game_id": f"{season}_{row[0].strip()}",
                "season": season,
                "game_date": iso_date,
                "away_team": away_team,
                "home_team": home_team,
                "away_conf": away_conf,
                "home_conf": home_conf,
                "away_score": away_score,
                "home_score": home_score,
                "home_win": int(home_score > away_score),
                "margin_home": home_score - away_score,
                "total_points": home_score + away_score,
                "actual_pace": tempo,
                "neutral_site": neutral,
                "bt_public_home_prob": bt_pre_home_prob,
                "a_fgm": a_fgm, "a_fga": a_fga, "a_3pm": a_3pm, "a_3pa": a_3pa,
                "a_ftm": a_ftm, "a_fta": a_fta, "a_orb": a_orb, "a_drb": a_drb, "a_tov": a_tov,
                "h_fgm": h_fgm, "h_fga": h_fga, "h_3pm": h_3pm, "h_3pa": h_3pa,
                "h_ftm": h_ftm, "h_fta": h_fta, "h_orb": h_orb, "h_drb": h_drb, "h_tov": h_tov,
            }
        )
    return games


def _canonicalize_sdv_team(name: str) -> str:
    raw = str(name or "").strip()
    if not raw:
        return ""
    low = raw.lower()
    if low in NCAAB_TEAM_ALIASES:
        return NCAAB_TEAM_ALIASES[low]
    nk = _norm_key(raw)
    if nk in NCAAB_TEAM_ALIASES:
        return NCAAB_TEAM_ALIASES[nk]
    # Convert trailing "State" -> "St." to match BartTorvik/KenPom conventions
    if raw.endswith(" State"):
        return raw[:-6] + " St."
    return raw


def fetch_raw_ncaab_season_sdv(season: int, timeout: int = 35) -> list[dict[str, Any]]:
    """Fallback D1 NCAAB boxscore fetcher via public SportsDataverse ESPN parquet releases.

    Never blocked by BartTorvik CloudFront 403 on datacenter/VPS IPs. Returns the exact same
    per-game boxscore schema as `fetch_raw_ncaab_season`.
    """
    import polars as pl

    url = (
        "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
        f"espn_mens_college_basketball_team_boxscores/team_box_{season}.parquet"
    )
    resp = requests.get(url, headers={"User-Agent": "betting-analyst-quant/1.0"}, timeout=timeout)
    resp.raise_for_status()
    pl_df = pl.read_parquet(io.BytesIO(resp.content))
    pdf = pd.DataFrame(pl_df.to_dicts())
    if pdf.empty:
        return []

    # Filter out non-D1 exhibition/NAIA opponents (D1 teams play >=6 games in prior seasons, >=4 in current)
    pdf["canon_team"] = pdf["team_location"].astype(str).map(_canonicalize_sdv_team)
    min_gp = 4 if season >= 2027 else 8
    gp_counts = pdf.groupby("canon_team")["game_id"].nunique()
    d1_teams = set(gp_counts[gp_counts >= min_gp].index)

    home_df = pdf[pdf["team_home_away"].astype(str).str.lower() == "home"].copy()
    away_df = pdf[pdf["team_home_away"].astype(str).str.lower() == "away"].copy()
    merged = home_df.merge(away_df, on="game_id", suffixes=("_h", "_a"))

    def _f(row: Any, col: str, default: float = np.nan) -> float:
        val = row.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    # Download matching ESPN schedule parquet for real neutral_site flags & all 33 D1 conference IDs!
    sched_meta: dict[str, tuple[int, str, str]] = {}
    team_conf_fallback: dict[str, str] = {}
    try:
        sched_url = (
            "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
            f"espn_mens_college_basketball_schedules/mbb_schedule_{season}.parquet"
        )
        s_resp = requests.get(sched_url, headers={"User-Agent": "betting-analyst-quant/1.0"}, timeout=timeout)
        if s_resp.status_code == 200:
            sdf = pl.read_parquet(io.BytesIO(s_resp.content))
            keep_c = [c for c in ("game_id", "neutral_site", "home_conference_id", "away_conference_id", "home_location", "away_location") if c in sdf.columns]

            def _safe_conf(raw_v: Any) -> str:
                if raw_v is None:
                    return ""
                try:
                    fv = float(raw_v)
                    return f"CONF_{int(fv)}" if math.isfinite(fv) else ""
                except (TypeError, ValueError):
                    return ""

            for srow in sdf.select(keep_c).to_dicts():
                gid_s = str(srow.get("game_id") or "")
                ns_v = 1 if bool(srow.get("neutral_site", False)) else 0
                hc_s = _safe_conf(srow.get("home_conference_id"))
                ac_s = _safe_conf(srow.get("away_conference_id"))
                if gid_s:
                    sched_meta[gid_s] = (ns_v, hc_s, ac_s)
                if hc_s and srow.get("home_location"):
                    team_conf_fallback[_canonicalize_sdv_team(str(srow["home_location"]))] = hc_s
                if ac_s and srow.get("away_location"):
                    team_conf_fallback[_canonicalize_sdv_team(str(srow["away_location"]))] = ac_s
    except Exception:
        pass

    games: list[dict[str, Any]] = []
    for row in merged.to_dict("records"):
        home_team = str(row.get("canon_team_h") or "").strip()
        away_team = str(row.get("canon_team_a") or "").strip()
        if not home_team or not away_team or home_team == away_team:
            continue
        if home_team not in d1_teams or away_team not in d1_teams:
            continue
        iso_date = str(row.get("game_date_h") or "")[:10]
        if len(iso_date) != 10:
            continue

        home_score = _f(row, "team_score_h", 0.0)
        away_score = _f(row, "team_score_a", 0.0)
        if home_score <= 0 or away_score <= 0:
            continue

        h_fgm = _f(row, "field_goals_made_h")
        h_fga = _f(row, "field_goals_attempted_h")
        h_3pm = _f(row, "three_point_field_goals_made_h")
        h_3pa = _f(row, "three_point_field_goals_attempted_h")
        h_ftm = _f(row, "free_throws_made_h")
        h_fta = _f(row, "free_throws_attempted_h")
        h_orb = _f(row, "offensive_rebounds_h")
        h_drb = _f(row, "defensive_rebounds_h")
        h_tov = _f(row, "total_turnovers_h", _f(row, "turnovers_h"))

        a_fgm = _f(row, "field_goals_made_a")
        a_fga = _f(row, "field_goals_attempted_a")
        a_3pm = _f(row, "three_point_field_goals_made_a")
        a_3pa = _f(row, "three_point_field_goals_attempted_a")
        a_ftm = _f(row, "free_throws_made_a")
        a_fta = _f(row, "free_throws_attempted_a")
        a_orb = _f(row, "offensive_rebounds_a")
        a_drb = _f(row, "defensive_rebounds_a")
        a_tov = _f(row, "total_turnovers_a", _f(row, "turnovers_a"))

        # Exact Dean Oliver possession formula (falling back to sc_poss if available)
        poss_vals: list[float] = []
        for fga_v, orb_v, tov_v, fta_v, sc_v in (
            (h_fga, h_orb, h_tov, h_fta, _f(row, "sc_poss_h")),
            (a_fga, a_orb, a_tov, a_fta, _f(row, "sc_poss_a")),
        ):
            if not any(np.isnan(v) for v in (fga_v, orb_v, tov_v, fta_v)):
                p_est = fga_v - orb_v + tov_v + 0.44 * fta_v
                if 45.0 <= p_est <= 110.0:
                    poss_vals.append(p_est)
                    continue
            if not np.isnan(sc_v) and 45.0 <= sc_v <= 110.0:
                poss_vals.append(sc_v)
        tempo = float(np.mean(poss_vals)) if poss_vals else 68.0

        raw_gid = str(row["game_id"])
        ns_flag, hc_id, ac_id = sched_meta.get(raw_gid, (0, "", ""))
        home_conf = hc_id or team_conf_fallback.get(home_team, "D1")
        away_conf = ac_id or team_conf_fallback.get(away_team, "D1")

        games.append(
            {
                "game_id": f"{season}_espn_{raw_gid}",
                "season": season,
                "game_date": iso_date,
                "away_team": away_team,
                "home_team": home_team,
                "away_conf": away_conf,
                "home_conf": home_conf,
                "away_score": away_score,
                "home_score": home_score,
                "home_win": int(home_score > away_score),
                "margin_home": home_score - away_score,
                "total_points": home_score + away_score,
                "actual_pace": round(tempo, 2),
                "neutral_site": ns_flag,
                "bt_public_home_prob": np.nan,
                "a_fgm": a_fgm, "a_fga": a_fga, "a_3pm": a_3pm, "a_3pa": a_3pa,
                "a_ftm": a_ftm, "a_fta": a_fta, "a_orb": a_orb, "a_drb": a_drb, "a_tov": a_tov,
                "h_fgm": h_fgm, "h_fga": h_fga, "h_3pm": h_3pm, "h_3pa": h_3pa,
                "h_ftm": h_ftm, "h_fta": h_fta, "h_orb": h_orb, "h_drb": h_drb, "h_tov": h_tov,
            }
        )

    # Supplement current season with ESPN live D1 scoreboard + boxscores for the last 4 days
    # so recent completed games never lag behind SportsDataverse nightly parquet releases.
    now_utc = datetime.now(timezone.utc)
    cur_ncaab_season = now_utc.year + 1 if now_utc.month >= 10 else now_utc.year
    if season == cur_ncaab_season:
        seen_raw_gids = {str(r.get("game_id") or "") for r in merged.to_dict("records")}
        gap_games = _fetch_espn_ncaab_recent_gap_games(
            season=season,
            d1_teams=d1_teams,
            seen_raw_gids=seen_raw_gids,
            team_conf_fallback=team_conf_fallback,
            days_back=4,
            timeout=min(timeout, 12),
        )
        if gap_games:
            games.extend(gap_games)
            print(f"[NCAAB ESPN Live Gap-Fill] Appended {len(gap_games)} recent completed D1 games for season {season}.")
    return games


def _parse_espn_made_att(val: Any) -> tuple[float, float]:
    """Parse ESPN '27-66' boxscore string into (made, attempted)."""
    s = str(val or "").strip()
    if "-" not in s:
        return np.nan, np.nan
    parts = s.split("-", 1)
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return np.nan, np.nan


def _fetch_espn_ncaab_recent_gap_games(
    season: int,
    d1_teams: set[str],
    seen_raw_gids: set[str],
    team_conf_fallback: dict[str, str],
    days_back: int = 4,
    timeout: int = 12,
) -> list[dict[str, Any]]:
    """Fetch completed D1 NCAAB games from the last `days_back` days via ESPN live scoreboard + summary API."""
    now_utc = datetime.now(timezone.utc)
    pending_events: list[dict[str, Any]] = []
    seen_local: set[str] = set(seen_raw_gids)

    for delta in range(days_back + 1):
        day_dt = now_utc - timedelta(days=delta)
        ymd = day_dt.strftime("%Y%m%d")
        iso_default = day_dt.strftime("%Y-%m-%d")
        url = (
            "https://site.api.espn.com/apis/site/v2/sports/basketball/"
            f"mens-college-basketball/scoreboard?dates={ymd}&groups=50&limit=500"
        )
        try:
            resp = requests.get(url, headers={"User-Agent": "betting-analyst-quant/1.0"}, timeout=timeout)
            if resp.status_code != 200:
                continue
            data = resp.json() or {}
        except Exception:
            continue

        for ev in data.get("events") or []:
            eid = str(ev.get("id") or "").strip()
            if not eid or eid in seen_local:
                continue
            status_type = ((ev.get("status") or {}).get("type") or {})
            if not bool(status_type.get("completed", False)):
                continue
            comp = (ev.get("competitions") or [{}])[0]
            competitors = comp.get("competitors") or []
            h_rec = next((c for c in competitors if c.get("homeAway") == "home"), None)
            a_rec = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not h_rec or not a_rec:
                continue

            h_loc = str((h_rec.get("team") or {}).get("location") or (h_rec.get("team") or {}).get("displayName") or "")
            a_loc = str((a_rec.get("team") or {}).get("location") or (a_rec.get("team") or {}).get("displayName") or "")
            home_team = _canonicalize_sdv_team(h_loc)
            away_team = _canonicalize_sdv_team(a_loc)
            if not home_team or not away_team or home_team == away_team:
                continue
            if home_team not in d1_teams or away_team not in d1_teams:
                continue

            try:
                home_score = float(h_rec.get("score") or 0.0)
                away_score = float(a_rec.get("score") or 0.0)
            except (TypeError, ValueError):
                continue
            if home_score <= 0 or away_score <= 0:
                continue

            # Convert UTC tip time to US Eastern game date so late-night West Coast games land on the right date
            raw_dt = str(ev.get("date") or "")
            iso_date = iso_default
            if len(raw_dt) >= 16:
                try:
                    dt_utc = datetime.fromisoformat(raw_dt.replace("Z", "+00:00"))
                    iso_date = (dt_utc - timedelta(hours=5)).strftime("%Y-%m-%d")
                except ValueError:
                    iso_date = raw_dt[:10]

            h_cid = (h_rec.get("team") or {}).get("conferenceId")
            a_cid = (a_rec.get("team") or {}).get("conferenceId")
            home_conf = f"CONF_{int(h_cid)}" if str(h_cid or "").isdigit() else team_conf_fallback.get(home_team, "D1")
            away_conf = f"CONF_{int(a_cid)}" if str(a_cid or "").isdigit() else team_conf_fallback.get(away_team, "D1")
            seen_local.add(eid)
            pending_events.append(
                {
                    "eid": eid,
                    "iso_date": iso_date,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_conf": home_conf,
                    "away_conf": away_conf,
                    "home_score": home_score,
                    "away_score": away_score,
                    "neutral_site": 1 if bool(comp.get("neutralSite", False)) else 0,
                }
            )

    if not pending_events:
        return []

    def _hydrate_event(item: dict[str, Any]) -> dict[str, Any]:
        h_fgm = h_fga = h_3pm = h_3pa = h_ftm = h_fta = h_orb = h_drb = h_tov = np.nan
        a_fgm = a_fga = a_3pm = a_3pa = a_ftm = a_fta = a_orb = a_drb = a_tov = np.nan
        try:
            s_url = (
                "https://site.api.espn.com/apis/site/v2/sports/basketball/"
                f"mens-college-basketball/summary?event={item['eid']}"
            )
            s_resp = requests.get(s_url, headers={"User-Agent": "betting-analyst-quant/1.0"}, timeout=timeout)
            if s_resp.status_code == 200:
                s_data = s_resp.json() or {}
                for t in ((s_data.get("boxscore") or {}).get("teams") or []):
                    ha = str(t.get("homeAway") or "").lower()
                    st = {str(x.get("name") or ""): x.get("displayValue") for x in (t.get("statistics") or [])}
                    fgm, fga = _parse_espn_made_att(st.get("fieldGoalsMade-fieldGoalsAttempted"))
                    tpm, tpa = _parse_espn_made_att(st.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
                    ftm, fta = _parse_espn_made_att(st.get("freeThrowsMade-freeThrowsAttempted"))
                    def _sf(k: str) -> float:
                        v = st.get(k)
                        try:
                            return float(v) if v is not None else np.nan
                        except ValueError:
                            return np.nan
                    orb = _sf("offensiveRebounds")
                    drb = _sf("defensiveRebounds")
                    tov = _sf("totalTurnovers")
                    if np.isnan(tov):
                        tov = _sf("turnovers")
                    if ha == "home":
                        h_fgm, h_fga, h_3pm, h_3pa, h_ftm, h_fta, h_orb, h_drb, h_tov = (
                            fgm, fga, tpm, tpa, ftm, fta, orb, drb, tov
                        )
                    elif ha == "away":
                        a_fgm, a_fga, a_3pm, a_3pa, a_ftm, a_fta, a_orb, a_drb, a_tov = (
                            fgm, fga, tpm, tpa, ftm, fta, orb, drb, tov
                        )
        except Exception:
            pass

        poss_vals: list[float] = []
        for fga_v, orb_v, tov_v, fta_v in ((h_fga, h_orb, h_tov, h_fta), (a_fga, a_orb, a_tov, a_fta)):
            if not any(np.isnan(v) for v in (fga_v, orb_v, tov_v, fta_v)):
                p_est = fga_v - orb_v + tov_v + 0.44 * fta_v
                if 45.0 <= p_est <= 110.0:
                    poss_vals.append(p_est)
        tempo = float(np.mean(poss_vals)) if poss_vals else 68.0
        return {
            "game_id": f"{season}_espn_{item['eid']}",
            "season": season,
            "game_date": item["iso_date"],
            "away_team": item["away_team"],
            "home_team": item["home_team"],
            "away_conf": item["away_conf"],
            "home_conf": item["home_conf"],
            "away_score": item["away_score"],
            "home_score": item["home_score"],
            "home_win": int(item["home_score"] > item["away_score"]),
            "margin_home": item["home_score"] - item["away_score"],
            "total_points": item["home_score"] + item["away_score"],
            "actual_pace": round(tempo, 2),
            "neutral_site": item["neutral_site"],
            "bt_public_home_prob": np.nan,
            "a_fgm": a_fgm, "a_fga": a_fga, "a_3pm": a_3pm, "a_3pa": a_3pa,
            "a_ftm": a_ftm, "a_fta": a_fta, "a_orb": a_orb, "a_drb": a_drb, "a_tov": a_tov,
            "h_fgm": h_fgm, "h_fga": h_fga, "h_3pm": h_3pm, "h_3pa": h_3pa,
            "h_ftm": h_ftm, "h_fta": h_fta, "h_orb": h_orb, "h_drb": h_drb, "h_tov": h_tov,
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(_hydrate_event, pending_events))


# High-altitude D1 home venues (>= 3,700 ft elevation) with empirically elevated NCAAB HCA
HIGH_ALTITUDE_NCAAB_TEAMS: frozenset[str] = frozenset(
    {
        "Air Force",
        "BYU",
        "Colorado",
        "Colorado St.",
        "Denver",
        "Idaho St.",
        "Montana",
        "Montana St.",
        "New Mexico",
        "New Mexico St.",
        "Northern Arizona",
        "Northern Colorado",
        "Utah",
        "Utah St.",
        "Utah Tech",
        "Utah Valley",
        "UTEP",
        "Weber St.",
        "Wyoming",
    }
)


def _damp_blowout_pair(h_val: float, a_val: float, cap: float, scale: float = 10.0) -> tuple[float, float]:
    """Huber-style soft cap on extreme garbage-time differentials while preserving game sum/total."""
    diff = h_val - a_val
    abs_d = abs(diff)
    if abs_d <= cap:
        return h_val, a_val
    damped = math.copysign(cap + scale * math.log1p((abs_d - cap) / scale), diff)
    tot = h_val + a_val
    return 0.5 * (tot + damped), 0.5 * (tot - damped)


def _reweight_by_season(
    hist: Sequence[tuple[int, GameScoreObs]],
    cur_season: int,
    prior_season_weight: float = 0.22,
) -> list[GameScoreObs]:
    """Down-weight prior-season observations across transfer-portal season boundaries."""
    out: list[GameScoreObs] = []
    for s, g in hist:
        age_s = max(0, cur_season - s)
        mult = 1.0 if age_s == 0 else (prior_season_weight ** age_s)
        out.append(
            GameScoreObs(
                home_team=g.home_team,
                away_team=g.away_team,
                home_score=g.home_score,
                away_score=g.away_score,
                neutral_site=g.neutral_site,
                weight=max(0.02, g.weight * mult),
            )
        )
    return out


def load_optional_ncaab_roster_priors(
    csv_path: str | Path | None = None,
    known_teams: Sequence[str] | None = None,
) -> dict[tuple[int, str], dict[str, float]]:
    """Load strictly preseason CBBD roster continuity/transfer/height/experience priors.

    File format (`data/cache/ncaab_roster_priors.csv`, gitignored, built strictly from
    preseason rosters + prior-season finished games, `available_at_ts = {season-1}-10-15`):
      season, team, returning_share, transfer_in_share, transfer_in_quality, avg_height, avg_exp
    Returns dict keyed by `(int(season), canonical_team_name)`.
    """
    p = Path(csv_path) if csv_path is not None else (DEFAULT_CACHE_DIR / "ncaab_roster_priors.csv")
    if not p.exists():
        return {}
    try:
        rdf = pd.read_csv(p)
    except Exception:
        return {}
    if rdf.empty or not {"season", "team"}.issubset(rdf.columns):
        return {}

    matcher = build_team_matcher(known_teams) if known_teams else None
    out: dict[tuple[int, str], dict[str, float]] = {}
    for row in rdf.to_dict(orient="records"):
        try:
            seas = int(row["season"])
        except Exception:
            continue
        raw_t = str(row["team"]).strip()
        if not raw_t:
            continue
        canon = raw_t
        if matcher is not None:
            hit = resolve_ncaab_team(raw_t, matcher, allow_prefix=False)
            if hit:
                canon = hit
        rec: dict[str, float] = {}
        for col in ("returning_share", "transfer_in_share", "transfer_in_quality", "avg_height", "avg_exp"):
            val = pd.to_numeric(row.get(col), errors="coerce")
            rec[col] = float(val) if pd.notna(val) else float("nan")
        out[(seas, canon)] = rec
    return out


def compute_ncaab_closeness_weight(
    h_elo_pre: float,
    a_elo_pre: float,
    home_adv_elo: float,
    elo_to_points: float,
    actual_margin_home: float,
    neutral_site: bool,
) -> float:
    """KenPom v2.0 expected+actual closeness game weight (strictly causal per completed game)."""
    hca_e = 0.0 if neutral_site else home_adv_elo
    exp_m = abs(((h_elo_pre + hca_e) - a_elo_pre) / max(1.0, elo_to_points))
    act_m = abs(float(actual_margin_home))
    w_close = 1.0 / (1.0 + (exp_m / 16.0) ** 2 + (act_m / 24.0) ** 2)
    return float(0.25 + 0.75 * w_close)


def compute_ncaab_roster_prior_profile(
    team: str,
    season: int,
    conf_rtg: float,
    prior_season_net: dict[str, float],
    roster_priors: dict[tuple[int, str], dict[str, float]],
    cur_season_gp: int,
    prior_decay_k: float = 11.0,
) -> tuple[float, float, float, float]:
    """Return `(decayed_prior_em, returning_share, avg_height, avg_exp)` strictly pre-game."""
    prev_em = float(prior_season_net.get(team, 0.0))
    rp = roster_priors.get((season, team))
    if rp is not None:
        ret = float(rp["returning_share"]) if not math.isnan(rp.get("returning_share", float("nan"))) else 0.45
        xfr_s = float(rp["transfer_in_share"]) if not math.isnan(rp.get("transfer_in_share", float("nan"))) else 0.15
        xfr_q_raw = rp.get("transfer_in_quality", float("nan"))
        xfr_q = float(xfr_q_raw) if not math.isnan(xfr_q_raw) else conf_rtg
        avg_h = float(rp["avg_height"]) if not math.isnan(rp.get("avg_height", float("nan"))) else 77.2
        avg_e = float(rp["avg_exp"]) if not math.isnan(rp.get("avg_exp", float("nan"))) else 1.5
        carry_w = 0.30 + 0.55 * ret
        xfr_w = 0.35 * xfr_s
        dyn_prior = carry_w * prev_em + xfr_w * xfr_q + (1.0 - min(0.85, carry_w + xfr_w)) * conf_rtg
    else:
        ret = 0.45
        avg_h = 77.2
        avg_e = 1.5
        dyn_prior = 0.55 * prev_em + 0.30 * conf_rtg
    w_decay = prior_decay_k / (prior_decay_k + max(0, int(cur_season_gp)))
    return float(w_decay * dyn_prior), float(ret), float(avg_h), float(avg_e)


def attach_ncaab_ratings(
    df: pd.DataFrame,
    elo_cfg: SportEloConfig | None = None,
    ridge_alpha: float = 10.0,
    ridge_half_life: float = 950.0,
    ridge_refit_step: int = 220,
    ridge_window: int = 7000,
    prior_season_weight: float = 0.22,
    roster_priors_path: str | Path | None = None,
) -> pd.DataFrame:
    """Attach strictly leak-free KenPom-equivalent chronological ratings (v1-v9):
    1. MOV Dynamic Elo (with conference-anchored early-season priors)
    2. Season-Boundary Decayed & Blowout-Damped Opponent-Adjusted ORtg/DRtg/Pace Ridge
    3. KenPom v2.0 Expected+Actual Closeness-Weighted ORtg/DRtg Ridge
    4. Pure Current-Season ORtg/DRtg Ridge (eliminates transfer-portal roster pollution)
    5. Opponent-Adjusted Four Factors Ridge (eFG%, TOV%, ORB%, FTr)
    6. Conference Power Ratings, SOS, Pythagorean Luck, Venue-Specific HCA, FTr Site HCA & Altitude
    7. Strictly Preseason CBBD Roster Continuity / Transfer Quality / Height / Experience Priors
    """
    work = df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    elo = DynamicEloEngine("NCAAB", config_override=elo_cfg)

    known_teams = sorted(set(work["home_team"].astype(str)).union(set(work["away_team"].astype(str))))
    roster_priors = load_optional_ncaab_roster_priors(csv_path=roster_priors_path, known_teams=known_teams)

    elo_home_pre: list[float] = []
    elo_away_pre: list[float] = []
    elo_prob_home: list[float] = []
    elo_margin_home: list[float] = []

    ridge_home_exp: list[float] = []
    ridge_away_exp: list[float] = []
    ridge_margin_home: list[float] = []
    ridge_total_exp: list[float] = []
    ridge_net_diff: list[float] = []

    ortg_ridge_home: list[float] = []
    ortg_ridge_away: list[float] = []
    ortg_ridge_net_diff: list[float] = []
    closeness_ortg_home: list[float] = []
    closeness_ortg_away: list[float] = []
    closeness_ortg_net_diff: list[float] = []
    cur_ortg_ridge_home: list[float] = []
    cur_ortg_ridge_away: list[float] = []
    cur_ortg_ridge_net_diff: list[float] = []
    pace_ridge_home: list[float] = []
    pace_ridge_away: list[float] = []

    efg_ridge_net_diff: list[float] = []
    tov_ridge_net_diff: list[float] = []
    orb_ridge_net_diff: list[float] = []
    ftr_ridge_net_diff: list[float] = []

    home_conf_rtg: list[float] = []
    away_conf_rtg: list[float] = []
    conf_rtg_diff_home: list[float] = []

    home_sos_elo: list[float] = []
    away_sos_elo: list[float] = []
    sos_diff_home: list[float] = []

    home_luck: list[float] = []
    away_luck: list[float] = []
    luck_diff_home: list[float] = []

    home_venue_hca: list[float] = []
    home_ftr_hca: list[float] = []
    altitude_home: list[int] = []
    home_season_games: list[int] = []
    away_season_games: list[int] = []
    min_season_games: list[int] = []

    roster_prior_em_diff: list[float] = []
    roster_continuity_diff: list[float] = []
    roster_height_diff: list[float] = []
    roster_exp_diff: list[float] = []

    # Per-team strictly pre-game SOS, Pythagorean, venue HCA & FTr site HCA accumulators
    team_opp_elos: dict[str, list[float]] = {}
    team_wins: dict[str, float] = {}
    team_games: dict[str, int] = {}
    team_ortg_sum: dict[str, float] = {}
    team_drtg_sum: dict[str, float] = {}
    # Venue HCA & Foul-Advantage HCA persist across seasons (arena/crowd/officiating effect)
    team_home_res_sum: dict[str, float] = {}
    team_home_res_cnt: dict[str, int] = {}
    team_home_ftr_diff: dict[str, list[float]] = {}
    team_away_ftr_diff: dict[str, list[float]] = {}
    # Strictly end-of-prior-season net ratings (snapshotted ONLY on season rollover)
    prior_season_net: dict[str, float] = {}
    cur_season: int | None = None

    score_hist: list[tuple[int, GameScoreObs]] = []
    ortg_hist: list[tuple[int, GameScoreObs]] = []
    closeness_ortg_hist: list[tuple[int, GameScoreObs]] = []
    cur_season_ortg_hist: list[GameScoreObs] = []
    pace_hist: list[tuple[int, GameScoreObs]] = []
    conf_ortg_hist: list[tuple[int, GameScoreObs]] = []
    efg_hist: list[tuple[int, GameScoreObs]] = []
    tov_hist: list[tuple[int, GameScoreObs]] = []
    orb_hist: list[tuple[int, GameScoreObs]] = []
    ftr_hist: list[tuple[int, GameScoreObs]] = []

    cur_score_ridge = None
    cur_ortg_ridge = None
    cur_closeness_ortg_ridge = None
    cur_only_ortg_ridge = None
    cur_pace_ridge = None
    cur_conf_ridge = None
    cur_efg_ridge = None
    cur_tov_ridge = None
    cur_orb_ridge = None
    cur_ftr_ridge = None
    last_fit = -9999
    last_cur_fit = -9999

    has_box = {"efg_h", "efg_a", "tov_pct_h", "tov_pct_a", "orb_pct_h", "orb_pct_a", "ftr_h", "ftr_a"}.issubset(
        work.columns
    )

    for _, row in work.iterrows():
        season = int(row["season"])
        if cur_season is not None and season != cur_season:
            # Snapshot exact end-of-prior-season AdjEM before clearing current-season history
            if len(cur_season_ortg_hist) >= 80:
                end_prev_ridge = fit_ridge_efficiency(
                    cur_season_ortg_hist,
                    alpha=16.0,
                    decay_half_life=1600.0,
                )
                prior_season_net = {
                    t: float(end_prev_ridge.net_rating(t))
                    for t in set(end_prev_ridge.offense.keys()) | set(end_prev_ridge.defense.keys())
                }
            team_opp_elos.clear()
            team_wins.clear()
            team_games.clear()
            team_ortg_sum.clear()
            team_drtg_sum.clear()
            cur_season_ortg_hist.clear()
            cur_only_ortg_ridge = None
            last_cur_fit = -9999
            # Force immediate refit at season boundary so prior-season decay applies right away
            last_fit = -9999
        cur_season = season

        h_t = str(row["home_team"])
        a_t = str(row["away_team"])
        h_c = str(row.get("home_conf", "UNK"))
        a_c = str(row.get("away_conf", "UNK"))
        h_s = float(row["home_score"])
        a_s = float(row["away_score"])
        pace = float(row["actual_pace"])
        neutral = bool(row.get("neutral_site", 0))
        rest_diff = float(row.get("rest_diff_home", 0.0))

        elo.start_new_season(season)

        # Conference Power Rating (from non-conference efficiency Ridge)
        hc_r = cur_conf_ridge.net_rating(h_c) if cur_conf_ridge is not None else 0.0
        ac_r = cur_conf_ridge.net_rating(a_c) if cur_conf_ridge is not None else 0.0
        home_conf_rtg.append(round(hc_r, 3))
        away_conf_rtg.append(round(ac_r, 3))
        conf_rtg_diff_home.append(round(hc_r - ac_r, 3))

        # Venue-specific Empirical Bayes HCA (shrunk toward 3.55 pts baseline; 0 on neutral)
        is_alt = 0 if neutral else int(h_t in HIGH_ALTITUDE_NCAAB_TEAMS)
        altitude_home.append(is_alt)
        if neutral:
            v_hca = 0.0
            ftr_hca_v = 0.0
        else:
            cnt_h = team_home_res_cnt.get(h_t, 0)
            sum_h = team_home_res_sum.get(h_t, 0.0)
            base_hca = 4.35 if is_alt else 3.55
            v_hca = float(np.clip((sum_h + 14.0 * base_hca) / (cnt_h + 14.0), 1.0, 6.8))
            hf_l = team_home_ftr_diff.get(h_t, [])[-50:]
            af_l = team_away_ftr_diff.get(h_t, [])[-50:]
            n_f = min(len(hf_l), len(af_l))
            ftr_hca_v = ((float(np.mean(hf_l)) - float(np.mean(af_l))) * (n_f / (n_f + 22.0))) if n_f >= 4 else 0.0
        home_venue_hca.append(round(v_hca, 3))
        home_ftr_hca.append(round(ftr_hca_v, 5))

        # Subtle conference-strength anchor for early-season Elo (fades as team plays more games)
        h_gp = team_games.get(h_t, 0)
        a_gp = team_games.get(a_t, 0)
        home_season_games.append(h_gp)
        away_season_games.append(a_gp)
        min_season_games.append(min(h_gp, a_gp))

        # Strictly preseason CBBD roster continuity/transfer/height/experience priors
        h_rp_em, h_ret, h_ht, h_ex = compute_ncaab_roster_prior_profile(
            h_t, season, hc_r, prior_season_net, roster_priors, h_gp
        )
        a_rp_em, a_ret, a_ht, a_ex = compute_ncaab_roster_prior_profile(
            a_t, season, ac_r, prior_season_net, roster_priors, a_gp
        )
        roster_prior_em_diff.append(round(h_rp_em - a_rp_em, 4))
        roster_continuity_diff.append(round(h_ret - a_ret, 4))
        roster_height_diff.append(round(h_ht - a_ht, 3))
        roster_exp_diff.append(round(h_ex - a_ex, 3))

        h_conf_elo_bonus = hc_r * 9.0 * max(0.20, 1.0 - h_gp / 20.0)
        a_conf_elo_bonus = ac_r * 9.0 * max(0.20, 1.0 - a_gp / 20.0)
        venue_elo_delta = 0.0 if neutral else (v_hca - 3.55) * 18.0

        pre = elo.predict(
            h_t,
            a_t,
            neutral_site=neutral,
            rest_diff_home=rest_diff,
            extra_home_elo=(h_conf_elo_bonus - a_conf_elo_bonus + venue_elo_delta),
        )
        elo_home_pre.append(pre["home_elo"])
        elo_away_pre.append(pre["away_elo"])
        elo_prob_home.append(pre["home_win_prob"])
        elo_margin_home.append(pre["expected_margin_home"])

        # Pre-game Strength of Schedule (average opponent Elo faced this season)
        h_sos = float(np.mean(team_opp_elos[h_t])) if team_opp_elos.get(h_t) else (1500.0 + hc_r * 10.0)
        a_sos = float(np.mean(team_opp_elos[a_t])) if team_opp_elos.get(a_t) else (1500.0 + ac_r * 10.0)
        home_sos_elo.append(round(h_sos, 2))
        away_sos_elo.append(round(a_sos, 2))
        sos_diff_home.append(round(h_sos - a_sos, 2))

        # Pre-game KenPom Pythagorean Luck (actual win% minus expected 11.5-exp win%)
        def _team_luck(t: str) -> float:
            gp = team_games.get(t, 0)
            if gp < 3:
                return 0.0
            act_wp = team_wins.get(t, 0.0) / gp
            avg_o = max(60.0, team_ortg_sum.get(t, 105.0 * gp) / gp)
            avg_d = max(60.0, team_drtg_sum.get(t, 105.0 * gp) / gp)
            pyth = 1.0 / (1.0 + (avg_d / avg_o) ** 11.5)
            shrink = min(1.0, gp / 12.0)
            return round((act_wp - pyth) * shrink, 4)

        hl_v = _team_luck(h_t)
        al_v = _team_luck(a_t)
        home_luck.append(hl_v)
        away_luck.append(al_v)
        luck_diff_home.append(round(hl_v - al_v, 4))

        # Refit Opponent-Adjusted Team, Closeness-Weighted, Four-Factors & Conference Ridge strictly on PAST games
        if len(score_hist) >= 120 and (len(score_hist) - last_fit >= ridge_refit_step):
            cur_score_ridge = fit_ridge_efficiency(
                _reweight_by_season(score_hist[-ridge_window:], season, prior_season_weight),
                alpha=ridge_alpha,
                decay_half_life=ridge_half_life,
            )
            cur_ortg_ridge = fit_ridge_efficiency(
                _reweight_by_season(ortg_hist[-ridge_window:], season, prior_season_weight),
                alpha=ridge_alpha,
                decay_half_life=ridge_half_life,
            )
            cur_closeness_ortg_ridge = fit_ridge_efficiency(
                _reweight_by_season(closeness_ortg_hist[-ridge_window:], season, prior_season_weight),
                alpha=ridge_alpha,
                decay_half_life=ridge_half_life,
            )
            cur_pace_ridge = fit_ridge_efficiency(
                _reweight_by_season(pace_hist[-ridge_window:], season, prior_season_weight),
                alpha=ridge_alpha * 1.5,
                decay_half_life=ridge_half_life,
            )
            if len(conf_ortg_hist) >= 80:
                cur_conf_ridge = fit_ridge_efficiency(
                    _reweight_by_season(conf_ortg_hist[-3000:], season, 0.35),
                    alpha=14.0,
                    decay_half_life=600.0,
                )
            if len(efg_hist) >= 150:
                cur_efg_ridge = fit_ridge_efficiency(
                    _reweight_by_season(efg_hist[-ridge_window:], season, prior_season_weight),
                    alpha=18.0,
                    decay_half_life=ridge_half_life,
                )
                cur_tov_ridge = fit_ridge_efficiency(
                    _reweight_by_season(tov_hist[-ridge_window:], season, prior_season_weight),
                    alpha=18.0,
                    decay_half_life=ridge_half_life,
                )
                cur_orb_ridge = fit_ridge_efficiency(
                    _reweight_by_season(orb_hist[-ridge_window:], season, prior_season_weight),
                    alpha=18.0,
                    decay_half_life=ridge_half_life,
                )
                cur_ftr_ridge = fit_ridge_efficiency(
                    _reweight_by_season(ftr_hist[-ridge_window:], season, prior_season_weight),
                    alpha=18.0,
                    decay_half_life=ridge_half_life,
                )
            last_fit = len(score_hist)

        # Pure Current-Season-Only ORtg Ridge (refit more frequently during Nov/Dec ramp-up)
        cur_step = 120 if len(cur_season_ortg_hist) < 1200 else ridge_refit_step
        if len(cur_season_ortg_hist) >= 120 and (len(cur_season_ortg_hist) - last_cur_fit >= cur_step):
            cur_only_ortg_ridge = fit_ridge_efficiency(
                cur_season_ortg_hist,
                alpha=16.0,
                decay_half_life=1600.0,
            )
            last_cur_fit = len(cur_season_ortg_hist)

        if cur_score_ridge is not None and cur_ortg_ridge is not None and cur_pace_ridge is not None:
            rh, ra = cur_score_ridge.project_scores(h_t, a_t, neutral_site=neutral)
            r_net = cur_score_ridge.net_rating(h_t) - cur_score_ridge.net_rating(a_t)
            oh, oa = cur_ortg_ridge.project_scores(h_t, a_t, neutral_site=neutral)
            onet = cur_ortg_ridge.net_rating(h_t) - cur_ortg_ridge.net_rating(a_t)
            ph = cur_pace_ridge.league_avg_score + cur_pace_ridge.offense.get(h_t, 0.0)
            pa = cur_pace_ridge.league_avg_score + cur_pace_ridge.offense.get(a_t, 0.0)
        else:
            rh, ra, r_net = 72.0, 72.0, 0.0
            oh, oa, onet = 105.0, 105.0, 0.0
            ph, pa = 68.5, 68.5

        if cur_closeness_ortg_ridge is not None:
            clh, cla = cur_closeness_ortg_ridge.project_scores(h_t, a_t, neutral_site=neutral)
            clnet = cur_closeness_ortg_ridge.net_rating(h_t) - cur_closeness_ortg_ridge.net_rating(a_t)
        else:
            clh, cla, clnet = oh, oa, onet

        if cur_only_ortg_ridge is not None:
            coh, coa = cur_only_ortg_ridge.project_scores(h_t, a_t, neutral_site=neutral)
            conet = cur_only_ortg_ridge.net_rating(h_t) - cur_only_ortg_ridge.net_rating(a_t)
        else:
            coh, coa, conet = oh, oa, onet

        if cur_efg_ridge is not None and cur_tov_ridge is not None and cur_orb_ridge is not None and cur_ftr_ridge is not None:
            efg_net = cur_efg_ridge.net_rating(h_t) - cur_efg_ridge.net_rating(a_t)
            # Lower TOV% is better for offense (offense.get = team's TOV% committed; defense.get = opp TOV% forced)
            tov_net = -(cur_tov_ridge.net_rating(h_t) - cur_tov_ridge.net_rating(a_t))
            orb_net = cur_orb_ridge.net_rating(h_t) - cur_orb_ridge.net_rating(a_t)
            ftr_net = cur_ftr_ridge.net_rating(h_t) - cur_ftr_ridge.net_rating(a_t)
        else:
            efg_net = tov_net = orb_net = ftr_net = 0.0

        ridge_home_exp.append(round(rh, 3))
        ridge_away_exp.append(round(ra, 3))
        ridge_margin_home.append(round(rh - ra, 3))
        ridge_total_exp.append(round(rh + ra, 3))
        ridge_net_diff.append(round(r_net, 3))
        ortg_ridge_home.append(round(oh, 3))
        ortg_ridge_away.append(round(oa, 3))
        ortg_ridge_net_diff.append(round(onet, 3))
        closeness_ortg_home.append(round(clh, 3))
        closeness_ortg_away.append(round(cla, 3))
        closeness_ortg_net_diff.append(round(clnet, 3))
        cur_ortg_ridge_home.append(round(coh, 3))
        cur_ortg_ridge_away.append(round(coa, 3))
        cur_ortg_ridge_net_diff.append(round(conet, 3))
        pace_ridge_home.append(round(ph, 2))
        pace_ridge_away.append(round(pa, 2))
        efg_ridge_net_diff.append(round(efg_net, 4))
        tov_ridge_net_diff.append(round(tov_net, 4))
        orb_ridge_net_diff.append(round(orb_net, 4))
        ftr_ridge_net_diff.append(round(ftr_net, 4))

        # Update engines STRICTLY AFTER recording pre-game predictions
        h_elo_before = elo.get_rating(h_t)
        a_elo_before = elo.get_rating(a_t)
        w_close = compute_ncaab_closeness_weight(
            h_elo_before,
            a_elo_before,
            elo.config.home_advantage,
            elo.config.elo_to_points,
            h_s - a_s,
            neutral,
        )
        elo.update(h_t, a_t, h_s, a_s, season=season, neutral_site=neutral, rest_diff_home=rest_diff)

        # Update venue HCA accumulator on true non-neutral home games using neutral-adjusted Elo expectation
        if not neutral:
            neutral_exp_margin = (h_elo_before - a_elo_before) / elo.config.elo_to_points
            implied_hca = float(np.clip((h_s - a_s) - neutral_exp_margin, -15.0, 22.0))
            team_home_res_sum[h_t] = team_home_res_sum.get(h_t, 0.0) + implied_hca
            team_home_res_cnt[h_t] = team_home_res_cnt.get(h_t, 0) + 1

        h_ortg_g = 100.0 * h_s / pace
        a_ortg_g = 100.0 * a_s / pace
        h_s_d, a_s_d = _damp_blowout_pair(h_s, a_s, cap=18.0, scale=9.0)
        h_o_d, a_o_d = _damp_blowout_pair(h_ortg_g, a_ortg_g, cap=22.0, scale=10.0)
        h_o_cl = float(np.clip(h_ortg_g, 55.0, 155.0))
        a_o_cl = float(np.clip(a_ortg_g, 55.0, 155.0))

        score_hist.append((season, GameScoreObs(h_t, a_t, h_s_d, a_s_d, neutral_site=neutral)))
        ortg_obs = GameScoreObs(h_t, a_t, h_o_d, a_o_d, neutral_site=neutral)
        ortg_hist.append((season, ortg_obs))
        closeness_ortg_hist.append((season, GameScoreObs(h_t, a_t, h_o_cl, a_o_cl, neutral_site=neutral, weight=w_close)))
        cur_season_ortg_hist.append(ortg_obs)
        pace_hist.append((season, GameScoreObs(h_t, a_t, pace, pace, neutral_site=True)))
        if h_c != a_c and h_c != "UNK" and a_c != "UNK":
            conf_ortg_hist.append((season, GameScoreObs(h_c, a_c, h_o_d, a_o_d, neutral_site=neutral)))

        if has_box:
            eh, ea = row["efg_h"], row["efg_a"]
            th, ta = row["tov_pct_h"], row["tov_pct_a"]
            oh_b, oa_b = row["orb_pct_h"], row["orb_pct_a"]
            fh, fa = row["ftr_h"], row["ftr_a"]
            if pd.notna(eh) and pd.notna(ea):
                efg_hist.append((season, GameScoreObs(h_t, a_t, float(eh) * 100.0, float(ea) * 100.0, neutral_site=neutral)))
            if pd.notna(th) and pd.notna(ta):
                tov_hist.append((season, GameScoreObs(h_t, a_t, float(th), float(ta), neutral_site=neutral)))
            if pd.notna(oh_b) and pd.notna(oa_b):
                orb_hist.append((season, GameScoreObs(h_t, a_t, float(oh_b), float(oa_b), neutral_site=neutral)))
            if pd.notna(fh) and pd.notna(fa):
                ftr_hist.append((season, GameScoreObs(h_t, a_t, float(fh) * 100.0, float(fa) * 100.0, neutral_site=neutral)))
                if not neutral:
                    team_home_ftr_diff.setdefault(h_t, []).append(float(fh) - float(fa))
                    team_away_ftr_diff.setdefault(a_t, []).append(float(fa) - float(fh))

        team_opp_elos.setdefault(h_t, []).append(a_elo_before)
        team_opp_elos.setdefault(a_t, []).append(h_elo_before)
        team_games[h_t] = h_gp + 1
        team_games[a_t] = a_gp + 1
        team_wins[h_t] = team_wins.get(h_t, 0.0) + (1.0 if h_s > a_s else 0.0)
        team_wins[a_t] = team_wins.get(a_t, 0.0) + (1.0 if a_s > h_s else 0.0)
        team_ortg_sum[h_t] = team_ortg_sum.get(h_t, 0.0) + h_ortg_g
        team_drtg_sum[h_t] = team_drtg_sum.get(h_t, 0.0) + a_ortg_g
        team_ortg_sum[a_t] = team_ortg_sum.get(a_t, 0.0) + a_ortg_g
        team_drtg_sum[a_t] = team_drtg_sum.get(a_t, 0.0) + h_ortg_g

    work["elo_home_pre"] = elo_home_pre
    work["elo_away_pre"] = elo_away_pre
    work["elo_diff_home"] = work["elo_home_pre"] - work["elo_away_pre"]
    work["elo_prob_home"] = elo_prob_home
    work["elo_margin_home"] = elo_margin_home
    work["ridge_home_exp"] = ridge_home_exp
    work["ridge_away_exp"] = ridge_away_exp
    work["ridge_margin_home"] = ridge_margin_home
    work["ridge_total_exp"] = ridge_total_exp
    work["ridge_net_diff"] = ridge_net_diff
    work["ortg_ridge_home"] = ortg_ridge_home
    work["ortg_ridge_away"] = ortg_ridge_away
    work["ortg_ridge_net_diff"] = ortg_ridge_net_diff
    work["closeness_ortg_home"] = closeness_ortg_home
    work["closeness_ortg_away"] = closeness_ortg_away
    work["closeness_ortg_net_diff"] = closeness_ortg_net_diff
    work["cur_ortg_ridge_home"] = cur_ortg_ridge_home
    work["cur_ortg_ridge_away"] = cur_ortg_ridge_away
    work["cur_ortg_ridge_net_diff"] = cur_ortg_ridge_net_diff
    work["pace_ridge_home"] = pace_ridge_home
    work["pace_ridge_away"] = pace_ridge_away
    work["efg_ridge_net_diff"] = efg_ridge_net_diff
    work["tov_ridge_net_diff"] = tov_ridge_net_diff
    work["orb_ridge_net_diff"] = orb_ridge_net_diff
    work["ftr_ridge_net_diff"] = ftr_ridge_net_diff
    work["home_conf_rating"] = home_conf_rtg
    work["away_conf_rating"] = away_conf_rtg
    work["conf_rating_diff_home"] = conf_rtg_diff_home
    work["home_sos_elo"] = home_sos_elo
    work["away_sos_elo"] = away_sos_elo
    work["sos_diff_home"] = sos_diff_home
    work["home_luck"] = home_luck
    work["away_luck"] = away_luck
    work["luck_diff_home"] = luck_diff_home
    work["home_venue_hca"] = home_venue_hca
    work["home_ftr_hca"] = home_ftr_hca
    work["altitude_home"] = altitude_home
    work["home_season_games"] = home_season_games
    work["away_season_games"] = away_season_games
    work["min_season_games"] = min_season_games
    work["roster_prior_em_diff"] = roster_prior_em_diff
    work["roster_continuity_diff"] = roster_continuity_diff
    work["roster_height_diff"] = roster_height_diff
    work["roster_exp_diff"] = roster_exp_diff
    return work


def load_optional_kenpom_csv(
    csv_path: str | Path,
    known_teams: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Load an optional user-exported KenPom CSV (`data/kenpom_ratings.csv`).

    Accepts standard KenPom export headers:
      Team/TeamName, AdjEM/NetRtg, AdjO/AdjOE/ORtg, AdjD/AdjDE/DRtg, AdjT/AdjTempo, Luck, SOS/NetRtg_SOS.
    Automatically strips trailing NCAA tournament seed numbers (e.g., 'Duke 1' -> 'Duke').
    """
    p = Path(csv_path)
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    matcher = build_team_matcher(known_teams)
    out: dict[str, dict[str, float]] = {}
    team_col = next((c for c in df.columns if c.strip().lower() in {"team", "teamname", "school", "team_name"}), None)
    if not team_col:
        return {}

    col_aliases: dict[str, tuple[str, ...]] = {
        "kp_adjem": ("adjem", "netrtg", "net_rtg", "em"),
        "kp_adjo": ("adjo", "adjoe", "ortg", "offrtg"),
        "kp_adjd": ("adjd", "adjde", "drtg", "defrtg"),
        "kp_adjt": ("adjt", "adjtempo", "tempo"),
        "kp_luck": ("luck",),
        "kp_sos": ("sos", "sos_adjem", "netrtg_sos", "sos_netrtg"),
    }
    lower_map = {c.strip().lower(): c for c in df.columns}
    resolved_cols: dict[str, str] = {}
    for target, aliases in col_aliases.items():
        for a in aliases:
            if a in lower_map:
                resolved_cols[target] = lower_map[a]
                break

    exact_matched: set[str] = set()
    for _, r in df.iterrows():
        raw_name = re.sub(r"\s+\d{1,2}$", "", str(r[team_col]).strip()).strip()
        canon = resolve_ncaab_team(raw_name, matcher, allow_prefix=False)
        if not canon:
            continue
        is_exact = (_norm_key(raw_name) == _norm_key(canon))
        # Never allow a secondary/alias row to clobber an already-loaded exact school match
        if canon in exact_matched and not is_exact:
            continue
        if canon in out and not is_exact:
            continue
        rec: dict[str, float] = {}
        for target, src_col in resolved_cols.items():
            if pd.notna(r[src_col]):
                try:
                    rec[target] = float(str(r[src_col]).replace("+", "").strip())
                except ValueError:
                    pass
        if "kp_adjem" not in rec and "kp_adjo" in rec and "kp_adjd" in rec:
            rec["kp_adjem"] = round(rec["kp_adjo"] - rec["kp_adjd"], 3)
        if rec:
            out[canon] = rec
            if is_exact:
                exact_matched.add(canon)

    # Attach exact season-specific D1 league averages when a full D1 table (>=100 teams) is loaded
    # so project_kenpom_matchup never suffers from stale hardcoded baselines (e.g. 2026-27 mean 107.36 vs 106.0).
    adjo_vals = [v["kp_adjo"] for v in out.values() if "kp_adjo" in v]
    adjt_vals = [v["kp_adjt"] for v in out.values() if "kp_adjt" in v]
    league_eff = round(float(np.mean(adjo_vals)), 3) if len(adjo_vals) >= 100 else 107.0
    league_tempo = round(float(np.mean(adjt_vals)), 3) if len(adjt_vals) >= 100 else 68.0
    for rec in out.values():
        rec["kp_league_eff"] = league_eff
        rec["kp_league_tempo"] = league_tempo
    return out


def fetch_espn_ncaab_bpi_cached(
    known_teams: Sequence[str],
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 43200,
    timeout: int = 15,
) -> dict[str, dict[str, float]]:
    """Fetch free keyless ESPN BPI ratings for all 365 D1 NCAAB teams (12h disk cache).

    Returns KenPom-compatible `{team: {'kp_adjo', 'kp_adjd', 'kp_adjem', 'bpi_rank'}}`
    so `project_kenpom_matchup()` works automatically even without a paid KenPom CSV.
    """
    cache_path = Path(cache_dir) / "ncaab_bpi.json"
    raw_teams: list[dict[str, Any]] | None = None
    if cache_path.exists():
        try:
            age = time.time() - cache_path.stat().st_mtime
            if age <= ttl_seconds:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, list) and cached:
                    raw_teams = cached
        except Exception:
            raw_teams = None

    if raw_teams is None:
        raw_teams = []
        base_url = (
            "https://site.web.api.espn.com/apis/fitt/v3/sports/basketball/"
            "mens-college-basketball/powerindex"
        )
        try:
            for page in range(1, 8):
                resp = requests.get(
                    base_url,
                    params={"region": "us", "lang": "en", "limit": 100, "page": page},
                    headers={"User-Agent": "betting-analyst-quant/1.0 (read-only)"},
                    timeout=timeout,
                )
                resp.raise_for_status()
                data = resp.json() or {}
                cats = data.get("categories") or []
                bpi_names: list[str] = []
                for c in cats:
                    if c.get("name") == "bpi":
                        bpi_names = list(c.get("names") or [])
                        break
                idx_bpi = bpi_names.index("bpi") if "bpi" in bpi_names else 0
                idx_rank = bpi_names.index("bpirank") if "bpirank" in bpi_names else 1
                idx_off = bpi_names.index("bpioffense") if "bpioffense" in bpi_names else 3
                idx_def = bpi_names.index("bpidefense") if "bpidefense" in bpi_names else 4

                teams_page = data.get("teams") or []
                if not teams_page:
                    break
                for item in teams_page:
                    tinfo = item.get("team") or {}
                    t_names = [
                        str(tinfo.get("location") or "").strip(),
                        str(tinfo.get("shortDisplayName") or "").strip(),
                        str(tinfo.get("displayName") or "").strip(),
                    ]
                    bpi_vals: list[Any] = []
                    for c in item.get("categories") or []:
                        if c.get("name") == "bpi":
                            bpi_vals = list(c.get("values") or [])
                            break
                    if len(bpi_vals) <= max(idx_bpi, idx_off, idx_def):
                        continue
                    try:
                        bpi = float(bpi_vals[idx_bpi])
                        bpi_off = float(bpi_vals[idx_off])
                        bpi_def = float(bpi_vals[idx_def])
                        bpi_rank = float(bpi_vals[idx_rank]) if bpi_vals[idx_rank] is not None else 999.0
                    except (TypeError, ValueError):
                        continue
                    raw_teams.append(
                        {
                            "names": [n for n in t_names if n],
                            "bpi": round(bpi, 3),
                            "bpi_off": round(bpi_off, 3),
                            "bpi_def": round(bpi_def, 3),
                            "bpi_rank": round(bpi_rank, 1),
                        }
                    )
                pages = int((data.get("pagination") or {}).get("pages") or 1)
                if page >= pages:
                    break
            if raw_teams:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(raw_teams), encoding="utf-8")
                tmp.replace(cache_path)
        except Exception:
            if not raw_teams:
                return {}

    matcher = build_team_matcher(known_teams)
    out: dict[str, dict[str, float]] = {}

    def _to_kp_rec(row: dict[str, Any]) -> dict[str, float]:
        # Convert ESPN BPI points-above-average (per ~68 possessions) onto KenPom 100-poss scale
        scale = 100.0 / 68.0
        adjo = round(106.0 + float(row["bpi_off"]) * scale, 2)
        adjd = round(106.0 - float(row["bpi_def"]) * scale, 2)
        return {
            "kp_adjo": adjo,
            "kp_adjd": adjd,
            "kp_adjem": round(adjo - adjd, 2),
            "bpi_rank": float(row.get("bpi_rank", 999.0)),
        }

    # Pass 1: exact normalized matches (highest precision, never clobbered)
    unmatched: list[dict[str, Any]] = []
    for row in raw_teams:
        canon = ""
        for cand in row.get("names") or []:
            k = _norm_key(cand)
            if k in matcher:
                canon = matcher[k]
                break
        if canon and canon not in out:
            out[canon] = _to_kp_rec(row)
        elif not canon:
            unmatched.append(row)

    # Pass 2: fuzzy fallback ONLY for unmatched canonical teams (never overwrites Pass 1)
    for row in unmatched:
        canon = ""
        for cand in row.get("names") or []:
            c = resolve_ncaab_team(cand, matcher)
            if c and c not in out:
                canon = c
                break
        if canon and canon not in out:
            out[canon] = _to_kp_rec(row)
    return out


def project_kenpom_matchup(
    home_kp: dict[str, float],
    away_kp: dict[str, float],
    neutral_site: bool = False,
    venue_hca_pts: float = 3.55,
) -> dict[str, float] | None:
    """Compute KenPom Tempo-Free projected scores, margin & normal-CDF win probability."""
    if not home_kp or not away_kp:
        return None
    if not ({"kp_adjo", "kp_adjd"}.issubset(home_kp) and {"kp_adjo", "kp_adjd"}.issubset(away_kp)):
        return None
    avg_eff = float(home_kp.get("kp_league_eff") or away_kp.get("kp_league_eff") or 107.0)
    avg_tempo = float(home_kp.get("kp_league_tempo") or away_kp.get("kp_league_tempo") or 68.0)
    h_t = float(home_kp.get("kp_adjt", avg_tempo))
    a_t = float(away_kp.get("kp_adjt", avg_tempo))
    exp_tempo = max(55.0, min(82.0, h_t + a_t - avg_tempo))

    # Multiplicative/additive KenPom efficiency matchup + venue HCA
    h_eff = float(home_kp["kp_adjo"]) + float(away_kp["kp_adjd"]) - avg_eff
    a_eff = float(away_kp["kp_adjo"]) + float(home_kp["kp_adjd"]) - avg_eff
    hca = 0.0 if neutral_site else venue_hca_pts
    exp_h = max(42.0, h_eff * (exp_tempo / 100.0) + 0.5 * hca)
    exp_a = max(42.0, a_eff * (exp_tempo / 100.0) - 0.5 * hca)
    margin = exp_h - exp_a
    # Standard KenPom D1 margin dispersion ~11.0 pts
    prob_h = 0.5 * (1.0 + math.erf(margin / (11.0 * math.sqrt(2.0))))
    return {
        "kp_exp_home": round(exp_h, 2),
        "kp_exp_away": round(exp_a, 2),
        "kp_exp_tempo": round(exp_tempo, 2),
        "kp_margin_home": round(margin, 2),
        "kp_prob_home": round(float(np.clip(prob_h, 0.01, 0.99)), 4),
    }


def fetch_and_cache_ncaab(
    seasons: Sequence[int] = (2025, 2026, 2027),
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
    long_span: int = 14,
    short_span: int = 5,
    elo_cfg: SportEloConfig | None = None,
    ridge_alpha: float = 10.0,
    ridge_half_life: float = 950.0,
) -> pd.DataFrame:
    """Download/cache multi-season D1 NCAAB games & compute leak-free KenPom-equivalent features."""
    cache_path = Path(cache_dir) / "ncaab_games.csv"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force_refresh:
        return pd.read_csv(cache_path)

    all_rows: list[dict[str, Any]] = []
    for s in seasons:
        try:
            all_rows.extend(fetch_raw_ncaab_season(s))
        except Exception as bt_exc:
            try:
                sdv_rows = fetch_raw_ncaab_season_sdv(s)
                if sdv_rows:
                    print(f"[NCAAB Fallback] BartTorvik {s} failed ({bt_exc}); loaded {len(sdv_rows)} D1 games via SportsDataverse ESPN.", flush=True)
                    all_rows.extend(sdv_rows)
                else:
                    raise RuntimeError(f"SportsDataverse returned 0 games for season {s}")
            except Exception as sdv_exc:
                if cache_path.exists():
                    print(f"[NCAAB Cache Fallback] Both BartTorvik ({bt_exc}) & SportsDataverse ({sdv_exc}) failed; using cached {cache_path.name}.")
                    return pd.read_csv(cache_path)
                raise RuntimeError(f"NCAAB season {s} fetch failed (BartTorvik: {bt_exc}; SportsDataverse: {sdv_exc})") from sdv_exc

    raw = pd.DataFrame(all_rows).drop_duplicates(subset=["game_id"]).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    if raw.empty:
        if cache_path.exists():
            return pd.read_csv(cache_path)
        raise RuntimeError("No completed D1 NCAAB games returned.")

    for side, opp in (("h", "a"), ("a", "h")):
        fga = np.maximum(1.0, raw[f"{side}_fga"])
        fg3a = np.maximum(1.0, raw[f"{side}_3pa"])
        raw[f"efg_{side}"] = (raw[f"{side}_fgm"] + 0.5 * raw[f"{side}_3pm"]) / fga
        raw[f"tov_pct_{side}"] = 100.0 * raw[f"{side}_tov"] / np.maximum(1.0, raw["actual_pace"])
        raw[f"orb_pct_{side}"] = 100.0 * raw[f"{side}_orb"] / np.maximum(1.0, raw[f"{side}_orb"] + raw[f"{opp}_drb"])
        raw[f"ftr_{side}"] = raw[f"{side}_fta"] / fga
        raw[f"fg3a_rate_{side}"] = raw[f"{side}_3pa"] / fga
        raw[f"fg3_pct_{side}"] = raw[f"{side}_3pm"] / fg3a
        score_col = "home_score" if side == "h" else "away_score"
        opp_score_col = "away_score" if side == "h" else "home_score"
        raw[f"ortg_{side}"] = 100.0 * raw[score_col] / raw["actual_pace"]
        raw[f"drtg_{side}"] = 100.0 * raw[opp_score_col] / raw["actual_pace"]

    t_frames: list[pd.DataFrame] = []
    for side, opp, team_col, pts_col, opp_pts_col in (
        ("h", "a", "home_team", "home_score", "away_score"),
        ("a", "h", "away_team", "away_score", "home_score"),
    ):
        t_frames.append(
            pd.DataFrame(
                {
                    "game_id": raw["game_id"],
                    "season": raw["season"],
                    "game_date": raw["game_date"],
                    "team": raw[team_col],
                    "pts_for": raw[pts_col],
                    "pts_against": raw[opp_pts_col],
                    "pts_diff": raw[pts_col] - raw[opp_pts_col],
                    "won": (raw[pts_col] > raw[opp_pts_col]).astype(float),
                    "pace": raw["actual_pace"],
                    "ortg": raw[f"ortg_{side}"],
                    "drtg": raw[f"drtg_{side}"],
                    "net_rtg": raw[f"ortg_{side}"] - raw[f"drtg_{side}"],
                    "efg_pct": raw[f"efg_{side}"],
                    "opp_efg_pct": raw[f"efg_{opp}"],
                    "tov_pct": raw[f"tov_pct_{side}"],
                    "opp_tov_pct": raw[f"tov_pct_{opp}"],
                    "orb_pct": raw[f"orb_pct_{side}"],
                    "ftr": raw[f"ftr_{side}"],
                    "fg3a_rate": raw[f"fg3a_rate_{side}"],
                    "fg3_pct": raw[f"fg3_pct_{side}"],
                    "opp_3p_pct": raw[f"fg3_pct_{opp}"],
                }
            )
        )
    team_logs = pd.concat(t_frames, ignore_index=True)

    stat_cols = [
        "pts_for", "pts_against", "pts_diff", "pace", "ortg", "drtg", "net_rtg",
        "efg_pct", "opp_efg_pct", "tov_pct", "opp_tov_pct", "orb_pct", "ftr",
        "fg3a_rate", "fg3_pct", "opp_3p_pct",
    ]
    team_feats = _compute_team_ewma_features(team_logs, stat_cols=stat_cols, ewma_span=long_span, short_span=short_span)
    feat_names = (
        [f"{c}_ewma" for c in stat_cols]
        + [f"{c}_short" for c in ("net_rtg", "ortg", "drtg", "pace", "efg_pct") if f"{c}_short" in team_feats.columns]
        + [f"{c}_avg" for c in ("pts_for", "pts_against", "pts_diff")]
    )

    base_cols = [
        "game_id", "season", "game_date", "home_team", "away_team",
        "home_conf", "away_conf",
        "home_score", "away_score", "home_win", "margin_home", "total_points",
        "actual_pace", "neutral_site", "bt_public_home_prob",
        "efg_h", "efg_a", "tov_pct_h", "tov_pct_a",
        "orb_pct_h", "orb_pct_a", "ftr_h", "ftr_a",
    ]
    games = _merge_home_away_features(raw[base_cols], team_feats, feat_names)
    games = attach_ncaab_ratings(
        games,
        elo_cfg=elo_cfg,
        ridge_alpha=ridge_alpha,
        ridge_half_life=ridge_half_life,
    )
    games.to_csv(cache_path, index=False)
    post_snaps = _compute_post_final_team_snapshots(
        team_logs, stat_cols=stat_cols, ewma_span=long_span, short_span=short_span
    )
    _save_latest_state_json("NCAAB", cache_dir, games, post_snaps)
    return games


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch & cache multi-season D1 NCAAB KenPom-equivalent dataset.")
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()
    df = fetch_and_cache_ncaab(force_refresh=args.force_refresh)
    print(f"NCAAB: {len(df)} D1 games cached ({df['game_date'].min()} -> {df['game_date'].max()}), {df['home_team'].nunique()} teams, {len(df.columns)} columns")
