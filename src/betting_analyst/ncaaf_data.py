"""Leak-Free NCAAF (FBS College Football) Historical Data, Feature Pipeline & Team Resolver.

Downloads multi-season FBS college football results (regular season + bowls/CFP) from the
free public ESPN College Football Scoreboard API (`groups=80` = FBS), computes strictly
pre-game chronological features (zero lookahead), persists `ncaaf_games.csv` +
`ncaaf_latest_state.json`, and resolves Polymarket US / Pinnacle college football team names
to canonical ESPN abbreviations.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR

ESPN_NCAAF_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard"
    "?dates={season}&seasontype={seasontype}&week={week}&groups=80&limit=250"
)
ESPN_NCAAF_TEAMS_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/football/college-football/teams"
    "?groups=80&limit=200"
)

# Canonical ESPN FBS abbreviations -> aliases (school names, Polymarket labels, Pinnacle labels)
_STATIC_NCAAF_ALIASES: dict[str, str] = {
    "air force": "AFA", "air force falcons": "AFA", "falcons": "AFA",
    "akron": "AKR", "akron zips": "AKR",
    "alabama": "ALA", "alabama crimson tide": "ALA", "crimson tide": "ALA",
    "appalachian state": "APP", "app state": "APP", "appalachian st": "APP", "mountaineers": "APP",
    "arizona": "ARIZ", "arizona wildcats": "ARIZ",
    "arizona state": "ASU", "arizona st": "ASU", "sun devils": "ASU",
    "arkansas": "ARK", "arkansas razorbacks": "ARK", "razorbacks": "ARK",
    "arkansas state": "ARST", "arkansas st": "ARST", "red wolves": "ARST",
    "army": "ARMY", "army black knights": "ARMY", "army west point": "ARMY",
    "auburn": "AUB", "auburn tigers": "AUB",
    "ball state": "BALL", "ball st": "BALL",
    "baylor": "BAY", "baylor bears": "BAY",
    "boise state": "BOIS", "boise st": "BOIS", "boise state broncos": "BOIS", "broncos": "BOIS",
    "boston college": "BC", "boston college eagles": "BC",
    "bowling green": "BGSU", "bowling green state": "BGSU",
    "brigham young": "BYU", "byu": "BYU", "byu cougars": "BYU",
    "buffalo": "BUFF", "buffalo bulls": "BUFF",
    "cal": "CAL", "california": "CAL", "california golden bears": "CAL",
    "central florida": "UCF", "ucf": "UCF", "ucf knights": "UCF",
    "central michigan": "CMU", "central michigan chippewas": "CMU",
    "charlotte": "CLT", "charlotte 49ers": "CLT",
    "cincinnati": "CIN", "cincinnati bearcats": "CIN",
    "clemson": "CLEM", "clemson tigers": "CLEM",
    "coastal carolina": "CCU", "coastal carolina chanticleers": "CCU",
    "colorado": "COLO", "colorado buffaloes": "COLO",
    "colorado state": "CSU", "colorado st": "CSU",
    "connecticut": "CONN", "uconn": "CONN", "uconn huskies": "CONN",
    "delaware": "DEL", "delaware blue hens": "DEL", "blue hens": "DEL",
    "duke": "DUKE", "duke blue devils": "DUKE",
    "east carolina": "ECU", "east carolina pirates": "ECU",
    "eastern michigan": "EMU", "eastern michigan eagles": "EMU",
    "florida": "FLA", "florida gators": "FLA",
    "florida atlantic": "FAU", "fau": "FAU", "fau owls": "FAU",
    "florida international": "FIU", "fiu": "FIU",
    "florida state": "FSU", "florida st": "FSU", "seminoles": "FSU",
    "fresno state": "FRES", "fresno st": "FRES",
    "georgia": "UGA", "georgia bulldogs": "UGA",
    "georgia southern": "GASO", "georgia southern eagles": "GASO",
    "georgia state": "GAST", "georgia st": "GAST",
    "georgia tech": "GT", "georgia tech yellow jackets": "GT",
    "hawaii": "HAW", "hawai i": "HAW", "rainbow warriors": "HAW",
    "houston": "HOU", "houston cougars": "HOU",
    "illinois": "ILL", "illinois fighting illini": "ILL",
    "indiana": "IU", "indiana hoosiers": "IU", "hoosiers": "IU",
    "iowa": "IOWA", "iowa hawkeyes": "IOWA", "hawkeyes": "IOWA",
    "iowa state": "ISU", "iowa st": "ISU", "cyclones": "ISU",
    "jacksonville state": "JVST", "jacksonville st": "JVST", "gamecocks": "JVST",
    "james madison": "JMU", "jmu": "JMU", "jmu dukes": "JMU",
    "kansas": "KU", "kansas jayhawks": "KU",
    "kansas state": "KSU", "kansas st": "KSU",
    "kennesaw state": "KENN", "kennesaw st": "KENN",
    "kent state": "KENT", "kent st": "KENT",
    "kentucky": "UK", "kentucky wildcats": "UK",
    "liberty": "LIB", "liberty flames": "LIB", "flames": "LIB",
    "louisiana": "UL", "louisiana lafayette": "UL", "ul lafayette": "UL", "ragin cajuns": "UL",
    "louisiana monroe": "ULM", "ul monroe": "ULM", "ulm": "ULM", "warhawks": "ULM",
    "louisiana tech": "LT", "la tech": "LT",
    "louisville": "LOU", "louisville cardinals": "LOU",
    "lsu": "LSU", "lsu tigers": "LSU", "louisiana state": "LSU",
    "marshall": "MRSH", "marshall thundering herd": "MRSH",
    "maryland": "MD", "maryland terrapins": "MD",
    "massachusetts": "MASS", "umass": "MASS",
    "memphis": "MEM", "memphis tigers": "MEM",
    "miami": "MIA", "miami fl": "MIA", "miami florida": "MIA", "miami hurricanes": "MIA", "hurricanes": "MIA",
    "miami oh": "M-OH", "miami ohio": "M-OH", "miami redhawks": "M-OH", "redhawks": "M-OH",
    "michigan": "MICH", "michigan wolverines": "MICH", "wolverines": "MICH",
    "michigan state": "MSU", "michigan st": "MSU", "spartans": "MSU",
    "middle tennessee": "MTSU", "middle tennessee state": "MTSU", "middle tenn": "MTSU", "blue raiders": "MTSU",
    "minnesota": "MINN", "minnesota golden gophers": "MINN",
    "mississippi": "MISS", "ole miss": "MISS", "ole miss rebels": "MISS",
    "mississippi state": "MSST", "mississippi st": "MSST",
    "missouri": "MIZ", "missouri tigers": "MIZ",
    "missouri state": "MOST", "missouri st": "MOST",
    "navy": "NAVY", "navy midshipmen": "NAVY",
    "nc state": "NCSU", "north carolina state": "NCSU", "ncsu": "NCSU", "wolfpack": "NCSU",
    "nebraska": "NEB", "nebraska cornhuskers": "NEB",
    "nevada": "NEV", "nevada wolf pack": "NEV",
    "new mexico": "UNM", "new mexico lobos": "UNM", "lobos": "UNM",
    "new mexico state": "NMSU", "new mexico st": "NMSU",
    "north carolina": "UNC", "unc": "UNC", "tar heels": "UNC",
    "north texas": "UNT", "north texas mean green": "UNT", "mean green": "UNT",
    "northern illinois": "NIU", "niu": "NIU",
    "northwestern": "NU", "northwestern wildcats": "NU",
    "notre dame": "ND", "notre dame fighting irish": "ND", "fighting irish": "ND",
    "ohio": "OHIO", "ohio bobcats": "OHIO",
    "ohio state": "OSU", "ohio st": "OSU", "buckeyes": "OSU",
    "oklahoma": "OU", "oklahoma sooners": "OU", "sooners": "OU",
    "oklahoma state": "OKST", "oklahoma st": "OKST",
    "old dominion": "ODU", "odu": "ODU",
    "oregon": "ORE", "oregon ducks": "ORE",
    "oregon state": "ORST", "oregon st": "ORST", "beavers": "ORST",
    "penn state": "PSU", "penn st": "PSU", "nittany lions": "PSU",
    "pitt": "PITT", "pittsburgh": "PITT", "pittsburgh panthers": "PITT",
    "purdue": "PUR", "purdue boilermakers": "PUR",
    "rice": "RICE", "rice owls": "RICE",
    "rutgers": "RUTG", "rutgers scarlet knights": "RUTG",
    "sam houston": "SHSU", "sam houston state": "SHSU",
    "san diego state": "SDSU", "san diego st": "SDSU", "aztecs": "SDSU",
    "san jose state": "SJSU", "san jose st": "SJSU",
    "smu": "SMU", "southern methodist": "SMU", "smu mustangs": "SMU",
    "south alabama": "USA", "south alabama jaguars": "USA",
    "south carolina": "SC", "south carolina gamecocks": "SC",
    "south florida": "USF", "usf": "USF", "usf bulls": "USF",
    "southern miss": "USM", "southern mississippi": "USM", "golden eagles": "USM",
    "stanford": "STAN", "stanford cardinal": "STAN", "cardinal": "STAN",
    "syracuse": "SYR", "syracuse orange": "SYR",
    "tcu": "TCU", "texas christian": "TCU", "horned frogs": "TCU",
    "temple": "TEM", "temple owls": "TEM",
    "tennessee": "TENN", "tennessee volunteers": "TENN", "volunteers": "TENN",
    "texas": "TEX", "university of texas": "TEX", "texas longhorns": "TEX", "longhorns": "TEX",
    "texas a m": "TA&M", "texas am": "TA&M", "texas a&m": "TA&M", "aggies": "TA&M",
    "texas state": "TXST", "texas st": "TXST", "texas state bobcats": "TXST",
    "texas tech": "TTU", "texas tech red raiders": "TTU", "red raiders": "TTU",
    "toledo": "TOL", "toledo rockets": "TOL", "rockets": "TOL",
    "troy": "TROY", "troy trojans": "TROY",
    "tulane": "TULN", "tulane green wave": "TULN", "green wave": "TULN",
    "tulsa": "TLSA", "tulsa golden hurricane": "TLSA",
    "uab": "UAB", "uab blazers": "UAB",
    "ucla": "UCLA", "ucla bruins": "UCLA",
    "unlv": "UNLV", "unlv rebels": "UNLV",
    "usc": "USC", "southern california": "USC", "usc trojans": "USC",
    "utah": "UTAH", "utah utes": "UTAH", "utes": "UTAH",
    "utah state": "USU", "utah st": "USU",
    "utep": "UTEP", "texas el paso": "UTEP",
    "utsa": "UTSA", "texas san antonio": "UTSA", "roadrunners": "UTSA",
    "vanderbilt": "VAN", "vanderbilt commodores": "VAN",
    "virginia": "UVA", "virginia cavaliers": "UVA", "cavaliers": "UVA",
    "virginia tech": "VT", "virginia tech hokies": "VT", "hokies": "VT",
    "wake forest": "WAKE", "wake forest demon deacons": "WAKE", "demon deacons": "WAKE",
    "washington": "WASH", "washington huskies": "WASH",
    "washington state": "WSU", "washington st": "WSU",
    "west virginia": "WVU", "west virginia mountaineers": "WVU",
    "western kentucky": "WKU", "wku": "WKU", "hilltoppers": "WKU",
    "western michigan": "WMU", "western michigan broncos": "WMU",
    "wisconsin": "WIS", "wisconsin badgers": "WIS", "badgers": "WIS",
    "wyoming": "WYO", "wyoming cowboys": "WYO",
}

# ESPN abbreviation synonym pairs (historical seasons sometimes used alternate abbrs)
_CODE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "JVST": ("JXST",),
    "JXST": ("JVST",),
    "NCSU": ("NCST",),
    "NCST": ("NCSU",),
    "WIS": ("WISC",),
    "WISC": ("WIS",),
}

_ESPN_TEAMS_MEM_CACHE: dict[str, str] | None = None


def _norm_cfb_key(text: str) -> str:
    s = str(text or "").strip().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _load_espn_ncaaf_team_map(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, str]:
    """Load/cache free public ESPN FBS team directory mapping normalized names -> abbreviation."""
    global _ESPN_TEAMS_MEM_CACHE
    if _ESPN_TEAMS_MEM_CACHE is not None:
        return _ESPN_TEAMS_MEM_CACHE

    cache_path = Path(cache_dir) / "espn_ncaaf_teams.json"
    mapping: dict[str, str] = {}
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 7 * 86400:
        try:
            mapping = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            mapping = {}

    if not mapping:
        try:
            req = urllib.request.Request(ESPN_NCAAF_TEAMS_URL, headers={"User-Agent": "betting-analyst-quant/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            sports = payload.get("sports") or []
            leagues = (sports[0].get("leagues") or []) if sports else []
            teams = (leagues[0].get("teams") or []) if leagues else []
            for entry in teams:
                t = entry.get("team") or {}
                abbr = str(t.get("abbreviation") or "").upper().strip()
                if not abbr:
                    continue
                for field in ("displayName", "shortDisplayName", "location", "nickname", "slug"):
                    v = _norm_cfb_key(str(t.get(field) or ""))
                    if v and v not in mapping:
                        mapping[v] = abbr
                mapping[abbr.lower()] = abbr
            if mapping:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
                except Exception:
                    pass
        except Exception:
            mapping = {}

    _ESPN_TEAMS_MEM_CACHE = mapping
    return mapping


def _pick_known(code: str, known_teams: set[str]) -> str | None:
    u = code.upper()
    if u in known_teams:
        return u
    for alt in _CODE_SYNONYMS.get(u, ()):
        if alt in known_teams:
            return alt
    return None


def resolve_ncaaf_team(
    raw_name: str,
    known_teams: Iterable[str],
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> str | None:
    """Resolve a Polymarket US / Pinnacle college football team label to an ESPN dataset code."""
    known = {str(t).upper() for t in known_teams if str(t).strip()}
    raw = str(raw_name or "").strip()
    if not raw or not known:
        return None

    upper = raw.upper()
    hit = _pick_known(upper, known)
    if hit:
        return hit

    # Strip "University of " prefix if present (e.g. "University of Texas" -> "Texas")
    k_full = _norm_cfb_key(raw)
    k_no_uni = re.sub(r"^university of\s+", "", k_full).strip()
    # Also handle raw with "&" kept as-is for Texas A&M
    raw_low = raw.lower().strip()
    for cand in (raw_low, k_full, k_no_uni):
        if cand in _STATIC_NCAAF_ALIASES:
            hit = _pick_known(_STATIC_NCAAF_ALIASES[cand], known)
            if hit:
                return hit

    # Try stripping trailing mascot words (e.g. "Iowa Hawkeyes" -> "iowa")
    tokens = k_no_uni.split()
    for drop in (1, 2):
        if len(tokens) > drop:
            prefix = " ".join(tokens[:-drop])
            if prefix in _STATIC_NCAAF_ALIASES:
                hit = _pick_known(_STATIC_NCAAF_ALIASES[prefix], known)
                if hit:
                    return hit

    # Check cached ESPN FBS directory
    espn_map = _load_espn_ncaaf_team_map(cache_dir=cache_dir)
    for cand in (k_full, k_no_uni):
        if cand in espn_map:
            hit = _pick_known(espn_map[cand], known)
            if hit:
                return hit
    for drop in (1, 2):
        if len(tokens) > drop:
            prefix = " ".join(tokens[:-drop])
            if prefix in espn_map:
                hit = _pick_known(espn_map[prefix], known)
                if hit:
                    return hit

    return None


def _fetch_week(season: int, seasontype: int, week: int, timeout: int = 12) -> list[dict[str, Any]]:
    url = ESPN_NCAAF_URL.format(season=season, seasontype=seasontype, week=week)
    req = urllib.request.Request(url, headers={"User-Agent": "betting-analyst-quant/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    for ev in payload.get("events") or []:
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        status = (comp.get("status") or {}).get("type") or {}
        if not status.get("completed", False):
            continue
        teams = comp.get("competitors") or []
        home = next((t for t in teams if t.get("homeAway") == "home"), None)
        away = next((t for t in teams if t.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        try:
            hs = float(home["score"])
            as_ = float(away["score"])
        except Exception:
            continue
        if hs == as_:
            continue

        # Convert UTC kickoff to ET calendar date so late evening ET games stay on the right game day
        raw_dt = str(comp.get("date") or ev.get("date") or "")
        try:
            dt_str = (pd.Timestamp(raw_dt) - pd.Timedelta(hours=5)).date().isoformat()
        except Exception:
            dt_str = raw_dt[:10]
        if len(dt_str) != 10:
            continue

        h_team = str((home.get("team") or {}).get("abbreviation") or (home.get("team") or {}).get("id") or "").upper()
        a_team = str((away.get("team") or {}).get("abbreviation") or (away.get("team") or {}).get("id") or "").upper()
        if not h_team or not a_team:
            continue

        h_conf = str((home.get("team") or {}).get("conferenceId") or "")
        a_conf = str((away.get("team") or {}).get("conferenceId") or "")

        spread_home = np.nan
        total_line = np.nan
        odds_list = comp.get("odds") or []
        if odds_list and isinstance(odds_list[0], dict):
            o0 = odds_list[0]
            if o0.get("overUnder") is not None:
                try:
                    total_line = float(o0["overUnder"])
                except Exception:
                    pass
            if o0.get("spread") is not None:
                try:
                    spread_home = float(o0["spread"])
                except Exception:
                    pass

        rows.append(
            {
                "game_id": f"{season}_{seasontype}_{week:02d}_{ev.get('id')}",
                "season": int(season),
                "week": int(week if seasontype == 2 else 16 + week),
                "is_postseason": int(seasontype == 3),
                "game_date": dt_str,
                "home_team": h_team,
                "away_team": a_team,
                "home_score": hs,
                "away_score": as_,
                "home_win": int(hs > as_),
                "margin_home": hs - as_,
                "total_points": hs + as_,
                "neutral_site": int(bool(comp.get("neutralSite", False))),
                "is_conference_game": int(
                    bool(comp.get("conferenceCompetition", False)) or (bool(h_conf) and h_conf == a_conf)
                ),
                "market_spread_home": spread_home,
                "market_total": total_line,
            }
        )
    return rows


def fetch_raw_ncaaf_games(
    seasons: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026),
    max_workers: int = 8,
) -> pd.DataFrame:
    """Download completed FBS games across multiple seasons from free ESPN Scoreboard API."""
    jobs: list[tuple[int, int, int]] = []
    for s in seasons:
        for w in range(1, 17):
            jobs.append((s, 2, w))  # regular season + conference championships
        jobs.append((s, 3, 1))      # bowls / CFP

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_week, s, st, w) for s, st, w in jobs]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    if not all_rows:
        raise RuntimeError("No completed NCAAF games returned from ESPN API.")
    df = (
        pd.DataFrame(all_rows)
        .drop_duplicates(subset=["game_id"])
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )
    return df


def _fit_chronological_ridge(
    history: list[tuple[str, str, float, float, int, float]],
    teams: list[str],
    lam: float = 18.0,
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Fit opponent-adjusted offensive & defensive Ridge ratings strictly on prior games."""
    if len(history) < 40 or len(teams) < 10:
        return {}, {}, 26.5, 2.8
    idx = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)
    n_g = len(history)
    X = np.zeros((2 * n_g, 2 * n_t + 2), dtype=np.float64)
    y = np.zeros(2 * n_g, dtype=np.float64)
    w_vec = np.zeros(2 * n_g, dtype=np.float64)

    for k, (ht, at, hs, as_, neu, wt) in enumerate(history):
        hi = idx.get(ht)
        ai = idx.get(at)
        if hi is None or ai is None:
            continue
        tot = hs + as_
        raw_m = hs - as_
        damp_m = math.copysign(min(abs(raw_m), 28.0) + 0.25 * max(0.0, abs(raw_m) - 28.0), raw_m)
        dh = max(0.0, 0.5 * (tot + damp_m))
        da = max(0.0, 0.5 * (tot - damp_m))
        hca_val = 0.0 if neu else 0.5

        r0 = 2 * k
        X[r0, hi] = 1.0
        X[r0, n_t + ai] = 1.0
        X[r0, 2 * n_t] = 1.0
        X[r0, 2 * n_t + 1] = hca_val
        y[r0] = dh
        w_vec[r0] = wt

        r1 = 2 * k + 1
        X[r1, ai] = 1.0
        X[r1, n_t + hi] = 1.0
        X[r1, 2 * n_t] = 1.0
        X[r1, 2 * n_t + 1] = -hca_val
        y[r1] = da
        w_vec[r1] = wt

    sw = np.sqrt(np.maximum(w_vec, 1e-6))
    Xw = X * sw[:, None]
    yw = y * sw
    A = Xw.T @ Xw
    reg = np.full(2 * n_t + 2, lam, dtype=np.float64)
    reg[2 * n_t] = 1e-3
    reg[2 * n_t + 1] = 2.0
    A[np.diag_indices_from(A)] += reg
    b = Xw.T @ yw
    try:
        beta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(A, b, rcond=None)[0]

    off_map = {t: float(beta[i]) for t, i in idx.items()}
    def_map = {t: float(beta[n_t + i]) for t, i in idx.items()}
    base_pts = float(np.clip(beta[2 * n_t], 18.0, 36.0))
    hca_pts = float(np.clip(beta[2 * n_t + 1], 0.5, 5.5))
    return off_map, def_map, base_pts, hca_pts


def build_leak_free_ncaaf_features(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Attach strictly pre-game chronological Elo, Ridge, EWMA, rest & Pythagorean luck features.

    Also returns exact post-final-game per-team snapshots for zero-drift live serving.
    """
    work = raw_df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()

    elo: dict[str, float] = {}
    games_played: dict[str, int] = {}
    wins: dict[str, int] = {}
    pts_for_sum: dict[str, float] = {}
    pts_ag_sum: dict[str, float] = {}
    ewma_pf: dict[str, float] = {}
    ewma_pa: dict[str, float] = {}
    short_diff: dict[str, float] = {}
    last_date: dict[str, pd.Timestamp] = {}

    ridge_history: list[tuple[str, str, float, float, int, float]] = []
    off_r: dict[str, float] = {}
    def_r: dict[str, float] = {}
    base_r = 26.5
    hca_r = 2.8

    cur_season: int | None = None
    last_ridge_refit = -999
    feats: list[dict[str, float]] = []

    for i, row in work.iterrows():
        season = int(row["season"])
        if cur_season is not None and season != cur_season:
            for t in list(elo.keys()):
                elo[t] = 0.65 * elo[t] + 0.35 * 1500.0
            ridge_history = [(h, a, hs, as_, neu, wt * 0.45) for h, a, hs, as_, neu, wt in ridge_history[-1600:]]
            last_ridge_refit = -999
        cur_season = season

        ht = str(row["home_team"])
        at = str(row["away_team"])
        neu = int(row["neutral_site"])
        gdate = pd.Timestamp(row["game_date"])

        if i - last_ridge_refit >= 45 and len(ridge_history) >= 40:
            teams_seen = sorted({h for h, *_ in ridge_history} | {a for _, a, *_ in ridge_history})
            off_r, def_r, base_r, hca_r = _fit_chronological_ridge(ridge_history[-1400:], teams_seen, lam=18.0)
            last_ridge_refit = i

        he = elo.get(ht, 1500.0)
        ae = elo.get(at, 1500.0)
        hca_elo = 0.0 if neu else 58.0
        ediff = (he + hca_elo) - ae
        eprob = 1.0 / (1.0 + 10.0 ** (-ediff / 400.0))
        emargin = ediff / 22.0

        h_gp = games_played.get(ht, 0)
        a_gp = games_played.get(at, 0)
        h_wp = wins.get(ht, 0) / h_gp if h_gp > 0 else 0.5
        a_wp = wins.get(at, 0) / a_gp if a_gp > 0 else 0.5

        h_pfa = pts_for_sum.get(ht, 0.0) / h_gp if h_gp > 0 else 26.5
        h_paa = pts_ag_sum.get(ht, 0.0) / h_gp if h_gp > 0 else 26.5
        a_pfa = pts_for_sum.get(at, 0.0) / a_gp if a_gp > 0 else 26.5
        a_paa = pts_ag_sum.get(at, 0.0) / a_gp if a_gp > 0 else 26.5

        h_pyth = (max(h_pfa, 1.0) ** 2.37) / (max(h_pfa, 1.0) ** 2.37 + max(h_paa, 1.0) ** 2.37)
        a_pyth = (max(a_pfa, 1.0) ** 2.37) / (max(a_pfa, 1.0) ** 2.37 + max(a_paa, 1.0) ** 2.37)

        h_rest = min(21.0, float((gdate - last_date[ht]).days)) if ht in last_date else 7.0
        a_rest = min(21.0, float((gdate - last_date[at]).days)) if at in last_date else 7.0

        h_ew_pf = ewma_pf.get(ht, 26.5)
        h_ew_pa = ewma_pa.get(ht, 26.5)
        a_ew_pf = ewma_pf.get(at, 26.5)
        a_ew_pa = ewma_pa.get(at, 26.5)

        h_sh_d = short_diff.get(ht, 0.0)
        a_sh_d = short_diff.get(at, 0.0)

        h_hca_r = 0.0 if neu else 0.5 * hca_r
        rh_exp = max(6.0, base_r + off_r.get(ht, 0.0) + def_r.get(at, 0.0) + h_hca_r)
        ra_exp = max(6.0, base_r + off_r.get(at, 0.0) + def_r.get(ht, 0.0) - h_hca_r)

        feats.append(
            {
                "home_prior_games": h_gp,
                "away_prior_games": a_gp,
                "home_prior_win_pct": h_wp,
                "away_prior_win_pct": a_wp,
                "home_rest_days": h_rest,
                "away_rest_days": a_rest,
                "rest_diff_home": h_rest - a_rest,
                "home_pts_for_avg": h_pfa,
                "home_pts_against_avg": h_paa,
                "home_pts_diff_avg": h_pfa - h_paa,
                "away_pts_for_avg": a_pfa,
                "away_pts_against_avg": a_paa,
                "away_pts_diff_avg": a_pfa - a_paa,
                "home_pts_for_ewma": h_ew_pf,
                "home_pts_against_ewma": h_ew_pa,
                "home_pts_diff_ewma": h_ew_pf - h_ew_pa,
                "away_pts_for_ewma": a_ew_pf,
                "away_pts_against_ewma": a_ew_pa,
                "away_pts_diff_ewma": a_ew_pf - a_ew_pa,
                "pts_diff_ewma_edge_home": (h_ew_pf - h_ew_pa) - (a_ew_pf - a_ew_pa),
                "home_pts_diff_short": h_sh_d,
                "away_pts_diff_short": a_sh_d,
                "short_diff_edge_home": h_sh_d - a_sh_d,
                "home_pyth_luck_pre": h_wp - h_pyth,
                "away_pyth_luck_pre": a_wp - a_pyth,
                "pyth_luck_diff_home": (h_wp - h_pyth) - (a_wp - a_pyth),
                "elo_home_pre": he,
                "elo_away_pre": ae,
                "elo_diff_home": ediff,
                "elo_prob_home": eprob,
                "elo_margin_home": emargin,
                "ridge_home_exp": rh_exp,
                "ridge_away_exp": ra_exp,
                "ridge_margin_home": rh_exp - ra_exp,
                "ridge_total_exp": rh_exp + ra_exp,
                "ridge_net_diff": (off_r.get(ht, 0.0) - def_r.get(ht, 0.0)) - (off_r.get(at, 0.0) - def_r.get(at, 0.0)),
            }
        )

        # Post-game updates
        hs = float(row["home_score"])
        as_ = float(row["away_score"])
        hwin = float(row["home_win"])
        margin = hs - as_
        mov_mult = math.log(abs(margin) + 1.0) * (2.2 / ((abs(ediff) * 0.001) + 2.2))
        k_elo = 24.0 * mov_mult
        delta = k_elo * (hwin - eprob)
        elo[ht] = he + delta
        elo[at] = ae - delta

        games_played[ht] = h_gp + 1
        games_played[at] = a_gp + 1
        wins[ht] = wins.get(ht, 0) + int(hwin)
        wins[at] = wins.get(at, 0) + int(1.0 - hwin)
        pts_for_sum[ht] = pts_for_sum.get(ht, 0.0) + hs
        pts_ag_sum[ht] = pts_ag_sum.get(ht, 0.0) + as_
        pts_for_sum[at] = pts_for_sum.get(at, 0.0) + as_
        pts_ag_sum[at] = pts_ag_sum.get(at, 0.0) + hs

        a_long = 0.24
        a_short = 0.45
        ewma_pf[ht] = hs if h_gp == 0 else (a_long * hs + (1 - a_long) * h_ew_pf)
        ewma_pa[ht] = as_ if h_gp == 0 else (a_long * as_ + (1 - a_long) * h_ew_pa)
        ewma_pf[at] = as_ if a_gp == 0 else (a_long * as_ + (1 - a_long) * a_ew_pf)
        ewma_pa[at] = hs if a_gp == 0 else (a_long * hs + (1 - a_long) * a_ew_pa)
        short_diff[ht] = margin if h_gp == 0 else (a_short * margin + (1 - a_short) * h_sh_d)
        short_diff[at] = -margin if a_gp == 0 else (a_short * (-margin) + (1 - a_short) * a_sh_d)

        last_date[ht] = gdate
        last_date[at] = gdate
        ridge_history.append((ht, at, hs, as_, neu, 1.0))

    # Build exact post-final-game per-team snapshots
    team_snaps: dict[str, dict[str, float]] = {}
    for t in sorted(games_played.keys()):
        gp = games_played[t]
        wp = wins.get(t, 0) / gp if gp > 0 else 0.5
        pfa = pts_for_sum.get(t, 0.0) / gp if gp > 0 else 26.5
        paa = pts_ag_sum.get(t, 0.0) / gp if gp > 0 else 26.5
        pyth = (max(pfa, 1.0) ** 2.37) / (max(pfa, 1.0) ** 2.37 + max(paa, 1.0) ** 2.37)
        pf_e = ewma_pf.get(t, 26.5)
        pa_e = ewma_pa.get(t, 26.5)
        team_snaps[t] = {
            "prior_games": gp,
            "prior_win_pct": round(wp, 6),
            "pts_for_avg": round(pfa, 4),
            "pts_against_avg": round(paa, 4),
            "pts_diff_avg": round(pfa - paa, 4),
            "pts_for_ewma": round(pf_e, 4),
            "pts_against_ewma": round(pa_e, 4),
            "pts_diff_ewma": round(pf_e - pa_e, 4),
            "pts_diff_short": round(short_diff.get(t, 0.0), 4),
            "pyth_luck_pre": round(wp - pyth, 6),
        }

    feat_df = pd.DataFrame(feats)
    return pd.concat([work.reset_index(drop=True), feat_df], axis=1), team_snaps


def fetch_and_cache_ncaaf(
    seasons: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026),
    *,
    force_refresh: bool = False,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Refresh and cache leak-free NCAAF FBS dataset (`ncaaf_games.csv` + `ncaaf_latest_state.json`)."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    csv_path = cdir / "ncaaf_games.csv"
    state_path = cdir / "ncaaf_latest_state.json"

    if csv_path.exists() and not force_refresh:
        age_h = (time.time() - csv_path.stat().st_mtime) / 3600.0
        if age_h < 6.0:
            return pd.read_csv(csv_path)

    # Fast incremental refresh if existing CSV has prior seasons; else full 5-season fetch
    now_dt = datetime.now(timezone.utc)
    cur_season = now_dt.year if now_dt.month >= 8 else now_dt.year - 1
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        raw_cols = [
            "game_id", "season", "week", "is_postseason", "game_date",
            "home_team", "away_team", "home_score", "away_score",
            "home_win", "margin_home", "total_points", "neutral_site",
            "is_conference_game", "market_spread_home", "market_total",
        ]
        if set(raw_cols).issubset(existing.columns):
            recent_rows: list[dict[str, Any]] = []
            for st, wk in ((2, 14), (2, 15), (2, 16), (3, 1)):
                recent_rows.extend(_fetch_week(cur_season, st, wk))
            if recent_rows:
                raw_df = pd.concat([existing[raw_cols], pd.DataFrame(recent_rows)], ignore_index=True)
                raw_df["espn_id"] = raw_df["game_id"].astype(str).str.rsplit("_", n=1).str[-1]
                raw_df = (
                    raw_df.drop_duplicates(subset=["espn_id"], keep="last")
                    .drop(columns=["espn_id"])
                    .sort_values(["game_date", "game_id"])
                    .reset_index(drop=True)
                )
            else:
                raw_df = existing[raw_cols].copy()
        else:
            raw_df = fetch_raw_ncaaf_games(seasons=seasons)
    else:
        raw_df = fetch_raw_ncaaf_games(seasons=seasons)

    full_df, team_snaps = build_leak_free_ncaaf_features(raw_df)
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    full_df.to_csv(tmp_csv, index=False)
    tmp_csv.replace(csv_path)

    state_payload = {
        "sport": "NCAAF",
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_games": int(len(full_df)),
        "max_game_date": str(full_df["game_date"].max()) if not full_df.empty else "",
        "team_snaps": team_snaps,
    }
    tmp_st = state_path.with_suffix(".json.tmp")
    tmp_st.write_text(json.dumps(state_payload, indent=2), encoding="utf-8")
    tmp_st.replace(state_path)
    return full_df
