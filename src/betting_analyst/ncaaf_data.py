"""Leak-Free NCAAF (FBS College Football) Historical Data, CFBD Enricher, Feature Pipeline & Team Resolver.

Downloads multi-season FBS college football results (regular season + bowls/CFP) from the
free public ESPN College Football Scoreboard API (`groups=80` = FBS), optionally enriches
with cached CFBD data (preseason 247Sports Talent Composite, preseason Returning Production,
prior-season `season-1` SP+ ratings, chronological game-level PPA/EPA, and evaluation-only
closing lines), computes strictly pre-game chronological features (zero lookahead), persists
`ncaaf_games.csv` + `ncaaf_latest_state.json`, and resolves Polymarket US / Pinnacle college
football team names to canonical ESPN abbreviations.
"""

from __future__ import annotations

import json
import math
import os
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
CFBD_BASE_URL = "https://api.collegefootballdata.com"

# Canonical ESPN FBS abbreviations -> aliases (school names, Polymarket labels, Pinnacle labels, CFBD names)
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
    "san jose state": "SJSU", "san jose st": "SJSU", "san jos state": "SJSU",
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
    "texas a m": "TA&M", "texas am": "TA&M", "texas a&m": "TA&M", "texas a and m": "TA&M", "aggies": "TA&M",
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

_CODE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "JVST": ("JXST",),
    "JXST": ("JVST",),
    "NCSU": ("NCST",),
    "NCST": ("NCSU",),
    "WIS": ("WISC",),
    "WISC": ("WIS",),
}

_P4_CONFERENCES: frozenset[str] = frozenset({"SEC", "Big Ten", "Big 12", "ACC"})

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
    """Resolve a Polymarket US / Pinnacle / CFBD college football team label to an ESPN dataset code."""
    known = {str(t).upper() for t in known_teams if str(t).strip()}
    raw = str(raw_name or "").strip()
    if not raw or not known:
        return None

    upper = raw.upper()
    hit = _pick_known(upper, known)
    if hit:
        return hit

    k_full = _norm_cfb_key(raw)
    k_no_uni = re.sub(r"^university of\s+", "", k_full).strip()
    raw_low = raw.lower().strip()
    for cand in (raw_low, k_full, k_no_uni):
        if cand in _STATIC_NCAAF_ALIASES:
            hit = _pick_known(_STATIC_NCAAF_ALIASES[cand], known)
            if hit:
                return hit

    tokens = k_no_uni.split()
    for drop in (1, 2):
        if len(tokens) > drop:
            prefix = " ".join(tokens[:-drop])
            if prefix in _STATIC_NCAAF_ALIASES:
                hit = _pick_known(_STATIC_NCAAF_ALIASES[prefix], known)
                if hit:
                    return hit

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


# ---------------------------------------------------------------------------
# CFBD Disk-Cached Priors, Per-Game PPA & Evaluation-Only Closing Lines
# ---------------------------------------------------------------------------
def _cfbd_school_to_code(
    school: str,
    cfbd_school_map: dict[str, str],
    known_teams: set[str],
    cache_dir: Path,
) -> str | None:
    k = _norm_cfb_key(school)
    if k in cfbd_school_map:
        hit = _pick_known(cfbd_school_map[k], known_teams)
        if hit:
            return hit
    return resolve_ncaaf_team(school, known_teams, cache_dir=cache_dir)


def _refresh_cfbd_postseason_ppa_if_configured(cfbd_dir: Path, cur_season: int) -> None:
    """Optionally refresh only current-season postseason PPA (1 API call) if CFBD_API_KEY is present and cache > 6h."""
    api_key = os.environ.get("CFBD_API_KEY", "").strip() or os.environ.get("CBBD_API_KEY", "").strip()
    if not api_key:
        return
    dest = cfbd_dir / f"ppa_post_{cur_season}.json"
    if dest.exists() and (time.time() - dest.stat().st_mtime) < 6.0 * 3600.0:
        return
    try:
        import requests

        r = requests.get(
            f"{CFBD_BASE_URL}/ppa/games",
            params={"year": cur_season, "seasonType": "postseason"},
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            timeout=20,
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list):
                cfbd_dir.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                tmp.replace(dest)
    except Exception:
        pass


def load_cfbd_enrichment(
    known_teams: Iterable[str],
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    seasons: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026),
) -> dict[str, Any]:
    """Load strictly leak-free CFBD priors, per-game PPA/EPA, and eval-only closing lines from disk cache.

    Never raises if CFBD cache is absent — gracefully returns empty maps for offline tests.
    """
    cdir = Path(cache_dir)
    cfbd_dir = cdir / "cfbd"
    known = {str(t).upper() for t in known_teams if str(t).strip()}
    empty = {
        "available": False,
        "talent": {},
        "returning": {},
        "prior_sp": {},
        "p4_teams": set(),
        "ppa_by_game": {},
        "lines_by_game": {},
    }
    if not cfbd_dir.exists():
        return empty

    now_dt = datetime.now(timezone.utc)
    cur_season = now_dt.year if now_dt.month >= 8 else now_dt.year - 1
    _refresh_cfbd_postseason_ppa_if_configured(cfbd_dir, cur_season)

    # 1. Build CFBD school name -> canonical ESPN abbr + Power-4 conference set
    cfbd_school_map: dict[str, str] = {}
    p4_teams: set[str] = set()
    teams_p = cfbd_dir / "teams_fbs_2026.json"
    if teams_p.exists():
        try:
            for t in json.loads(teams_p.read_text(encoding="utf-8")):
                abbr = str(t.get("abbreviation") or "").upper().strip()
                school = str(t.get("school") or "").strip()
                # Reconcile CFBD abbreviation to ESPN dataset code when they differ (e.g. M-OH, TA&M, JVST)
                canon = _pick_known(abbr, known) if abbr else None
                if not canon and school:
                    canon = resolve_ncaaf_team(school, known, cache_dir=cdir)
                if not canon:
                    continue
                for nm in [school, abbr] + list(t.get("alternateNames") or []):
                    kn = _norm_cfb_key(str(nm or ""))
                    if kn and kn not in cfbd_school_map:
                        cfbd_school_map[kn] = canon
                conf = str(t.get("conference") or "")
                if conf in _P4_CONFERENCES or canon == "ND":
                    p4_teams.add(canon)
        except Exception:
            pass

    talent: dict[tuple[int, str], float] = {}
    returning: dict[tuple[int, str], float] = {}
    prior_sp: dict[tuple[int, str], tuple[float, float, float]] = {}
    ppa_by_game: dict[tuple[str, str], dict[str, float]] = {}
    lines_by_game: dict[str, tuple[float | None, float | None]] = {}

    for y in seasons:
        # Preseason 247Sports Talent Composite (published Aug before Week 1 of season y)
        tp = cfbd_dir / f"talent_{y}.json"
        if tp.exists():
            try:
                for row in json.loads(tp.read_text(encoding="utf-8")):
                    code = _cfbd_school_to_code(str(row.get("team") or ""), cfbd_school_map, known, cdir)
                    val = row.get("talent")
                    if code and val is not None:
                        talent[(y, code)] = float(val)
            except Exception:
                pass

        # Preseason Returning Production (published before Week 1 of season y)
        rp = cfbd_dir / f"returning_{y}.json"
        if rp.exists():
            try:
                for row in json.loads(rp.read_text(encoding="utf-8")):
                    code = _cfbd_school_to_code(str(row.get("team") or ""), cfbd_school_map, known, cdir)
                    val = row.get("percentPPA")
                    if code and val is not None:
                        returning[(y, code)] = float(np.clip(float(val), 0.0, 1.2))
            except Exception:
                pass

        # Strictly PRIOR-season (y - 1) final SP+ ratings -> preseason prior for season y (ZERO leakage!)
        spp = cfbd_dir / f"sp_{y - 1}.json"
        if spp.exists():
            try:
                for row in json.loads(spp.read_text(encoding="utf-8")):
                    code = _cfbd_school_to_code(str(row.get("team") or ""), cfbd_school_map, known, cdir)
                    ov = row.get("rating")
                    off_r = (row.get("offense") or {}).get("rating")
                    def_r = (row.get("defense") or {}).get("rating")
                    if code and ov is not None:
                        prior_sp[(y, code)] = (
                            float(ov),
                            float(off_r) if off_r is not None else 27.0,
                            float(def_r) if def_r is not None else 27.0,
                        )
            except Exception:
                pass

        # Per-game PPA/EPA (joined by exact ESPN gameId, processed strictly chronologically!)
        for st in ("reg", "post"):
            pp = cfbd_dir / f"ppa_{st}_{y}.json"
            if not pp.exists():
                continue
            try:
                for row in json.loads(pp.read_text(encoding="utf-8")):
                    gid = str(row.get("gameId") or "").strip()
                    code = _cfbd_school_to_code(str(row.get("team") or ""), cfbd_school_map, known, cdir)
                    off = row.get("offense") or {}
                    defn = row.get("defense") or {}
                    if not gid or not code:
                        continue
                    o_ov = off.get("overall")
                    d_ov = defn.get("overall")
                    if o_ov is None or d_ov is None:
                        continue
                    ppa_by_game[(gid, code)] = {
                        "off_overall": float(o_ov),
                        "off_pass": float(off.get("passing") if off.get("passing") is not None else o_ov),
                        "off_rush": float(off.get("rushing") if off.get("rushing") is not None else o_ov),
                        "def_overall": float(d_ov),
                        "def_pass": float(defn.get("passing") if defn.get("passing") is not None else d_ov),
                        "def_rush": float(defn.get("rushing") if defn.get("rushing") is not None else d_ov),
                    }
            except Exception:
                pass

        # Evaluation-only closing spreads & totals (NEVER used as model features!)
        for st in ("reg", "post"):
            lp = cfbd_dir / f"lines_{st}_{y}.json"
            if not lp.exists():
                continue
            try:
                for row in json.loads(lp.read_text(encoding="utf-8")):
                    gid = str(row.get("id") or "").strip()
                    lns = row.get("lines") or []
                    if not gid or not lns:
                        continue
                    # Take median closing spread & total across providers (robust to single-book outliers)
                    sp_vals = []
                    tot_vals = []
                    for ln in lns:
                        sv = ln.get("spread")
                        tv = ln.get("overUnder")
                        if sv is not None:
                            try:
                                fv = float(sv)
                                if abs(fv) <= 75.0:
                                    sp_vals.append(fv)
                            except Exception:
                                pass
                        if tv is not None:
                            try:
                                fv = float(tv)
                                if 20.0 <= fv <= 110.0:
                                    tot_vals.append(fv)
                            except Exception:
                                pass
                    if sp_vals or tot_vals:
                        lines_by_game[gid] = (
                            float(np.median(sp_vals)) if sp_vals else None,
                            float(np.median(tot_vals)) if tot_vals else None,
                        )
            except Exception:
                pass

    return {
        "available": bool(talent or prior_sp or ppa_by_game),
        "talent": talent,
        "returning": returning,
        "prior_sp": prior_sp,
        "p4_teams": p4_teams,
        "ppa_by_game": ppa_by_game,
        "lines_by_game": lines_by_game,
    }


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
            jobs.append((s, 2, w))
        jobs.append((s, 3, 1))

    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_week, s, st, w) for s, st, w in jobs]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    if not all_rows:
        raise RuntimeError("No completed NCAAF games returned from ESPN API.")
    return (
        pd.DataFrame(all_rows)
        .drop_duplicates(subset=["game_id"])
        .sort_values(["game_date", "game_id"])
        .reset_index(drop=True)
    )


def _fit_chronological_ridge(
    history: list[tuple[str, str, float, float, int, float]],
    teams: list[str],
    lam: float = 18.0,
    damping_cap: float | None = 28.0,
    default_base: float = 26.5,
    base_clip: tuple[float, float] = (18.0, 36.0),
    hca_clip: tuple[float, float] = (0.5, 5.5),
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Fit opponent-adjusted offensive & defensive Ridge ratings strictly on prior games."""
    if len(history) < 40 or len(teams) < 10:
        return {}, {}, default_base, 0.0 if hca_clip[0] <= 0 else 2.8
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
        if damping_cap is not None:
            tot = hs + as_
            raw_m = hs - as_
            damp_m = math.copysign(min(abs(raw_m), damping_cap) + 0.25 * max(0.0, abs(raw_m) - damping_cap), raw_m)
            dh = max(0.0, 0.5 * (tot + damp_m))
            da = max(0.0, 0.5 * (tot - damp_m))
        else:
            dh, da = hs, as_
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
    base_pts = float(np.clip(beta[2 * n_t], base_clip[0], base_clip[1]))
    hca_pts = float(np.clip(beta[2 * n_t + 1], hca_clip[0], hca_clip[1]))
    return off_map, def_map, base_pts, hca_pts


def build_leak_free_ncaaf_features(
    raw_df: pd.DataFrame,
    *,
    cfbd: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Attach strictly pre-game chronological Elo, Talent-Elo, Ridge, PPA Ridge, SP+ priors & EWMA features.

    Preserves 100% of original ncaaf_v1 columns while adding leak-free CFBD features for ncaaf_v2.
    Also returns exact post-final-game per-team snapshots for zero-drift live serving.
    """
    work = raw_df.sort_values(["game_date", "game_id"]).reset_index(drop=True).copy()
    cfbd_d = cfbd or {}
    talent_map: dict[tuple[int, str], float] = cfbd_d.get("talent") or {}
    returning_map: dict[tuple[int, str], float] = cfbd_d.get("returning") or {}
    prior_sp_map: dict[tuple[int, str], tuple[float, float, float]] = cfbd_d.get("prior_sp") or {}
    p4_teams: set[str] = set(cfbd_d.get("p4_teams") or ())
    ppa_by_game: dict[tuple[str, str], dict[str, float]] = cfbd_d.get("ppa_by_game") or {}
    lines_by_game: dict[str, tuple[float | None, float | None]] = cfbd_d.get("lines_by_game") or {}

    # Fill evaluation-only closing lines from CFBD where missing (NEVER a model feature)
    if lines_by_game:
        sp_col = work["market_spread_home"].to_numpy(dtype=float, copy=True) if "market_spread_home" in work.columns else np.full(len(work), np.nan)
        tot_col = work["market_total"].to_numpy(dtype=float, copy=True) if "market_total" in work.columns else np.full(len(work), np.nan)
        for idx_i, gid in enumerate(work["game_id"].astype(str)):
            espn_id = gid.rsplit("_", 1)[-1]
            ln = lines_by_game.get(espn_id)
            if ln:
                if np.isnan(sp_col[idx_i]) and ln[0] is not None:
                    sp_col[idx_i] = float(ln[0])
                if np.isnan(tot_col[idx_i]) and ln[1] is not None:
                    tot_col[idx_i] = float(ln[1])
        work["market_spread_home"] = sp_col
        work["market_total"] = tot_col

    def _team_talent(season_i: int, tm: str) -> float:
        # Missing talent in CFBD is almost always an FCS opponent (~350 composite)
        if not talent_map:
            return 680.0
        if (season_i, tm) in talent_map:
            return float(talent_map[(season_i, tm)])
        # Fallback to prior season talent if an FBS school had a missing row
        if (season_i - 1, tm) in talent_map:
            return float(talent_map[(season_i - 1, tm)])
        return 350.0

    def _team_prior_sp(season_i: int, tm: str) -> tuple[float, float, float]:
        if not prior_sp_map:
            return 0.0, 27.0, 27.0
        if (season_i, tm) in prior_sp_map:
            return prior_sp_map[(season_i, tm)]
        return -22.0, 16.0, 38.0  # Unrated / FCS baseline in SP+ scale

    def _team_returning(season_i: int, tm: str) -> float:
        return float(returning_map.get((season_i, tm), 0.50))

    elo: dict[str, float] = {}
    talent_elo: dict[str, float] = {}
    games_played: dict[str, int] = {}
    season_games_played: dict[str, int] = {}
    wins: dict[str, int] = {}
    pts_for_sum: dict[str, float] = {}
    pts_ag_sum: dict[str, float] = {}
    ewma_pf: dict[str, float] = {}
    ewma_pa: dict[str, float] = {}
    short_diff: dict[str, float] = {}
    last_date: dict[str, pd.Timestamp] = {}

    # Chronological PPA EWMAs
    ewma_ppa_off: dict[str, float] = {}
    ewma_ppa_def: dict[str, float] = {}
    ewma_pass_ppa: dict[str, float] = {}
    ewma_rush_ppa: dict[str, float] = {}
    ppa_games_cnt: dict[str, int] = {}

    ridge_history: list[tuple[str, str, float, float, int, float]] = []
    cur_season_ridge_hist: list[tuple[str, str, float, float, int, float]] = []
    ppa_ridge_hist: list[tuple[str, str, float, float, int, float]] = []
    pass_ppa_ridge_hist: list[tuple[str, str, float, float, int, float]] = []
    rush_ppa_ridge_hist: list[tuple[str, str, float, float, int, float]] = []

    off_r: dict[str, float] = {}
    def_r: dict[str, float] = {}
    base_r = 26.5
    hca_r = 2.8

    cur_off_r: dict[str, float] = {}
    cur_def_r: dict[str, float] = {}

    ppa_off_r: dict[str, float] = {}
    ppa_def_r: dict[str, float] = {}
    ppa_base_r = 0.08
    ppa_hca_r = 0.03
    pass_ppa_off_r: dict[str, float] = {}
    pass_ppa_def_r: dict[str, float] = {}
    rush_ppa_off_r: dict[str, float] = {}
    rush_ppa_def_r: dict[str, float] = {}

    cur_season: int | None = None
    last_ridge_refit = -999
    last_ppa_refit = -999
    feats: list[dict[str, float]] = []

    for i, row in work.iterrows():
        season = int(row["season"])
        if cur_season is not None and season != cur_season:
            for t in list(elo.keys()):
                elo[t] = 0.65 * elo[t] + 0.35 * 1500.0
            for t in list(talent_elo.keys()):
                t_anchor = 1500.0 + 0.65 * (_team_talent(season, t) - 680.0)
                sp_ov, _, _ = _team_prior_sp(season, t)
                prior_anchor = 0.60 * t_anchor + 0.40 * (1500.0 + 14.0 * sp_ov)
                talent_elo[t] = 0.50 * talent_elo[t] + 0.50 * prior_anchor
            season_games_played.clear()
            ridge_history = [(h, a, hs, as_, neu, wt * 0.45) for h, a, hs, as_, neu, wt in ridge_history[-1600:]]
            ppa_ridge_hist = [(h, a, hp, ap, neu, wt * 0.40) for h, a, hp, ap, neu, wt in ppa_ridge_hist[-1600:]]
            pass_ppa_ridge_hist = [(h, a, hp, ap, neu, wt * 0.40) for h, a, hp, ap, neu, wt in pass_ppa_ridge_hist[-1600:]]
            rush_ppa_ridge_hist = [(h, a, hp, ap, neu, wt * 0.40) for h, a, hp, ap, neu, wt in rush_ppa_ridge_hist[-1600:]]
            cur_season_ridge_hist = []
            cur_off_r, cur_def_r = {}, {}
            last_ridge_refit = -999
            last_ppa_refit = -999
        cur_season = season

        ht = str(row["home_team"])
        at = str(row["away_team"])
        neu = int(row["neutral_site"])
        gdate = pd.Timestamp(row["game_date"])
        espn_id = str(row["game_id"]).rsplit("_", 1)[-1]

        if i - last_ridge_refit >= 45 and len(ridge_history) >= 40:
            teams_seen = sorted({h for h, *_ in ridge_history} | {a for _, a, *_ in ridge_history})
            off_r, def_r, base_r, hca_r = _fit_chronological_ridge(ridge_history[-1400:], teams_seen, lam=18.0)
            if len(cur_season_ridge_hist) >= 60:
                c_teams = sorted({h for h, *_ in cur_season_ridge_hist} | {a for _, a, *_ in cur_season_ridge_hist})
                cur_off_r, cur_def_r, _, _ = _fit_chronological_ridge(cur_season_ridge_hist, c_teams, lam=22.0)
            last_ridge_refit = i

        if i - last_ppa_refit >= 45 and len(ppa_ridge_hist) >= 40:
            p_teams = sorted({h for h, *_ in ppa_ridge_hist} | {a for _, a, *_ in ppa_ridge_hist})
            ppa_off_r, ppa_def_r, ppa_base_r, ppa_hca_r = _fit_chronological_ridge(
                ppa_ridge_hist[-1400:], p_teams, lam=16.0, damping_cap=None, default_base=0.08,
                base_clip=(-0.5, 0.6), hca_clip=(-0.05, 0.20),
            )
            pass_ppa_off_r, pass_ppa_def_r, _, _ = _fit_chronological_ridge(
                pass_ppa_ridge_hist[-1400:], p_teams, lam=20.0, damping_cap=None, default_base=0.10,
                base_clip=(-0.6, 0.7), hca_clip=(-0.05, 0.20),
            )
            rush_ppa_off_r, rush_ppa_def_r, _, _ = _fit_chronological_ridge(
                rush_ppa_ridge_hist[-1400:], p_teams, lam=20.0, damping_cap=None, default_base=0.06,
                base_clip=(-0.6, 0.7), hca_clip=(-0.05, 0.20),
            )
            last_ppa_refit = i

        h_tal = _team_talent(season, ht)
        a_tal = _team_talent(season, at)
        h_sp, h_sp_off, h_sp_def = _team_prior_sp(season, ht)
        a_sp, a_sp_off, a_sp_def = _team_prior_sp(season, at)
        h_ret = _team_returning(season, ht)
        a_ret = _team_returning(season, at)
        h_p4 = 1 if ht in p4_teams else 0
        a_p4 = 1 if at in p4_teams else 0

        he = elo.get(ht, 1500.0)
        ae = elo.get(at, 1500.0)
        hca_elo = 0.0 if neu else 58.0
        ediff = (he + hca_elo) - ae
        eprob = 1.0 / (1.0 + 10.0 ** (-ediff / 400.0))
        emargin = ediff / 22.0

        # Talent + Prior-SP+ anchored Elo
        h_init_telo = 0.60 * (1500.0 + 0.65 * (h_tal - 680.0)) + 0.40 * (1500.0 + 14.0 * h_sp)
        a_init_telo = 0.60 * (1500.0 + 0.65 * (a_tal - 680.0)) + 0.40 * (1500.0 + 14.0 * a_sp)
        hte = talent_elo.get(ht, h_init_telo)
        ate = talent_elo.get(at, a_init_telo)
        tediff = (hte + hca_elo) - ate
        teprob = 1.0 / (1.0 + 10.0 ** (-tediff / 400.0))

        h_gp = games_played.get(ht, 0)
        a_gp = games_played.get(at, 0)
        h_sgp = season_games_played.get(ht, 0)
        a_sgp = season_games_played.get(at, 0)
        min_sgp = min(h_sgp, a_sgp)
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
        r_net_diff = (off_r.get(ht, 0.0) - def_r.get(ht, 0.0)) - (off_r.get(at, 0.0) - def_r.get(at, 0.0))
        cur_r_net_diff = (
            (cur_off_r.get(ht, 0.0) - cur_def_r.get(ht, 0.0)) - (cur_off_r.get(at, 0.0) - cur_def_r.get(at, 0.0))
            if (ht in cur_off_r and at in cur_off_r)
            else r_net_diff
        )

        # Pre-game PPA EWMAs & Opponent-Adjusted PPA Ridge
        h_ppa_o = ewma_ppa_off.get(ht, 0.05)
        h_ppa_d = ewma_ppa_def.get(ht, 0.05)
        a_ppa_o = ewma_ppa_off.get(at, 0.05)
        a_ppa_d = ewma_ppa_def.get(at, 0.05)
        h_pass_p = ewma_pass_ppa.get(ht, 0.05)
        a_pass_p = ewma_pass_ppa.get(at, 0.05)
        h_rush_p = ewma_rush_ppa.get(ht, 0.05)
        a_rush_p = ewma_rush_ppa.get(at, 0.05)

        h_ppa_hca = 0.0 if neu else 0.5 * ppa_hca_r
        ppa_rh = ppa_base_r + ppa_off_r.get(ht, 0.0) + ppa_def_r.get(at, 0.0) + h_ppa_hca
        ppa_ra = ppa_base_r + ppa_off_r.get(at, 0.0) + ppa_def_r.get(ht, 0.0) - h_ppa_hca
        ppa_r_net = (ppa_off_r.get(ht, 0.0) - ppa_def_r.get(ht, 0.0)) - (ppa_off_r.get(at, 0.0) - ppa_def_r.get(at, 0.0))
        pass_ppa_r_net = (pass_ppa_off_r.get(ht, 0.0) - pass_ppa_def_r.get(ht, 0.0)) - (pass_ppa_off_r.get(at, 0.0) - pass_ppa_def_r.get(at, 0.0))
        rush_ppa_r_net = (rush_ppa_off_r.get(ht, 0.0) - rush_ppa_def_r.get(ht, 0.0)) - (rush_ppa_off_r.get(at, 0.0) - rush_ppa_def_r.get(at, 0.0))

        # Raw current-game PPA (recorded strictly for downstream live Ridge fitting, NEVER a model feature!)
        h_gpa = ppa_by_game.get((espn_id, ht))
        a_gpa = ppa_by_game.get((espn_id, at))
        raw_ppa_h = float(h_gpa["off_overall"]) if h_gpa else (float(a_gpa["def_overall"]) if a_gpa else np.nan)
        raw_ppa_a = float(a_gpa["off_overall"]) if a_gpa else (float(h_gpa["def_overall"]) if h_gpa else np.nan)
        raw_pass_h = float(h_gpa["off_pass"]) if h_gpa else (float(a_gpa["def_pass"]) if a_gpa else np.nan)
        raw_pass_a = float(a_gpa["off_pass"]) if a_gpa else (float(h_gpa["def_pass"]) if h_gpa else np.nan)
        raw_rush_h = float(h_gpa["off_rush"]) if h_gpa else (float(a_gpa["def_rush"]) if a_gpa else np.nan)
        raw_rush_a = float(a_gpa["off_rush"]) if a_gpa else (float(h_gpa["def_rush"]) if h_gpa else np.nan)

        sp_decay = math.exp(-min_sgp / 8.0)

        feats.append(
            {
                "home_prior_games": h_gp,
                "away_prior_games": a_gp,
                "home_season_games": h_sgp,
                "away_season_games": a_sgp,
                "min_season_games": min_sgp,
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
                "ridge_net_diff": r_net_diff,
                "cur_ridge_net_diff": cur_r_net_diff,
                # CFBD Preseason Structural Priors (strictly pre-Week-1!)
                "home_talent": round(h_tal / 100.0, 4),
                "away_talent": round(a_tal / 100.0, 4),
                "talent_diff_home": round((h_tal - a_tal) / 100.0, 4),
                "home_is_p4": h_p4,
                "away_is_p4": a_p4,
                "p4_diff_home": h_p4 - a_p4,
                "home_prior_sp": round(h_sp, 3),
                "away_prior_sp": round(a_sp, 3),
                "prior_sp_diff_home": round(h_sp - a_sp, 3),
                "prior_sp_decayed_diff_home": round((h_sp - a_sp) * sp_decay, 3),
                "prior_sp_off_diff_home": round(h_sp_off - a_sp_off, 3),
                "prior_sp_def_diff_home": round(a_sp_def - h_sp_def, 3),  # lower SP+ def rating is better
                "home_returning_ppa": round(h_ret, 4),
                "away_returning_ppa": round(a_ret, 4),
                "returning_ppa_diff_home": round(h_ret - a_ret, 4),
                "talent_elo_home_pre": round(hte, 2),
                "talent_elo_away_pre": round(ate, 2),
                "talent_elo_diff_home": round(tediff, 2),
                "talent_elo_prob_home": round(teprob, 6),
                # Chronological PPA/EPA Efficiency Features (strictly prior games!)
                "home_ppa_off_ewma": round(h_ppa_o, 5),
                "home_ppa_def_ewma": round(h_ppa_d, 5),
                "away_ppa_off_ewma": round(a_ppa_o, 5),
                "away_ppa_def_ewma": round(a_ppa_d, 5),
                "ppa_net_ewma_diff_home": round((h_ppa_o - h_ppa_d) - (a_ppa_o - a_ppa_d), 5),
                "home_pass_ppa_ewma": round(h_pass_p, 5),
                "away_pass_ppa_ewma": round(a_pass_p, 5),
                "pass_ppa_ewma_diff_home": round(h_pass_p - a_pass_p, 5),
                "home_rush_ppa_ewma": round(h_rush_p, 5),
                "away_rush_ppa_ewma": round(a_rush_p, 5),
                "rush_ppa_ewma_diff_home": round(h_rush_p - a_rush_p, 5),
                "ppa_ridge_home": round(ppa_rh, 5),
                "ppa_ridge_away": round(ppa_ra, 5),
                "ppa_ridge_net_diff": round(ppa_r_net, 5),
                "pass_ppa_ridge_net_diff": round(pass_ppa_r_net, 5),
                "rush_ppa_ridge_net_diff": round(rush_ppa_r_net, 5),
                # Raw per-game PPA (for live Ridge fitting ONLY, never a model feature)
                "raw_game_ppa_home": raw_ppa_h,
                "raw_game_ppa_away": raw_ppa_a,
                "raw_game_pass_ppa_home": raw_pass_h,
                "raw_game_pass_ppa_away": raw_pass_a,
                "raw_game_rush_ppa_home": raw_rush_h,
                "raw_game_rush_ppa_away": raw_rush_a,
            }
        )

        # --- POST-GAME STATE UPDATES (strictly AFTER recording pre-game features) ---
        hs = float(row["home_score"])
        as_ = float(row["away_score"])
        hwin = float(row["home_win"])
        margin = hs - as_
        mov_mult = math.log(abs(margin) + 1.0) * (2.2 / ((abs(ediff) * 0.001) + 2.2))
        delta = 24.0 * mov_mult * (hwin - eprob)
        elo[ht] = he + delta
        elo[at] = ae - delta

        t_mov = math.log(abs(margin) + 1.0) * (2.2 / ((abs(tediff) * 0.001) + 2.2))
        t_delta = 24.0 * t_mov * (hwin - teprob)
        talent_elo[ht] = hte + t_delta
        talent_elo[at] = ate - t_delta

        games_played[ht] = h_gp + 1
        games_played[at] = a_gp + 1
        season_games_played[ht] = h_sgp + 1
        season_games_played[at] = a_sgp + 1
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

        # Update chronological PPA EWMAs & PPA Ridge history when per-game PPA is available
        a_ppa = 0.25
        if np.isfinite(raw_ppa_h) and np.isfinite(raw_ppa_a):
            hc_p = ppa_games_cnt.get(ht, 0)
            ac_p = ppa_games_cnt.get(at, 0)
            ewma_ppa_off[ht] = raw_ppa_h if hc_p == 0 else (a_ppa * raw_ppa_h + (1 - a_ppa) * h_ppa_o)
            ewma_ppa_def[ht] = raw_ppa_a if hc_p == 0 else (a_ppa * raw_ppa_a + (1 - a_ppa) * h_ppa_d)
            ewma_ppa_off[at] = raw_ppa_a if ac_p == 0 else (a_ppa * raw_ppa_a + (1 - a_ppa) * a_ppa_o)
            ewma_ppa_def[at] = raw_ppa_h if ac_p == 0 else (a_ppa * raw_ppa_h + (1 - a_ppa) * a_ppa_d)
            if np.isfinite(raw_pass_h) and np.isfinite(raw_pass_a):
                ewma_pass_ppa[ht] = raw_pass_h if hc_p == 0 else (a_ppa * raw_pass_h + (1 - a_ppa) * h_pass_p)
                ewma_pass_ppa[at] = raw_pass_a if ac_p == 0 else (a_ppa * raw_pass_a + (1 - a_ppa) * a_pass_p)
                pass_ppa_ridge_hist.append((ht, at, float(raw_pass_h), float(raw_pass_a), neu, 1.0))
            if np.isfinite(raw_rush_h) and np.isfinite(raw_rush_a):
                ewma_rush_ppa[ht] = raw_rush_h if hc_p == 0 else (a_ppa * raw_rush_h + (1 - a_ppa) * h_rush_p)
                ewma_rush_ppa[at] = raw_rush_a if ac_p == 0 else (a_ppa * raw_rush_a + (1 - a_ppa) * a_rush_p)
                rush_ppa_ridge_hist.append((ht, at, float(raw_rush_h), float(raw_rush_a), neu, 1.0))
            ppa_games_cnt[ht] = hc_p + 1
            ppa_games_cnt[at] = ac_p + 1
            ppa_ridge_hist.append((ht, at, float(raw_ppa_h), float(raw_ppa_a), neu, 1.0))

        last_date[ht] = gdate
        last_date[at] = gdate
        ridge_history.append((ht, at, hs, as_, neu, 1.0))
        cur_season_ridge_hist.append((ht, at, hs, as_, neu, 1.0))

    # Build exact post-final-game per-team snapshots for zero-drift live serving
    max_s = int(work["season"].max()) if not work.empty else 2026
    team_snaps: dict[str, dict[str, float]] = {}
    for t in sorted(games_played.keys()):
        gp = games_played[t]
        sgp = season_games_played.get(t, 0)
        wp = wins.get(t, 0) / gp if gp > 0 else 0.5
        pfa = pts_for_sum.get(t, 0.0) / gp if gp > 0 else 26.5
        paa = pts_ag_sum.get(t, 0.0) / gp if gp > 0 else 26.5
        pyth = (max(pfa, 1.0) ** 2.37) / (max(pfa, 1.0) ** 2.37 + max(paa, 1.0) ** 2.37)
        pf_e = ewma_pf.get(t, 26.5)
        pa_e = ewma_pa.get(t, 26.5)
        t_tal = _team_talent(max_s, t)
        t_sp, t_sp_off, t_sp_def = _team_prior_sp(max_s, t)
        t_ret = _team_returning(max_s, t)
        t_init_telo = 0.60 * (1500.0 + 0.65 * (t_tal - 680.0)) + 0.40 * (1500.0 + 14.0 * t_sp)
        team_snaps[t] = {
            "prior_games": gp,
            "season_games": sgp,
            "prior_win_pct": round(wp, 6),
            "pts_for_avg": round(pfa, 4),
            "pts_against_avg": round(paa, 4),
            "pts_diff_avg": round(pfa - paa, 4),
            "pts_for_ewma": round(pf_e, 4),
            "pts_against_ewma": round(pa_e, 4),
            "pts_diff_ewma": round(pf_e - pa_e, 4),
            "pts_diff_short": round(short_diff.get(t, 0.0), 4),
            "pyth_luck_pre": round(wp - pyth, 6),
            "talent": round(t_tal / 100.0, 4),
            "is_p4": 1 if t in p4_teams else 0,
            "prior_sp": round(t_sp, 3),
            "prior_sp_off": round(t_sp_off, 3),
            "prior_sp_def": round(t_sp_def, 3),
            "returning_ppa": round(t_ret, 4),
            "talent_elo_pre": round(talent_elo.get(t, t_init_telo), 2),
            "ppa_off_ewma": round(ewma_ppa_off.get(t, 0.05), 5),
            "ppa_def_ewma": round(ewma_ppa_def.get(t, 0.05), 5),
            "pass_ppa_ewma": round(ewma_pass_ppa.get(t, 0.05), 5),
            "rush_ppa_ewma": round(ewma_rush_ppa.get(t, 0.05), 5),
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

    known = set(raw_df["home_team"].dropna().astype(str)) | set(raw_df["away_team"].dropna().astype(str))
    cfbd = load_cfbd_enrichment(known, cache_dir=cdir, seasons=seasons)
    full_df, team_snaps = build_leak_free_ncaaf_features(raw_df, cfbd=cfbd)

    tmp_csv = csv_path.with_suffix(".csv.tmp")
    full_df.to_csv(tmp_csv, index=False)
    tmp_csv.replace(csv_path)

    state_payload = {
        "sport": "NCAAF",
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_games": int(len(full_df)),
        "max_game_date": str(full_df["game_date"].max()) if not full_df.empty else "",
        "cfbd_enriched": bool(cfbd.get("available")),
        "team_snaps": team_snaps,
    }
    tmp_st = state_path.with_suffix(".json.tmp")
    tmp_st.write_text(json.dumps(state_payload, indent=2), encoding="utf-8")
    tmp_st.replace(state_path)
    return full_df
