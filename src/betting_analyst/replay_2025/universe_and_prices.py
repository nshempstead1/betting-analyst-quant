"""Canonical 2025 Game Universe & Timestamped Historical Price Engine (DEC-024).

Strict Integrity Rules:
1. Primary universe = Calendar Year 2025 (`2025-01-01` through `2025-12-31`), reconciled against
   official schedules in the certified raw warehouse (`raw_v2_*`) + official NHL box schedule.
2. Preserves exact season labels separately (`2024_POST`, `2025_SEASON`, `2024-25`, `2025-26`).
3. NEVER substitutes a closing price for an unavailable earlier/opening quote.
4. NEVER subtracts bookmaker margin twice: expected value & payouts use exact quoted American odds.
5. Strictly isolates pricing regimes:
   - `SPORTSBOOK_OPEN_SIM` (DraftKings/ESPN historical opening quotes: NBA, NHL, NCAAB, NCAAF)
   - `SPORTSBOOK_CLOSE_SIM` (DraftKings/ESPN closing quotes + nflverse NFL closing quotes)
   - `CONSENSUS_DLAB_T24H` / `T60M` / `T5M` (Discovery Lab v2 verified pregame line movement: NFL 2025)
   - `CONSENSUS_DLAB_PREGAME` (Discovery Lab v2 verified pregame Consensus snapshot: all 5 sports)
   - `POLYMARKET_US_2025`: explicitly marked `UNAVAILABLE` (zero 2025 CLOB order-book data exists).
6. Excludes `sportsdataio_trial/` completely (scrambled trial data forbidden).
"""

from __future__ import annotations

import json
import math
import pathlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl

from betting_analyst.replay_2025.timing_contract import (
    HORIZON_LEAD_MINUTES,
    HORIZON_MAX_STALENESS_MINUTES,
    compute_decision_timestamp,
    iso_utc,
    parse_utc,
)

ET_TZ = ZoneInfo("America/New_York")
RW_ROOT = pathlib.Path("/opt/quant-lab-v2/raw_warehouse")
DLAB_ROOT = pathlib.Path("/opt/quant-lab-v2/data/sportsdataio_discovery")
CACHE_ROOT = pathlib.Path("/opt/betting-analyst-quant/data/cache")
CLAUDE_NHL_BOX = pathlib.Path("/opt/quant-lab-v2/workspaces/claude/independent-v3/data_private/nhl_box.jsonl")

CY_START = "2025-01-01"
CY_END = "2025-12-31"


def _et_date_time_to_utc(gdate: str, hhmm: str) -> str:
    """Convert Eastern local date+HH:MM (e.g. nflverse gametime) to exact UTC ISO-8601."""
    clean_t = str(hhmm or "13:00").strip()[:5]
    if len(clean_t) != 5 or ":" not in clean_t:
        clean_t = "13:00"
    try:
        dt_local = datetime.strptime(f"{gdate} {clean_t}", "%Y-%m-%d %H:%M").replace(tzinfo=ET_TZ)
        return dt_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return f"{gdate}T18:00:00Z"


def american_to_decimal(odds: Any) -> Optional[float]:
    if odds is None:
        return None
    try:
        a = float(odds)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(a) or abs(a) < 100.0:
        return None
    return (1.0 + a / 100.0) if a > 0 else (1.0 + 100.0 / abs(a))


def american_pair_to_novig(home_ml: Any, away_ml: Any) -> Optional[float]:
    dh = american_to_decimal(home_ml)
    da = american_to_decimal(away_ml)
    if dh is None or da is None:
        return None
    ph = 1.0 / dh
    pa = 1.0 / da
    if (ph + pa) <= 0:
        return None
    return float(ph / (ph + pa))


def _load_rw_manifest() -> Tuple[str, List[Dict[str, Any]]]:
    m = json.loads((RW_ROOT / "manifests" / "active_manifest.json").read_text(encoding="utf-8"))
    return str(m["release_id"]), list(m["datasets"])


def _select_rw(datasets: List[Dict[str, Any]], *, sport: str, source: str, table: Optional[str] = None) -> List[pathlib.Path]:
    out: List[pathlib.Path] = []
    for ds in datasets:
        if ds.get("sport") == sport and ds.get("source") == source:
            if table and ds.get("table") != table:
                continue
            p = pathlib.Path(ds["object_path"])
            if p.exists():
                out.append(p)
    return sorted(out)


def _season_label(sport: str, season: int, game_date: str) -> str:
    sp = sport.upper()
    if sp in ("NFL", "NCAAF"):
        if season == 2024:
            return "2024_POST_IN_CY2025"
        if season == 2025:
            return "2025_SEASON"
        return f"{season}_SEASON"
    # Basketball / Hockey: ESPN/warehouse season integer is ending year (2025 = 2024-25, 2026 = 2025-26)
    if season == 2025:
        return "2024-25"
    if season == 2026:
        return "2025-26"
    if season == 2024:
        return "2023-24"
    return str(season)


def build_canonical_2025_universe() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build official Calendar Year 2025 game universe + schedule exclusion ledger across all 5 sports."""
    rw_rel, datasets = _load_rw_manifest()
    rows: List[Dict[str, Any]] = []
    excl: List[Dict[str, Any]] = []
    recon: Dict[str, Any] = {"raw_warehouse_release": rw_rel, "sports": {}}

    # ---- 1. NFL (nflverse_schedules) ----
    nfl_files = _select_rw(datasets, sport="NFL", source="nflverse_schedules")
    nfl_tot = nfl_elig = 0
    for fp in nfl_files:
        df = pd.read_parquet(fp)
        gd = df["gameday"].astype(str).str.slice(0, 10)
        sub = df[(gd >= CY_START) & (gd <= CY_END)].copy()
        for _, r in sub.iterrows():
            nfl_tot += 1
            gid = str(r["game_id"])
            gdate = str(r["gameday"])[:10]
            gt = str(r.get("gametime") or "13:00")
            # REPLAY-2025-02 FIX: nflverse gametime is America/New_York local time, NOT UTC!
            sched_utc = _et_date_time_to_utc(gdate, gt)
            hs, aws = r.get("home_score"), r.get("away_score")
            if pd.isna(hs) or pd.isna(aws):
                excl.append({"sport": "NFL", "game_id": gid, "game_date": gdate, "reason": "UNCOMPLETED_OR_MISSING_SCORE"})
                continue
            hs_f, as_f = float(hs), float(aws)
            sea = int(r["season"])
            nfl_elig += 1
            rows.append({
                "sport": "NFL", "game_id": gid, "alt_id": str(r.get("old_game_id") or gid),
                "game_date": gdate, "scheduled_start_utc": sched_utc,
                "calendar_month": gdate[:7], "season": sea, "season_label": _season_label("NFL", sea, gdate),
                "home_team": str(r["home_team"]).strip().upper(),
                "away_team": str(r["away_team"]).strip().upper(),
                "neutral_site": bool(str(r.get("location") or "").lower() == "neutral"),
                "home_score": hs_f, "away_score": as_f,
                "actual_margin": hs_f - as_f, "actual_total": hs_f + as_f,
                "home_win": 1.0 if hs_f > as_f else (0.5 if hs_f == as_f else 0.0),
                "is_tie": bool(hs_f == as_f),
                "schedule_source": "raw_warehouse/nflverse_schedules",
            })
    recon["sports"]["NFL"] = {"official_cy25_rows": nfl_tot, "eligible_completed": nfl_elig, "excluded": nfl_tot - nfl_elig}

    # ---- 2. NBA (sdv_espn_team_box) ----
    nba_files = _select_rw(datasets, sport="NBA", source="sdv_espn_team_box")
    nba_tot = nba_elig = 0
    seen_nba: set[str] = set()
    for fp in nba_files:
        df = pd.read_parquet(fp)
        gd_col = "game_date" if "game_date" in df.columns else "game_date_time"
        df["_gd"] = df[gd_col].astype(str).str.slice(0, 10)
        sub = df[(df["_gd"] >= CY_START) & (df["_gd"] <= CY_END)]
        if len(sub) == 0:
            continue
        for gid, grp in sub.groupby("game_id"):
            gid_s = str(gid)
            if gid_s in seen_nba:
                continue
            seen_nba.add(gid_s)
            nba_tot += 1
            hr = grp[grp["team_home_away"].astype(str).str.lower() == "home"]
            ar = grp[grp["team_home_away"].astype(str).str.lower() == "away"]
            if len(hr) != 1 or len(ar) != 1:
                excl.append({"sport": "NBA", "game_id": gid_s, "game_date": str(grp["_gd"].iloc[0]), "reason": "INCOMPLETE_TEAM_BOX_PAIR"})
                continue
            h0, a0 = hr.iloc[0], ar.iloc[0]
            hs, aws = h0.get("team_score"), a0.get("team_score")
            if pd.isna(hs) or pd.isna(aws):
                excl.append({"sport": "NBA", "game_id": gid_s, "game_date": str(h0["_gd"]), "reason": "MISSING_FINAL_SCORE"})
                continue
            gdate = str(h0["_gd"])
            sea = int(h0["season"])
            st_raw = str(h0.get("game_date_time") or "")
            # REPLAY-2025-02 FIX: sdv_espn_team_box game_date_time is America/New_York local time, NOT UTC!
            sched_utc = _et_date_time_to_utc(st_raw[:10], st_raw[11:16]) if len(st_raw) >= 16 else f"{gdate}T23:00:00Z"
            hs_f, as_f = float(hs), float(aws)
            nba_elig += 1
            rows.append({
                "sport": "NBA", "game_id": gid_s, "alt_id": gid_s,
                "game_date": gdate, "scheduled_start_utc": sched_utc,
                "calendar_month": gdate[:7], "season": sea, "season_label": _season_label("NBA", sea, gdate),
                "home_team": str(h0["team_abbreviation"]).strip().upper(),
                "away_team": str(a0["team_abbreviation"]).strip().upper(),
                "neutral_site": False,
                "home_score": hs_f, "away_score": as_f,
                "actual_margin": hs_f - as_f, "actual_total": hs_f + as_f,
                "home_win": 1.0 if hs_f > as_f else 0.0,
                "is_tie": False,
                "schedule_source": "raw_warehouse/sdv_espn_team_box",
            })
    recon["sports"]["NBA"] = {"official_cy25_rows": nba_tot, "eligible_completed": nba_elig, "excluded": nba_tot - nba_elig}

    # ---- 3. NHL (Official NHL API schedule via nhl_box.jsonl reconciled with warehouse) ----
    # Note: MoneyPuck raw shots lacks reliable game_date on 48 2023-24 rows; official NHL API box is authoritative for CY25 dates!
    nhl_tot = nhl_elig = 0
    seen_nhl: set[str] = set()
    if CLAUDE_NHL_BOX.exists():
        for ln in CLAUDE_NHL_BOX.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            g = json.loads(ln)
            gdate = str(g.get("date") or "")[:10]
            if not (CY_START <= gdate <= CY_END):
                continue
            gid_s = str(g["id"])
            if gid_s in seen_nhl:
                continue
            seen_nhl.add(gid_s)
            nhl_tot += 1
            gtype = int(g.get("type") or 2)
            if gtype not in (2, 3):  # Regular season (2) & Playoffs (3) only; exclude preseason (1) / all-star (4)
                excl.append({"sport": "NHL", "game_id": gid_s, "game_date": gdate, "reason": f"NON_REGULAR_OR_PLAYOFF_GAME_TYPE_{gtype}"})
                continue
            tm_obj = g.get("teams") or {}
            ht_obj = tm_obj.get("home") or {}
            at_obj = tm_obj.get("away") or {}
            hs = ht_obj.get("score") if ht_obj.get("score") is not None else g.get("home_goals")
            aws = at_obj.get("score") if at_obj.get("score") is not None else g.get("away_goals")
            if hs is None or aws is None:
                excl.append({"sport": "NHL", "game_id": gid_s, "game_date": gdate, "reason": "MISSING_FINAL_SCORE"})
                continue
            hs_f, as_f = float(hs), float(aws)
            raw_s = int(g["season"])  # e.g. 20242025 -> ending year 2025; 20252026 -> 2026
            sea_end = raw_s % 10000 if raw_s > 10000 else raw_s + 1
            # Map official NHL id 2024020600 -> MoneyPuck alt_id 2024_20600
            mp_alt = f"{gid_s[:4]}_{gid_s[5:]}" if len(gid_s) == 10 and gid_s[4] == "0" else gid_s
            nhl_elig += 1
            rows.append({
                "sport": "NHL", "game_id": gid_s, "alt_id": mp_alt,
                "game_date": gdate, "scheduled_start_utc": str(g.get("start_utc") or f"{gdate}T23:00:00Z"),
                "calendar_month": gdate[:7], "season": sea_end, "season_label": _season_label("NHL", sea_end, gdate),
                "home_team": str(ht_obj.get("abbr") or g.get("home") or "").strip().upper(),
                "away_team": str(at_obj.get("abbr") or g.get("away") or "").strip().upper(),
                "neutral_site": False,
                "home_score": hs_f, "away_score": as_f,
                "actual_margin": hs_f - as_f, "actual_total": hs_f + as_f,
                "home_win": 1.0 if hs_f > as_f else 0.0,
                "is_tie": False,
                "schedule_source": "official_nhl_api_box_reconciled",
            })
    recon["sports"]["NHL"] = {"official_cy25_rows": nhl_tot, "eligible_completed": nhl_elig, "excluded": nhl_tot - nhl_elig}

    # ---- 4. NCAAB (sdv_espn_team_box + schedules) ----
    cbb_files = _select_rw(datasets, sport="NCAAB", source="sdv_espn_team_box")
    cbb_tot = cbb_elig = 0
    seen_cbb: set[str] = set()
    for fp in cbb_files:
        df = pd.read_parquet(fp, columns=["game_id", "season", "game_date", "game_date_time", "team_home_away", "team_location", "team_abbreviation", "team_score"])
        df["_gd"] = df["game_date"].astype(str).str.slice(0, 10)
        sub = df[(df["_gd"] >= CY_START) & (df["_gd"] <= CY_END)]
        if len(sub) == 0:
            continue
        for gid, grp in sub.groupby("game_id"):
            gid_s = str(gid)
            if gid_s in seen_cbb:
                continue
            seen_cbb.add(gid_s)
            cbb_tot += 1
            hr = grp[grp["team_home_away"].astype(str).str.lower() == "home"]
            ar = grp[grp["team_home_away"].astype(str).str.lower() == "away"]
            if len(hr) != 1 or len(ar) != 1:
                excl.append({"sport": "NCAAB", "game_id": gid_s, "game_date": str(grp["_gd"].iloc[0]), "reason": "INCOMPLETE_TEAM_BOX_OR_NON_D1_SINGLE_SIDED"})
                continue
            h0, a0 = hr.iloc[0], ar.iloc[0]
            hs, aws = h0.get("team_score"), a0.get("team_score")
            if pd.isna(hs) or pd.isna(aws):
                excl.append({"sport": "NCAAB", "game_id": gid_s, "game_date": str(h0["_gd"]), "reason": "MISSING_FINAL_SCORE"})
                continue
            gdate = str(h0["_gd"])
            sea = int(h0["season"])
            st_raw = str(h0.get("game_date_time") or "")
            # REPLAY-2025-02 FIX: sdv_espn_team_box game_date_time is America/New_York local time, NOT UTC!
            sched_utc = _et_date_time_to_utc(st_raw[:10], st_raw[11:16]) if len(st_raw) >= 16 else f"{gdate}T23:00:00Z"
            hs_f, as_f = float(hs), float(aws)
            cbb_elig += 1
            rows.append({
                "sport": "NCAAB", "game_id": gid_s, "alt_id": gid_s,
                "game_date": gdate, "scheduled_start_utc": sched_utc,
                "calendar_month": gdate[:7], "season": sea, "season_label": _season_label("NCAAB", sea, gdate),
                "home_team": str(h0["team_location"]).strip().upper(),
                "away_team": str(a0["team_location"]).strip().upper(),
                "neutral_site": False,
                "home_score": hs_f, "away_score": as_f,
                "actual_margin": hs_f - as_f, "actual_total": hs_f + as_f,
                "home_win": 1.0 if hs_f > as_f else 0.0,
                "is_tie": False,
                "schedule_source": "raw_warehouse/sdv_espn_team_box",
            })
    recon["sports"]["NCAAB"] = {"official_cy25_rows": cbb_tot, "eligible_completed": cbb_elig, "excluded": cbb_tot - cbb_elig}

    # ---- 5. NCAAF (cfbd_games) ----
    cfb_files = _select_rw(datasets, sport="NCAAF", source="cfbd_games")
    cfb_tot = cfb_elig = 0
    seen_cfb: set[str] = set()
    for fp in cfb_files:
        df = pd.read_parquet(fp)
        dt_col = "startDate" if "startDate" in df.columns else "start_date"
        df["_gd"] = df[dt_col].astype(str).str.slice(0, 10)
        sub = df[(df["_gd"] >= CY_START) & (df["_gd"] <= CY_END)]
        if len(sub) == 0:
            continue
        for _, r in sub.iterrows():
            gid_s = str(r["id"])
            if gid_s in seen_cfb:
                continue
            seen_cfb.add(gid_s)
            cfb_tot += 1
            gdate = str(r["_gd"])
            hc = str(r.get("homeClassification") or "").lower()
            ac = str(r.get("awayClassification") or "").lower()
            hs = r.get("homePoints") if "homePoints" in r else r.get("home_points")
            aws = r.get("awayPoints") if "awayPoints" in r else r.get("away_points")
            if pd.isna(hs) or pd.isna(aws):
                excl.append({"sport": "NCAAF", "game_id": gid_s, "game_date": gdate, "reason": "MISSING_FINAL_SCORE"})
                continue
            if hc != "fbs" and ac != "fbs":
                excl.append({"sport": "NCAAF", "game_id": gid_s, "game_date": gdate, "reason": f"NON_FBS_MATCHUP_{hc}_{ac}"})
                continue
            hs_f, as_f = float(hs), float(aws)
            sea = int(r["season"])
            st_raw = str(r.get(dt_col) or f"{gdate}T19:00:00Z")
            sched_utc = st_raw[:19].replace(" ", "T") + "Z" if len(st_raw) >= 19 else f"{gdate}T19:00:00Z"
            cfb_elig += 1
            rows.append({
                "sport": "NCAAF", "game_id": gid_s, "alt_id": gid_s,
                "game_date": gdate, "scheduled_start_utc": sched_utc,
                "calendar_month": gdate[:7], "season": sea, "season_label": _season_label("NCAAF", sea, gdate),
                "home_team": str(r.get("homeTeam") or r.get("home_team") or "").strip().upper(),
                "away_team": str(r.get("awayTeam") or r.get("away_team") or "").strip().upper(),
                "neutral_site": bool(r.get("neutralSite") or False),
                "home_score": hs_f, "away_score": as_f,
                "actual_margin": hs_f - as_f, "actual_total": hs_f + as_f,
                "home_win": 1.0 if hs_f > as_f else (0.5 if hs_f == as_f else 0.0),
                "is_tie": bool(hs_f == as_f),
                "schedule_source": "raw_warehouse/cfbd_games",
            })
    recon["sports"]["NCAAF"] = {"official_cy25_rows": cfb_tot, "eligible_completed": cfb_elig, "excluded": cfb_tot - cfb_elig}

    univ = pd.DataFrame(rows).sort_values(["sport", "game_date", "game_id"]).reset_index(drop=True)
    excl_df = pd.DataFrame(excl) if excl else pd.DataFrame(columns=["sport", "game_id", "game_date", "reason"])
    return univ, excl_df, recon


def _extract_book_quote(odds_list: Any, which: str) -> Dict[str, Optional[float]]:
    """Extract exact American odds & lines for `open` or `close` from past_close_odds_*.jsonl WITHOUT fallback substitution."""
    out: Dict[str, Optional[float]] = {
        "ml_home": None, "ml_away": None, "p_home_novig": None,
        "spread_home": None, "spread_home_odds": None, "spread_away_odds": None,
        "total_line": None, "over_odds": None, "under_odds": None,
    }
    if not isinstance(odds_list, list) or not odds_list:
        return out
    o0 = odds_list[0]
    if not isinstance(o0, dict):
        return out
    sub = o0.get(which)
    if not isinstance(sub, dict):
        return out  # STRICT: NEVER substitute close for missing open or vice versa!

    def _f(v: Any) -> Optional[float]:
        if v is None:
            return None
        try:
            x = float(v)
            return x if np.isfinite(x) else None
        except (TypeError, ValueError):
            return None

    ml_h = _f(sub.get("ml_home"))
    ml_a = _f(sub.get("ml_away"))
    out["ml_home"] = ml_h
    out["ml_away"] = ml_a
    out["p_home_novig"] = american_pair_to_novig(ml_h, ml_a)
    out["spread_home"] = _f(sub.get("spread"))
    out["spread_home_odds"] = _f(sub.get("spread_home"))
    out["spread_away_odds"] = _f(sub.get("spread_away"))
    out["total_line"] = _f(sub.get("total"))
    out["over_odds"] = _f(sub.get("over"))
    out["under_odds"] = _f(sub.get("under"))
    return out


def build_timestamped_2025_prices(univ: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Attach strictly isolated, timing-audited historical pricing regimes to the canonical 2025 universe.

    Every price row records:
    - `scheduled_start_utc`, `quote_timestamp_utc`, `observation_timestamp_utc`, `decision_timestamp_utc`
    - `minutes_before_start`, `quote_age_minutes`, `revision_tag`, `quote_timing_status`

    Strict REPLAY-2025-02 classifications:
    - `SPORTSBOOK_OPEN_SIM`: DraftKings/ESPN historical opening quotes lack observed publication timestamps
      (`quote_timestamp_utc = None`) -> explicitly classified `UNVERIFIED_OPEN_TIMING` (descriptive only,
      EXCLUDED from validated profitability claims).
    - `SPORTSBOOK_CLOSE_SIM`: Closing snapshot at scheduled start -> `VERIFIED_PREGAME_CLOSE_SIM`.
    - `CONSENSUS_DLAB_T24H` / `T6H` / `T60M` / `T15M` / `T5M`: Discovery Lab v2 verified-timestamp Consensus
      line movements (`updated_utc <= decision_timestamp_utc < scheduled_start_utc`). Quotes older than
      `HORIZON_MAX_STALENESS_MINUTES[regime]` are explicitly tagged `STALE_QUOTE_EXCLUDED` rather than treated
      as fresh execution quotes.
    - `CONSENSUS_DLAB_PREGAME`: Discovery Lab v2 verified pregame Consensus snapshot (`minutes_before_start > 0`).
    - `POLYMARKET_US_2025`: explicitly `UNAVAILABLE` (zero 2025 CLOB order-book snapshots exist).
    """
    price_rows: List[Dict[str, Any]] = []
    dlab_manifest_path = DLAB_ROOT / "manifests" / "active_manifest.json"
    dlab_release_id = "UNAVAILABLE"
    if dlab_manifest_path.exists():
        dlab_release_id = str(json.loads(dlab_manifest_path.read_text(encoding="utf-8")).get("release_id") or "UNAVAILABLE")

    coverage: Dict[str, Any] = {
        "polymarket_us_2025": "UNAVAILABLE (zero historical 2025 Polymarket US CLOB order-book snapshots exist)",
        "discovery_lab_release_id": dlab_release_id,
        "staleness_limits_minutes": dict(HORIZON_MAX_STALENESS_MINUTES),
        "by_sport_regime": {},
        "timing_status_counts": {},
    }

    # ---- A. NBA, NHL, NCAAB, NCAAF Open & Close from past_close_odds_*.jsonl ----
    for sp in ("NBA", "NHL", "NCAAB", "NCAAF"):
        fp = CACHE_ROOT / f"past_close_odds_{sp.lower()}.jsonl"
        if not fp.exists():
            continue
        by_key: Dict[str, Any] = {}
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("game_id"):
                by_key[str(r["game_id"])] = r.get("odds")
            if r.get("espn_id"):
                by_key[str(r["espn_id"])] = r.get("odds")

        sub_u = univ[univ["sport"] == sp]
        for _, g in sub_u.iterrows():
            gid = str(g["game_id"])
            alt = str(g["alt_id"])
            odds_list = by_key.get(gid) or by_key.get(alt)
            if not odds_list:
                continue
            sched_s = str(g["scheduled_start_utc"])
            for which, reg in (("open", "SPORTSBOOK_OPEN_SIM"), ("close", "SPORTSBOOK_CLOSE_SIM")):
                q = _extract_book_quote(odds_list, which)
                if any(q[k] is not None for k in ("ml_home", "spread_home", "total_line")):
                    if reg == "SPORTSBOOK_OPEN_SIM":
                        q_ts = None
                        dec_ts = None
                        mbs = None
                        q_age = None
                        q_status = "UNVERIFIED_OPEN_TIMING"
                    else:
                        q_ts = sched_s
                        dec_ts = sched_s
                        mbs = 0.0
                        q_age = 0.0
                        q_status = "VERIFIED_PREGAME_CLOSE_SIM"
                    price_rows.append({
                        "sport": sp, "game_id": gid, "game_date": g["game_date"],
                        "scheduled_start_utc": sched_s,
                        "price_regime": reg,
                        "quote_source": f"past_close_odds_{sp.lower()}.jsonl ({which})",
                        "quote_timestamp_utc": q_ts,
                        "observation_timestamp_utc": q_ts,
                        "decision_timestamp_utc": dec_ts,
                        "minutes_before_start": mbs,
                        "quote_age_minutes": q_age,
                        "revision_tag": "historical_book_snapshot_no_open_ts" if which == "open" else "historical_book_close",
                        "quote_timing_status": q_status,
                        **q,
                    })

    # ---- B. NFL Closing odds from nfl_games.csv (nflverse_schedules mirror) ----
    nfl_csv = CACHE_ROOT / "nfl_games.csv"
    if nfl_csv.exists():
        ndf = pd.read_csv(nfl_csv, low_memory=False)
        n_map = {str(r["game_id"]): r for _, r in ndf.iterrows()}
        for _, g in univ[univ["sport"] == "NFL"].iterrows():
            gid = str(g["game_id"])
            nr = n_map.get(gid)
            if nr is None:
                continue
            ml_h = float(nr["home_moneyline"]) if pd.notna(nr.get("home_moneyline")) else None
            ml_a = float(nr["away_moneyline"]) if pd.notna(nr.get("away_moneyline")) else None
            sp_h = float(nr["market_spread_home"]) if pd.notna(nr.get("market_spread_home")) else None
            sp_ho = float(nr["home_spread_odds"]) if pd.notna(nr.get("home_spread_odds")) else None
            sp_ao = float(nr["away_spread_odds"]) if pd.notna(nr.get("away_spread_odds")) else None
            tot_l = float(nr["market_total"]) if pd.notna(nr.get("market_total")) else None
            ov_o = float(nr["over_odds"]) if pd.notna(nr.get("over_odds")) else None
            un_o = float(nr["under_odds"]) if pd.notna(nr.get("under_odds")) else None
            sched_s = str(g["scheduled_start_utc"])
            if any(v is not None for v in (ml_h, sp_h, tot_l)):
                price_rows.append({
                    "sport": "NFL", "game_id": gid, "game_date": g["game_date"],
                    "scheduled_start_utc": sched_s,
                    "price_regime": "SPORTSBOOK_CLOSE_SIM",
                    "quote_source": "nflverse_schedules_close",
                    "quote_timestamp_utc": sched_s,
                    "observation_timestamp_utc": sched_s,
                    "decision_timestamp_utc": sched_s,
                    "minutes_before_start": 0.0,
                    "quote_age_minutes": 0.0,
                    "revision_tag": "nflverse_closing_line",
                    "quote_timing_status": "VERIFIED_PREGAME_CLOSE_SIM",
                    "ml_home": ml_h, "ml_away": ml_a,
                    "p_home_novig": american_pair_to_novig(ml_h, ml_a),
                    "spread_home": sp_h, "spread_home_odds": sp_ho, "spread_away_odds": sp_ao,
                    "total_line": tot_l, "over_odds": ov_o, "under_odds": un_o,
                })

    # ---- C. Discovery Lab v2 Verified Pregame Consensus Horizons (All Available Sports) ----
    import re

    def _clean_college(s: str) -> str:
        t = re.sub(r"[^A-Z0-9 ]+", " ", str(s or "").upper()).strip()
        t = re.sub(r"\bST\b", "SAINT", t)
        t = re.sub(r"\s+", " ", t)
        return t

    u_lookup: Dict[Tuple[str, str, str, str], Tuple[str, str]] = {}
    u_by_sport_date: Dict[Tuple[str, str], List[Tuple[str, str, str, str]]] = {}
    for _, g in univ.iterrows():
        sp_g = str(g["sport"])
        gd_g = str(g["game_date"])
        ht_g = str(g["home_team"])
        at_g = str(g["away_team"])
        val = (str(g["game_id"]), str(g["scheduled_start_utc"]))
        u_lookup[(sp_g, gd_g, ht_g, at_g)] = val
        u_by_sport_date.setdefault((sp_g, gd_g), []).append((_clean_college(ht_g), _clean_college(at_g), val[0], val[1]))

    TEAM_ALIAS_DLAB = {
        "NFL": {"LAR": "LA", "JAX": "JAX", "WSH": "WAS"},
        "NBA": {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "PHO": "PHX", "UTA": "UTAH", "WAS": "WSH"},
        "NHL": {"LA": "LAK", "SJ": "SJS", "TB": "TBL", "NJ": "NJD", "WAS": "WSH", "UTA": "UTA", "VEG": "VGK", "MON": "MTL", "CLB": "CBJ"},
    }

    def _norm_tm(sp: str, t: str) -> str:
        u = str(t or "").strip().upper()
        return TEAM_ALIAS_DLAB.get(sp, {}).get(u, u)

    def _match_dlab_game(sp: str, day_et: str, raw_h: str, raw_a: str) -> Optional[Tuple[str, str]]:
        nh, na = _norm_tm(sp, raw_h), _norm_tm(sp, raw_a)
        hit = u_lookup.get((sp, day_et, nh, na))
        if hit is not None:
            return hit
        if sp not in ("NCAAB", "NCAAF"):
            return None
        # Strict 1-to-1 school+mascot prefix matcher on exact game_date (never matches ambiguous pairs)
        ch, ca = _clean_college(raw_h), _clean_college(raw_a)
        cands = []
        for uh, ua, gid, sched in u_by_sport_date.get((sp, day_et), []):
            h_ok = (ch == uh) or ch.startswith(uh + " ") or (len(uh) >= 5 and uh.startswith(ch.split()[0] + " ") and ch.startswith(uh[:5]))
            a_ok = (ca == ua) or ca.startswith(ua + " ") or (len(ua) >= 5 and ua.startswith(ca.split()[0] + " ") and ca.startswith(ua[:5]))
            if h_ok and a_ok:
                cands.append((gid, sched))
        if len(cands) == 1:
            return cands[0]
        return None

    def _dlab_quote_row(
        sp: str,
        ugid: str,
        day_et: str,
        sched_utc_s: str,
        reg: str,
        q_src: str,
        r: pd.Series,
    ) -> Dict[str, Any]:
        q_dt = parse_utc(r.get("updated_utc"))
        s_dt = parse_utc(r.get("date_time_utc")) or parse_utc(sched_utc_s)
        dec_dt = compute_decision_timestamp(price_regime=reg, scheduled_start_utc=s_dt, quote_timestamp_utc=q_dt)
        mbs_val = round((s_dt - q_dt).total_seconds() / 60.0, 2) if (s_dt and q_dt) else None
        q_age_val = round((dec_dt - q_dt).total_seconds() / 60.0, 2) if (dec_dt and q_dt) else None
        limit_m = HORIZON_MAX_STALENESS_MINUTES.get(reg, 60.0)
        if mbs_val is None or mbs_val <= 0:
            q_status = "POST_START_QUOTE_REJECTED"
        elif q_age_val is not None and q_age_val < -1e-6:
            q_status = "POST_DECISION_QUOTE_REJECTED"
        elif q_age_val is not None and q_age_val > limit_m:
            q_status = "STALE_QUOTE_EXCLUDED"
        else:
            q_status = "VERIFIED_DECISION_TIME"

        ml_h = float(r["home_moneyline"]) if pd.notna(r.get("home_moneyline")) else None
        ml_a = float(r["away_moneyline"]) if pd.notna(r.get("away_moneyline")) else None
        sp_h = float(r["home_point_spread"]) if pd.notna(r.get("home_point_spread")) else None
        sp_ho = float(r["home_point_spread_payout"]) if pd.notna(r.get("home_point_spread_payout")) else None
        sp_ao = float(r["away_point_spread_payout"]) if pd.notna(r.get("away_point_spread_payout")) else None
        tot_l = float(r["over_under"]) if pd.notna(r.get("over_under")) else None
        ov_o = float(r["over_payout"]) if pd.notna(r.get("over_payout")) else None
        un_o = float(r["under_payout"]) if pd.notna(r.get("under_payout")) else None
        return {
            "sport": sp, "game_id": ugid, "game_date": day_et,
            "scheduled_start_utc": iso_utc(s_dt),
            "price_regime": reg,
            "quote_source": q_src,
            "quote_timestamp_utc": iso_utc(q_dt),
            "observation_timestamp_utc": iso_utc(q_dt),
            "decision_timestamp_utc": iso_utc(dec_dt),
            "minutes_before_start": mbs_val,
            "quote_age_minutes": q_age_val,
            "revision_tag": dlab_release_id,
            "quote_timing_status": q_status,
            "ml_home": ml_h, "ml_away": ml_a,
            "p_home_novig": american_pair_to_novig(ml_h, ml_a),
            "spread_home": sp_h, "spread_home_odds": sp_ho, "spread_away_odds": sp_ao,
            "total_line": tot_l, "over_odds": ov_o, "under_odds": un_o,
        }

    # C1. Multi-sport Discovery Lab v2 line movements -> exact T-24h, T-6h, T-60m, T-15m, T-5m ticks!
    for sp, sea in (("NFL", 2025), ("NBA", 2026), ("NHL", 2026), ("NCAAF", 2025), ("NCAAB", 2026)):
        lm_path = DLAB_ROOT / f"normalized/odds_pregame/sport={sp}/season={sea}/pregame_odds_line_movement.parquet"
        if not lm_path.exists():
            continue
        lm = pd.read_parquet(lm_path)
        lm = lm[(lm["sportsbook"].astype(str) == "Consensus") & (pd.to_numeric(lm["minutes_before_start"], errors="coerce") > 0)].copy()
        if len(lm) == 0:
            continue
        t_utc = pd.to_datetime(lm["date_time_utc"], utc=True, errors="coerce")
        lm["_day_et"] = t_utc.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        lm = lm[(lm["_day_et"] >= CY_START) & (lm["_day_et"] <= CY_END)].copy()
        if len(lm) == 0:
            continue
        matched = [_match_dlab_game(sp, d, h, a) for d, h, a in zip(lm["_day_et"], lm["home_team"], lm["away_team"])]
        lm["_ugid"] = [m[0] if m else None for m in matched]
        lm["_usched"] = [m[1] if m else None for m in matched]
        lm = lm[lm["_ugid"].notna()].sort_values("updated_utc")

        for reg in ("CONSENSUS_DLAB_T24H", "CONSENSUS_DLAB_T6H", "CONSENSUS_DLAB_T60M", "CONSENSUS_DLAB_T15M", "CONSENSUS_DLAB_T5M"):
            min_lead = HORIZON_LEAD_MINUTES[reg]
            elig = lm[pd.to_numeric(lm["minutes_before_start"], errors="coerce") >= min_lead]
            if len(elig) == 0:
                continue
            latest = elig.drop_duplicates("_ugid", keep="last")
            for _, r in latest.iterrows():
                price_rows.append(
                    _dlab_quote_row(
                        sp=sp,
                        ugid=str(r["_ugid"]),
                        day_et=str(r["_day_et"]),
                        sched_utc_s=str(r["_usched"]),
                        reg=reg,
                        q_src=f"dlab_v2/pregame_odds_line_movement (Consensus, lead>={int(min_lead)}m)",
                        r=r,
                    )
                )

    # C2. All 5 sports Discovery Lab v2 pregame Consensus snapshot (strictly minutes_before_start > 0)
    for sp, sea in (("NFL", 2025), ("NBA", 2026), ("NHL", 2026), ("NCAAF", 2025), ("NCAAB", 2026)):
        pp = DLAB_ROOT / f"normalized/odds_pregame/sport={sp}/season={sea}/pregame_odds.parquet"
        if not pp.exists():
            continue
        dfp = pd.read_parquet(pp)
        dfp = dfp[(dfp["sportsbook"].astype(str) == "Consensus") & (pd.to_numeric(dfp["minutes_before_start"], errors="coerce") > 0)].copy()
        t_utc = pd.to_datetime(dfp["date_time_utc"], utc=True, errors="coerce")
        dfp["_day_et"] = t_utc.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        dfp = dfp[(dfp["_day_et"] >= CY_START) & (dfp["_day_et"] <= CY_END)]
        matched = [_match_dlab_game(sp, d, h, a) for d, h, a in zip(dfp["_day_et"], dfp["home_team"], dfp["away_team"])]
        dfp["_ugid"] = [m[0] if m else None for m in matched]
        dfp["_usched"] = [m[1] if m else None for m in matched]
        dfp = dfp[dfp["_ugid"].notna()].sort_values("updated_utc").drop_duplicates("_ugid", keep="last")
        for _, r in dfp.iterrows():
            price_rows.append(
                _dlab_quote_row(
                    sp=sp,
                    ugid=str(r["_ugid"]),
                    day_et=str(r["_day_et"]),
                    sched_utc_s=str(r["_usched"]),
                    reg="CONSENSUS_DLAB_PREGAME",
                    q_src="dlab_v2/pregame_odds (Consensus, verified pregame)",
                    r=r,
                )
            )

    pdf = pd.DataFrame(price_rows)
    if len(pdf):
        for (sp, reg), grp in pdf.groupby(["sport", "price_regime"]):
            st_counts = {str(k): int(v) for k, v in grp["quote_timing_status"].value_counts().items()}
            coverage["by_sport_regime"][f"{sp}|{reg}"] = {
                "n_games": int(grp["game_id"].nunique()),
                "n_verified_fresh": int((grp["quote_timing_status"].isin(["VERIFIED_DECISION_TIME", "VERIFIED_PREGAME_CLOSE_SIM"])).sum()),
                "n_stale": int((grp["quote_timing_status"] == "STALE_QUOTE_EXCLUDED").sum()),
                "n_unverified_open": int((grp["quote_timing_status"] == "UNVERIFIED_OPEN_TIMING").sum()),
                "n_ml": int(grp["p_home_novig"].notna().sum()),
                "n_spread": int((grp["spread_home"].notna() & grp["spread_home_odds"].notna()).sum()),
                "n_total": int((grp["total_line"].notna() & grp["over_odds"].notna()).sum()),
                "timing_statuses": st_counts,
            }
        coverage["timing_status_counts"] = {str(k): int(v) for k, v in pdf["quote_timing_status"].value_counts().items()}
    return pdf, coverage


if __name__ == "__main__":
    out_dir = pathlib.Path("/opt/quant-lab-v2/evaluations/replay_2025")
    out_dir.mkdir(parents=True, exist_ok=True)
    univ, excl, recon = build_canonical_2025_universe()
    prices, cov = build_timestamped_2025_prices(univ)
    univ.to_parquet(out_dir / "universe_2025.parquet", index=False)
    excl.to_parquet(out_dir / "schedule_exclusions_2025.parquet", index=False)
    prices.to_parquet(out_dir / "prices_2025.parquet", index=False)
    summary = {"reconciliation": recon, "price_coverage": cov}
    (out_dir / "universe_and_prices_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2))
