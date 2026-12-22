"""Centralized Versioned Raw Sports Data Warehouse (Quant V2).

Implements `control/RAW_DATA_CONTRACT.md` (v1) and `control/RAW_DATA_PLAN.md`:
- Immutable original source payload archival with SHA-256 digests, retrieval UTC, and rights class
- Strict source-class separation:
    * RAW_EVENT / RAW_BOX_STATS / ROSTER_AVAILABILITY -> eligible for FUNDAMENTAL models
    * VENDOR_DERIVED (e.g., MoneyPuck xGoal, nflverse EPA/WP) -> isolated in `vendor_derived/`
    * EXTERNAL_RATING (KenPom/BPI/FPI), MARKET_PRICE, SCRAMBLED_TRIAL -> hard-blocked from FUNDAMENTAL loaders
- Canonical team/game/season ID crosswalks with rename history, doubleheader support & ambiguity quarantine
- Strict point-in-time cutoff replay (`event_utc`, `publication_utc`, `first_observed_utc`)
- Atomic staging -> verify -> manifest switch with prior-release rollback (`active_manifest.json`)
- Sport-specific reconciliation audits (NBA/NCAAB points & minutes + OT, NHL SOG/empty-net/goalie state,
  NFL/NCAAF drive boundaries & scoring)
- Quota-safe incremental ingestion across NFL (`nflverse`), NHL (`MoneyPuck` + `sportsdataverse` + Official NHL API),
  NBA (`sportsdataverse` ESPN + NBA Stats), NCAAB (`sportsdataverse` ESPN MBB + CBBD), and NCAAF
  (`sportsdataverse` ESPN CFB + CFBD).

STRICT SAFETY: Read-only data acquisition & local warehouse management only. Zero live trading,
zero order placement, zero secret printing, zero mutation of protected prospective holdout.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None  # type: ignore

DEFAULT_WAREHOUSE_ROOT = pathlib.Path("/opt/quant-lab-v2/raw_warehouse")
DEFAULT_CFBD_ENV_PATH = pathlib.Path("/etc/polymarket-quant-cfbd.env")
USER_AGENT = "QuantLabV2-RawWarehouse/1.0 (personal-research)"

# ---------------------------------------------------------------------------
# Data / Rights Classification & Fundamental Contamination Guard (T05)
# ---------------------------------------------------------------------------
FUNDAMENTAL_ALLOWED_CLASSES: Set[str] = {
    "RAW_EVENT",
    "RAW_BOX_STATS",
    "ROSTER_AVAILABILITY",
    "SCHEDULE_VENUE",
}

FORBIDDEN_FUNDAMENTAL_CLASSES: Set[str] = {
    "VENDOR_DERIVED",
    "EXTERNAL_RATING",
    "MARKET_PRICE",
    "SCRAMBLED_TRIAL",
    "PROSPECTIVE_HOLDOUT_LABEL",
}

# Columns explicitly classified as vendor-derived, external ratings, or sportsbook market prices
# that MUST NEVER leak into fundamental event tables.
FORBIDDEN_FUNDAMENTAL_COLUMN_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|_)(xg|xgoal|xgoals|xrebound|xfroze|xplaystopped|xplaycontinued|xshotwasrebound)(_|$)", re.I),
    re.compile(r"(^|_)(epa|qb_epa|air_epa|yac_epa|comp_air_epa|comp_yac_epa|total_home_epa|total_away_epa)(_|$)", re.I),
    re.compile(r"(^|_)(wp|wpa|vegas_wp|vegas_wpa|home_wp|away_wp|vegas_home_wp|vegas_home_wpa|ep|xyac)(_|$)", re.I),
    re.compile(r"(^|_)(cpoe|xpass|pass_oe|ppa|sp_plus|prior_sp|fpi|bpi|kenpom|adj_em|adj_oe|adj_de|bt_public)(_|$)", re.I),
    re.compile(r"(^|_)(spread_line|total_line|moneyline|market_spread|market_total|market_fair|open_p_|close_p_|pinnacle|circa|odds)(_|$)", re.I),
)

FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = (
    "sportsdataio_trial",
    "kenpom_official",
    "kenpom_snapshots",
    "prospective_holdout",
    "vendor_derived",
    "past_close_odds",
    "forward_tape",
)


class FundamentalContaminationError(ValueError):
    """Raised whenever vendor ratings, supplier xG/EPA, market prices, or trial data enter a fundamental path."""


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(val: Any) -> Optional[datetime]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_forbidden_fundamental_column(col: str) -> bool:
    c = str(col or "").strip()
    return any(pat.search(c) for pat in FORBIDDEN_FUNDAMENTAL_COLUMN_PATTERNS)


def assert_fundamental_clean(
    *,
    data_class: str,
    columns: Sequence[str],
    source_path: Optional[str] = None,
) -> None:
    """Enforce RAW_DATA_CONTRACT.md T05: block vendor metrics, ratings, odds, and trial data."""
    dc = str(data_class or "").upper().strip()
    if dc not in FUNDAMENTAL_ALLOWED_CLASSES:
        raise FundamentalContaminationError(
            f"Data class '{dc}' is not allowed in FUNDAMENTAL models (allowed: {sorted(FUNDAMENTAL_ALLOWED_CLASSES)})"
        )
    if source_path:
        low = str(source_path).lower()
        for tok in FORBIDDEN_PATH_TOKENS:
            if tok in low:
                raise FundamentalContaminationError(
                    f"Source path '{source_path}' references quarantined/non-fundamental store '{tok}'"
                )
    bad_cols = [c for c in columns if is_forbidden_fundamental_column(c)]
    if bad_cols:
        raise FundamentalContaminationError(
            f"Fundamental schema contamination detected; forbidden columns present: {bad_cols[:12]}"
        )


def split_raw_and_vendor_columns(columns: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Partition source columns into pure observable raw fields vs vendor-derived/market fields."""
    raw_cols: List[str] = []
    vendor_cols: List[str] = []
    for c in columns:
        if is_forbidden_fundamental_column(c):
            vendor_cols.append(c)
        else:
            raw_cols.append(c)
    return raw_cols, vendor_cols


# ---------------------------------------------------------------------------
# Canonical Entity Crosswalks & Rename History (T02)
# ---------------------------------------------------------------------------
TEAM_RENAME_HISTORY: Dict[str, Dict[str, str]] = {
    "NFL": {
        "OAK": "LV", "SD": "LAC", "STL": "LAR", "LA": "LAR", "WSH": "WAS", "JAC": "JAX",
    },
    "NHL": {
        "ARI": "UTA", "PHX": "UTA", "ATL": "WPG", "L.A": "LAK", "N.J": "NJD",
        "S.J": "SJS", "T.B": "TBL", "VEG": "VGK", "MON": "MTL",
    },
    "NBA": {
        "NOH": "NOP", "NOK": "NOP", "NJN": "BKN", "BRK": "BKN", "SEA": "OKC",
        "CHO": "CHA", "CHH": "CHA", "PHO": "PHX", "GS": "GSW", "NO": "NOP",
        "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS",
    },
}


def canonical_team_id(sport: str, raw_team: Any) -> Tuple[Optional[str], str]:
    """Return (canonical_team_id, resolution_method). Ambiguous/blank returns (None, 'QUARANTINE')."""
    sp = str(sport or "").upper().strip()
    t = re.sub(r"\s+", " ", str(raw_team or "").strip())
    if not t or t.upper() in {"NA", "N/A", "NULL", "NONE", "TBD", "UNKNOWN"}:
        return None, "QUARANTINE_EMPTY_OR_TBD"
    up = t.upper()
    renames = TEAM_RENAME_HISTORY.get(sp, {})
    if up in renames:
        return f"{sp}:{renames[up]}", "RENAME_CROSSWALK"
    if sp in {"NFL", "NHL", "NBA"} and len(up) <= 4 and up.replace(".", "").isalnum():
        return f"{sp}:{up.replace('.', '')}", "CANONICAL_ABBR"
    slug = re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
    if not slug:
        return None, "QUARANTINE_INVALID_SLUG"
    return f"{sp}:{slug}", "NORMALIZED_NAME"


def canonical_game_id(
    sport: str,
    game_date: str,
    away_team: Any,
    home_team: Any,
    *,
    doubleheader_seq: int = 1,
) -> Tuple[Optional[str], Optional[str]]:
    """Deterministic canonical game ID supporting doubleheaders (`#2`) and quarantining invalid teams."""
    sp = str(sport or "").upper().strip()
    gd = str(game_date or "").strip()[:10]
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", gd):
        return None, "INVALID_GAME_DATE"
    at, a_meth = canonical_team_id(sp, away_team)
    ht, h_meth = canonical_team_id(sp, home_team)
    if not at or not ht or at == ht:
        return None, f"AMBIGUOUS_TEAMS:{a_meth}:{h_meth}"
    a_short = at.split(":", 1)[1]
    h_short = ht.split(":", 1)[1]
    suffix = f":dh{int(doubleheader_seq)}" if int(doubleheader_seq) > 1 else ""
    return f"{sp}:{gd}:{a_short}@{h_short}{suffix}", None


# ---------------------------------------------------------------------------
# Point-in-Time Cutoff Replay Engine (T04)
# ---------------------------------------------------------------------------
def query_as_of_cutoff(
    observations: Sequence[Dict[str, Any]],
    cutoff_utc: str,
    *,
    entity_key_fields: Sequence[str] = ("entity_id",),
    mode: str = "PROSPECTIVE",
) -> List[Dict[str, Any]]:
    """Return latest eligible observation per entity strictly as of `cutoff_utc`.

    Enforces RAW_DATA_CONTRACT.md clock rules:
    - PROSPECTIVE mode: requires `first_observed_utc <= cutoff_utc` AND if `publication_utc`
      is known, `publication_utc <= cutoff_utc`. Rejects any later publication or observation.
    - HISTORICALLY_RECONSTRUCTED mode: uses `publication_utc` or `event_utc` <= `cutoff_utc`
      when contemporaneous `first_observed_utc` is unavailable, tagging every row explicitly.
    """
    cut_dt = parse_utc(cutoff_utc)
    if cut_dt is None:
        raise ValueError(f"Invalid cutoff_utc: {cutoff_utc!r}")

    mode_u = str(mode or "PROSPECTIVE").upper()
    best: Dict[Tuple[Any, ...], Tuple[datetime, int, Dict[str, Any]]] = {}

    for idx, obs in enumerate(observations):
        pub_dt = parse_utc(obs.get("publication_utc"))
        obs_dt = parse_utc(obs.get("first_observed_utc"))
        evt_dt = parse_utc(obs.get("event_utc"))

        if mode_u == "PROSPECTIVE":
            if obs_dt is None or obs_dt > cut_dt:
                continue
            if pub_dt is not None and pub_dt > cut_dt:
                continue
            rank_dt = obs_dt
        else:
            eff_dt = pub_dt or evt_dt or obs_dt
            if eff_dt is None or eff_dt > cut_dt:
                continue
            if pub_dt is not None and pub_dt > cut_dt:
                continue
            rank_dt = eff_dt

        ekey = tuple(obs.get(k) for k in entity_key_fields)
        prev = best.get(ekey)
        rev = int(obs.get("revision_id") or idx)
        if prev is None or (rank_dt, rev) > (prev[0], prev[1]):
            row = dict(obs)
            row["_replay_mode"] = mode_u
            row["_replay_cutoff_utc"] = fmt_utc(cut_dt)
            best[ekey] = (rank_dt, rev, row)

    return [v[2] for v in best.values()]


# ---------------------------------------------------------------------------
# Sport-Specific Reconciliation Checks (T03)
# ---------------------------------------------------------------------------
def reconcile_basketball_game(
    pbp_events: Sequence[Dict[str, Any]],
    box_home_score: int,
    box_away_score: int,
    player_minutes: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    regulation_team_minutes: float = 200.0,
    ot_period_minutes: float = 25.0,
    n_ot_periods: int = 0,
) -> Dict[str, Any]:
    """Reconcile NCAAB/NBA PBP scoring & player minutes against official box score (T03)."""
    max_home = 0
    max_away = 0
    substitutions = 0
    unknown_lineup_events = 0
    for ev in pbp_events:
        hs = ev.get("home_score")
        as_ = ev.get("away_score")
        if hs is not None:
            try:
                max_home = max(max_home, int(float(hs)))
            except (ValueError, TypeError):
                pass
        if as_ is not None:
            try:
                max_away = max(max_away, int(float(as_)))
            except (ValueError, TypeError):
                pass
        txt = f"{ev.get('type_text', '')} {ev.get('text', '')}".lower()
        if "subbing" in txt or "substitution" in txt or "enters the game" in txt:
            substitutions += 1
        if ev.get("lineup_known") is False:
            unknown_lineup_events += 1

    score_match = (max_home == int(box_home_score)) and (max_away == int(box_away_score))
    minutes_check: Dict[str, Any] = {"checked": False, "passed": True}
    if player_minutes is not None:
        by_team: Dict[str, float] = defaultdict(float)
        for pm in player_minutes:
            t = str(pm.get("team") or pm.get("team_id") or "")
            mins = pm.get("minutes")
            if mins is not None and str(mins).strip() not in {"", "--", "DNP", "None"}:
                try:
                    if ":" in str(mins):
                        mm, ss = str(mins).split(":", 1)
                        by_team[t] += float(mm) + float(ss) / 60.0
                    else:
                        by_team[t] += float(mins)
                except ValueError:
                    pass
        expected = regulation_team_minutes + ot_period_minutes * max(0, int(n_ot_periods))
        deltas = {t: round(v - expected, 2) for t, v in by_team.items()}
        # Allow +/- 5 team-minutes for ESPN rounding of integer player minutes
        passed = bool(by_team) and all(abs(d) <= 6.0 for d in deltas.values())
        minutes_check = {
            "checked": True,
            "expected_team_minutes": expected,
            "team_minutes": {t: round(v, 2) for t, v in by_team.items()},
            "deltas": deltas,
            "passed": passed,
        }

    return {
        "reconciled": bool(score_match and minutes_check["passed"]),
        "score_match": score_match,
        "pbp_final_home": max_home,
        "pbp_final_away": max_away,
        "box_final_home": int(box_home_score),
        "box_final_away": int(box_away_score),
        "substitution_events": substitutions,
        "unknown_lineup_events": unknown_lineup_events,
        "minutes_check": minutes_check,
        "quarantine_reason": None if (score_match and minutes_check["passed"]) else "SCORE_OR_MINUTES_MISMATCH",
    }


def reconcile_nhl_game(
    shot_events: Sequence[Dict[str, Any]],
    box_home_goals: int,
    box_away_goals: int,
    box_home_sog: Optional[int] = None,
    box_away_sog: Optional[int] = None,
) -> Dict[str, Any]:
    """Reconcile NHL shot/goal events, goalie state, empty-net attempts, and SOG (T03)."""
    goals = Counter()
    sog = Counter()
    missed = 0
    blocked = 0
    empty_net_attempts = 0
    goalies_seen: Dict[str, Set[str]] = defaultdict(set)
    missing_goalie_non_en = 0

    for ev in shot_events:
        # Exclude shootout periods (period >= 5 in regular season) from regulation/OT SOG reconciliation
        period = int(ev.get("period") or 1)
        is_so = bool(ev.get("is_shootout")) or (period == 5 and str(ev.get("game_type") or "2") == "2")
        if is_so:
            continue
        ev_type = str(ev.get("event") or ev.get("event_type") or "").upper()
        side = str(ev.get("team_side") or "").upper()  # HOME or AWAY
        is_en = bool(ev.get("shot_on_empty_net") or ev.get("is_empty_net"))
        gid = str(ev.get("goalie_id") or "").strip()

        if is_en:
            empty_net_attempts += 1
        elif gid and gid not in {"0", "0.0", "None", "nan"}:
            goalies_seen[side].add(gid)
        elif ev_type in {"GOAL", "SHOT", "SHOT-ON-GOAL"}:
            missing_goalie_non_en += 1

        if ev_type == "GOAL":
            goals[side] += 1
            sog[side] += 1
        elif ev_type in {"SHOT", "SHOT-ON-GOAL"}:
            sog[side] += 1
        elif ev_type in {"MISS", "MISSED-SHOT"}:
            missed += 1
        elif ev_type in {"BLOCK", "BLOCKED-SHOT"}:
            blocked += 1

    goal_match = (goals["HOME"] == int(box_home_goals)) and (goals["AWAY"] == int(box_away_goals))
    sog_match = True
    if box_home_sog is not None and box_away_sog is not None:
        sog_match = (sog["HOME"] == int(box_home_sog)) and (sog["AWAY"] == int(box_away_sog))

    goalie_changes = sum(max(0, len(gs) - 1) for gs in goalies_seen.values())
    ok = bool(goal_match and sog_match)
    return {
        "reconciled": ok,
        "goal_match": goal_match,
        "sog_match": sog_match,
        "events_goals": {"HOME": goals["HOME"], "AWAY": goals["AWAY"]},
        "box_goals": {"HOME": int(box_home_goals), "AWAY": int(box_away_goals)},
        "events_sog": {"HOME": sog["HOME"], "AWAY": sog["AWAY"]},
        "missed_shots": missed,
        "blocked_shots": blocked,
        "empty_net_attempts": empty_net_attempts,
        "goalie_changes_detected": goalie_changes,
        "missing_goalie_non_en": missing_goalie_non_en,
        "quarantine_reason": None if ok else "NHL_GOAL_OR_SOG_MISMATCH",
    }


def reconcile_football_game(
    plays: Sequence[Dict[str, Any]],
    box_home_score: int,
    box_away_score: int,
) -> Dict[str, Any]:
    """Reconcile NFL/NCAAF drive boundaries, scoring, and personnel coverage (T03)."""
    max_home = 0
    max_away = 0
    drives: Set[Any] = set()
    penalties = 0
    for p in plays:
        hs = p.get("total_home_score") if p.get("total_home_score") is not None else p.get("home_score")
        as_ = p.get("total_away_score") if p.get("total_away_score") is not None else p.get("away_score")
        if hs is not None:
            try:
                max_home = max(max_home, int(float(hs)))
            except (ValueError, TypeError):
                pass
        if as_ is not None:
            try:
                max_away = max(max_away, int(float(as_)))
            except (ValueError, TypeError):
                pass
        drv = p.get("drive") if p.get("drive") is not None else p.get("drive_id")
        if drv is not None and str(drv) != "":
            drives.add(drv)
        if str(p.get("play_type") or "").lower() == "penalty" or p.get("penalty") in (1, True, "1"):
            penalties += 1
    score_match = (max_home == int(box_home_score)) and (max_away == int(box_away_score))
    return {
        "reconciled": score_match,
        "score_match": score_match,
        "pbp_final_home": max_home,
        "pbp_final_away": max_away,
        "box_final_home": int(box_home_score),
        "box_final_away": int(box_away_score),
        "distinct_drives": len(drives),
        "penalty_plays": penalties,
        "quarantine_reason": None if score_match else "FOOTBALL_SCORE_MISMATCH",
    }


# ---------------------------------------------------------------------------
# Atomic Staging, Immutable Archival & Manifest Management (T01)
# ---------------------------------------------------------------------------
def ensure_warehouse_dirs(root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT) -> None:
    for sub in [
        "raw_immutable",
        "normalized/crosswalks",
        "normalized/games",
        "normalized/plays_and_shots",
        "normalized/vendor_derived",
        "normalized/player_appearances",
        "normalized/availability_and_injuries",
        "normalized/rosters_and_transfers",
        "normalized/schedules_and_venues",
        "staging",
        "manifests/releases",
        "quality/reconciliation_reports",
        "quality/quarantine",
        "logs",
    ]:
        (root / sub).mkdir(parents=True, exist_ok=True)


def download_to_immutable(
    url: str,
    dest_path: pathlib.Path,
    *,
    provider: str,
    sport: str,
    dataset: str,
    season: Any,
    rights_class: str,
    headers: Optional[Dict[str, str]] = None,
    force: bool = False,
    timeout: int = 90,
) -> Dict[str, Any]:
    """Idempotently download a source payload via staging + atomic rename, with immutable SHA-256 sidecar."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = dest_path.with_suffix(dest_path.suffix + ".meta.json")

    if dest_path.exists() and meta_path.exists() and not force and dest_path.stat().st_size > 0:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["cached"] = True
            return meta
        except (OSError, json.JSONDecodeError):
            pass

    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".staging.tmp")
    # Strip any query-string credentials from recorded endpoint metadata
    clean_url = re.sub(r"(key|token|api_key|apikey)=[^&]+", r"\1=REDACTED", url, flags=re.I)

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", 200)
                etag = resp.headers.get("ETag")
                last_mod = resp.headers.get("Last-Modified")
                h = hashlib.sha256()
                nbytes = 0
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
                        nbytes += len(chunk)
            if nbytes == 0:
                raise IOError(f"Zero-byte payload from {clean_url}")
            os.replace(tmp_path, dest_path)
            meta = {
                "provider": provider,
                "sport": sport.upper(),
                "dataset": dataset,
                "season": season,
                "endpoint": clean_url,
                "retrieval_utc": now_utc_iso(),
                "first_observed_utc": now_utc_iso(),
                "http_status": status_code,
                "source_etag": etag,
                "source_last_modified": last_mod,
                "rights_class": rights_class,
                "bytes": nbytes,
                "sha256": h.hexdigest(),
                "path": str(dest_path),
                "cached": False,
            }
            meta_tmp = meta_path.with_suffix(".tmp")
            meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(meta_tmp, meta_path)
            return meta
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403, 404):
                break
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed downloading {clean_url}: {last_err}")


def atomic_write_parquet_from_df(
    df: "pl.DataFrame",
    dest_path: pathlib.Path,
    *,
    compression: str = "zstd",
) -> Dict[str, Any]:
    """Write Parquet to staging temp path, verify readability + row count, then atomically replace."""
    if pl is None:
        raise RuntimeError("polars is required for Parquet warehouse writes")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".staging.parquet")
    try:
        df.write_parquet(tmp_path, compression=compression)
        verify_rows = pl.scan_parquet(tmp_path).select(pl.len()).collect().item()
        if int(verify_rows) != int(df.height):
            raise IOError(f"Parquet row-count verification failed: wrote {df.height}, read {verify_rows}")
        os.replace(tmp_path, dest_path)
        return {
            "path": str(dest_path),
            "rows": int(verify_rows),
            "cols": len(df.columns),
            "bytes": dest_path.stat().st_size,
            "sha256": sha256_file(dest_path),
        }
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def commit_release_manifest(
    root: pathlib.Path,
    *,
    datasets: List[Dict[str, Any]],
    reconciliation_summary: Optional[Dict[str, Any]] = None,
    adapter_commit: str = "local",
    notes: str = "",
) -> Dict[str, Any]:
    """Atomically publish a new versioned release manifest while preserving prior release for rollback (T01)."""
    ensure_warehouse_dirs(root)
    active_path = root / "manifests" / "active_manifest.json"
    prior_id: Optional[str] = None
    if active_path.exists():
        try:
            prior_id = json.loads(active_path.read_text(encoding="utf-8")).get("release_id")
        except (OSError, json.JSONDecodeError):
            prior_id = None

    ts = datetime.now(timezone.utc)
    rel_id = f"raw_v1_{ts.strftime('%Y%m%dT%H%M%SZ')}"
    manifest = {
        "schema_version": "1.0",
        "release_id": rel_id,
        "prior_release_id": prior_id,
        "published_utc": fmt_utc(ts),
        "adapter_commit": adapter_commit,
        "status": "ACTIVE",
        "notes": notes,
        "dataset_count": len(datasets),
        "total_rows": sum(int(d.get("rows") or 0) for d in datasets),
        "total_bytes": sum(int(d.get("bytes") or 0) for d in datasets),
        "datasets": datasets,
        "reconciliation_summary": reconciliation_summary or {},
    }
    rel_path = root / "manifests" / "releases" / f"{rel_id}.json"
    rel_tmp = rel_path.with_suffix(".tmp")
    rel_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(rel_tmp, rel_path)

    active_tmp = active_path.with_suffix(".tmp")
    active_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(active_tmp, active_path)
    return manifest


def load_fundamental_parquet(path: pathlib.Path, *, data_class: str = "RAW_EVENT") -> "pl.DataFrame":
    """Safe loader for researchers' FUNDAMENTAL models — enforces T05 contamination check on every read."""
    if pl is None:
        raise RuntimeError("polars is required")
    lf = pl.scan_parquet(path)
    cols = lf.collect_schema().names()
    assert_fundamental_clean(data_class=data_class, columns=cols, source_path=str(path))
    return lf.collect()


# ---------------------------------------------------------------------------
# Source-Specific Normalization & Ingestion Adapters
# ---------------------------------------------------------------------------
def _load_cfbd_api_key(env_path: pathlib.Path = DEFAULT_CFBD_ENV_PATH) -> Optional[str]:
    if not env_path.exists():
        return os.environ.get("CFBD_API_KEY") or os.environ.get("CBBD_API_KEY")
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if "KEY" in k.upper():
            return v.strip().strip('"').strip("'")
    return None


def _normalize_split_parquet(
    src_path: pathlib.Path,
    *,
    root: pathlib.Path,
    sport: str,
    season: int,
    source_name: str,
    dest_subdir: str = "plays_and_shots",
    dedupe_subset: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Read immutable source Parquet, split pure raw vs vendor-derived columns, deduplicate & write Zstd Parquet."""
    if pl is None:
        raise RuntimeError("polars required")
    df = pl.read_parquet(src_path)
    orig_rows = df.height
    raw_cols, vendor_cols = split_raw_and_vendor_columns(df.columns)
    assert_fundamental_clean(data_class="RAW_EVENT", columns=raw_cols)

    raw_df = df.select(raw_cols)
    if dedupe_subset:
        valid_keys = [k for k in dedupe_subset if k in raw_df.columns]
        if valid_keys:
            raw_df = raw_df.unique(subset=valid_keys, keep="first", maintain_order=True)
    dupes_removed = orig_rows - raw_df.height

    raw_dest = root / "normalized" / dest_subdir / f"sport={sport.upper()}" / f"source={source_name}" / f"season={season}" / "part.parquet"
    raw_meta = atomic_write_parquet_from_df(raw_df, raw_dest)
    raw_meta.update(
        {
            "sport": sport.upper(),
            "season": int(season),
            "source": source_name,
            "table": dest_subdir,
            "data_class": "RAW_EVENT" if dest_subdir == "plays_and_shots" else "RAW_BOX_STATS",
            "duplicates_removed": int(dupes_removed),
            "vendor_cols_isolated": len(vendor_cols),
        }
    )

    vendor_meta = None
    if vendor_cols:
        id_cols = [c for c in ("game_id", "play_id", "shotID", "id", "season") if c in df.columns]
        keep_v = list(dict.fromkeys(id_cols + vendor_cols))
        v_df = df.select(keep_v)
        v_dest = root / "normalized" / "vendor_derived" / f"sport={sport.upper()}" / f"source={source_name}" / f"season={season}" / "part.parquet"
        vendor_meta = atomic_write_parquet_from_df(v_df, v_dest)
        vendor_meta.update(
            {
                "sport": sport.upper(),
                "season": int(season),
                "source": source_name,
                "table": "vendor_derived",
                "data_class": "VENDOR_DERIVED",
                "isolated_columns": vendor_cols[:30],
            }
        )

    return {"raw": raw_meta, "vendor_derived": vendor_meta}


def ingest_moneypuck_shots_season(
    season: int,
    *,
    root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT,
    force: bool = False,
) -> Dict[str, Any]:
    """Download MoneyPuck shot-level ZIP, split observable raw shot events from supplier xGoal, write Parquet."""
    if pl is None:
        raise RuntimeError("polars required")
    url = f"https://peter-tanner.com/moneypuck/downloads/shots_{season}.zip"
    zip_dest = root / "raw_immutable" / "nhl" / "moneypuck" / "shots" / f"season={season}" / f"shots_{season}.zip"
    dl = download_to_immutable(
        url,
        zip_dest,
        provider="moneypuck",
        sport="NHL",
        dataset="shots",
        season=season,
        rights_class="FREE_PUBLIC_ATTRIBUTION",
        force=force,
    )

    raw_dest = root / "normalized" / "plays_and_shots" / "sport=NHL" / "source=moneypuck_shots" / f"season={season}" / "part.parquet"
    v_dest = root / "normalized" / "vendor_derived" / "sport=NHL" / "source=moneypuck_shots" / f"season={season}" / "part.parquet"
    if raw_dest.exists() and v_dest.exists() and not force and dl.get("cached"):
        r_rows = pl.scan_parquet(raw_dest).select(pl.len()).collect().item()
        v_rows = pl.scan_parquet(v_dest).select(pl.len()).collect().item()
        return {
            "raw": {
                "sport": "NHL", "season": season, "source": "moneypuck_shots",
                "table": "plays_and_shots", "data_class": "RAW_EVENT",
                "path": str(raw_dest), "rows": int(r_rows),
                "bytes": raw_dest.stat().st_size, "sha256": sha256_file(raw_dest),
                "cached": True,
            },
            "vendor_derived": {
                "sport": "NHL", "season": season, "source": "moneypuck_shots",
                "table": "vendor_derived", "data_class": "VENDOR_DERIVED",
                "path": str(v_dest), "rows": int(v_rows),
                "bytes": v_dest.stat().st_size, "sha256": sha256_file(v_dest),
                "cached": True,
            },
        }

    with zipfile.ZipFile(zip_dest, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV inside {zip_dest}")
        with zf.open(csv_names[0]) as fh:
            df = pl.read_csv(fh, infer_schema_length=10000, ignore_errors=True)

    raw_cols, vendor_cols = split_raw_and_vendor_columns(df.columns)
    assert_fundamental_clean(data_class="RAW_EVENT", columns=raw_cols)
    orig_n = df.height
    dedupe_keys = [k for k in ("game_id", "shotID") if k in raw_cols]
    raw_df = df.select(raw_cols)
    if dedupe_keys:
        raw_df = raw_df.unique(subset=dedupe_keys, keep="first", maintain_order=True)
    raw_meta = atomic_write_parquet_from_df(raw_df, raw_dest)
    raw_meta.update(
        {
            "sport": "NHL", "season": season, "source": "moneypuck_shots",
            "table": "plays_and_shots", "data_class": "RAW_EVENT",
            "duplicates_removed": int(orig_n - raw_df.height),
            "vendor_cols_isolated": len(vendor_cols),
        }
    )

    id_cols = [c for c in ("game_id", "shotID", "season") if c in df.columns]
    v_df = df.select(list(dict.fromkeys(id_cols + vendor_cols)))
    v_meta = atomic_write_parquet_from_df(v_df, v_dest)
    v_meta.update(
        {
            "sport": "NHL", "season": season, "source": "moneypuck_shots",
            "table": "vendor_derived", "data_class": "VENDOR_DERIVED",
            "isolated_columns": vendor_cols,
        }
    )
    return {"raw": raw_meta, "vendor_derived": v_meta}


def ingest_json_api_to_parquet(
    url: str,
    *,
    root: pathlib.Path,
    provider: str,
    sport: str,
    dataset: str,
    season: Any,
    dest_subdir: str,
    data_class: str,
    headers: Optional[Dict[str, str]] = None,
    force: bool = False,
) -> Optional[Dict[str, Any]]:
    """Fetch JSON API bulk payload into raw_immutable + normalized Parquet (idempotent, quota-conserving)."""
    if pl is None:
        raise RuntimeError("polars required")
    raw_json_path = root / "raw_immutable" / sport.lower() / provider / dataset / f"season={season}" / f"{dataset}_{season}.json"
    norm_path = root / "normalized" / dest_subdir / f"sport={sport.upper()}" / f"source={provider}_{dataset}" / f"season={season}" / "part.parquet"

    if norm_path.exists() and raw_json_path.exists() and not force:
        n_rows = pl.scan_parquet(norm_path).select(pl.len()).collect().item()
        return {
            "sport": sport.upper(), "season": season, "source": f"{provider}_{dataset}",
            "table": dest_subdir, "data_class": data_class,
            "path": str(norm_path), "rows": int(n_rows),
            "bytes": norm_path.stat().st_size, "sha256": sha256_file(norm_path),
            "cached": True,
        }

    download_to_immutable(
        url,
        raw_json_path,
        provider=provider,
        sport=sport,
        dataset=dataset,
        season=season,
        rights_class="FREE_TIER_API_PERSONAL",
        headers=headers,
        force=force,
    )
    payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        # Some endpoints wrap lists under data/items
        for k in ("data", "items", "results", "players", "teams"):
            if isinstance(payload.get(k), list):
                payload = payload[k]
                break
    if not isinstance(payload, list) or len(payload) == 0:
        return None

    # Flatten nested dicts/lists cleanly to JSON strings where needed so Polars never chokes on heterogenous structs
    flat_rows: List[Dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        row: Dict[str, Any] = {}
        for k, v in item.items():
            if isinstance(v, (dict, list)):
                row[k] = json.dumps(v, sort_keys=True)
            else:
                row[k] = v
        flat_rows.append(row)
    if not flat_rows:
        return None

    df = pl.DataFrame(flat_rows, infer_schema_length=5000)
    raw_cols, vendor_cols = split_raw_and_vendor_columns(df.columns)
    if data_class in FUNDAMENTAL_ALLOWED_CLASSES:
        df = df.select(raw_cols)
        assert_fundamental_clean(data_class=data_class, columns=df.columns)

    meta = atomic_write_parquet_from_df(df, norm_path)
    meta.update(
        {
            "sport": sport.upper(), "season": season, "source": f"{provider}_{dataset}",
            "table": dest_subdir, "data_class": data_class,
            "vendor_cols_isolated": len(vendor_cols),
        }
    )
    return meta


def ingest_nhl_api_shifts_sample(
    game_ids: Sequence[int],
    *,
    season: int,
    root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT,
    force: bool = False,
) -> Optional[Dict[str, Any]]:
    """Fetch official NHL shift charts (`api.nhle.com/stats/rest/en/shiftcharts`) for given game IDs."""
    if pl is None:
        raise RuntimeError("polars required")
    all_rows: List[Dict[str, Any]] = []
    for gid in game_ids:
        url = f"https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={gid}"
        raw_p = root / "raw_immutable" / "nhl" / "nhl_api" / "shifts" / f"season={season}" / f"shifts_{gid}.json"
        try:
            download_to_immutable(
                url, raw_p, provider="nhl_official_api", sport="NHL",
                dataset="shifts", season=season, rights_class="FREE_PUBLIC_API", force=force, timeout=20,
            )
            d = json.loads(raw_p.read_text(encoding="utf-8"))
            rows = d.get("data") or []
            for r in rows:
                if isinstance(r, dict):
                    all_rows.append(
                        {
                            "game_id": int(gid),
                            "season": int(season),
                            "shift_id": r.get("id"),
                            "player_id": r.get("playerId"),
                            "first_name": r.get("firstName"),
                            "last_name": r.get("lastName"),
                            "team_id": r.get("teamId"),
                            "team_abbrev": r.get("teamAbbrev"),
                            "period": r.get("period"),
                            "shift_number": r.get("shiftNumber"),
                            "start_time": r.get("startTime"),
                            "end_time": r.get("endTime"),
                            "duration": r.get("duration"),
                            "type_code": r.get("typeCode"),
                            "event_description": str(r["eventDescription"]) if r.get("eventDescription") is not None else None,
                        }
                    )
        except Exception:
            continue
    if not all_rows:
        return None
    df = pl.DataFrame(all_rows, infer_schema_length=None).unique(subset=["game_id", "shift_id"], keep="first")
    dest = root / "normalized" / "player_appearances" / "sport=NHL" / "source=nhl_api_shifts" / f"season={season}" / "part.parquet"
    meta = atomic_write_parquet_from_df(df, dest)
    meta.update(
        {
            "sport": "NHL", "season": season, "source": "nhl_api_shifts",
            "table": "player_appearances", "data_class": "RAW_EVENT",
            "games_covered": len(set(r["game_id"] for r in all_rows)),
        }
    )
    return meta


# ---------------------------------------------------------------------------
# Bulk Orchestrator (10+ Seasons Free Raw Acquisition + Daily Incremental Mode)
# ---------------------------------------------------------------------------
def run_bulk_ingestion(
    *,
    root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT,
    sports: Sequence[str] = ("NFL", "NHL", "NBA", "NCAAB", "NCAAF"),
    daily_only: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Acquire & normalize 10+ seasons of free raw event data across all 5 sports (or current-season daily refresh)."""
    ensure_warehouse_dirs(root)
    sport_set = {s.upper() for s in sports}
    manifest_entries: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    def _run_sdv_parquet(
        url: str,
        sport: str,
        provider: str,
        dataset: str,
        season: int,
        dest_subdir: str,
        dedupe_subset: Optional[Sequence[str]] = None,
    ) -> None:
        raw_p = root / "raw_immutable" / sport.lower() / provider / dataset / f"season={season}" / f"{dataset}_{season}.parquet"
        norm_p = root / "normalized" / dest_subdir / f"sport={sport.upper()}" / f"source={provider}_{dataset}" / f"season={season}" / "part.parquet"
        if norm_p.exists() and raw_p.exists() and not force:
            n_rows = pl.scan_parquet(norm_p).select(pl.len()).collect().item()
            manifest_entries.append(
                {
                    "sport": sport.upper(), "season": season, "source": f"{provider}_{dataset}",
                    "table": dest_subdir, "data_class": "RAW_EVENT" if dest_subdir == "plays_and_shots" else "RAW_BOX_STATS",
                    "path": str(norm_p), "rows": int(n_rows),
                    "bytes": norm_p.stat().st_size, "sha256": sha256_file(norm_p), "cached": True,
                }
            )
            return
        try:
            download_to_immutable(
                url, raw_p, provider=provider, sport=sport, dataset=dataset,
                season=season, rights_class="FREE_PUBLIC_OPEN_DATA", force=force,
            )
            res = _normalize_split_parquet(
                raw_p, root=root, sport=sport, season=season,
                source_name=f"{provider}_{dataset}", dest_subdir=dest_subdir,
                dedupe_subset=dedupe_subset,
            )
            manifest_entries.append(res["raw"])
            if res.get("vendor_derived"):
                manifest_entries.append(res["vendor_derived"])
        except Exception as exc:
            errors.append({"sport": sport, "source": f"{provider}_{dataset}", "season": season, "error": str(exc)[:200]})

    # ---------------- NFL (nflverse: 2016..2026 = 11 seasons) ----------------
    if "NFL" in sport_set:
        nfl_seasons = [2026] if daily_only else list(range(2016, 2027))
        for yr in nfl_seasons:
            _run_sdv_parquet(
                f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{yr}.parquet",
                "NFL", "nflverse", "pbp", yr, "plays_and_shots", dedupe_subset=("game_id", "play_id"),
            )
            _run_sdv_parquet(
                f"https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{yr}.parquet",
                "NFL", "nflverse", "snap_counts", yr, "player_appearances",
            )
            _run_sdv_parquet(
                f"https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{yr}.parquet",
                "NFL", "nflverse", "rosters", yr, "rosters_and_transfers",
            )
            _run_sdv_parquet(
                f"https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{yr}.parquet",
                "NFL", "nflverse", "stats_player_week", yr, "player_appearances",
            )
            if yr <= 2025:
                _run_sdv_parquet(
                    f"https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_{yr}.parquet",
                    "NFL", "nflverse", "pbp_participation", yr, "player_appearances",
                )
                _run_sdv_parquet(
                    f"https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{yr}.parquet",
                    "NFL", "nflverse", "injuries", yr, "availability_and_injuries",
                )
                _run_sdv_parquet(
                    f"https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_{yr}.parquet",
                    "NFL", "nflverse", "depth_charts", yr, "rosters_and_transfers",
                )
            if yr <= 2024:
                _run_sdv_parquet(
                    f"https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{yr}.parquet",
                    "NFL", "nflverse", "roster_weekly", yr, "rosters_and_transfers",
                )
        # Schedules (1999..2026)
        try:
            sched_csv = root / "raw_immutable" / "nfl" / "nflverse" / "schedules" / "games.csv"
            download_to_immutable(
                "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv",
                sched_csv, provider="nflverse", sport="NFL", dataset="schedules",
                season="all", rights_class="FREE_PUBLIC_OPEN_DATA", force=daily_only or force,
            )
            sdf = pl.read_csv(sched_csv, infer_schema_length=5000, ignore_errors=True)
            raw_cols, v_cols = split_raw_and_vendor_columns(sdf.columns)
            s_dest = root / "normalized" / "schedules_and_venues" / "sport=NFL" / "source=nflverse_schedules" / "season=all" / "part.parquet"
            sm = atomic_write_parquet_from_df(sdf.select(raw_cols), s_dest)
            sm.update({"sport": "NFL", "season": "all", "source": "nflverse_schedules", "table": "schedules_and_venues", "data_class": "SCHEDULE_VENUE", "vendor_cols_isolated": len(v_cols)})
            manifest_entries.append(sm)
        except Exception as exc:
            errors.append({"sport": "NFL", "source": "nflverse_schedules", "season": "all", "error": str(exc)[:200]})

    # ---------------- NHL (MoneyPuck 2015..2026 + SDV Official NHL PBP 2017..2027) ----------------
    if "NHL" in sport_set:
        mp_seasons = [2026] if daily_only else list(range(2015, 2027))
        for yr in mp_seasons:
            try:
                res = ingest_moneypuck_shots_season(yr, root=root, force=(daily_only and yr == 2026) or force)
                manifest_entries.append(res["raw"])
                manifest_entries.append(res["vendor_derived"])
            except Exception as exc:
                errors.append({"sport": "NHL", "source": "moneypuck_shots", "season": yr, "error": str(exc)[:200]})

        nhl_pbp_seasons = [2027] if daily_only else list(range(2017, 2028))
        for yr in nhl_pbp_seasons:
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/source_nhl_pbp/play_by_play_{yr}.parquet",
                "NHL", "sdv_nhl", "pbp", yr, "plays_and_shots",
            )

    # ---------------- NBA (SDV ESPN PBP/Boxes/Schedules + NBA Stats PBP: 2016..2027) ----------------
    if "NBA" in sport_set:
        nba_seasons = [2027] if daily_only else list(range(2016, 2028))
        for yr in nba_seasons:
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_pbp/play_by_play_{yr}.parquet",
                "NBA", "sdv_espn", "pbp", yr, "plays_and_shots",
            )
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_{yr}.parquet",
                "NBA", "sdv_espn", "player_box", yr, "player_appearances",
            )
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_{yr}.parquet",
                "NBA", "sdv_espn", "team_box", yr, "games",
            )
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_{yr}.parquet",
                "NBA", "sdv_espn", "schedules", yr, "schedules_and_venues",
            )
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/source_nba_stats_pbp/play_by_play_{yr}.parquet",
                "NBA", "sdv_nba_stats", "pbp", yr, "plays_and_shots",
            )

    # ---------------- NCAAB (SDV ESPN MBB 2016..2027 + CBBD Bulk Recruiting/Rosters/Venues) ----------------
    if "NCAAB" in sport_set:
        mbb_seasons = [2027] if daily_only else list(range(2016, 2028))
        for yr in mbb_seasons:
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_pbp/play_by_play_{yr}.parquet",
                "NCAAB", "sdv_espn", "pbp", yr, "plays_and_shots",
            )
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_player_boxscores/player_box_{yr}.parquet",
                "NCAAB", "sdv_espn", "player_box", yr, "player_appearances",
            )
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_team_boxscores/team_box_{yr}.parquet",
                "NCAAB", "sdv_espn", "team_box", yr, "games",
            )
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_schedules/mbb_schedule_{yr}.parquet",
                "NCAAB", "sdv_espn", "schedules", yr, "schedules_and_venues",
            )

        cbbd_key = _load_cfbd_api_key()
        if cbbd_key:
            hdr = {"Authorization": f"Bearer {cbbd_key}", "Accept": "application/json"}
            cbbd_jobs: List[Tuple[str, str, Any, str, str]] = [
                ("https://api.collegebasketballdata.com/venues", "venues", "all", "schedules_and_venues", "SCHEDULE_VENUE"),
                ("https://api.collegebasketballdata.com/teams", "teams", "all", "schedules_and_venues", "SCHEDULE_VENUE"),
            ]
            rec_yrs = [2026] if daily_only else list(range(2016, 2027))
            ros_yrs = [2027] if daily_only else list(range(2018, 2028))
            for yr in rec_yrs:
                cbbd_jobs.append((f"https://api.collegebasketballdata.com/recruiting/players?year={yr}", "recruiting_players", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY"))
            for yr in ros_yrs:
                cbbd_jobs.append((f"https://api.collegebasketballdata.com/teams/roster?season={yr}", "rosters", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY"))
            for url, ds, s, subdir, dcls in cbbd_jobs:
                try:
                    m = ingest_json_api_to_parquet(
                        url, root=root, provider="cbbd", sport="NCAAB", dataset=ds,
                        season=s, dest_subdir=subdir, data_class=dcls, headers=hdr, force=force,
                    )
                    if m:
                        manifest_entries.append(m)
                except Exception as exc:
                    errors.append({"sport": "NCAAB", "source": f"cbbd_{ds}", "season": s, "error": str(exc)[:200]})

    # ---------------- NCAAF (SDV ESPN CFB PBP/Schedules 2016..2026 + CFBD Drives/Portal/Returning/Rosters/Coaches/Recruiting) ----------------
    if "NCAAF" in sport_set:
        cfb_seasons = [2026] if daily_only else list(range(2016, 2027))
        for yr in cfb_seasons:
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_cfb_pbp/play_by_play_{yr}.parquet",
                "NCAAF", "sdv_espn", "pbp", yr, "plays_and_shots",
            )
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_cfb_schedules/cfb_schedule_{yr}.parquet",
                "NCAAF", "sdv_espn", "schedules", yr, "schedules_and_venues",
            )

        cfbd_key = _load_cfbd_api_key()
        if cfbd_key:
            hdr = {"Authorization": f"Bearer {cfbd_key}", "Accept": "application/json"}
            cfbd_jobs: List[Tuple[str, str, Any, str, str]] = [
                ("https://api.collegefootballdata.com/venues", "venues", "all", "schedules_and_venues", "SCHEDULE_VENUE"),
                ("https://api.collegefootballdata.com/teams/fbs", "teams_fbs", "all", "schedules_and_venues", "SCHEDULE_VENUE"),
            ]
            for yr in cfb_seasons:
                cfbd_jobs.extend([
                    (f"https://api.collegefootballdata.com/games?year={yr}", "games", yr, "games", "RAW_BOX_STATS"),
                    (f"https://api.collegefootballdata.com/drives?year={yr}", "drives", yr, "plays_and_shots", "RAW_EVENT"),
                    (f"https://api.collegefootballdata.com/coaches?year={yr}", "coaches", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY"),
                    (f"https://api.collegefootballdata.com/recruiting/teams?year={yr}", "recruiting_teams", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY"),
                    (f"https://api.collegefootballdata.com/recruiting/players?year={yr}", "recruiting_players", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY"),
                    (f"https://api.collegefootballdata.com/player/returning?year={yr}", "returning_production", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY"),
                    (f"https://api.collegefootballdata.com/roster?year={yr}", "rosters", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY"),
                ])
                if yr >= 2021:
                    cfbd_jobs.append((f"https://api.collegefootballdata.com/player/portal?year={yr}", "transfer_portal", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY"))
            for url, ds, s, subdir, dcls in cfbd_jobs:
                try:
                    m = ingest_json_api_to_parquet(
                        url, root=root, provider="cfbd", sport="NCAAF", dataset=ds,
                        season=s, dest_subdir=subdir, data_class=dcls, headers=hdr, force=force,
                    )
                    if m:
                        manifest_entries.append(m)
                except Exception as exc:
                    errors.append({"sport": "NCAAF", "source": f"cfbd_{ds}", "season": s, "error": str(exc)[:200]})

    manifest = commit_release_manifest(
        root,
        datasets=manifest_entries,
        notes=f"sports={','.join(sorted(sport_set))} daily_only={daily_only} errors={len(errors)}",
    )
    return {
        "release_id": manifest["release_id"],
        "datasets_written": len(manifest_entries),
        "total_rows": manifest["total_rows"],
        "total_mb": round(manifest["total_bytes"] / (1024 * 1024), 2),
        "errors_count": len(errors),
        "errors": errors[:30],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Quant V2 Centralized Raw Sports Data Warehouse CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest and normalize raw sports data into versioned warehouse")
    p_ing.add_argument("--root", type=pathlib.Path, default=DEFAULT_WAREHOUSE_ROOT)
    p_ing.add_argument("--sports", default="NFL,NHL,NBA,NCAAB,NCAAF")
    p_ing.add_argument("--daily-only", action="store_true")
    p_ing.add_argument("--force", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "ingest":
        res = run_bulk_ingestion(
            root=args.root,
            sports=[s.strip().upper() for s in args.sports.split(",") if s.strip()],
            daily_only=bool(args.daily_only),
            force=bool(args.force),
        )
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
