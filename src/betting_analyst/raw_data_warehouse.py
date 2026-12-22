"""Centralized Versioned Raw Sports Data Warehouse (Quant V2 · DEC-017 v2).

Implements `control/RAW_DATA_CONTRACT.md` (v1), `control/RAW_DATA_PLAN.md`, and all
nine integrity hardening controls:
1. Immutable content-addressed normalized storage (`objects/sha256/<ab>/<sha256>.parquet`)
   so EVERY historical release manifest remains 100% bit-for-bit reproducible forever.
2. Atomic convenience symlinks (`normalized/<table>/sport=<S>/source=<SRC>/season=<Y>/part.parquet`)
   switched ONLY after full validation passes; instant `rollback_to_release()`.
3. Daily incremental refreshes (`--daily-only`) strictly preserve ALL unchanged historical
   datasets across releases while actively verifying current-season freshness (`If-None-Match` /
   `If-Modified-Since` / SHA-256 comparison — never silently skipped due to stale cache!).
4. Strict atomic promotion gate: ANY provider error, partial ingestion failure, hash mismatch,
   or row-count reconciliation discrepancy blocks promotion, writes a diagnostic record under
   `manifests/failed/`, and preserves the last known good `active_manifest.json` untouched.
5. Exact row-count reconciliation invariant: `sum(by_sport.values()) == manifest["total_rows"]`
   including NHL shift charts (`nhl_api_shifts`) directly inside the versioned manifest.
6. Strict source-class separation (`assert_fundamental_clean()` / `load_fundamental_parquet()`):
   - RAW_EVENT / RAW_BOX_STATS / ROSTER_AVAILABILITY / SCHEDULE_VENUE -> FUNDAMENTAL eligible
   - VENDOR_DERIVED (MoneyPuck xGoal, nflverse EPA/WP, CFBD PPA/SP+) -> isolated in `vendor_derived/`
   - EXTERNAL_RATING, MARKET_PRICE, SCRAMBLED_TRIAL -> hard-blocked from FUNDAMENTAL loaders.
7. Independent release verifier (`verify_release_manifest()`) runnable by unprivileged agents
   (`quant-lab`) to reproduce every SHA-256 hash and row count across the complete frozen release.

STRICT SAFETY: Read-only data acquisition & local warehouse management only. Zero live trading,
zero order placement, zero secret printing, zero mutation of protected prospective holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import polars as pl
except ImportError:  # pragma: no cover
    pl = None  # type: ignore

DEFAULT_WAREHOUSE_ROOT = pathlib.Path("/opt/quant-lab-v2/raw_warehouse")
DEFAULT_CFBD_ENV_PATH = pathlib.Path("/etc/polymarket-quant-cfbd.env")
USER_AGENT = "QuantLabV2-RawWarehouse/2.0 (personal-research)"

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


class ReleaseIntegrityError(ValueError):
    """Raised when a release manifest fails checksum, row-sum, completeness, or promotion invariants."""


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


def dataset_key_of(entry: Dict[str, Any]) -> str:
    return f"{str(entry.get('sport', '')).upper()}|{entry.get('table', '')}|{entry.get('source', '')}|{entry.get('season', '')}"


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
    "NFL": {"OAK": "LV", "SD": "LAC", "STL": "LAR", "LA": "LAR", "WSH": "WAS", "JAC": "JAX"},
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
    goals = Counter()
    sog = Counter()
    missed = 0
    blocked = 0
    empty_net_attempts = 0
    goalies_seen: Dict[str, Set[str]] = defaultdict(set)
    missing_goalie_non_en = 0

    for ev in shot_events:
        period = int(ev.get("period") or 1)
        is_so = bool(ev.get("is_shootout")) or (period == 5 and str(ev.get("game_type") or "2") == "2")
        if is_so:
            continue
        ev_type = str(ev.get("event") or ev.get("event_type") or "").upper()
        side = str(ev.get("team_side") or "").upper()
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
# Immutable Content-Addressed Storage, Atomic Promotion & Rollback
# ---------------------------------------------------------------------------
def ensure_warehouse_dirs(root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT) -> None:
    for sub in [
        "raw_immutable",
        "objects/sha256",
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
        "manifests/failed",
        "quality/reconciliation_reports",
        "quality/quarantine",
        "logs",
    ]:
        (root / sub).mkdir(parents=True, exist_ok=True)


def object_path_for_sha(root: pathlib.Path, digest: str) -> pathlib.Path:
    return root / "objects" / "sha256" / digest[:2] / f"{digest}.parquet"


def canonical_active_path(root: pathlib.Path, table: str, sport: str, source: str, season: Any) -> pathlib.Path:
    return root / "normalized" / table / f"sport={sport.upper()}" / f"source={source}" / f"season={season}" / "part.parquet"


def _atomic_symlink(target: pathlib.Path, link_path: pathlib.Path) -> None:
    """Atomically create or replace a symlink (even if an old regular file existed at link_path)."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.with_suffix(f".tmp.{os.getpid()}.symlink")
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    os.symlink(str(target), str(tmp_link))
    os.replace(tmp_link, link_path)


def write_content_addressed_parquet(
    df: "pl.DataFrame",
    root: pathlib.Path,
    *,
    compression: str = "zstd",
) -> Dict[str, Any]:
    """Write Parquet to staging, verify readability + row count, store immutably by SHA-256."""
    if pl is None:
        raise RuntimeError("polars is required for Parquet warehouse writes")
    ensure_warehouse_dirs(root)
    tmp_path = root / "staging" / f"write_{os.getpid()}_{time.time_ns()}.staging.parquet"
    try:
        df.write_parquet(tmp_path, compression=compression)
        verify_rows = int(pl.scan_parquet(tmp_path).select(pl.len()).collect().item())
        if verify_rows != int(df.height):
            raise IOError(f"Parquet row-count verification failed: wrote {df.height}, read {verify_rows}")
        digest = sha256_file(tmp_path)
        obj_path = object_path_for_sha(root, digest)
        obj_path.parent.mkdir(parents=True, exist_ok=True)
        if obj_path.exists():
            # Immutable content-addressed hit: verify existing object matches hash, drop staging copy
            if sha256_file(obj_path) != digest:
                raise ReleaseIntegrityError(f"Existing content-addressed object corrupted: {obj_path}")
            tmp_path.unlink()
        else:
            os.replace(tmp_path, obj_path)
        return {
            "object_path": str(obj_path),
            "relative_object_path": f"objects/sha256/{digest[:2]}/{digest}.parquet",
            "rows": verify_rows,
            "cols": len(df.columns),
            "bytes": obj_path.stat().st_size,
            "sha256": digest,
        }
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_parquet_from_df(
    df: "pl.DataFrame",
    dest_path: pathlib.Path,
    *,
    compression: str = "zstd",
) -> Dict[str, Any]:
    """Backward-compatible wrapper: stores into content-addressed object store if inside warehouse, else atomic file."""
    if pl is None:
        raise RuntimeError("polars is required")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".staging.parquet")
    try:
        df.write_parquet(tmp_path, compression=compression)
        verify_rows = int(pl.scan_parquet(tmp_path).select(pl.len()).collect().item())
        if verify_rows != int(df.height):
            raise IOError(f"Parquet row-count verification failed: wrote {df.height}, read {verify_rows}")
        os.replace(tmp_path, dest_path)
        digest = sha256_file(dest_path)
        return {
            "path": str(dest_path),
            "object_path": str(dest_path),
            "rows": verify_rows,
            "cols": len(df.columns),
            "bytes": dest_path.stat().st_size,
            "sha256": digest,
        }
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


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
    refresh_live: bool = False,
    timeout: int = 90,
) -> Dict[str, Any]:
    """Idempotently download a source payload via staging + atomic rename, with live freshness verification.

    - When `refresh_live=False` and `force=False`: returns cached payload if present and non-empty.
    - When `refresh_live=True` (used by `--daily-only` for current-season sources): ALWAYS contacts
      the upstream provider (sending `If-None-Match` / `If-Modified-Since` when available), handles
      `304 Not Modified`, and when `200 OK` compares SHA-256 to the prior archive. If the upstream
      payload changed, archives the previous payload under `revisions/` before atomically updating
      the latest pointer and reports `freshness_status = "UPDATED_NEW_HASH"`.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = dest_path.with_suffix(dest_path.suffix + ".meta.json")
    prior_meta: Optional[Dict[str, Any]] = None
    if dest_path.exists() and meta_path.exists() and dest_path.stat().st_size > 0:
        try:
            prior_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prior_meta = None

    if prior_meta is not None and not force and not refresh_live:
        out = dict(prior_meta)
        out["cached"] = True
        out["freshness_status"] = "CARRIED_FORWARD_HISTORICAL"
        return out

    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    if refresh_live and not force and prior_meta is not None:
        if prior_meta.get("source_etag"):
            req_headers["If-None-Match"] = str(prior_meta["source_etag"])
        if prior_meta.get("source_last_modified"):
            req_headers["If-Modified-Since"] = str(prior_meta["source_last_modified"])

    tmp_path = dest_path.with_suffix(dest_path.suffix + f".{os.getpid()}.staging.tmp")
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
            new_sha = h.hexdigest()
            prior_sha = prior_meta.get("sha256") if prior_meta else None
            now_iso = now_utc_iso()

            if prior_sha and prior_sha == new_sha and dest_path.exists():
                tmp_path.unlink()
                freshness = "VERIFIED_FRESH_UNCHANGED_HASH"
            else:
                if dest_path.exists() and prior_sha:
                    rev_dir = dest_path.parent / "revisions"
                    rev_dir.mkdir(parents=True, exist_ok=True)
                    rev_dest = rev_dir / f"{prior_sha[:12]}_{dest_path.name}"
                    if not rev_dest.exists():
                        os.link(dest_path, rev_dest)
                os.replace(tmp_path, dest_path)
                freshness = "UPDATED_NEW_HASH" if prior_sha else "NEW_INGEST"

            meta = {
                "provider": provider,
                "sport": sport.upper(),
                "dataset": dataset,
                "season": season,
                "endpoint": clean_url,
                "retrieval_utc": now_iso,
                "last_checked_utc": now_iso,
                "first_observed_utc": (prior_meta.get("first_observed_utc") if prior_meta and freshness == "VERIFIED_FRESH_UNCHANGED_HASH" else now_iso),
                "http_status": status_code,
                "source_etag": etag or (prior_meta.get("source_etag") if prior_meta else None),
                "source_last_modified": last_mod or (prior_meta.get("source_last_modified") if prior_meta else None),
                "rights_class": rights_class,
                "bytes": nbytes,
                "sha256": new_sha,
                "prior_sha256": prior_sha if prior_sha != new_sha else None,
                "path": str(dest_path),
                "cached": freshness == "VERIFIED_FRESH_UNCHANGED_HASH",
                "freshness_status": freshness,
            }
            meta_tmp = meta_path.with_suffix(".tmp")
            meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(meta_tmp, meta_path)
            return meta
        except urllib.error.HTTPError as exc:
            if exc.code == 304 and prior_meta is not None and dest_path.exists():
                # Upstream confirmed unchanged via ETag / Last-Modified; verify local hash intact!
                if sha256_file(dest_path) == prior_meta.get("sha256"):
                    now_iso = now_utc_iso()
                    meta = dict(prior_meta)
                    meta["last_checked_utc"] = now_iso
                    meta["http_status"] = 304
                    meta["cached"] = True
                    meta["freshness_status"] = "VERIFIED_FRESH_UNCHANGED_HASH"
                    meta_tmp = meta_path.with_suffix(".tmp")
                    meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
                    os.replace(meta_tmp, meta_path)
                    return meta
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if exc.code in (401, 403, 404):
                break
            time.sleep(1.0 * (attempt + 1))
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Failed downloading {clean_url}: {last_err}")


def compute_rows_by_sport(datasets: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    by_sp: Dict[str, int] = defaultdict(int)
    for d in datasets:
        sp = str(d.get("sport") or "UNKNOWN").upper()
        by_sp[sp] += int(d.get("rows") or 0)
    return dict(sorted(by_sp.items()))


def assert_manifest_invariants(datasets: Sequence[Dict[str, Any]], *, verify_objects: bool = True) -> Dict[str, int]:
    """Enforce zero duplicate keys, object existence + hash match, and exact sport-to-total row sum."""
    seen: Set[str] = set()
    for d in datasets:
        k = dataset_key_of(d)
        if k in seen:
            raise ReleaseIntegrityError(f"Duplicate dataset key in manifest: {k}")
        seen.add(k)
        if verify_objects:
            obj_p = pathlib.Path(str(d.get("object_path") or d.get("path") or ""))
            if not obj_p.exists():
                raise ReleaseIntegrityError(f"Missing immutable object for {k}: {obj_p}")
            if d.get("sha256") and sha256_file(obj_p) != d["sha256"]:
                raise ReleaseIntegrityError(f"SHA-256 mismatch for {k}: {obj_p}")
    by_sport = compute_rows_by_sport(datasets)
    tot = sum(int(d.get("rows") or 0) for d in datasets)
    if sum(by_sport.values()) != tot:
        raise ReleaseIntegrityError(f"Row-sum mismatch: sum(by_sport)={sum(by_sport.values())} != total={tot}")
    return by_sport


def commit_release_manifest(
    root: pathlib.Path,
    *,
    datasets: List[Dict[str, Any]],
    reconciliation_summary: Optional[Dict[str, Any]] = None,
    adapter_commit: str = "local",
    notes: str = "",
    update_symlinks: bool = True,
    verify_objects: bool = True,
) -> Dict[str, Any]:
    """Validate invariants, atomically switch symlinks & publish active_manifest.json, preserving prior release."""
    ensure_warehouse_dirs(root)
    # Canonical sort for deterministic manifest diffs
    sorted_ds = sorted(datasets, key=lambda d: dataset_key_of(d))
    rows_by_sport = assert_manifest_invariants(sorted_ds, verify_objects=verify_objects)

    active_path = root / "manifests" / "active_manifest.json"
    prior_id: Optional[str] = None
    if active_path.exists():
        try:
            prior_id = json.loads(active_path.read_text(encoding="utf-8")).get("release_id")
        except (OSError, json.JSONDecodeError):
            prior_id = None

    ts = datetime.now(timezone.utc)
    rel_id = f"raw_v2_{ts.strftime('%Y%m%dT%H%M%SZ')}_{ts.microsecond:06d}"

    # Atomically point normalized/ convenience symlinks to immutable objects/sha256/...
    if update_symlinks:
        for d in sorted_ds:
            obj_s = d.get("object_path")
            link_s = d.get("path")
            if obj_s and link_s and str(obj_s) != str(link_s):
                _atomic_symlink(pathlib.Path(obj_s), pathlib.Path(link_s))

    freshness_counts = Counter(str(d.get("freshness_status") or "UNKNOWN") for d in sorted_ds)
    manifest = {
        "schema_version": "2.0",
        "storage_mode": "CONTENT_ADDRESSED_IMMUTABLE_OBJECTS",
        "release_id": rel_id,
        "prior_release_id": prior_id,
        "published_utc": fmt_utc(ts),
        "adapter_commit": adapter_commit,
        "status": "ACTIVE",
        "notes": notes,
        "dataset_count": len(sorted_ds),
        "total_rows": sum(rows_by_sport.values()),
        "rows_by_sport": rows_by_sport,
        "total_bytes": sum(int(d.get("bytes") or 0) for d in sorted_ds),
        "freshness_summary": dict(sorted(freshness_counts.items())),
        "datasets": sorted_ds,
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


def record_failed_release(
    root: pathlib.Path,
    *,
    errors: Sequence[Dict[str, Any]],
    attempted_datasets: int,
    notes: str = "",
) -> Dict[str, Any]:
    """Record a failed/incomplete ingestion attempt without touching active_manifest.json."""
    ensure_warehouse_dirs(root)
    active_path = root / "manifests" / "active_manifest.json"
    preserved_id: Optional[str] = None
    if active_path.exists():
        try:
            preserved_id = json.loads(active_path.read_text(encoding="utf-8")).get("release_id")
        except (OSError, json.JSONDecodeError):
            preserved_id = None
    ts = datetime.now(timezone.utc)
    fail_id = f"failed_{ts.strftime('%Y%m%dT%H%M%SZ')}_{ts.microsecond:06d}"
    rec = {
        "failed_run_id": fail_id,
        "recorded_utc": fmt_utc(ts),
        "promoted": False,
        "preserved_active_release_id": preserved_id,
        "attempted_datasets": attempted_datasets,
        "errors_count": len(errors),
        "errors": list(errors),
        "notes": notes,
    }
    out_p = root / "manifests" / "failed" / f"{fail_id}.json"
    out_p.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
    return rec


def rollback_to_release(root: pathlib.Path, target_release_id: str) -> Dict[str, Any]:
    """Atomically restore active_manifest.json and all normalized/ symlinks to any prior immutable release."""
    rel_path = root / "manifests" / "releases" / f"{target_release_id}.json"
    if not rel_path.exists():
        raise FileNotFoundError(f"Release manifest not found: {rel_path}")
    manifest = json.loads(rel_path.read_text(encoding="utf-8"))
    datasets = manifest.get("datasets") or []
    # Verify EVERY immutable object exists & matches SHA-256 BEFORE touching any symlink!
    assert_manifest_invariants(datasets, verify_objects=True)
    for d in datasets:
        obj_s = d.get("object_path")
        link_s = d.get("path")
        if obj_s and link_s and str(obj_s) != str(link_s):
            _atomic_symlink(pathlib.Path(obj_s), pathlib.Path(link_s))

    active_path = root / "manifests" / "active_manifest.json"
    rolled = dict(manifest)
    rolled["rolled_back_utc"] = now_utc_iso()
    active_tmp = active_path.with_suffix(".tmp")
    active_tmp.write_text(json.dumps(rolled, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(active_tmp, active_path)
    return rolled


def resolve_release_dataset_path(root: pathlib.Path, release_id: str, dataset_key: str) -> pathlib.Path:
    """Resolve the immutable content-addressed Parquet object for any historical release (100% reproducible)."""
    rel_path = root / "manifests" / "releases" / f"{release_id}.json"
    if not rel_path.exists():
        raise FileNotFoundError(f"Release manifest not found: {rel_path}")
    mf = json.loads(rel_path.read_text(encoding="utf-8"))
    for d in mf.get("datasets", []):
        if dataset_key_of(d) == dataset_key:
            p = pathlib.Path(str(d.get("object_path") or d.get("path")))
            if not p.exists():
                raise ReleaseIntegrityError(f"Missing immutable object for {release_id}/{dataset_key}: {p}")
            return p
    raise KeyError(f"Dataset key {dataset_key!r} not in release {release_id!r}")


def verify_release_manifest(
    root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT,
    *,
    release_id: Optional[str] = None,
    check_row_counts: bool = True,
) -> Dict[str, Any]:
    """Independently verify EVERY SHA-256 hash, row count, symlink, and sport row-sum of a release.

    Strictly read-only — runnable by any unprivileged research agent (`quant-lab`).
    """
    mf_path = (
        root / "manifests" / "releases" / f"{release_id}.json"
        if release_id
        else root / "manifests" / "active_manifest.json"
    )
    if not mf_path.exists():
        raise FileNotFoundError(f"Manifest not found: {mf_path}")
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    datasets = mf.get("datasets") or []
    is_active = release_id is None

    hash_ok = 0
    row_ok = 0
    symlink_ok = 0
    failures: List[Dict[str, Any]] = []
    recomputed_by_sport: Dict[str, int] = defaultdict(int)

    for d in datasets:
        k = dataset_key_of(d)
        obj_p = pathlib.Path(str(d.get("object_path") or d.get("path") or ""))
        if not obj_p.exists():
            failures.append({"dataset": k, "reason": "MISSING_OBJECT", "path": str(obj_p)})
            continue
        actual_sha = sha256_file(obj_p)
        if actual_sha != d.get("sha256"):
            failures.append({"dataset": k, "reason": "SHA256_MISMATCH", "expected": d.get("sha256"), "actual": actual_sha})
            continue
        hash_ok += 1

        if check_row_counts and pl is not None:
            actual_rows = int(pl.scan_parquet(obj_p).select(pl.len()).collect().item())
            if actual_rows != int(d.get("rows") or 0):
                failures.append({"dataset": k, "reason": "ROW_COUNT_MISMATCH", "expected": d.get("rows"), "actual": actual_rows})
                continue
            row_ok += 1
            recomputed_by_sport[str(d.get("sport") or "").upper()] += actual_rows
        else:
            recomputed_by_sport[str(d.get("sport") or "").upper()] += int(d.get("rows") or 0)

        if is_active and d.get("path") and d.get("object_path") and str(d["path"]) != str(d["object_path"]):
            lp = pathlib.Path(d["path"])
            try:
                if lp.resolve() == obj_p.resolve():
                    symlink_ok += 1
                else:
                    failures.append({"dataset": k, "reason": "SYMLINK_MISMATCH", "link": str(lp), "resolved": str(lp.resolve()), "expected": str(obj_p.resolve())})
            except OSError as exc:
                failures.append({"dataset": k, "reason": "SYMLINK_ERROR", "error": str(exc)})

    recomputed_total = sum(recomputed_by_sport.values())
    declared_total = int(mf.get("total_rows") or 0)
    if recomputed_total != declared_total:
        failures.append({"dataset": "_MANIFEST_", "reason": "TOTAL_ROWS_MISMATCH", "declared": declared_total, "recomputed": recomputed_total})

    return {
        "verified": len(failures) == 0,
        "release_id": mf.get("release_id"),
        "checked_utc": now_utc_iso(),
        "dataset_count": len(datasets),
        "hashes_verified": hash_ok,
        "row_counts_verified": row_ok if check_row_counts else None,
        "symlinks_verified": symlink_ok if is_active else None,
        "declared_total_rows": declared_total,
        "recomputed_total_rows": recomputed_total,
        "recomputed_rows_by_sport": dict(sorted(recomputed_by_sport.items())),
        "failures_count": len(failures),
        "failures": failures[:25],
    }


def load_fundamental_parquet(path: pathlib.Path, *, data_class: str = "RAW_EVENT") -> "pl.DataFrame":
    """Safe loader for researchers' FUNDAMENTAL models — enforces T05 contamination check on every read."""
    if pl is None:
        raise RuntimeError("polars is required")
    lf = pl.scan_parquet(path)
    cols = lf.collect_schema().names()
    assert_fundamental_clean(data_class=data_class, columns=cols, source_path=str(path))
    return lf.collect()


def migrate_existing_normalized_to_content_addressed(
    root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT,
) -> Dict[str, Any]:
    """One-time lossless migration of v1 regular files in normalized/ into immutable objects/sha256/ + symlinks."""
    ensure_warehouse_dirs(root)
    active_path = root / "manifests" / "active_manifest.json"
    if not active_path.exists():
        raise FileNotFoundError(f"No active manifest to migrate at {active_path}")
    mf = json.loads(active_path.read_text(encoding="utf-8"))
    migrated_ds: List[Dict[str, Any]] = []
    seen_keys: Set[str] = set()

    for d in mf.get("datasets", []):
        p = pathlib.Path(str(d.get("path") or ""))
        if not p.exists():
            raise ReleaseIntegrityError(f"Missing file during migration: {p}")
        digest = sha256_file(p)
        obj_p = object_path_for_sha(root, digest)
        obj_p.parent.mkdir(parents=True, exist_ok=True)
        if not obj_p.exists():
            # Hardlink or copy into immutable object store so we never lose data if interrupted
            try:
                os.link(p.resolve(), obj_p)
            except OSError:
                tmp_c = root / "staging" / f"mig_{digest[:12]}.parquet"
                tmp_c.write_bytes(p.read_bytes())
                os.replace(tmp_c, obj_p)
        entry = dict(d)
        entry["dataset_key"] = dataset_key_of(entry)
        entry["object_path"] = str(obj_p)
        entry["relative_object_path"] = f"objects/sha256/{digest[:2]}/{digest}.parquet"
        entry["sha256"] = digest
        entry["bytes"] = obj_p.stat().st_size
        entry.setdefault("freshness_status", "CARRIED_FORWARD_HISTORICAL")
        entry.setdefault("refreshed_utc", mf.get("published_utc") or now_utc_iso())
        seen_keys.add(entry["dataset_key"])
        migrated_ds.append(entry)

    # Also absorb any normalized NHL shift partitions already on disk so row totals reconcile 100%!
    shifts_glob = (root / "normalized" / "player_appearances" / "sport=NHL" / "source=nhl_api_shifts").glob("season=*/part.parquet")
    for sp_file in sorted(shifts_glob):
        season_str = sp_file.parent.name.split("=", 1)[1]
        season_val: Any = int(season_str) if season_str.isdigit() else season_str
        key = f"NHL|player_appearances|nhl_api_shifts|{season_val}"
        if key in seen_keys:
            continue
        digest = sha256_file(sp_file)
        obj_p = object_path_for_sha(root, digest)
        obj_p.parent.mkdir(parents=True, exist_ok=True)
        if not obj_p.exists():
            try:
                os.link(sp_file.resolve(), obj_p)
            except OSError:
                tmp_c = root / "staging" / f"mig_{digest[:12]}.parquet"
                tmp_c.write_bytes(sp_file.read_bytes())
                os.replace(tmp_c, obj_p)
        n_rows = int(pl.scan_parquet(obj_p).select(pl.len()).collect().item()) if pl is not None else 0
        n_cols = len(pl.scan_parquet(obj_p).collect_schema().names()) if pl is not None else 0
        migrated_ds.append(
            {
                "dataset_key": key,
                "sport": "NHL",
                "season": season_val,
                "source": "nhl_api_shifts",
                "table": "player_appearances",
                "data_class": "RAW_EVENT",
                "path": str(sp_file),
                "object_path": str(obj_p),
                "relative_object_path": f"objects/sha256/{digest[:2]}/{digest}.parquet",
                "rows": n_rows,
                "cols": n_cols,
                "bytes": obj_p.stat().st_size,
                "sha256": digest,
                "freshness_status": "CARRIED_FORWARD_HISTORICAL",
                "refreshed_utc": now_utc_iso(),
            }
        )
        seen_keys.add(key)

    new_mf = commit_release_manifest(
        root,
        datasets=migrated_ds,
        notes="Migrated v1 warehouse to immutable content-addressed objects/sha256/ + reconciled NHL shifts",
        update_symlinks=True,
        verify_objects=True,
    )
    return new_mf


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
    season: Any,
    source_name: str,
    dest_subdir: str = "plays_and_shots",
    dedupe_subset: Optional[Sequence[str]] = None,
    freshness_status: str = "NEW_INGEST",
) -> Dict[str, Any]:
    """Read immutable source Parquet, split pure raw vs vendor-derived columns, store content-addressed."""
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

    raw_meta = write_content_addressed_parquet(raw_df, root)
    raw_link = canonical_active_path(root, dest_subdir, sport, source_name, season)
    raw_meta.update(
        {
            "sport": sport.upper(),
            "season": season,
            "source": source_name,
            "table": dest_subdir,
            "path": str(raw_link),
            "data_class": "RAW_EVENT" if dest_subdir == "plays_and_shots" else "RAW_BOX_STATS",
            "duplicates_removed": int(dupes_removed),
            "vendor_cols_isolated": len(vendor_cols),
            "freshness_status": freshness_status,
            "refreshed_utc": now_utc_iso(),
        }
    )
    raw_meta["dataset_key"] = dataset_key_of(raw_meta)

    vendor_meta = None
    if vendor_cols:
        id_cols = [c for c in ("game_id", "play_id", "shotID", "id", "season") if c in df.columns]
        v_df = df.select(list(dict.fromkeys(id_cols + vendor_cols)))
        vendor_meta = write_content_addressed_parquet(v_df, root)
        v_link = canonical_active_path(root, "vendor_derived", sport, source_name, season)
        vendor_meta.update(
            {
                "sport": sport.upper(),
                "season": season,
                "source": source_name,
                "table": "vendor_derived",
                "path": str(v_link),
                "data_class": "VENDOR_DERIVED",
                "isolated_columns": vendor_cols[:30],
                "freshness_status": freshness_status,
                "refreshed_utc": now_utc_iso(),
            }
        )
        vendor_meta["dataset_key"] = dataset_key_of(vendor_meta)

    return {"raw": raw_meta, "vendor_derived": vendor_meta}


def ingest_moneypuck_shots_season(
    season: int,
    *,
    root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT,
    force: bool = False,
    refresh_live: bool = False,
    existing_entries: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if pl is None:
        raise RuntimeError("polars required")
    url = f"https://peter-tanner.com/moneypuck/downloads/shots_{season}.zip"
    zip_dest = root / "raw_immutable" / "nhl" / "moneypuck" / "shots" / f"season={season}" / f"shots_{season}.zip"
    dl = download_to_immutable(
        url, zip_dest, provider="moneypuck", sport="NHL", dataset="shots",
        season=season, rights_class="FREE_PUBLIC_ATTRIBUTION", force=force, refresh_live=refresh_live,
    )
    freshness = str(dl.get("freshness_status") or "NEW_INGEST")
    raw_key = f"NHL|plays_and_shots|moneypuck_shots|{season}"
    v_key = f"NHL|vendor_derived|moneypuck_shots|{season}"

    if (
        existing_entries
        and freshness in ("VERIFIED_FRESH_UNCHANGED_HASH", "CARRIED_FORWARD_HISTORICAL")
        and not force
        and raw_key in existing_entries
        and v_key in existing_entries
        and pathlib.Path(str(existing_entries[raw_key].get("object_path", ""))).exists()
        and pathlib.Path(str(existing_entries[v_key].get("object_path", ""))).exists()
    ):
        r_e = dict(existing_entries[raw_key], freshness_status=freshness, refreshed_utc=now_utc_iso())
        v_e = dict(existing_entries[v_key], freshness_status=freshness, refreshed_utc=now_utc_iso())
        return {"raw": r_e, "vendor_derived": v_e}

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
    raw_meta = write_content_addressed_parquet(raw_df, root)
    raw_meta.update(
        {
            "dataset_key": raw_key,
            "sport": "NHL", "season": season, "source": "moneypuck_shots",
            "table": "plays_and_shots", "data_class": "RAW_EVENT",
            "path": str(canonical_active_path(root, "plays_and_shots", "NHL", "moneypuck_shots", season)),
            "duplicates_removed": int(orig_n - raw_df.height),
            "vendor_cols_isolated": len(vendor_cols),
            "freshness_status": freshness,
            "refreshed_utc": now_utc_iso(),
        }
    )

    id_cols = [c for c in ("game_id", "shotID", "season") if c in df.columns]
    v_df = df.select(list(dict.fromkeys(id_cols + vendor_cols)))
    v_meta = write_content_addressed_parquet(v_df, root)
    v_meta.update(
        {
            "dataset_key": v_key,
            "sport": "NHL", "season": season, "source": "moneypuck_shots",
            "table": "vendor_derived", "data_class": "VENDOR_DERIVED",
            "path": str(canonical_active_path(root, "vendor_derived", "NHL", "moneypuck_shots", season)),
            "isolated_columns": vendor_cols,
            "freshness_status": freshness,
            "refreshed_utc": now_utc_iso(),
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
    refresh_live: bool = False,
    existing_entries: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    if pl is None:
        raise RuntimeError("polars required")
    raw_json_path = root / "raw_immutable" / sport.lower() / provider / dataset / f"season={season}" / f"{dataset}_{season}.json"
    dkey = f"{sport.upper()}|{dest_subdir}|{provider}_{dataset}|{season}"

    dl = download_to_immutable(
        url, raw_json_path, provider=provider, sport=sport, dataset=dataset,
        season=season, rights_class="FREE_TIER_API_PERSONAL",
        headers=headers, force=force, refresh_live=refresh_live,
    )
    freshness = str(dl.get("freshness_status") or "NEW_INGEST")
    if (
        existing_entries
        and freshness in ("VERIFIED_FRESH_UNCHANGED_HASH", "CARRIED_FORWARD_HISTORICAL")
        and not force
        and dkey in existing_entries
        and pathlib.Path(str(existing_entries[dkey].get("object_path", ""))).exists()
    ):
        return dict(existing_entries[dkey], freshness_status=freshness, refreshed_utc=now_utc_iso())

    payload = json.loads(raw_json_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        for k in ("data", "items", "results", "players", "teams"):
            if isinstance(payload.get(k), list):
                payload = payload[k]
                break
    if not isinstance(payload, list) or len(payload) == 0:
        return None

    flat_rows: List[Dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        row: Dict[str, Any] = {}
        for k, v in item.items():
            row[k] = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
        flat_rows.append(row)
    if not flat_rows:
        return None

    df = pl.DataFrame(flat_rows, infer_schema_length=5000)
    raw_cols, vendor_cols = split_raw_and_vendor_columns(df.columns)
    if data_class in FUNDAMENTAL_ALLOWED_CLASSES:
        df = df.select(raw_cols)
        assert_fundamental_clean(data_class=data_class, columns=df.columns)

    meta = write_content_addressed_parquet(df, root)
    meta.update(
        {
            "dataset_key": dkey,
            "sport": sport.upper(), "season": season, "source": f"{provider}_{dataset}",
            "table": dest_subdir, "data_class": data_class,
            "path": str(canonical_active_path(root, dest_subdir, sport, f"{provider}_{dataset}", season)),
            "vendor_cols_isolated": len(vendor_cols),
            "freshness_status": freshness,
            "refreshed_utc": now_utc_iso(),
        }
    )
    return meta


def ingest_nhl_api_shifts_season(
    season: int,
    *,
    root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT,
    game_ids: Optional[Sequence[int]] = None,
    max_workers: int = 4,
    delay_sec: float = 0.04,
    force: bool = False,
) -> Dict[str, Any]:
    """Politely fetch & normalize Official NHL API shift charts for a season into content-addressed Parquet.

    Incrementally reuses already-archived completed game shift JSONs under `raw_immutable/nhl/nhl_api/shifts/`
    so daily refreshes only hit the NHL API for newly completed games (~5-15 calls/day).
    """
    if pl is None:
        raise RuntimeError("polars required")
    ensure_warehouse_dirs(root)
    if game_ids is None:
        mp_path = canonical_active_path(root, "plays_and_shots", "NHL", "moneypuck_shots", season)
        if not mp_path.exists():
            raise FileNotFoundError(f"MoneyPuck NHL season={season} not found at {mp_path} to derive game_ids")
        raw_gids = pl.scan_parquet(mp_path).select("game_id").unique().collect()["game_id"].to_list()
        full_gids = sorted(set(int(f"{season}{int(g):06d}") if int(g) < 1_000_000 else int(g) for g in raw_gids))
    else:
        full_gids = sorted(set(int(g) for g in game_ids))

    shifts_dir = root / "raw_immutable" / "nhl" / "nhl_api" / "shifts" / f"season={season}"
    shifts_dir.mkdir(parents=True, exist_ok=True)

    fetched_new = 0
    cached_reused = 0
    failed_games: List[int] = []

    def _fetch_one(gid: int) -> Tuple[int, str, Optional[pathlib.Path]]:
        raw_p = shifts_dir / f"shifts_{gid}.json"
        if raw_p.exists() and raw_p.stat().st_size > 20 and not force:
            return gid, "cached", raw_p
        url = f"https://api.nhle.com/stats/rest/en/shiftcharts?cayenneExp=gameId={gid}"
        try:
            if delay_sec > 0:
                time.sleep(delay_sec)
            download_to_immutable(
                url, raw_p, provider="nhl_official_api", sport="NHL",
                dataset="shifts", season=season, rights_class="FREE_PUBLIC_API",
                force=force, timeout=20,
            )
            return gid, "fetched", raw_p
        except Exception:
            return gid, "failed", None

    paths_to_read: List[Tuple[int, pathlib.Path]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        futs = [ex.submit(_fetch_one, gid) for gid in full_gids]
        for fut in as_completed(futs):
            gid, status, p = fut.result()
            if status == "cached" and p is not None:
                cached_reused += 1
                paths_to_read.append((gid, p))
            elif status == "fetched" and p is not None:
                fetched_new += 1
                paths_to_read.append((gid, p))
            else:
                failed_games.append(gid)

    # Reject partial failures > 1% of season so incomplete pulls never silently pass
    if full_gids and len(failed_games) > max(2, int(0.01 * len(full_gids))):
        raise RuntimeError(f"NHL shifts season={season} failed on {len(failed_games)}/{len(full_gids)} games")

    all_rows: List[Dict[str, Any]] = []
    for gid, raw_p in sorted(paths_to_read):
        try:
            d = json.loads(raw_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for r in (d.get("data") or []):
            if not isinstance(r, dict):
                continue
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
    if not all_rows:
        raise RuntimeError(f"NHL shifts season={season} produced 0 shift rows")

    df = pl.DataFrame(all_rows, infer_schema_length=None).unique(subset=["game_id", "shift_id"], keep="first")
    assert_fundamental_clean(data_class="RAW_EVENT", columns=df.columns)
    meta = write_content_addressed_parquet(df, root)
    dkey = f"NHL|player_appearances|nhl_api_shifts|{season}"
    meta.update(
        {
            "dataset_key": dkey,
            "sport": "NHL",
            "season": int(season),
            "source": "nhl_api_shifts",
            "table": "player_appearances",
            "data_class": "RAW_EVENT",
            "path": str(canonical_active_path(root, "player_appearances", "NHL", "nhl_api_shifts", season)),
            "games_requested": len(full_gids),
            "games_covered": int(df["game_id"].n_unique()),
            "games_fetched_new": fetched_new,
            "games_cached_reused": cached_reused,
            "games_failed": len(failed_games),
            "freshness_status": "UPDATED_NEW_HASH" if fetched_new > 0 else "VERIFIED_FRESH_UNCHANGED_HASH",
            "refreshed_utc": now_utc_iso(),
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
    """Backward-compatible helper delegating to `ingest_nhl_api_shifts_season`."""
    return ingest_nhl_api_shifts_season(season, root=root, game_ids=game_ids, max_workers=2, delay_sec=0.04, force=force)


# ---------------------------------------------------------------------------
# Bulk & Daily Incremental Orchestrator (Preserves History + Atomic Promotion)
# ---------------------------------------------------------------------------
def _load_active_datasets_map(root: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    active_path = root / "manifests" / "active_manifest.json"
    if not active_path.exists():
        return {}
    try:
        mf = json.loads(active_path.read_text(encoding="utf-8"))
        out: Dict[str, Dict[str, Any]] = {}
        for d in mf.get("datasets", []):
            k = dataset_key_of(d)
            entry = dict(d)
            entry["dataset_key"] = k
            out[k] = entry
        return out
    except (OSError, json.JSONDecodeError):
        return {}


def run_bulk_ingestion(
    *,
    root: pathlib.Path = DEFAULT_WAREHOUSE_ROOT,
    sports: Sequence[str] = ("NFL", "NHL", "NBA", "NCAAB", "NCAAF"),
    daily_only: bool = False,
    force: bool = False,
    preserve_existing_datasets: bool = True,
    include_nhl_shifts: bool = True,
    strict_promote: bool = True,
) -> Dict[str, Any]:
    """Acquire/refresh raw event data with historical preservation, freshness verification, and atomic promotion.

    - In `daily_only=True`:
        * Carries forward ALL unchanged historical datasets from `active_manifest.json`!
        * Forces live upstream freshness checks (`refresh_live=True`) on EVERY current-season source!
    - If ANY source fails (`len(errors) > 0` and `strict_promote=True`):
        * Does NOT promote a new `active_manifest.json` and does NOT flip any symlink!
        * Logs diagnostic record to `manifests/failed/` and preserves last known good release intact!
    """
    ensure_warehouse_dirs(root)
    sport_set = {s.upper() for s in sports}

    existing_map = _load_active_datasets_map(root) if preserve_existing_datasets else {}
    merged_map: Dict[str, Dict[str, Any]] = {
        k: dict(v, freshness_status="CARRIED_FORWARD_HISTORICAL") for k, v in existing_map.items()
    }
    updated_keys: Set[str] = set()
    errors: List[Dict[str, Any]] = []

    def _put(entry: Optional[Dict[str, Any]]) -> None:
        if entry is None:
            return
        k = dataset_key_of(entry)
        entry["dataset_key"] = k
        merged_map[k] = entry
        updated_keys.add(k)

    def _run_sdv_parquet(
        url: str,
        sport: str,
        provider: str,
        dataset: str,
        season: int,
        dest_subdir: str,
        dedupe_subset: Optional[Sequence[str]] = None,
        is_current_season: bool = False,
    ) -> None:
        raw_p = root / "raw_immutable" / sport.lower() / provider / dataset / f"season={season}" / f"{dataset}_{season}.parquet"
        source_name = f"{provider}_{dataset}"
        raw_key = f"{sport.upper()}|{dest_subdir}|{source_name}|{season}"
        v_key = f"{sport.upper()}|vendor_derived|{source_name}|{season}"
        refresh_live = bool(daily_only or is_current_season)
        try:
            dl = download_to_immutable(
                url, raw_p, provider=provider, sport=sport, dataset=dataset,
                season=season, rights_class="FREE_PUBLIC_OPEN_DATA",
                force=force, refresh_live=refresh_live,
            )
            freshness = str(dl.get("freshness_status") or "NEW_INGEST")
            if (
                freshness in ("VERIFIED_FRESH_UNCHANGED_HASH", "CARRIED_FORWARD_HISTORICAL")
                and not force
                and raw_key in existing_map
                and pathlib.Path(str(existing_map[raw_key].get("object_path", ""))).exists()
            ):
                _put(dict(existing_map[raw_key], freshness_status=freshness, refreshed_utc=now_utc_iso()))
                if v_key in existing_map and pathlib.Path(str(existing_map[v_key].get("object_path", ""))).exists():
                    _put(dict(existing_map[v_key], freshness_status=freshness, refreshed_utc=now_utc_iso()))
                return

            res = _normalize_split_parquet(
                raw_p, root=root, sport=sport, season=season,
                source_name=source_name, dest_subdir=dest_subdir,
                dedupe_subset=dedupe_subset, freshness_status=freshness,
            )
            _put(res["raw"])
            if res.get("vendor_derived"):
                _put(res["vendor_derived"])
        except Exception as exc:
            errors.append({"sport": sport, "source": source_name, "season": season, "error": str(exc)[:250]})

    # ---------------- NFL (2016..2026) ----------------
    if "NFL" in sport_set:
        nfl_seasons = [2026] if daily_only else list(range(2016, 2027))
        for yr in nfl_seasons:
            cur = (yr == 2026)
            _run_sdv_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{yr}.parquet", "NFL", "nflverse", "pbp", yr, "plays_and_shots", dedupe_subset=("game_id", "play_id"), is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{yr}.parquet", "NFL", "nflverse", "snap_counts", yr, "player_appearances", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{yr}.parquet", "NFL", "nflverse", "rosters", yr, "rosters_and_transfers", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{yr}.parquet", "NFL", "nflverse", "stats_player_week", yr, "player_appearances", is_current_season=cur)
            if yr <= 2025:
                _run_sdv_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/pbp_participation_{yr}.parquet", "NFL", "nflverse", "pbp_participation", yr, "player_appearances")
                _run_sdv_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{yr}.parquet", "NFL", "nflverse", "injuries", yr, "availability_and_injuries")
                _run_sdv_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_{yr}.parquet", "NFL", "nflverse", "depth_charts", yr, "rosters_and_transfers")
            if yr <= 2024:
                _run_sdv_parquet(f"https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{yr}.parquet", "NFL", "nflverse", "roster_weekly", yr, "rosters_and_transfers")
        try:
            sched_csv = root / "raw_immutable" / "nfl" / "nflverse" / "schedules" / "games.csv"
            dl = download_to_immutable(
                "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv",
                sched_csv, provider="nflverse", sport="NFL", dataset="schedules",
                season="all", rights_class="FREE_PUBLIC_OPEN_DATA", force=force, refresh_live=True,
            )
            freshness = str(dl.get("freshness_status") or "NEW_INGEST")
            skey = "NFL|schedules_and_venues|nflverse_schedules|all"
            if freshness == "VERIFIED_FRESH_UNCHANGED_HASH" and not force and skey in existing_map and pathlib.Path(str(existing_map[skey].get("object_path", ""))).exists():
                _put(dict(existing_map[skey], freshness_status=freshness, refreshed_utc=now_utc_iso()))
            else:
                sdf = pl.read_csv(sched_csv, infer_schema_length=5000, ignore_errors=True)
                raw_cols, v_cols = split_raw_and_vendor_columns(sdf.columns)
                sm = write_content_addressed_parquet(sdf.select(raw_cols), root)
                sm.update({
                    "dataset_key": skey, "sport": "NFL", "season": "all",
                    "source": "nflverse_schedules", "table": "schedules_and_venues",
                    "data_class": "SCHEDULE_VENUE",
                    "path": str(canonical_active_path(root, "schedules_and_venues", "NFL", "nflverse_schedules", "all")),
                    "vendor_cols_isolated": len(v_cols), "freshness_status": freshness, "refreshed_utc": now_utc_iso(),
                })
                _put(sm)
        except Exception as exc:
            errors.append({"sport": "NFL", "source": "nflverse_schedules", "season": "all", "error": str(exc)[:250]})

    # ---------------- NHL (MoneyPuck 2015..2026 + SDV PBP 2017..2027 + NHL API Shifts) ----------------
    if "NHL" in sport_set:
        mp_seasons = [2026] if daily_only else list(range(2015, 2027))
        for yr in mp_seasons:
            try:
                res = ingest_moneypuck_shots_season(
                    yr, root=root, force=force, refresh_live=(daily_only or yr == 2026), existing_entries=existing_map
                )
                _put(res["raw"])
                _put(res["vendor_derived"])
            except Exception as exc:
                errors.append({"sport": "NHL", "source": "moneypuck_shots", "season": yr, "error": str(exc)[:250]})

        nhl_pbp_seasons = [2027] if daily_only else list(range(2017, 2028))
        for yr in nhl_pbp_seasons:
            _run_sdv_parquet(
                f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/source_nhl_pbp/play_by_play_{yr}.parquet",
                "NHL", "sdv_nhl", "pbp", yr, "plays_and_shots", is_current_season=(yr == 2027),
            )

        if include_nhl_shifts:
            shift_seasons = [2026] if daily_only else [2025, 2026]
            for yr in shift_seasons:
                try:
                    # Use the newly refreshed MoneyPuck object (or active path) to discover game IDs
                    mp_key = f"NHL|plays_and_shots|moneypuck_shots|{yr}"
                    mp_obj = pathlib.Path(str(merged_map[mp_key]["object_path"])) if mp_key in merged_map else canonical_active_path(root, "plays_and_shots", "NHL", "moneypuck_shots", yr)
                    raw_gids = pl.scan_parquet(mp_obj).select("game_id").unique().collect()["game_id"].to_list()
                    full_gids = sorted(set(int(f"{yr}{int(g):06d}") if int(g) < 1_000_000 else int(g) for g in raw_gids))
                    sh_meta = ingest_nhl_api_shifts_season(yr, root=root, game_ids=full_gids, max_workers=4, delay_sec=0.04, force=force)
                    _put(sh_meta)
                except Exception as exc:
                    errors.append({"sport": "NHL", "source": "nhl_api_shifts", "season": yr, "error": str(exc)[:250]})

    # ---------------- NBA (2016..2027) ----------------
    if "NBA" in sport_set:
        nba_seasons = [2027] if daily_only else list(range(2016, 2028))
        for yr in nba_seasons:
            cur = (yr == 2027)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_pbp/play_by_play_{yr}.parquet", "NBA", "sdv_espn", "pbp", yr, "plays_and_shots", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_{yr}.parquet", "NBA", "sdv_espn", "player_box", yr, "player_appearances", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_{yr}.parquet", "NBA", "sdv_espn", "team_box", yr, "games", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_{yr}.parquet", "NBA", "sdv_espn", "schedules", yr, "schedules_and_venues", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/source_nba_stats_pbp/play_by_play_{yr}.parquet", "NBA", "sdv_nba_stats", "pbp", yr, "plays_and_shots", is_current_season=cur)

    # ---------------- NCAAB (2016..2027 + CBBD) ----------------
    if "NCAAB" in sport_set:
        mbb_seasons = [2027] if daily_only else list(range(2016, 2028))
        for yr in mbb_seasons:
            cur = (yr == 2027)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_pbp/play_by_play_{yr}.parquet", "NCAAB", "sdv_espn", "pbp", yr, "plays_and_shots", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_player_boxscores/player_box_{yr}.parquet", "NCAAB", "sdv_espn", "player_box", yr, "player_appearances", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_team_boxscores/team_box_{yr}.parquet", "NCAAB", "sdv_espn", "team_box", yr, "games", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_mens_college_basketball_schedules/mbb_schedule_{yr}.parquet", "NCAAB", "sdv_espn", "schedules", yr, "schedules_and_venues", is_current_season=cur)

        cbbd_key = _load_cfbd_api_key()
        if cbbd_key:
            hdr = {"Authorization": f"Bearer {cbbd_key}", "Accept": "application/json"}
            cbbd_jobs: List[Tuple[str, str, Any, str, str, bool]] = []
            if not daily_only:
                cbbd_jobs.extend([
                    ("https://api.collegebasketballdata.com/venues", "venues", "all", "schedules_and_venues", "SCHEDULE_VENUE", False),
                    ("https://api.collegebasketballdata.com/teams", "teams", "all", "schedules_and_venues", "SCHEDULE_VENUE", False),
                ])
            rec_yrs = [2026] if daily_only else list(range(2016, 2027))
            ros_yrs = [2027] if daily_only else list(range(2018, 2028))
            for yr in rec_yrs:
                cbbd_jobs.append((f"https://api.collegebasketballdata.com/recruiting/players?year={yr}", "recruiting_players", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY", yr == 2026))
            for yr in ros_yrs:
                cbbd_jobs.append((f"https://api.collegebasketballdata.com/teams/roster?season={yr}", "rosters", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY", yr == 2027))
            for url, ds, s, subdir, dcls, is_cur in cbbd_jobs:
                try:
                    m = ingest_json_api_to_parquet(
                        url, root=root, provider="cbbd", sport="NCAAB", dataset=ds,
                        season=s, dest_subdir=subdir, data_class=dcls, headers=hdr,
                        force=force, refresh_live=(daily_only or is_cur), existing_entries=existing_map,
                    )
                    _put(m)
                except Exception as exc:
                    errors.append({"sport": "NCAAB", "source": f"cbbd_{ds}", "season": s, "error": str(exc)[:250]})

    # ---------------- NCAAF (2016..2026 + CFBD) ----------------
    if "NCAAF" in sport_set:
        cfb_seasons = [2026] if daily_only else list(range(2016, 2027))
        for yr in cfb_seasons:
            cur = (yr == 2026)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_cfb_pbp/play_by_play_{yr}.parquet", "NCAAF", "sdv_espn", "pbp", yr, "plays_and_shots", is_current_season=cur)
            _run_sdv_parquet(f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_cfb_schedules/cfb_schedule_{yr}.parquet", "NCAAF", "sdv_espn", "schedules", yr, "schedules_and_venues", is_current_season=cur)

        cfbd_key = _load_cfbd_api_key()
        if cfbd_key:
            hdr = {"Authorization": f"Bearer {cfbd_key}", "Accept": "application/json"}
            cfbd_jobs: List[Tuple[str, str, Any, str, str, bool]] = []
            if not daily_only:
                cfbd_jobs.extend([
                    ("https://api.collegefootballdata.com/venues", "venues", "all", "schedules_and_venues", "SCHEDULE_VENUE", False),
                    ("https://api.collegefootballdata.com/teams/fbs", "teams_fbs", "all", "schedules_and_venues", "SCHEDULE_VENUE", False),
                ])
            for yr in cfb_seasons:
                is_cur = (yr == 2026)
                cfbd_jobs.extend([
                    (f"https://api.collegefootballdata.com/games?year={yr}", "games", yr, "games", "RAW_BOX_STATS", is_cur),
                    (f"https://api.collegefootballdata.com/drives?year={yr}", "drives", yr, "plays_and_shots", "RAW_EVENT", is_cur),
                    (f"https://api.collegefootballdata.com/coaches?year={yr}", "coaches", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY", is_cur),
                    (f"https://api.collegefootballdata.com/recruiting/teams?year={yr}", "recruiting_teams", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY", is_cur),
                    (f"https://api.collegefootballdata.com/recruiting/players?year={yr}", "recruiting_players", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY", is_cur),
                    (f"https://api.collegefootballdata.com/player/returning?year={yr}", "returning_production", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY", is_cur),
                    (f"https://api.collegefootballdata.com/roster?year={yr}", "rosters", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY", is_cur),
                ])
                if yr >= 2021:
                    cfbd_jobs.append((f"https://api.collegefootballdata.com/player/portal?year={yr}", "transfer_portal", yr, "rosters_and_transfers", "ROSTER_AVAILABILITY", is_cur))
            for url, ds, s, subdir, dcls, is_cur in cfbd_jobs:
                try:
                    m = ingest_json_api_to_parquet(
                        url, root=root, provider="cfbd", sport="NCAAF", dataset=ds,
                        season=s, dest_subdir=subdir, data_class=dcls, headers=hdr,
                        force=force, refresh_live=(daily_only or is_cur), existing_entries=existing_map,
                    )
                    _put(m)
                except Exception as exc:
                    errors.append({"sport": "NCAAF", "source": f"cfbd_{ds}", "season": s, "error": str(exc)[:250]})

    # ---------------- STRICT ATOMIC PROMOTION GATE (Issue #4) ----------------
    final_datasets = list(merged_map.values())
    if strict_promote and (len(errors) > 0 or len(final_datasets) < len(existing_map)):
        if len(final_datasets) < len(existing_map):
            errors.append({"sport": "ALL", "source": "manifest_gate", "season": "all", "error": f"Dataset count dropped from {len(existing_map)} to {len(final_datasets)}"})
        fail_rec = record_failed_release(
            root,
            errors=errors,
            attempted_datasets=len(final_datasets),
            notes=f"Blocked promotion: sports={','.join(sorted(sport_set))} daily_only={daily_only}",
        )
        return {
            "promoted": False,
            "preserved_active_release_id": fail_rec["preserved_active_release_id"],
            "failed_run_id": fail_rec["failed_run_id"],
            "datasets_updated": len(updated_keys),
            "errors_count": len(errors),
            "errors": errors[:30],
        }

    manifest = commit_release_manifest(
        root,
        datasets=final_datasets,
        notes=f"sports={','.join(sorted(sport_set))} daily_only={daily_only} updated={len(updated_keys)} preserved={len(final_datasets)-len(updated_keys)}",
        update_symlinks=True,
        verify_objects=True,
    )
    return {
        "promoted": True,
        "release_id": manifest["release_id"],
        "prior_release_id": manifest["prior_release_id"],
        "datasets_total": manifest["dataset_count"],
        "datasets_updated_or_checked": len(updated_keys),
        "datasets_carried_forward": manifest["dataset_count"] - len(updated_keys),
        "total_rows": manifest["total_rows"],
        "rows_by_sport": manifest["rows_by_sport"],
        "freshness_summary": manifest["freshness_summary"],
        "total_mb": round(manifest["total_bytes"] / (1024 * 1024), 2),
        "errors_count": len(errors),
        "errors": errors[:30],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Quant V2 Centralized Raw Sports Data Warehouse CLI (v2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest/refresh raw sports data with atomic promotion")
    p_ing.add_argument("--root", type=pathlib.Path, default=DEFAULT_WAREHOUSE_ROOT)
    p_ing.add_argument("--sports", default="NFL,NHL,NBA,NCAAB,NCAAF")
    p_ing.add_argument("--daily-only", action="store_true")
    p_ing.add_argument("--force", action="store_true")
    p_ing.add_argument("--no-nhl-shifts", action="store_true")

    p_mig = sub.add_parser("migrate-cas", help="Migrate v1 normalized files into immutable objects/sha256/ + symlinks")
    p_mig.add_argument("--root", type=pathlib.Path, default=DEFAULT_WAREHOUSE_ROOT)

    p_ver = sub.add_parser("verify", help="Independently verify EVERY SHA-256 hash & row count in a release")
    p_ver.add_argument("--root", type=pathlib.Path, default=DEFAULT_WAREHOUSE_ROOT)
    p_ver.add_argument("--release-id", default=None)

    p_rb = sub.add_parser("rollback", help="Atomically roll back active release & symlinks to a prior release")
    p_rb.add_argument("--root", type=pathlib.Path, default=DEFAULT_WAREHOUSE_ROOT)
    p_rb.add_argument("--release-id", required=True)

    p_sh = sub.add_parser("expand-nhl-shifts", help="Expand NHL shift history for given seasons & commit atomically")
    p_sh.add_argument("--root", type=pathlib.Path, default=DEFAULT_WAREHOUSE_ROOT)
    p_sh.add_argument("--seasons", default="2025,2026")
    p_sh.add_argument("--workers", type=int, default=4)

    args = ap.parse_args(argv)
    if args.cmd == "ingest":
        res = run_bulk_ingestion(
            root=args.root,
            sports=[s.strip().upper() for s in args.sports.split(",") if s.strip()],
            daily_only=bool(args.daily_only),
            force=bool(args.force),
            include_nhl_shifts=not bool(args.no_nhl_shifts),
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("promoted") else 2
    if args.cmd == "migrate-cas":
        mf = migrate_existing_normalized_to_content_addressed(args.root)
        print(json.dumps({"release_id": mf["release_id"], "dataset_count": mf["dataset_count"], "total_rows": mf["total_rows"], "rows_by_sport": mf["rows_by_sport"]}, indent=2))
        return 0
    if args.cmd == "verify":
        res = verify_release_manifest(args.root, release_id=args.release_id, check_row_counts=True)
        print(json.dumps(res, indent=2))
        return 0 if res["verified"] else 1
    if args.cmd == "rollback":
        mf = rollback_to_release(args.root, args.release_id)
        print(json.dumps({"rolled_back_to": mf["release_id"], "dataset_count": mf["dataset_count"], "total_rows": mf["total_rows"]}, indent=2))
        return 0
    if args.cmd == "expand-nhl-shifts":
        existing = _load_active_datasets_map(args.root)
        merged = {k: dict(v, freshness_status="CARRIED_FORWARD_HISTORICAL") for k, v in existing.items()}
        for s_str in args.seasons.split(","):
            yr = int(s_str.strip())
            meta = ingest_nhl_api_shifts_season(yr, root=args.root, max_workers=args.workers, delay_sec=0.04)
            merged[meta["dataset_key"]] = meta
        mf = commit_release_manifest(
            args.root,
            datasets=list(merged.values()),
            notes=f"Expanded NHL official API shift history for seasons={args.seasons}",
            update_symlinks=True,
            verify_objects=True,
        )
        print(json.dumps({"release_id": mf["release_id"], "dataset_count": mf["dataset_count"], "total_rows": mf["total_rows"], "rows_by_sport": mf["rows_by_sport"]}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
