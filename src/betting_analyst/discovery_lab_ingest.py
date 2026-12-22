"""Hardened SportsDataIO Discovery Lab 5-Sport Ingestion, Physical Outcome Separation & Immutable Versioning (DEC-018 v2).

Consumes strictly authorized personal-use Discovery Lab keys from
`/etc/polymarket-quant-sportsdataio-discovery.env` (`0600 root:root`) via
`/api/{sport}/{fantasy,odds}/json/...`.

Key hardening guarantees (v2.0):
1. ZERO trial fallback: NEVER reads `SPORTSDATAIO_API_KEY`; runs `assert_not_scrambled_trial_data()`
   on every fetched and cached response.
2. PHYSICAL SEPARATION OF OUTCOMES FROM PREGAME DATA:
   - `odds_pregame/pregame_odds.parquet` & `pregame_odds_line_movement.parquet` (`MARKET_PRICE_PREGAME`):
     strictly stripped of all score/status/outcome columns AND filtered to `updated_utc < date_time_utc`
     (`minutes_before_start > 0`), deduplicated on stable keys.
   - `outcomes/settlement_outcomes.parquet` (`SETTLEMENT_OUTCOME`): physically isolated directory holding
     final scores and game statuses; any post-start odd ticks are quarantined in `outcomes/poststart_*.parquet`.
   - `reference/games_schedule.parquet` & `stadiums.parquet` (`SCHEDULE_VENUE`): strictly stripped of both
     final scores AND market odds.
3. PROJECTION POINT-IN-TIME (PIT) INTEGRITY GUARD:
   - Historical Discovery Lab projection endpoints lack an `Updated`/`Created` publication timestamp and
     empirical forensics proved NBA `Started` matches actual starters 99.97% (0/7,827 DNP starters).
   - Therefore all historical projections strip post-hoc flags (`Started`, `Played`, `SnapCountsConfirmed`,
     `IsGameOver`, `IsClosed`), carry `data_class="VENDOR_DERIVED_UNVERIFIED_PIT"`,
     `pit_status="UNVERIFIABLE_HISTORICAL_PIT"`, and `confirmatory_backtest_eligible=False`.
   - `load_discovery_lab_parquet()` refuses to load unverifiable projections for confirmatory backtests
     unless `allow_unverified_pit=True` is explicitly passed for exploratory work.
4. IMMUTABLE CONTENT-ADDRESSED VERSIONING, COMPLETE-MANIFEST PRESERVATION & ROLLBACK:
   - Objects stored immutably at `objects/sha256/<ab>/<sha256>.parquet` (`0440`).
   - Release manifests stored at `manifests/releases/<release_id>.json`; atomic swap of
     `manifests/active_manifest.json` + root `manifest.json` symlink + `normalized/` symlinks.
   - Preserves all unchanged datasets across quota-resumed runs, blocks promotion on fatal errors or
     unexpected row regressions, and supports `verify` (as `quant-lab`) and `rollback --release-id`.
5. 5-SPORT LINE MOVEMENT EXPANSION:
   - Prioritized unique-game `GameOddsLineMovement` collection across NFL, NBA, NHL, and NCAAB
     (postseason/marquee unique games prioritized after core projections/odds finish).
   - NCAAF empirically verified as single-closing-tick-only (11/11 sampled games) and flagged explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import polars as pl

from betting_analyst.sportsdataio_isolated import (
    DEFAULT_DISCOVERY_DIR,
    DEFAULT_DISCOVERY_ENV_PATH,
    PROVENANCE_DISCOVERY_LAB,
    assert_not_scrambled_trial_data,
    eastern_to_utc_iso,
    load_discovery_lab_key,
)

USER_AGENT = "QuantLabV2-DiscoveryLabIngest/2.0 (personal-research)"
SCHEMA_VERSION = "2.0"

# Columns that MUST NEVER appear in pregame odds, line movement, or schedule reference files.
FORBIDDEN_OUTCOME_COLS: Set[str] = {
    "home_score",
    "away_score",
    "status",
    "HomeTeamScore",
    "AwayTeamScore",
    "HomeScore",
    "AwayScore",
    "Status",
    "IsGameOver",
    "IsClosed",
    "PointSpreadOutcome",
    "OverUnderOutcome",
    "WinningTeam",
    "Winner",
    "FinalScore",
    "HomeTeamRuns",
    "AwayTeamRuns",
    "HomeTeamHits",
    "AwayTeamHits",
    "HomeTeamErrors",
    "AwayTeamErrors",
    "Period",
    "Quarter",
    "QuarterDescription",
    "Inning",
    "TimeRemaining",
    "TimeRemainingMinutes",
    "TimeRemainingSeconds",
    "Quarters",
    "Periods",
    "Innings",
    "GameEndDateTime",
    "GameEndDateTime_utc",
    "HomeScoreQuarter1",
    "HomeScoreQuarter2",
    "HomeScoreQuarter3",
    "HomeScoreQuarter4",
    "HomeScoreOvertime",
    "AwayScoreQuarter1",
    "AwayScoreQuarter2",
    "AwayScoreQuarter3",
    "AwayScoreQuarter4",
    "AwayScoreOvertime",
    "Score",
    "HasStarted",
    "Has1stQuarterStarted",
    "Has2ndQuarterStarted",
    "Has3rdQuarterStarted",
    "Has4thQuarterStarted",
    "IsOver",
    "IsInProgress",
    "Closed",
}

# Market-price columns stripped from pure SCHEDULE_VENUE reference files.
FORBIDDEN_MARKET_COLS_IN_SCHEDULE: Set[str] = {
    "PointSpread",
    "OverUnder",
    "AwayTeamMoneyLine",
    "HomeTeamMoneyLine",
    "PointSpreadAwayTeamMoneyLine",
    "PointSpreadHomeTeamMoneyLine",
    "OverPayout",
    "UnderPayout",
    "HomePointSpread",
    "AwayPointSpread",
}

# Post-hoc / contaminated fields stripped from historical projections lacking publication timestamps.
FORBIDDEN_PROJECTION_POSTHOC_COLS: Set[str] = {
    "Started",
    "Played",
    "SnapCountsConfirmed",
    "IsGameOver",
    "IsClosed",
    "LineupConfirmed",
    "LineupStatus",
}


class DiscoveryLabLeakageError(RuntimeError):
    """Raised when outcome/post-start/unverified-PIT leakage is detected or blocked."""


class DiscoveryLabPromotionError(RuntimeError):
    """Raised when a release fails integrity or non-regression checks and cannot be promoted."""


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_release_id() -> str:
    now = datetime.now(timezone.utc)
    return f"dlab_v2_{now.strftime('%Y%m%dT%H%M%SZ')}_{now.microsecond:06d}"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_utc_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts or not isinstance(ts, str):
        return None
    s = ts.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _atomic_symlink(target: pathlib.Path, link_path: pathlib.Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_link = link_path.with_name(f".{link_path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    rel_target = os.path.relpath(target, start=link_path.parent)
    os.symlink(rel_target, tmp_link)
    os.replace(tmp_link, link_path)


def _strip_cols(rows: Sequence[Dict[str, Any]], forbidden: Set[str]) -> List[Dict[str, Any]]:
    forbidden_l = {c.lower() for c in forbidden}
    out: List[Dict[str, Any]] = []
    for r in rows:
        out.append({k: v for k, v in r.items() if k not in forbidden and k.lower() not in forbidden_l})
    return out


def _flatten_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    extra: Optional[Dict[str, Any]] = None,
    strip_cols: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    ts_keys = {"DateTime", "Created", "Updated", "LastSeen", "Day", "GameDate"}
    strip_l = {c.lower() for c in (strip_cols or set())}
    out: List[Dict[str, Any]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        r: Dict[str, Any] = {}
        if extra:
            r.update(extra)
        for k, v in item.items():
            if strip_l and k.lower() in strip_l:
                continue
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


def split_odds_and_outcomes(
    games: Sequence[Dict[str, Any]],
    *,
    sport: str,
    season: int,
    season_tag: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Physically separate pregame odds, quarantined post-start odds, and settlement outcomes.

    Returns:
        (pregame_odds_rows, poststart_odds_rows, settlement_outcome_rows)
    """
    pregame_rows: List[Dict[str, Any]] = []
    poststart_rows: List[Dict[str, Any]] = []
    outcome_rows: List[Dict[str, Any]] = []

    sp_u = sport.upper()
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("GameId") or g.get("GameID") or g.get("ScoreId") or g.get("ScoreID")
        dt_raw = g.get("DateTime") or g.get("Day")
        dt_utc = eastern_to_utc_iso(dt_raw) if isinstance(dt_raw, str) else None
        dt_obj = _parse_utc_iso(dt_utc)
        home_team = g.get("HomeTeamName") or g.get("HomeTeam")
        away_team = g.get("AwayTeamName") or g.get("AwayTeam")
        season_type = g.get("SeasonType")
        is_post = bool(
            (isinstance(season_type, int) and season_type == 3)
            or (isinstance(season_tag, str) and "POST" in season_tag.upper())
        )

        # 1. Isolated settlement outcome row (physically separated from pregame odds)
        h_score = g.get("HomeTeamScore") if g.get("HomeTeamScore") is not None else g.get("HomeScore")
        a_score = g.get("AwayTeamScore") if g.get("AwayTeamScore") is not None else g.get("AwayScore")
        outcome_rows.append(
            {
                "sport": sp_u,
                "season": int(season),
                "season_type": season_type,
                "is_postseason": is_post,
                "game_id": gid,
                "date_time_et": dt_raw,
                "date_time_utc": dt_utc,
                "home_team": home_team,
                "away_team": away_team,
                "status": g.get("Status"),
                "home_score": h_score,
                "away_score": a_score,
            }
        )

        # 2. Pure pregame odds rows (ZERO score/status/outcome fields)
        pregame_list = g.get("PregameOdds") or []
        for o in pregame_list:
            if not isinstance(o, dict):
                continue
            cr = o.get("Created")
            up = o.get("Updated")
            cr_utc = eastern_to_utc_iso(cr) if isinstance(cr, str) else None
            up_utc = eastern_to_utc_iso(up) if isinstance(up, str) else None
            up_obj = _parse_utc_iso(up_utc)

            mins_before: Optional[float] = None
            is_strictly_pregame = False
            if dt_obj is not None and up_obj is not None:
                mins_before = round((dt_obj - up_obj).total_seconds() / 60.0, 4)
                is_strictly_pregame = mins_before > 0.0

            row = {
                "sport": sp_u,
                "season": int(season),
                "season_type": season_type,
                "is_postseason": is_post,
                "game_id": gid,
                "date_time_et": dt_raw,
                "date_time_utc": dt_utc,
                "home_team": home_team,
                "away_team": away_team,
                "game_odd_id": o.get("GameOddId"),
                "sportsbook": o.get("Sportsbook"),
                "sportsbook_id": o.get("SportsbookId"),
                "odd_type": o.get("OddType"),
                "created_et": cr,
                "created_utc": cr_utc,
                "updated_et": up,
                "updated_utc": up_utc,
                "minutes_before_start": mins_before,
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
            if is_strictly_pregame:
                pregame_rows.append(row)
            else:
                row["quarantine_reason"] = (
                    "missing_timestamp"
                    if mins_before is None
                    else f"post_or_at_start_minutes_before={mins_before}"
                )
                poststart_rows.append(row)

    return pregame_rows, poststart_rows, outcome_rows


def extract_schedule_and_outcomes(
    games: Sequence[Dict[str, Any]],
    *,
    sport: str,
    season: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split a schedule/scores response into pure SCHEDULE_VENUE rows and SETTLEMENT_OUTCOME rows."""
    sched_strip = FORBIDDEN_OUTCOME_COLS | FORBIDDEN_MARKET_COLS_IN_SCHEDULE
    sched_rows = _flatten_rows(games, extra={"sport": sport.upper(), "season": int(season)}, strip_cols=sched_strip)
    out_rows: List[Dict[str, Any]] = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("GameId") or g.get("GameID") or g.get("ScoreId") or g.get("ScoreID")
        dt_raw = g.get("DateTime") or g.get("Day")
        dt_utc = eastern_to_utc_iso(dt_raw) if isinstance(dt_raw, str) else None
        h_score = g.get("HomeTeamScore") if g.get("HomeTeamScore") is not None else g.get("HomeScore")
        a_score = g.get("AwayTeamScore") if g.get("AwayTeamScore") is not None else g.get("AwayScore")
        st = g.get("SeasonType")
        out_rows.append(
            {
                "sport": sport.upper(),
                "season": int(season),
                "season_type": st,
                "is_postseason": bool(isinstance(st, int) and st == 3),
                "game_id": gid,
                "date_time_et": dt_raw,
                "date_time_utc": dt_utc,
                "home_team": g.get("HomeTeamName") or g.get("HomeTeam"),
                "away_team": g.get("AwayTeamName") or g.get("AwayTeam"),
                "status": g.get("Status"),
                "home_score": h_score,
                "away_score": a_score,
            }
        )
    return sched_rows, out_rows


def _dedup_dataframe(df: pl.DataFrame, subset: Sequence[str]) -> Tuple[pl.DataFrame, int]:
    valid_cols = [c for c in subset if c in df.columns]
    if not valid_cols or df.height == 0:
        return df, 0
    before = df.height
    deduped = df.unique(subset=valid_cols, keep="last", maintain_order=True)
    return deduped, before - deduped.height


def _assert_zero_leakage_dataframe(df: pl.DataFrame, *, data_class: str, dataset: str) -> None:
    """Enforce zero outcome columns & strict pregame timing on non-outcome tables."""
    cols_lower = {c.lower(): c for c in df.columns}
    if data_class not in ("SETTLEMENT_OUTCOME", "QUARANTINED_POSTSTART", "RAW_BOX_STATS"):
        bad = [cols_lower[c.lower()] for c in FORBIDDEN_OUTCOME_COLS if c.lower() in cols_lower]
        if bad:
            raise DiscoveryLabLeakageError(
                f"Forbidden outcome columns {sorted(bad)} detected in {dataset} (data_class={data_class})"
            )
    if data_class == "SCHEDULE_VENUE":
        bad_mkt = [cols_lower[c.lower()] for c in FORBIDDEN_MARKET_COLS_IN_SCHEDULE if c.lower() in cols_lower]
        if bad_mkt:
            raise DiscoveryLabLeakageError(
                f"Forbidden market-price columns {sorted(bad_mkt)} detected in schedule {dataset}"
            )
    if data_class == "VENDOR_DERIVED_UNVERIFIED_PIT":
        bad_ph = [cols_lower[c.lower()] for c in FORBIDDEN_PROJECTION_POSTHOC_COLS if c.lower() in cols_lower]
        if bad_ph:
            raise DiscoveryLabLeakageError(
                f"Forbidden post-hoc projection columns {sorted(bad_ph)} detected in {dataset}"
            )
    if data_class == "MARKET_PRICE_PREGAME" and "minutes_before_start" in df.columns and df.height > 0:
        n_bad = int(
            df.filter(pl.col("minutes_before_start").is_null() | (pl.col("minutes_before_start") <= 0)).height
        )
        if n_bad > 0:
            raise DiscoveryLabLeakageError(
                f"{n_bad} post-start or null-timestamp rows detected in pregame odds dataset {dataset}"
            )


def _store_immutable_parquet(
    rows: List[Dict[str, Any]],
    *,
    root: pathlib.Path,
    sport: str,
    season: Any,
    dataset: str,
    category: str,
    data_class: str,
    dedup_keys: Optional[Sequence[str]] = None,
    pit_status: str = "VERIFIED_PREGAME",
    confirmatory_backtest_eligible: bool = True,
    coverage_status: str = "COMPLETE",
    coverage_detail: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not rows:
        return None
    df = pl.DataFrame(rows, infer_schema_length=None)
    dups_removed = 0
    if dedup_keys:
        df, dups_removed = _dedup_dataframe(df, dedup_keys)
    _assert_zero_leakage_dataframe(df, data_class=data_class, dataset=dataset)

    staging_dir = root / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    tmp = staging_dir / f"{sport}_{season}_{dataset}_{os.getpid()}_{time.time_ns()}.parquet"
    df.write_parquet(tmp, compression="zstd")
    n_rows = int(pl.scan_parquet(tmp).select(pl.len()).collect().item())
    digest = sha256_file(tmp)
    n_bytes = tmp.stat().st_size

    obj_dir = root / "objects" / "sha256" / digest[:2]
    obj_dir.mkdir(parents=True, exist_ok=True)
    obj_path = obj_dir / f"{digest}.parquet"
    if not obj_path.exists():
        os.replace(tmp, obj_path)
        try:
            os.chmod(obj_path, 0o440)
        except OSError:
            pass
    else:
        tmp.unlink(missing_ok=True)

    rel_norm = f"normalized/{category}/sport={sport.upper()}/season={season}/{dataset}.parquet"
    rel_obj = f"objects/sha256/{digest[:2]}/{digest}.parquet"
    dataset_key = f"{category}/{sport.upper()}/{season}/{dataset}"
    return {
        "dataset_key": dataset_key,
        "sport": sport.upper(),
        "season": season,
        "dataset": dataset,
        "category": category,
        "data_class": data_class,
        "provenance": PROVENANCE_DISCOVERY_LAB,
        "unscrambled_verified": True,
        "pit_status": pit_status,
        "confirmatory_backtest_eligible": bool(confirmatory_backtest_eligible),
        "coverage_status": coverage_status,
        "coverage_detail": coverage_detail or {},
        "duplicates_removed": dups_removed,
        "path": str(root / rel_norm),
        "relative_path": rel_norm,
        "object_path": str(obj_path),
        "relative_object_path": rel_obj,
        "rows": n_rows,
        "cols": len(df.columns),
        "columns": list(df.columns),
        "bytes": n_bytes,
        "sha256": digest,
        "ingested_utc": now_utc_iso(),
    }


def load_active_manifest(root: pathlib.Path = DEFAULT_DISCOVERY_DIR) -> Optional[Dict[str, Any]]:
    for cand in (root / "manifests" / "active_manifest.json", root / "manifest.json"):
        if cand.exists():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    return None


def load_discovery_lab_parquet(
    path: pathlib.Path | str,
    *,
    root: pathlib.Path = DEFAULT_DISCOVERY_DIR,
    allow_unverified_pit: bool = False,
    allow_outcomes: bool = False,
    allow_market_prices: bool = True,
) -> pl.DataFrame:
    """Guarded Discovery Lab loader enforcing PIT eligibility and physical outcome separation."""
    p = pathlib.Path(path).resolve()
    mf = load_active_manifest(root)
    entry: Optional[Dict[str, Any]] = None
    if mf:
        for d in mf.get("datasets") or []:
            dp = pathlib.Path(d.get("path", "")).resolve()
            op = pathlib.Path(d.get("object_path", "")).resolve() if d.get("object_path") else None
            if p == dp or (op is not None and p == op):
                entry = d
                break

    data_class = entry["data_class"] if entry else "UNKNOWN"
    if entry:
        if data_class in ("SETTLEMENT_OUTCOME", "QUARANTINED_POSTSTART"):
            if not allow_outcomes:
                raise DiscoveryLabLeakageError(
                    f"Blocked loading {data_class} ({entry['dataset_key']}) into forecasting/feature pipeline (set allow_outcomes=True for evaluation/settlement only)."
                )
        elif (
            not entry.get("confirmatory_backtest_eligible", False)
            or data_class == "VENDOR_DERIVED_UNVERIFIED_PIT"
        ) and not allow_unverified_pit:
            raise DiscoveryLabLeakageError(
                f"Blocked loading unverifiable-PIT dataset {entry['dataset_key']} (pit_status={entry.get('pit_status')}) in confirmatory backtest mode. Pass allow_unverified_pit=True for exploratory-only analysis."
            )
        if data_class == "MARKET_PRICE_PREGAME" and not allow_market_prices:
            raise DiscoveryLabLeakageError(
                f"Blocked loading market-price dataset {entry['dataset_key']} in fundamental-only mode (allow_market_prices=False)."
            )

    df = pl.read_parquet(p)
    if entry:
        _assert_zero_leakage_dataframe(df, data_class=data_class, dataset=entry["dataset_key"])
    elif not allow_outcomes:
        # Even without manifest lookup, verify no forbidden outcome columns sneak through
        bad = [c for c in df.columns if c.lower() in {x.lower() for x in FORBIDDEN_OUTCOME_COLS}]
        if bad:
            raise DiscoveryLabLeakageError(f"Forbidden outcome columns {bad} found in {p}")
    return df


def _extract_game_dates(games: Sequence[Dict[str, Any]]) -> List[str]:
    dates = set()
    for g in games:
        if not isinstance(g, dict):
            continue
        day = str(g.get("Day") or g.get("DateTime") or "")[:10]
        if len(day) == 10 and day[4] == "-":
            dates.add(day)
    return sorted(dates)


def _prioritize_unique_game_ids(games: Sequence[Dict[str, Any]], *, id_keys: Sequence[str] = ("GameId", "GameID", "ScoreId", "ScoreID")) -> List[int]:
    """Order unique game IDs so postseason/playoff games run first, then regular season chronologically."""
    seen: Dict[int, Tuple[int, str]] = {}
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = None
        for k in id_keys:
            if g.get(k) is not None:
                try:
                    gid = int(g[k])
                    break
                except (TypeError, ValueError):
                    pass
        if gid is None:
            continue
        st = g.get("SeasonType")
        # SeasonType 3 = postseason (priority 0), 1 = regular (priority 1), else 2
        prio = 0 if st == 3 else (1 if st == 1 else 2)
        dt = str(g.get("DateTime") or g.get("Day") or "")
        if gid not in seen or (prio, dt) < seen[gid]:
            seen[gid] = (prio, dt)
    return [gid for gid, _ in sorted(seen.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))]


def _iso_to_sdio_date(iso_date: str) -> str:
    dt = datetime.strptime(iso_date, "%Y-%m-%d")
    return dt.strftime("%Y-%b-%d").upper()


class DiscoveryLabFetcher:
    """Stateful resumable Discovery Lab JSON fetcher with per-sport HTTP 403 quota tracking."""

    def __init__(
        self,
        *,
        env_path: pathlib.Path = DEFAULT_DISCOVERY_ENV_PATH,
        offline_only: bool = False,
        delay_sec: float = 0.06,
    ) -> None:
        self.env_path = env_path
        self.offline_only = offline_only
        self.delay_sec = delay_sec
        self.quota_exhausted: Set[str] = set()
        self.call_stats: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"fetched": 0, "cached": 0, "quota_deferred": 0, "fatal_errors": 0, "not_found": 0}
        )

    def fetch_cached(
        self,
        sport: str,
        url: str,
        cache_path: pathlib.Path,
        *,
        delay_sec: Optional[float] = None,
    ) -> Tuple[Optional[Any], str]:
        sp_u = sport.upper()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists() and cache_path.stat().st_size > 2:
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                assert_not_scrambled_trial_data(data, provenance=PROVENANCE_DISCOVERY_LAB, purpose="training")
                self.call_stats[sp_u]["cached"] += 1
                return data, "cached"
            except (OSError, json.JSONDecodeError):
                pass

        if self.offline_only:
            self.call_stats[sp_u]["quota_deferred"] += 1
            return None, "offline_skipped"

        if sp_u in self.quota_exhausted:
            self.call_stats[sp_u]["quota_deferred"] += 1
            return None, "quota_deferred"

        key = load_discovery_lab_key(sp_u, env_path=self.env_path)
        if not key:
            self.call_stats[sp_u]["fatal_errors"] += 1
            raise RuntimeError(f"Missing Discovery Lab key for {sp_u}")

        d = self.delay_sec if delay_sec is None else delay_sec
        if d > 0:
            time.sleep(d)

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
                self.call_stats[sp_u]["fetched"] += 1
                return data, "fetched"
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                if e.code == 403:
                    self.quota_exhausted.add(sp_u)
                    self.call_stats[sp_u]["quota_deferred"] += 1
                    return None, "http_403_quota"
                if e.code == 404:
                    self.call_stats[sp_u]["not_found"] += 1
                    return None, "http_404"
                if e.code == 401:
                    self.call_stats[sp_u]["fatal_errors"] += 1
                    return None, "http_401_fatal"
                time.sleep(1.0 * (attempt + 1))
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        self.call_stats[sp_u]["fatal_errors"] += 1
        return None, "failed_fatal"


def _promote_release(
    *,
    root: pathlib.Path,
    release_id: str,
    new_entries: List[Dict[str, Any]],
    call_stats: Dict[str, Dict[str, int]],
    line_movement_status: Dict[str, Any],
    allow_shrink: bool = False,
) -> Dict[str, Any]:
    """Validate, preserve unchanged prior datasets, check non-regression, and atomically promote."""
    total_fatal = sum(int(v.get("fatal_errors", 0)) for v in call_stats.values())
    if total_fatal > 0:
        raise DiscoveryLabPromotionError(
            f"Blocked release promotion ({release_id}): {total_fatal} fatal fetch errors detected; preserving last known good active manifest."
        )

    prior = load_active_manifest(root)
    prior_by_key: Dict[str, Dict[str, Any]] = {}
    if prior and isinstance(prior.get("datasets"), list):
        for d in prior["datasets"]:
            k = d.get("dataset_key")
            if k:
                prior_by_key[k] = d

    merged: Dict[str, Dict[str, Any]] = dict(prior_by_key)
    for e in new_entries:
        k = e["dataset_key"]
        if k in prior_by_key and not allow_shrink:
            prev_rows = int(prior_by_key[k].get("rows", 0))
            if int(e["rows"]) < prev_rows:
                raise DiscoveryLabPromotionError(
                    f"Row regression blocked on {k}: new={e['rows']} < prior={prev_rows} (use --allow-shrink to override)."
                )
        merged[k] = e

    # Verify every merged dataset object exists and matches its SHA-256 before atomic swap
    final_entries = [merged[k] for k in sorted(merged.keys())]
    for e in final_entries:
        obj_p = pathlib.Path(e["object_path"])
        if not obj_p.exists():
            raise DiscoveryLabPromotionError(f"Missing immutable object for {e['dataset_key']}: {obj_p}")
        actual_sha = sha256_file(obj_p)
        if actual_sha != e["sha256"]:
            raise DiscoveryLabPromotionError(f"SHA-256 mismatch on {e['dataset_key']}: {actual_sha} != {e['sha256']}")

    # Atomically update normalized/ symlinks
    for e in final_entries:
        _atomic_symlink(pathlib.Path(e["object_path"]), pathlib.Path(e["path"]))

    # Write immutable release manifest & atomically switch active_manifest.json + root manifest.json
    releases_dir = root / "manifests" / "releases"
    releases_dir.mkdir(parents=True, exist_ok=True)
    rel_manifest_path = releases_dir / f"{release_id}.json"

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "release_id": release_id,
        "prior_release_id": prior.get("release_id") if prior else None,
        "provenance": PROVENANCE_DISCOVERY_LAB,
        "license_scope": "Personal non-commercial research use only; NO redistribution or public repo commits.",
        "published_utc": now_utc_iso(),
        "storage_mode": "CONTENT_ADDRESSED_IMMUTABLE_OBJECTS",
        "physical_outcome_separation": True,
        "projection_pit_policy": "EXCLUDED_FROM_CONFIRMATORY_BACKTESTS_UNLESS_VERIFIED_PREGAME_TIMESTAMP",
        "dataset_count": len(final_entries),
        "total_rows": sum(int(x["rows"]) for x in final_entries),
        "total_mb": round(sum(int(x["bytes"]) for x in final_entries) / (1024 * 1024), 2),
        "call_stats": {k: dict(v) for k, v in call_stats.items()},
        "line_movement_status": line_movement_status,
        "datasets": final_entries,
    }
    tmp_mf = rel_manifest_path.with_suffix(".tmp.json")
    tmp_mf.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_mf, rel_manifest_path)
    try:
        os.chmod(rel_manifest_path, 0o440)
    except OSError:
        pass

    active_link = root / "manifests" / "active_manifest.json"
    _atomic_symlink(rel_manifest_path, active_link)
    _atomic_symlink(active_link, root / "manifest.json")
    return manifest


def verify_discovery_release(
    *,
    root: pathlib.Path = DEFAULT_DISCOVERY_DIR,
    release_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Independently verify SHA-256, row counts, symlinks, zero outcome leakage & pregame timing."""
    if release_id:
        mf_path = root / "manifests" / "releases" / f"{release_id}.json"
    else:
        mf_path = root / "manifests" / "active_manifest.json"
    if not mf_path.exists():
        raise FileNotFoundError(f"Manifest not found: {mf_path}")
    mf = json.loads(mf_path.read_text(encoding="utf-8"))

    verified = 0
    errors: List[str] = []
    for d in mf.get("datasets") or []:
        key = d["dataset_key"]
        obj_p = pathlib.Path(d["object_path"])
        norm_p = pathlib.Path(d["path"])
        if not obj_p.exists():
            errors.append(f"{key}: missing object {obj_p}")
            continue
        if release_id is None and not norm_p.exists():
            errors.append(f"{key}: missing normalized symlink {norm_p}")
            continue
        actual_sha = sha256_file(obj_p)
        if actual_sha != d["sha256"]:
            errors.append(f"{key}: sha256 mismatch ({actual_sha} != {d['sha256']})")
            continue
        df = pl.read_parquet(obj_p)
        if df.height != int(d["rows"]):
            errors.append(f"{key}: row mismatch ({df.height} != {d['rows']})")
            continue
        try:
            _assert_zero_leakage_dataframe(df, data_class=d["data_class"], dataset=key)
        except DiscoveryLabLeakageError as exc:
            errors.append(f"{key}: leakage violation: {exc}")
            continue
        verified += 1

    return {
        "ok": len(errors) == 0 and verified == len(mf.get("datasets") or []),
        "release_id": mf.get("release_id"),
        "verified_datasets": verified,
        "expected_datasets": len(mf.get("datasets") or []),
        "total_rows": mf.get("total_rows"),
        "errors": errors,
    }


def rollback_discovery_release(
    *,
    root: pathlib.Path = DEFAULT_DISCOVERY_DIR,
    release_id: str,
) -> Dict[str, Any]:
    """Atomically roll back active_manifest.json and all normalized/ symlinks to a prior release."""
    rel_path = root / "manifests" / "releases" / f"{release_id}.json"
    if not rel_path.exists():
        raise FileNotFoundError(f"Release manifest not found: {rel_path}")
    check = verify_discovery_release(root=root, release_id=release_id)
    if not check["ok"]:
        raise DiscoveryLabPromotionError(f"Cannot roll back to corrupt release {release_id}: {check['errors']}")
    mf = json.loads(rel_path.read_text(encoding="utf-8"))
    for d in mf["datasets"]:
        _atomic_symlink(pathlib.Path(d["object_path"]), pathlib.Path(d["path"]))
    active_link = root / "manifests" / "active_manifest.json"
    _atomic_symlink(rel_path, active_link)
    _atomic_symlink(active_link, root / "manifest.json")
    return {"ok": True, "rolled_back_to": release_id, "datasets": len(mf["datasets"]), "total_rows": mf["total_rows"]}


def run_discovery_lab_ingestion(
    *,
    root: pathlib.Path = DEFAULT_DISCOVERY_DIR,
    env_path: pathlib.Path = DEFAULT_DISCOVERY_ENV_PATH,
    offline_only: bool = False,
    include_line_movement: bool = True,
    max_lm_games_per_sport: Optional[int] = None,
    allow_shrink: bool = False,
) -> Dict[str, Any]:
    """Ingest, physically separate outcomes, validate zero leakage, and promote immutable Discovery Lab release."""
    raw_dir = root / "raw_json"
    raw_dir.mkdir(parents=True, exist_ok=True)
    fetcher = DiscoveryLabFetcher(env_path=env_path, offline_only=offline_only)

    entries: List[Dict[str, Any]] = []
    lm_status: Dict[str, Any] = {}

    def _add(entry: Optional[Dict[str, Any]]) -> None:
        if entry is not None:
            entries.append(entry)

    # ===================== 1. NFL (2025 Completed Season) =====================
    print("=== [NFL 2025] Ingesting Discovery Lab v2 (Separated Outcomes + Projections + Odds + LM) ===", flush=True)
    nfl_scores, _ = fetcher.fetch_cached("NFL", "https://api.sportsdata.io/api/nfl/odds/json/Scores/2025", raw_dir / "nfl/2025/scores.json")
    nfl_outcome_rows: List[Dict[str, Any]] = []
    if isinstance(nfl_scores, list):
        sched, outs = extract_schedule_and_outcomes(nfl_scores, sport="NFL", season=2025)
        nfl_outcome_rows.extend(outs)
        _add(_store_immutable_parquet(sched, root=root, sport="NFL", season=2025, dataset="games_schedule", category="reference", data_class="SCHEDULE_VENUE", dedup_keys=("ScoreID", "GameKey")))

    nfl_stad, _ = fetcher.fetch_cached("NFL", "https://api.sportsdata.io/api/nfl/odds/json/Stadiums", raw_dir / "nfl/2025/stadiums.json")
    if isinstance(nfl_stad, list):
        _add(_store_immutable_parquet(_flatten_rows(nfl_stad), root=root, sport="NFL", season=2025, dataset="stadiums", category="reference", data_class="SCHEDULE_VENUE", dedup_keys=("StadiumID",)))

    nfl_proj_rows: List[Dict[str, Any]] = []
    nfl_pre_odds: List[Dict[str, Any]] = []
    nfl_post_odds: List[Dict[str, Any]] = []
    nfl_od_games: List[Dict[str, Any]] = []
    nfl_weeks = [("2025REG", w) for w in range(1, 19)] + [("2025POST", w) for w in range(1, 5)]
    for season_tag, wk in nfl_weeks:
        pd_data, _ = fetcher.fetch_cached("NFL", f"https://api.sportsdata.io/api/nfl/fantasy/json/PlayerGameProjectionStatsByWeek/{season_tag}/{wk}", raw_dir / f"nfl/2025/projections/{season_tag}_w{wk}.json")
        if isinstance(pd_data, list):
            nfl_proj_rows.extend(_flatten_rows(pd_data, extra={"season_tag": season_tag, "week_query": wk}, strip_cols=FORBIDDEN_PROJECTION_POSTHOC_COLS))

        od_data, _ = fetcher.fetch_cached("NFL", f"https://api.sportsdata.io/api/nfl/odds/json/GameOddsByWeek/{season_tag}/{wk}", raw_dir / f"nfl/2025/odds/{season_tag}_w{wk}.json")
        if isinstance(od_data, list):
            nfl_od_games.extend(od_data)
            pre, post, outs = split_odds_and_outcomes(od_data, sport="NFL", season=2025, season_tag=season_tag)
            nfl_pre_odds.extend(pre)
            nfl_post_odds.extend(post)
            nfl_outcome_rows.extend(outs)

    _add(_store_immutable_parquet(
        nfl_proj_rows, root=root, sport="NFL", season=2025, dataset="player_game_projections",
        category="projections", data_class="VENDOR_DERIVED_UNVERIFIED_PIT",
        dedup_keys=("PlayerGameID", "PlayerID", "ScoreID", "season_tag", "week_query"),
        pit_status="UNVERIFIABLE_HISTORICAL_PIT", confirmatory_backtest_eligible=False,
        coverage_status="COMPLETE", coverage_detail={"weeks_cached": len(nfl_weeks), "reason": "no_publication_timestamp"},
    ))
    _add(_store_immutable_parquet(nfl_pre_odds, root=root, sport="NFL", season=2025, dataset="pregame_odds", category="odds_pregame", data_class="MARKET_PRICE_PREGAME", dedup_keys=("game_id", "game_odd_id", "sportsbook_id", "odd_type", "updated_utc")))
    _add(_store_immutable_parquet(nfl_post_odds, root=root, sport="NFL", season=2025, dataset="poststart_odds", category="outcomes", data_class="QUARANTINED_POSTSTART", dedup_keys=("game_id", "game_odd_id", "updated_utc"), pit_status="POST_START_QUARANTINED", confirmatory_backtest_eligible=False))
    _add(_store_immutable_parquet(nfl_outcome_rows, root=root, sport="NFL", season=2025, dataset="settlement_outcomes", category="outcomes", data_class="SETTLEMENT_OUTCOME", dedup_keys=("game_id",), pit_status="POST_GAME_OUTCOME", confirmatory_backtest_eligible=False))

    if include_line_movement and nfl_od_games:
        nfl_ids = _prioritize_unique_game_ids([g for g in nfl_od_games if g.get("PregameOdds")], id_keys=("ScoreId", "ScoreID"))
        if max_lm_games_per_sport:
            nfl_ids = nfl_ids[:max_lm_games_per_sport]
        nfl_lm_pre: List[Dict[str, Any]] = []
        nfl_lm_post: List[Dict[str, Any]] = []
        cached_lm = 0
        for sid in nfl_ids:
            lm, _ = fetcher.fetch_cached("NFL", f"https://api.sportsdata.io/api/nfl/odds/json/GameOddsLineMovement/{sid}", raw_dir / f"nfl/2025/line_movement/score_{sid}.json")
            if isinstance(lm, list):
                cached_lm += 1
                pre, post, _ = split_odds_and_outcomes(lm, sport="NFL", season=2025)
                nfl_lm_pre.extend(pre)
                nfl_lm_post.extend(post)
        cov_st = "COMPLETE" if cached_lm == len(nfl_ids) else "PARTIAL_QUOTA_RESUMING"
        lm_status["NFL"] = {"supported": True, "unique_games_cached": cached_lm, "unique_games_total": len(nfl_ids), "pregame_ticks": len(nfl_lm_pre), "poststart_ticks_quarantined": len(nfl_lm_post), "status": cov_st}
        _add(_store_immutable_parquet(nfl_lm_pre, root=root, sport="NFL", season=2025, dataset="pregame_odds_line_movement", category="odds_pregame", data_class="MARKET_PRICE_PREGAME", dedup_keys=("game_id", "game_odd_id", "sportsbook_id", "updated_utc"), coverage_status=cov_st, coverage_detail=lm_status["NFL"]))
        _add(_store_immutable_parquet(nfl_lm_post, root=root, sport="NFL", season=2025, dataset="poststart_line_movement", category="outcomes", data_class="QUARANTINED_POSTSTART", dedup_keys=("game_id", "game_odd_id", "updated_utc"), pit_status="POST_START_QUARANTINED", confirmatory_backtest_eligible=False))
    print(f"  NFL done: {dict(fetcher.call_stats['NFL'])}", flush=True)

    # ===================== 2. NBA (2025-26 = API Season 2026) =====================
    print("=== [NBA 2026 (2025-26)] Ingesting Discovery Lab v2 (Expected Min + Odds + LM) ===", flush=True)
    nba_games, _ = fetcher.fetch_cached("NBA", "https://api.sportsdata.io/api/nba/odds/json/Games/2026", raw_dir / "nba/2026/games.json")
    nba_outcome_rows: List[Dict[str, Any]] = []
    if isinstance(nba_games, list):
        sched, outs = extract_schedule_and_outcomes(nba_games, sport="NBA", season=2026)
        nba_outcome_rows.extend(outs)
        _add(_store_immutable_parquet(sched, root=root, sport="NBA", season=2026, dataset="games_schedule", category="reference", data_class="SCHEDULE_VENUE", dedup_keys=("GameID",)))

    nba_dates = _extract_game_dates(nba_games or [])
    nba_proj_rows: List[Dict[str, Any]] = []
    nba_pre_odds: List[Dict[str, Any]] = []
    nba_post_odds: List[Dict[str, Any]] = []
    nba_proj_dates_ok = 0
    nba_odds_dates_ok = 0
    for d_iso in nba_dates:
        sd = _iso_to_sdio_date(d_iso)
        pr, _ = fetcher.fetch_cached("NBA", f"https://api.sportsdata.io/api/nba/fantasy/json/PlayerGameProjectionStatsByDate/{sd}", raw_dir / f"nba/2026/projections/{d_iso}.json")
        if isinstance(pr, list):
            nba_proj_dates_ok += 1
            nba_proj_rows.extend(_flatten_rows(pr, extra={"query_date": d_iso}, strip_cols=FORBIDDEN_PROJECTION_POSTHOC_COLS))
        od, _ = fetcher.fetch_cached("NBA", f"https://api.sportsdata.io/api/nba/odds/json/GameOddsByDate/{sd}", raw_dir / f"nba/2026/odds/{d_iso}.json")
        if isinstance(od, list):
            nba_odds_dates_ok += 1
            pre, post, outs = split_odds_and_outcomes(od, sport="NBA", season=2026)
            nba_pre_odds.extend(pre)
            nba_post_odds.extend(post)
            nba_outcome_rows.extend(outs)

    nba_proj_st = "COMPLETE" if nba_proj_dates_ok == len(nba_dates) else "PARTIAL_QUOTA_RESUMING"
    nba_odds_st = "COMPLETE" if nba_odds_dates_ok == len(nba_dates) else "PARTIAL_QUOTA_RESUMING"
    _add(_store_immutable_parquet(
        nba_proj_rows, root=root, sport="NBA", season=2026, dataset="player_game_projections",
        category="projections", data_class="VENDOR_DERIVED_UNVERIFIED_PIT",
        dedup_keys=("StatID", "PlayerID", "GameID", "query_date"),
        pit_status="UNVERIFIABLE_HISTORICAL_PIT", confirmatory_backtest_eligible=False,
        coverage_status=nba_proj_st, coverage_detail={"dates_cached": nba_proj_dates_ok, "dates_total": len(nba_dates), "reason": "no_publication_timestamp_and_started_99.97pct_posthoc_stripped"},
    ))
    _add(_store_immutable_parquet(nba_pre_odds, root=root, sport="NBA", season=2026, dataset="pregame_odds", category="odds_pregame", data_class="MARKET_PRICE_PREGAME", dedup_keys=("game_id", "game_odd_id", "sportsbook_id", "odd_type", "updated_utc"), coverage_status=nba_odds_st, coverage_detail={"dates_cached": nba_odds_dates_ok, "dates_total": len(nba_dates)}))
    _add(_store_immutable_parquet(nba_post_odds, root=root, sport="NBA", season=2026, dataset="poststart_odds", category="outcomes", data_class="QUARANTINED_POSTSTART", dedup_keys=("game_id", "game_odd_id", "updated_utc"), pit_status="POST_START_QUARANTINED", confirmatory_backtest_eligible=False))
    _add(_store_immutable_parquet(nba_outcome_rows, root=root, sport="NBA", season=2026, dataset="settlement_outcomes", category="outcomes", data_class="SETTLEMENT_OUTCOME", dedup_keys=("game_id",), pit_status="POST_GAME_OUTCOME", confirmatory_backtest_eligible=False))

    if include_line_movement and isinstance(nba_games, list):
        nba_gids = _prioritize_unique_game_ids(nba_games)
        if max_lm_games_per_sport:
            nba_gids = nba_gids[:max_lm_games_per_sport]
        nba_lm_pre: List[Dict[str, Any]] = []
        nba_lm_post: List[Dict[str, Any]] = []
        cached_lm = 0
        for gid in nba_gids:
            lm, _ = fetcher.fetch_cached("NBA", f"https://api.sportsdata.io/api/nba/odds/json/GameOddsLineMovement/{gid}", raw_dir / f"nba/2026/line_movement/game_{gid}.json")
            if isinstance(lm, list):
                cached_lm += 1
                pre, post, _ = split_odds_and_outcomes(lm, sport="NBA", season=2026)
                nba_lm_pre.extend(pre)
                nba_lm_post.extend(post)
        cov_st = "COMPLETE" if cached_lm == len(nba_gids) else ("PARTIAL_QUOTA_RESUMING" if cached_lm > 0 else "QUEUED_AFTER_CORE_DATES")
        lm_status["NBA"] = {"supported": True, "unique_games_cached": cached_lm, "unique_games_total": len(nba_gids), "pregame_ticks": len(nba_lm_pre), "poststart_ticks_quarantined": len(nba_lm_post), "status": cov_st}
        _add(_store_immutable_parquet(nba_lm_pre, root=root, sport="NBA", season=2026, dataset="pregame_odds_line_movement", category="odds_pregame", data_class="MARKET_PRICE_PREGAME", dedup_keys=("game_id", "game_odd_id", "sportsbook_id", "updated_utc"), coverage_status=cov_st, coverage_detail=lm_status["NBA"]))
        _add(_store_immutable_parquet(nba_lm_post, root=root, sport="NBA", season=2026, dataset="poststart_line_movement", category="outcomes", data_class="QUARANTINED_POSTSTART", dedup_keys=("game_id", "game_odd_id", "updated_utc"), pit_status="POST_START_QUARANTINED", confirmatory_backtest_eligible=False))
    print(f"  NBA done ({len(nba_dates)} dates): {dict(fetcher.call_stats['NBA'])}", flush=True)

    # ===================== 3. NHL (2025-26 = API Season 2026) =====================
    print("=== [NHL 2026 (2025-26)] Ingesting Discovery Lab v2 (Goalies/Skaters + Odds + LM) ===", flush=True)
    nhl_games, _ = fetcher.fetch_cached("NHL", "https://api.sportsdata.io/api/nhl/odds/json/Games/2026", raw_dir / "nhl/2026/games.json")
    nhl_outcome_rows: List[Dict[str, Any]] = []
    if isinstance(nhl_games, list):
        sched, outs = extract_schedule_and_outcomes(nhl_games, sport="NHL", season=2026)
        nhl_outcome_rows.extend(outs)
        _add(_store_immutable_parquet(sched, root=root, sport="NHL", season=2026, dataset="games_schedule", category="reference", data_class="SCHEDULE_VENUE", dedup_keys=("GameID",)))

    nhl_dates = _extract_game_dates(nhl_games or [])
    nhl_proj_rows: List[Dict[str, Any]] = []
    nhl_pre_odds: List[Dict[str, Any]] = []
    nhl_post_odds: List[Dict[str, Any]] = []
    nhl_proj_dates_ok = 0
    nhl_odds_dates_ok = 0
    for d_iso in nhl_dates:
        sd = _iso_to_sdio_date(d_iso)
        pr, _ = fetcher.fetch_cached("NHL", f"https://api.sportsdata.io/api/nhl/fantasy/json/PlayerGameProjectionStatsByDate/{sd}", raw_dir / f"nhl/2026/projections/{d_iso}.json")
        if isinstance(pr, list):
            nhl_proj_dates_ok += 1
            nhl_proj_rows.extend(_flatten_rows(pr, extra={"query_date": d_iso}, strip_cols=FORBIDDEN_PROJECTION_POSTHOC_COLS))
        od, _ = fetcher.fetch_cached("NHL", f"https://api.sportsdata.io/api/nhl/odds/json/GameOddsByDate/{sd}", raw_dir / f"nhl/2026/odds/{d_iso}.json")
        if isinstance(od, list):
            nhl_odds_dates_ok += 1
            pre, post, outs = split_odds_and_outcomes(od, sport="NHL", season=2026)
            nhl_pre_odds.extend(pre)
            nhl_post_odds.extend(post)
            nhl_outcome_rows.extend(outs)

    nhl_proj_st = "COMPLETE" if nhl_proj_dates_ok == len(nhl_dates) else "PARTIAL_QUOTA_RESUMING"
    nhl_odds_st = "COMPLETE" if nhl_odds_dates_ok == len(nhl_dates) else "PARTIAL_QUOTA_RESUMING"
    _add(_store_immutable_parquet(
        nhl_proj_rows, root=root, sport="NHL", season=2026, dataset="player_game_projections",
        category="projections", data_class="VENDOR_DERIVED_UNVERIFIED_PIT",
        dedup_keys=("StatID", "PlayerID", "GameID", "query_date"),
        pit_status="UNVERIFIABLE_HISTORICAL_PIT", confirmatory_backtest_eligible=False,
        coverage_status=nhl_proj_st, coverage_detail={"dates_cached": nhl_proj_dates_ok, "dates_total": len(nhl_dates), "reason": "no_publication_timestamp_95pct_pregame_goalie_match"},
    ))
    _add(_store_immutable_parquet(nhl_pre_odds, root=root, sport="NHL", season=2026, dataset="pregame_odds", category="odds_pregame", data_class="MARKET_PRICE_PREGAME", dedup_keys=("game_id", "game_odd_id", "sportsbook_id", "odd_type", "updated_utc"), coverage_status=nhl_odds_st, coverage_detail={"dates_cached": nhl_odds_dates_ok, "dates_total": len(nhl_dates)}))
    _add(_store_immutable_parquet(nhl_post_odds, root=root, sport="NHL", season=2026, dataset="poststart_odds", category="outcomes", data_class="QUARANTINED_POSTSTART", dedup_keys=("game_id", "game_odd_id", "updated_utc"), pit_status="POST_START_QUARANTINED", confirmatory_backtest_eligible=False))
    _add(_store_immutable_parquet(nhl_outcome_rows, root=root, sport="NHL", season=2026, dataset="settlement_outcomes", category="outcomes", data_class="SETTLEMENT_OUTCOME", dedup_keys=("game_id",), pit_status="POST_GAME_OUTCOME", confirmatory_backtest_eligible=False))

    if include_line_movement and isinstance(nhl_games, list):
        nhl_gids = _prioritize_unique_game_ids(nhl_games)
        if max_lm_games_per_sport:
            nhl_gids = nhl_gids[:max_lm_games_per_sport]
        nhl_lm_pre: List[Dict[str, Any]] = []
        nhl_lm_post: List[Dict[str, Any]] = []
        cached_lm = 0
        for gid in nhl_gids:
            lm, _ = fetcher.fetch_cached("NHL", f"https://api.sportsdata.io/api/nhl/odds/json/GameOddsLineMovement/{gid}", raw_dir / f"nhl/2026/line_movement/game_{gid}.json")
            if isinstance(lm, list):
                cached_lm += 1
                pre, post, _ = split_odds_and_outcomes(lm, sport="NHL", season=2026)
                nhl_lm_pre.extend(pre)
                nhl_lm_post.extend(post)
        cov_st = "COMPLETE" if cached_lm == len(nhl_gids) else ("PARTIAL_QUOTA_RESUMING" if cached_lm > 0 else "QUEUED_AFTER_CORE_DATES")
        lm_status["NHL"] = {"supported": True, "unique_games_cached": cached_lm, "unique_games_total": len(nhl_gids), "pregame_ticks": len(nhl_lm_pre), "poststart_ticks_quarantined": len(nhl_lm_post), "status": cov_st}
        _add(_store_immutable_parquet(nhl_lm_pre, root=root, sport="NHL", season=2026, dataset="pregame_odds_line_movement", category="odds_pregame", data_class="MARKET_PRICE_PREGAME", dedup_keys=("game_id", "game_odd_id", "sportsbook_id", "updated_utc"), coverage_status=cov_st, coverage_detail=lm_status["NHL"]))
        _add(_store_immutable_parquet(nhl_lm_post, root=root, sport="NHL", season=2026, dataset="poststart_line_movement", category="outcomes", data_class="QUARANTINED_POSTSTART", dedup_keys=("game_id", "game_odd_id", "updated_utc"), pit_status="POST_START_QUARANTINED", confirmatory_backtest_eligible=False))
    print(f"  NHL done ({len(nhl_dates)} dates): {dict(fetcher.call_stats['NHL'])}", flush=True)

    # ===================== 4. CBB (2025-26 = API Season 2026) =====================
    print("=== [CBB 2026 (2025-26)] Ingesting Discovery Lab v2 (Consensus Odds + Reference + LM) ===", flush=True)
    cbb_games, _ = fetcher.fetch_cached("CBB", "https://api.sportsdata.io/api/cbb/odds/json/Games/2026", raw_dir / "cbb/2026/games.json")
    cbb_outcome_rows: List[Dict[str, Any]] = []
    if isinstance(cbb_games, list):
        sched, outs = extract_schedule_and_outcomes(cbb_games, sport="NCAAB", season=2026)
        cbb_outcome_rows.extend(outs)
        _add(_store_immutable_parquet(sched, root=root, sport="NCAAB", season=2026, dataset="games_schedule", category="reference", data_class="SCHEDULE_VENUE", dedup_keys=("GameID",)))

    for ds_name, ep, cat, dcls, dk in [
        ("stadiums", "odds/json/Stadiums", "reference", "SCHEDULE_VENUE", ("StadiumID",)),
        ("team_season_stats", "odds/json/TeamSeasonStats/2026", "reference", "RAW_BOX_STATS", ("StatID", "TeamID")),
        ("player_season_stats", "fantasy/json/PlayerSeasonStats/2026", "reference", "RAW_BOX_STATS", ("StatID", "PlayerID")),
    ]:
        rows_b, _ = fetcher.fetch_cached("CBB", f"https://api.sportsdata.io/api/cbb/{ep}", raw_dir / f"cbb/2026/{ds_name}.json")
        if isinstance(rows_b, list):
            _add(_store_immutable_parquet(_flatten_rows(rows_b), root=root, sport="NCAAB", season=2026, dataset=ds_name, category=cat, data_class=dcls, dedup_keys=dk, pit_status="SEASON_AGGREGATE_END_OF_SEASON" if dcls == "RAW_BOX_STATS" else "VERIFIED_PREGAME", confirmatory_backtest_eligible=(dcls != "RAW_BOX_STATS")))

    cbb_dates = _extract_game_dates(cbb_games or [])
    cbb_pre_odds: List[Dict[str, Any]] = []
    cbb_post_odds: List[Dict[str, Any]] = []
    cbb_od_games: List[Dict[str, Any]] = []
    cbb_odds_dates_ok = 0
    for d_iso in cbb_dates:
        sd = _iso_to_sdio_date(d_iso)
        od, _ = fetcher.fetch_cached("CBB", f"https://api.sportsdata.io/api/cbb/odds/json/GameOddsByDate/{sd}", raw_dir / f"cbb/2026/odds/{d_iso}.json")
        if isinstance(od, list):
            cbb_odds_dates_ok += 1
            cbb_od_games.extend(od)
            pre, post, outs = split_odds_and_outcomes(od, sport="NCAAB", season=2026)
            cbb_pre_odds.extend(pre)
            cbb_post_odds.extend(post)
            cbb_outcome_rows.extend(outs)

    _add(_store_immutable_parquet(cbb_pre_odds, root=root, sport="NCAAB", season=2026, dataset="pregame_odds", category="odds_pregame", data_class="MARKET_PRICE_PREGAME", dedup_keys=("game_id", "game_odd_id", "sportsbook_id", "odd_type", "updated_utc"), coverage_status="COMPLETE" if cbb_odds_dates_ok == len(cbb_dates) else "PARTIAL_QUOTA_RESUMING"))
    _add(_store_immutable_parquet(cbb_post_odds, root=root, sport="NCAAB", season=2026, dataset="poststart_odds", category="outcomes", data_class="QUARANTINED_POSTSTART", dedup_keys=("game_id", "game_odd_id", "updated_utc"), pit_status="POST_START_QUARANTINED", confirmatory_backtest_eligible=False))
    _add(_store_immutable_parquet(cbb_outcome_rows, root=root, sport="NCAAB", season=2026, dataset="settlement_outcomes", category="outcomes", data_class="SETTLEMENT_OUTCOME", dedup_keys=("game_id",), pit_status="POST_GAME_OUTCOME", confirmatory_backtest_eligible=False))

    if include_line_movement and cbb_od_games:
        cbb_gids = _prioritize_unique_game_ids([g for g in cbb_od_games if g.get("PregameOdds")])
        if max_lm_games_per_sport:
            cbb_gids = cbb_gids[:max_lm_games_per_sport]
        cbb_lm_pre: List[Dict[str, Any]] = []
        cbb_lm_post: List[Dict[str, Any]] = []
        cached_lm = 0
        for gid in cbb_gids:
            lm, _ = fetcher.fetch_cached("CBB", f"https://api.sportsdata.io/api/cbb/odds/json/GameOddsLineMovement/{gid}", raw_dir / f"cbb/2026/line_movement/game_{gid}.json")
            if isinstance(lm, list):
                cached_lm += 1
                pre, post, _ = split_odds_and_outcomes(lm, sport="NCAAB", season=2026)
                cbb_lm_pre.extend(pre)
                cbb_lm_post.extend(post)
        cov_st = "COMPLETE" if cached_lm == len(cbb_gids) else ("PARTIAL_QUOTA_RESUMING" if cached_lm > 0 else "QUEUED_AFTER_CORE_DATES")
        lm_status["NCAAB"] = {"supported": True, "unique_games_cached": cached_lm, "unique_games_total": len(cbb_gids), "pregame_ticks": len(cbb_lm_pre), "poststart_ticks_quarantined": len(cbb_lm_post), "status": cov_st}
        _add(_store_immutable_parquet(cbb_lm_pre, root=root, sport="NCAAB", season=2026, dataset="pregame_odds_line_movement", category="odds_pregame", data_class="MARKET_PRICE_PREGAME", dedup_keys=("game_id", "game_odd_id", "sportsbook_id", "updated_utc"), coverage_status=cov_st, coverage_detail=lm_status["NCAAB"]))
        _add(_store_immutable_parquet(cbb_lm_post, root=root, sport="NCAAB", season=2026, dataset="poststart_line_movement", category="outcomes", data_class="QUARANTINED_POSTSTART", dedup_keys=("game_id", "game_odd_id", "updated_utc"), pit_status="POST_START_QUARANTINED", confirmatory_backtest_eligible=False))
    print(f"  CBB done ({len(cbb_dates)} dates): {dict(fetcher.call_stats['CBB'])}", flush=True)

    # ===================== 5. CFB (2025 Completed Season) =====================
    print("=== [CFB 2025] Ingesting Discovery Lab v2 (Consensus Odds + Reference; LM single-tick verified) ===", flush=True)
    cfb_games, _ = fetcher.fetch_cached("CFB", "https://api.sportsdata.io/api/cfb/odds/json/Games/2025", raw_dir / "cfb/2025/games.json")
    cfb_outcome_rows: List[Dict[str, Any]] = []
    if isinstance(cfb_games, list):
        sched, outs = extract_schedule_and_outcomes(cfb_games, sport="NCAAF", season=2025)
        cfb_outcome_rows.extend(outs)
        _add(_store_immutable_parquet(sched, root=root, sport="NCAAF", season=2025, dataset="games_schedule", category="reference", data_class="SCHEDULE_VENUE", dedup_keys=("GameID",)))

    for ds_name, ep, cat, dcls, dk in [
        ("stadiums", "odds/json/Stadiums", "reference", "SCHEDULE_VENUE", ("StadiumID",)),
        ("team_season_stats", "odds/json/TeamSeasonStats/2025", "reference", "RAW_BOX_STATS", ("StatID", "TeamID")),
        ("player_season_stats", "fantasy/json/PlayerSeasonStats/2025", "reference", "RAW_BOX_STATS", ("StatID", "PlayerID")),
    ]:
        rows_b, _ = fetcher.fetch_cached("CFB", f"https://api.sportsdata.io/api/cfb/{ep}", raw_dir / f"cfb/2025/{ds_name}.json")
        if isinstance(rows_b, list):
            _add(_store_immutable_parquet(_flatten_rows(rows_b), root=root, sport="NCAAF", season=2025, dataset=ds_name, category=cat, data_class=dcls, dedup_keys=dk, pit_status="SEASON_AGGREGATE_END_OF_SEASON" if dcls == "RAW_BOX_STATS" else "VERIFIED_PREGAME", confirmatory_backtest_eligible=(dcls != "RAW_BOX_STATS")))

    cfb_pre_odds: List[Dict[str, Any]] = []
    cfb_post_odds: List[Dict[str, Any]] = []
    for season_tag, wk in [("2025REG", w) for w in range(1, 17)] + [("2025POST", 1)]:
        od, _ = fetcher.fetch_cached("CFB", f"https://api.sportsdata.io/api/cfb/odds/json/GameOddsByWeek/{season_tag}/{wk}", raw_dir / f"cfb/2025/odds/{season_tag}_w{wk}.json")
        if isinstance(od, list):
            pre, post, outs = split_odds_and_outcomes(od, sport="NCAAF", season=2025, season_tag=season_tag)
            cfb_pre_odds.extend(pre)
            cfb_post_odds.extend(post)
            cfb_outcome_rows.extend(outs)

    _add(_store_immutable_parquet(cfb_pre_odds, root=root, sport="NCAAF", season=2025, dataset="pregame_odds", category="odds_pregame", data_class="MARKET_PRICE_PREGAME", dedup_keys=("game_id", "game_odd_id", "sportsbook_id", "odd_type", "updated_utc")))
    _add(_store_immutable_parquet(cfb_post_odds, root=root, sport="NCAAF", season=2025, dataset="poststart_odds", category="outcomes", data_class="QUARANTINED_POSTSTART", dedup_keys=("game_id", "game_odd_id", "updated_utc"), pit_status="POST_START_QUARANTINED", confirmatory_backtest_eligible=False))
    _add(_store_immutable_parquet(cfb_outcome_rows, root=root, sport="NCAAF", season=2025, dataset="settlement_outcomes", category="outcomes", data_class="SETTLEMENT_OUTCOME", dedup_keys=("game_id",), pit_status="POST_GAME_OUTCOME", confirmatory_backtest_eligible=False))

    lm_status["NCAAF"] = {
        "supported": False,
        "reason": "single_closing_tick_only_verified_11_of_11_games (Wk1/Wk5/Wk10/Bowls return 1 closing tick identical to GameOddsByWeek)",
        "status": "UNSUPPORTED_SINGLE_TICK_ONLY",
    }
    print(f"  CFB done: {dict(fetcher.call_stats['CFB'])}", flush=True)

    release_id = make_release_id()
    manifest = _promote_release(
        root=root,
        release_id=release_id,
        new_entries=entries,
        call_stats=fetcher.call_stats,
        line_movement_status=lm_status,
        allow_shrink=allow_shrink,
    )
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SportsDataIO Discovery Lab v2 ingestion, verification & rollback")
    sub = parser.add_subparsers(dest="cmd")

    p_ing = sub.add_parser("ingest", help="Run resumable ingestion and promote immutable release")
    p_ing.add_argument("--root", type=pathlib.Path, default=DEFAULT_DISCOVERY_DIR)
    p_ing.add_argument("--env-path", type=pathlib.Path, default=DEFAULT_DISCOVERY_ENV_PATH)
    p_ing.add_argument("--offline-only", action="store_true")
    p_ing.add_argument("--no-line-movement", action="store_true")
    p_ing.add_argument("--max-lm-games", type=int, default=None)
    p_ing.add_argument("--allow-shrink", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify active or historical release hashes, rows, and zero leakage")
    p_ver.add_argument("--root", type=pathlib.Path, default=DEFAULT_DISCOVERY_DIR)
    p_ver.add_argument("--release-id", type=str, default=None)

    p_rb = sub.add_parser("rollback", help="Atomically roll back active release to a prior immutable release")
    p_rb.add_argument("--root", type=pathlib.Path, default=DEFAULT_DISCOVERY_DIR)
    p_rb.add_argument("--release-id", type=str, required=True)

    args = parser.parse_args(argv)
    cmd = args.cmd or "ingest"

    if cmd == "verify":
        res = verify_discovery_release(root=args.root, release_id=args.release_id)
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["ok"] else 1

    if cmd == "rollback":
        res = rollback_discovery_release(root=args.root, release_id=args.release_id)
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["ok"] else 1

    mf = run_discovery_lab_ingestion(
        root=getattr(args, "root", DEFAULT_DISCOVERY_DIR),
        env_path=getattr(args, "env_path", DEFAULT_DISCOVERY_ENV_PATH),
        offline_only=getattr(args, "offline_only", False),
        include_line_movement=not getattr(args, "no_line_movement", False),
        max_lm_games_per_sport=getattr(args, "max_lm_games", None),
        allow_shrink=getattr(args, "allow_shrink", False),
    )
    print("\n=== DISCOVERY LAB V2 IMMUTABLE RELEASE PROMOTED ===", flush=True)
    print(
        json.dumps(
            {
                "release_id": mf["release_id"],
                "published_utc": mf["published_utc"],
                "dataset_count": mf["dataset_count"],
                "total_rows": mf["total_rows"],
                "total_mb": mf["total_mb"],
                "call_stats": mf["call_stats"],
                "line_movement_status": mf["line_movement_status"],
                "datasets": [
                    {
                        k: d[k]
                        for k in (
                            "dataset_key",
                            "data_class",
                            "pit_status",
                            "confirmatory_backtest_eligible",
                            "coverage_status",
                            "rows",
                            "duplicates_removed",
                            "sha256",
                        )
                    }
                    for d in mf["datasets"]
                ],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
