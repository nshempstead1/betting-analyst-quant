"""Official KenPom Paid API Client, Strict Point-in-Time Archive Store & Provenance Guards.

Supports:
  1. Official KenPom Paid REST API (`https://kenpom.com/api.php` with `Authorization: Bearer $KENPOM_API_KEY`):
       - `ratings` (`y=YYYY`): live current-season ratings (NEVER permitted in historical backtests).
       - `archive` (`d=YYYY-MM-DD` or `preseason=true&y=YYYY`): point-in-time historical ratings with
         mandatory stripping & validation against all 13 retrospective / end-of-season leakage fields:
           AdjEMFinal, RankAdjEMFinal, AdjOEFinal, RankAdjOEFinal,
           AdjDEFinal, RankAdjDEFinal, AdjTempoFinal, RankAdjTempoFinal,
           RankChg, AdjEMChg, AdjTChg, Seed, Event.
       - `teams` (`y=YYYY`), `conferences` (`y=YYYY`): canonical TeamID / ConfID / Arena metadata.
       - `four-factors`, `pointdist`, `height`, `misc-stats` (`y=YYYY`), `fanmatch` (`d=YYYY-MM-DD`):
         advanced current-season / daily slate endpoints (archived prospectively only; never applied
         retrospectively to historical games).
  2. `PointInTimeKenPomStore`:
       - Conservative prior-day lookup (`archive_date <= game_date - 1 day`) by default until exact
         UTC publication timing is verified.
       - Strict rejection of any current-season `ratings` records or forbidden retrospective columns.
       - Separate preseason prior lookup (`preseason=true&y=<season>`) for early-season Bayesian priors.
  3. Explicit Provenance Separation:
       - `OFFICIAL_KENPOM_API` (paid official KenPom REST API)
       - `MANUAL_KENPOM_CSV` (user-exported KenPom web CSV)
       - `INTERNAL_KENPOM_EQUIVALENT` (internal Ridge/box-score ratings in `ncaab_data.py`)
       - `CBBD_ADJ_FALLBACK` (free CollegeBasketballData adjusted ratings fallback)
       - `ESPN_BPI_FALLBACK` (free ESPN BPI fallback)

SECURITY & LICENSING:
  - Reads API keys strictly from environment variables (`KENPOM_API_KEY`, `CBBD_API_KEY`).
  - NEVER logs, prints, commits, or persists API keys or Authorization headers.
  - Personal, non-commercial research storage only (`/opt/quant-lab-v2/data/kenpom_official/`).
  - NEVER redistribute or expose KenPom data in public repositories or external web apps.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR

DEFAULT_KENPOM_API_BASE = "https://kenpom.com/api.php"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIVE_KENPOM_CSV = REPO_ROOT / "data" / "kenpom_ratings.csv"
DEFAULT_KENPOM_SNAPSHOTS_DIR = REPO_ROOT / "data" / "kenpom_snapshots"
DEFAULT_PRIVATE_RESEARCH_KENPOM_DIR = Path("/opt/quant-lab-v2/data/kenpom_official")

# Provenance labels clearly distinguishing official KenPom from fallbacks / internal equivalents
PROVENANCE_OFFICIAL_KENPOM_API = "OFFICIAL_KENPOM_API"
PROVENANCE_MANUAL_KENPOM_CSV = "MANUAL_KENPOM_CSV"
PROVENANCE_INTERNAL_EQUIVALENT = "INTERNAL_KENPOM_EQUIVALENT"
PROVENANCE_CBBD_FALLBACK = "CBBD_ADJ_FALLBACK"
PROVENANCE_ESPN_BPI_FALLBACK = "ESPN_BPI_FALLBACK"

# Mandatory blocklist of retrospective / end-of-season leakage fields returned by KenPom `archive`
# Includes all 11 final/change columns PLUS `Seed` and `Event` (end-of-season tournament results).
FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS: frozenset[str] = frozenset(
    {
        "AdjEMFinal",
        "RankAdjEMFinal",
        "AdjOEFinal",
        "RankAdjOEFinal",
        "AdjDEFinal",
        "RankAdjDEFinal",
        "AdjTempoFinal",
        "RankAdjTempoFinal",
        "RankChg",
        "AdjEMChg",
        "AdjTChg",
        "Seed",
        "Event",
    }
)

# Strictly point-in-time safe fields from KenPom `archive` endpoint
SAFE_ARCHIVE_FIELDS: tuple[str, ...] = (
    "ArchiveDate",
    "Season",
    "Preseason",
    "TeamName",
    "ConfShort",
    "AdjEM",
    "RankAdjEM",
    "AdjOE",
    "RankAdjOE",
    "AdjDE",
    "RankAdjDE",
    "AdjTempo",
    "RankAdjTempo",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_iso(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def current_ncaab_season(now: datetime | None = None) -> int:
    """Return KenPom/NCAA ending season year (e.g. Dec 2026 -> 2027; Mar 2027 -> 2027)."""
    dt = now or _utc_now()
    return dt.year + 1 if dt.month >= 10 else dt.year


def _request_kenpom_endpoint(
    *,
    api_key: str,
    endpoint: str,
    params: dict[str, Any],
    base_url: str = DEFAULT_KENPOM_API_BASE,
    timeout: int = 20,
    max_retries: int = 3,
) -> Any:
    key = api_key.strip()
    if not key:
        raise ValueError("KENPOM_API_KEY is empty")
    q = {"endpoint": endpoint, **{k: v for k, v in params.items() if v is not None}}
    url = f"{base_url}?{urllib.parse.urlencode(q)}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": "BettingAnalystQuant-KenPomResearch/2.0",
        },
    )
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < max_retries:
                retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait_s = max(5.0, min(120.0, float(retry_hdr))) if retry_hdr else float(20 * (attempt + 1))
                except ValueError:
                    wait_s = float(20 * (attempt + 1))
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"KenPom API HTTP {exc.code} on endpoint={endpoint}") from None
        except Exception as exc:
            raise RuntimeError(f"KenPom API request failed on endpoint={endpoint}: {type(exc).__name__}") from None
    raise RuntimeError(f"KenPom API retries exhausted on endpoint={endpoint}")


def sanitize_archive_rows(payload: Any) -> list[dict[str, Any]]:
    """Strip ALL 13 retrospective / end-of-season leakage fields from KenPom `archive` responses.

    Keeps ONLY strictly point-in-time archive fields (`SAFE_ARCHIVE_FIELDS`) and explicitly tags
    each row with `SourceEndpoint='archive'` and `Provenance='OFFICIAL_KENPOM_API'`.
    """
    items = payload if isinstance(payload, list) else (payload.get("data") if isinstance(payload, dict) else [])
    if not isinstance(items, list):
        return []
    clean: list[dict[str, Any]] = []
    for row in items:
        if not isinstance(row, Mapping):
            continue
        team = str(row.get("TeamName") or row.get("Team") or "").strip()
        if not team:
            continue
        rec: dict[str, Any] = {}
        for k in SAFE_ARCHIVE_FIELDS:
            if k in row:
                rec[k] = row[k]
        rec["TeamName"] = team
        # Normalize boolean-like Preseason string ("true"/"false")
        pre_raw = str(row.get("Preseason", "false")).strip().lower()
        rec["Preseason"] = pre_raw in {"true", "1", "yes"}
        rec["SourceEndpoint"] = "archive"
        rec["Provenance"] = PROVENANCE_OFFICIAL_KENPOM_API
        clean.append(rec)
    return clean


def assert_no_kenpom_leakage(
    rows_or_columns: Sequence[Mapping[str, Any]] | Sequence[str],
    *,
    game_date: str | None = None,
    allow_same_day: bool = False,
) -> None:
    """Fail closed if any forbidden retrospective field, current-season `ratings` row, or future date appears."""
    if not rows_or_columns:
        return
    first = rows_or_columns[0]
    if isinstance(first, str):
        col_set = {str(c) for c in rows_or_columns}
        bad = sorted(col_set.intersection(FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS))
        if bad:
            raise ValueError(f"LEAKAGE BLOCKED: forbidden retrospective KenPom fields present: {bad}")
        return

    for idx, row in enumerate(rows_or_columns):
        if not isinstance(row, Mapping):
            continue
        bad = sorted(set(row.keys()).intersection(FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS))
        if bad:
            raise ValueError(f"LEAKAGE BLOCKED at row {idx}: forbidden retrospective KenPom fields: {bad}")
        src_ep = str(row.get("SourceEndpoint") or "").strip().lower()
        if src_ep == "ratings" or ("DataThrough" in row and "ArchiveDate" not in row):
            raise ValueError(
                f"LEAKAGE BLOCKED at row {idx}: live current-season `ratings` endpoint cannot enter historical forecasts"
            )
        if game_date is not None:
            arch_d = str(row.get("ArchiveDate") or "").strip()[:10]
            if not arch_d:
                raise ValueError(f"LEAKAGE BLOCKED at row {idx}: missing ArchiveDate for historical lookup")
            gd = str(game_date).strip()[:10]
            if allow_same_day:
                if arch_d > gd:
                    raise ValueError(f"LEAKAGE BLOCKED: ArchiveDate {arch_d} > game_date {gd}")
            else:
                if arch_d >= gd:
                    raise ValueError(
                        f"LEAKAGE BLOCKED (conservative prior-day rule): ArchiveDate {arch_d} >= game_date {gd}"
                    )


def normalize_kenpom_ratings_rows(
    payload: Any,
    *,
    is_archive: bool = False,
) -> list[dict[str, Any]]:
    """Normalize KenPom API `ratings` / `archive` JSON rows into `ncaab_data.load_optional_kenpom_csv` schema.

    Note schema difference verified against live API (`2026-12-22`):
      - `ratings` returns `Luck`, `SOS`, `Pythag`, `OE`, `DE`, `Tempo`, `APL_Off`, `APL_Def`.
      - `archive` returns ONLY `AdjEM`, `AdjOE`, `AdjDE`, `AdjTempo` + ranks (+ forbidden retrospective fields,
        which are stripped here when `is_archive=True`).
    """
    items = (
        sanitize_archive_rows(payload)
        if is_archive
        else (payload if isinstance(payload, list) else (payload.get("data") if isinstance(payload, dict) else []))
    )
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for row in items:
        if not isinstance(row, Mapping):
            continue
        team = str(row.get("TeamName") or row.get("Team") or row.get("team") or "").strip()
        if not team:
            continue
        adj_oe = row.get("AdjOE") if row.get("AdjOE") is not None else row.get("AdjO")
        adj_de = row.get("AdjDE") if row.get("AdjDE") is not None else row.get("AdjD")
        adj_em = row.get("AdjEM")
        if adj_em is None and adj_oe is not None and adj_de is not None:
            try:
                adj_em = round(float(adj_oe) - float(adj_de), 4)
            except (TypeError, ValueError):
                adj_em = None
        adj_t = row.get("AdjTempo") if row.get("AdjTempo") is not None else row.get("AdjT")
        rec: dict[str, Any] = {
            "Rk": row.get("RankAdjEM") or row.get("Rk") or "",
            "Team": team,
            "Conf": row.get("ConfShort") or row.get("Conf") or "",
            "AdjEM": adj_em if adj_em is not None else "",
            "AdjO": adj_oe if adj_oe is not None else "",
            "AdjD": adj_de if adj_de is not None else "",
            "AdjT": adj_t if adj_t is not None else "",
            "Luck": "" if is_archive else (row.get("Luck") if row.get("Luck") is not None else ""),
            "SOS_AdjEM": "" if is_archive else (row.get("SOS") if row.get("SOS") is not None else ""),
            "Pythag": "" if is_archive else (row.get("Pythag") if row.get("Pythag") is not None else ""),
            "ArchiveDate": str(row.get("ArchiveDate") or "") if is_archive else "",
            "Preseason": bool(row.get("Preseason", False)) if is_archive else False,
            "Provenance": PROVENANCE_OFFICIAL_KENPOM_API,
        }
        out.append(rec)
    return out


def write_kenpom_csv(rows: Sequence[dict[str, Any]], out_path: Path, *, include_archive_meta: bool = False) -> Path:
    """Atomically write standardized KenPom ratings CSV readable by `ncaab_data.py`."""
    if not rows:
        raise ValueError("Refusing to write empty KenPom ratings CSV")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Rk", "Team", "Conf", "AdjEM", "AdjO", "AdjD", "AdjT", "Luck", "SOS_AdjEM", "Pythag"]
    if include_archive_meta:
        fieldnames += ["ArchiveDate", "Preseason", "Provenance"]
    # Verify no forbidden retrospective columns ever get written
    assert_no_kenpom_leakage(fieldnames)
    tmp = out_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    tmp.replace(out_path)
    return out_path


def fetch_kenpom_preseason(
    *,
    season: int,
    api_key: str | None = None,
    base_url: str = DEFAULT_KENPOM_API_BASE,
) -> list[dict[str, Any]]:
    """Fetch strictly sanitized official KenPom preseason ratings (`archive&preseason=true&y=YYYY`)."""
    key = (api_key if api_key is not None else os.environ.get("KENPOM_API_KEY", "")).strip()
    if not key:
        raise ValueError("KENPOM_API_KEY not configured")
    raw = _request_kenpom_endpoint(
        api_key=key,
        endpoint="archive",
        params={"preseason": "true", "y": int(season)},
        base_url=base_url,
    )
    clean = sanitize_archive_rows(raw)
    assert_no_kenpom_leakage(clean)
    return clean


def fetch_kenpom_teams(
    *,
    season: int,
    api_key: str | None = None,
    base_url: str = DEFAULT_KENPOM_API_BASE,
) -> list[dict[str, Any]]:
    """Fetch canonical KenPom TeamID, TeamName, ConfShort, Coach, and Arena metadata."""
    key = (api_key if api_key is not None else os.environ.get("KENPOM_API_KEY", "")).strip()
    if not key:
        raise ValueError("KENPOM_API_KEY not configured")
    raw = _request_kenpom_endpoint(api_key=key, endpoint="teams", params={"y": int(season)}, base_url=base_url)
    return raw if isinstance(raw, list) else []


def fetch_kenpom_conferences(
    *,
    season: int,
    api_key: str | None = None,
    base_url: str = DEFAULT_KENPOM_API_BASE,
) -> list[dict[str, Any]]:
    """Fetch canonical KenPom ConfID, ConfShort, ConfLong table."""
    key = (api_key if api_key is not None else os.environ.get("KENPOM_API_KEY", "")).strip()
    if not key:
        raise ValueError("KENPOM_API_KEY not configured")
    raw = _request_kenpom_endpoint(api_key=key, endpoint="conferences", params={"y": int(season)}, base_url=base_url)
    return raw if isinstance(raw, list) else []


def sync_kenpom_api(
    *,
    api_key: str | None = None,
    live_csv_path: Path = DEFAULT_LIVE_KENPOM_CSV,
    snapshots_dir: Path = DEFAULT_KENPOM_SNAPSHOTS_DIR,
    season: int | None = None,
    include_advanced: bool = True,
    base_url: str = DEFAULT_KENPOM_API_BASE,
) -> dict[str, Any]:
    """Pull current official KenPom API ratings into live `data/kenpom_ratings.csv` + dated snapshot."""
    key = (api_key if api_key is not None else os.environ.get("KENPOM_API_KEY", "")).strip()
    if not key:
        return {"ok": False, "skipped": True, "reason": "KENPOM_API_KEY not configured"}

    now = _utc_now()
    y = int(season or current_ncaab_season(now))
    day = now.strftime("%Y-%m-%d")

    ratings_raw = _request_kenpom_endpoint(api_key=key, endpoint="ratings", params={"y": y}, base_url=base_url)
    norm_rows = normalize_kenpom_ratings_rows(ratings_raw, is_archive=False)
    if len(norm_rows) < 300:
        raise RuntimeError(f"Expected >=300 D1 KenPom teams, got {len(norm_rows)}")

    live_p = write_kenpom_csv(norm_rows, Path(live_csv_path))
    snap_dir = Path(snapshots_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_csv = write_kenpom_csv(norm_rows, snap_dir / f"kenpom_{day}.csv")

    day_dir = snap_dir / day
    day_dir.mkdir(parents=True, exist_ok=True)
    (day_dir / "ratings.json").write_text(json.dumps(ratings_raw, indent=2), encoding="utf-8")

    advanced_saved: list[str] = []
    if include_advanced:
        for ep, params in (
            ("four-factors", {"y": y}),
            ("pointdist", {"y": y}),
            ("height", {"y": y}),
            ("misc-stats", {"y": y}),
            ("fanmatch", {"d": day}),
            ("teams", {"y": y}),
            ("conferences", {"y": y}),
        ):
            try:
                adv = _request_kenpom_endpoint(api_key=key, endpoint=ep, params=params, base_url=base_url)
                (day_dir / f"{ep}.json").write_text(json.dumps(adv, indent=2), encoding="utf-8")
                advanced_saved.append(ep)
                time.sleep(0.25)
            except Exception:
                pass

    return {
        "ok": True,
        "provenance": PROVENANCE_OFFICIAL_KENPOM_API,
        "season": y,
        "date_utc": day,
        "captured_utc": _utc_iso(now),
        "teams": len(norm_rows),
        "live_csv": str(live_p),
        "snapshot_csv": str(snap_csv),
        "advanced_saved": advanced_saved,
    }


def iter_kenpom_pit_csv_files(archive_dir: str | Path) -> list[tuple[str, Path]]:
    """Return sorted `(YYYY-MM-DD, Path)` pairs for PIT KenPom CSVs, deduplicated by date.

    Accepts both canonical `kenpom_pit_YYYY-MM-DD.csv` and legacy `kenpom_YYYY-MM-DD.csv`,
    preferring `kenpom_pit_YYYY-MM-DD.csv` when both exist for the same date.
    """
    ad = Path(archive_dir)
    if not ad.exists():
        return []
    by_date: dict[str, Path] = {}
    # First pass: legacy kenpom_YYYY-MM-DD.csv
    for cf in sorted(ad.glob("kenpom_*.csv")):
        stem = cf.stem
        if stem.startswith("kenpom_pit_"):
            continue
        d_str = stem.replace("kenpom_", "")
        if len(d_str) == 10 and d_str[4] == "-" and d_str[7] == "-":
            by_date[d_str] = cf
    # Second pass: canonical kenpom_pit_YYYY-MM-DD.csv overrides legacy for same date
    for cf in sorted(ad.glob("kenpom_pit_*.csv")):
        d_str = cf.stem.replace("kenpom_pit_", "")
        if len(d_str) == 10 and d_str[4] == "-" and d_str[7] == "-":
            by_date[d_str] = cf
    return sorted(by_date.items(), key=lambda kv: kv[0])


def backfill_kenpom_archive(
    *,
    dates: Sequence[str],
    api_key: str | None = None,
    snapshots_dir: Path = DEFAULT_PRIVATE_RESEARCH_KENPOM_DIR / "archive_pit",
    base_url: str = DEFAULT_KENPOM_API_BASE,
    pause_s: float = 0.35,
    preseason_seasons: Sequence[int] = (),
) -> dict[str, Any]:
    """Pull strictly sanitized historical point-in-time KenPom archive snapshots (`endpoint=archive`).

    Every saved JSON (`archive_YYYY-MM-DD.json`) & canonical CSV (`kenpom_pit_YYYY-MM-DD.csv`)
    strips all 13 forbidden retrospective/end-of-season fields so future season outcomes can
    NEVER contaminate historical feature pipelines.
    """
    key = (api_key if api_key is not None else os.environ.get("KENPOM_API_KEY", "")).strip()
    if not key:
        return {"ok": False, "skipped": True, "reason": "KENPOM_API_KEY not configured"}

    snap_dir = Path(snapshots_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    fetched = 0
    skipped_existing = 0
    normalized_existing = 0
    preseason_saved: list[int] = []
    errors: list[str] = []

    for y in preseason_seasons:
        pre_json = snap_dir / f"preseason_{int(y)}.json"
        if pre_json.exists() and pre_json.stat().st_size > 1000:
            preseason_saved.append(int(y))
            continue
        try:
            clean = fetch_kenpom_preseason(season=int(y), api_key=key, base_url=base_url)
            if len(clean) >= 250:
                pre_json.write_text(json.dumps(clean, indent=2), encoding="utf-8")
                preseason_saved.append(int(y))
            else:
                errors.append(f"preseason_{y}: only {len(clean)} rows")
        except Exception as exc:
            errors.append(f"preseason_{y}: {exc}")
        if pause_s > 0:
            time.sleep(pause_s)

    for d_str in dates:
        day = str(d_str).strip()[:10]
        target_json = snap_dir / f"archive_{day}.json"
        target_csv = snap_dir / f"kenpom_pit_{day}.csv"
        if target_json.exists() and target_json.stat().st_size > 1000 and target_csv.exists():
            skipped_existing += 1
            continue
        if target_json.exists() and target_json.stat().st_size > 1000 and not target_csv.exists():
            try:
                existing_clean = json.loads(target_json.read_text(encoding="utf-8"))
                assert_no_kenpom_leakage(existing_clean)
                norm_rows = normalize_kenpom_ratings_rows(existing_clean, is_archive=True)
                write_kenpom_csv(norm_rows, target_csv, include_archive_meta=True)
                normalized_existing += 1
                continue
            except Exception:
                pass
        try:
            raw = _request_kenpom_endpoint(api_key=key, endpoint="archive", params={"d": day}, base_url=base_url)
            clean = sanitize_archive_rows(raw)
            assert_no_kenpom_leakage(clean)
            if len(clean) >= 250:
                target_json.write_text(json.dumps(clean, indent=2), encoding="utf-8")
                norm_rows = normalize_kenpom_ratings_rows(clean, is_archive=True)
                write_kenpom_csv(norm_rows, target_csv, include_archive_meta=True)
                fetched += 1
            else:
                errors.append(f"{day}: only {len(clean)} rows")
        except Exception as exc:
            errors.append(f"{day}: {exc}")
        if pause_s > 0:
            time.sleep(pause_s)

    return {
        "ok": len(errors) == 0,
        "provenance": PROVENANCE_OFFICIAL_KENPOM_API,
        "canonical_csv_pattern": "kenpom_pit_YYYY-MM-DD.csv",
        "retrospective_fields_stripped": sorted(FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS),
        "fetched": fetched,
        "skipped_existing": skipped_existing,
        "normalized_existing": normalized_existing,
        "preseason_saved": preseason_saved,
        "errors": errors,
    }


def archive_kenpom_prospective_advanced(
    *,
    api_key: str | None = None,
    prospective_root: Path = DEFAULT_PRIVATE_RESEARCH_KENPOM_DIR / "prospective_snapshots",
    season: int | None = None,
    date_utc: str | None = None,
    base_url: str = DEFAULT_KENPOM_API_BASE,
    pause_s: float = 0.35,
) -> dict[str, Any]:
    """Timestamped prospective-only archiving of KenPom advanced endpoints.

    Stores snapshots under `<prospective_root>/YYYY-MM-DD/<endpoint>.json` with explicit
    `captured_utc` metadata and `PROSPECTIVE_ONLY_NO_HISTORICAL_BACKFILL` classification so
    current-season advanced stats can NEVER leak into earlier historical games.
    """
    key = (api_key if api_key is not None else os.environ.get("KENPOM_API_KEY", "")).strip()
    if not key:
        return {"ok": False, "skipped": True, "reason": "KENPOM_API_KEY not configured"}

    now = _utc_now()
    y = int(season or current_ncaab_season(now))
    day = (date_utc or now.strftime("%Y-%m-%d"))[:10]
    day_dir = Path(prospective_root) / day
    day_dir.mkdir(parents=True, exist_ok=True)

    endpoints: tuple[tuple[str, dict[str, Any]], ...] = (
        ("ratings", {"y": y}),
        ("four-factors", {"y": y}),
        ("pointdist", {"y": y}),
        ("height", {"y": y}),
        ("misc-stats", {"y": y}),
        ("conf-ratings", {"y": y}),
        ("fanmatch", {"d": day}),
        ("teams", {"y": y}),
        ("conferences", {"y": y}),
    )
    saved: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for ep, params in endpoints:
        try:
            payload = _request_kenpom_endpoint(api_key=key, endpoint=ep, params=params, base_url=base_url)
            captured = _utc_iso()
            rows = payload if isinstance(payload, list) else (payload.get("data", []) if isinstance(payload, dict) else [])
            data_through = rows[0].get("DataThrough") if rows and isinstance(rows[0], Mapping) else None
            envelope = {
                "endpoint": ep,
                "params": params,
                "season": y,
                "snapshot_date_utc": day,
                "captured_utc": captured,
                "data_through": data_through,
                "provenance": PROVENANCE_OFFICIAL_KENPOM_API,
                "usage_policy": "PROSPECTIVE_ONLY_NEVER_APPLY_RETROSPECTIVELY",
                "row_count": len(rows) if isinstance(rows, list) else 0,
                "data": payload,
            }
            out_file = day_dir / f"{ep}.json"
            tmp = out_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
            tmp.replace(out_file)
            saved[ep] = {
                "rows": envelope["row_count"],
                "data_through": data_through,
                "captured_utc": captured,
                "sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
            }
        except Exception as exc:
            errors.append(f"{ep}: {exc}")
        if pause_s > 0:
            time.sleep(pause_s)

    manifest = {
        "snapshot_date_utc": day,
        "season": y,
        "captured_utc": _utc_iso(),
        "provenance": PROVENANCE_OFFICIAL_KENPOM_API,
        "usage_policy": "PROSPECTIVE_ONLY_NEVER_APPLY_RETROSPECTIVELY",
        "endpoints": saved,
        "errors": errors,
    }
    (day_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"ok": len(errors) == 0, **manifest}


class PointInTimeKenPomStore:
    """Strict point-in-time historical KenPom archive reader.

    Enforces:
      - Conservative prior-day rule (`archive_date <= game_date - 1 day`) by default.
      - Zero forbidden retrospective fields (`FORBIDDEN_ARCHIVE_LEAKAGE_FIELDS`).
      - Zero live `ratings` endpoint records allowed in historical lookups.
      - Separate preseason prior lookup (`preseason_<season>.json`) for early-season priors.
    """

    def __init__(self, archive_dir: str | Path, *, allow_same_day: bool = False) -> None:
        self.archive_dir = Path(archive_dir)
        self.allow_same_day = bool(allow_same_day)
        self._daily_dates: list[str] = []
        self._daily_cache: dict[str, dict[str, dict[str, Any]]] = {}
        self._league_stats_cache: dict[str, tuple[float, float]] = {}
        self._preseason_cache: dict[int, dict[str, dict[str, Any]]] = {}
        self._index_files()

    def _index_files(self) -> None:
        if not self.archive_dir.exists():
            return
        dates: list[str] = []
        for p in sorted(self.archive_dir.glob("archive_*.json")):
            d = p.stem.replace("archive_", "")[:10]
            if len(d) == 10:
                dates.append(d)
        self._daily_dates = sorted(set(dates))

    @property
    def available_dates(self) -> list[str]:
        return list(self._daily_dates)

    def resolve_cutoff_archive_date(self, game_date: str, *, max_staleness_days: int = 7) -> str | None:
        """Return latest available archive date strictly complying with the PIT cutoff rule."""
        gd = str(game_date).strip()[:10]
        gd_dt = datetime.strptime(gd, "%Y-%m-%d")
        max_allowed_dt = gd_dt if self.allow_same_day else (gd_dt - timedelta(days=1))
        min_allowed_dt = gd_dt - timedelta(days=max_staleness_days)
        max_allowed = max_allowed_dt.strftime("%Y-%m-%d")
        min_allowed = min_allowed_dt.strftime("%Y-%m-%d")
        best: str | None = None
        for d in self._daily_dates:
            if d > max_allowed:
                break
            if d >= min_allowed:
                best = d
        return best

    def _load_archive_date(self, archive_date: str) -> tuple[dict[str, dict[str, Any]], tuple[float, float]]:
        if archive_date in self._daily_cache:
            return self._daily_cache[archive_date], self._league_stats_cache[archive_date]
        p = self.archive_dir / f"archive_{archive_date}.json"
        if not p.exists():
            return {}, (107.0, 68.0)
        rows = json.loads(p.read_text(encoding="utf-8"))
        assert_no_kenpom_leakage(rows)
        by_team: dict[str, dict[str, Any]] = {}
        oes: list[float] = []
        ts: list[float] = []
        for r in rows:
            t = str(r.get("TeamName") or "").strip()
            if not t:
                continue
            by_team[t] = dict(r)
            if r.get("AdjOE") is not None:
                oes.append(float(r["AdjOE"]))
            if r.get("AdjTempo") is not None:
                ts.append(float(r["AdjTempo"]))
        lg_eff = round(sum(oes) / len(oes), 4) if len(oes) >= 100 else 107.0
        lg_t = round(sum(ts) / len(ts), 4) if len(ts) >= 100 else 68.0
        self._daily_cache[archive_date] = by_team
        self._league_stats_cache[archive_date] = (lg_eff, lg_t)
        return by_team, (lg_eff, lg_t)

    def load_preseason(self, season: int) -> dict[str, dict[str, Any]]:
        y = int(season)
        if y in self._preseason_cache:
            return self._preseason_cache[y]
        p = self.archive_dir / f"preseason_{y}.json"
        if not p.exists():
            return {}
        rows = json.loads(p.read_text(encoding="utf-8"))
        assert_no_kenpom_leakage(rows)
        by_team = {str(r["TeamName"]).strip(): dict(r) for r in rows if r.get("TeamName")}
        self._preseason_cache[y] = by_team
        return by_team

    def get_snapshot_for_game_date(
        self,
        game_date: str,
        *,
        max_staleness_days: int = 7,
    ) -> tuple[str | None, dict[str, dict[str, Any]], float, float]:
        """Return `(archive_date, team_dict, league_eff, league_tempo)` strictly before `game_date`."""
        arch_d = self.resolve_cutoff_archive_date(game_date, max_staleness_days=max_staleness_days)
        if not arch_d:
            return None, {}, 107.0, 68.0
        by_team, (lg_eff, lg_t) = self._load_archive_date(arch_d)
        # Re-verify every snapshot against game_date cutoff (fail closed!)
        if by_team:
            sample_row = next(iter(by_team.values()))
            assert_no_kenpom_leakage([sample_row], game_date=game_date, allow_same_day=self.allow_same_day)
        return arch_d, by_team, lg_eff, lg_t


def fetch_cbbd_adjusted_ratings_cached(
    known_teams: Sequence[str],
    *,
    api_key: str | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 43200,
    timeout: int = 15,
) -> dict[str, dict[str, float]]:
    """Optional CBBD adjusted-efficiency fallback (`AdjO/AdjD/AdjEM/AdjT`) using free `CBBD_API_KEY`.

    Clearly tagged as `CBBD_ADJ_FALLBACK` — NEVER official KenPom ratings.
    """
    key = (
        api_key
        if api_key is not None
        else (os.environ.get("CBBD_API_KEY") or os.environ.get("CFBD_API_KEY") or "")
    ).strip()
    if not key or not known_teams:
        return {}

    season = current_ncaab_season()
    cdir = Path(cache_dir)
    cache_path = cdir / f"cbbd_adjusted_ratings_{season}.json"

    raw_items: list[dict[str, Any]] | None = None
    if cache_path.exists():
        try:
            if (time.time() - cache_path.stat().st_mtime) <= ttl_seconds:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    raw_items = loaded
        except Exception:
            raw_items = None

    if raw_items is None:
        url = f"https://api.collegebasketballdata.com/ratings/adjusted?{urllib.parse.urlencode({'season': season})}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {key}",
                "Accept": "application/json",
                "User-Agent": "BettingAnalystQuant/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list) and data:
                raw_items = data
                cdir.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(raw_items), encoding="utf-8")
                tmp.replace(cache_path)
        except Exception:
            return {}

    if not raw_items:
        return {}

    from betting_analyst.ncaab_data import build_team_matcher, resolve_ncaab_team

    matcher = build_team_matcher(known_teams)
    out: dict[str, dict[str, float]] = {}
    for row in raw_items:
        if not isinstance(row, dict):
            continue
        tname = str(row.get("team") or row.get("school") or "").strip()
        if not tname:
            continue
        canon = resolve_ncaab_team(tname, matcher, allow_prefix=False)
        if not canon:
            continue
        try:
            adjo = float(row.get("offensiveRating") or row.get("adjOffense") or 106.0)
            adjd = float(row.get("defensiveRating") or row.get("adjDefense") or 106.0)
            net = row.get("netRating")
            adjem = float(net) if net is not None else (adjo - adjd)
            adjt = float(row.get("pace") or row.get("adjTempo") or 68.5)
        except (TypeError, ValueError):
            continue
        out[canon] = {
            "kp_adjem": round(adjem, 4),
            "kp_adjo": round(adjo, 3),
            "kp_adjd": round(adjd, 3),
            "kp_adjt": round(adjt, 2),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Official KenPom Paid API daily sync & PIT archive tool.")
    ap.add_argument("--sync", action="store_true", help="Pull current season ratings into live CSV + snapshot")
    ap.add_argument("--season", type=int, default=None, help="Season end year (default: current NCAA season)")
    ap.add_argument("--no-advanced", action="store_true", help="Skip four-factors/pointdist/height/misc/fanmatch")
    ap.add_argument("--archive-dates", nargs="*", default=None, help="Historical YYYY-MM-DD archive dates to pull")
    ap.add_argument("--preseason-seasons", nargs="*", type=int, default=(), help="Preseason archive seasons to pull")
    ap.add_argument("--prospective-advanced", action="store_true", help="Archive current-season advanced endpoints prospectively only")
    ap.add_argument("--prospective-root", type=Path, default=DEFAULT_PRIVATE_RESEARCH_KENPOM_DIR / "prospective_snapshots")
    ap.add_argument("--snapshots-dir", type=Path, default=DEFAULT_PRIVATE_RESEARCH_KENPOM_DIR / "archive_pit")
    args = ap.parse_args()

    if args.prospective_advanced:
        res = archive_kenpom_prospective_advanced(
            season=args.season,
            prospective_root=args.prospective_root,
        )
        print(json.dumps(res, indent=2))
    elif args.archive_dates or args.preseason_seasons:
        res = backfill_kenpom_archive(
            dates=args.archive_dates or [],
            preseason_seasons=args.preseason_seasons,
            snapshots_dir=args.snapshots_dir,
        )
        print(json.dumps(res, indent=2))
    else:
        res = sync_kenpom_api(season=args.season, include_advanced=not args.no_advanced, snapshots_dir=args.snapshots_dir)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
