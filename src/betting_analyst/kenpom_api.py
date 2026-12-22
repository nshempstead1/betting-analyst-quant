"""Official KenPom Paid API Client & Free CBBD Adjusted Ratings Fallback for NCAAB.

Supports:
  1. Official KenPom Paid REST API (`https://kenpom.com/api.php` with `Authorization: Bearer $KENPOM_API_KEY`):
       - `sync_kenpom_api()`: pulls live current-season ratings (plus optional four-factors,
         pointdist, height, misc-stats, fanmatch), atomically writes `data/kenpom_ratings.csv`,
         and archives an immutable dated point-in-time snapshot in `data/kenpom_snapshots/`.
       - `backfill_kenpom_archive()`: pulls historical point-in-time `archive` dates
         (`endpoint=archive&d=YYYY-MM-DD`) for strictly leak-free walk-forward training.
  2. Free CBBD Adjusted Ratings fallback (`fetch_cbbd_adjusted_ratings_cached`):
       - When `CBBD_API_KEY` / `CFBD_API_KEY` is configured and `kenpom_ratings.csv` is missing,
         pulls daily adjusted efficiency (`AdjO`, `AdjD`, `AdjEM`, `AdjT`) from
         `https://api.collegebasketballdata.com/ratings/adjusted` (12h disk cache).

SECURITY:
  - Reads API keys strictly from environment variables (`KENPOM_API_KEY`, `CBBD_API_KEY`).
  - NEVER logs, prints, or persists API keys or Authorization headers.
  - Strictly read-only data sync — zero trading actions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from betting_analyst.stage3_ingest import DEFAULT_CACHE_DIR

DEFAULT_KENPOM_API_BASE = "https://kenpom.com/api.php"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIVE_KENPOM_CSV = REPO_ROOT / "data" / "kenpom_ratings.csv"
DEFAULT_KENPOM_SNAPSHOTS_DIR = REPO_ROOT / "data" / "kenpom_snapshots"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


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
            "User-Agent": "BettingAnalystQuant-KenPomClient/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"KenPom API HTTP {exc.code} on endpoint={endpoint}") from None
    except Exception as exc:
        raise RuntimeError(f"KenPom API request failed on endpoint={endpoint}: {type(exc).__name__}") from None


def normalize_kenpom_ratings_rows(payload: Any) -> list[dict[str, Any]]:
    """Normalize KenPom API `ratings` / `archive` JSON rows into `ncaab_data.load_optional_kenpom_csv` schema."""
    items = payload if isinstance(payload, list) else (payload.get("data") if isinstance(payload, dict) else [])
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for row in items:
        if not isinstance(row, dict):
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
        out.append(
            {
                "Rk": row.get("RankAdjEM") or row.get("Rk") or "",
                "Team": team,
                "Conf": row.get("ConfShort") or row.get("Conf") or "",
                "AdjEM": adj_em if adj_em is not None else "",
                "AdjO": adj_oe if adj_oe is not None else "",
                "AdjD": adj_de if adj_de is not None else "",
                "AdjT": adj_t if adj_t is not None else "",
                "Luck": row.get("Luck") if row.get("Luck") is not None else "",
                "SOS_AdjEM": row.get("SOS") if row.get("SOS") is not None else "",
                "Pythag": row.get("Pythag") if row.get("Pythag") is not None else "",
            }
        )
    return out


def write_kenpom_csv(rows: Sequence[dict[str, Any]], out_path: Path) -> Path:
    """Atomically write standardized `kenpom_ratings.csv` readable by `ncaab_data.py`."""
    if not rows:
        raise ValueError("Refusing to write empty KenPom ratings CSV")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Rk", "Team", "Conf", "AdjEM", "AdjO", "AdjD", "AdjT", "Luck", "SOS_AdjEM", "Pythag"]
    tmp = out_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    tmp.replace(out_path)
    return out_path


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
    norm_rows = normalize_kenpom_ratings_rows(ratings_raw)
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
        ):
            try:
                adv = _request_kenpom_endpoint(api_key=key, endpoint=ep, params=params, base_url=base_url)
                (day_dir / f"{ep}.json").write_text(json.dumps(adv, indent=2), encoding="utf-8")
                advanced_saved.append(ep)
                time.sleep(0.20)
            except Exception:
                pass

    return {
        "ok": True,
        "season": y,
        "date_utc": day,
        "teams": len(norm_rows),
        "live_csv": str(live_p),
        "snapshot_csv": str(snap_csv),
        "advanced_saved": advanced_saved,
    }


def backfill_kenpom_archive(
    *,
    dates: Sequence[str],
    api_key: str | None = None,
    snapshots_dir: Path = DEFAULT_KENPOM_SNAPSHOTS_DIR,
    base_url: str = DEFAULT_KENPOM_API_BASE,
    pause_s: float = 0.35,
) -> dict[str, Any]:
    """Pull historical point-in-time KenPom archive snapshots (`endpoint=archive&d=YYYY-MM-DD`)."""
    key = (api_key if api_key is not None else os.environ.get("KENPOM_API_KEY", "")).strip()
    if not key:
        return {"ok": False, "skipped": True, "reason": "KENPOM_API_KEY not configured"}

    snap_dir = Path(snapshots_dir)
    snap_dir.mkdir(parents=True, exist_ok=True)
    fetched = 0
    skipped_existing = 0
    errors: list[str] = []

    for d_str in dates:
        day = str(d_str).strip()[:10]
        target = snap_dir / f"kenpom_{day}.csv"
        if target.exists() and target.stat().st_size > 1000:
            skipped_existing += 1
            continue
        try:
            raw = _request_kenpom_endpoint(api_key=key, endpoint="archive", params={"d": day}, base_url=base_url)
            rows = normalize_kenpom_ratings_rows(raw)
            if len(rows) >= 250:
                write_kenpom_csv(rows, target)
                fetched += 1
            else:
                errors.append(f"{day}: only {len(rows)} rows")
        except Exception as exc:
            errors.append(f"{day}: {exc}")
        if pause_s > 0:
            time.sleep(pause_s)

    return {
        "ok": len(errors) == 0,
        "fetched": fetched,
        "skipped_existing": skipped_existing,
        "errors": errors,
    }


def fetch_cbbd_adjusted_ratings_cached(
    known_teams: Sequence[str],
    *,
    api_key: str | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ttl_seconds: int = 43200,
    timeout: int = 15,
) -> dict[str, dict[str, float]]:
    """Optional CBBD adjusted-efficiency anchor (`AdjO/AdjD/AdjEM/AdjT`) using free `CBBD_API_KEY`."""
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

    from betting_analyst.ncaab_data import build_team_matcher, match_team_name

    matcher = build_team_matcher(known_teams)
    out: dict[str, dict[str, float]] = {}
    for row in raw_items:
        if not isinstance(row, dict):
            continue
        tname = str(row.get("team") or row.get("school") or "").strip()
        if not tname:
            continue
        canon = match_team_name(tname, matcher)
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
            "adjem": round(adjem, 4),
            "adjo": round(adjo, 3),
            "adjd": round(adjd, 3),
            "adjt": round(adjt, 2),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Official KenPom Paid API daily sync & archive tool.")
    ap.add_argument("--sync", action="store_true", help="Pull current season ratings into data/kenpom_ratings.csv")
    ap.add_argument("--season", type=int, default=None, help="Season end year (default: current NCAA season)")
    ap.add_argument("--no-advanced", action="store_true", help="Skip four-factors/pointdist/height/misc/fanmatch")
    ap.add_argument("--archive-dates", nargs="*", default=None, help="Historical YYYY-MM-DD archive dates to pull")
    args = ap.parse_args()

    if args.archive_dates:
        res = backfill_kenpom_archive(dates=args.archive_dates)
        print(json.dumps(res, indent=2))
    else:
        res = sync_kenpom_api(season=args.season, include_advanced=not args.no_advanced)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
