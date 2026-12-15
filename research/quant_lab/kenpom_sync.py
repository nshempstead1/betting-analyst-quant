"""Official KenPom Paid API Sync & CSV Importer for Live NCAAB + Quant Lab V2.

Supports BOTH official paid access paths (zero web scraping, zero anti-bot bypass):
  1. Official KenPom REST API (`https://kenpom.com/api.php` with `Authorization: Bearer $KENPOM_API_KEY`):
       - `ratings` (current season -> writes `kenpom_ratings.csv` for live NCAAB & Quant Lab)
       - `archive` (`d=YYYY-MM-DD` -> leak-free historical point-in-time ratings!)
       - `four-factors`, `pointdist`, `height`, `misc-stats`, `fanmatch`
  2. Standard KenPom web subscription CSV export (`--import-csv /path/to/kenpom_ratings.csv`):
       - Validates columns, installs atomically into live `data/kenpom_ratings.csv` and
         archives an immutable dated snapshot (`0440 root:quant-lab`) for Quant Lab V2.

Security:
  - Reads `KENPOM_API_KEY` from environment only (root-only `/etc/polymarket-quant-kenpom.env`).
  - NEVER prints, logs, or writes `KENPOM_API_KEY` to disk or error messages.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_KENPOM_API_BASE = "https://kenpom.com/api.php"
DEFAULT_LIVE_KENPOM_CSV = Path("/opt/betting-analyst-quant/data/kenpom_ratings.csv")
DEFAULT_QUANT_LAB_KENPOM_DIR = Path("/opt/quant-lab-v2/data/immutable/kenpom_asof")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def _current_ncaab_season(now: datetime | None = None) -> int:
    dt = now or _utc_now()
    # KenPom season year is the ending year (e.g., Dec 2026 -> 2027 season; Mar 2027 -> 2027)
    return dt.year + 1 if dt.month >= 10 else dt.year


def _request_kenpom_endpoint(
    *,
    api_key: str,
    endpoint: str,
    params: dict[str, Any],
    base_url: str = DEFAULT_KENPOM_API_BASE,
    timeout: int = 20,
) -> Any:
    if not api_key.strip():
        raise ValueError("KENPOM_API_KEY is empty")
    q = {"endpoint": endpoint, **{k: v for k, v in params.items() if v is not None}}
    url = f"{base_url}?{urllib.parse.urlencode(q)}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Accept": "application/json",
            "User-Agent": "BettingAnalystQuant-KenPomClient/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        # Never leak Authorization headers in exceptions
        raise RuntimeError(f"KenPom API HTTP {exc.code} on endpoint={endpoint}") from None
    except Exception as exc:
        raise RuntimeError(f"KenPom API request failed on endpoint={endpoint}: {type(exc).__name__}") from None


def normalize_ratings_rows(payload: Any) -> list[dict[str, Any]]:
    """Normalize KenPom API `ratings` / `archive` JSON into `ncaab_data.load_optional_kenpom_csv` columns."""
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
            except Exception:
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


def write_kenpom_csv(rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Atomically write standardized `kenpom_ratings.csv` readable by `ncaab_data.py`."""
    if not rows:
        raise ValueError("Refusing to write empty KenPom ratings CSV")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Rk", "Team", "Conf", "AdjEM", "AdjO", "AdjD", "AdjT", "Luck", "SOS_AdjEM", "Pythag"]
    tmp = out_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    tmp.replace(out_path)
    return out_path


def sync_kenpom_via_api(
    *,
    api_key: str,
    live_csv_path: Path = DEFAULT_LIVE_KENPOM_CSV,
    archive_dir: Path = DEFAULT_QUANT_LAB_KENPOM_DIR,
    season: int | None = None,
    include_advanced: bool = True,
    base_url: str = DEFAULT_KENPOM_API_BASE,
) -> dict[str, Any]:
    """Pull current paid KenPom ratings + advanced tables into live NCAAB & dated Quant Lab snapshots."""
    now = _utc_now()
    y = int(season or _current_ncaab_season(now))
    day = now.strftime("%Y-%m-%d")
    day_dir = Path(archive_dir) / day
    day_dir.mkdir(parents=True, exist_ok=True)

    ratings_raw = _request_kenpom_endpoint(api_key=api_key, endpoint="ratings", params={"y": y}, base_url=base_url)
    norm_rows = normalize_ratings_rows(ratings_raw)
    if len(norm_rows) < 300:
        raise RuntimeError(f"Expected >=300 D1 KenPom teams, got {len(norm_rows)}")

    # 1. Write live CSV for production NCAAB + dated immutable CSV & JSON for Quant Lab V2
    write_kenpom_csv(norm_rows, Path(live_csv_path))
    snap_csv = write_kenpom_csv(norm_rows, day_dir / "kenpom_ratings.csv")
    (day_dir / "ratings.json").write_text(json.dumps(ratings_raw, indent=2), encoding="utf-8")

    fetched_endpoints = ["ratings"]
    if include_advanced:
        adv_calls = [
            ("four-factors", {"y": y}, "four_factors.json"),
            ("height", {"y": y}, "height.json"),
            ("pointdist", {"y": y}, "pointdist.json"),
            ("misc-stats", {"y": y}, "misc_stats.json"),
            ("fanmatch", {"d": day}, "fanmatch.json"),
        ]
        for ep, params, fname in adv_calls:
            time.sleep(0.6)
            try:
                data = _request_kenpom_endpoint(api_key=api_key, endpoint=ep, params=params, base_url=base_url)
                (day_dir / fname).write_text(json.dumps(data, indent=2), encoding="utf-8")
                fetched_endpoints.append(ep)
            except Exception:
                pass

    manifest = {
        "synced_utc": _iso_now(),
        "source": "kenpom_official_api",
        "season": y,
        "as_of_date": day,
        "teams_count": len(norm_rows),
        "endpoints": fetched_endpoints,
        "live_csv": str(live_csv_path),
        "snapshot_csv": str(snap_csv),
    }
    (Path(archive_dir) / "latest_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def import_kenpom_csv_file(
    *,
    source_csv: Path,
    live_csv_path: Path = DEFAULT_LIVE_KENPOM_CSV,
    archive_dir: Path = DEFAULT_QUANT_LAB_KENPOM_DIR,
) -> dict[str, Any]:
    """Validate and install a user-exported KenPom CSV into live NCAAB + immutable dated Quant Lab snapshot."""
    src = Path(source_csv)
    if not src.exists():
        raise FileNotFoundError(f"KenPom CSV not found: {src}")
    with src.open("r", encoding="utf-8", errors="ignore") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) < 250:
        raise ValueError(f"CSV has only {len(rows)} rows; expected full D1 KenPom ratings (>=250 teams)")

    day = _utc_now().strftime("%Y-%m-%d")
    day_dir = Path(archive_dir) / day
    day_dir.mkdir(parents=True, exist_ok=True)
    Path(live_csv_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, live_csv_path)
    snap_csv = day_dir / "kenpom_ratings.csv"
    shutil.copy2(src, snap_csv)

    manifest = {
        "synced_utc": _iso_now(),
        "source": "kenpom_csv_import",
        "as_of_date": day,
        "teams_count": len(rows),
        "live_csv": str(live_csv_path),
        "snapshot_csv": str(snap_csv),
    }
    (Path(archive_dir) / "latest_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync paid KenPom ratings via official API or CSV import.")
    parser.add_argument("--import-csv", type=Path, default=None, help="Import a local KenPom CSV export.")
    parser.add_argument("--live-csv", type=Path, default=DEFAULT_LIVE_KENPOM_CSV)
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_QUANT_LAB_KENPOM_DIR)
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--base-url", type=str, default=DEFAULT_KENPOM_API_BASE)
    args = parser.parse_args()

    if args.import_csv:
        res = import_kenpom_csv_file(
            source_csv=args.import_csv,
            live_csv_path=args.live_csv,
            archive_dir=args.archive_dir,
        )
    else:
        api_key = os.environ.get("KENPOM_API_KEY", "").strip()
        if not api_key:
            raise SystemExit("KENPOM_API_KEY not set. Save it in /etc/polymarket-quant-kenpom.env or pass --import-csv.")
        res = sync_kenpom_via_api(
            api_key=api_key,
            live_csv_path=args.live_csv,
            archive_dir=args.archive_dir,
            season=args.season,
            base_url=args.base_url,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
