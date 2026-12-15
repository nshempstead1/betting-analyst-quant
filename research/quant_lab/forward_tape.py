"""Quant Lab V2 — Standalone Read-Only Forward-Data & Closing-Line Tape Archiver (QLV2-007).

Runs on a standalone systemd timer (`quant-lab-forward-tape.timer`, every 30 min) completely
decoupled from live dashboard HTTP processes and from `quant-lab` AI workers.

Captures immutable UTC-timestamped snapshots (`as_of_utc`) for leak-free forward modeling & CLV:
  1. Pinnacle Direct Arcadia live odds tape across ALL 5 sports (NFL, NCAAF, NBA, NHL, NCAAB)
     at $0 cost / 0 Odds API credits — builds opening -> mid -> closing lines + steam velocity.
  2. Read-only mirror of existing live pre-game intel & Odds API caches from
     `/opt/betting-analyst-quant/data/cache/` (injuries, NFL weather, NBA player impacts,
     NHL confirmed goalies, ESPN odds, Odds API snapshots) at 0 extra API credits.
  3. Free live ESPN NCAAF scoreboard/odds (`groups=80`) + official NHL API schedule/games.
  4. Optional paid KenPom API refresh (when `KENPOM_API_KEY` is present in root-only env,
     throttled to once every 6 hours) + optional free CFBD (`CFBD_API_KEY`) SP+/PPA pull.

Security:
  - Strictly read-only vs Polymarket & exchanges (zero trading keys, `POLYMARKET_LIVE_TRADING=0`).
  - Never prints, logs, or copies any secret or `.env` file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PINNACLE_ARCADIA_BASE = "https://guest.api.arcadia.pinnacle.com/0.1"
PINNACLE_LEAGUES: dict[str, int] = {
    "NFL": 889,
    "NCAAF": 880,
    "NBA": 487,
    "NHL": 1456,
    "NCAAB": 493,
}

MIRROR_PATTERNS: tuple[str, ...] = (
    "pregame_injuries_*.json",
    "pregame_weather_*.json",
    "pregame_nba_player_impacts_*.json",
    "pregame_nhl_goalies_*.json",
    "espn_odds_*.json",
    "ncaab_bpi.json",
    "odds_api_*.json",
    "pinnacle_direct_*.json",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now(dt: datetime | None = None) -> str:
    return (dt or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def _http_get_json(url: str, *, headers: dict[str, str] | None = None, timeout: int = 12) -> Any:
    hdrs = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) QuantLabForwardTape/1.0",
        "Accept": "application/json",
    }
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def capture_pinnacle_tape(
    tape_root: Path,
    *,
    sports: tuple[str, ...] = ("NFL", "NCAAF", "NBA", "NHL", "NCAAB"),
    fetcher: Any = None,
) -> dict[str, Any]:
    """Capture Pinnacle Arcadia straight markets & matchups into append-only daily JSONL tape."""
    fetch = fetcher or _http_get_json
    now = _utc_now()
    day = now.strftime("%Y-%m-%d")
    pin_dir = tape_root / "pinnacle" / day
    pin_dir.mkdir(parents=True, exist_ok=True)
    seq_path = tape_root / "pinnacle" / "_sequence_state.json"
    seq_state: dict[str, Any] = {}
    if seq_path.exists():
        try:
            seq_state = json.loads(seq_path.read_text(encoding="utf-8"))
        except Exception:
            seq_state = {}

    summary: dict[str, Any] = {}
    for sp in sports:
        lid = PINNACLE_LEAGUES.get(sp.upper())
        if lid is None:
            continue
        sp_key = sp.lower()
        prev = seq_state.get(sp_key) or {}
        seq = int(prev.get("seq", 0)) + 1
        prev_ts = prev.get("captured_epoch")
        gap_sec = round(now.timestamp() - float(prev_ts), 1) if prev_ts else None
        try:
            matchups = fetch(f"{PINNACLE_ARCADIA_BASE}/leagues/{lid}/matchups")
            time.sleep(0.35)
            markets = fetch(f"{PINNACLE_ARCADIA_BASE}/leagues/{lid}/markets/straight")
            time.sleep(0.35)
            # Filter to standard game-level matchups (period 0 straight lines) to keep tape compact
            straight_p0 = [m for m in (markets if isinstance(markets, list) else []) if m.get("period") == 0]
            compact_matchups = [
                {
                    "id": m.get("id"),
                    "startTime": m.get("startTime"),
                    "isLive": m.get("isLive"),
                    "participants": [
                        {"name": p.get("name"), "alignment": p.get("alignment")}
                        for p in (m.get("participants") or [])
                    ],
                }
                for m in (matchups if isinstance(matchups, list) else [])
                if m.get("type") == "matchup"
            ]
            rec = {
                "seq": seq,
                "captured_utc": _iso_now(now),
                "gap_seconds": gap_sec,
                "sport": sp.upper(),
                "league_id": lid,
                "source": "pinnacle_arcadia_direct",
                "matchups_count": len(compact_matchups),
                "markets_p0_count": len(straight_p0),
                "matchups": compact_matchups,
                "markets_p0": straight_p0,
            }
            out_jsonl = pin_dir / f"{sp_key}.jsonl"
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            seq_state[sp_key] = {"seq": seq, "captured_epoch": now.timestamp(), "captured_utc": _iso_now(now)}
            summary[sp.upper()] = {
                "ok": True,
                "seq": seq,
                "matchups": len(compact_matchups),
                "markets_p0": len(straight_p0),
                "gap_seconds": gap_sec,
            }
        except Exception as exc:
            summary[sp.upper()] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    seq_path.write_text(json.dumps(seq_state, indent=2) + "\n", encoding="utf-8")
    return summary


def mirror_pregame_intel_caches(
    *,
    source_cache_dir: Path,
    tape_root: Path,
) -> dict[str, Any]:
    """Copy updated pre-game injury/weather/goalie/odds caches into dated as-of snapshots (0 API calls)."""
    now = _utc_now()
    day = now.strftime("%Y-%m-%d")
    stamp = now.strftime("%H%M%SZ")
    dst_dir = tape_root / "pregame_asof" / day
    dst_dir.mkdir(parents=True, exist_ok=True)
    hashes_path = tape_root / "pregame_asof" / "_last_hashes.json"
    last_hashes: dict[str, str] = {}
    if hashes_path.exists():
        try:
            last_hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
        except Exception:
            last_hashes = {}

    copied = 0
    unchanged = 0
    if source_cache_dir.exists():
        for pat in MIRROR_PATTERNS:
            for src in sorted(source_cache_dir.glob(pat)):
                if not src.is_file():
                    continue
                raw = src.read_bytes()
                h = _sha256_bytes(raw)
                if last_hashes.get(src.name) == h:
                    unchanged += 1
                    continue
                out_name = f"{src.stem}__{stamp}{src.suffix}"
                shutil.copy2(src, dst_dir / out_name)
                last_hashes[src.name] = h
                copied += 1

    hashes_path.write_text(json.dumps(last_hashes, indent=2) + "\n", encoding="utf-8")
    return {"copied": copied, "unchanged": unchanged, "as_of_dir": str(dst_dir)}


def capture_free_live_feeds(tape_root: Path, *, fetcher: Any = None) -> dict[str, Any]:
    """Capture free official ESPN NCAAF odds/scoreboard & NHL API schedule snapshots."""
    fetch = fetcher or _http_get_json
    now = _utc_now()
    day = now.strftime("%Y-%m-%d")
    stamp = now.strftime("%H%M%SZ")
    out: dict[str, Any] = {}

    # 1. Free ESPN NCAAF scoreboard + live Vegas odds
    try:
        ncaaf_dir = tape_root / "ncaaf_live" / day
        ncaaf_dir.mkdir(parents=True, exist_ok=True)
        cfb = fetch("https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?groups=80&limit=100")
        (ncaaf_dir / f"espn_ncaaf_{stamp}.json").write_text(json.dumps(cfb), encoding="utf-8")
        out["espn_ncaaf"] = {"ok": True, "events": len(cfb.get("events") or [])}
    except Exception as exc:
        out["espn_ncaaf"] = {"ok": False, "error": str(exc)[:100]}

    # 2. Free Official NHL API schedule/games
    try:
        nhl_dir = tape_root / "nhl_live" / day
        nhl_dir.mkdir(parents=True, exist_ok=True)
        nhl = fetch("https://api-web.nhle.com/v1/schedule/now")
        (nhl_dir / f"nhl_schedule_{stamp}.json").write_text(json.dumps(nhl), encoding="utf-8")
        days = nhl.get("gameWeek") or []
        out["nhl_official_api"] = {"ok": True, "days": len(days)}
    except Exception as exc:
        out["nhl_official_api"] = {"ok": False, "error": str(exc)[:100]}

    # 3. Optional free CFBD SP+ / PPA snapshot if CFBD_API_KEY is present in env (never logged)
    cfbd_key = os.environ.get("CFBD_API_KEY", "").strip()
    if cfbd_key:
        try:
            cfbd_dir = tape_root / "cfbd_asof" / day
            cfbd_dir.mkdir(parents=True, exist_ok=True)
            sp_plus = fetch(
                f"https://api.collegefootballdata.com/ratings/sp?year={now.year}",
                headers={"Authorization": f"Bearer {cfbd_key}"},
            )
            (cfbd_dir / f"sp_plus_{now.year}.json").write_text(json.dumps(sp_plus), encoding="utf-8")
            out["cfbd_sp_plus"] = {"ok": True, "teams": len(sp_plus) if isinstance(sp_plus, list) else 0}
        except Exception as exc:
            out["cfbd_sp_plus"] = {"ok": False, "error": type(exc).__name__}
    else:
        out["cfbd_sp_plus"] = {"ok": False, "status": "optional_key_not_set"}

    return out


def maybe_refresh_kenpom(
    *,
    live_csv_path: Path,
    kenpom_archive_dir: Path,
    min_interval_sec: int = 21600,
) -> dict[str, Any]:
    """Auto-refresh paid KenPom via official API every 6h when `KENPOM_API_KEY` is configured."""
    kp_key = os.environ.get("KENPOM_API_KEY", "").strip()
    if not kp_key:
        return {"enabled": False, "status": "KENPOM_API_KEY_not_set"}
    man_path = kenpom_archive_dir / "latest_manifest.json"
    if man_path.exists():
        try:
            age = time.time() - man_path.stat().st_mtime
            if age < min_interval_sec:
                return {"enabled": True, "status": "fresh_cached", "age_sec": round(age, 1)}
        except Exception:
            pass
    from research.quant_lab.kenpom_sync import sync_kenpom_via_api

    return {"enabled": True, **sync_kenpom_via_api(api_key=kp_key, live_csv_path=live_csv_path, archive_dir=kenpom_archive_dir)}


def run_forward_tape_tick(
    *,
    tape_root: Path = Path("/opt/quant-lab-v2/data/forward_tape"),
    source_cache_dir: Path = Path("/opt/betting-analyst-quant/data/cache"),
    live_kenpom_csv: Path = Path("/opt/betting-analyst-quant/data/kenpom_ratings.csv"),
    kenpom_archive_dir: Path = Path("/opt/quant-lab-v2/data/immutable/kenpom_asof"),
) -> dict[str, Any]:
    tape_root.mkdir(parents=True, exist_ok=True)
    res = {
        "captured_utc": _iso_now(),
        "pinnacle_tape": capture_pinnacle_tape(tape_root),
        "pregame_intel_mirror": mirror_pregame_intel_caches(source_cache_dir=source_cache_dir, tape_root=tape_root),
        "free_live_feeds": capture_free_live_feeds(tape_root),
        "kenpom_sync": maybe_refresh_kenpom(live_csv_path=live_kenpom_csv, kenpom_archive_dir=kenpom_archive_dir),
    }
    (tape_root / "latest_manifest.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Quant Lab V2 Read-Only Forward-Data & Closing-Line Tape Archiver.")
    parser.add_argument("--tape-root", type=Path, default=Path("/opt/quant-lab-v2/data/forward_tape"))
    parser.add_argument("--source-cache-dir", type=Path, default=Path("/opt/betting-analyst-quant/data/cache"))
    parser.add_argument("--live-kenpom-csv", type=Path, default=Path("/opt/betting-analyst-quant/data/kenpom_ratings.csv"))
    parser.add_argument("--kenpom-archive-dir", type=Path, default=Path("/opt/quant-lab-v2/data/immutable/kenpom_asof"))
    args = parser.parse_args()

    res = run_forward_tape_tick(
        tape_root=args.tape_root,
        source_cache_dir=args.source_cache_dir,
        live_kenpom_csv=args.live_kenpom_csv,
        kenpom_archive_dir=args.kenpom_archive_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
