"""Strictly Read-Only 24/7 Model Accuracy, CLV Paper-Tracking & Self-Learning Loop.

Imports ZERO order code, uses ZERO API keys, and places ZERO orders.
Runs continuously on a polite ET schedule (pausing during Thursday 6-8 AM ET maintenance):
  - Morning (09:30 ET)              : Refresh NFL/NBA/NHL/NCAAB/NFL-player caches, grade settled paper trades,
                                      write daily accuracy & tuning report to `data/reports/daily_health_YYYY-MM-DD.json`.
  - Pre-Slate (12:30, 16:30, 18:30) : Scan live public Polymarket US markets (`NFL`, `NBA`, `NHL`, `NCAAB`, `NFL_PROPS`)
                                      and log new paper plays into `data/paper_trades/`.
  - Every 30 min (when pending > 0) : Capture closing BBO & CLV for pending paper trades before tipoff/kickoff.
  - Optional `--with-dashboard`     : Serves the live web dashboard at http://127.0.0.1:8787 in the same process.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from betting_analyst.book_edge import scan_book_edge_all
from betting_analyst.dashboard import REPORTS_DIR, build_dashboard_payload, serve_dashboard
from betting_analyst.ncaab_data import fetch_and_cache_ncaab
from betting_analyst.pm_us_mm import run_mm_scan
from betting_analyst.pm_us_paper import (
    SUPPORTED_SPORTS,
    capture_closing_prices,
    default_ledger_path,
    grade_paper_trades,
    run_paper_snapshot,
)
from betting_analyst.pm_us_props import (
    DEFAULT_PROPS_LEDGER,
    capture_props_close,
    fetch_and_cache_nfl_player_weeks,
    grade_nfl_prop_trades,
    run_nfl_props_snapshot,
)
from betting_analyst.stage3_ingest import fetch_all_sports

STATUS_FILE = REPORTS_DIR / "daemon_status.json"


def _now_et(now_utc: datetime | None = None) -> datetime:
    dt = now_utc or datetime.now(timezone.utc)
    try:
        from zoneinfo import ZoneInfo

        return dt.astimezone(ZoneInfo("America/New_York"))
    except Exception:
        return dt.astimezone(timezone(timedelta(hours=-5)))


def _is_thursday_maintenance(now_utc: datetime | None = None) -> bool:
    et = _now_et(now_utc)
    return et.weekday() == 3 and 6 <= et.hour < 8


def _write_status(payload: dict[str, Any], path: Path = STATUS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_status(path: Path = STATUS_FILE) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_daily_health_report(reports_dir: Path = REPORTS_DIR) -> Path:
    """Persist a dated accuracy, CLV & tuning snapshot for historical drift tracking."""
    et_date = _now_et().strftime("%Y-%m-%d")
    payload = build_dashboard_payload(reports_dir=reports_dir)
    out = reports_dir / f"daily_health_{et_date}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "report_date_et": et_date,
                "generated_utc": payload["generated_utc"],
                "overall": payload["overall"],
                "clean_tiers": payload["clean_tiers"],
                "by_sport": payload["by_sport"],
                "by_model": payload["by_model"],
                "recommendations": payload["recommendations"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def run_morning_refresh_and_grade() -> dict[str, Any]:
    """Refresh all public historical caches and grade completed paper trades across all sports + NFL props."""
    from betting_analyst.ncaaf_data import fetch_and_cache_ncaaf

    summary: dict[str, Any] = {"graded_counts": {}, "errors": []}
    for lbl, fn in (
        ("sports_cache", lambda: fetch_all_sports(force_refresh=True)),
        ("ncaab_cache", lambda: fetch_and_cache_ncaab(force_refresh=True)),
        ("ncaaf_cache", lambda: fetch_and_cache_ncaaf(force_refresh=True)),
        ("nfl_player_weeks", lambda: fetch_and_cache_nfl_player_weeks(force_refresh=True)),
    ):
        try:
            fn()
        except Exception as exc:
            summary["errors"].append(f"{lbl}: {exc}")

    # Free incremental refresh of strictly completed past games' ESPN closing lines
    try:
        from betting_analyst.past_close_odds import refresh_past_close_odds

        pco_counts: dict[str, int] = {}
        for pco_sp in ("NBA", "NHL", "NCAAB", "NCAAF"):
            try:
                res_pco = refresh_past_close_odds(pco_sp, max_fetch=120, pause_s=0.15)
                pco_counts[pco_sp] = int(res_pco.get("fetched", 0))
            except Exception as exc:
                summary["errors"].append(f"past_close_{pco_sp}: {exc}")
        summary["past_close_refreshed"] = pco_counts
    except Exception as exc:
        summary["errors"].append(f"past_close_odds: {exc}")

    # Official KenPom API daily sync (runs automatically whenever KENPOM_API_KEY is set in env)
    try:
        from betting_analyst.kenpom_api import sync_kenpom_api

        kp_res = sync_kenpom_api()
        if kp_res.get("ok"):
            summary["kenpom_api_sync"] = {"teams": kp_res.get("teams"), "date_utc": kp_res.get("date_utc")}
    except Exception as exc:
        summary["errors"].append(f"kenpom_api: {exc}")

    for sp in SUPPORTED_SPORTS:
        ldg = default_ledger_path(sp)
        if ldg.exists():
            try:
                summary["graded_counts"][sp] = grade_paper_trades(ldg, sport=sp, refresh_scores=False)
            except Exception as exc:
                summary["errors"].append(f"grade_{sp}: {exc}")
    if DEFAULT_PROPS_LEDGER.exists():
        try:
            summary["graded_counts"]["NFL_PROPS"] = grade_nfl_prop_trades(DEFAULT_PROPS_LEDGER, refresh_stats=False)
        except Exception as exc:
            summary["errors"].append(f"grade_NFL_PROPS: {exc}")
    try:
        from betting_analyst.model_arena import grade_arena_ledger

        summary["graded_counts"]["MODEL_ARENA"] = grade_arena_ledger(refresh_scores=False)
    except Exception as exc:
        summary["errors"].append(f"grade_MODEL_ARENA: {exc}")

    rep = save_daily_health_report()
    summary["health_report"] = str(rep)
    return summary


def run_public_snapshots() -> dict[str, Any]:
    """Run keyless read-only Polymarket US snapshots across all 4 sports + NFL player props."""
    summary: dict[str, Any] = {"logged": {}, "errors": []}
    for sp in SUPPORTED_SPORTS:
        try:
            res = run_paper_snapshot(sp, top_n=10)
            summary["logged"][sp] = len(res)
            time.sleep(2.0)
        except Exception as exc:
            print(f"[Snapshot WARN] {sp} failed: {exc}", flush=True)
            summary["errors"].append(f"snap_{sp}: {exc}")
    try:
        res_p = run_nfl_props_snapshot(max_events=4, top_n=12)
        summary["logged"]["NFL_PROPS"] = len(res_p)
    except Exception as exc:
        print(f"[Snapshot WARN] NFL_PROPS failed: {exc}", flush=True)
        summary["errors"].append(f"snap_NFL_PROPS: {exc}")
    try:
        be = scan_book_edge_all()
        summary["book_edge_plays"] = int(be.get("total_plays", 0))
    except Exception as exc:
        print(f"[Snapshot WARN] book_edge failed: {exc}", flush=True)
        summary["errors"].append(f"book_edge: {exc}")
    try:
        from betting_analyst.model_arena import run_arena_snapshot

        ar = run_arena_snapshot()
        summary["model_arena_added"] = ar.get("added_by_provider") or {}
        summary["model_arena_consensus"] = len(ar.get("consensus_board") or [])
    except Exception as exc:
        print(f"[Snapshot WARN] model_arena failed: {exc}", flush=True)
        summary["errors"].append(f"model_arena: {exc}")
    return summary


def run_claude_v1_board() -> dict[str, Any]:
    """Refresh the read-only claude_v1 board in a separate process that is given no keys."""
    root = Path(__file__).resolve().parents[2]
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": "/tmp", "PYTHONPATH": ".:src", "PYTHONWARNINGS": "ignore",
           "POLYMARKET_LIVE_TRADING": "0", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    cmd = ["nice", "-n", "15", sys.executable, "-m", "research.providers.claude.models.board"]
    done = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=420, check=False)
    tail = (done.stdout if done.returncode == 0 else done.stderr).strip().splitlines()[-1:]
    return {"ok": done.returncode == 0, "detail": (tail or [""])[0][:300]}


def run_clv_capture_pass() -> dict[str, Any]:
    """Capture closing BBO & CLV for pending paper trades across all ledgers (keyless public data)."""
    summary: dict[str, Any] = {"updated": {}, "errors": []}
    for sp in SUPPORTED_SPORTS:
        ldg = default_ledger_path(sp)
        if ldg.exists():
            try:
                summary["updated"][sp] = capture_closing_prices(ldg)
                time.sleep(1.5)
            except Exception as exc:
                summary["errors"].append(f"clv_{sp}: {exc}")
    if DEFAULT_PROPS_LEDGER.exists():
        try:
            summary["updated"]["NFL_PROPS"] = capture_props_close(DEFAULT_PROPS_LEDGER, pause_s=0.30)
        except Exception as exc:
            summary["errors"].append(f"clv_NFL_PROPS: {exc}")
    try:
        from betting_analyst.model_arena import capture_arena_clv

        summary["updated"]["MODEL_ARENA"] = capture_arena_clv()
    except Exception as exc:
        summary["errors"].append(f"clv_MODEL_ARENA: {exc}")
    return summary


def decide_due_jobs(
    state: dict[str, Any],
    now_utc: datetime | None = None,
) -> list[str]:
    """Pure scheduling logic: decide which read-only jobs are due right now."""
    et = _now_et(now_utc)
    today = et.strftime("%Y-%m-%d")
    due: list[str] = []

    if _is_thursday_maintenance(now_utc):
        return due

    # 1. Morning refresh & grade once daily after 09:30 ET
    if (et.hour > 9 or (et.hour == 9 and et.minute >= 30)) and state.get("last_morning_grade_date") != today:
        due.append("morning_grade")

    # 2. Pre-slate snapshots at 09:45, 12:30, 16:30, and 18:30 ET (once per slot per day)
    for slot_h, slot_m in ((9, 45), (12, 30), (16, 30), (18, 30)):
        slot_key = f"{today}_{slot_h:02d}{slot_m:02d}"
        if et.hour == slot_h and et.minute >= slot_m and slot_key not in (state.get("completed_snap_slots") or []):
            due.append(f"snapshot:{slot_key}")

    # 3. Closing CLV capture every 30 min between 11:00 and 23:30 ET
    if 11 <= et.hour <= 23:
        last_clv_ep = float(state.get("last_clv_epoch", 0.0))
        now_ep = (now_utc or datetime.now(timezone.utc)).timestamp()
        if (now_ep - last_clv_ep) >= 1800.0:
            due.append("clv_capture")

    # 4. Read-only Market-Maker scan & shadow fill simulation every 20 min (all hours except maintenance)
    last_mm_ep = float(state.get("last_mm_epoch", 0.0))
    now_ep = (now_utc or datetime.now(timezone.utc)).timestamp()
    if (now_ep - last_mm_ep) >= 1200.0:
        due.append("mm_scan")

    # 5. claude_v1 board every 15 min (public data only, no orders). It runs first: it takes about two minutes,
    #    and behind the longer jobs it was starved whenever a deploy restarted the daemon.
    if (now_ep - float(state.get("last_claude_v1_epoch", 0.0))) >= 900.0:
        due.insert(0, "claude_v1")

    return due


def run_daemon_tick(status_path: Path = STATUS_FILE, force_job: str | None = None) -> dict[str, Any]:
    """Execute one 24/7 read-only scheduler tick and update `daemon_status.json`."""
    st = _load_status(status_path)
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_et = _now_et(now_utc).strftime("%Y-%m-%d")

    if _is_thursday_maintenance(now_utc) and not force_job:
        st.update({"status": "MAINTENANCE_PAUSED", "last_heartbeat_utc": now_iso})
        _write_status(st, status_path)
        return st

    due = [force_job] if force_job else decide_due_jobs(st, now_utc=now_utc)
    st.update({"status": "RUNNING", "last_heartbeat_utc": now_iso, "active_jobs": due})
    _write_status(st, status_path)

    last_results: dict[str, Any] = st.get("last_results") or {}
    for job in due:
        if job == "morning_grade":
            print(f"[{now_iso}] Running morning cache refresh + multi-sport grade...", flush=True)
            last_results["morning_grade"] = run_morning_refresh_and_grade()
            st["last_morning_grade_date"] = today_et
        elif job.startswith("snapshot"):
            slot = job.split(":", 1)[1] if ":" in job else f"{today_et}_manual"
            print(f"[{now_iso}] Running keyless Polymarket US 4-sport + NFL props snapshot ({slot})...", flush=True)
            last_results["snapshot"] = run_public_snapshots()
            slots = list(st.get("completed_snap_slots") or [])
            if slot not in slots:
                slots.append(slot)
            st["completed_snap_slots"] = slots[-12:]
        elif job == "book_edge":
            print(f"[{now_iso}] Running standalone Sportsbook vs. Polymarket US scan (zero model)...", flush=True)
            be = scan_book_edge_all()
            last_results["book_edge"] = {"total_plays": be.get("total_plays", 0), "by_sport": be.get("by_sport", {})}
        elif job == "clv_capture":
            print(f"[{now_iso}] Capturing closing BBO & CLV for pending paper trades...", flush=True)
            last_results["clv_capture"] = run_clv_capture_pass()
            st["last_clv_epoch"] = now_utc.timestamp()
        elif job == "mm_scan":
            print(f"[{now_iso}] Running read-only Polymarket US Market-Maker scan & shadow simulator...", flush=True)
            try:
                mm = run_mm_scan(max_book_checks=24, book_pause_s=0.30, update_shadow=True, save=True)
                sh = mm.get("shadow_summary") or {}
                last_results["mm_scan"] = {
                    "candidates_scanned": mm.get("candidates_scanned", 0),
                    "books_verified": mm.get("books_verified", 0),
                    "total_quotes": mm.get("total_quotes", 0),
                    "by_universe": mm.get("by_universe", {}),
                    "by_strategy": mm.get("by_strategy", {}),
                    "shadow_open": sh.get("open_quotes", 0),
                    "shadow_filled": sh.get("filled_quotes", 0),
                    "shadow_pnl_usd": sh.get("total_shadow_pnl_usd", 0.0),
                }
            except Exception as exc:
                print(f"[MM Scan WARN] mm_scan failed: {exc}", flush=True)
                last_results["mm_scan"] = {"error": str(exc)}
            st["last_mm_epoch"] = now_utc.timestamp()
        elif job == "claude_v1":
            try:
                last_results["claude_v1"] = run_claude_v1_board()
            except Exception as exc:
                last_results["claude_v1"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:300]}
            print(f"[{now_iso}] claude_v1 board: {last_results['claude_v1']}", flush=True)
            st["last_claude_v1_epoch"] = now_utc.timestamp()
        elif job == "health_only":
            last_results["health_report"] = str(save_daily_health_report())

    st.update(
        {
            "status": "IDLE_WAITING",
            "last_heartbeat_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "active_jobs": [],
            "last_results": last_results,
        }
    )
    _write_status(st, status_path)
    return st


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="24/7 Strictly Read-Only Model Accuracy, CLV & Dashboard Daemon")
    parser.add_argument("--once", action="store_true", help="Run a single heartbeat/check tick and exit")
    parser.add_argument("--job", type=str, default=None, choices=["morning_grade", "snapshot", "book_edge", "clv_capture", "mm_scan", "claude_v1", "health_only"])
    parser.add_argument("--sleep-seconds", type=int, default=300, help="Seconds between scheduler ticks (default 300s)")
    parser.add_argument("--with-dashboard", action="store_true", help="Also serve the live web dashboard in this process")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--open", action="store_true", help="Open dashboard URL in default browser")
    args = parser.parse_args(argv)

    if args.with_dashboard:
        t = threading.Thread(target=serve_dashboard, kwargs={"port": args.port, "open_browser": args.open}, daemon=True)
        t.start()

    if args.once:
        out = run_daemon_tick(force_job=args.job)
        print(json.dumps({"status": out.get("status"), "last_heartbeat_utc": out.get("last_heartbeat_utc")}, indent=2))
        return

    print(f"[24/7 Read-Only Daemon] Started (zero keys, zero order code, tick={args.sleep_seconds}s). Ctrl+C to stop.", flush=True)
    try:
        while True:
            run_daemon_tick()
            time.sleep(max(60, int(args.sleep_seconds)))
    except KeyboardInterrupt:
        print("\n[24/7 Read-Only Daemon] Stopped cleanly.")


if __name__ == "__main__":
    main()
