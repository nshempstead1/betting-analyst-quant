"""Zero-Cost ($0) Free Data Collector & Forward-Tape Importer for the Shared Research Lake.

Strictly read-only ($0 spend, 0 paid API credits, 0 trading keys). Consolidates all
free public & already-captured data sources into the shared DuckDB + Parquet lake:
  1. Local historical game & player caches (`NCAAB`, `NFL`, `NBA`, `NHL`, `NFL_PLAYERS`, `MoneyPuck`)
  2. Direct Pinnacle Arcadia forward-tape snapshots (`forward_tape/pinnacle/**/pinnacle_direct_*.json`)
     -> `historical_sportsbook_odds` across all 6 pregame horizons at $0 cost!
  3. Free Bart Torvik Time Machine historical point-in-time NCAAB ratings -> `team_ratings`
  4. Free nflverse historical timestamped weekly injury reports -> `injuries`
  5. Free Public Polymarket US & Kalshi read-only orderbook snapshots -> `exchange_order_book_snapshots`
  6. Free Official NBA timestamped injury PDF reports -> `injuries`
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from research.shared.adapters import (
    BartTorvikAdapter,
    KalshiPublicAdapter,
    MoneyPuckAdapter,
    NflverseAdapter,
    OfficialNbaInjuryAdapter,
    PolymarketUsPublicAdapter,
)
from research.shared.db import DEFAULT_LAKE_ROOT, ResearchDatabase
from research.shared.ingest import DEFAULT_CACHE_DIR, bootstrap_all_local_caches
from research.shared.odds import (
    classify_horizon_bucket,
    decimal_from_american,
    normalize_two_way_novig,
)
from research.shared.schema import ensure_utc, make_game_id, make_record_id


def parse_pinnacle_arcadia_snapshot(
    payload: Mapping[str, Any],
    *,
    is_first_observed_map: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Normalize one Pinnacle Direct Arcadia guest snapshot (`pinnacle_direct_*.json`) into `historical_sportsbook_odds`."""
    sport = str(payload.get("sport") or "").upper().strip()
    if sport not in {"NCAAB", "NBA", "NHL", "NFL", "NCAAF"}:
        return []
    fetched_ts = ensure_utc(payload.get("fetched_utc"), allow_none=True)
    if fetched_ts is None:
        return []
    now_utc = datetime.now(timezone.utc)

    # Map top-level full-game matchups (matchupId -> (away, home, start_ts))
    matchups: dict[int, tuple[str, str, datetime]] = {}
    for m in payload.get("matchups") or []:
        if m.get("type") != "matchup" or m.get("parentId"):
            continue
        parts = m.get("participants") or []
        if len(parts) != 2:
            continue
        home = next((str(p.get("name") or "").strip() for p in parts if str(p.get("alignment") or "").lower() == "home"), "")
        away = next((str(p.get("name") or "").strip() for p in parts if str(p.get("alignment") or "").lower() == "away"), "")
        st = ensure_utc(m.get("startTime"), allow_none=True)
        if not home or not away or st is None:
            continue
        matchups[int(m["id"])] = (away, home, st)

    rows: list[dict[str, Any]] = []
    seen_first = is_first_observed_map if is_first_observed_map is not None else set()
    for mk in payload.get("markets") or []:
        if mk.get("period") != 0 or mk.get("isAlternate") or str(mk.get("status") or "").lower() != "open":
            continue
        mid = mk.get("matchupId")
        if mid is None or int(mid) not in matchups:
            continue
        away, home, start_ts = matchups[int(mid)]
        if fetched_ts >= start_ts:
            continue  # Strictly reject in-game / post-start lines!

        mtype_raw = str(mk.get("type") or "").lower()
        mt = {"moneyline": "ML", "spread": "SPREAD", "total": "TOTAL"}.get(mtype_raw)
        if not mt:
            continue

        prices = mk.get("prices") or []
        if len(prices) != 2:
            continue
        by_des = {str(p.get("designation") or "").lower(): p for p in prices}

        if mt == "TOTAL":
            if "over" not in by_des or "under" not in by_des:
                continue
            a_lbl, b_lbl = "OVER", "UNDER"
            pa, pb = by_des["over"], by_des["under"]
            line = float(pa["points"]) if pa.get("points") is not None else None
        else:
            if "home" not in by_des or "away" not in by_des:
                continue
            a_lbl, b_lbl = "HOME", "AWAY"
            pa, pb = by_des["home"], by_des["away"]
            line = float(pa["points"]) if (mt == "SPREAD" and pa.get("points") is not None) else None

        da = decimal_from_american(pa.get("price"))
        db_o = decimal_from_american(pb.get("price"))
        if not da or not db_o or da <= 1.0 or db_o <= 1.0:
            continue

        gid = make_game_id(sport, start_ts.strftime("%Y-%m-%d"), away, home)
        fk = (gid, mt)
        is_first = fk not in seen_first
        hb = classify_horizon_bucket(start_ts, fetched_ts, is_first_observed=is_first)
        if hb is None:
            continue
        seen_first.add(fk)

        nv = normalize_two_way_novig(da, db_o, method="proportional")
        mins_before = round((start_ts - fetched_ts).total_seconds() / 60.0, 2)
        season = start_ts.year + 1 if (sport in {"NCAAB", "NBA", "NHL"} and start_ts.month >= 9) else start_ts.year

        rows.append(
            {
                "record_id": make_record_id(
                    "historical_sportsbook_odds", gid, "pinnacle", mt, hb, line, fetched_ts.isoformat()
                ),
                "sport": sport,
                "season": season,
                "source": "pinnacle_arcadia_forward_tape",
                "event_ts": start_ts,
                "published_ts": fetched_ts,
                "ingested_ts": now_utc,
                "available_at_ts": fetched_ts,
                "data_version": "v1",
                "quality_flags": ["pinnacle_direct_zero_cost"],
                "game_id": gid,
                "bookmaker": "pinnacle",
                "market_type": mt,
                "horizon_bucket": hb,
                "minutes_before_start": mins_before,
                "line": line,
                "side_a_label": a_lbl,
                "side_b_label": b_lbl,
                "side_a_decimal_odds": da,
                "side_b_decimal_odds": db_o,
                "side_a_novig_prob": nv["prob_a"],
                "side_b_novig_prob": nv["prob_b"],
                "overround": nv["overround"],
                "settlement_rules": "regulation_plus_ot_push_refund",
                "is_closing_line": (hb == "last_valid_pregame_close"),
            }
        )
    return rows


def import_pinnacle_forward_tape_dir(
    db: ResearchDatabase,
    tape_dir: str | Path,
) -> dict[str, Any]:
    """Incrementally import all Pinnacle Direct Arcadia forward-tape JSON snapshots into DuckDB/Parquet."""
    root = Path(tape_dir)
    if not root.exists():
        return {"status": "missing_dir", "dir": str(root), "written": 0}
    files = sorted(root.rglob("pinnacle_direct_*.json"))
    if not files:
        return {"status": "empty", "dir": str(root), "written": 0}

    job_key = f"pinnacle_forward_tape:{root.resolve()}"
    last_wm = db.get_job_watermark(job_key)
    seen_first: set[tuple[str, str]] = set()
    all_rows: list[dict[str, Any]] = []
    processed = 0
    latest_name = last_wm or ""

    for fp in files:
        rel = str(fp.relative_to(root))
        if last_wm and rel <= last_wm:
            continue
        try:
            payload = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        all_rows.extend(parse_pinnacle_arcadia_snapshot(payload, is_first_observed_map=seen_first))
        processed += 1
        if rel > latest_name:
            latest_name = rel

    if not all_rows:
        return {"status": "up_to_date", "files_scanned": len(files), "files_new": processed, "written": 0}

    res = db.write_records("historical_sportsbook_odds", all_rows, refresh_catalog=True)
    db.set_job_watermark(job_key, latest_name, meta={"files_new": processed, "written": res["written"]})
    return {"status": "ok", "files_scanned": len(files), "files_new": processed, "written": res["written"]}


def backfill_barttorvik_timemachine(
    db: ResearchDatabase,
    dates: Sequence[str],
    *,
    season: int = 2027,
    sleep_seconds: float = 0.6,
) -> dict[str, Any]:
    """Free ($0) resumable backfill of Bart Torvik daily point-in-time NCAAB ratings into `team_ratings`."""
    adapter = BartTorvikAdapter()
    cp = db.load_checkpoints()
    done_dates = set((cp.get("jobs") or {}).get(f"bt_tm_dates:{season}", {}).get("meta", {}).get("dates", []))
    total_written = 0
    ok_dates: list[str] = []
    failed: list[str] = []

    for d in dates:
        ds = d[:10]
        if ds in done_dates:
            continue
        try:
            res = adapter.ingest_into_db(db, offline=False, batch_prefix=f"bt_tm_{ds}", as_of_date=ds, season=season)
            total_written += res["writes"].get("team_ratings", {}).get("written", 0)
            ok_dates.append(ds)
            done_dates.add(ds)
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
        except Exception as exc:
            failed.append(f"{ds}:{type(exc).__name__}")

    if ok_dates:
        db.set_job_watermark(
            f"bt_tm_dates:{season}",
            max(done_dates),
            meta={"dates": sorted(done_dates), "last_run_written": total_written},
        )
    return {"season": season, "dates_fetched": len(ok_dates), "written": total_written, "failed": failed}


def run_zero_cost_collection(
    *,
    lake_root: str | Path = DEFAULT_LAKE_ROOT,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    forward_tape_dir: str | Path | None = None,
    enable_network_free_feeds: bool = False,
    bt_dates: Sequence[str] = (),
    nfl_injury_seasons: Sequence[int] = (2024, 2025),
) -> dict[str, Any]:
    """Execute the full $0-cost research lake ingestion & enrichment pipeline."""
    db = ResearchDatabase(lake_root=lake_root, read_only=False)
    report: dict[str, Any] = {"cost_usd": 0.0, "paid_credits_used": 0}

    # 1. Full local historical caches (NCAAB, NFL, NBA, NHL, NFL_PLAYERS)
    boot = bootstrap_all_local_caches(lake_root=lake_root, cache_dir=cache_dir, sports=("NCAAB", "NFL", "NBA", "NHL"))
    report["local_caches"] = boot["results"]

    # 2. Local MoneyPuck xG parquet (if present in cache_dir)
    mp_path = Path(cache_dir) / "moneypuck_nhl_xg.parquet"
    if mp_path.exists():
        report["moneypuck"] = MoneyPuckAdapter().ingest_into_db(db, offline=False, local_parquet=mp_path)

    # 3. Pinnacle Direct Arcadia forward-tape ($0 cost, 0 Odds API credits!)
    if forward_tape_dir:
        report["pinnacle_forward_tape"] = import_pinnacle_forward_tape_dir(db, forward_tape_dir)

    if enable_network_free_feeds:
        # 4. Free Bart Torvik Time Machine point-in-time NCAAB ratings
        if bt_dates:
            report["barttorvik_timemachine"] = backfill_barttorvik_timemachine(db, bt_dates, season=2027)

        # 5. Free nflverse timestamped weekly injuries (replaces hindsight home_qb_id!)
        nfl_inj_out = {}
        nfl_adapter = NflverseAdapter()
        for s in nfl_injury_seasons:
            try:
                nfl_inj_out[str(s)] = nfl_adapter.ingest_into_db(db, offline=False, batch_prefix=f"nflverse_inj_{s}", season=s)
            except Exception as exc:
                nfl_inj_out[str(s)] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        report["nflverse_injuries"] = nfl_inj_out

        # 6. Free public Polymarket US orderbook snapshot (zero keys, strictly read-only)
        try:
            report["polymarket_us_public"] = PolymarketUsPublicAdapter().ingest_into_db(
                db, offline=False, series_id=10470, sport="NCAAB", season=2027, limit=25
            )
        except Exception as exc:
            report["polymarket_us_public"] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}

        # 7. Free official NBA timestamped injury PDF report
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        try:
            report["nba_official_injuries"] = OfficialNbaInjuryAdapter().ingest_into_db(
                db, offline=False, report_date=today_utc, hour_label_et="05PM", season=2027
            )
        except Exception as exc:
            report["nba_official_injuries"] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    report["manifest"] = db.snapshot_manifest()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-cost ($0) research lake data collector (strictly read-only).")
    parser.add_argument("--lake-root", default=str(DEFAULT_LAKE_ROOT))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--forward-tape-dir", default="")
    parser.add_argument("--live-free-feeds", action="store_true", help="Also pull free public network feeds ($0 cost)")
    parser.add_argument("--bt-dates", default="", help="Comma-separated YYYY-MM-DD dates for Bart Torvik Time Machine")
    parser.add_argument("--nfl-injury-seasons", default="2024,2025")
    args = parser.parse_args()

    bt_dates = [d.strip() for d in args.bt_dates.split(",") if d.strip()]
    nfl_seasons = [int(s.strip()) for s in args.nfl_injury_seasons.split(",") if s.strip()]
    out = run_zero_cost_collection(
        lake_root=args.lake_root,
        cache_dir=args.cache_dir,
        forward_tape_dir=args.forward_tape_dir or None,
        enable_network_free_feeds=args.live_free_feeds,
        bt_dates=bt_dates,
        nfl_injury_seasons=nfl_seasons,
    )
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
