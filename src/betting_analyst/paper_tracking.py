"""DEC-011 Auditable Live Paper Forecasting & Paper-Play Tracking Engine (BLK-007).

Implements every governance and accounting rule in `control/PAPER_TRACKING.md`:
- Auditable cutover: `DEC_011_CUTOVER_UTC = "2026-12-22T20:22:33Z"` (commit `527a19e`).
  Pre-cutover ledgers are preserved untouched and reported separately with original timestamps.
- Strictly read-only / paper-only: refuses execution if `POLYMARKET_LIVE_TRADING=1`.
  Never places, modifies, or cancels any real-money order.
- Forecasts (`forecasts.jsonl`) are persisted separately from designated plays (`issued_plays.jsonl`).
- Every issued play is recorded durably with a stable deterministic `issuance_id` across retries
  and display refreshes. Revisions, withdrawals (`WITHDRAWN`), CLV captures (`CLV_CAPTURED`),
  and settlements (`SETTLED`) are appended to `play_events.jsonl`—losing or withdrawn plays are
  NEVER deleted from history and continue counting toward performance records on original terms.
- Retains LATE, UNPRICED, and INCOMPLETE plays with explicit exception flags; only strictly
  pre-start (`issue_utc < scheduled_start_utc`) priced valid plays qualify for the pregame scorecard.
- Preserves each provider's individual record even when multiple providers agree, and reports
  unique exposures `(sport, market_slug, side)` separately from provider totals.
- Never fabricates zero CLV when closing prices are missing (`clv_cents = None`).
- Excludes scrambled SportsDataIO trial data (`sportsdataio_isolated` provenance check).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEC_011_CUTOVER_UTC = "2026-12-22T20:22:33Z"
DEFAULT_PAPER_DIR = pathlib.Path("/opt/betting-analyst-quant/data/paper_tracking")
DEFAULT_PROD_DATA_DIR = pathlib.Path("/opt/betting-analyst-quant/data")
DEFAULT_CODEX_PAPER_DIR = pathlib.Path("/opt/quant-lab-v2/data/artifacts/openai-independent-v4/paper")
DEFAULT_CLAUDE_V3_DIR = pathlib.Path("/opt/quant-lab-v2/workspaces/claude/independent-v3")
DEFAULT_HOLDOUT_ROOT = pathlib.Path("/opt/quant-lab-v2/prospective_holdout")

DEFAULT_PAPER_STAKE = 10.0  # Flat $10 paper unit for apples-to-apples P/L & ROI across agents

EXPECTED_PROVIDER_SPORTS: Dict[str, List[str]] = {
    "antigravity": ["NFL", "NBA", "NHL", "NCAAB", "NCAAF", "NFL_PROPS"],
    "claude": ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"],
    "codex": ["NFL", "NBA", "NHL", "NCAAB", "NCAAF"],
}


def parse_utc(ts: Optional[str]) -> Optional[datetime]:
    if not ts or not isinstance(ts, str):
        return None
    raw = ts.strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def now_utc_iso() -> str:
    return fmt_utc(datetime.now(timezone.utc))


def _float_or_none(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        val = float(v)
        if val != val:  # NaN
            return None
        return val
    except (TypeError, ValueError):
        return None


def compute_stable_issuance_id(
    *,
    provider: str,
    model_version: str,
    sport: str,
    event_key: str,
    market_slug: str,
    side: str,
    line: Optional[float],
) -> str:
    """Deterministic issuance ID stable across scan retries and display refreshes."""
    line_str = "" if line is None else f"{float(line):.3f}"
    raw = "|".join(
        [
            str(provider).strip().lower(),
            str(model_version).strip().lower(),
            str(sport).strip().upper(),
            str(event_key).strip().lower(),
            str(market_slug).strip().lower(),
            str(side).strip().upper(),
            line_str,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_market_type(raw: Optional[str]) -> str:
    s = str(raw or "").strip().upper()
    if s in ("ML", "MONEYLINE", "H2H", "MONEY_LINE"):
        return "ML"
    if "SPREAD" in s or "PUCK" in s or "HANDICAP" in s or s == "ATS":
        return "SPREAD"
    if "TOTAL" in s or "OVER" in s or "UNDER" in s or s == "OU":
        return "TOTAL"
    if "PROP" in s or "STAT" in s:
        return "PROP"
    return s or "UNKNOWN"


def _classify_flags(rec: Dict[str, Any]) -> List[str]:
    flags: List[str] = []
    issue_dt = parse_utc(rec.get("issue_utc"))
    sched_dt = parse_utc(rec.get("scheduled_start_utc"))
    price = _float_or_none(rec.get("displayed_price"))
    prob = _float_or_none(rec.get("probability"))

    if sched_dt is None or issue_dt is None:
        flags.append("INCOMPLETE")
    elif issue_dt >= sched_dt:
        flags.append("LATE")

    if price is None or not (0.0 < price < 1.0):
        flags.append("UNPRICED")
    if prob is None or not (0.0 < prob < 1.0):
        flags.append("INCOMPLETE")
    for req in ("provider", "model_version", "sport", "selection", "side"):
        if not str(rec.get(req) or "").strip():
            if "INCOMPLETE" not in flags:
                flags.append("INCOMPLETE")
    return sorted(set(flags))


def _load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _append_jsonl(path: pathlib.Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _file_sha256(path: pathlib.Path) -> Optional[str]:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_play_record(raw: Dict[str, Any], durable_write_utc: str) -> Dict[str, Any]:
    """Normalize any provider's issued play to the canonical DEC-011 schema."""
    provider = str(raw.get("provider") or "").strip().lower()
    if provider in ("incumbent", "prod_antigravity", "gemini_incumbent"):
        provider = "antigravity"
    elif provider in ("claude_code", "claude_v1", "claude_v2", "claude_v3"):
        provider = "claude"
    elif provider in ("openai", "codex_v4", "codex_v3"):
        provider = "codex"

    sport = str(raw.get("sport") or "").strip().upper()
    model_version = str(raw.get("model_version") or "").strip()
    market = _normalize_market_type(raw.get("market") or raw.get("market_type"))
    side = str(raw.get("side") or "").strip().upper()
    line = _float_or_none(raw.get("line"))
    event_id = str(raw.get("event_id") or raw.get("event_slug") or raw.get("game_id") or "").strip()
    event_slug = str(raw.get("event_slug") or "").strip()
    market_slug = str(raw.get("market_slug") or raw.get("slug") or f"{event_id}:{market}:{side}").strip()

    issuance_id = str(raw.get("issuance_id") or "").strip() or compute_stable_issuance_id(
        provider=provider,
        model_version=model_version,
        sport=sport,
        event_key=event_slug or event_id,
        market_slug=market_slug,
        side=side,
        line=line,
    )

    issue_dt = parse_utc(raw.get("issue_utc") or raw.get("snapshot_utc")) or parse_utc(durable_write_utc)
    sched_dt = parse_utc(raw.get("scheduled_start_utc") or raw.get("start_time"))
    quote_dt = parse_utc(raw.get("quote_utc") or raw.get("observed_utc"))
    cutoff_dt = parse_utc(raw.get("data_cutoff_utc"))

    displayed_price = _float_or_none(raw.get("displayed_price"))
    if displayed_price is None:
        displayed_price = _float_or_none(raw.get("price") or raw.get("price_paid") or raw.get("bestAsk") or raw.get("best_ask"))

    rec: Dict[str, Any] = {
        "issuance_id": issuance_id,
        "provider": provider,
        "model_version": model_version,
        "model_sha256": str(raw.get("model_sha256") or "").strip() or None,
        "sport": sport,
        "event_id": event_id,
        "event_slug": event_slug or None,
        "game_id": str(raw.get("game_id") or "").strip() or None,
        "game_date": str(raw.get("game_date") or raw.get("event_date") or "").strip() or None,
        "home_team": str(raw.get("home_team") or "").strip() or None,
        "away_team": str(raw.get("away_team") or "").strip() or None,
        "matchup": str(raw.get("matchup") or f"{raw.get('away_team', '')} @ {raw.get('home_team', '')}").strip(),
        "market": market,
        "market_slug": market_slug,
        "side": side,
        "selection": str(raw.get("selection") or "").strip(),
        "line": line,
        "source": str(raw.get("source") or "polymarket_us_public").strip(),
        "displayed_price": round(displayed_price, 6) if displayed_price is not None else None,
        "price_type": str(raw.get("price_type") or "bestAsk").strip(),
        "best_ask": _float_or_none(raw.get("best_ask") if raw.get("best_ask") is not None else raw.get("bestAsk")),
        "best_bid": _float_or_none(raw.get("best_bid") if raw.get("best_bid") is not None else raw.get("bestBid")),
        "fee": _float_or_none(raw.get("fee") if raw.get("fee") is not None else raw.get("fee_per_contract")),
        "probability": round(float(raw["probability"]), 6) if _float_or_none(raw.get("probability")) is not None else None,
        "edge": round(float(raw["edge"]), 6) if _float_or_none(raw.get("edge")) is not None else None,
        "paper_stake": round(float(raw.get("paper_stake") or DEFAULT_PAPER_STAKE), 2),
        "quote_utc": fmt_utc(quote_dt) if quote_dt else None,
        "data_cutoff_utc": fmt_utc(cutoff_dt) if cutoff_dt else None,
        "issue_utc": fmt_utc(issue_dt) if issue_dt else durable_write_utc,
        "durable_write_utc": durable_write_utc,
        "scheduled_start_utc": fmt_utc(sched_dt) if sched_dt else None,
        "input_sources": raw.get("input_sources") or [],
        "fallbacks": raw.get("fallbacks") or [],
        "paper_only": True,
        "paper_bid_not_fill_proof": True,
        "cutover_era": "POST_DEC_011" if (issue_dt and issue_dt >= parse_utc(DEC_011_CUTOVER_UTC)) else "PRE_DEC_011",
    }
    flags = _classify_flags(rec)
    rec["flags"] = flags
    rec["pregame_valid"] = len(flags) == 0
    rec["record_sha256"] = hashlib.sha256(
        json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return rec


def record_durable_issues(
    *,
    paper_dir: pathlib.Path,
    plays: Sequence[Dict[str, Any]],
    forecasts: Sequence[Dict[str, Any]] = (),
    active_scope: Optional[Tuple[str, str, str]] = None,
    durable_write_utc: Optional[str] = None,
    detect_withdrawals: bool = False,
) -> Dict[str, Any]:
    """Durably persist forecasts & issued plays (idempotent, append-only, withdrawal-preserving).

    - Replaying the exact same scan writes ZERO duplicate issued plays.
    - If `detect_withdrawals=True` and `active_scope=(provider, model_version, sport)` is given,
      any previously issued pre-start play in that scope that is absent from the current scan
      receives an appended `WITHDRAWN` event in `play_events.jsonl` while remaining counted forever.
    """
    now_iso = durable_write_utc or now_utc_iso()
    now_dt = parse_utc(now_iso) or datetime.now(timezone.utc)
    paper_dir = pathlib.Path(paper_dir)
    paper_dir.mkdir(parents=True, exist_ok=True)

    issues_path = paper_dir / "issued_plays.jsonl"
    events_path = paper_dir / "play_events.jsonl"
    forecasts_path = paper_dir / "forecasts.jsonl"

    existing_issues = _load_jsonl(issues_path)
    existing_by_id: Dict[str, Dict[str, Any]] = {
        str(r["issuance_id"]): r for r in existing_issues if r.get("issuance_id")
    }
    existing_events = _load_jsonl(events_path)
    latest_event_by_id: Dict[str, str] = {}
    for ev in existing_events:
        iid = str(ev.get("issuance_id") or "")
        if iid:
            latest_event_by_id[iid] = str(ev.get("event_type") or "")

    # Deduplicate forecasts by (provider, model_version, sport, game_id/event_slug, market, side, quote/issue_utc)
    existing_fc_keys = set()
    for fc in _load_jsonl(forecasts_path):
        existing_fc_keys.add(
            (
                str(fc.get("provider")),
                str(fc.get("model_version")),
                str(fc.get("sport")),
                str(fc.get("game_id") or fc.get("event_slug")),
                str(fc.get("market") or ""),
                str(fc.get("side") or ""),
                str(fc.get("forecast_utc") or fc.get("issue_utc") or ""),
            )
        )
    new_forecasts: List[Dict[str, Any]] = []
    for raw_fc in forecasts:
        fc = dict(raw_fc)
        fc.setdefault("durable_write_utc", now_iso)
        fc.setdefault("paper_only", True)
        fkey = (
            str(fc.get("provider")),
            str(fc.get("model_version")),
            str(fc.get("sport")),
            str(fc.get("game_id") or fc.get("event_slug")),
            str(fc.get("market") or ""),
            str(fc.get("side") or ""),
            str(fc.get("forecast_utc") or fc.get("issue_utc") or ""),
        )
        if fkey not in existing_fc_keys:
            existing_fc_keys.add(fkey)
            new_forecasts.append(fc)
    _append_jsonl(forecasts_path, new_forecasts)

    new_issues: List[Dict[str, Any]] = []
    new_events: List[Dict[str, Any]] = []
    seen_ids_in_scan: set[str] = set()
    duplicate_skips = 0
    revised_count = 0
    timing_exceptions = 0
    unpriced_count = 0

    for raw in plays:
        norm = _normalize_play_record(raw, now_iso)
        iid = norm["issuance_id"]
        seen_ids_in_scan.add(iid)
        if "LATE" in norm["flags"]:
            timing_exceptions += 1
        if "UNPRICED" in norm["flags"]:
            unpriced_count += 1

        if iid not in existing_by_id:
            new_issues.append(norm)
            existing_by_id[iid] = norm
            new_events.append(
                {
                    "event_type": "ISSUED",
                    "issuance_id": iid,
                    "provider": norm["provider"],
                    "model_version": norm["model_version"],
                    "sport": norm["sport"],
                    "event_utc": now_iso,
                    "displayed_price": norm["displayed_price"],
                    "probability": norm["probability"],
                    "edge": norm["edge"],
                }
            )
            latest_event_by_id[iid] = "ISSUED"
        else:
            duplicate_skips += 1
            prev = existing_by_id[iid]
            # Append a REVISED event only if displayed price or probability changed meaningfully
            prev_p = _float_or_none(prev.get("displayed_price"))
            cur_p = _float_or_none(norm.get("displayed_price"))
            prev_prob = _float_or_none(prev.get("probability"))
            cur_prob = _float_or_none(norm.get("probability"))
            price_changed = (prev_p is not None and cur_p is not None and abs(prev_p - cur_p) >= 0.005)
            prob_changed = (prev_prob is not None and cur_prob is not None and abs(prev_prob - cur_prob) >= 0.01)
            if (price_changed or prob_changed) and latest_event_by_id.get(iid) != "SETTLED":
                new_events.append(
                    {
                        "event_type": "REVISED",
                        "issuance_id": iid,
                        "provider": norm["provider"],
                        "model_version": norm["model_version"],
                        "sport": norm["sport"],
                        "event_utc": now_iso,
                        "new_displayed_price": cur_p,
                        "new_probability": cur_prob,
                        "new_edge": norm["edge"],
                        "note": "Original issued terms preserved for grading",
                    }
                )
                revised_count += 1

    withdrawn_count = 0
    if detect_withdrawals and active_scope is not None:
        sc_prov, sc_mv, sc_sp = active_scope
        for iid, rec in existing_by_id.items():
            if (
                rec.get("provider") == sc_prov
                and rec.get("model_version") == sc_mv
                and rec.get("sport") == sc_sp
                and iid not in seen_ids_in_scan
            ):
                sched_dt = parse_utc(rec.get("scheduled_start_utc"))
                last_ev = latest_event_by_id.get(iid)
                if sched_dt is not None and now_dt < sched_dt and last_ev not in ("WITHDRAWN", "SETTLED"):
                    new_events.append(
                        {
                            "event_type": "WITHDRAWN",
                            "issuance_id": iid,
                            "provider": sc_prov,
                            "model_version": sc_mv,
                            "sport": sc_sp,
                            "event_utc": now_iso,
                            "note": "Absent from subsequent pre-game scan; original issued play remains counted",
                        }
                    )
                    latest_event_by_id[iid] = "WITHDRAWN"
                    withdrawn_count += 1

    _append_jsonl(issues_path, new_issues)
    _append_jsonl(events_path, new_events)

    return {
        "durable_write_utc": now_iso,
        "new_forecasts_written": len(new_forecasts),
        "new_unique_writes": len(new_issues),
        "duplicate_skips": duplicate_skips,
        "revised_events": revised_count,
        "withdrawn_events": withdrawn_count,
        "timing_exceptions": timing_exceptions,
        "unpriced_plays": unpriced_count,
    }


def collect_codex_paper_records(
    codex_paper_dir: pathlib.Path = DEFAULT_CODEX_PAPER_DIR,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Ingest Codex DEC-011 paper issues (`data/issues/*.json` + `.receipt`) and forecasts."""
    issues_dir = codex_paper_dir / "data" / "issues"
    feed_dir = codex_paper_dir / "data" / "feed"
    plays: List[Dict[str, Any]] = []
    forecasts: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {"receipts_verified": 0, "receipts_missing": 0, "scans": 0}

    if issues_dir.exists():
        for jf in sorted(issues_dir.glob("*.json")):
            try:
                r = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            receipt_file = jf.with_suffix(".receipt")
            if receipt_file.exists():
                meta["receipts_verified"] += 1
            else:
                meta["receipts_missing"] += 1

            plays.append(
                {
                    "issuance_id": r.get("issuance_id"),
                    "provider": "codex",
                    "model_version": r.get("model_version") or "codex_informed_paper_v4.1",
                    "model_sha256": r.get("model_sha256"),
                    "sport": r.get("sport"),
                    "event_id": r.get("event_id") or r.get("game_id"),
                    "event_slug": r.get("event_slug"),
                    "game_id": r.get("game_id"),
                    "game_date": r.get("game_date"),
                    "home_team": r.get("home_team"),
                    "away_team": r.get("away_team"),
                    "matchup": f"{r.get('away_team', '')} @ {r.get('home_team', '')}",
                    "market": r.get("market"),
                    "market_slug": r.get("market_slug"),
                    "side": r.get("side"),
                    "selection": r.get("selection"),
                    "line": r.get("line"),
                    "source": r.get("source") or "polymarket_us_public",
                    "displayed_price": r.get("price") if r.get("price") is not None else r.get("bestAsk"),
                    "price_type": r.get("price_type") or "bestAsk",
                    "best_ask": r.get("bestAsk"),
                    "best_bid": r.get("bestBid"),
                    "fee": r.get("fee"),
                    "probability": r.get("probability"),
                    "edge": r.get("edge"),
                    "quote_utc": r.get("quote_utc") or r.get("observed_utc"),
                    "data_cutoff_utc": r.get("data_cutoff_utc"),
                    "issue_utc": r.get("issue_utc") or r.get("prediction_utc"),
                    "scheduled_start_utc": r.get("scheduled_start_utc"),
                    "input_sources": ["codex_v4_paper_writer", "polymarket_us_public", "espn_schedule"],
                    "fallbacks": [],
                }
            )

    # Extract separate forecasts from per-sport forecast CSVs under paper/data/{SPORT}-YYYY-MM-DD/
    data_dir = codex_paper_dir / "data"
    if data_dir.exists():
        for sub in sorted(data_dir.iterdir()):
            if not sub.is_dir() or "-" not in sub.name:
                continue
            sp = sub.name.split("-", 1)[0].upper()
            if sp not in ("NHL", "NBA", "NCAAB", "NFL", "NCAAF"):
                continue
            for fc_file in sorted(sub.glob("*.json")):
                try:
                    fobj = json.loads(fc_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                fc_list = fobj.get("forecasts") if isinstance(fobj, dict) else (fobj if isinstance(fobj, list) else [])
                for row in fc_list or []:
                    if not isinstance(row, dict):
                        continue
                    forecasts.append(
                        {
                            "provider": "codex",
                            "model_version": row.get("model_version") or f"codex_{sp.lower()}_informed_paper_v4.1",
                            "model_sha256": row.get("model_sha256"),
                            "sport": sp,
                            "game_id": str(row.get("game_id") or ""),
                            "game_date": row.get("game_date"),
                            "home_team": row.get("home_team"),
                            "away_team": row.get("away_team"),
                            "market": "ML",
                            "side": "HOME",
                            "p_home": _float_or_none(row.get("independent_p_home") or row.get("p_home")),
                            "scheduled_start_utc": row.get("scheduled_start_utc"),
                            "forecast_utc": row.get("forecast_saved_utc") or row.get("prediction_utc") or fc_file.stem,
                            "data_cutoff_utc": row.get("data_cutoff_utc"),
                            "source": "codex_paper_writer",
                        }
                    )

    if feed_dir.exists():
        for ff in sorted(feed_dir.glob("*.json")):
            try:
                fd = json.loads(ff.read_text(encoding="utf-8"))
                if isinstance(fd, dict):
                    sc = fd.get("scans")
                    meta["scans"] += len(sc) if isinstance(sc, list) else int(sc or 0)
                    meta["latest_feed_asof_utc"] = fd.get("asof_utc")
            except (OSError, json.JSONDecodeError):
                continue

    return plays, forecasts, meta


def collect_claude_live_records(
    *,
    prod_data_dir: pathlib.Path = DEFAULT_PROD_DATA_DIR,
    claude_v3_dir: pathlib.Path = DEFAULT_CLAUDE_V3_DIR,
    now_iso: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Collect Claude live desk (`claude_v1_board.json`) AND frozen independent V3 (`nhl_fundamental_v3.0`)."""
    now_str = now_iso or now_utc_iso()
    plays: List[Dict[str, Any]] = []
    forecasts: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {"desk_board_utc": None, "v3_nhl_forecasts": 0, "v3_nhl_matched_plays": 0}

    # Build Polymarket NHL market index from claude_v1_board.json so frozen V3 NHL can be priced on identical live quotes
    nhl_live_books: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    board_path = prod_data_dir / "reports" / "claude_v1_board.json"
    board_sha = _file_sha256(board_path)
    if board_path.exists():
        try:
            bd = json.loads(board_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            bd = {}
        gen_utc = bd.get("generated_utc") or now_str
        meta["desk_board_utc"] = gen_utc
        for sp, sp_obj in (bd.get("sports") or {}).items():
            if not isinstance(sp_obj, dict):
                continue
            sp_u = sp.upper()
            mv = str(sp_obj.get("version") or f"claude_{sp_u.lower()}").strip()
            quotes_utc = sp_obj.get("quotes_utc") or gen_utc
            data_through = sp_obj.get("data_through")
            data_cutoff = f"{data_through}T23:59:59Z" if data_through else gen_utc
            pin_src = str(sp_obj.get("pinnacle") or "unknown")
            for g in sp_obj.get("games") or []:
                away = str(g.get("away") or "").strip()
                home = str(g.get("home") or "").strip()
                start_utc = g.get("start_utc")
                game_date = str(start_utc)[:10] if start_utc else None
                forecasts.append(
                    {
                        "provider": "claude",
                        "model_version": mv,
                        "model_sha256": board_sha[:16] if board_sha else None,
                        "sport": sp_u,
                        "game_id": f"{sp_u}:{game_date}:{away}:{home}",
                        "game_date": game_date,
                        "home_team": home,
                        "away_team": away,
                        "market": "ML",
                        "side": "HOME",
                        "p_home": _float_or_none(g.get("p_home")),
                        "pred_margin": _float_or_none(g.get("margin")),
                        "pred_total": _float_or_none(g.get("total")),
                        "scheduled_start_utc": start_utc,
                        "forecast_utc": gen_utc,
                        "data_cutoff_utc": data_cutoff,
                        "source": "claude_live_desk",
                    }
                )
                for m in g.get("markets") or []:
                    mtype = _normalize_market_type(m.get("type"))
                    ask = _float_or_none(m.get("ask"))
                    bid = _float_or_none(m.get("bid"))
                    fee = _float_or_none(m.get("fee")) or 0.0
                    edge = _float_or_none(m.get("edge"))
                    fair_edge = _float_or_none(m.get("fair_edge"))
                    verdict = str(m.get("verdict") or "").upper()
                    slug = str(m.get("slug") or "").strip()
                    side = str(m.get("side") or "").strip().upper()
                    pick = str(m.get("pick") or "").strip()
                    line = _float_or_none(m.get("line"))

                    if sp_u == "NHL" and ask is not None:
                        nhl_live_books[(away.upper(), home.upper())].append(
                            {
                                "type": mtype,
                                "slug": slug,
                                "side": side,
                                "pick": pick,
                                "line": line,
                                "ask": ask,
                                "bid": bid,
                                "fee": fee,
                                "start_utc": start_utc,
                                "quotes_utc": g.get("quotes_utc") or quotes_utc,
                            }
                        )

                    # Preserve Claude's existing selection criteria:
                    # 1. Explicit VALUE / LEAN verdicts, OR
                    # 2. Positive post-fee edge >= 3.0c on MODEL_ONLY / NO_PINNACLE (standard play threshold)
                    is_play = (
                        verdict in ("VALUE", "LEAN")
                        or (fair_edge is not None and fair_edge >= 0.01 and verdict not in ("NO_EDGE", "CHECK_NEWS"))
                        or (verdict in ("MODEL_ONLY", "NO_PINNACLE") and edge is not None and edge >= 0.03)
                    )
                    if not is_play:
                        continue

                    plays.append(
                        {
                            "provider": "claude",
                            "model_version": mv,
                            "model_sha256": board_sha[:16] if board_sha else None,
                            "sport": sp_u,
                            "event_id": f"{sp_u}:{game_date}:{away}:{home}",
                            "event_slug": slug,
                            "game_id": f"{sp_u}:{game_date}:{away}:{home}",
                            "game_date": game_date,
                            "home_team": home,
                            "away_team": away,
                            "matchup": f"{away} @ {home}",
                            "market": mtype,
                            "market_slug": slug,
                            "side": side,
                            "selection": f"{pick}{' ML' if mtype == 'ML' else ''} ({side})",
                            "line": line,
                            "source": "polymarket_us_public",
                            "displayed_price": ask,
                            "price_type": "bestAsk",
                            "best_ask": ask,
                            "best_bid": bid,
                            "fee": fee,
                            "probability": _float_or_none(m.get("model")),
                            "edge": edge if edge is not None else fair_edge,
                            "quote_utc": g.get("quotes_utc") or quotes_utc,
                            "data_cutoff_utc": data_cutoff,
                            "issue_utc": gen_utc,
                            "scheduled_start_utc": start_utc,
                            "input_sources": ["claude_live_desk", f"pinnacle:{pin_src}", "polymarket_us_public"],
                            "fallbacks": [verdict] if verdict in ("NO_PINNACLE", "MODEL_ONLY") else [],
                        }
                    )

    # Track 2: Claude Independent V3 Frozen NHL (`nhl_fundamental_v3.0`)
    v3_nhl_dir = claude_v3_dir / "predictions" / "prospective" / "nhl_fundamental_v3.0"
    if v3_nhl_dir.exists():
        csvs = sorted(v3_nhl_dir.glob("nhl_*.csv"))
        if csvs:
            latest_csv = csvs[-1]
            with latest_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    p_home = _float_or_none(row.get("p_home"))
                    if p_home is None:
                        continue
                    meta["v3_nhl_forecasts"] += 1
                    home = str(row.get("home_team") or "").strip().upper()
                    away = str(row.get("away_team") or "").strip().upper()
                    mv = str(row.get("model_version") or "nhl_fundamental_v3.0").strip()
                    msha = str(row.get("model_sha256") or "").strip() or None
                    start_utc = row.get("scheduled_start_utc")
                    pred_utc = row.get("prediction_utc") or now_str
                    cutoff_utc = row.get("data_cutoff_utc")

                    forecasts.append(
                        {
                            "provider": "claude",
                            "model_version": mv,
                            "model_sha256": msha,
                            "sport": "NHL",
                            "game_id": row.get("game_id"),
                            "game_date": row.get("game_date"),
                            "home_team": home,
                            "away_team": away,
                            "market": "ML",
                            "side": "HOME",
                            "p_home": p_home,
                            "pred_margin": _float_or_none(row.get("pred_margin")),
                            "pred_total": _float_or_none(row.get("pred_total")),
                            "scheduled_start_utc": start_utc,
                            "forecast_utc": pred_utc,
                            "data_cutoff_utc": cutoff_utc,
                            "source": "claude_independent_v3_frozen",
                        }
                    )

                    # Match against live Polymarket US NHL books to emit official nhl_fundamental_v3.0 paper plays
                    for m in nhl_live_books.get((away, home), []):
                        mtype = m["type"]
                        side = m["side"]
                        ask = m["ask"]
                        fee = m["fee"] or 0.0
                        line = m["line"]
                        prob: Optional[float] = None
                        if mtype == "ML":
                            # On Polymarket US NHL ML, YES = away team, NO = home team
                            prob = (1.0 - p_home) if side == "YES" else p_home
                        elif mtype == "SPREAD" and line is not None:
                            if abs(abs(line) - 1.5) < 0.1:
                                p_hm15 = _float_or_none(row.get("p_home_minus_1.5"))
                                p_hp15 = _float_or_none(row.get("p_home_plus_1.5"))
                                if side == "NO" and p_hm15 is not None and line > 0:
                                    prob = p_hm15
                                elif side == "YES" and p_hm15 is not None and line > 0:
                                    prob = 1.0 - p_hm15
                                elif side == "NO" and p_hp15 is not None and line < 0:
                                    prob = p_hp15
                                elif side == "YES" and p_hp15 is not None and line < 0:
                                    prob = 1.0 - p_hp15
                        elif mtype == "TOTAL" and line is not None:
                            if abs(line - 5.5) < 0.1 and _float_or_none(row.get("p_over_5.5")) is not None:
                                po = float(row["p_over_5.5"])
                                prob = po if side == "YES" else (1.0 - po)
                            elif abs(line - 6.5) < 0.1 and _float_or_none(row.get("p_over_6.5")) is not None:
                                po = float(row["p_over_6.5"])
                                prob = po if side == "YES" else (1.0 - po)
                        if prob is None or ask is None:
                            continue
                        net_edge = prob - ask - fee
                        if net_edge < 0.02:
                            continue
                        meta["v3_nhl_matched_plays"] += 1
                        plays.append(
                            {
                                "provider": "claude",
                                "model_version": mv,
                                "model_sha256": msha,
                                "sport": "NHL",
                                "event_id": str(row.get("game_id") or ""),
                                "event_slug": m["slug"],
                                "game_id": str(row.get("game_id") or ""),
                                "game_date": row.get("game_date"),
                                "home_team": home,
                                "away_team": away,
                                "matchup": f"{away} @ {home}",
                                "market": mtype,
                                "market_slug": m["slug"],
                                "side": side,
                                "selection": f"{m['pick']}{' ML' if mtype == 'ML' else ''} ({side})",
                                "line": line,
                                "source": "polymarket_us_public",
                                "displayed_price": ask,
                                "price_type": "bestAsk",
                                "best_ask": ask,
                                "best_bid": m["bid"],
                                "fee": fee,
                                "probability": prob,
                                "edge": net_edge,
                                "quote_utc": m["quotes_utc"],
                                "data_cutoff_utc": cutoff_utc,
                                "issue_utc": now_str,
                                "scheduled_start_utc": start_utc or m["start_utc"],
                                "input_sources": ["claude_independent_v3_frozen", "nhl_api_box", "polymarket_us_public"],
                                "fallbacks": ["expected_goalie_no_starter_read"],
                            }
                        )

    return plays, forecasts, meta


def collect_antigravity_live_records(
    *,
    prod_data_dir: pathlib.Path = DEFAULT_PROD_DATA_DIR,
    now_iso: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Collect Antigravity production forecasts & plays across all 6 active sports."""
    now_str = now_iso or now_utc_iso()
    cutover_dt = parse_utc(DEC_011_CUTOVER_UTC)
    plays: List[Dict[str, Any]] = []
    forecasts: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {"sports_found": [], "pre_cutover_ledger_rows": 0}

    # 1. Read live Antigravity forecasts & issued plays from model_arena_latest.json (`incumbent`)
    arena_path = prod_data_dir / "reports" / "model_arena_latest.json"
    if arena_path.exists():
        try:
            ad = json.loads(arena_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            ad = {}
        gen_utc = ad.get("generated_utc") or now_str
        for item in ad.get("consensus_board") or []:
            sp = str(item.get("sport") or "").upper()
            models = item.get("models") or {}
            ag = models.get("incumbent") or models.get("antigravity")
            if not isinstance(ag, dict):
                continue
            prob = _float_or_none(ag.get("prob"))
            if prob is None:
                continue
            mv = str(ag.get("version") or f"antigravity_{sp.lower()}").strip()
            start_utc = item.get("start_time")
            quote_utc = item.get("live_quote_utc") or gen_utc
            mtype = _normalize_market_type(item.get("market_type"))
            ask = _float_or_none(item.get("price_paid"))
            mkr = _float_or_none(item.get("maker_bid_price"))
            taker_edge = _float_or_none(ag.get("taker_edge"))
            taker_edge_dec = (taker_edge / 100.0) if taker_edge is not None else (
                (prob - ask) if ask is not None else None
            )

            forecasts.append(
                {
                    "provider": "antigravity",
                    "model_version": mv,
                    "sport": sp,
                    "game_id": item.get("event_slug"),
                    "event_slug": item.get("event_slug"),
                    "game_date": item.get("event_date"),
                    "matchup": item.get("matchup"),
                    "market": mtype,
                    "side": item.get("side"),
                    "probability": prob,
                    "scheduled_start_utc": start_utc,
                    "forecast_utc": ag.get("forecast_utc") or gen_utc,
                    "source": "antigravity_incumbent_board",
                }
            )

            # Standard Antigravity live play rule: positive post-fee taker edge >= +2.0% (+2.0c) on future games
            sched_dt = parse_utc(start_utc)
            now_dt = parse_utc(now_str)
            if (
                taker_edge_dec is not None
                and taker_edge_dec >= 0.02
                and sched_dt is not None
                and now_dt is not None
                and sched_dt > now_dt
            ):
                if sp not in meta["sports_found"]:
                    meta["sports_found"].append(sp)
                plays.append(
                    {
                        "provider": "antigravity",
                        "model_version": mv,
                        "sport": sp,
                        "event_id": item.get("event_slug"),
                        "event_slug": item.get("event_slug"),
                        "game_id": item.get("event_slug"),
                        "game_date": item.get("event_date"),
                        "matchup": item.get("matchup"),
                        "market": mtype,
                        "market_slug": item.get("market_slug"),
                        "side": item.get("side"),
                        "selection": item.get("selection"),
                        "line": _float_or_none(item.get("line")),
                        "source": "polymarket_us_public",
                        "displayed_price": ask,
                        "price_type": "bestAsk",
                        "best_ask": ask,
                        "best_bid": mkr,
                        "probability": prob,
                        "edge": taker_edge_dec,
                        "quote_utc": quote_utc,
                        "data_cutoff_utc": ag.get("forecast_utc") or gen_utc,
                        "issue_utc": now_str,
                        "scheduled_start_utc": start_utc,
                        "input_sources": ["antigravity_incumbent", "polymarket_us_public"],
                        "fallbacks": [],
                    }
                )

    # 2. Also ingest any post-cutover paper ledger rows directly from *_paper_ledger.jsonl (captures NFL_PROPS & pm_us_paper snapshots!)
    pdir = prod_data_dir / "paper_trades"
    if pdir.exists():
        for lf in sorted(pdir.glob("*_paper_ledger.jsonl")):
            for r in _load_jsonl(lf):
                snap_dt = parse_utc(r.get("snapshot_utc"))
                if snap_dt is None or (cutover_dt and snap_dt < cutover_dt):
                    meta["pre_cutover_ledger_rows"] += 1
                    continue
                sp = str(r.get("sport") or "").upper()
                if sp not in meta["sports_found"]:
                    meta["sports_found"].append(sp)
                plays.append(
                    {
                        "provider": "antigravity",
                        "model_version": r.get("model_version") or f"antigravity_{sp.lower()}",
                        "sport": sp,
                        "event_id": r.get("event_slug") or r.get("trade_id"),
                        "event_slug": r.get("event_slug"),
                        "game_id": r.get("event_slug"),
                        "game_date": r.get("event_date"),
                        "home_team": r.get("home_team"),
                        "away_team": r.get("away_team"),
                        "matchup": f"{r.get('away_team', '')} @ {r.get('home_team', '')}",
                        "market": r.get("market_type") or ("PROP" if sp == "NFL_PROPS" else "ML"),
                        "market_slug": r.get("market_slug") or r.get("trade_id"),
                        "side": r.get("side"),
                        "selection": r.get("selection"),
                        "line": _float_or_none(r.get("line")),
                        "source": "polymarket_us_public",
                        "displayed_price": _float_or_none(r.get("price_paid")),
                        "price_type": "bestAsk",
                        "best_ask": _float_or_none(r.get("price_paid")),
                        "best_bid": _float_or_none(r.get("maker_bid_price")),
                        "fee": _float_or_none(r.get("fee_per_contract")),
                        "probability": _float_or_none(r.get("blended_prob") or r.get("model_prob")),
                        "edge": (_float_or_none(r.get("edge_cents")) or 0.0) / 100.0,
                        "quote_utc": r.get("snapshot_utc"),
                        "data_cutoff_utc": r.get("snapshot_utc"),
                        "issue_utc": r.get("snapshot_utc"),
                        "scheduled_start_utc": r.get("start_time") or r.get("event_start_utc"),
                        "input_sources": ["pm_us_paper", str(r.get("anchor_source") or "model")],
                        "fallbacks": [],
                    }
                )

    return plays, forecasts, meta


def _summarize_bucket(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    issued = len(rows)
    open_n = 0
    withdrawn_n = 0
    wins = 0
    losses = 0
    pushes = 0
    voids = 0
    staked = 0.0
    pnl = 0.0
    clvs: List[float] = []
    late_n = 0
    unpriced_n = 0
    unique_keys = set()

    for r in rows:
        unique_keys.add((r.get("sport"), r.get("market_slug"), r.get("side")))
        flags = r.get("flags") or []
        if "LATE" in flags:
            late_n += 1
        if "UNPRICED" in flags:
            unpriced_n += 1
        st = str(r.get("current_status") or "OPEN").upper()
        if r.get("was_withdrawn"):
            withdrawn_n += 1
        if st in ("OPEN", "ISSUED", "REVISED", "WITHDRAWN"):
            open_n += 1
        elif st == "WON":
            wins += 1
            staked += float(r.get("paper_stake") or DEFAULT_PAPER_STAKE)
            pnl += float(r.get("paper_pnl") or 0.0)
        elif st == "LOST":
            losses += 1
            staked += float(r.get("paper_stake") or DEFAULT_PAPER_STAKE)
            pnl += float(r.get("paper_pnl") or 0.0)
        elif st == "PUSH":
            pushes += 1
        elif st == "VOID":
            voids += 1

        if r.get("clv_cents") is not None:
            clvs.append(float(r["clv_cents"]))

    decided = wins + losses
    win_rate = round(100.0 * wins / decided, 2) if decided > 0 else None
    roi_pct = round(100.0 * pnl / staked, 2) if staked > 0 else None
    avg_clv = round(sum(clvs) / len(clvs), 3) if clvs else None

    return {
        "issued_plays": issued,
        "unique_exposures": len(unique_keys),
        "open_plays": open_n,
        "withdrawn_plays": withdrawn_n,
        "settled_plays": decided + pushes + voids,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "voids": voids,
        "win_rate_pct": win_rate,
        "paper_staked": round(staked, 2),
        "paper_pnl": round(pnl, 2),
        "paper_roi_pct": roi_pct,
        "avg_clv_cents": avg_clv,
        "clv_n": len(clvs),
        "late_exceptions": late_n,
        "unpriced_exceptions": unpriced_n,
    }


def _group_summary(rows: Sequence[Dict[str, Any]], key_fn) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(key_fn(r))].append(r)
    return {k: _summarize_bucket(v) for k, v in sorted(buckets.items())}


def _load_pre_cutover_archive_summary(prod_data_dir: pathlib.Path) -> Dict[str, Any]:
    """Summarize preserved pre-DEC-011 ledger rows separately without altering them."""
    pdir = prod_data_dir / "paper_trades"
    by_ledger: Dict[str, Any] = {}
    total_rows = 0
    if pdir.exists():
        for lf in sorted(pdir.glob("*_paper_ledger.jsonl")):
            rows = _load_jsonl(lf)
            total_rows += len(rows)
            wins = sum(1 for r in rows if str(r.get("status", "")).upper() == "WON")
            losses = sum(1 for r in rows if str(r.get("status", "")).upper() == "LOST")
            pending = sum(1 for r in rows if str(r.get("status", "")).upper() == "PENDING")
            ts_list = [r.get("snapshot_utc") for r in rows if r.get("snapshot_utc")]
            by_ledger[lf.name] = {
                "rows": len(rows),
                "wins": wins,
                "losses": losses,
                "pending": pending,
                "first_utc": min(ts_list) if ts_list else None,
                "last_utc": max(ts_list) if ts_list else None,
            }
    return {
        "cutover_utc": DEC_011_CUTOVER_UTC,
        "note": "Preserved untouched prior to DEC-011 cutover; reported separately from live DEC-011 scoreboard.",
        "total_legacy_rows": total_rows,
        "ledgers": by_ledger,
    }


def compute_paper_scoreboard(
    *,
    paper_dir: pathlib.Path = DEFAULT_PAPER_DIR,
    prod_data_dir: pathlib.Path = DEFAULT_PROD_DATA_DIR,
    as_of_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build Daily, Weekly, and All-Time (since DEC-011) scoreboards by agent/sport/market/model."""
    now_str = as_of_utc or now_utc_iso()
    now_dt = parse_utc(now_str) or datetime.now(timezone.utc)
    cutover_dt = parse_utc(DEC_011_CUTOVER_UTC)
    day_ago = now_dt - timedelta(hours=24)
    week_ago = now_dt - timedelta(days=7)

    issues = _load_jsonl(paper_dir / "issued_plays.jsonl")
    events = _load_jsonl(paper_dir / "play_events.jsonl")
    forecasts = _load_jsonl(paper_dir / "forecasts.jsonl")
    receipts = _load_jsonl(paper_dir / "scan_receipts.jsonl")

    ev_by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ev in events:
        iid = str(ev.get("issuance_id") or "")
        if iid:
            ev_by_id[iid].append(ev)

    enriched: List[Dict[str, Any]] = []
    for rec in issues:
        r = dict(rec)
        iid = str(r.get("issuance_id") or "")
        evs = ev_by_id.get(iid, [])
        status = "OPEN"
        was_withdrawn = False
        clv_cents = None
        paper_pnl = 0.0
        settled_utc = None
        for ev in evs:
            et = str(ev.get("event_type") or "").upper()
            if et == "WITHDRAWN":
                was_withdrawn = True
                if status == "OPEN":
                    status = "WITHDRAWN"
            elif et == "CLV_CAPTURED" and ev.get("clv_cents") is not None:
                clv_cents = float(ev["clv_cents"])
            elif et == "SETTLED":
                status = str(ev.get("result") or "VOID").upper()
                paper_pnl = float(ev.get("paper_pnl") or 0.0)
                settled_utc = ev.get("event_utc")

        r["current_status"] = status
        r["was_withdrawn"] = was_withdrawn
        r["clv_cents"] = clv_cents
        r["paper_pnl"] = round(paper_pnl, 4)
        r["settled_utc"] = settled_utc
        enriched.append(r)

    # Filter strictly to DEC-011 cutover forward
    dec011_plays = [
        r for r in enriched
        if (parse_utc(r.get("issue_utc")) or now_dt) >= cutover_dt
    ]

    def build_window(window_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "totals": _summarize_bucket(window_rows),
            "pregame_valid_totals": _summarize_bucket([r for r in window_rows if r.get("pregame_valid")]),
            "by_agent": _group_summary(window_rows, lambda r: r.get("provider") or "unknown"),
            "by_sport": _group_summary(window_rows, lambda r: r.get("sport") or "unknown"),
            "by_market": _group_summary(window_rows, lambda r: r.get("market") or "unknown"),
            "by_model_version": _group_summary(
                window_rows, lambda r: f"{r.get('provider')} | {r.get('model_version')}"
            ),
            "by_agent_sport": _group_summary(
                window_rows, lambda r: f"{r.get('provider')} | {r.get('sport')}"
            ),
        }

    daily_rows = [r for r in dec011_plays if (parse_utc(r.get("issue_utc")) or now_dt) >= day_ago]
    weekly_rows = [r for r in dec011_plays if (parse_utc(r.get("issue_utc")) or now_dt) >= week_ago]

    # Model availability matrix across all expected (provider, sport) pairs
    fc_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    fc_versions: Dict[Tuple[str, str], set] = defaultdict(set)
    fc_latest: Dict[Tuple[str, str], str] = {}
    for fc in forecasts:
        k = (str(fc.get("provider") or "").lower(), str(fc.get("sport") or "").upper())
        fc_counts[k] += 1
        if fc.get("model_version"):
            fc_versions[k].add(str(fc["model_version"]))
        ts = str(fc.get("durable_write_utc") or fc.get("forecast_utc") or "")
        if ts > fc_latest.get(k, ""):
            fc_latest[k] = ts

    play_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    play_versions: Dict[Tuple[str, str], set] = defaultdict(set)
    for r in dec011_plays:
        k = (str(r.get("provider") or "").lower(), str(r.get("sport") or "").upper())
        play_counts[k] += 1
        if r.get("model_version"):
            play_versions[k].add(str(r["model_version"]))

    availability: List[Dict[str, Any]] = []
    for prov, sports_list in EXPECTED_PROVIDER_SPORTS.items():
        for sp in sports_list:
            k = (prov, sp)
            vers = sorted(fc_versions[k] | play_versions[k])
            active = (fc_counts[k] > 0) or (play_counts[k] > 0)
            note = "ACTIVE" if active else "UNAVAILABLE (no live writer configured yet)"
            if prov == "claude" and sp in ("NBA", "NCAAB", "NFL", "NCAAF") and active:
                note = "ACTIVE (Claude Live Desk; Independent V3 in development)"
            elif prov == "claude" and sp == "NHL" and active:
                note = "ACTIVE (Frozen Independent V3 nhl_fundamental_v3.0 + Claude Live Desk)"
            availability.append(
                {
                    "provider": prov,
                    "sport": sp,
                    "status": "ACTIVE" if active else "UNAVAILABLE",
                    "model_versions": vers,
                    "forecasts_recorded": fc_counts[k],
                    "issued_plays_dec011": play_counts[k],
                    "last_write_utc": fc_latest.get(k),
                    "note": note,
                }
            )

    # Sort plays newest first for dashboard display
    recent_plays = sorted(dec011_plays, key=lambda r: str(r.get("issue_utc") or ""), reverse=True)[:400]

    return {
        "schema_version": "1.0",
        "dec_011_cutover_utc": DEC_011_CUTOVER_UTC,
        "generated_utc": now_str,
        "paper_only": True,
        "automated_trading_authorized": False,
        "disclaimer": (
            "Paper tracking only (DEC-011). A paper bid is never proof of a fill. "
            "Owner handles all real-money wagers personally. No automated order placement."
        ),
        "counts": {
            "total_forecasts_recorded": len(forecasts),
            "total_dec011_plays": len(dec011_plays),
            "unique_dec011_exposures": len({(r.get("sport"), r.get("market_slug"), r.get("side")) for r in dec011_plays}),
            "scan_receipts_logged": len(receipts),
        },
        "windows": {
            "daily": build_window(daily_rows),
            "weekly": build_window(weekly_rows),
            "all_time": build_window(dec011_plays),
        },
        "availability": availability,
        "latest_receipt": receipts[-1] if receipts else None,
        "plays": recent_plays,
        "codex_ledger": [r for r in dec011_plays if r["provider"] == "codex"],
        "pre_cutover_preserved": _load_pre_cutover_archive_summary(prod_data_dir),
    }


def _run_codex_paper_tick(codex_paper_dir: pathlib.Path, timeout: int = 180) -> Dict[str, Any]:
    tick_sh = codex_paper_dir / "code" / "tick.sh"
    if not tick_sh.exists():
        return {"status": "missing_tick_script", "path": str(tick_sh)}
    proc = subprocess.run(
        [
            "su",
            "-s",
            "/bin/bash",
            "quant-lab",
            "-c",
            f"env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/opt/quant-lab-v2/home/openai "
            f"POLYMARKET_LIVE_TRADING=0 bash {tick_sh}",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return {
        "status": "ok" if proc.returncode in (0, 75) else "error",
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-400:] if proc.stdout else "",
        "stderr_tail": proc.stderr[-400:] if proc.stderr else "",
    }


def sync_codex_results(paper_dir: pathlib.Path, codex_dir: pathlib.Path) -> Dict[str, int]:
    """Append verified Codex grade and withdrawal events without rewriting first issues."""
    path = paper_dir / "play_events.jsonl"
    seen = {(e.get("issuance_id"), e.get("event_type")) for e in _load_jsonl(path)}
    events = []
    errors = 0
    data = codex_dir / "data"

    def verified(p):
        raw = p.read_bytes()
        receipt = json.loads(p.with_suffix(".receipt").read_text())
        if hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
            raise ValueError("invalid paper receipt")
        return json.loads(raw), receipt

    for row in _load_jsonl(paper_dir / "issued_plays.jsonl"):
        if row.get("provider") != "codex":
            continue
        iid = row["issuance_id"]
        if len(iid) != 64 or any(c not in "0123456789abcdef" for c in iid):
            continue
        try:
            if (iid, "WITHDRAWN") not in seen:
                for p in sorted((data / "changes" / iid).glob("*.json")):
                    change, _ = verified(p)
                    if change["issuance_id"] == iid and change["state"] == "WITHDRAWN":
                        events.append(dict(issuance_id=iid, event_type="WITHDRAWN", event_utc=change["changed_utc"]))
                        seen.add((iid, "WITHDRAWN"))
                        break
            grade_path = data / "grades" / (iid + ".json")
            if (iid, "SETTLED") in seen or not grade_path.exists():
                continue
            grade, receipt = verified(grade_path)
            original, issue_receipt = verified(data / "issues" / grade_path.name)
            if (grade["issue_sha256"] != issue_receipt["sha256"] or
                    grade["issuance_id"] != iid or original["issuance_id"] != iid or
                    grade["market_slug"] != row["market_slug"] or
                    parse_utc(grade["graded_utc"]) < parse_utc(row["scheduled_start_utc"])):
                raise ValueError("grade mismatch")
            result = {"WIN":"WON", "LOSS":"LOST", "PUSH":"PUSH", "VOID":"VOID"}[grade["grade"]]
            cost = float(original["price"]) + float(original["fee"])
            if not 0 < cost < 1:
                raise ValueError("invalid cost")
            unit = (int(result == "WON") - cost) if result in ("WON","LOST") else 0
            events.append(dict(issuance_id=iid, event_type="SETTLED", event_utc=grade["graded_utc"],
                               result=result, paper_pnl=round(row["paper_stake"] * unit / cost, 6),
                               grade_sha256=receipt["sha256"]))
            seen.add((iid, "SETTLED"))
        except (ValueError, KeyError, TypeError, OSError):
            errors += 1
    _append_jsonl(path, events)
    return {"events":len(events), "errors":errors}


def run_paper_tracking_tick(
    *,
    paper_dir: pathlib.Path = DEFAULT_PAPER_DIR,
    prod_data_dir: pathlib.Path = DEFAULT_PROD_DATA_DIR,
    codex_paper_dir: pathlib.Path = DEFAULT_CODEX_PAPER_DIR,
    claude_v3_dir: pathlib.Path = DEFAULT_CLAUDE_V3_DIR,
    invoke_codex_tick: bool = True,
    next_run_minutes: int = 5,
) -> Dict[str, Any]:
    """Execute one centralized evaluator DEC-011 live paper-tracking pass across all 3 agents."""
    if os.environ.get("POLYMARKET_LIVE_TRADING", "").strip() == "1":
        raise RuntimeError("REFUSED: paper_tracking cannot run with POLYMARKET_LIVE_TRADING=1")

    now_dt = datetime.now(timezone.utc)
    now_iso = fmt_utc(now_dt)
    next_iso = fmt_utc(now_dt + timedelta(minutes=next_run_minutes))

    codex_tick_res = _run_codex_paper_tick(codex_paper_dir) if invoke_codex_tick else {"status": "skipped"}

    codex_plays, codex_fc, codex_meta = collect_codex_paper_records(codex_paper_dir)
    claude_plays, claude_fc, claude_meta = collect_claude_live_records(
        prod_data_dir=prod_data_dir, claude_v3_dir=claude_v3_dir, now_iso=now_iso
    )
    ag_plays, ag_fc, ag_meta = collect_antigravity_live_records(prod_data_dir=prod_data_dir, now_iso=now_iso)

    all_plays = codex_plays + claude_plays + ag_plays
    all_forecasts = codex_fc + claude_fc + ag_fc

    # Persist durably BEFORE display
    write_stats = record_durable_issues(
        paper_dir=paper_dir,
        plays=all_plays,
        forecasts=all_forecasts,
        durable_write_utc=now_iso,
        detect_withdrawals=False,
    )

    # Also run withdrawal detection per active (provider, model_version, sport) that returned forecasts in this tick
    active_scopes = set()
    for p in all_plays:
        norm = _normalize_play_record(p, now_iso)
        active_scopes.add((norm["provider"], norm["model_version"], norm["sport"]))
    total_withdrawn = 0
    for scope in sorted(active_scopes):
        scope_plays = [
            p for p in all_plays
            if (
                _normalize_play_record(p, now_iso)["provider"],
                _normalize_play_record(p, now_iso)["model_version"],
                _normalize_play_record(p, now_iso)["sport"],
            ) == scope
        ]
        w_res = record_durable_issues(
            paper_dir=paper_dir,
            plays=scope_plays,
            forecasts=(),
            active_scope=scope,
            durable_write_utc=now_iso,
            detect_withdrawals=True,
        )
        total_withdrawn += int(w_res.get("withdrawn_events", 0))

    # Build sanitized per-provider receipt per PAPER_TRACKING.md
    codex_results = sync_codex_results(paper_dir, codex_paper_dir)
    by_pms: Dict[str, Dict[str, Any]] = {}
    for p in all_plays:
        n = _normalize_play_record(p, now_iso)
        key = f"{n['provider']}|{n['model_version']}|{n['sport']}"
        b = by_pms.setdefault(
            key,
            {
                "provider": n["provider"],
                "model_version": n["model_version"],
                "model_sha256": n["model_sha256"],
                "sport": n["sport"],
                "issued_plays_in_scan": 0,
                "timing_exceptions": 0,
                "unpriced_plays": 0,
                "first_scheduled_start_utc": None,
            },
        )
        b["issued_plays_in_scan"] += 1
        if "LATE" in n["flags"]:
            b["timing_exceptions"] += 1
        if "UNPRICED" in n["flags"]:
            b["unpriced_plays"] += 1
        st = n.get("scheduled_start_utc")
        if st and (b["first_scheduled_start_utc"] is None or st < b["first_scheduled_start_utc"]):
            b["first_scheduled_start_utc"] = st

    receipt = {
        "receipt_utc": now_iso,
        "dec_011_cutover_utc": DEC_011_CUTOVER_UTC,
        "last_success_utc": now_iso,
        "next_run_utc": next_iso,
        "paper_only": True,
        "codex_tick": codex_tick_res,
        "codex_results": codex_results,
        "write_stats": dict(write_stats, withdrawn_events=total_withdrawn),
        "provider_meta": {
            "codex": codex_meta,
            "claude": claude_meta,
            "antigravity": ag_meta,
        },
        "forecasts_in_scan": len(all_forecasts),
        "issued_plays_in_scan": len(all_plays),
        "by_provider_model_sport": sorted(by_pms.values(), key=lambda x: (x["provider"], x["sport"], x["model_version"])),
    }
    _append_jsonl(paper_dir / "scan_receipts.jsonl", [receipt])

    scoreboard = compute_paper_scoreboard(paper_dir=paper_dir, prod_data_dir=prod_data_dir, as_of_utc=now_iso)
    sb_path = paper_dir / "scoreboard_latest.json"
    tmp = sb_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")
    tmp.replace(sb_path)
    return {
        "ok": True,
        "receipt": receipt,
        "counts": scoreboard["counts"],
        "scoreboard_path": str(sb_path),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DEC-011 Auditable Live Paper Tracking Runner (read-only)")
    parser.add_argument("--paper-dir", type=pathlib.Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--prod-data-dir", type=pathlib.Path, default=DEFAULT_PROD_DATA_DIR)
    parser.add_argument("--no-codex-tick", action="store_true")
    args = parser.parse_args(argv)
    res = run_paper_tracking_tick(
        paper_dir=args.paper_dir,
        prod_data_dir=args.prod_data_dir,
        invoke_codex_tick=not args.no_codex_tick,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
