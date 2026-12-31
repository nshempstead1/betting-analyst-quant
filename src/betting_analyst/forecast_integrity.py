"""Phase 3 canonical append-only forecast & play integrity validator.

Enforces strict pregame eligibility, chronology, anti-leakage cutoffs,
exact line matching, canonical Polymarket US fee verification, duplicate
prevention, and anti-overwrite immutability across all prediction pipelines.

Strictly read-only / paper-only: never places orders or touches secrets.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAX_QUOTE_AGE_SECONDS = 300.0
CLOCK_JITTER_TOLERANCE_SECONDS = 5.0
FEE_TOLERANCE = 0.0002
LINE_TOLERANCE = 1e-6

CANONICAL_REQUIRED_FIELDS: Tuple[str, ...] = (
    "forecast_id",
    "agent",
    "model_version",
    "code_commit",
    "training_data_cutoff_utc",
    "feature_availability_utc",
    "prediction_created_utc",
    "first_persisted_utc",
    "scheduled_start_utc",
    "verified_actual_start_utc",
    "market_quote_utc",
    "event_id",
    "market_id",
    "selection",
    "line",
    "model_prob",
    "market_prob",
    "executable_price",
    "fee",
    "expected_execution_cost",
    "expected_value",
    "available_liquidity",
    "qualification_status",
    "exclusion_reasons",
    "settlement_result",
    "closing_price",
    "realized_paper_return",
)

QUALIFICATION_STATUSES = (
    "QUALIFIED_PREGAME",
    "FROZEN_PROSPECTIVE_CHALLENGER",
    "EXPERIMENTAL_PROSPECTIVE",
    "QUARANTINED",
    "PENDING_MARKET",
)


def parse_utc(ts: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into timezone-aware UTC datetime."""
    if ts is None or not isinstance(ts, str):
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


def _num_or_none(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        x = float(v)
        if x != x or x in (float("inf"), float("-inf")):
            return None
        return x
    except (TypeError, ValueError):
        return None


def canonical_pm_taker_fee(price: float, theta: float = 0.0695) -> float:
    """Authoritative Polymarket US API taker fee per contract via exchange_fees.py."""
    from betting_analyst.exchange_fees import pm_us_taker_fee_per_contract

    return pm_us_taker_fee_per_contract(price, theta=theta)


def compute_forecast_id(
    *,
    agent: str,
    model_version: str,
    event_id: str,
    market_id: str,
    selection: str,
    line: Optional[float],
    prediction_created_utc: str,
) -> str:
    """Deterministic SHA-256 forecast ID for an immutable prediction snapshot."""
    line_s = "" if line is None else f"{float(line):.3f}"
    raw = "|".join(
        [
            str(agent or "").strip().lower(),
            str(model_version or "").strip().lower(),
            str(event_id or "").strip().lower(),
            str(market_id or "").strip().lower(),
            str(selection or "").strip().upper(),
            line_s,
            str(prediction_created_utc or "").strip(),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def canonical_event_market_key(rec: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """Canonical deduplication key per (agent, model_version, event_id, market_type)."""
    agent = str(rec.get("agent") or rec.get("provider") or "").strip().lower()
    mv = str(rec.get("model_version") or "").strip().lower()
    ev = str(rec.get("event_id") or rec.get("event_slug") or rec.get("game_id") or "").strip().lower()
    mt = str(rec.get("market_type") or rec.get("market") or "").strip().upper()
    if mt in ("MONEYLINE", "H2H", "MONEY_LINE"):
        mt = "ML"
    elif "SPREAD" in mt or "PUCK" in mt or "HANDICAP" in mt or mt == "ATS":
        mt = "SPREAD"
    elif "TOTAL" in mt or "OVER" in mt or "UNDER" in mt or mt == "OU":
        mt = "TOTAL"
    return (agent, mv, ev, mt)


def canonical_immutable_key(rec: Dict[str, Any]) -> Tuple[str, str, str, str, str, str]:
    """Canonical key preventing silent regeneration overwrites of historical predictions."""
    agent, mv, ev, _ = canonical_event_market_key(rec)
    mid = str(rec.get("market_id") or rec.get("market_slug") or rec.get("market") or "").strip().lower()
    side = str(rec.get("side") or "").strip().upper()
    line_v = _num_or_none(rec.get("line"))
    line_s = "" if line_v is None else f"{line_v:.3f}"
    return (agent, mv, ev, mid, side, line_s)


def build_append_only_forecast_record(
    raw: Dict[str, Any],
    *,
    first_persisted_utc: Optional[str] = None,
    code_commit: Optional[str] = None,
    is_taker: bool = True,
    require_market_quote: bool = True,
    existing_event_market_keys: Optional[set[Tuple[str, str, str, str]]] = None,
    model_line: Optional[float] = None,
    max_quote_age_seconds: float = MAX_QUOTE_AGE_SECONDS,
) -> Dict[str, Any]:
    """Normalize a raw forecast or play into the full canonical 27-field append-only record.

    Preserves existing `paper_tracking` alias keys (`issuance_id`, `provider`, `issue_utc`,
    `durable_write_utc`, `displayed_price`, `probability`, `flags`) alongside canonical keys.
    """
    persisted_iso = first_persisted_utc or str(
        raw.get("first_persisted_utc") or raw.get("durable_write_utc") or now_utc_iso()
    )
    agent = str(raw.get("agent") or raw.get("provider") or "").strip().lower()
    model_version = str(raw.get("model_version") or "").strip()
    pred_iso = str(
        raw.get("prediction_created_utc")
        or raw.get("prediction_utc")
        or raw.get("forecast_utc")
        or raw.get("issue_utc")
        or ""
    ).strip()
    sched_iso = str(raw.get("scheduled_start_utc") or raw.get("start_time") or "").strip()
    actual_start_iso = str(raw.get("verified_actual_start_utc") or "").strip() or None
    quote_iso = str(raw.get("market_quote_utc") or raw.get("quote_utc") or "").strip() or None
    feat_iso = str(raw.get("feature_availability_utc") or raw.get("data_cutoff_utc") or "").strip() or None
    train_iso = str(raw.get("training_data_cutoff_utc") or "").strip() or None

    event_id = str(raw.get("event_id") or raw.get("event_slug") or raw.get("game_id") or "").strip()
    market_id = str(raw.get("market_id") or raw.get("market_slug") or raw.get("market") or "").strip()
    selection = str(raw.get("selection") or "").strip()
    line_val = _num_or_none(raw.get("line"))
    model_prob = _num_or_none(raw.get("model_prob") if raw.get("model_prob") is not None else raw.get("probability"))
    if model_prob is None:
        model_prob = _num_or_none(raw.get("p_home"))
    market_prob = _num_or_none(raw.get("market_prob") if raw.get("market_prob") is not None else raw.get("market_mid_prob"))
    exec_price = _num_or_none(
        raw.get("executable_price")
        if raw.get("executable_price") is not None
        else (raw.get("displayed_price") if raw.get("displayed_price") is not None else raw.get("price_paid"))
    )
    raw_fee = _num_or_none(raw.get("fee") if raw.get("fee") is not None else raw.get("fee_per_contract"))
    fee_val = raw_fee
    if fee_val is None and exec_price is not None and 0.0 < exec_price < 1.0:
        fee_val = canonical_pm_taker_fee(exec_price) if is_taker else 0.0

    expected_cost = _num_or_none(raw.get("expected_execution_cost"))
    if expected_cost is None and exec_price is not None and fee_val is not None:
        expected_cost = round(exec_price + fee_val, 4)

    expected_value = _num_or_none(raw.get("expected_value"))
    if expected_value is None and model_prob is not None and expected_cost is not None and expected_cost > 0:
        expected_value = round((model_prob - expected_cost) / expected_cost, 6)

    avail_liq = _num_or_none(
        raw.get("available_liquidity")
        if raw.get("available_liquidity") is not None
        else (raw.get("top3_book_depth_usd") if raw.get("top3_book_depth_usd") is not None else raw.get("ask_size"))
    )

    fid = str(raw.get("forecast_id") or raw.get("issuance_id") or "").strip()
    if not fid:
        fid = compute_forecast_id(
            agent=agent,
            model_version=model_version,
            event_id=event_id,
            market_id=market_id,
            selection=selection or str(raw.get("side") or ""),
            line=line_val,
            prediction_created_utc=pred_iso or persisted_iso,
        )

    rec: Dict[str, Any] = dict(raw)
    rec.update(
        {
            "forecast_id": fid,
            "agent": agent,
            "model_version": model_version,
            "code_commit": str(code_commit or raw.get("code_commit") or raw.get("model_sha256") or "unknown"),
            "training_data_cutoff_utc": train_iso,
            "feature_availability_utc": feat_iso,
            "prediction_created_utc": pred_iso or None,
            "first_persisted_utc": persisted_iso,
            "scheduled_start_utc": sched_iso or None,
            "verified_actual_start_utc": actual_start_iso,
            "market_quote_utc": quote_iso,
            "event_id": event_id,
            "market_id": market_id,
            "selection": selection,
            "line": line_val,
            "model_prob": model_prob,
            "market_prob": market_prob,
            "executable_price": exec_price,
            "fee": fee_val,
            "expected_execution_cost": expected_cost,
            "expected_value": expected_value,
            "available_liquidity": avail_liq,
            "settlement_result": raw.get("settlement_result") or raw.get("current_status") or raw.get("result"),
            "closing_price": _num_or_none(raw.get("closing_price") if raw.get("closing_price") is not None else raw.get("closing_mid")),
            "realized_paper_return": _num_or_none(
                raw.get("realized_paper_return") if raw.get("realized_paper_return") is not None else raw.get("paper_pnl_usd")
            ),
        }
    )

    exclusions, q_age = validate_pregame_integrity(
        rec,
        is_taker=is_taker,
        require_market_quote=require_market_quote,
        existing_event_market_keys=existing_event_market_keys,
        model_line=model_line if model_line is not None else _num_or_none(raw.get("model_line")),
        max_quote_age_seconds=max_quote_age_seconds,
    )
    if "INVALID_FEE" in exclusions and exec_price is not None and 0.0 < exec_price < 1.0:
        rec["canonical_fee"] = canonical_pm_taker_fee(exec_price) if is_taker else 0.0
    rec["quote_age_seconds"] = q_age
    rec["exclusion_reasons"] = exclusions
    if exclusions:
        rec["qualification_status"] = "QUARANTINED"
        rec["pregame_valid"] = False
    else:
        prior_status = str(raw.get("qualification_status") or "").strip().upper()
        if prior_status in ("FROZEN_PROSPECTIVE_CHALLENGER", "EXPERIMENTAL_PROSPECTIVE"):
            rec["qualification_status"] = prior_status
        elif not require_market_quote and exec_price is None:
            rec["qualification_status"] = "PENDING_MARKET"
        else:
            rec["qualification_status"] = "QUALIFIED_PREGAME"
        rec["pregame_valid"] = True
    return rec


def validate_pregame_integrity(
    rec: Dict[str, Any],
    *,
    is_taker: bool = True,
    require_market_quote: bool = True,
    existing_event_market_keys: Optional[set[Tuple[str, str, str, str]]] = None,
    model_line: Optional[float] = None,
    max_quote_age_seconds: float = MAX_QUOTE_AGE_SECONDS,
) -> Tuple[List[str], Optional[float]]:
    """Return `(exclusion_reasons, quote_age_seconds)` enforcing strict pregame integrity."""
    reasons: List[str] = []
    tol = timedelta(seconds=CLOCK_JITTER_TOLERANCE_SECONDS)

    pred_dt = parse_utc(rec.get("prediction_created_utc") or rec.get("prediction_utc") or rec.get("forecast_utc"))
    issue_dt = parse_utc(rec.get("issue_utc")) or pred_dt
    persisted_dt = parse_utc(rec.get("first_persisted_utc") or rec.get("durable_write_utc"))
    sched_dt = parse_utc(rec.get("scheduled_start_utc") or rec.get("start_time"))
    actual_dt = parse_utc(rec.get("verified_actual_start_utc"))
    feat_dt = parse_utc(rec.get("feature_availability_utc") or rec.get("data_cutoff_utc"))
    train_dt = parse_utc(rec.get("training_data_cutoff_utc"))
    quote_dt = parse_utc(rec.get("market_quote_utc") or rec.get("quote_utc"))

    # Effective start is earliest of scheduled and verified actual start (if known)
    if sched_dt is not None and actual_dt is not None:
        effective_start = min(sched_dt, actual_dt)
    else:
        effective_start = sched_dt or actual_dt

    if pred_dt is None or persisted_dt is None or effective_start is None:
        reasons.append("MISSING_TIMESTAMP")
    if require_market_quote and quote_dt is None:
        reasons.append("MISSING_TIMESTAMP")
        reasons.append("STALE_PRICE")

    if effective_start is not None:
        if pred_dt is not None and pred_dt >= effective_start:
            reasons.append("LATE_PREDICTION")
        if issue_dt is not None and issue_dt >= effective_start:
            reasons.append("LATE_PREDICTION")
        if persisted_dt is not None and persisted_dt >= effective_start:
            reasons.append("LATE_PERSISTENCE")
        if train_dt is not None and train_dt >= effective_start:
            reasons.append("FUTURE_INFORMATION")

    if feat_dt is not None and pred_dt is not None and feat_dt > pred_dt + tol:
        reasons.append("FUTURE_INFORMATION")
    if feat_dt is not None and persisted_dt is not None and feat_dt > persisted_dt + tol:
        reasons.append("FUTURE_INFORMATION")
    if pred_dt is not None and persisted_dt is not None and pred_dt > persisted_dt + tol:
        reasons.append("CHRONOLOGY_VIOLATION")
    if train_dt is not None and feat_dt is not None and train_dt > feat_dt + tol:
        reasons.append("FUTURE_INFORMATION")

    quote_age_s: Optional[float] = None
    ref_dt = issue_dt or persisted_dt
    if quote_dt is not None and ref_dt is not None:
        quote_age_s = round((ref_dt - quote_dt).total_seconds(), 1)
        if quote_age_s < -CLOCK_JITTER_TOLERANCE_SECONDS:
            reasons.append("CHRONOLOGY_VIOLATION")
        elif quote_age_s > max_quote_age_seconds:
            reasons.append("STALE_PRICE")
    if quote_dt is not None and persisted_dt is not None and quote_dt > persisted_dt + tol:
        reasons.append("CHRONOLOGY_VIOLATION")

    # Probability & price bounds
    model_prob = _num_or_none(rec.get("model_prob") if rec.get("model_prob") is not None else rec.get("probability"))
    if model_prob is None or not (0.0 < model_prob < 1.0):
        reasons.append("INVALID_PROBABILITY")

    exec_px = _num_or_none(rec.get("executable_price") if rec.get("executable_price") is not None else rec.get("displayed_price"))
    if require_market_quote:
        if exec_px is None or not (0.0 < exec_px < 1.0):
            reasons.append("UNPRICED")

    # Fee sanity check
    fee_val = _num_or_none(rec.get("fee") if rec.get("fee") is not None else rec.get("fee_per_contract"))
    if is_taker and exec_px is not None and 0.0 < exec_px < 1.0:
        expected_fee = canonical_pm_taker_fee(exec_px)
        if fee_val is None or abs(fee_val - expected_fee) > FEE_TOLERANCE:
            reasons.append("INVALID_FEE")

    # Exact line compatibility check
    market_line = _num_or_none(rec.get("line"))
    if model_line is not None and market_line is not None:
        if abs(float(model_line) - float(market_line)) > LINE_TOLERANCE:
            reasons.append("INCOMPATIBLE_LINE")

    # Duplicate check against existing canonical (agent, model_version, event_id, market_type)
    if existing_event_market_keys is not None:
        emk = canonical_event_market_key(rec)
        if all(emk) and emk in existing_event_market_keys:
            reasons.append("DUPLICATE_RECORD")

    # Required identity metadata
    for fld in ("agent", "model_version", "event_id"):
        if not str(rec.get(fld) or "").strip():
            reasons.append("MISSING_METADATA")

    return sorted(set(reasons)), quote_age_s


def append_jsonl_fsync(path: pathlib.Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def load_jsonl_safe(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def append_with_immutability_guard(
    *,
    ledger_path: pathlib.Path,
    blocked_log_path: pathlib.Path,
    candidates: Sequence[Dict[str, Any]],
) -> Dict[str, int]:
    """Append genuinely new canonical prediction records while blocking silent overwrites.

    If a candidate shares the canonical immutable key with an existing record:
    - Original record in `ledger_path` is NEVER overwritten or mutated.
    - If `model_prob` differs by > 1e-6, an audit entry is appended to `blocked_log_path`.
    """
    existing = load_jsonl_safe(ledger_path)
    existing_by_key: Dict[Tuple[str, str, str, str, str, str], Dict[str, Any]] = {}
    for row in existing:
        existing_by_key[canonical_immutable_key(row)] = row

    to_append: List[Dict[str, Any]] = []
    blocked_events: List[Dict[str, Any]] = []
    skipped_identical = 0

    now_iso = now_utc_iso()
    for cand in candidates:
        k = canonical_immutable_key(cand)
        if k not in existing_by_key:
            existing_by_key[k] = cand
            to_append.append(cand)
        else:
            prev = existing_by_key[k]
            prev_p = _num_or_none(prev.get("model_prob") if prev.get("model_prob") is not None else prev.get("probability"))
            new_p = _num_or_none(cand.get("model_prob") if cand.get("model_prob") is not None else cand.get("probability"))
            if prev_p is not None and new_p is not None and abs(prev_p - new_p) > 1e-6:
                blocked_events.append(
                    {
                        "event_type": "OVERWRITE_BLOCKED",
                        "blocked_utc": now_iso,
                        "immutable_key": list(k),
                        "original_forecast_id": prev.get("forecast_id") or prev.get("issuance_id"),
                        "original_model_prob": prev_p,
                        "attempted_model_prob": new_p,
                        "original_prediction_utc": prev.get("prediction_created_utc") or prev.get("prediction_utc"),
                        "attempted_prediction_utc": cand.get("prediction_created_utc") or cand.get("prediction_utc"),
                        "reason": "IMMUTABLE_ORIGINAL_PRESERVED",
                    }
                )
            else:
                skipped_identical += 1

    append_jsonl_fsync(ledger_path, to_append)
    append_jsonl_fsync(blocked_log_path, blocked_events)
    return {
        "appended": len(to_append),
        "overwrite_blocked": len(blocked_events),
        "skipped_identical": skipped_identical,
    }


def make_strict_combined_prob(
    p_antigravity: Optional[float],
    p_claude: Optional[float],
    p_codex: Optional[float],
) -> Dict[str, Any]:
    """Strict 1/3 + 1/3 + 1/3 arithmetic average rule.

    If ANY of the 3 agents is missing or outside (0, 1), returns `available=False`
    and `combined_prob=None`. NEVER redistributes weights across 2 remaining agents.
    """
    vals = {
        "antigravity": _num_or_none(p_antigravity),
        "claude": _num_or_none(p_claude),
        "codex": _num_or_none(p_codex),
    }
    missing = [
        name for name, v in vals.items()
        if v is None or not (0.0 < v < 1.0)
    ]
    if missing:
        return {
            "available": False,
            "combined_prob": None,
            "weights": None,
            "missing_agents": missing,
            "status": f"UNAVAILABLE (missing: {', '.join(missing)})",
        }
    avg = (float(vals["antigravity"]) + float(vals["claude"]) + float(vals["codex"])) / 3.0
    return {
        "available": True,
        "combined_prob": round(avg, 6),
        "weights": {"antigravity": 1 / 3, "claude": 1 / 3, "codex": 1 / 3},
        "missing_agents": [],
        "status": "COMBINED_3_OF_3",
    }


def conservative_maker_fill_check(
    *,
    maker_bid: float,
    post_time_utc: str,
    start_time_utc: str,
    subsequent_tape: Sequence[Dict[str, Any]],
    queue_ahead_qty: float = 0.0,
) -> Dict[str, Any]:
    """Conservative maker fill simulation (NEVER assumes fill on price touch alone).

    A resting post-only bid at `maker_bid` fills ONLY if a strictly subsequent
    pre-start observation shows either:
      1. `best_ask < maker_bid - 1e-6` (strict cross-through below resting bid), OR
      2. Executed `trade_price <= maker_bid` with cumulative `trade_qty > queue_ahead_qty`.
    """
    post_dt = parse_utc(post_time_utc)
    start_dt = parse_utc(start_time_utc)
    if post_dt is None or start_dt is None or post_dt >= start_dt:
        return {"filled": False, "fill_ratio": 0.0, "reason": "INVALID_OR_LATE_ORDER_TIME"}
    if not subsequent_tape:
        return {"filled": False, "fill_ratio": 0.0, "reason": "UNVERIFIABLE_NO_QUEUE_TAPE"}

    cum_trade_at_or_below = 0.0
    touched_only = False
    for snap in subsequent_tape:
        sdt = parse_utc(snap.get("quote_utc") or snap.get("ts_utc"))
        if sdt is None or sdt <= post_dt or sdt >= start_dt:
            continue
        best_ask = _num_or_none(snap.get("best_ask"))
        if best_ask is not None:
            if best_ask < maker_bid - 1e-6:
                return {
                    "filled": True,
                    "fill_ratio": 1.0,
                    "fill_price": round(maker_bid, 4),
                    "fill_utc": fmt_utc(sdt),
                    "reason": "STRICT_CROSS_THROUGH",
                }
            if abs(best_ask - maker_bid) <= 1e-6:
                touched_only = True
        trade_px = _num_or_none(snap.get("trade_px"))
        trade_qty = _num_or_none(snap.get("trade_qty")) or 0.0
        if trade_px is not None and trade_px <= maker_bid + 1e-6 and trade_qty > 0:
            cum_trade_at_or_below += trade_qty
            if cum_trade_at_or_below > queue_ahead_qty + 1e-9:
                return {
                    "filled": True,
                    "fill_ratio": 1.0,
                    "fill_price": round(maker_bid, 4),
                    "fill_utc": fmt_utc(sdt),
                    "reason": "QUEUE_CLEARED_BY_TRADE_VOLUME",
                }
    return {
        "filled": False,
        "fill_ratio": 0.0,
        "reason": "TOUCH_ONLY_UNFILLED" if touched_only else "NO_CROSS_OR_QUEUE_CLEAR",
    }
