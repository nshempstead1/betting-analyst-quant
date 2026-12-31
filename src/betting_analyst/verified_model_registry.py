"""Verified Model Registry & Strict Pregame Eligibility Gate.

Replaces hardcoded model-name allowlists (such as `_ACTIVE_6YR`) and loose
`pregame_valid is False` checks with:
  1. Declarative, verified lookup against `configs/model_registry_v2.json`.
     - Models are NEVER automatically promoted based on naming conventions
       (e.g., ending in `_6yr`).
     - Only models explicitly marked `qualified_for_production: true` in the
       registry may qualify for `qualified_paper_plays`.
     - Unvalidated models (`nhl_6yr`, `ncaaf_6yr`) and unregistered models are
       explicitly excluded from production qualification.
  2. Strict pregame eligibility verification:
     - Requires explicit `pregame_valid is True` (missing/`None` is rejected).
     - Requires empty `flags` and `exclusion_reasons`.
     - Requires complete, parseable UTC timestamps:
       `scheduled_start_utc`, prediction timestamp (`prediction_created_utc` /
       `prediction_utc` / `issue_utc`), persistence timestamp
       (`first_persisted_utc` / `durable_write_utc`), and market quote
       timestamp (`market_quote_utc` / `quote_utc`).
     - Enforces strict chronological ordering (`prediction_ts < start_ts`,
       `persisted_ts < start_ts`, `quote_ts < start_ts`) and fresh quotes
       (`<= 300s`).
"""

from __future__ import annotations

import json
import pathlib
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from betting_analyst.forecast_integrity import _num_or_none, parse_utc

DEFAULT_REGISTRY_PATH = pathlib.Path(__file__).resolve().parents[2] / "configs" / "model_registry_v2.json"
MAX_QUOTE_AGE_SECONDS = 300.0


@lru_cache(maxsize=8)
def load_verified_registry(registry_path: str = str(DEFAULT_REGISTRY_PATH)) -> Dict[str, Any]:
    path = pathlib.Path(registry_path)
    if not path.exists():
        return {"schema_version": "3.0", "models": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("models"), list):
            return data
    except (OSError, ValueError):
        pass
    return {"schema_version": "3.0", "models": []}


def clear_registry_cache() -> None:
    load_verified_registry.cache_clear()


def lookup_registered_model(
    *,
    agent: Optional[str],
    sport: Optional[str],
    model_version: Optional[str],
    registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH,
) -> Optional[Dict[str, Any]]:
    """Exact lookup by (agent, sport, model_version), falling back to (agent, 'ALL', model_version).

    Never performs substring or suffix heuristics (no auto-promotion by name).
    """
    reg = load_verified_registry(str(registry_path))
    ag = str(agent or "").strip().lower()
    sp = str(sport or "").strip().upper()
    mv = str(model_version or "").strip().lower()
    if not mv:
        return None

    fallback_all_sport: Optional[Dict[str, Any]] = None
    fallback_any_agent: Optional[Dict[str, Any]] = None
    for entry in reg.get("models") or []:
        if not isinstance(entry, dict):
            continue
        e_mv = str(entry.get("model_version") or "").strip().lower()
        if e_mv != mv:
            continue
        e_ag = str(entry.get("agent") or "").strip().lower()
        e_sp = str(entry.get("sport") or "").strip().upper()
        if e_ag == ag and e_sp == sp:
            return dict(entry)
        if e_ag == ag and e_sp == "ALL":
            fallback_all_sport = dict(entry)
        elif not ag and (e_sp == sp or e_sp == "ALL"):
            fallback_any_agent = dict(entry)
    return fallback_all_sport or fallback_any_agent


def get_frozen_prospective_models(
    *,
    agent: str = "antigravity",
    registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH,
) -> List[Dict[str, Any]]:
    """Return models explicitly frozen for prospective forward validation."""
    reg = load_verified_registry(str(registry_path))
    ag = str(agent or "").strip().lower()
    out: List[Dict[str, Any]] = []
    for entry in reg.get("models") or []:
        if not isinstance(entry, dict):
            continue
        if ag and str(entry.get("agent") or "").strip().lower() != ag:
            continue
        if entry.get("frozen_for_prospective") is True and entry.get("qualified_for_production") is True:
            out.append(dict(entry))
    return out


def get_qualified_production_versions(
    *,
    agent: Optional[str] = "antigravity",
    registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH,
) -> frozenset[str]:
    """Return the exact set of verified qualified production model_version names from registry."""
    reg = load_verified_registry(str(registry_path))
    ag = str(agent or "").strip().lower() if agent else ""
    out = set()
    for entry in reg.get("models") or []:
        if not isinstance(entry, dict):
            continue
        if ag and str(entry.get("agent") or "").strip().lower() != ag:
            continue
        if entry.get("qualified_for_production") is True:
            mv = str(entry.get("model_version") or "").strip()
            if mv:
                out.add(mv)
    return frozenset(out)


def get_active_production_by_sport(
    *,
    agent: str = "antigravity",
    include_experimental_slots: bool = False,
    registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH,
) -> Dict[str, str]:
    """Return `{SPORT: model_version}` dynamically from the verified registry (never hardcoded)."""
    reg = load_verified_registry(str(registry_path))
    ag = str(agent or "").strip().lower()
    out: Dict[str, str] = {}
    for entry in reg.get("models") or []:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("agent") or "").strip().lower() != ag:
            continue
        sp = str(entry.get("sport") or "").strip().upper()
        mv = str(entry.get("model_version") or "").strip()
        if not sp or sp == "ALL" or not mv:
            continue
        if entry.get("qualified_for_production") is True:
            out[sp] = mv
        elif include_experimental_slots and sp not in out and entry.get("model_role") == "PROSPECTIVE_EXPERIMENTAL":
            out[sp] = mv
    return out


def get_strict_movement_challengers(
    *,
    agent: str = "antigravity",
    registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH,
) -> List[Dict[str, Any]]:
    """Return separately versioned strict-movement prospective challengers."""
    reg = load_verified_registry(str(registry_path))
    ag = str(agent or "").strip().lower()
    out: List[Dict[str, Any]] = []
    for entry in reg.get("models") or []:
        if not isinstance(entry, dict):
            continue
        if ag and str(entry.get("agent") or "").strip().lower() != ag:
            continue
        if entry.get("model_role") == "PROSPECTIVE_CHALLENGER_STRICT_MOVEMENT":
            out.append(dict(entry))
    return out


def is_retired_model(
    *,
    agent: Optional[str],
    sport: Optional[str],
    model_version: Optional[str],
    registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH,
) -> bool:
    """Return True if the model is explicitly marked RETIRED or HISTORICAL_ONLY in registry."""
    entry = lookup_registered_model(
        agent=agent,
        sport=sport,
        model_version=model_version,
        registry_path=registry_path,
    )
    if entry is None:
        return False
    return str(entry.get("lifecycle_status") or "").upper() in ("RETIRED", "HISTORICAL_ONLY")


def verify_strict_pregame_eligibility(
    record: Dict[str, Any],
    *,
    max_quote_age_seconds: float = MAX_QUOTE_AGE_SECONDS,
) -> Tuple[bool, List[str]]:
    """Verify explicit pregame_valid=True AND complete pregame timestamp evidence.

    Missing `pregame_valid` or missing timestamps are NEVER allowed to pass.
    """
    reasons: List[str] = []
    existing_flags = [
        str(x).strip()
        for x in (list(record.get("flags") or []) + list(record.get("exclusion_reasons") or []))
        if str(x).strip()
    ]
    for fl in existing_flags:
        if fl not in reasons:
            reasons.append(fl)

    # 1. Explicit boolean pregame_valid is REQUIRED (missing/None fails closed!)
    pv = record.get("pregame_valid")
    if pv is not True:
        if pv is False:
            if not reasons:
                reasons.append("PREGAME_VALID_FALSE")
        else:
            reasons.append("MISSING_OR_UNVERIFIED_PREGAME_VALID")

    # 2. Complete parseable timestamp evidence REQUIRED
    t_start = parse_utc(record.get("scheduled_start_utc"))
    t_pred = parse_utc(
        record.get("prediction_created_utc")
        or record.get("prediction_utc")
        or record.get("issue_utc")
    )
    t_persist = parse_utc(
        record.get("first_persisted_utc")
        or record.get("durable_write_utc")
    )
    t_quote = parse_utc(
        record.get("market_quote_utc")
        or record.get("quote_utc")
    )

    if t_start is None:
        reasons.append("MISSING_SCHEDULED_START_UTC")
    if t_pred is None:
        reasons.append("MISSING_PREDICTION_UTC")
    if t_persist is None:
        reasons.append("MISSING_PERSISTENCE_UTC")
    if t_quote is None:
        reasons.append("MISSING_QUOTE_UTC")

    # 3. Strict chronological ordering before game start
    if t_start is not None:
        if t_pred is not None and t_pred >= t_start:
            reasons.append("LATE_PREDICTION")
        if t_persist is not None and t_persist >= t_start:
            reasons.append("LATE_PERSISTENCE")
        if t_quote is not None and t_quote >= t_start:
            reasons.append("POST_START_QUOTE")

    # 4. Quote freshness check
    qa = _num_or_none(record.get("quote_age_seconds"))
    if qa is not None and qa > max_quote_age_seconds:
        reasons.append("STALE_QUOTE")
    elif t_pred is not None and t_quote is not None:
        age = (t_pred - t_quote).total_seconds()
        if age > max_quote_age_seconds:
            reasons.append("STALE_QUOTE")

    # Deduplicate while preserving order
    dedup_reasons = list(dict.fromkeys(reasons))
    return (len(dedup_reasons) == 0), dedup_reasons


def classify_play_record(
    record: Dict[str, Any],
    *,
    registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH,
) -> Tuple[str, str, List[str], Dict[str, Any]]:
    """Classify a play record into (bucket, qualification_status, exclusion_reasons, registry_meta).

    Buckets:
      - `quarantined_predictions`
      - `qualified_paper_plays`
      - `experimental_models`
    """
    is_valid, reasons = verify_strict_pregame_eligibility(record)
    entry = lookup_registered_model(
        agent=record.get("provider") or record.get("agent"),
        sport=record.get("sport"),
        model_version=record.get("model_version"),
        registry_path=registry_path,
    )
    meta = {
        "registered": entry is not None,
        "lifecycle_status": str(entry.get("lifecycle_status") or "UNREGISTERED_EXPERIMENTAL") if entry else "UNREGISTERED_EXPERIMENTAL",
        "validation_status": str(entry.get("validation_status") or "UNVERIFIED") if entry else "UNREGISTERED",
        "qualified_for_production": bool(entry.get("qualified_for_production") is True) if entry else False,
        "frozen_for_prospective": bool(entry.get("frozen_for_prospective") is True) if entry else False,
    }

    if not is_valid:
        return "quarantined_predictions", "QUARANTINED", reasons, meta

    if entry is not None and entry.get("qualified_for_production") is True:
        q_stat = (
            "QUALIFIED_FROZEN_PROSPECTIVE"
            if entry.get("frozen_for_prospective") is True
            else "QUALIFIED_PEER_ACTIVE"
        )
        return "qualified_paper_plays", q_stat, [], meta

    # Not qualified for production (includes FAILED_6YR_VALIDATION nhl_6yr/ncaaf_6yr,
    # PREVIOUS_PRODUCTION, RETIRED, EXPERIMENTAL, HISTORICAL_ONLY, and UNREGISTERED models).
    lifecycle = meta["lifecycle_status"]
    return "experimental_models", f"NON_PRODUCTION_{lifecycle}", [], meta
