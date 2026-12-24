"""Single-Source-of-Truth Declarative Model Registry (DASHBOARD-INTEGRITY-01).

Provides one shared authoritative registry consumed by:
  - Official Plays engine (`official_plays_engine.py` -> `/api/official-plays`)
  - Model Records & Settlement (`paper_tracking.py` -> `/api/paper-tracking`)
  - Dashboard UI (`dashboard.py` -> `/api/model-registry`)

Invariants enforced programmatically:
  1. At most ONE `PRIMARY_ACTIVE` model per `(agent, sport)` casts votes in consensus.
  2. `SECONDARY_VARIANT` and `LEGACY_ARCHIVE` models NEVER vote or silently fill in
     when a `PRIMARY_ACTIVE` model is unavailable.
  3. Future model generations (`antigravity_v6.0`, `claude_v3.2`, `codex_U03`) are
     activated declaratively in `configs/model_registry_v2.json` without editing
     dashboard code.
  4. Strictly read-only; zero credential access, zero automated order placement.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_REGISTRY_PATH = pathlib.Path(__file__).resolve().parents[2] / "configs" / "model_registry_v2.json"
DEFAULT_PAPER_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "paper_tracking"
DEFAULT_WAREHOUSE_MANIFEST = pathlib.Path("/opt/quant-lab-v2/raw_warehouse/manifests/active_manifest.json")
DEFAULT_DISCOVERY_MANIFEST = pathlib.Path("/opt/quant-lab-v2/data/sportsdataio_discovery/manifests/active_manifest.json")
DEFAULT_KENPOM_PIT_DIR = pathlib.Path("/opt/quant-lab-v2/data/kenpom_official/archive_pit")

AGENTS = ("antigravity", "claude", "codex")
SPORTS = ("NFL", "NBA", "NHL", "NCAAB", "NCAAF")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_read_json(path: pathlib.Path) -> Optional[Dict[str, Any]]:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return None


def _detect_live_provenance(
    warehouse_manifest: pathlib.Path = DEFAULT_WAREHOUSE_MANIFEST,
    discovery_manifest: pathlib.Path = DEFAULT_DISCOVERY_MANIFEST,
    kenpom_pit_dir: pathlib.Path = DEFAULT_KENPOM_PIT_DIR,
) -> Dict[str, Any]:
    wh = _safe_read_json(warehouse_manifest) or {}
    dl = _safe_read_json(discovery_manifest) or {}

    kp_latest: Optional[str] = None
    kp_count = 0
    if kenpom_pit_dir.exists():
        pat = re.compile(r"kenpom_(?:pit_)?(\d{4}-\d{2}-\d{2})\.csv$")
        dates: List[str] = []
        for p in kenpom_pit_dir.iterdir():
            m = pat.match(p.name)
            if m:
                dates.append(m.group(1))
        kp_count = len(dates)
        if dates:
            kp_latest = max(dates)

    return {
        "warehouse_release": wh.get("release_id") or "raw_warehouse_active",
        "warehouse_dataset_count": wh.get("dataset_count"),
        "warehouse_total_rows": wh.get("total_rows"),
        "discovery_lab_release": dl.get("release_id") or "discovery_lab_active",
        "discovery_lab_total_rows": dl.get("total_rows") or dl.get("rows"),
        "kenpom_snapshot_date": kp_latest,
        "kenpom_pit_files": kp_count,
    }


def load_raw_registry(registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH) -> Dict[str, Any]:
    """Load declarative `model_registry_v2.json` and enforce 1-primary-per-(agent,sport)."""
    data = json.loads(pathlib.Path(registry_path).read_text(encoding="utf-8"))
    validate_registry_invariants(data)
    return data


def validate_registry_invariants(registry: Dict[str, Any]) -> None:
    """Assert 1-agent-1-vote uniqueness and strict legacy quarantine."""
    seen_primary: Dict[Tuple[str, str], str] = {}
    for m in registry.get("models") or []:
        role = str(m.get("model_role") or "")
        agent = str(m.get("agent") or "").lower()
        sport = str(m.get("sport") or "").upper()
        mv = str(m.get("model_version") or "")
        if role == "PRIMARY_ACTIVE":
            key = (agent, sport)
            if key in seen_primary:
                raise ValueError(
                    f"Registry invariant violated: multiple PRIMARY_ACTIVE models for {key}: "
                    f"{seen_primary[key]} and {mv}"
                )
            seen_primary[key] = mv
            if m.get("validation_status") == "LEGACY_DEPRECATED":
                raise ValueError(f"Registry invariant violated: legacy model {mv} cannot be PRIMARY_ACTIVE")


def get_primary_model_map(registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Return `(agent, sport) -> primary model entry` for all `PRIMARY_ACTIVE` models."""
    reg = load_raw_registry(registry_path)
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for m in reg.get("models") or []:
        if m.get("model_role") == "PRIMARY_ACTIVE":
            out[(str(m["agent"]).lower(), str(m["sport"]).upper())] = m
    return out


def get_model_role_lookup(registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """Return `(agent, sport, model_version) -> entry` lookup (plus wildcard sport='ALL')."""
    reg = load_raw_registry(registry_path)
    out: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for m in reg.get("models") or []:
        out[(str(m["agent"]).lower(), str(m["sport"]).upper(), str(m["model_version"]))] = m
    return out


def _scan_forecasts_metadata(
    forecasts_path: pathlib.Path,
    now_iso: str,
) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    meta: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    if not forecasts_path.exists():
        return meta
    try:
        with forecasts_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                prov = str(r.get("provider") or "").lower()
                sp = str(r.get("sport") or "").upper()
                mv = str(r.get("model_version") or "")
                if not prov or not sp or not mv:
                    continue
                k = (prov, sp, mv)
                st = meta.setdefault(
                    k,
                    {
                        "forecasts_count": 0,
                        "upcoming_game_ids": set(),
                        "last_forecast_utc": None,
                        "last_inference_utc": None,
                        "artifact_hash": None,
                        "data_cutoff_utc": None,
                    },
                )
                st["forecasts_count"] += 1
                sched = str(r.get("scheduled_start_utc") or "")
                if sched >= now_iso:
                    gid = str(r.get("game_id") or f"{r.get('away_team')}@{r.get('home_team')}:{sched[:10]}")
                    st["upcoming_game_ids"].add(gid)
                fts = str(r.get("forecast_utc") or "")
                if fts and (not st["last_forecast_utc"] or fts > st["last_forecast_utc"]):
                    st["last_forecast_utc"] = fts
                its = str(r.get("durable_write_utc") or fts)
                if its and (not st["last_inference_utc"] or its > st["last_inference_utc"]):
                    st["last_inference_utc"] = its
                if r.get("model_sha256"):
                    st["artifact_hash"] = str(r["model_sha256"])
                if r.get("data_cutoff_utc"):
                    dcut = str(r["data_cutoff_utc"])
                    if not st["data_cutoff_utc"] or dcut > st["data_cutoff_utc"]:
                        st["data_cutoff_utc"] = dcut
    except OSError:
        return meta
    return meta


def load_enriched_model_registry(
    registry_path: pathlib.Path = DEFAULT_REGISTRY_PATH,
    paper_dir: pathlib.Path = DEFAULT_PAPER_DIR,
    warehouse_manifest: pathlib.Path = DEFAULT_WAREHOUSE_MANIFEST,
    discovery_manifest: pathlib.Path = DEFAULT_DISCOVERY_MANIFEST,
    kenpom_pit_dir: pathlib.Path = DEFAULT_KENPOM_PIT_DIR,
    scoreboard: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return full enriched model registry JSON ready for `/api/model-registry` and dashboard."""
    now_iso = _utc_now()
    reg = load_raw_registry(registry_path)
    prov = _detect_live_provenance(warehouse_manifest, discovery_manifest, kenpom_pit_dir)
    fc_meta = _scan_forecasts_metadata(paper_dir / "forecasts.jsonl", now_iso)

    sb = scoreboard
    if sb is None:
        sb = _safe_read_json(paper_dir / "scoreboard_latest.json") or {}

    quotes = _safe_read_json(paper_dir / "current_quotes_latest.json") or {}
    latest_quote_utc: Optional[str] = None
    if isinstance(quotes, dict):
        for qv in quotes.values():
            if isinstance(qv, dict):
                qts = str(qv.get("quote_utc") or "")
                if qts and (not latest_quote_utc or qts > latest_quote_utc):
                    latest_quote_utc = qts

    all_time_by_mv = ((sb.get("windows") or {}).get("all_time") or {}).get("by_model_version") or {}

    enriched_models: List[Dict[str, Any]] = []
    for m in reg.get("models") or []:
        agent = str(m["agent"]).lower()
        sport = str(m["sport"]).upper()
        mv = str(m["model_version"])
        role = str(m["model_role"])

        fm = fc_meta.get((agent, sport, mv), {})
        perf = all_time_by_mv.get(f"{agent} | {mv}") or {}

        cfg_hash = hashlib.sha256(json.dumps(m, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        artifact_hash = fm.get("artifact_hash") or f"cfg:{cfg_hash}"

        upcoming_n = len(fm.get("upcoming_game_ids") or set())
        total_fc = int(fm.get("forecasts_count") or 0)
        last_inf = fm.get("last_inference_utc")
        last_fc = fm.get("last_forecast_utc")

        if role == "PRIMARY_ACTIVE":
            eligibility = "ELIGIBLE_PRIMARY"
            unavail_reason = m.get("unavailable_reason")
            if total_fc == 0:
                unavail_reason = unavail_reason or "No forecasts written yet by registered runner"
        elif role == "PROSPECTIVE_EXPERIMENTAL":
            eligibility = "ELIGIBLE_PROSPECTIVE_EXPERIMENTAL"
            unavail_reason = m.get("unavailable_reason")
            if total_fc == 0:
                unavail_reason = unavail_reason or "Registered prospective challenger — awaiting first scheduled forecast tick"
        elif role == "SECONDARY_VARIANT":
            eligibility = "ELIGIBLE_VARIANT_NO_VOTE"
            unavail_reason = m.get("unavailable_reason")
        elif role == "UNAVAILABLE":
            eligibility = "UNAVAILABLE"
            unavail_reason = m.get("unavailable_reason") or "Model runner unavailable"
        elif role == "RESEARCH_OFFLINE":
            eligibility = "RESEARCH_PENDING"
            unavail_reason = m.get("unavailable_reason") or "Offline research candidate"
        else:
            eligibility = "DEPRECATED_LEGACY_QUARANTINED"
            unavail_reason = "Deprecated legacy cache/clone model — excluded from Official Plays & Consensus"

        enriched_models.append(
            {
                "model_id": m["model_id"],
                "agent": agent,
                "sport": sport,
                "markets": list(m.get("markets") or []),
                "model_version": mv,
                "display_name": m.get("display_name") or mv,
                "model_role": role,
                "family": m.get("family") or "unknown",
                "artifact_hash": artifact_hash,
                "training_cutoff": m.get("training_cutoff"),
                "data_cutoff_utc": fm.get("data_cutoff_utc"),
                "warehouse_release": prov["warehouse_release"] if m.get("uses_raw_warehouse") else "NONE (legacy cache)",
                "kenpom_usage": bool(m.get("kenpom_usage")),
                "kenpom_snapshot_date": prov["kenpom_snapshot_date"] if m.get("kenpom_usage") else None,
                "discovery_lab_usage": bool(m.get("discovery_lab_usage")),
                "discovery_lab_release": prov["discovery_lab_release"] if m.get("discovery_lab_usage") else None,
                "market_data_source": m.get("market_data_source"),
                "forecast_timestamp_utc": last_fc,
                "quote_timestamp_utc": latest_quote_utc,
                "last_successful_inference_utc": last_inf,
                "forecasts_recorded": total_fc,
                "upcoming_games_forecast": upcoming_n,
                "eligibility": eligibility,
                "unavailable_reason": unavail_reason,
                "calibration_status": m.get("calibration_status"),
                "validation_status": m.get("validation_status"),
                "all_time_record": {
                    "issued_plays": int(perf.get("issued_plays") or 0),
                    "settled_plays": int(perf.get("settled_plays") or 0),
                    "wins": int(perf.get("wins") or 0),
                    "losses": int(perf.get("losses") or 0),
                    "pushes": int(perf.get("pushes") or 0),
                    "voids": int(perf.get("voids") or 0),
                    "win_rate_pct": perf.get("win_rate_pct"),
                    "units_pnl": perf.get("units_pnl", 0.0),
                    "roi_pct": perf.get("paper_roi_pct"),
                    "avg_clv_cents": perf.get("avg_clv_cents"),
                    "clv_n": int(perf.get("clv_n") or 0),
                },
                "notes": m.get("notes") or "",
            }
        )

    primary_matrix: Dict[str, Dict[str, Dict[str, Any]]] = {sp: {} for sp in SPORTS}
    for em in enriched_models:
        if em["model_role"] == "PRIMARY_ACTIVE" and em["sport"] in primary_matrix:
            primary_matrix[em["sport"]][em["agent"]] = {
                "model_version": em["model_version"],
                "artifact_hash": em["artifact_hash"],
                "markets": em["markets"],
                "validation_status": em["validation_status"],
                "upcoming_games_forecast": em["upcoming_games_forecast"],
                "last_successful_inference_utc": em["last_successful_inference_utc"],
                "eligibility": em["eligibility"],
            }

    return {
        "schema_version": reg.get("schema_version", "2.0"),
        "generated_utc": now_iso,
        "registry_path": str(registry_path),
        "tracking_start_utc": reg.get("tracking_start_utc"),
        "tracking_start_label": reg.get("tracking_start_label"),
        "vote_policy": reg.get("vote_policy"),
        "fee_schedule": reg.get("fee_schedule"),
        "live_provenance": prov,
        "summary": {
            "primary_active_count": sum(1 for m in enriched_models if m["model_role"] == "PRIMARY_ACTIVE"),
            "prospective_experimental_count": sum(1 for m in enriched_models if m["model_role"] == "PROSPECTIVE_EXPERIMENTAL"),
            "secondary_variant_count": sum(1 for m in enriched_models if m["model_role"] == "SECONDARY_VARIANT"),
            "unavailable_count": sum(1 for m in enriched_models if m["model_role"] == "UNAVAILABLE"),
            "research_offline_count": sum(1 for m in enriched_models if m["model_role"] == "RESEARCH_OFFLINE"),
            "legacy_quarantined_count": sum(1 for m in enriched_models if m["model_role"] == "LEGACY_ARCHIVE"),
        },
        "primary_matrix": primary_matrix,
        "models": enriched_models,
    }
