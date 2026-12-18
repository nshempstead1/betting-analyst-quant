"""Phase 6 — Common Prediction Contract & Multi-Agent Experiment Registry.

Provides a single standardized interface for Gemini, Claude, OpenAI, and Ensemble
researchers to:
  1. Register pre-committed hypotheses (`register_experiment`) with config/data hashes.
  2. Emit standardized prediction artifacts (`write_provider_predictions`) validated
     against the `model_predictions` PyArrow schema with strict `features_available_at_ts <= decision_cutoff_ts`.
  3. Record immutable evaluation results (`record_evaluation`) without touching
     production serving defaults or another provider's workspace.
"""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import pandas as pd

from research.shared.db import DEFAULT_LAKE_ROOT, ResearchDatabase
from research.shared.schema import canonical_hash, ensure_utc, make_record_id, validate_record

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH_ROOT = REPO_ROOT / "research"
VALID_PROVIDERS: frozenset[str] = frozenset({"claude", "gemini", "openai", "ensemble", "shared"})


def provider_workspace_dir(provider: str, *, research_root: Path = RESEARCH_ROOT) -> Path:
    p = provider.lower().strip()
    if p not in VALID_PROVIDERS:
        raise ValueError(f"Unsupported provider '{provider}'. Must be one of: {sorted(VALID_PROVIDERS)}")
    return research_root / p


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = path.with_suffix(path.suffix + ".lock")
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class ResearchExperimentRegistry:
    """Append-only, file-locked experiment registry shared across all AI providers."""

    def __init__(self, registry_path: str | Path | None = None) -> None:
        self.path = Path(registry_path) if registry_path else (RESEARCH_ROOT / "shared" / "experiment_registry.jsonl")

    def list_experiments(self, *, provider: str | None = None, sport: str | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Collapse by experiment_id keeping latest status while preserving append-only audit log
        latest: dict[str, dict[str, Any]] = {}
        for r in rows:
            eid = str(r["experiment_id"])
            merged = dict(latest.get(eid, {}))
            merged.update(r)
            latest[eid] = merged
        out = list(latest.values())
        if provider:
            out = [x for x in out if str(x.get("provider", "")).lower() == provider.lower()]
        if sport:
            out = [x for x in out if str(x.get("sport", "")).upper() == sport.upper()]
        return out

    def register_experiment(
        self,
        *,
        experiment_id: str,
        provider: str,
        sport: str,
        model_version: str,
        hypothesis: str,
        config: Mapping[str, Any],
        data_snapshot_hash: str,
        horizon_bucket: str = "T-6h",
        git_commit: str = "uncommitted",
    ) -> dict[str, Any]:
        p = provider.lower().strip()
        if p not in VALID_PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'")
        rec = {
            "event_type": "REGISTERED",
            "experiment_id": experiment_id.strip(),
            "provider": p,
            "sport": sport.upper().strip(),
            "model_version": model_version.strip(),
            "hypothesis": hypothesis.strip(),
            "config_hash": canonical_hash(config, length=24),
            "data_snapshot_hash": data_snapshot_hash,
            "horizon_bucket": horizon_bucket,
            "git_commit": git_commit,
            "status": "REGISTERED",
            "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with _locked(self.path):
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec

    def record_evaluation(
        self,
        *,
        experiment_id: str,
        provider: str,
        sport: str,
        split_name: str,
        metrics: Mapping[str, Any],
        artifact_path: str | None = None,
    ) -> dict[str, Any]:
        rec = {
            "event_type": "EVALUATED",
            "experiment_id": experiment_id.strip(),
            "provider": provider.lower().strip(),
            "sport": sport.upper().strip(),
            "split_name": split_name,
            "status": "EVALUATED",
            "n_obs": metrics.get("n_obs"),
            "log_loss": metrics.get("log_loss"),
            "brier_score": metrics.get("brier_score"),
            "ece": metrics.get("ece"),
            "margin_mae": metrics.get("margin_mae"),
            "total_mae": metrics.get("total_mae"),
            "artifact_path": artifact_path,
            "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with _locked(self.path):
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return rec


def write_provider_predictions(
    *,
    provider: str,
    experiment_id: str,
    sport: str,
    model_version: str,
    config_hash: str,
    data_snapshot_hash: str,
    predictions: Sequence[Mapping[str, Any]],
    research_root: Path = RESEARCH_ROOT,
    db: ResearchDatabase | None = None,
) -> dict[str, Any]:
    """Validate and save predictions to `research/<provider>/predictions/<experiment_id>.parquet` (and optional DuckDB)."""
    ws = provider_workspace_dir(provider, research_root=research_root)
    pred_dir = ws / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)

    validated_rows: list[dict[str, Any]] = []
    for r in predictions:
        gid = str(r["game_id"])
        mt = str(r.get("market_type") or "ML").upper()
        side = str(r.get("side") or "HOME").upper()
        hb = str(r.get("horizon_bucket") or "T-6h")
        pid = make_record_id("model_predictions", experiment_id, gid, mt, side, hb)
        cutoff = ensure_utc(r["decision_cutoff_ts"])
        row = {
            "record_id": pid,
            "sport": sport.upper(),
            "season": int(r["season"]),
            "source": f"model:{provider.lower()}:{model_version}",
            "event_ts": ensure_utc(r["event_ts"]),
            "published_ts": cutoff,
            "ingested_ts": now_utc,
            "available_at_ts": cutoff,
            "data_version": "v1",
            "quality_flags": r.get("quality_flags") or [],
            "prediction_id": pid,
            "experiment_id": experiment_id,
            "provider": provider.lower(),
            "model_version": model_version,
            "config_hash": config_hash,
            "data_snapshot_hash": data_snapshot_hash,
            "game_id": gid,
            "market_type": mt,
            "side": side,
            "line": r.get("line"),
            "decision_cutoff_ts": cutoff,
            "horizon_bucket": hb,
            "raw_prob": float(r["raw_prob"]),
            "calibrated_prob": float(r.get("calibrated_prob", r["raw_prob"])),
            "pred_margin_home": r.get("pred_margin_home"),
            "pred_total": r.get("pred_total"),
            "uncertainty_std": r.get("uncertainty_std"),
            "is_holdout": bool(r.get("is_holdout", False)),
            "features_available_at_ts": ensure_utc(r["features_available_at_ts"]),
        }
        validated_rows.append(validate_record("model_predictions", row))

    out_path = pred_dir / f"{experiment_id}.parquet"
    pd.DataFrame(validated_rows).to_parquet(out_path, index=False)

    db_write = None
    if db is not None and not db.read_only:
        db_write = db.write_records("model_predictions", validated_rows, refresh_catalog=True)

    return {
        "provider": provider.lower(),
        "experiment_id": experiment_id,
        "rows_written": len(validated_rows),
        "parquet_path": str(out_path),
        "db_write": db_write,
    }
