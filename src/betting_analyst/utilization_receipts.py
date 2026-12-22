"""Programmatic Dataset Access Tracking, Training Receipts & Data Utilization Matrix Engine (DEC-020).

Enforces the core verification principle:
- A file existing on disk is NOT evidence of utilization.
- Importing a data loader is NOT evidence of utilization.
- Every training & inference run MUST wrap file reads through `DatasetAccessTracker`
  and emit a machine-verified `ModelUtilizationReceipt` recording actual files opened,
  SHA-256 content hashes, dataset release IDs, raw rows processed, unique games,
  generated vs training vs live-inference feature lists, excluded datasets & reasons,
  artifact SHA-256, code commit, and strict 7-stage lifecycle status:
    DATA_AVAILABLE -> DATA_VERIFIED -> DATA_CONSUMED -> MODEL_TRAINED ->
    HISTORICALLY_TESTED -> PROSPECTIVELY_ACTIVE -> OFFICIALLY_GRADED
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import polars as pl

LIFECYCLE_STAGES = (
    "DATA_AVAILABLE",
    "DATA_VERIFIED",
    "DATA_CONSUMED",
    "MODEL_TRAINED",
    "HISTORICALLY_TESTED",
    "PROSPECTIVELY_ACTIVE",
    "OFFICIALLY_GRADED",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DatasetAccessEvent:
    path: str
    resolved_path: str
    store: str
    release_id: Optional[str]
    sport: Optional[str]
    source: Optional[str]
    season: Optional[str]
    data_class: str
    sha256: str
    rows_read: int
    cols_read: int
    accessed_utc: str


class DatasetAccessTracker:
    """Instrumentation wrapper proving exact files, hashes, and row counts read by a model."""

    def __init__(self, *, allowed_data_classes: Optional[Sequence[str]] = None) -> None:
        self.allowed_data_classes = set(allowed_data_classes) if allowed_data_classes else None
        self.events: List[DatasetAccessEvent] = []
        self.excluded: List[Dict[str, str]] = []
        self._release_ids: Dict[str, str] = {}

    def record_exclusion(self, dataset: str, reason: str) -> None:
        self.excluded.append({"dataset": dataset, "reason": reason})

    def read_parquet(
        self,
        path: pathlib.Path | str,
        *,
        store: str,
        release_id: Optional[str],
        data_class: str,
        sport: Optional[str] = None,
        source: Optional[str] = None,
        season: Optional[str] = None,
        columns: Optional[Sequence[str]] = None,
    ) -> pl.DataFrame:
        if self.allowed_data_classes is not None and data_class not in self.allowed_data_classes:
            raise PermissionError(
                f"DatasetAccessTracker blocked data_class={data_class} ({path}); allowed={sorted(self.allowed_data_classes)}"
            )
        p = pathlib.Path(path)
        resolved = p.resolve()
        digest = sha256_file(resolved)
        if columns is not None:
            lf = pl.scan_parquet(resolved)
            avail = set(lf.collect_schema().names())
            use_cols = [c for c in columns if c in avail]
            df = lf.select(use_cols).collect()
        else:
            df = pl.read_parquet(resolved)
        if release_id:
            self._release_ids[store] = release_id
        self.events.append(
            DatasetAccessEvent(
                path=str(p),
                resolved_path=str(resolved),
                store=store,
                release_id=release_id,
                sport=sport,
                source=source,
                season=str(season) if season is not None else None,
                data_class=data_class,
                sha256=digest,
                rows_read=int(df.height),
                cols_read=int(df.width),
                accessed_utc=utc_now_iso(),
            )
        )
        return df

    def read_json(
        self,
        path: pathlib.Path | str,
        *,
        store: str,
        release_id: Optional[str],
        data_class: str,
        sport: Optional[str] = None,
        source: Optional[str] = None,
        season: Optional[str] = None,
    ) -> Any:
        if self.allowed_data_classes is not None and data_class not in self.allowed_data_classes:
            raise PermissionError(
                f"DatasetAccessTracker blocked data_class={data_class} ({path}); allowed={sorted(self.allowed_data_classes)}"
            )
        p = pathlib.Path(path)
        resolved = p.resolve()
        digest = sha256_file(resolved)
        data = json.loads(resolved.read_text(encoding="utf-8"))
        n_rows = len(data) if isinstance(data, list) else (len(data.get("data", [])) if isinstance(data, dict) and isinstance(data.get("data"), list) else 1)
        if release_id:
            self._release_ids[store] = release_id
        self.events.append(
            DatasetAccessEvent(
                path=str(p),
                resolved_path=str(resolved),
                store=store,
                release_id=release_id,
                sport=sport,
                source=source,
                season=str(season) if season is not None else None,
                data_class=data_class,
                sha256=digest,
                rows_read=int(n_rows),
                cols_read=0,
                accessed_utc=utc_now_iso(),
            )
        )
        return data

    def read_csv(
        self,
        path: pathlib.Path | str,
        *,
        store: str,
        release_id: Optional[str],
        data_class: str,
        sport: Optional[str] = None,
        source: Optional[str] = None,
        season: Optional[str] = None,
    ) -> Any:
        if self.allowed_data_classes is not None and data_class not in self.allowed_data_classes:
            raise PermissionError(
                f"DatasetAccessTracker blocked data_class={data_class} ({path}); allowed={sorted(self.allowed_data_classes)}"
            )
        import pandas as pd
        p = pathlib.Path(path)
        resolved = p.resolve()
        digest = sha256_file(resolved)
        df = pd.read_csv(resolved)
        if release_id:
            self._release_ids[store] = release_id
        self.events.append(
            DatasetAccessEvent(
                path=str(p),
                resolved_path=str(resolved),
                store=store,
                release_id=release_id,
                sport=sport,
                source=source,
                season=str(season) if season is not None else None,
                data_class=data_class,
                sha256=digest,
                rows_read=int(len(df)),
                cols_read=int(len(df.columns)),
                accessed_utc=utc_now_iso(),
            )
        )
        return df

    def summary(self) -> Dict[str, Any]:
        return {
            "release_ids": dict(self._release_ids),
            "files_consumed_count": len(self.events),
            "raw_rows_processed": sum(e.rows_read for e in self.events),
            "seasons_consumed": sorted({e.season for e in self.events if e.season}),
            "sources_consumed": sorted({e.source for e in self.events if e.source}),
            "data_classes_consumed": sorted({e.data_class for e in self.events}),
            "excluded_datasets": list(self.excluded),
            "access_log": [asdict(e) for e in self.events],
        }


@dataclass
class ModelUtilizationReceipt:
    schema_version: str = "2.0"
    model_owner: str = ""
    sport: str = ""
    model_version: str = ""
    model_architecture: str = ""
    model_family: str = ""  # FUNDAMENTAL | ENHANCED | MARKET_INFORMED | MARKET_RESIDUAL | BASELINE
    lifecycle_stage: str = "MODEL_TRAINED"
    dataset_release_ids: Dict[str, str] = field(default_factory=dict)
    files_consumed_count: int = 0
    sources_consumed: List[str] = field(default_factory=list)
    historical_seasons_consumed: List[str] = field(default_factory=list)
    raw_rows_processed: int = 0
    unique_historical_games_processed: int = 0
    training_examples_generated: int = 0
    oos_games_evaluated: int = 0
    features_generated: List[str] = field(default_factory=list)
    features_passed_to_training: List[str] = field(default_factory=list)
    features_used_at_live_inference: List[str] = field(default_factory=list)
    excluded_datasets_and_reasons: List[Dict[str, str]] = field(default_factory=list)
    last_successful_training_utc: Optional[str] = None
    last_successful_inference_utc: Optional[str] = None
    model_artifact_path: Optional[str] = None
    model_artifact_sha256: Optional[str] = None
    code_commit: Optional[str] = None
    training_config: Dict[str, Any] = field(default_factory=dict)
    test_results: Dict[str, Any] = field(default_factory=dict)
    prospective_registration_status: str = "NOT_YET_REGISTERED"
    execution_os_user: str = ""
    programmatic_evidence_verified: bool = True
    access_log_sample: List[Dict[str, Any]] = field(default_factory=list)
    access_log_sha256: Optional[str] = None

    def save(self, dest: pathlib.Path) -> pathlib.Path:
        if self.lifecycle_stage not in LIFECYCLE_STAGES:
            raise ValueError(f"Invalid lifecycle_stage: {self.lifecycle_stage}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        tmp = dest.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, dest)
        return dest


def validate_receipt(receipt_path: pathlib.Path) -> Dict[str, Any]:
    """Validate that a receipt contains programmatic evidence of actual data consumption."""
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    errors: List[str] = []
    if data.get("files_consumed_count", 0) <= 0:
        errors.append("files_consumed_count <= 0 (no verified file reads)")
    if data.get("raw_rows_processed", 0) <= 0:
        errors.append("raw_rows_processed <= 0")
    if data.get("unique_historical_games_processed", 0) <= 0:
        errors.append("unique_historical_games_processed <= 0")
    if not data.get("features_passed_to_training"):
        errors.append("features_passed_to_training empty")
    if data.get("lifecycle_stage") not in LIFECYCLE_STAGES:
        errors.append(f"invalid lifecycle_stage {data.get('lifecycle_stage')}")
    if data.get("model_family") == "FUNDAMENTAL":
        # Ensure zero vendor/market leakage in fundamental receipts
        for ev in data.get("access_log_sample") or []:
            dc = str(ev.get("data_class", ""))
            if dc in ("MARKET_PRICE_PREGAME", "VENDOR_DERIVED", "VENDOR_DERIVED_UNVERIFIED_PIT", "SETTLEMENT_OUTCOME"):
                errors.append(f"FUNDAMENTAL model accessed forbidden data_class={dc}")
    return {"ok": len(errors) == 0, "errors": errors, "receipt": str(receipt_path)}
