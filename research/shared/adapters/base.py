"""Base Adapter Contract & Provider Metadata Registry for Shared Research Lake.

Safety & Compliance Rules Enforced in Base Class:
  1. Strictly read-only (zero trading endpoints, zero signing headers, zero order calls).
  2. Never prints, logs, or serializes any API key or credential value.
  3. Paid/credit-consuming endpoints require explicit `allow_paid_credits=True` AND a
     configured env var — otherwise they safely fall back to deterministic offline fixtures
     or raise a clean `ProviderUnavailableError` without making network calls.
  4. Raw payload retention is gated by `spec.allow_raw_retention` to respect licensing terms
     (e.g., KenPom and CBBD prohibit public redistribution of raw responses).
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from research.shared.db import ResearchDatabase


class ProviderUnavailableError(RuntimeError):
    """Raised when a live provider fetch cannot run (missing key, paid gate, or offline mode)."""


@dataclass(frozen=True)
class ProviderSpec:
    provider_id: str
    display_name: str
    sports: tuple[str, ...]
    target_tables: tuple[str, ...]
    official_docs_url: str
    base_url: str
    auth_env_var: str | None
    requires_paid_subscription: bool
    consumes_paid_credits: bool
    cost_summary: str
    license_notes: str
    allow_raw_retention: bool
    historical_depth: str
    timestamp_granularity: str

    def is_credential_configured(self) -> bool:
        """Return True iff the required env var is non-empty (NEVER exposes value)."""
        if not self.auth_env_var:
            return True
        return bool(os.environ.get(self.auth_env_var, "").strip())

    def to_coverage_row(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "sports": list(self.sports),
            "target_tables": list(self.target_tables),
            "official_docs_url": self.official_docs_url,
            "auth_env_var": self.auth_env_var or "NONE (Public)",
            "credential_configured": self.is_credential_configured(),
            "requires_paid_subscription": self.requires_paid_subscription,
            "consumes_paid_credits": self.consumes_paid_credits,
            "cost_summary": self.cost_summary,
            "license_notes": self.license_notes,
            "allow_raw_retention": self.allow_raw_retention,
            "historical_depth": self.historical_depth,
            "timestamp_granularity": self.timestamp_granularity,
        }


@dataclass
class AdapterResult:
    provider_id: str
    mode: str  # "offline_fixture" | "live" | "local_cache"
    records_by_table: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    raw_payloads: list[tuple[str, Any]] = field(default_factory=list)
    estimated_credits_used: int = 0
    warnings: list[str] = field(default_factory=list)
    captured_ts: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def total_records(self) -> int:
        return sum(len(v) for v in self.records_by_table.values())


class BaseProviderAdapter(ABC):
    """Abstract base class for all read-only research data provider adapters."""

    spec: ProviderSpec

    def __init__(self, *, allow_paid_credits: bool = False, timeout_seconds: int = 20) -> None:
        self.allow_paid_credits = bool(allow_paid_credits)
        self.timeout_seconds = int(timeout_seconds)

    def _get_api_key(self) -> str | None:
        if not self.spec.auth_env_var:
            return None
        val = os.environ.get(self.spec.auth_env_var, "").strip()
        return val or None

    def _require_live_authorization(self) -> str | None:
        key = self._get_api_key()
        if self.spec.auth_env_var and not key:
            raise ProviderUnavailableError(
                f"{self.spec.display_name} requires env var {self.spec.auth_env_var} (not set). "
                "Use mode='offline_fixture' for offline testing."
            )
        if self.spec.consumes_paid_credits and not self.allow_paid_credits:
            raise ProviderUnavailableError(
                f"{self.spec.display_name} consumes paid API credits. Pass allow_paid_credits=True "
                "only after explicit budget approval."
            )
        return key

    @abstractmethod
    def fetch_offline_fixture(self, **kwargs: Any) -> AdapterResult:
        """Return realistic, clearly-labeled offline fixture records for deterministic tests."""

    @abstractmethod
    def fetch_live(self, **kwargs: Any) -> AdapterResult:
        """Fetch live public or authorized API data and normalize to canonical research schemas."""

    def fetch(self, *, offline: bool = True, **kwargs: Any) -> AdapterResult:
        if offline:
            return self.fetch_offline_fixture(**kwargs)
        return self.fetch_live(**kwargs)

    def ingest_into_db(
        self,
        db: ResearchDatabase,
        *,
        offline: bool = True,
        batch_prefix: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Fetch records and write them incrementally & idempotently into `ResearchDatabase`."""
        res = self.fetch(offline=offline, **kwargs)
        archived_paths: list[str] = []
        for dataset, payload in res.raw_payloads:
            p = db.archive_raw_payload(
                self.spec.provider_id,
                dataset,
                payload,
                allow_raw_retention=self.spec.allow_raw_retention,
                captured_ts=res.captured_ts,
            )
            if p is not None:
                archived_paths.append(str(p))

        writes: dict[str, Any] = {}
        for table, rows in res.records_by_table.items():
            bkey = f"{batch_prefix}:{self.spec.provider_id}:{table}" if batch_prefix else None
            writes[table] = db.write_records(table, rows, batch_key=bkey, refresh_catalog=False)
        db.refresh_views()
        return {
            "provider_id": self.spec.provider_id,
            "mode": res.mode,
            "writes": writes,
            "raw_archived": len(archived_paths),
            "allow_raw_retention": self.spec.allow_raw_retention,
            "estimated_credits_used": res.estimated_credits_used,
            "warnings": res.warnings,
        }
