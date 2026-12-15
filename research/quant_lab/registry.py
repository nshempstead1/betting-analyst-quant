"""Append-Only Shared Experiment Registry & Model Registry (Offline).

Provides deterministic, file-locked append-only registries for all three AI providers
(Gemini, Claude, OpenAI) across NFL, NCAAB, NBA, and NHL:
  - `ExperimentRegistry`: pre-registration, dev evaluation results, peer review signoff
  - `ModelRegistry`: versioned candidate & frozen incumbent model catalog with SHA-256 hashes
  - Strict anti-self-approval rule: `reviewer_provider != author_provider`
"""

from __future__ import annotations

import fcntl
import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from research.quant_lab.workspace_guard import PROVIDERS, SPORTS, required_peer_reviewer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENTS_PATH = REPO_ROOT / "research" / "registry" / "experiments.jsonl"
DEFAULT_MODELS_PATH = REPO_ROOT / "research" / "registry" / "models.jsonl"

VALID_EXPERIMENT_STATUS: frozenset[str] = frozenset(
    {"REGISTERED", "EVALUATED", "PEER_REVIEWED", "ACCEPTED", "REJECTED", "INCONCLUSIVE"}
)
VALID_MODEL_ROLES: frozenset[str] = frozenset({"INCUMBENT", "CHALLENGER", "ENSEMBLE", "ARCHIVED"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


class ExperimentRegistry:
    """Append-only event-sourced registry of pre-registered & evaluated experiments."""

    def __init__(self, path: Path = DEFAULT_EXPERIMENTS_PATH) -> None:
        self.path = Path(path)

    def register(
        self,
        *,
        experiment_id: str,
        provider: str,
        sport: str,
        version: str,
        hypothesis: str,
        code_hash: str,
        data_hash: str,
        config_hash: str,
        split_id: str,
        incumbent_model_id: str,
        parent_version: str | None = None,
    ) -> dict[str, Any]:
        prov = str(provider).strip().lower()
        sp = str(sport).strip().upper()
        if prov not in PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'")
        if sp not in SPORTS:
            raise ValueError(f"Unknown sport '{sport}'")
        for nm, val in (
            ("experiment_id", experiment_id),
            ("version", version),
            ("hypothesis", hypothesis),
            ("code_hash", code_hash),
            ("data_hash", data_hash),
            ("config_hash", config_hash),
            ("split_id", split_id),
            ("incumbent_model_id", incumbent_model_id),
        ):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Missing required field '{nm}'")

        with _file_lock(self.path):
            existing = self.latest_by_id()
            if experiment_id in existing:
                raise ValueError(f"Experiment '{experiment_id}' is already registered")
            rec = {
                "event_type": "REGISTER",
                "timestamp_utc": _utc_now(),
                "experiment_id": experiment_id.strip(),
                "provider": prov,
                "sport": sp,
                "version": version.strip(),
                "parent_version": parent_version,
                "hypothesis": hypothesis.strip(),
                "code_hash": code_hash.strip(),
                "data_hash": data_hash.strip(),
                "config_hash": config_hash.strip(),
                "split_id": split_id.strip(),
                "incumbent_model_id": incumbent_model_id.strip(),
                "required_reviewer": required_peer_reviewer(prov),
                "status": "REGISTERED",
                "dev_metrics": None,
                "paired_vs_incumbent": None,
                "paired_vs_market": None,
                "review": None,
                "failure_notes": "",
            }
            _append_jsonl(self.path, rec)
            return rec

    def record_evaluation(
        self,
        *,
        experiment_id: str,
        dev_metrics: dict[str, Any],
        paired_vs_incumbent: dict[str, Any] | None = None,
        paired_vs_market: dict[str, Any] | None = None,
        cost_usd: float = 0.0,
        failure_notes: str = "",
    ) -> dict[str, Any]:
        with _file_lock(self.path):
            latest = self.latest_by_id()
            if experiment_id not in latest:
                raise KeyError(f"Unknown experiment_id '{experiment_id}'")
            prev = latest[experiment_id]
            rec = {
                **prev,
                "event_type": "EVALUATE",
                "timestamp_utc": _utc_now(),
                "status": "EVALUATED",
                "dev_metrics": dev_metrics,
                "paired_vs_incumbent": paired_vs_incumbent,
                "paired_vs_market": paired_vs_market,
                "cost_usd": round(float(cost_usd), 4),
                "failure_notes": str(failure_notes or ""),
            }
            _append_jsonl(self.path, rec)
            return rec

    def record_peer_review(
        self,
        *,
        experiment_id: str,
        reviewer_provider: str,
        decision: str,
        notes: str,
        reproduced: bool,
    ) -> dict[str, Any]:
        rev = str(reviewer_provider).strip().lower()
        dec = str(decision).strip().upper()
        if dec not in {"ACCEPTED", "REJECTED", "INCONCLUSIVE"}:
            raise ValueError(f"Invalid review decision '{decision}'")
        with _file_lock(self.path):
            latest = self.latest_by_id()
            if experiment_id not in latest:
                raise KeyError(f"Unknown experiment_id '{experiment_id}'")
            prev = latest[experiment_id]
            if rev == prev["provider"]:
                raise PermissionError(f"Self-approval prohibited: '{rev}' cannot review its own experiment")
            if rev not in PROVIDERS and rev != "auditor":
                raise ValueError(f"Invalid reviewer '{reviewer_provider}'")
            rec = {
                **prev,
                "event_type": "PEER_REVIEW",
                "timestamp_utc": _utc_now(),
                "status": dec,
                "review": {
                    "reviewer": rev,
                    "decision": dec,
                    "reproduced": bool(reproduced),
                    "notes": str(notes or "").strip(),
                    "reviewed_utc": _utc_now(),
                },
            }
            _append_jsonl(self.path, rec)
            return rec

    def history(self) -> list[dict[str, Any]]:
        return _read_jsonl(self.path)

    def latest_by_id(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for row in _read_jsonl(self.path):
            eid = row.get("experiment_id")
            if eid:
                out[eid] = row
        return out


class ModelRegistry:
    """Append-only versioned model registry tracking frozen incumbents & provider challengers."""

    def __init__(self, path: Path = DEFAULT_MODELS_PATH) -> None:
        self.path = Path(path)

    def register_model(
        self,
        *,
        model_id: str,
        provider: str,
        sport: str,
        version: str,
        role: str,
        config_path: str,
        config_sha256: str,
        code_sha: str,
        experiment_id: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        prov = str(provider).strip().lower()
        sp = str(sport).strip().upper()
        rl = str(role).strip().upper()
        if prov not in (*PROVIDERS, "incumbent", "ensemble"):
            raise ValueError(f"Invalid model provider '{provider}'")
        if sp not in (*SPORTS, "NFL_PROPS"):
            raise ValueError(f"Invalid sport '{sport}'")
        if rl not in VALID_MODEL_ROLES:
            raise ValueError(f"Invalid role '{role}'")
        with _file_lock(self.path):
            existing = self.latest_by_id()
            if model_id in existing and existing[model_id].get("role") == "INCUMBENT":
                raise PermissionError(f"Frozen incumbent model '{model_id}' is immutable and cannot be overwritten")
            rec = {
                "timestamp_utc": _utc_now(),
                "model_id": model_id.strip(),
                "provider": prov,
                "sport": sp,
                "version": version.strip(),
                "role": rl,
                "config_path": config_path.strip(),
                "config_sha256": config_sha256.strip(),
                "code_sha": code_sha.strip(),
                "experiment_id": experiment_id,
                "notes": str(notes or "").strip(),
            }
            _append_jsonl(self.path, rec)
            return rec

    def latest_by_id(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for row in _read_jsonl(self.path):
            mid = row.get("model_id")
            if mid:
                out[mid] = row
        return out
