"""Multi-Provider Atomic Research Task Queue (Offline, File-Locked JSONL).

Allows Gemini, Claude, and OpenAI to independently inspect open tasks, claim
research assignments (respecting prerequisite task dependencies and preventing
double-claims), attach branch/commit/metric reports, and transition tasks into
independent cross-provider peer review.
"""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from research.quant_lab.workspace_guard import PROVIDERS, SPORTS, required_peer_reviewer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUEUE_PATH = REPO_ROOT / "research" / "queue" / "tasks.jsonl"

VALID_TASK_STATUS: frozenset[str] = frozenset(
    {"OPEN", "CLAIMED", "IN_REVIEW", "COMPLETED", "BLOCKED", "REJECTED"}
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def _lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lp = path.with_suffix(path.suffix + ".lock")
    with lp.open("a+", encoding="utf-8") as fh:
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


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


class TaskQueue:
    """Append-only event-sourced research task queue with atomic claim locking."""

    def __init__(self, path: Path = DEFAULT_QUEUE_PATH) -> None:
        self.path = Path(path)

    def latest_by_id(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for row in _read_jsonl(self.path):
            tid = row.get("task_id")
            if tid:
                out[tid] = row
        return out

    def create_task(
        self,
        *,
        task_id: str,
        title: str,
        sport: str,
        scope: str,
        priority: str = "P1",
        eligible_providers: Sequence[str] = PROVIDERS,
        depends_on: Sequence[str] = (),
        acceptance_criteria: Sequence[str] = (),
        created_by: str = "coordinator",
    ) -> dict[str, Any]:
        sp = str(sport).strip().upper()
        if sp not in (*SPORTS, "ALL", "MM_SIM", "INFRA"):
            raise ValueError(f"Unknown sport/domain '{sport}'")
        provs = tuple(sorted({str(p).strip().lower() for p in eligible_providers}))
        if not provs or any(p not in PROVIDERS for p in provs):
            raise ValueError(f"Invalid eligible_providers: {eligible_providers}")

        with _lock(self.path):
            latest = self.latest_by_id()
            if task_id in latest:
                raise ValueError(f"Task '{task_id}' already exists")
            rec = {
                "event_type": "CREATE",
                "timestamp_utc": _utc_now(),
                "task_id": task_id.strip(),
                "title": title.strip(),
                "sport": sp,
                "scope": scope.strip(),
                "priority": str(priority).strip().upper(),
                "eligible_providers": list(provs),
                "depends_on": list(depends_on),
                "acceptance_criteria": list(acceptance_criteria),
                "created_by": str(created_by).strip().lower(),
                "status": "OPEN",
                "claimed_by": None,
                "claimed_utc": None,
                "branch": None,
                "experiment_id": None,
                "result_summary": None,
                "reviewer_provider": None,
                "review_notes": None,
            }
            _append_jsonl(self.path, rec)
            return rec

    def claim_task(
        self,
        *,
        task_id: str,
        provider: str,
        branch: str,
    ) -> dict[str, Any]:
        prov = str(provider).strip().lower()
        if prov not in PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'")
        with _lock(self.path):
            latest = self.latest_by_id()
            if task_id not in latest:
                raise KeyError(f"Unknown task_id '{task_id}'")
            t = latest[task_id]
            if t["status"] != "OPEN":
                raise RuntimeError(f"Task '{task_id}' is not OPEN (current status: {t['status']}, owner: {t.get('claimed_by')})")
            if prov not in t.get("eligible_providers", []):
                raise PermissionError(f"Provider '{prov}' is not eligible for task '{task_id}'")
            unmet = [d for d in t.get("depends_on", []) if latest.get(d, {}).get("status") != "COMPLETED"]
            if unmet:
                raise RuntimeError(f"Task '{task_id}' has unmet dependencies: {unmet}")

            rec = {
                **t,
                "event_type": "CLAIM",
                "timestamp_utc": _utc_now(),
                "status": "CLAIMED",
                "claimed_by": prov,
                "claimed_utc": _utc_now(),
                "branch": branch.strip(),
                "reviewer_provider": required_peer_reviewer(prov),
            }
            _append_jsonl(self.path, rec)
            return rec

    def report_result(
        self,
        *,
        task_id: str,
        provider: str,
        experiment_id: str,
        commit_sha: str,
        result_summary: dict[str, Any],
    ) -> dict[str, Any]:
        prov = str(provider).strip().lower()
        with _lock(self.path):
            latest = self.latest_by_id()
            if task_id not in latest:
                raise KeyError(f"Unknown task_id '{task_id}'")
            t = latest[task_id]
            if t.get("claimed_by") != prov or t.get("status") != "CLAIMED":
                raise PermissionError(f"Only active claimant '{t.get('claimed_by')}' can report result for '{task_id}'")
            rec = {
                **t,
                "event_type": "REPORT",
                "timestamp_utc": _utc_now(),
                "status": "IN_REVIEW",
                "experiment_id": experiment_id.strip(),
                "commit_sha": commit_sha.strip(),
                "result_summary": result_summary,
            }
            _append_jsonl(self.path, rec)
            return rec

    def complete_review(
        self,
        *,
        task_id: str,
        reviewer: str,
        approved: bool,
        review_notes: str,
    ) -> dict[str, Any]:
        rev = str(reviewer).strip().lower()
        with _lock(self.path):
            latest = self.latest_by_id()
            if task_id not in latest:
                raise KeyError(f"Unknown task_id '{task_id}'")
            t = latest[task_id]
            if t.get("status") != "IN_REVIEW":
                raise RuntimeError(f"Task '{task_id}' is not IN_REVIEW (status={t.get('status')})")
            if rev == t.get("claimed_by"):
                raise PermissionError(f"Self-review prohibited: '{rev}' cannot approve its own task '{task_id}'")
            if rev not in (*PROVIDERS, "auditor"):
                raise ValueError(f"Unknown reviewer '{reviewer}'")
            rec = {
                **t,
                "event_type": "REVIEW",
                "timestamp_utc": _utc_now(),
                "status": "COMPLETED" if approved else "REJECTED",
                "reviewer_provider": rev,
                "review_notes": str(review_notes or "").strip(),
            }
            _append_jsonl(self.path, rec)
            return rec

    def list_available(self, provider: str) -> list[dict[str, Any]]:
        prov = str(provider).strip().lower()
        latest = self.latest_by_id()
        avail: list[dict[str, Any]] = []
        for t in latest.values():
            if t.get("status") != "OPEN":
                continue
            if prov not in t.get("eligible_providers", []):
                continue
            unmet = [d for d in t.get("depends_on", []) if latest.get(d, {}).get("status") != "COMPLETED"]
            if not unmet:
                avail.append(t)
        return sorted(avail, key=lambda x: (x.get("priority", "P9"), x.get("task_id", "")))
