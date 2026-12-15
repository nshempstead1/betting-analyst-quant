"""Shared Append-Only Research Memory & Cross-Provider Handoff System (Offline).

Stores verified discoveries AND negative/null results in `research/memory/findings.jsonl`
and structured peer-review handoff packets in `research/memory/handoffs.jsonl` so Gemini,
Claude, and OpenAI compound institutional knowledge without repeating failed experiments.
"""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from research.quant_lab.workspace_guard import PROVIDERS, SPORTS, required_peer_reviewer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FINDINGS_PATH = REPO_ROOT / "research" / "memory" / "findings.jsonl"
DEFAULT_HANDOFFS_PATH = REPO_ROOT / "research" / "memory" / "handoffs.jsonl"

VALID_VERDICTS: frozenset[str] = frozenset({"POSITIVE", "NEGATIVE", "NULL", "LEAKAGE_ALERT", "DATA_GAP"})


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


class ResearchMemory:
    """Append-only institutional memory shared across Gemini, Claude, and OpenAI."""

    def __init__(
        self,
        findings_path: Path = DEFAULT_FINDINGS_PATH,
        handoffs_path: Path = DEFAULT_HANDOFFS_PATH,
    ) -> None:
        self.findings_path = Path(findings_path)
        self.handoffs_path = Path(handoffs_path)

    def record_finding(
        self,
        *,
        finding_id: str,
        provider: str,
        sport: str,
        experiment_id: str,
        verdict: str,
        summary: str,
        evidence: dict[str, Any],
        do_not_repeat: bool = False,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        prov = str(provider).strip().lower()
        sp = str(sport).strip().upper()
        verd = str(verdict).strip().upper()
        if prov not in (*PROVIDERS, "auditor", "shared"):
            raise ValueError(f"Unknown provider '{provider}'")
        if sp not in (*SPORTS, "ALL", "MM_SIM"):
            raise ValueError(f"Unknown sport '{sport}'")
        if verd not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict '{verdict}'; expected one of {sorted(VALID_VERDICTS)}")
        if not summary.strip():
            raise ValueError("summary is required")

        with _lock(self.findings_path):
            existing = _read_jsonl(self.findings_path)
            if any(r.get("finding_id") == finding_id for r in existing):
                raise ValueError(f"Duplicate finding_id '{finding_id}'")
            rec = {
                "timestamp_utc": _utc_now(),
                "finding_id": finding_id.strip(),
                "provider": prov,
                "sport": sp,
                "experiment_id": experiment_id.strip(),
                "verdict": verd,
                "summary": summary.strip(),
                "evidence": evidence,
                "do_not_repeat": bool(do_not_repeat),
                "tags": sorted({str(t).strip().lower() for t in (tags or []) if str(t).strip()}),
            }
            self.findings_path.parent.mkdir(parents=True, exist_ok=True)
            with self.findings_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            return rec

    def query_findings(
        self,
        *,
        sport: str | None = None,
        verdict: str | None = None,
        provider: str | None = None,
        do_not_repeat_only: bool = False,
    ) -> list[dict[str, Any]]:
        rows = _read_jsonl(self.findings_path)
        out: list[dict[str, Any]] = []
        for r in rows:
            if sport and r.get("sport") != sport.upper():
                continue
            if verdict and r.get("verdict") != verdict.upper():
                continue
            if provider and r.get("provider") != provider.lower():
                continue
            if do_not_repeat_only and not r.get("do_not_repeat"):
                continue
            out.append(r)
        return out

    def create_handoff(
        self,
        *,
        handoff_id: str,
        from_provider: str,
        sport: str,
        experiment_id: str,
        branch: str,
        commit_sha: str,
        repro_command: str,
        open_questions: list[str] | None = None,
        to_provider: str | None = None,
    ) -> dict[str, Any]:
        src = str(from_provider).strip().lower()
        dst = str(to_provider).strip().lower() if to_provider else required_peer_reviewer(src)
        if dst == src:
            raise PermissionError(f"Handoff target cannot be author '{src}'")
        with _lock(self.handoffs_path):
            rec = {
                "timestamp_utc": _utc_now(),
                "handoff_id": handoff_id.strip(),
                "from_provider": src,
                "to_provider": dst,
                "sport": str(sport).strip().upper(),
                "experiment_id": experiment_id.strip(),
                "branch": branch.strip(),
                "commit_sha": commit_sha.strip(),
                "repro_command": repro_command.strip(),
                "open_questions": list(open_questions or []),
                "status": "OPEN",
            }
            self.handoffs_path.parent.mkdir(parents=True, exist_ok=True)
            with self.handoffs_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            return rec

    def list_handoffs(self, *, to_provider: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        rows = _read_jsonl(self.handoffs_path)
        latest: dict[str, dict[str, Any]] = {}
        for r in rows:
            hid = r.get("handoff_id")
            if hid:
                latest[hid] = r
        out = list(latest.values())
        if to_provider:
            out = [r for r in out if r.get("to_provider") == to_provider.lower()]
        if status:
            out = [r for r in out if r.get("status") == status.upper()]
        return out
