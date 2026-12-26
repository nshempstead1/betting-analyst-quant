"""Claude's persistent trial ledger and start-of-session brief.

The shared registry stores one row per experiment, so it cannot show that a result was the
best of 28 attempts. This ledger records every configuration scored against a split. The
count feeds `evaluation.stats.reality_check`, and tells the next session how worn a split is.

The ledger is an append-only file in git, so it survives sessions, restarts and lost servers.
Findings, hand-offs and tasks stay in the shared stores; `brief()` only reads them.

    PYTHONPATH=.:src python -m research.providers.claude.memory.ledger
"""

from __future__ import annotations

import fcntl
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from research.quant_lab.memory import ResearchMemory
from research.quant_lab.task_queue import TaskQueue

HERE = Path(__file__).resolve().parent
TRIALS_PATH = HERE / "trials.jsonl"
NOTES_PATH = HERE / "NOTES.md"


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def record_trials(
    *,
    sport: str,
    split_id: str,
    experiment_id: str,
    variants: Iterable[str],
    metric: str = "final_log_loss",
    path: Path = TRIALS_PATH,
) -> int:
    """Append one row per variant not yet recorded for this split. Returns how many were new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        fh.seek(0)
        seen = {(r["split_id"], r["variant"]) for r in map(json.loads, filter(str.strip, fh))}
        new = [v for v in dict.fromkeys(variants) if (split_id, v) not in seen]
        for variant in new:
            row = {
                "utc": stamp,
                "sport": sport.upper(),
                "split_id": split_id,
                "experiment_id": experiment_id,
                "variant": variant,
                "metric": metric,
            }
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return len(new)


def trials_on_split(split_id: str, path: Path = TRIALS_PATH) -> int:
    return sum(r["split_id"] == split_id for r in _rows(Path(path)))


def brief(
    *,
    trials_path: Path = TRIALS_PATH,
    notes_path: Path = NOTES_PATH,
    memory: ResearchMemory | None = None,
    queue: TaskQueue | None = None,
) -> str:
    """Everything a fresh session needs before it starts work."""
    memory, queue = memory or ResearchMemory(), queue or TaskQueue()
    lines = [Path(notes_path).read_text(encoding="utf-8").strip()] if Path(notes_path).exists() else []

    lines += ["", "## Trials already spent on each split"]
    for split in sorted({r["split_id"] for r in _rows(Path(trials_path))}):
        lines.append(f"- {split}: {trials_on_split(split, trials_path)}")

    lines += ["", "## Do not repeat"]
    lines += [f"- {r['finding_id']}: {r['summary']}" for r in memory.query_findings(do_not_repeat_only=True)]

    lines += ["", "## Hand-offs waiting for Claude"]
    lines += [
        f"- {h['handoff_id']} from {h['from_provider']}: {' '.join(h.get('open_questions') or [])}"
        for h in memory.list_handoffs(to_provider="claude", status="OPEN")
    ]

    lines += ["", "## Tasks Claude can claim"]
    lines += [f"- {t['task_id']} [{t['priority']}] {t['title']}" for t in queue.list_available("claude")]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(brief())
