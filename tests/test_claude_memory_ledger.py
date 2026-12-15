"""Claude's trial ledger must persist, deduplicate and drive a usable session brief."""

from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from research.providers.claude.memory.ledger import brief, record_trials, trials_on_split
from research.quant_lab.memory import ResearchMemory
from research.quant_lab.task_queue import TaskQueue


class TrialLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "trials.jsonl"

    def _add(self, split: str, variants: list[str]) -> int:
        return record_trials(sport="nfl", split_id=split, experiment_id="e", variants=variants, path=self.path)

    def test_counts_persist_and_repeats_are_not_double_counted(self) -> None:
        self.assertEqual(self._add("s1", ["a", "b", "b"]), 2)
        self.assertEqual(self._add("s1", ["b", "c"]), 1)
        self.assertEqual(self._add("s2", ["a"]), 1)
        self.assertEqual((trials_on_split("s1", self.path), trials_on_split("s2", self.path)), (3, 1))

    def test_concurrent_writers_lose_nothing(self) -> None:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda i: self._add("s", [f"v{i}", "shared"]), range(40)))
        self.assertEqual(trials_on_split("s", self.path), 41)

    def test_brief_surfaces_notes_dead_ends_handoffs_and_tasks(self) -> None:
        self._add("split-x", ["a"])
        (self.dir / "NOTES.md").write_text("# Where things stand\n")
        memory = ResearchMemory(self.dir / "f.jsonl", self.dir / "h.jsonl")
        memory.record_finding(
            finding_id="F1", provider="claude", sport="NFL", experiment_id="e", verdict="NULL",
            summary="dead end", evidence={}, do_not_repeat=True,
        )
        memory.create_handoff(
            handoff_id="H1", from_provider="gemini", to_provider="claude", sport="NFL", experiment_id="e",
            branch="b", commit_sha="c", repro_command="r", open_questions=["why?"],
        )
        queue = TaskQueue(self.dir / "q.jsonl")
        queue.create_task(task_id="T1", title="next thing", sport="NFL", scope="s")
        text = brief(trials_path=self.path, notes_path=self.dir / "NOTES.md", memory=memory, queue=queue)
        for expected in ("Where things stand", "split-x: 1", "F1: dead end", "H1 from gemini: why?", "T1 [P1] next thing"):
            self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
