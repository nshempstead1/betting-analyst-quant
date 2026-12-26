"""Claude's independent probes of the shared research controller's guarantees.

Everything runs in temporary directories with fake provider adapters; nothing here contacts
the live controller, its queue or any AI provider. As in the simulator probes,
`expectedFailure` marks a guarantee that does not hold today.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from research.quant_lab.controller import ClaudeQuantAdapter, ProviderAdapter, ProviderRunResult, SharedQuantController
from research.quant_lab.workspace_guard import required_peer_reviewer


class _FakeAdapter(ProviderAdapter):
    provider = "claude"
    cli_binary = "true"

    def __init__(self, action=lambda ws: None) -> None:
        super().__init__()
        self.action = action

    def run_task(self, *, prompt, workspace_dir, provider_home=None):
        self.action(Path(workspace_dir))
        return ProviderRunResult(ok=True, exit_code=0, duration_sec=0.1, summary="done")


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=cwd, check=True, capture_output=True,
    )


class ControllerProbes(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = self.root / "workspaces" / "claude"
        (self.ws / "src").mkdir(parents=True)
        (self.ws / "src" / "shared.py").write_text("ORIGINAL\n")
        self.own = self.ws / "research" / "providers" / "claude" / "nfl"
        self.own.mkdir(parents=True)
        (self.own / "__init__.py").write_text("")  # tracked, as in the real workspaces
        _git(self.ws, "init", "-q")
        _git(self.ws, "add", ".")
        _git(self.ws, "commit", "-qm", "base")

    def _run(self, action=lambda ws: None) -> tuple[SharedQuantController, dict]:
        ctl = SharedQuantController(
            self.root / "state",
            workspaces_dir=self.root / "workspaces",
            adapters={"claude": _FakeAdapter(action)},
            health_probe=lambda: {"mem_available_mb": 9999.0, "cli_detected": {}},
        )
        ctl.enqueue_job(job_id="j", task_id="T", provider="claude", sport="NFL", prompt="p")
        return ctl, ctl.run_next_job()

    def test_uncommitted_edit_to_shared_code_is_reverted(self) -> None:
        self._run(lambda ws: (ws / "src" / "shared.py").write_text("CHANGED\n"))
        self.assertEqual((self.ws / "src" / "shared.py").read_text(), "ORIGINAL\n")

    @unittest.expectedFailure
    def test_committed_edit_to_shared_code_is_also_caught(self) -> None:
        def edit_and_commit(ws: Path) -> None:
            (ws / "src" / "shared.py").write_text("CHANGED\n")
            _git(ws, "commit", "-qam", "outside my namespace")

        _, res = self._run(edit_and_commit)
        self.assertIn("src/shared.py", res["reverted_forbidden_paths"])

    @unittest.expectedFailure
    def test_run_that_produced_no_report_is_not_completed(self) -> None:
        # Seen live on 2026-12-15: r1-nfl-openai was marked COMPLETED twice with nothing ingested.
        ctl, _ = self._run()
        self.assertNotEqual(ctl.get_job("j")["status"], "COMPLETED")

    @unittest.expectedFailure
    def test_self_reported_metrics_are_checked_before_the_leaderboard(self) -> None:
        def claim_the_impossible(ws: Path) -> None:
            exp = {"experiment_id": "x", "sport": "NFL", "dev_metrics": {"log_loss": 0.0001, "scored_count": 1}}
            (self.own / "latest_report.json").write_text(json.dumps({"experiment": exp}))

        ctl, _ = self._run(claim_the_impossible)
        brief = ctl.state_dir / "shared" / "shared_brief.md"
        self.assertNotIn("LL=0.0001", brief.read_text() if brief.exists() else "")

    @unittest.expectedFailure
    def test_handoff_goes_to_the_assigned_reviewer(self) -> None:
        # Seen live on 2026-12-15: Claude's hand-off went to Gemini, whom Claude reviews, not to OpenAI.
        def report(ws: Path) -> None:
            (self.own / "latest_report.json").write_text(json.dumps({"handoff": {"handoff_id": "h"}}))

        ctl, _ = self._run(report)
        row = json.loads((ctl.state_dir / "shared" / "handoffs.jsonl").read_text())
        self.assertEqual(row["to_provider"], required_peer_reviewer("claude"))

    @unittest.expectedFailure
    def test_timeout_stops_the_whole_process_tree(self) -> None:
        # Seen live on 2026-12-15: a timed-out provider process kept running beside its own retry.
        pid_file = self.root / "child.pid"

        class Spawner(ProviderAdapter):
            provider = "claude"

            def build_command(self, prompt, workspace_dir):
                return ["sh", "-c", f"sleep 30 >/dev/null 2>&1 & echo $! > {pid_file}; wait"]

        Spawner(timeout_sec=1).run_task(prompt="p", workspace_dir=self.ws)
        time.sleep(0.3)
        pid = int(pid_file.read_text())
        state = Path(f"/proc/{pid}/stat")
        alive = state.exists() and state.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        if alive:
            os.kill(pid, signal.SIGKILL)
        self.assertFalse(alive)

    @unittest.expectedFailure
    def test_cached_input_tokens_are_counted(self) -> None:
        # Seen live on 2026-12-15: a 13-minute Claude run was recorded as 46 input tokens.
        usage = {"input_tokens": 46, "cache_read_input_tokens": 900_000, "cache_creation_input_tokens": 50_000, "output_tokens": 9}
        counted, _, _ = ClaudeQuantAdapter()._parse_usage(json.dumps({"usage": usage}))
        self.assertGreaterEqual(counted, 950_046)


if __name__ == "__main__":
    unittest.main()
