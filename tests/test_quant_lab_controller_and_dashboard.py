"""Offline tests for SharedQuantController, provider adapters, spend caps, rate-limit backoff, crash recovery & Command Center."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from research.quant_lab.command_center import (
    build_command_center_payload,
    create_command_center_server,
    render_command_center_html,
)
from research.quant_lab.controller import (
    ClaudeQuantAdapter,
    GeminiQuantAdapter,
    OpenAIQuantAdapter,
    ProviderAdapter,
    ProviderRunResult,
    SharedQuantController,
    SpendLimits,
    classify_error_rate_limit,
    compute_backoff_seconds,
    sanitize_worker_env,
)

T0 = datetime(2026, 12, 15, 21, 0, 0, tzinfo=timezone.utc)


class _StubAdapter(ProviderAdapter):
    def __init__(self, provider: str, results: list[ProviderRunResult]) -> None:
        super().__init__(auth_mode="dry_run")
        self.provider = provider
        self.cli_binary = provider
        self._results = list(results)
        self.calls = 0

    def run_task(self, *, prompt: str, workspace_dir: Path, provider_home: Path | None = None) -> ProviderRunResult:
        self.calls += 1
        return self._results.pop(0)


class TestQuantLabControllerAndDashboard(unittest.TestCase):
    def test_env_sanitization_strips_trading_keys_and_accidental_api_override(self) -> None:
        raw = {
            "PATH": "/usr/bin",
            "POLYMARKET_KEY_ID": "secret-id",
            "POLYMARKET_SECRET_KEY": "secret-key",
            "POLYMARKET_LIVE_TRADING": "1",
            "ANTHROPIC_API_KEY": "sk-ant-accidental",
            "OPENAI_API_KEY": "sk-openai-accidental",
        }
        c_sub = sanitize_worker_env(raw, provider="claude", auth_mode="subscription")
        self.assertEqual(c_sub["POLYMARKET_LIVE_TRADING"], "0")
        self.assertNotIn("POLYMARKET_KEY_ID", c_sub)
        self.assertNotIn("POLYMARKET_SECRET_KEY", c_sub)
        self.assertNotIn("ANTHROPIC_API_KEY", c_sub)

        o_sub = sanitize_worker_env(raw, provider="openai", auth_mode="subscription")
        self.assertNotIn("OPENAI_API_KEY", o_sub)

        # CLI builders produce non-interactive commands
        self.assertIn("-p", ClaudeQuantAdapter().build_command("test", Path("/tmp")))
        self.assertEqual(OpenAIQuantAdapter().build_command("test", Path("/tmp"))[:2], ["codex", "exec"])
        self.assertEqual(GeminiQuantAdapter().build_command("test", Path("/tmp"))[:2], ["gemini", "-p"])

    def test_controller_ram_guard_rate_limit_isolation_budget_cap_and_crash_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "state"
            ram_val = {"avail": 2500.0}
            adapters = {
                "openai": _StubAdapter("openai", [
                    ProviderRunResult(ok=False, exit_code=1, duration_sec=2.0, summary="", stderr="HTTP 429 rate limit exceeded", rate_limited=True),
                    ProviderRunResult(ok=True, exit_code=0, duration_sec=3.0, summary="OpenAI done", estimated_cost_usd=6.0, input_tokens=5000, output_tokens=1200, auth_mode="api_key"),
                ]),
                "claude": _StubAdapter("claude", [
                    ProviderRunResult(ok=True, exit_code=0, duration_sec=4.0, summary="Claude done", estimated_cost_usd=0.0, auth_mode="subscription"),
                ]),
                "gemini": _StubAdapter("gemini", [
                    ProviderRunResult(ok=True, exit_code=0, duration_sec=2.5, summary="Gemini done", estimated_cost_usd=1.5, input_tokens=2000, output_tokens=600, auth_mode="api_key"),
                ]),
            }
            ctrl = SharedQuantController(
                sdir,
                spend_limits=SpendLimits(daily_per_provider_usd={"openai": 5.0, "claude": 5.0, "gemini": 5.0}, global_daily_usd=20.0),
                min_available_ram_mb=1200.0,
                stale_heartbeat_sec=600,
                base_rate_limit_backoff_sec=120,
                adapters=adapters,
                health_probe=lambda: {"cpu_cores": 4, "mem_total_mb": 7782.0, "mem_available_mb": ram_val["avail"], "cli_detected": {"openai": False, "claude": True, "gemini": False}},
            )

            ctrl.enqueue_job(job_id="j_oa_1", task_id="T1", provider="openai", sport="NFL", prompt="Run NFL cal", priority=1, now_utc=T0)
            ctrl.enqueue_job(job_id="j_cl_1", task_id="T2", provider="claude", sport="NBA", prompt="Run NBA feat", priority=2, now_utc=T0)
            ctrl.enqueue_job(job_id="j_oa_2", task_id="T3", provider="openai", sport="NHL", prompt="Run NHL cal", priority=3, now_utc=T0)

            # 1. Low RAM defers execution cleanly (protects OpenClaw / Corpus HQ!)
            ram_val["avail"] = 900.0
            r_low = ctrl.run_next_job(now_utc=T0)
            self.assertEqual(r_low["action"], "DEFERRED_LOW_RAM")
            self.assertEqual(adapters["openai"].calls, 0)

            # 2. Restore RAM: OpenAI hits 429 -> enters 120s cooldown; Claude STILL runs immediately next tick!
            ram_val["avail"] = 2500.0
            r1 = ctrl.run_next_job(now_utc=T0 + timedelta(seconds=10))
            self.assertEqual(r1["action"], "RATE_LIMITED_BACKOFF")
            self.assertEqual(r1["provider"], "openai")
            self.assertEqual(compute_backoff_seconds(2, base_sec=120), 240)
            self.assertTrue(classify_error_rate_limit(1, "429 Too Many Requests"))

            r2 = ctrl.run_next_job(now_utc=T0 + timedelta(seconds=20))
            self.assertEqual(r2["action"], "COMPLETED")
            self.assertEqual(r2["provider"], "claude")

            # 3. After cooldown expires (+150s), OpenAI retries j_oa_1 -> succeeds & spends $6.00 (exceeding $5 daily cap)
            r3 = ctrl.run_next_job(now_utc=T0 + timedelta(seconds=150))
            self.assertEqual(r3["action"], "COMPLETED")
            self.assertEqual(r3["provider"], "openai")

            # 4. Next OpenAI job j_oa_2 MUST be blocked by daily spending cap!
            r4 = ctrl.run_next_job(now_utc=T0 + timedelta(seconds=160))
            self.assertEqual(r4["action"], "IDLE")
            self.assertTrue(any("OPENAI_DAILY_CAP_EXCEEDED" in s for s in r4["skipped"]))

            # 5. Simulate crashed RUNNING job with stale heartbeat -> recover_stale_jobs re-queues it cleanly!
            ctrl.enqueue_job(job_id="j_gem_crash", task_id="T4", provider="gemini", sport="NCAAB", prompt="Test", now_utc=T0)
            with ctrl._conn() as con:
                con.execute(
                    "UPDATE jobs SET status='RUNNING', attempt=1, started_utc=?, heartbeat_utc=? WHERE job_id='j_gem_crash'",
                    ("2026-12-15T20:00:00Z", "2026-12-15T20:00:00Z"),
                )
            rec = ctrl.recover_stale_jobs(now_utc=T0 + timedelta(minutes=20))
            self.assertEqual(rec, ["j_gem_crash"])
            self.assertEqual(ctrl.get_job("j_gem_crash")["status"], "QUEUED")

            # 6. Kill switch STOP halts all runs immediately
            ctrl.kill_switch_path.write_text("STOP\n", encoding="utf-8")
            r_stop = ctrl.run_next_job(now_utc=T0 + timedelta(minutes=21))
            self.assertEqual(r_stop["action"], "HALTED_KILL_SWITCH")

    def test_command_center_payload_html_and_readonly_http_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sdir = Path(tmp) / "state"
            ctrl = SharedQuantController(
                sdir,
                health_probe=lambda: {
                    "cpu_cores": 4, "load_1m": 0.1, "load_5m": 0.1, "load_15m": 0.1,
                    "mem_total_mb": 7782.0, "mem_available_mb": 3890.0, "mem_used_pct": 50.0,
                    "disk_total_gb": 150.0, "disk_free_gb": 127.0, "disk_used_pct": 12.0,
                    "cli_detected": {"openai": False, "claude": True, "gemini": False},
                    "quant_lab_slice_mem_cap_mb": 1536, "live_trading": "Disabled",
                },
            )
            ctrl.write_status_snapshot(now_utc=T0)

            payload = build_command_center_payload(state_dir=sdir)
            self.assertEqual(payload["kpis"]["research_agents"], 3)
            self.assertEqual(payload["kpis"]["model_families"], 15)
            self.assertEqual(payload["kpis"]["shared_servers"], 1)
            self.assertEqual(payload["kpis"]["live_trading"], "Disabled")
            # Initial expected status labels matching actual seeker-02 state!
            self.assertEqual(payload["agents"]["openai"]["status_label"], "Awaiting setup")
            self.assertEqual(payload["agents"]["claude"]["status_label"], "CLI detected")
            self.assertEqual(payload["agents"]["gemini"]["status_label"], "Awaiting server setup")

            html = render_command_center_html(payload)
            for required_section in (
                "Quant Lab Command Center",
                "Model leaderboard",
                "Agent activity",
                "Shared research discoveries",
                "Backtesting &amp; calibration",
                "Market microstructure research",
                "API usage &amp; operating costs",
                "Server health &amp; resource utilization",
                "Live Trading: Disabled",
            ):
                self.assertIn(required_section, html)

            # Spin up read-only HTTP server on ephemeral port 0 and test GET /api/command-center & /healthz
            srv = create_command_center_server(host="127.0.0.1", port=0, state_dir=sdir)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/command-center", timeout=5) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(data["kpis"]["live_trading"], "Disabled")
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as r:
                    hz = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(hz["ok"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_report_ingestion_live_leaderboard_and_round1_queue(self) -> None:
        from research.quant_lab.seed_round1 import enqueue_round1_jobs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdir = root / "state"
            wdir = root / "workspaces"

            class _WritingAdapter(ProviderAdapter):
                provider = "openai"
                cli_binary = "codex"

                def run_task(self, *, prompt: str, workspace_dir: Path, provider_home: Path | None = None) -> ProviderRunResult:
                    out = workspace_dir / "research" / "providers" / "openai" / "nfl" / "latest_report.json"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(
                        json.dumps(
                            {
                                "experiment": {
                                    "experiment_id": "openai-nfl-r1-v1",
                                    "version": "openai_nfl_r1_v1",
                                    "split_id": "walk_forward_mc500_snapshot_2026-12-15",
                                    "status": "CANDIDATE_BEAT_INCUMBENT",
                                    "dev_metrics": {"scored_count": 1046, "log_loss": 0.61501, "brier": 0.21210, "ece": 0.018},
                                    "paired_vs_incumbent": {"delta_log_loss": -0.00297, "delta_brier": -0.00110},
                                },
                                "finding": {
                                    "finding_id": "F-R1-OPENAI-NFL",
                                    "experiment_id": "openai-nfl-r1-v1",
                                    "verdict": "POSITIVE",
                                    "summary": "Tighter ridge shrinkage improved NFL OOS LL by -0.00297.",
                                    "evidence": {"delta_ll": -0.00297},
                                    "do_not_repeat": False,
                                    "tags": ["round1", "openai", "nfl"],
                                },
                                "handoff": {
                                    "handoff_id": "H-R1-OPENAI-NFL",
                                    "experiment_id": "openai-nfl-r1-v1",
                                    "repro_command": "python -m betting_analyst.model_lab --config configs/models/nfl_v4.json",
                                    "open_questions": ["Verify on 2026 early-season games."],
                                },
                            }
                        ),
                        encoding="utf-8",
                    )
                    return ProviderRunResult(ok=True, exit_code=0, duration_sec=2.0, summary="done")

            ctrl = SharedQuantController(
                sdir,
                workspaces_dir=wdir,
                adapters={
                    "openai": _WritingAdapter(),
                    "claude": _StubAdapter("claude", []),
                    "gemini": _StubAdapter("gemini", []),
                },
                health_probe=lambda: {
                    "cpu_cores": 4, "mem_total_mb": 7782.0, "mem_available_mb": 3890.0,
                    "cli_detected": {"openai": True, "claude": True, "gemini": True},
                    "live_trading": "Disabled",
                },
            )
            enq1 = enqueue_round1_jobs(ctrl, {"NFL": {"log_loss": 0.61798, "brier": 0.21320, "ece": 0.02, "scored_count": 1046}})
            self.assertEqual(len(enq1), 18)  # 15 challenger + 3 peer-review jobs
            # Idempotent re-call adds 0 duplicates
            self.assertEqual(enqueue_round1_jobs(ctrl, {}), [])

            r1 = ctrl.run_next_job(now_utc=T0)
            self.assertEqual(r1["action"], "COMPLETED")
            self.assertEqual(r1["ingested"]["experiments"], 1)
            self.assertEqual(r1["ingested"]["findings"], 1)
            self.assertEqual(r1["ingested"]["handoffs"], 1)
            self.assertTrue((sdir / "shared" / "shared_brief.md").exists())

            payload = build_command_center_payload(state_dir=sdir)
            nfl_lb = payload["leaderboard"]["NFL"]
            self.assertTrue(any(row["experiment_id"] == "openai-nfl-r1-v1" for row in nfl_lb))
            self.assertTrue(any(f.get("finding_id") == "F-R1-OPENAI-NFL" for f in payload["discoveries"]))
            self.assertTrue(any(h.get("handoff_id") == "H-R1-OPENAI-NFL" for h in payload["handoffs"]))


if __name__ == "__main__":
    unittest.main()
