"""Offline tests for Quant Lab V2 provider namespaces, evaluator, holdout vault, registries, leaderboard, memory & task queue."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from research.quant_lab.evaluator import (
    HoldoutAccessError,
    HoldoutVault,
    MarketForecast,
    SettlementOutcome,
    evaluate_cohort,
    paired_clustered_bootstrap,
)
from research.quant_lab.leaderboard import build_leaderboard_from_registry, combine_provider_ensemble
from research.quant_lab.memory import ResearchMemory
from research.quant_lab.registry import ExperimentRegistry, ModelRegistry
from research.quant_lab.task_queue import TaskQueue
from research.quant_lab.workspace_guard import (
    PROVIDERS,
    SPORTS,
    required_peer_reviewer,
    validate_provider_diff,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestQuantLabV2Platform(unittest.TestCase):
    def test_isolated_provider_namespaces_exist_for_all_12_families(self) -> None:
        for prov in PROVIDERS:
            pdir = REPO_ROOT / "research" / "providers" / prov
            self.assertTrue((pdir / "README.md").exists(), f"Missing README for {prov}")
            manifest = json.loads((pdir / "provider_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["provider"], prov)
            self.assertEqual(manifest["peer_reviewer"], required_peer_reviewer(prov))
            for sp in SPORTS:
                self.assertTrue((pdir / sp.lower() / "__init__.py").exists(), f"Missing {prov}/{sp.lower()}")

    def test_workspace_diff_guard_blocks_cross_provider_live_and_secrets(self) -> None:
        ok_res = validate_provider_diff(
            "gemini",
            [
                "research/providers/gemini/nfl/model_v1.py",
                "research/registry/experiments.jsonl",
                "research/memory/findings.jsonl",
                "research/queue/tasks.jsonl",
                "tests/test_gemini_nfl_v1.py",
            ],
        )
        self.assertTrue(ok_res.ok, ok_res.violations)

        bad_cross = validate_provider_diff("gemini", ["research/providers/claude/nfl/model.py"])
        self.assertFalse(bad_cross.ok)
        self.assertTrue(any("Cross-provider" in v for v in bad_cross.violations))

        bad_live = validate_provider_diff(
            "openai",
            ["src/betting_analyst/pm_us_trade.py", "configs/models/nfl_v4.json", ".env"],
        )
        self.assertFalse(bad_live.ok)
        self.assertEqual(len(bad_live.violations), 3)

    def test_common_evaluator_push_void_clv_and_clustered_bootstrap(self) -> None:
        t0 = datetime(2026, 10, 1, 17, 0, tzinfo=timezone.utc)
        # Anti-lookahead & naive timestamp enforcement
        with self.assertRaises(ValueError):
            MarketForecast("g1", "ML", None, t0, t0 + timedelta(seconds=1), 0.6)
        with self.assertRaises(ValueError):
            MarketForecast("g1", "ML", None, t0.replace(tzinfo=None), t0, 0.6)

        challenger: list[MarketForecast] = []
        incumbent: list[MarketForecast] = []
        outcomes: dict[tuple[str, str, float | None, datetime], SettlementOutcome] = {}
        # 20 clustered events + 1 PUSH + 1 VOID
        for i in range(20):
            y_win = (i % 3 != 0)
            ev_id = f"nfl_2026_w{i // 4}_g{i}"
            cl = f"week_{i // 4}"
            # Challenger strictly sharper than incumbent on these events
            p_c = 0.72 if y_win else 0.30
            p_b = 0.56 if y_win else 0.46
            f_c = MarketForecast(ev_id, "SPREAD", -3.5, t0, t0 - timedelta(hours=1), p_c, cluster_id=cl, market_prob=0.52, projected_value=4.5 if y_win else -2.0)
            f_b = MarketForecast(ev_id, "SPREAD", -3.5, t0, t0 - timedelta(hours=1), p_b, cluster_id=cl, market_prob=0.52, projected_value=1.0)
            challenger.append(f_c)
            incumbent.append(f_b)
            outcomes[f_c.cohort_key] = SettlementOutcome("WIN" if y_win else "LOSS", actual_value=5.0 if y_win else -3.0, closing_prob=0.56 if y_win else 0.49)

        f_push = MarketForecast("nfl_push", "SPREAD", -3.0, t0, t0, 0.55, cluster_id="week_push")
        f_void = MarketForecast("nfl_void", "ML", None, t0, t0, 0.60, cluster_id="week_void")
        challenger.extend([f_push, f_void])
        incumbent.extend([f_push, f_void])
        outcomes[f_push.cohort_key] = SettlementOutcome("PUSH")
        outcomes[f_void.cohort_key] = SettlementOutcome("VOID")

        ev = evaluate_cohort(challenger, outcomes)
        self.assertEqual(ev["total_records"], 22)
        self.assertEqual(ev["scored_count"], 20)
        self.assertEqual(ev["push_count"], 1)
        self.assertEqual(ev["void_count"], 1)
        self.assertIsNotNone(ev["ece"])
        self.assertIsNotNone(ev["mae"])
        self.assertGreater(ev["mean_clv_cents"], 0.0)

        boot = paired_clustered_bootstrap(challenger, incumbent, outcomes, n_boot=300, seed=7)
        self.assertEqual(boot["cluster_count"], 5)
        self.assertLess(boot["delta_log_loss"], 0.0)
        self.assertGreater(boot["p_challenger_better_ll"], 0.95)

    def test_holdout_vault_blocks_providers_and_repeat_evaluations(self) -> None:
        t0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            vdir = Path(tmp) / "holdout"
            raw_ds = Path(tmp) / "nfl_holdout.parquet"
            raw_ds.write_bytes(b"synthetic-holdout-bytes")

            vault = HoldoutVault(vdir)
            seal = vault.seal_dataset(
                holdout_id="nfl_2026_holdout_v1",
                sport="NFL",
                dataset_path=raw_ds,
                cutoff_start_utc="2026-11-01T00:00:00Z",
                cutoff_end_utc="2026-12-31T23:59:59Z",
                row_count=1,
            )
            self.assertEqual(seal["sport"], "NFL")
            f1 = MarketForecast("g1", "ML", None, t0, t0, 0.65)
            outs = {f1.cohort_key: SettlementOutcome("WIN")}

            # Provider roles MUST be blocked
            for prov in PROVIDERS:
                with self.assertRaises(HoldoutAccessError):
                    vault.evaluate_release_once(
                        actor_role=prov, release_id="rel_01", model_id="m1", forecasts=[f1], outcomes=outs
                    )

            # Auditor single-shot succeeds once, then blocks repeat run for same (model_id, release_id)
            rec = vault.evaluate_release_once(
                actor_role="auditor", release_id="rel_01", model_id="m1", forecasts=[f1], outcomes=outs
            )
            self.assertEqual(rec["metrics"]["scored_count"], 1)
            with self.assertRaises(HoldoutAccessError):
                vault.evaluate_release_once(
                    actor_role="auditor", release_id="rel_01", model_id="m1", forecasts=[f1], outcomes=outs
                )

    def test_registry_leaderboard_ensemble_memory_and_task_queue_end_to_end(self) -> None:
        t0 = datetime(2026, 11, 15, 18, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            exp_reg = ExperimentRegistry(tmp_p / "experiments.jsonl")
            mod_reg = ModelRegistry(tmp_p / "models.jsonl")
            mem = ResearchMemory(tmp_p / "findings.jsonl", tmp_p / "handoffs.jsonl")
            tq = TaskQueue(tmp_p / "tasks.jsonl")

            # Freeze incumbent in ModelRegistry -> cannot overwrite!
            mod_reg.register_model(
                model_id="nfl_v4", provider="incumbent", sport="NFL", version="v4", role="INCUMBENT",
                config_path="configs/models/nfl_v4.json", config_sha256="a" * 64, code_sha="f2649f6",
            )
            with self.assertRaises(PermissionError):
                mod_reg.register_model(
                    model_id="nfl_v4", provider="gemini", sport="NFL", version="v4", role="CHALLENGER",
                    config_path="research/providers/gemini/nfl/v4.json", config_sha256="b" * 64, code_sha="1234",
                )

            # Register experiments for Gemini & Claude on same NFL dev split
            exp_reg.register(
                experiment_id="exp_gem_nfl_001", provider="gemini", sport="NFL", version="v1",
                hypothesis="Add as-of OL injury continuity ridge", code_hash="c1", data_hash="d1",
                config_hash="cfg1", split_id="nfl_dev_2022_2025", incumbent_model_id="nfl_v4",
            )
            exp_reg.record_evaluation(
                experiment_id="exp_gem_nfl_001",
                dev_metrics={"scored_count": 500, "log_loss": 0.6080, "brier": 0.2100, "ece": 0.015},
                paired_vs_incumbent={"delta_log_loss": -0.0081, "p_challenger_better_ll": 0.96},
            )
            # Self-review MUST fail
            with self.assertRaises(PermissionError):
                exp_reg.record_peer_review(
                    experiment_id="exp_gem_nfl_001", reviewer_provider="gemini", decision="ACCEPTED", notes="self", reproduced=True
                )
            # Independent peer review by Claude succeeds
            exp_reg.record_peer_review(
                experiment_id="exp_gem_nfl_001", reviewer_provider="claude", decision="ACCEPTED", notes="Reproduced cleanly", reproduced=True
            )

            lb = build_leaderboard_from_registry(exp_reg, split_id="nfl_dev_2022_2025")
            self.assertEqual(lb["by_sport"]["NFL"][0]["experiment_id"], "exp_gem_nfl_001")
            self.assertEqual(lb["by_sport"]["NFL"][0]["rank"], 1)

            # Multi-provider ensemble on common cohort + holdout weight-fitting block
            f_g = [MarketForecast("g1", "ML", None, t0, t0, 0.70), MarketForecast("g2", "ML", None, t0, t0, 0.35)]
            f_c = [MarketForecast("g1", "ML", None, t0, t0, 0.62), MarketForecast("g2", "ML", None, t0, t0, 0.42)]
            outs = {f_g[0].cohort_key: SettlementOutcome("WIN"), f_g[1].cohort_key: SettlementOutcome("LOSS")}
            ens = combine_provider_ensemble({"gemini": f_g, "claude": f_c}, outs, cohort_phase="dev")
            self.assertGreater(ens["mean_provider_disagreement_sd"], 0.0)
            self.assertEqual(ens["metrics"]["scored_count"], 2)
            with self.assertRaises(PermissionError):
                combine_provider_ensemble({"gemini": f_g, "claude": f_c}, outs, weights=None, cohort_phase="holdout")

            # Shared Research Memory (negative finding + handoff)
            mem.record_finding(
                finding_id="find_001", provider="gemini", sport="NFL", experiment_id="exp_gem_nfl_001",
                verdict="NEGATIVE", summary="Raw wind gusts >25mph overfit totals OOS",
                evidence={"delta_ll": 0.0042}, do_not_repeat=True, tags=["weather", "totals"],
            )
            dnr = mem.query_findings(sport="NFL", do_not_repeat_only=True)
            self.assertEqual(len(dnr), 1)
            h = mem.create_handoff(
                handoff_id="ho_001", from_provider="gemini", sport="NFL", experiment_id="exp_gem_nfl_001",
                branch="research/gemini/nfl-ol-v1", commit_sha="abc123", repro_command="python -m unittest",
            )
            self.assertEqual(h["to_provider"], "claude")

            # Task Queue: dependency gating, atomic single claim, anti-self-review
            tq.create_task(task_id="T1", title="Baseline NFL repro", sport="NFL", scope="Reproduce nfl_v4", priority="P0")
            tq.create_task(task_id="T2", title="Challenger NFL v1", sport="NFL", scope="Build challenger", priority="P1", depends_on=["T1"])
            # T2 cannot be claimed before T1 completes
            with self.assertRaises(RuntimeError):
                tq.claim_task(task_id="T2", provider="openai", branch="research/openai/nfl-v1")
            tq.claim_task(task_id="T1", provider="gemini", branch="research/gemini/nfl-repro")
            # Second claim on T1 MUST fail
            with self.assertRaises(RuntimeError):
                tq.claim_task(task_id="T1", provider="claude", branch="research/claude/nfl-repro")
            tq.report_result(task_id="T1", provider="gemini", experiment_id="exp_gem_nfl_001", commit_sha="abc123", result_summary={"ll": 0.616})
            with self.assertRaises(PermissionError):
                tq.complete_review(task_id="T1", reviewer="gemini", approved=True, review_notes="self")
            tq.complete_review(task_id="T1", reviewer="claude", approved=True, review_notes="Verified")
            # Now T2 is unlocked!
            avail = tq.list_available("openai")
            self.assertEqual([x["task_id"] for x in avail], ["T2"])


if __name__ == "__main__":
    unittest.main()
