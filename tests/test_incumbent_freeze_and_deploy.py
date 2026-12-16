"""Offline tests for Quant Lab V2 incumbent freeze manifest & pinned autodeploy migration."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from research.quant_lab.incumbent_freeze import (
    DEFAULT_FREEZE_PATH,
    REPO_ROOT,
    build_incumbent_freeze_manifest,
    verify_incumbent_freeze,
)

PINNED_SCRIPT = REPO_ROOT / "deploy" / "hetzner-readonly" / "polymarket-quant-autodeploy-pinned.sh"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(cwd), *args],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()


class TestIncumbentFreezeAndDeployMigration(unittest.TestCase):
    def test_committed_incumbent_freeze_manifest_matches_live_configs(self) -> None:
        self.assertTrue(DEFAULT_FREEZE_PATH.exists(), "INCUMBENT_FREEZE.json must exist")
        res = verify_incumbent_freeze(DEFAULT_FREEZE_PATH, REPO_ROOT, check_serving_modules=True)
        self.assertTrue(res["ok"], f"Freeze verification errors: {res['errors']}")
        self.assertEqual(res["checked_active"], 5)
        self.assertGreaterEqual(res["checked_archived"], 21)

        data = json.loads(DEFAULT_FREEZE_PATH.read_text(encoding="utf-8"))
        active = data["active_incumbents"]
        self.assertEqual(active["NFL"]["model_id"], "nfl_v5")
        self.assertEqual(active["NBA"]["model_id"], "nba_v5")
        self.assertEqual(active["NHL"]["model_id"], "nhl_v5")
        self.assertEqual(active["NCAAB"]["model_id"], "ncaab_v7")
        self.assertEqual(active["NFL_PROPS"]["model_id"], "nfl_props_v3")
        # Confirm A11 drift is explicitly recorded for reconciliation
        self.assertTrue(active["NFL"]["reconciled_drift"])
        self.assertTrue(active["NCAAB"]["reconciled_drift"])

    def test_incumbent_freeze_detects_tampered_config_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_manifest = build_incumbent_freeze_manifest(REPO_ROOT)
            bad_manifest["active_incumbents"]["NFL"]["sha256"] = "0" * 64
            mp = Path(tmp) / "bad_freeze.json"
            mp.write_text(json.dumps(bad_manifest), encoding="utf-8")
            res = verify_incumbent_freeze(mp, REPO_ROOT)
            self.assertFalse(res["ok"])
            self.assertTrue(any("SHA-256 drift" in e for e in res["errors"]))

    def test_pinned_autodeploy_ignores_main_and_deploys_only_deploy_prod(self) -> None:
        self.assertTrue(PINNED_SCRIPT.exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            origin = root / "origin.git"
            work = root / "dev"
            server = root / "server_clone"
            restart_log = root / "restarts.log"

            _git(root, "init", "--bare", str(origin))
            _git(root, "clone", str(origin), str(work))
            _git(work, "config", "user.email", "test@quant-lab.local")
            _git(work, "config", "user.name", "Quant Lab Test")

            # Initial commit on main + pinned deploy/prod at the exact same baseline SHA
            (work / "app.py").write_text("VERSION = 1\n", encoding="utf-8")
            (work / "data").mkdir()
            (work / "data" / "ledger.jsonl").write_text('{"init": 1}\n', encoding="utf-8")
            _git(work, "add", ".")
            _git(work, "commit", "-m", "baseline prod")
            _git(work, "branch", "-M", "main")
            _git(work, "push", "-u", "origin", "main")
            base_sha = _git(work, "rev-parse", "HEAD")

            _git(work, "branch", "deploy/prod", base_sha)
            _git(work, "push", "origin", "deploy/prod")

            # Server clone checked out on deploy/prod
            _git(root, "clone", "--branch", "deploy/prod", str(origin), str(server))
            restart_cmd = f"echo RESTARTED >> {restart_log}"

            # 1. Push new research commit ONLY to `main` -> pinned autodeploy MUST IGNORE IT!
            (work / "research_only.py").write_text("X = 42\n", encoding="utf-8")
            _git(work, "add", "research_only.py")
            _git(work, "commit", "-m", "research merge to main")
            _git(work, "push", "origin", "main")

            r1 = subprocess.run(
                ["bash", str(PINNED_SCRIPT), "--repo", str(server), "--ref", "deploy/prod", "--restart-cmd", restart_cmd],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(_git(server, "rev-parse", "HEAD"), base_sha)
            self.assertFalse(restart_log.exists(), "Pushing to main must NEVER trigger production restart")

            # 2. Runtime ledger change inside data/ MUST NOT block a valid deploy/prod promotion
            (server / "data" / "ledger.jsonl").write_text('{"init": 1}\n{"live": 2}\n', encoding="utf-8")

            # Promote approved commit onto deploy/prod
            _git(work, "checkout", "deploy/prod")
            (work / "app.py").write_text("VERSION = 2\n", encoding="utf-8")
            _git(work, "add", "app.py")
            _git(work, "commit", "-m", "approved prod release v2")
            _git(work, "push", "origin", "deploy/prod")
            prod_v2_sha = _git(work, "rev-parse", "HEAD")

            # 2a. Dry-run MUST report planned update without changing HEAD or restarting
            r_dry = subprocess.run(
                ["bash", str(PINNED_SCRIPT), "--repo", str(server), "--ref", "deploy/prod", "--dry-run", "--restart-cmd", restart_cmd],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_dry.returncode, 0, r_dry.stderr)
            self.assertIn("Would fast-forward", r_dry.stdout)
            self.assertEqual(_git(server, "rev-parse", "HEAD"), base_sha)
            self.assertFalse(restart_log.exists())

            # 2b. Real run fast-forwards deploy/prod cleanly and restarts once
            r2 = subprocess.run(
                ["bash", str(PINNED_SCRIPT), "--repo", str(server), "--ref", "deploy/prod", "--restart-cmd", restart_cmd],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(_git(server, "rev-parse", "HEAD"), prod_v2_sha)
            self.assertEqual(len(restart_log.read_text(encoding="utf-8").splitlines()), 1)

            # 3. Dirty tracked CODE file outside data/ MUST fail closed (exit 3, zero restarts)
            (server / "app.py").write_text("VERSION = 999\n", encoding="utf-8")
            r_dirty = subprocess.run(
                ["bash", str(PINNED_SCRIPT), "--repo", str(server), "--ref", "deploy/prod", "--restart-cmd", restart_cmd],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_dirty.returncode, 3)
            self.assertIn("FAIL-CLOSED", r_dirty.stderr)
            self.assertEqual(len(restart_log.read_text(encoding="utf-8").splitlines()), 1)

            # Clean code edit, then test non-fast-forward force-push on deploy/prod -> MUST fail closed (exit 5)
            _git(server, "checkout", "--", "app.py")
            _git(work, "reset", "--hard", base_sha)
            _git(work, "push", "--force", "origin", "deploy/prod")
            r_nonff = subprocess.run(
                ["bash", str(PINNED_SCRIPT), "--repo", str(server), "--ref", "deploy/prod", "--restart-cmd", restart_cmd],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_nonff.returncode, 5)
            self.assertIn("NOT a fast-forward", r_nonff.stderr)
            self.assertEqual(_git(server, "rev-parse", "HEAD"), prod_v2_sha)


if __name__ == "__main__":
    unittest.main()
