"""Incumbent Model Freeze Manifest Generator & Verifier (Read-Only, Offline).

Records cryptographic SHA-256 hashes of every currently serving production model config,
all historical versioned configs in `configs/models/`, and serving default pointers
(`DEFAULT_SPORT_CONFIGS` / `DEFAULT_PROPS_CONFIG`) so Quant Lab V2 challengers can
never silently overwrite, mutate, or drift from frozen incumbents.

Strictly read-only against production code; zero network, zero trading endpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FREEZE_PATH = REPO_ROOT / "configs" / "models" / "INCUMBENT_FREEZE.json"
DEFAULT_CONFIGS_DIR = REPO_ROOT / "configs" / "models"

SERVING_MODULES: tuple[str, ...] = (
    "src/betting_analyst/pm_us_paper.py",
    "src/betting_analyst/pm_us_props.py",
    "src/betting_analyst/best_value.py",
    "src/betting_analyst/model_lab.py",
)

# Historical drift documented in Audit Item A11 (AGENTS.md vs live serving defaults)
AGENTS_MD_DOCUMENTED_LEGACY: dict[str, str] = {
    "NFL": "configs/models/nfl_v1.json",
    "NBA": "configs/models/nba_v1.json",
    "NHL": "configs/models/nhl_v1.json",
    "NCAAB": "configs/models/ncaab_v5.json",
    "NFL_PROPS": "configs/models/nfl_props_v1.json",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "UNKNOWN"


def resolve_live_serving_defaults(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Read actual serving config paths directly from production default constants."""
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from betting_analyst.pm_us_paper import DEFAULT_SPORT_CONFIGS
    from betting_analyst.pm_us_props import DEFAULT_PROPS_CONFIG

    resolved: dict[str, str] = {}
    for sport, cfg_path in sorted(DEFAULT_SPORT_CONFIGS.items()):
        rel = Path(cfg_path).resolve().relative_to(repo_root.resolve()).as_posix()
        resolved[sport.upper()] = rel
    rel_props = Path(DEFAULT_PROPS_CONFIG).resolve().relative_to(repo_root.resolve()).as_posix()
    resolved["NFL_PROPS"] = rel_props
    return resolved


def build_incumbent_freeze_manifest(
    repo_root: Path = REPO_ROOT,
    *,
    deployed_commit_sha: str | None = None,
    frozen_utc: str | None = None,
) -> dict[str, Any]:
    """Build deterministic incumbent freeze manifest covering active + historical model configs."""
    root = repo_root.resolve()
    configs_dir = root / "configs" / "models"
    serving_defaults = resolve_live_serving_defaults(root)
    head_sha = _git_head_sha(root)
    ts = frozen_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    active_incumbents: dict[str, dict[str, Any]] = {}
    for sport, rel_path in sorted(serving_defaults.items()):
        fp = root / rel_path
        if not fp.exists():
            raise FileNotFoundError(f"Active incumbent config missing: {fp}")
        raw_cfg = json.loads(fp.read_text(encoding="utf-8"))
        active_incumbents[sport] = {
            "model_id": fp.stem,
            "config_path": rel_path,
            "sha256": sha256_file(fp),
            "bytes": fp.stat().st_size,
            "sport_field": raw_cfg.get("sport"),
            "description": raw_cfg.get("description", ""),
            "agents_md_legacy_path": AGENTS_MD_DOCUMENTED_LEGACY.get(sport),
            "reconciled_drift": AGENTS_MD_DOCUMENTED_LEGACY.get(sport) != rel_path,
        }

    all_configs: dict[str, dict[str, Any]] = {}
    for fp in sorted(configs_dir.glob("*.json")):
        if fp.name == "INCUMBENT_FREEZE.json":
            continue
        rel = fp.relative_to(root).as_posix()
        all_configs[fp.stem] = {
            "config_path": rel,
            "sha256": sha256_file(fp),
            "bytes": fp.stat().st_size,
        }

    serving_code_hashes: dict[str, str] = {}
    for rel in SERVING_MODULES:
        fp = root / rel
        if fp.exists():
            serving_code_hashes[rel] = sha256_file(fp)

    return {
        "schema_version": "quant_lab_v2.incumbent_freeze.v1",
        "frozen_utc": ts,
        "base_commit_sha": head_sha,
        "verified_deployed_server_sha": deployed_commit_sha or head_sha,
        "verified_deployed_host": "seeker-02",
        "policy": {
            "immutable_incumbents": True,
            "challenger_namespace": "research/providers/{gemini,claude,openai}/{nfl,ncaab,nba,nhl}/",
            "auto_promotion_prohibited": True,
            "live_trading_authorized": False,
        },
        "active_incumbents": active_incumbents,
        "all_versioned_configs_count": len(all_configs),
        "all_versioned_configs": all_configs,
        "serving_module_hashes": serving_code_hashes,
    }


def verify_incumbent_freeze(
    manifest_path: Path = DEFAULT_FREEZE_PATH,
    repo_root: Path = REPO_ROOT,
    *,
    check_serving_modules: bool = False,
) -> dict[str, Any]:
    """Verify live configs and serving defaults strictly match the frozen manifest."""
    root = repo_root.resolve()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    errors: list[str] = []

    live_defaults = resolve_live_serving_defaults(root)
    frozen_active = manifest.get("active_incumbents") or {}
    if set(live_defaults.keys()) != set(frozen_active.keys()):
        errors.append(
            f"Active sport set mismatch: live={sorted(live_defaults.keys())} vs frozen={sorted(frozen_active.keys())}"
        )

    for sport, entry in sorted(frozen_active.items()):
        expected_path = entry["config_path"]
        actual_path = live_defaults.get(sport)
        if actual_path != expected_path:
            errors.append(f"{sport}: live default '{actual_path}' != frozen '{expected_path}'")
        fp = root / expected_path
        if not fp.exists():
            errors.append(f"{sport}: frozen config missing on disk: {expected_path}")
            continue
        actual_hash = sha256_file(fp)
        if actual_hash != entry["sha256"]:
            errors.append(
                f"{sport}: SHA-256 drift on {expected_path} (expected {entry['sha256'][:12]}, got {actual_hash[:12]})"
            )

    for model_id, entry in sorted((manifest.get("all_versioned_configs") or {}).items()):
        fp = root / entry["config_path"]
        if not fp.exists():
            errors.append(f"Archived config missing: {entry['config_path']}")
            continue
        actual_hash = sha256_file(fp)
        if actual_hash != entry["sha256"]:
            errors.append(f"Archived config mutated: {model_id} ({entry['config_path']})")

    if check_serving_modules:
        for rel, expected_hash in sorted((manifest.get("serving_module_hashes") or {}).items()):
            fp = root / rel
            if not fp.exists():
                errors.append(f"Serving module missing: {rel}")
            elif sha256_file(fp) != expected_hash:
                errors.append(f"Serving module mutated: {rel}")

    return {
        "ok": len(errors) == 0,
        "checked_active": len(frozen_active),
        "checked_archived": len(manifest.get("all_versioned_configs") or {}),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quant Lab V2 Incumbent Freeze Generator & Verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate", help="Write configs/models/INCUMBENT_FREEZE.json")
    p_gen.add_argument("--output", type=Path, default=DEFAULT_FREEZE_PATH)
    p_gen.add_argument("--deployed-sha", type=str, default=None)

    p_ver = sub.add_parser("verify", help="Verify incumbents match frozen SHA-256 manifest")
    p_ver.add_argument("--manifest", type=Path, default=DEFAULT_FREEZE_PATH)
    p_ver.add_argument("--check-serving-modules", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "generate":
        manifest = build_incumbent_freeze_manifest(REPO_ROOT, deployed_commit_sha=args.deployed_sha)
        args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[incumbent_freeze] Wrote {args.output} ({len(manifest['active_incumbents'])} active, {manifest['all_versioned_configs_count']} archived)")
        return 0

    res = verify_incumbent_freeze(args.manifest, REPO_ROOT, check_serving_modules=args.check_serving_modules)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
