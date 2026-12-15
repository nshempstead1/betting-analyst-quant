"""Quant Lab V2 — Deterministic Incumbent Baseline Seeder & Round 1 Queue Launcher.

Runs strictly offline against an immutable historical snapshot (read-only):
  1. Reproduces the 4 frozen incumbent baselines (`nfl_v4`, `nba_v4`, `nhl_v4`, `ncaab_v6`)
     via `betting_analyst.model_lab.evaluate_config_walk_forward` and records exact
     baseline metrics in `<state_dir>/shared/experiments.jsonl`.
  2. Enqueues Round 1 serialized research jobs across all 3 AI providers (`openai`,
     `claude`, `gemini`) and all 4 sports (`NFL`, `NBA`, `NHL`, `NCAAB`) plus 3
     cross-provider peer-review jobs into `SharedQuantController`.

Safety:
  - Strictly offline & read-only on historical CSVs.
  - Zero trading keys, zero live orders, never modifies `configs/models/`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from research.quant_lab.controller import PROVIDER_ROLES, SharedQuantController

INCUMBENT_MAP: dict[str, tuple[str, str]] = {
    "NFL": ("nfl_v4", "configs/models/nfl_v4.json"),
    "NCAAF": ("ncaaf_v1", "research/quant_lab/baselines/ncaaf_v1.json"),
    "NBA": ("nba_v4", "configs/models/nba_v4.json"),
    "NHL": ("nhl_v4", "configs/models/nhl_v4.json"),
    "NCAAB": ("ncaab_v6", "configs/models/ncaab_v6.json"),
}

PROVIDER_ANGLES: dict[str, str] = {
    "openai": "statistical regularization, shrinkage/decay curves, 1-param temperature & Brier calibration, and disciplined feature pruning",
    "claude": "domain feature engineering, interaction/asymmetry ratios, pace/efficiency decomposition, and tree/linear hyperparameter optimization",
    "gemini": "multi-pillar ensemble weighting, recency/season-boundary weighting, Monte Carlo distribution & tail variance calibration, and structural priors",
}

SPORT_FOCUS: dict[str, str] = {
    "NFL": "QB/efficiency early-down EPA weighting, neutral pass rate, trench sack dynamics, Student-t MC key-number tails, and spread ATS / total O/U calibration",
    "NCAAF": "FBS opponent-adjusted Ridge blowout damping, neutral-site bowl/CFP HCA=0, conference-game adjustments, Pythagorean luck regression, and high-dispersion Student-t football MC",
    "NBA": "rotation/rest/fatigue weighting, Four Factors efficiency Ridge shrinkage, recency half-life, and calibrated margin/total MC dispersion",
    "NHL": "5v5 Fenwick/Corsi/PDO luck regression, goalie GSAx prior weighting, special teams stability, and overdispersed bivariate Poisson OT/SO tails",
    "NCAAB": "conference & neutral-site HCA scaling, pace x PPP decomposition, blowout Huber damping, recency decay, and calibrated MC variance",
}

ROUND1_SCHEDULE: list[tuple[int, str, str, str]] = [
    # (priority, task_id, sport, provider) — interleaved so all 3 providers run early & share findings
    (1, "QLV2-003", "NFL", "openai"),
    (1, "QLV2-003", "NFL", "claude"),
    (1, "QLV2-003", "NFL", "gemini"),
    (1, "QLV2-008", "NCAAF", "claude"),
    (1, "QLV2-008", "NCAAF", "gemini"),
    (1, "QLV2-008", "NCAAF", "openai"),
    (2, "QLV2-005", "NBA", "claude"),
    (2, "QLV2-005", "NBA", "gemini"),
    (2, "QLV2-005", "NBA", "openai"),
    (3, "QLV2-006", "NHL", "gemini"),
    (3, "QLV2-006", "NHL", "openai"),
    (3, "QLV2-006", "NHL", "claude"),
    (4, "QLV2-004", "NCAAB", "openai"),
    (4, "QLV2-004", "NCAAB", "claude"),
    (4, "QLV2-004", "NCAAB", "gemini"),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def seed_incumbent_baselines(
    *,
    state_dir: Path,
    data_dir: Path,
    repo_root: Path,
    mc_sims: int = 500,
    sports: tuple[str, ...] = ("NFL", "NCAAF", "NBA", "NHL", "NCAAB"),
) -> dict[str, dict[str, Any]]:
    """Run frozen incumbents deterministically on immutable CSVs and seed shared leaderboard."""
    from betting_analyst.model_lab import evaluate_config_walk_forward, load_model_config
    from research.quant_lab.ncaaf_lab import evaluate_ncaaf_config

    ctrl = SharedQuantController(state_dir)
    shared_dir = state_dir / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}

    for sp in sports:
        sp_u = sp.upper()
        model_id, rel_cfg = INCUMBENT_MAP[sp_u]
        csv_path = data_dir / f"{sp_u.lower()}_games.csv"
        cfg_path = repo_root / rel_cfg
        if not csv_path.exists() or not cfg_path.exists():
            continue

        cfg = load_model_config(cfg_path)
        df = pd.read_csv(csv_path)
        if sp_u == "NCAAF":
            res = evaluate_ncaaf_config(df, cfg, mc_sims_per_game=mc_sims)
        else:
            res = evaluate_config_walk_forward(df, cfg, mc_sims_per_game=mc_sims)
        hyb = res["models"]["final_ml_plus_mc_hybrid"]
        mb = res.get("market_benchmark") or {}
        spread_ll = (mb.get("spread_ats") or {}).get("log_loss")
        total_ll = (mb.get("total_ou") or {}).get("log_loss")

        dev_metrics = {
            "scored_count": int(res.get("oos_eval_games") or 0),
            "log_loss": round(float(hyb["log_loss"]), 5),
            "brier": round(float(hyb["brier"]), 5),
            "ece": round(float(hyb.get("ece", 0.0)), 5),
            "accuracy": round(float(hyb.get("accuracy", 0.0)), 4),
            "margin_mae": round(float(res.get("margin_mae", 0.0)), 3) if res.get("margin_mae") is not None else None,
            "spread_ats_ll": round(float(spread_ll), 5) if spread_ll is not None else None,
            "total_ou_ll": round(float(total_ll), 5) if total_ll is not None else None,
            "mean_clv_cents": None,
        }
        exp_id = f"incumbent-{sp_u.lower()}-{model_id}-baseline"
        exp_rec = {
            "experiment_id": exp_id,
            "timestamp_utc": _utc_now(),
            "provider": "incumbent",
            "sport": sp_u,
            "version": model_id,
            "config_path": rel_cfg,
            "split_id": f"walk_forward_mc{mc_sims}_snapshot_2026-12-15",
            "status": "INCUMBENT_BASELINE",
            "dev_metrics": dev_metrics,
            "paired_vs_incumbent": {"delta_log_loss": 0.0, "delta_brier": 0.0},
            "paired_vs_market": None,
        }
        ctrl._append_unique_jsonl(shared_dir / "experiments.jsonl", exp_rec, "experiment_id")
        ctrl._append_unique_jsonl(
            shared_dir / "findings.jsonl",
            {
                "finding_id": f"F-BASE-{sp_u}",
                "timestamp_utc": _utc_now(),
                "provider": "shared",
                "sport": sp_u,
                "experiment_id": exp_id,
                "verdict": "POSITIVE",
                "summary": (
                    f"Frozen incumbent {model_id} reproduced on immutable snapshot_2026-12-15 "
                    f"(N={dev_metrics['scored_count']}): LL={dev_metrics['log_loss']:.5f}, "
                    f"Brier={dev_metrics['brier']:.5f}, ECE={dev_metrics['ece']:.5f}."
                ),
                "evidence": dev_metrics,
                "do_not_repeat": False,
                "tags": ["incumbent", "baseline", sp_u.lower()],
            },
            "finding_id",
        )
        results[sp_u] = dev_metrics

    ctrl.write_shared_brief()
    return results


def build_challenger_prompt(
    *,
    provider: str,
    sport: str,
    task_id: str,
    baseline: dict[str, Any] | None,
    mc_sims: int = 500,
) -> str:
    sp_u = sport.upper()
    sp_l = sp_u.lower()
    inc_id, inc_cfg = INCUMBENT_MAP[sp_u]
    reviewer = PROVIDER_ROLES[provider]["peer_reviewer_for"]
    base_str = (
        f"LogLoss={baseline['log_loss']:.5f}, Brier={baseline['brier']:.5f}, "
        f"ECE={baseline['ece']:.5f}, N={baseline['scored_count']}"
        if baseline
        else "see baseline command output"
    )
    challenger_cfg = f"research/providers/{provider}/{sp_l}/challenger_v1.json"
    report_path = f"research/providers/{provider}/{sp_l}/latest_report.json"
    exp_id = f"{provider}-{sp_l}-r1-v1"
    finding_id = f"F-R1-{provider.upper()}-{sp_u}"
    handoff_id = f"H-R1-{provider.upper()}-{sp_u}"
    eval_mod = "research.quant_lab.ncaaf_lab" if sp_u == "NCAAF" else "betting_analyst.model_lab"
    repro_cmd = (
        f"/opt/quant-lab-v2/venv/bin/python -m {eval_mod} "
        f"--config {inc_cfg} --compare {challenger_cfg} --mc-sims {mc_sims}"
    )

    return (
        f"You are {PROVIDER_ROLES[provider]['display_name']} in Quant Lab V2 (Task {task_id}, Sport: {sp_u}, Round 1).\n"
        f"Your specialty angle: {PROVIDER_ANGLES[provider]}.\n"
        f"Sport research focus: {SPORT_FOCUS[sp_u]}.\n\n"
        f"STRICT SAFETY & ISOLATION RULES:\n"
        f"- You may ONLY create/edit files inside `research/providers/{provider}/{sp_l}/`.\n"
        f"- NEVER edit `configs/models/` (frozen incumbents), `src/`, or any other provider's directory.\n"
        f"- Zero lookahead leakage: use strictly pre-game features already supported by `model_lab.py`.\n"
        f"- Strictly offline research (Live Trading is Disabled).\n\n"
        f"STEPS:\n"
        f"1. Read `/opt/quant-lab-v2/state/shared/shared_brief.md` (if it exists) to see current leaderboard & discoveries.\n"
        f"2. Read frozen incumbent `{inc_cfg}` (current baseline on snapshot_2026-12-15: {base_str}).\n"
        f"3. Design and write an independent challenger config `{challenger_cfg}` with `\"model_version\": \"{provider}_{sp_l}_r1_v1\"`.\n"
        f"4. Run the exact deterministic A/B walk-forward benchmark:\n"
        f"   `PYTHONPATH=.:src {repro_cmd}`\n"
        f"5. Optionally refine `{challenger_cfg}` 1-2 times based on OOS Log-Loss, Brier, ECE, and market benchmark (spread/total LL).\n"
        f"6. Write `{report_path}` as valid JSON with this EXACT schema (honestly reporting POSITIVE, NULL, or NEGATIVE):\n"
        f"{{\n"
        f'  "experiment": {{\n'
        f'    "experiment_id": "{exp_id}",\n'
        f'    "provider": "{provider}",\n'
        f'    "sport": "{sp_u}",\n'
        f'    "version": "{provider}_{sp_l}_r1_v1",\n'
        f'    "config_path": "{challenger_cfg}",\n'
        f'    "split_id": "walk_forward_mc{mc_sims}_snapshot_2026-12-15",\n'
        f'    "status": "CANDIDATE_BEAT_INCUMBENT or REJECTED_NULL",\n'
        f'    "dev_metrics": {{"scored_count": <int>, "log_loss": <float>, "brier": <float>, "ece": <float>, "mean_clv_cents": null}},\n'
        f'    "paired_vs_incumbent": {{"delta_log_loss": <challenger_ll - incumbent_ll>, "delta_brier": <challenger_brier - incumbent_brier>}}\n'
        f"  }},\n"
        f'  "finding": {{\n'
        f'    "finding_id": "{finding_id}",\n'
        f'    "provider": "{provider}",\n'
        f'    "sport": "{sp_u}",\n'
        f'    "experiment_id": "{exp_id}",\n'
        f'    "verdict": "POSITIVE or NULL or NEGATIVE",\n'
        f'    "summary": "<2-sentence quantitative summary of what changed and exact OOS delta vs {inc_id}>",\n'
        f'    "evidence": {{"incumbent_ll": <float>, "challenger_ll": <float>, "incumbent_brier": <float>, "challenger_brier": <float>}},\n'
        f'    "do_not_repeat": <true if harmful/dead-end else false>,\n'
        f'    "tags": ["round1", "{provider}", "{sp_l}"]\n'
        f"  }},\n"
        f'  "handoff": {{\n'
        f'    "handoff_id": "{handoff_id}",\n'
        f'    "from_provider": "{provider}",\n'
        f'    "to_provider": "{reviewer}",\n'
        f'    "sport": "{sp_u}",\n'
        f'    "experiment_id": "{exp_id}",\n'
        f'    "repro_command": "PYTHONPATH=.:src {repro_cmd}",\n'
        f'    "open_questions": ["<1 concrete hypothesis or risk for {reviewer} to verify>"]\n'
        f"  }},\n"
        f'  "model": {{\n'
        f'    "model_id": "{provider}_{sp_l}_r1_v1",\n'
        f'    "provider": "{provider}",\n'
        f'    "sport": "{sp_u}",\n'
        f'    "config_path": "{challenger_cfg}",\n'
        f'    "status": "RESEARCH_CANDIDATE"\n'
        f"  }}\n"
        f"}}\n"
        f"Finish with a concise summary of exact incumbent vs challenger metrics."
    )


def build_peer_review_prompt(*, reviewer: str, target_provider: str) -> str:
    report_path = f"research/providers/{reviewer}/peer_review_r1/latest_report.json"
    return (
        f"You are {PROVIDER_ROLES[reviewer]['display_name']} performing Cross-Provider Peer Review for Round 1.\n"
        f"Your assigned peer-review target is `{target_provider}`.\n"
        f"1. Read `/opt/quant-lab-v2/state/shared/shared_brief.md`, `/opt/quant-lab-v2/state/shared/experiments.jsonl`, "
        f"`/opt/quant-lab-v2/state/shared/findings.jsonl`, and `/opt/quant-lab-v2/state/shared/handoffs.jsonl`.\n"
        f"2. Audit `{target_provider}`'s Round 1 configs and findings across NFL, NBA, NHL, and NCAAB for overfitting, "
        f"calibration drift, lookahead risk, or unreproducible deltas.\n"
        f"3. Write `{report_path}` (ONLY inside `research/providers/{reviewer}/peer_review_r1/`) with a `finding` object "
        f"(`finding_id`: `F-R1-REVIEW-{reviewer.upper()}-OF-{target_provider.upper()}`, `sport`: `ALL`, "
        f"`experiment_id`: `peer-review-r1-{reviewer}-of-{target_provider}`, `verdict`: `POSITIVE` or `NULL` or `LEAKAGE_ALERT`, "
        f"`summary`: concise peer-review verdict & Round 2 recommendations, `evidence`: dict, `do_not_repeat`: false, `tags`: [\"peer-review\", \"round1\"]).\n"
    )


def enqueue_round1_jobs(
    controller: SharedQuantController,
    baselines: dict[str, dict[str, Any]],
    *,
    mc_sims: int = 500,
) -> list[str]:
    """Idempotently enqueue 12 Round 1 challenger jobs + 3 cross-provider peer-review jobs."""
    existing_ids = {j["job_id"] for j in controller.list_jobs()}
    enqueued: list[str] = []

    for prio, task_id, sport, prov in ROUND1_SCHEDULE:
        jid = f"r1-{sport.lower()}-{prov}"
        if jid in existing_ids:
            continue
        prompt = build_challenger_prompt(
            provider=prov,
            sport=sport,
            task_id=task_id,
            baseline=baselines.get(sport),
            mc_sims=mc_sims,
        )
        controller.enqueue_job(
            job_id=jid,
            task_id=task_id,
            provider=prov,
            sport=sport,
            prompt=prompt,
            priority=prio,
            max_attempts=2,
        )
        enqueued.append(jid)

    for reviewer in ("openai", "claude", "gemini"):
        target = PROVIDER_ROLES[reviewer]["peer_reviewer_for"]
        jid = f"r1-review-{reviewer}-of-{target}"
        if jid in existing_ids:
            continue
        controller.enqueue_job(
            job_id=jid,
            task_id="QLV2-R1-REVIEW",
            provider=reviewer,
            sport="ALL",
            prompt=build_peer_review_prompt(reviewer=reviewer, target_provider=target),
            priority=5,
            max_attempts=2,
        )
        enqueued.append(jid)

    controller.write_status_snapshot()
    return enqueued


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Quant Lab V2 incumbent baselines and enqueue Round 1 jobs.")
    parser.add_argument("--state-dir", type=Path, default=Path("/opt/quant-lab-v2/state"))
    parser.add_argument("--workspaces-dir", type=Path, default=Path("/opt/quant-lab-v2/workspaces"))
    parser.add_argument("--data-dir", type=Path, default=Path("/opt/quant-lab-v2/data/immutable/snapshot_2026-12-15"))
    parser.add_argument("--repo-root", type=Path, default=Path("/opt/quant-lab-v2/workspaces/gemini"))
    parser.add_argument("--mc-sims", type=int, default=500)
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()

    baselines: dict[str, dict[str, Any]] = {}
    if not args.skip_baselines:
        baselines = seed_incumbent_baselines(
            state_dir=args.state_dir,
            data_dir=args.data_dir,
            repo_root=args.repo_root,
            mc_sims=args.mc_sims,
        )
    ctrl = SharedQuantController(args.state_dir, workspaces_dir=args.workspaces_dir)
    enqueued = enqueue_round1_jobs(ctrl, baselines, mc_sims=args.mc_sims)
    print(json.dumps({"baselines": baselines, "enqueued_jobs": enqueued, "total_jobs": len(ctrl.list_jobs())}, indent=2))


if __name__ == "__main__":
    main()
