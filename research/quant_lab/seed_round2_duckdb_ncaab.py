"""Quant Lab V2 — Round 2 DuckDB Research Lake NCAAB Challenger Seeder (`claude` & `openai`).

Enqueues clean, isolated Round-2 NCAAB tasks on the upgraded shared DuckDB lake
(`/opt/quant-lab-v2/data/research_lake`, 27,134 NCAAB team-game rows with exact
possessions/ORtg/DRtg + 2025-2027 strictly preseason CBBD rosters + 591 CBBD closing lines)
benchmarking against Gemini v2 (`Holdout LL 0.50624`, `Brier 0.17099`, `N=2,793`).

Strictly offline & read-only. Never touches live trading, configs/models/, or systemd services.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from research.quant_lab.controller import PROVIDER_ROLES, SharedQuantController


def build_round2_duckdb_prompt(provider: str) -> str:
    prov = provider.strip().lower()
    reviewer = PROVIDER_ROLES[prov]["peer_reviewer_for"]
    angle = (
        "domain feature engineering, interaction/asymmetry ratios, pace/efficiency decomposition, "
        "and tree/linear hyperparameter optimization"
        if prov == "claude"
        else "statistical regularization, shrinkage/decay curves, 1-param temperature & Brier calibration, "
        "and disciplined feature pruning"
    )
    out_dir = f"research/providers/{prov}/ncaab"
    model_py = f"{out_dir}/duckdb_challenger_v2.py"
    preds_csv = f"{out_dir}/duckdb_holdout_preds_v2.csv"
    report_json = f"{out_dir}/latest_report.json"
    exp_id = f"{prov}-ncaab-r2-duckdb-v2"

    return (
        f"You are {PROVIDER_ROLES[prov]['display_name']} in Quant Lab V2 (Task QLV2-R2-NCAAB, Sport: NCAAB, Round 2 — Upgraded DuckDB Research Lake).\n"
        f"Your specialty angle: {angle}.\n\n"
        f"SHARED DATA LAKE (READ-ONLY, UPGRADED 2026-12-18):\n"
        f"- Lake root: `/opt/quant-lab-v2/data/research_lake`\n"
        f"- Shared evaluation & feature code: `/opt/quant-lab-v2/shared_research_repo` (use `PYTHONPATH=/opt/quant-lab-v2/shared_research_repo:/opt/quant-lab-v2/shared_research_repo/src`)\n"
        f"- Contains: 27,134 NCAAB `team_statistics` rows (100% exact possessions, off_rating, def_rating across 2025-2027), "
        f"26,436 strictly preseason CBBD `rosters` & `players` rows (`available_at_ts = {{season-1}}-10-15T00:00:00Z`), "
        f"and 591 CBBD closing lines on the frozen holdout (`2026-02-28+`).\n"
        f"- Benchmark to beat (Gemini v2 `research/gemini/models/ncaab_kenpom_method_v2.py`):\n"
        f"    * Dev Walk-Forward (`N=5,926`): LL=0.53778, Brier=0.18081, ECE=0.0099, MarginMAE=9.60, TotalMAE=13.92\n"
        f"    * Frozen Holdout (`N=2,793`, `2026-02-28+`): LL=0.50624, Brier=0.17099, ECE=0.0283, MarginMAE=10.64, TotalMAE=13.89\n"
        f"    * CBBD Closing Market Slice (`N=591`): Close LL=0.51977 vs Gemini v2 LL=0.52569\n\n"
        f"STRICT SAFETY & ISOLATION RULES:\n"
        f"- ONLY create/edit files inside `{out_dir}/`.\n"
        f"- NEVER modify `configs/models/`, `src/`, `/opt/quant-lab-v2/data/`, or any other provider's directory.\n"
        f"- ZERO look-ahead leakage: every feature MUST respect `available_at_ts <= decision_cutoff_ts` (6h pre-tipoff).\n"
        f"- ZERO paid API calls, ZERO trading keys, ZERO live orders.\n\n"
        f"STEPS:\n"
        f"1. Inspect `/opt/quant-lab-v2/shared_research_repo/research/evaluation/framework.py` and "
        f"`/opt/quant-lab-v2/shared_research_repo/research/gemini/models/ncaab_kenpom_method_v2.py` (for data schema & exact frozen holdout split).\n"
        f"2. Build your own INDEPENDENT strictly point-in-time NCAAB model in `{model_py}` using your specialty angle.\n"
        f"   Use the EXACT shared split `create_frozen_holdout_split(final_df, sport='NCAAB', holdout_fraction=0.20)` and `evaluate_model_predictions(..., persist_to_db=False)`.\n"
        f"3. Save frozen holdout predictions to `{preds_csv}` with columns: "
        f"`game_id, raw_prob, calibrated_prob, pred_margin_home, pred_total, features_available_at_ts` "
        f"(so `research/ensemble/blender.py` can blend all 3 providers apples-to-apples!).\n"
        f"4. Run `/opt/quant-lab-v2/venv/bin/python {model_py}` with `PYTHONPATH=/opt/quant-lab-v2/shared_research_repo:/opt/quant-lab-v2/shared_research_repo/src`.\n"
        f"5. Write `{report_json}` with valid JSON matching the Quant Lab V2 report schema (`experiment`, `finding`, `handoff`, `model`), "
        f"using `experiment_id`: `{exp_id}`, `split_id`: `duckdb_frozen_holdout_2026-02-28`, and honest `paired_vs_incumbent` deltas vs Gemini v2 (0.50624 LL / 0.17099 Brier), "
        f"handing off to `{reviewer}` for peer review.\n"
        f"Finish with a concise summary of exact Dev Walk-Forward, Frozen Holdout, and CBBD Closing Slice metrics."
    )


def enqueue_round2_duckdb_ncaab(
    state_dir: Path = Path("/opt/quant-lab-v2/state"),
    providers: tuple[str, ...] = ("claude", "openai"),
    priority: int = 1,
) -> list[dict[str, Any]]:
    ctrl = SharedQuantController(state_dir)
    enqueued: list[dict[str, Any]] = []
    for idx, prov in enumerate(providers, start=1):
        job_id = f"r2-duckdb-ncaab-{prov}-01"
        prompt = build_round2_duckdb_prompt(prov)
        try:
            rec = ctrl.enqueue_job(
                job_id=job_id,
                task_id="QLV2-R2-NCAAB",
                provider=prov,
                sport="NCAAB",
                prompt=prompt,
                priority=priority + idx - 1,
                max_attempts=2,
            )
            enqueued.append(rec)
        except Exception as exc:
            enqueued.append({"job_id": job_id, "provider": prov, "status": f"SKIPPED ({exc})"})
    return enqueued


def main() -> None:
    p = argparse.ArgumentParser(description="Enqueue Round-2 DuckDB NCAAB jobs for Claude & OpenAI")
    p.add_argument("--state-dir", default="/opt/quant-lab-v2/state")
    p.add_argument("--providers", nargs="+", default=["claude", "openai"])
    args = p.parse_args()
    out = enqueue_round2_duckdb_ncaab(Path(args.state_dir), tuple(args.providers))
    for item in out:
        print(f"  [{item.get('provider')}] {item.get('job_id')} -> {item.get('status')}")


if __name__ == "__main__":
    main()
