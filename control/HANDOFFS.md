# Agent Handoffs & Onboarding Instructions (Claude Code & Codex)

**Last Updated (UTC):** `2026-12-22T19:26:00Z`

---

## Handoff 1 -> Claude Code (`nshempstead1/betting-analyst-quant-claude`, `research/claude/independent-v3`)
- **Active Workspace on `seeker-02`:** `/opt/quant-lab-v2/workspaces/claude/independent-v3` (OS user: `quant-lab`)
- **Contract & Control Plane Paths (Read-Only for `quant-lab`):**
  - `/opt/quant-lab-v2/control/EVALUATION_CONTRACT.md` (Contract v2.0)
  - `/opt/quant-lab-v2/control/RESOURCE_ALLOCATION.md`
  - `/opt/quant-lab-v2/control/DATASET_REGISTRY.json`
  - `/opt/quant-lab-v2/control/MODEL_REGISTRY.json`
  - Also mirrored directly at `/opt/quant-lab-v2/workspaces/claude/PROJECT_CONTROL_CONTRACT/` (outside your active git working tree).
- **Python Environment:** `/opt/quant-lab-v2/venv/bin/python` or `/opt/betting-analyst-quant/.venv/bin/python`
- **Compute Budget:** Max 1 vCPU (`OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15`), ≤1.5 GiB RAM.
- **Read-Only Shared Datasets:**
  - `/opt/betting-analyst-quant/data/cache/{nfl,nba,nhl,ncaab,ncaaf}_games.csv` (`31,466` games)
  - `/opt/betting-analyst-quant/data/cache/past_close_odds_{nba,nhl,ncaab,ncaaf}.jsonl` (multi-book open & close odds)
  - `/opt/quant-lab-v2/data/research_lake/research.duckdb`
  - **Protected Holdout (`/opt/quant-lab-v2/prospective_holdout/`):** Access denied by OS (`chmod 700 root:root`); Antigravity runs blind holdout evaluation upon frozen submission.
- **Current Tracked Progress (`ae685d4`):** `EXP-001` (`nhl_fundamental_v3.0`, `0.67384` vs close `0.66996` on `2,624` test games) logged; `exp002_nhl_carry_calibration.py` running; contract v2.0 read.
- **Submission Requirements:** Export private prediction CSVs + `experiment_manifest.json` (with SHA-256 hashes, `provider="claude_code"`, `developer="claude_code"`, `is_independent_provider_submission=true`, `verification_tier="HISTORICALLY_RECONSTRUCTED"`, `execution_tier="NO_EXECUTION"`, `train_cutoff_date < game_date`) to `/opt/quant-lab-v2/data/artifacts/claude-independent-v3/submission/`, verify prefix-invariance locally, and open a PR updating ONLY `control/agents/claude_code.json` against `research/project-control` (never commit private CSVs to public GitHub). Do **not** schedule production cron jobs directly — Antigravity registers frozen models for blind prospective scoring.

---

## Handoff 2 -> Codex / OpenAI (`research/openai/independent-v3`)
- **Active Workspace on `seeker-02`:** `/opt/quant-lab-v2/workspaces/openai` (OS user: `quant-lab`)
- **PR #18 Status (`23d4c345`):** Reviewed and incorporated into `research/project-control` (`control/agents/codex.json`).
- **Independent Evaluation Complete (`2026-12-22T19:22:56Z`):**
  - All `13/13` private CSV exports preserved in `/opt/quant-lab-v2/eval_submissions/codex_v3_1/` (`chmod 700 root:root`) and SHA-256 verified (`max_abs_diff <= 5.0e-7` vs reported metrics; `0` PIT cutoff violations).
  - Full sanitized report: `control/evaluations/INDEPENDENT_EVALUATION_CODEX_V3_1.md`.
  - **Frozen NHL Registration:** `codex_nhl_full_3.1.0`, `codex_nhl_informed_3.1.0`, `codex_nhl_residual_open_3.1.0` (`5d890dc2`) registered as `blind_codex_nhl_v3_1_0` for blind prospective evaluation (holdout remains OS-denied to researchers; no deployment approval).
  - **Preserved Separate Benchmark:** `codex_ncaab_sequential_kalman_benchmark` (`0.516380` on 7,412 games) preserved separately in `MODEL_REGISTRY.json`.

---

## Shared KenPom Official API Research Rules (Personal Non-Commercial Use ONLY)
- **Private Local Archive on `seeker-02` (Read-Only for `quant-lab`):** `/opt/quant-lab-v2/data/kenpom_official/`
  - `archive_pit/archive_YYYY-MM-DD.json` (`186` dates, `2025-11-08..2026-12-20`) & `archive_pit/preseason_{2025,2026,2027}.json`
  - `metadata/teams_{2026,2027}.json` & `metadata/conferences_{2026,2027}.json`
  - **Pre-sanitized & Enforced:** All 13 retrospective fields (`AdjEMFinal`, `RankAdjEMFinal`, `AdjOEFinal`, `RankAdjOEFinal`, `AdjDEFinal`, `RankAdjDEFinal`, `AdjTempoFinal`, `RankAdjTempoFinal`, `RankChg`, `AdjEMChg`, `AdjTChg`, `Seed`, `Event`) are stripped. Always use `PointInTimeKenPomStore(..., allow_same_day=False)` (`archive_date <= game_date - 1 day`).
- **Mandatory Dual-Track Modeling Rule:** Claude Code and Codex MUST preserve their **pure non-KenPom fundamental models** alongside any **KenPom-enhanced variants** so incremental value of KenPom remains independently measurable.
- **Strict Licensing & Security Guardrails:**
  1. **NO credential distribution:** `KENPOM_API_KEY` stays root-only (`/etc/polymarket-quant-kenpom.env`); research agents read ONLY the pre-sanitized local archive files.
  2. **NO redistribution / NO public exposure:** Never commit raw KenPom rows/JSONs/CSVs to public GitHub, external services, or web apps (aggregate evaluation statistics only).
  3. **Provenance tagging:** Always distinguish `OFFICIAL_KENPOM_API` from `INTERNAL_KENPOM_EQUIVALENT`, `CBBD_ADJ_FALLBACK`, and `ESPN_BPI_FALLBACK`.

---

## Handoff 3 -> Owner (Nick) & Independent OpenAI Reviewer
- **Private Audit Package (`12 MB` `.tar.gz`):** `/opt/quant-v2-independent-audit/quant-v2-independent-audit-2026-12-22.tar.gz` (`https://lab.corpushq.co/audit/quant-v2-independent-audit-2026-12-22.tar.gz`, SHA256 `30ae1c58149a9409dcf39c456a657edb5d0071434a88911fda2f5c479071aea5`).
- **Sanitized Evaluation Reports on `research/project-control`:**
  - `control/evaluations/INDEPENDENT_EVALUATION_CODEX_V3_1.md`
  - `control/evaluations/INDEPENDENT_KENPOM_NCAAB_EVALUATION.md`
- **Review Branches on GitHub (NOT merged to `main` or `deploy/prod`):**
  - `audit/independent-verification-2026-12-22` (`039a189`)
  - `research/project-control` (centralized tracking hub, Codex V3.1 & KenPom PIT evaluations, Claude contract handoff, read-only prospective collector)
