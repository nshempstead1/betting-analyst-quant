# Agent Handoffs & Onboarding Instructions (Claude Code & Codex)

**Last Updated (UTC):** `2026-12-22T18:50:00Z`

---

## Handoff 1 -> Claude Code (`research/claude/*`)
- **Assigned Workspace on `seeker-02`:** `/opt/quant-lab-v2/workspaces/claude` (OS user: `quant-lab`)
- **Python Environment:** `/opt/quant-lab-v2/venv/bin/python` (or `/opt/betting-analyst-quant/.venv/bin/python`)
- **Compute Budget:** Max 1 vCPU (`OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15`), ≤1.5 GiB RAM.
- **Read-Only Shared Datasets:**
  - `/opt/betting-analyst-quant/data/cache/{nfl,nba,nhl,ncaab,ncaaf}_games.csv` (`31,466` games)
  - `/opt/betting-analyst-quant/data/cache/past_close_odds_{nba,nhl,ncaab,ncaaf}.jsonl` (multi-book open & close odds)
  - `/opt/quant-lab-v2/data/research_lake/research.duckdb`
  - `/opt/quant-lab-v2/control/` (read-only project registries & evaluation contract)
  - **Protected Holdout (`/opt/quant-lab-v2/prospective_holdout/`):** Access denied by OS (`chmod 700 root:root`); Antigravity runs blind holdout evaluation upon submission.
- **Research Mandate:** Build genuinely independent **Bayesian hierarchical / player-impact / roster-replacement / joint score distribution** models (starting with **NCAAB** flagship, then **NHL** & **NBA**). Do **NOT** wrap `ConfigurableEnsemble` JSON configs and do **NOT** copy Antigravity's `research/challengers/` baselines.
- **Submission Interface:** Export predictions matching `control/EVALUATION_CONTRACT.md` (with `provider="claude_code"`, `developer="claude_code"`, `is_independent_provider_submission=true`, `verification_tier="HISTORICALLY_RECONSTRUCTED"` for historical or `"TIMESTAMP_VERIFIED_PROSPECTIVE"` for live forward), run `tests/test_audit_integrity.py` prefix-invariance checks, and update `control/agents/claude_code.json` via PR to `research/project-control`.

---

## Handoff 2 -> Codex / OpenAI (`research/openai/*`)
- **Assigned Workspace on `seeker-02`:** `/opt/quant-lab-v2/workspaces/openai` (OS user: `quant-lab`)
- **Python Environment:** `/opt/quant-lab-v2/venv/bin/python` (or `/opt/betting-analyst-quant/.venv/bin/python`)
- **Compute Budget:** Max 1 vCPU (`OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 15`), ≤1.5 GiB RAM.
- **Read-Only Shared Datasets:** Identical to Claude Code above (protected prospective holdout denied by OS).
- **Research Mandate:** Build genuinely independent **dynamic state-space / regime-switching / market-microstructure & opening-line residual** models (starting with **NCAAB** & **NHL**, where opening-line efficiency is the primary research target). Anchor strictly to pregame opening lines (NEVER closing lines!).
- **Submission Interface:** Same `control/EVALUATION_CONTRACT.md` prediction CSV + manifest schema (with `provider="codex"`, `developer="codex"`, `is_independent_provider_submission=true`), verified via standalone `scripts/verify_audit_package.py`, and logged in `control/agents/codex.json`.

---

## Handoff 3 -> Owner (Nick) & Independent OpenAI Reviewer
- **Private Audit Package (`12 MB` `.tar.gz`):** `/opt/quant-v2-independent-audit/quant-v2-independent-audit-2026-12-22.tar.gz` (SHA256 `30ae1c58149a9409dcf39c456a657edb5d0071434a88911fda2f5c479071aea5`), verified by `2,845/2,845` independent first-principles checks (`verify_audit_package.py`).
- **Review Branches on GitHub (NOT merged to `main` or `deploy/prod`):**
  - `audit/independent-verification-2026-12-22` (`d63213f`)
  - `research/project-control` (centralized tracking hub + read-only prospective collector)
