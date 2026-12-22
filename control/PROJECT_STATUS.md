# Quant V2 Multi-Agent Research Platform — Project Status

**Last Updated (UTC):** `2026-12-22T18:50:00Z`  
**Control Branch:** `research/project-control` (based on `audit/independent-verification-2026-12-22` @ `d63213f`)  
**Production Branch:** `deploy/prod` @ `d7d7fa2` (**FROZEN — DO NOT MERGE OR DEPLOY WITHOUT EXPLICIT OWNER APPROVAL**)  
**Server:** Hetzner `seeker-02` (`4 vCPU`, `7.6 GiB RAM`, `114 GB` free disk)

---

## Executive Snapshot
| Workstream | Owner | Status | Key Artifact / Verification |
|---|---|---|---|
| Forensic Audit & Remediation (Phases 1–10) | Antigravity | **COMPLETED (Review Pending)** | `audit/independent-verification-2026-12-22` (`d63213f`); 167/167 tests pass; `verify_audit_package.py` **2,845/2,845** independent checks passed across 52 experiments |
| Centralized Project Control Hub | Antigravity | **ACTIVE** | `research/project-control` -> `control/*` + `/opt/quant-lab-v2/control/` |
| Isolated Read-Only Prospective Holdout Collector | Antigravity | **ACTIVE** | `src/betting_analyst/prospective_collector.py` -> `/opt/quant-lab-v2/prospective_holdout/` (`chmod 700 root:root`) |
| Independent Bayesian / Player-Impact Models | Claude Code | **READY FOR ASSIGNMENT** | Workspace `/opt/quant-lab-v2/workspaces/claude` (branch `research/claude/main`) |
| Independent State-Space / Microstructure Models | Codex (OpenAI) | **READY FOR ASSIGNMENT** | Workspace `/opt/quant-lab-v2/workspaces/openai` (branch `research/openai/round1`) |
| Antigravity Differentiated Reference Baselines | Antigravity | **FROZEN REFERENCE** | `research/challengers/` (explicitly tagged `developer="antigravity"`, `is_independent_provider_submission=false`) |

## Verified Reality Check (Must Guide All New Research)
1. **No current pure-statistical model beats closing market probabilities** on Log-Loss across any of the 5 sports (NFL `+0.00896`, NBA `+0.01184`, NHL `+0.00173`, NCAAB `+0.00364`, NCAAF `+0.00587` for best models vs matched close).
2. **No current model has verified executable profitability.** All historical sportsbook-based ROI tables are **modeled scenarios** (`100%` or `100%/35%/0%` modeled maker fill rules; sportsbook-price taker simulation), NOT verified historical execution. Verified live fills are `UNAVAILABLE`.
3. **Exact matched post-warmup OOF stacking** of Antigravity + Antigravity's 3 first-pass reference baselines does **not** beat Antigravity alone (`+0.00758` NFL, `+0.00218` NBA, `+0.00211` NHL, `+0.00021` NCAAB, `-0.00014` NCAAF). Genuine independent alpha from Claude Code and Codex is required.
4. **Prospective evaluation holdout begins `2026-12-22T18:50Z`** under root-only protection (`/opt/quant-lab-v2/prospective_holdout/`). All historical datasets through `2026-12-21` are `HISTORICALLY_RECONSTRUCTED` (not untouched holdout).
