# Quant V2 Multi-Agent Research Platform — Project Status

**Last Updated (UTC):** `2026-12-22T19:26:00Z`  
**Control Branch:** `research/project-control` (based on `audit/independent-verification-2026-12-22` @ `039a189`)  
**Production Branch:** `deploy/prod` @ `d7d7fa2` (**FROZEN — DO NOT MERGE OR DEPLOY WITHOUT EXPLICIT OWNER APPROVAL**)  
**Server:** Hetzner `seeker-02` (`4 vCPU`, `7.6 GiB RAM`, `113 GB` free disk)

---

## Executive Snapshot
| Workstream | Owner | Status | Key Artifact / Verification |
|---|---|---|---|
| Forensic Audit & Remediation (Phases 1–10) | Antigravity | **COMPLETED (Verified)** | `audit/independent-verification-2026-12-22` (`039a189`); `170/170` unit tests pass; `verify_audit_package.py` **2,845/2,845** independent checks across 52 experiments |
| Centralized Project Control Hub | Antigravity | **ACTIVE** | `research/project-control` → `control/*` + `/opt/quant-lab-v2/control/` (read-only for `quant-lab`) |
| Isolated Read-Only Prospective Holdout Collector | Antigravity | **ACTIVE (15-min Cron)** | `/opt/quant-lab-v2/prospective_holdout/` (`chmod 700 root:root`); 4 runs logged (`18:55:15Z`–`19:15:02Z`), 0 paid credits |
| **Codex V3.1 Independent Submission** | Codex (OpenAI) | **INDEPENDENTLY VERIFIED — NHL REGISTERED FOR BLIND EVAL** | PR #18 (`23d4c345`) + `research/openai/independent-v3` (`5d890dc2` / `3078182`); **13/13** private exports preserved & SHA-256 verified (`max_diff <= 5.0e-7`); full report in `control/evaluations/INDEPENDENT_EVALUATION_CODEX_V3_1.md` |
| **Claude Code Independent V3 Development** | Claude Code | **ACTIVE DEVELOPMENT (Contract Unblocked)** | `nshempstead1/betting-analyst-quant-claude` branch `research/claude/independent-v3` (`ae685d4`), `/opt/quant-lab-v2/workspaces/claude/independent-v3`; `EXP-001` complete (`nhl_fundamental_v3.0`, `0.67384` vs close `0.66996` on 2,624 test games), `exp002_nhl_carry_calibration.py` running; contract v2.0 delivered & read |
| Antigravity Differentiated Reference Baselines | Antigravity | **FROZEN REFERENCE** | `research/challengers/` (`developer="antigravity"`, `is_independent_provider_submission=false`) |

## Verified Reality Check (Including Independent Codex V3.1 Evaluation)
1. **Codex V3.1 is genuinely architecturally independent** from Antigravity (`codex_full` vs `prod_antigravity` market-relative logit correlation `0.538–0.707`, opposite-side picks `8.3%–14.5%`; vs Antigravity's NHL state-space baseline `0.0308`!).
2. **Codex NHL V3.1 is the top Codex candidate and is now registered frozen for blind prospective evaluation:** `codex_nhl_full` (`0.672115` on `N=3,153`) beats every pure-statistical baseline by `-0.0050` to `-0.0230` log loss with `0.0075` ECE, and the fixed `80/20` opening blend (`codex_informed`, `0.669247`) is `-0.000484` vs opening market (`95%` Wk CI `[-0.001204, +0.000190]`, spans zero).
3. **No statistically significant gain over opening market or `prod_antigravity` on strictly chronological OOF matched games:** On exact post-warmup OOF cohorts, neither `codex_full` blended with opening lines (`+0.000163` NHL, `+0.000783` NBA, `+0.000139` NCAAB, `-0.000075` NCAAF) nor OOF stacking `prod_antigravity + codex_full` improves OOF log loss over `prod_antigravity` or `open + prod_antigravity`.
4. **NCAAB Sequential Kalman preserved as a separate benchmark:** Independently verified at `0.516380` on `7,412` games vs `codex_full` `0.522839` (`+0.006459`, 95% Wk CI `[+0.003964, +0.009332]`); preserved separately and NOT replaced.
5. **No current model has verified executable profitability or beats closing market probabilities.** Prospective evaluation holdout runs from `2026-12-22T18:55:15Z` under root-only OS isolation (`chmod 700 root:root`).
