# Quant V2 Multi-Agent Research Platform — Project Status

**Last Updated (UTC):** `2026-12-22T20:14:00Z`  
**Control Branch:** `research/project-control` (based on `audit/independent-verification-2026-12-22` @ `039a189`)  
**Production Branch:** `deploy/prod` @ `d7d7fa2` (**FROZEN — DO NOT MERGE OR DEPLOY WITHOUT EXPLICIT OWNER APPROVAL**)  
**Server:** Hetzner `seeker-02` (`4 vCPU`, `7.6 GiB RAM`, `113 GB` free disk)

---

## Live paper tracking — December 22, 2026

**Owner approved.** Server activation still needs evidence for each provider. [DEC-011 recording rules and checks](PAPER_TRACKING.md) apply from the decision forward.

## Executive Snapshot
| Workstream | Owner | Status | Key Artifact / Verification |
|---|---|---|---|
| Forensic Audit & Remediation (Phases 1–10) | Antigravity | **COMPLETED (Verified)** | `audit/independent-verification-2026-12-22` (`039a189`); `176/176` unit tests pass; `verify_audit_package.py` **2,845/2,845** independent checks across 52 experiments |
| Centralized Project Control Hub | Antigravity | **ACTIVE** | `research/project-control` → `control/*` + `/opt/quant-lab-v2/control/` (read-only for `quant-lab`) |
| Isolated Read-Only Prospective Holdout Collector | Antigravity | **ACTIVE (15-min Cron)** | `/opt/quant-lab-v2/prospective_holdout/` (`chmod 700 root:root`); 4+ runs logged, 0 paid credits |
| **Official KenPom API PIT Integration & NCAAB Eval** | Antigravity | **ACTIVE & VERIFIED (Personal Non-Commercial)** | `/etc/polymarket-quant-kenpom.env` (`0600 root:root`) verified `HTTP 200`; `188` sanitized prior-day archive dates (`2025-11-08..2026-12-22`) + preseason `2025–2027` in `/opt/quant-lab-v2/data/kenpom_official/` (13 retrospective fields stripped, daily `13:00 UTC` cron active); evaluation in `control/evaluations/INDEPENDENT_KENPOM_NCAAB_EVALUATION.md` |
| **SportsDataIO Trial Integration** | Antigravity | **AUTHENTICATED (Strictly Isolated Trial)** | `/etc/polymarket-quant-sportsdataio.env` (`0600 root:root`) verified `HTTP 200` across `NBA, NHL, NFL, CBB, CFB`; trial data isolated at `/opt/quant-lab-v2/data/sportsdataio_trial/` (`0700 root:root`) |
| **Codex V3.1 Independent Submission** | Codex (OpenAI) | **INDEPENDENTLY VERIFIED — NHL REGISTERED FOR BLIND EVAL** | PR #18 (`23d4c345`) + `research/openai/independent-v3` (`5d890dc2` / `3078182`); **13/13** private exports preserved & SHA-256 verified (`max_diff <= 5.0e-7`); full report in `control/evaluations/INDEPENDENT_EVALUATION_CODEX_V3_1.md` |
| **Claude Code Independent V3 Development** | Claude Code | **ACTIVE DEVELOPMENT (Contract Unblocked)** | `nshempstead1/betting-analyst-quant-claude` branch `research/claude/independent-v3` (`ae685d4`), `/opt/quant-lab-v2/workspaces/claude/independent-v3`; `EXP-001` complete (`nhl_fundamental_v3.0`, `0.67384` vs close `0.66996` on 2,624 test games), `exp002_nhl_carry_calibration.py` running; contract v2.0 delivered & read |
| Antigravity Differentiated Reference Baselines | Antigravity | **FROZEN REFERENCE** | `research/challengers/` (`developer="antigravity"`, `is_independent_provider_submission=false`) |

## Verified Reality Check (Including Codex V3.1 & Official PIT KenPom)
1. **Codex V3.1 is genuinely architecturally independent** from Antigravity (`codex_full` vs `prod_antigravity` market-relative logit correlation `0.538–0.707`, opposite-side picks `8.3%–14.5%`; vs Antigravity's NHL state-space baseline `0.0308`!).
2. **Official PIT KenPom (`archive_date <= game_date - 1 day`, 13 retrospective fields stripped) adds genuine independent fundamental value** (`mkt-rel logit corr = 0.2896` vs `prod_antigravity`, `0.0270` for preseason prior!): beats `prod_antigravity` in **November (`-0.00666`)**, **early season Nov 1–Dec 5 (`-0.00469`)**, **non-conference (`-0.00230`)**, **Power-5 (`-0.00175`)**, and **neutral sites (`-0.00171`)**, and improves OOF ML & Spread MAE when combined with `prod_antigravity` (`-0.001015` ML LL, `-0.0492` Spread MAE), `codex_seq_kalman` (`-0.004245` ML LL), and `codex_full` (`-0.009268` ML LL, `-1.1813` Spread MAE). However, **neither KenPom alone nor OOF combinations statistically significantly beat opening or closing sportsbook prices yet**.
3. **Codex NHL V3.1 is registered frozen for blind prospective evaluation (`blind_codex_nhl_v3_1_0`).**
4. **NCAAB Sequential Kalman preserved as a separate benchmark** (`0.516380` on `7,412` games vs `codex_full` `0.522839`).
5. **No current model has verified executable profitability or beats closing market probabilities.** Prospective holdout runs from `2026-12-22T18:55:15Z` under root-only OS isolation (`chmod 700 root:root`).
