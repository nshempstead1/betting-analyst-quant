# Quant V2 Multi-Agent Research Platform — Project Status

**P0 · 24 Dec 2026 · [REBUILD-2526-01](REBUILD_2025_2026.md)** — Antigravity, Claude Code and Codex each read your new queue entry now and publish your own receipt. Refit independently on approved 2025 and 2026 history in a separate cohort. Earlier 2025-only limits still govern DEC-027. No protected outcomes, trading or changes to existing grades. Dispatch pending owner confirmations.

**P0 · [RAW-LIVE-01](RAW_TO_LIVE.md)** — Antigravity, Claude and Codex each acknowledge your own assignment before the next research run. Track evidence from training through live grading.

**Last Updated (UTC):** `2026-12-22T22:52:00Z`  
**Control Branch:** `research/project-control` (based on `audit/independent-verification-2026-12-22` @ `039a189`)  
**Production Branch:** `deploy/prod` @ `c6bf977` (**READ-ONLY DASHBOARD & DEC-011 TRACKING ONLY — `POLYMARKET_LIVE_TRADING=0`, ZERO AUTOMATED ORDERS**)  
**Server:** Hetzner `seeker-02` (`4 vCPU`, `7.6 GiB RAM`, `107 GB` free disk)

---

## Centralized Data Utilization Matrix (`DEC-019`) — LIVE AUDIT PUBLISHED

**See [DATA_UTILIZATION_MATRIX.md](DATA_UTILIZATION_MATRIX.md) & [DATA_UTILIZATION_MATRIX.json](DATA_UTILIZATION_MATRIX.json).** Direct code/runtime audit of all `14` active live paper models proves **`0/14` active live models currently consume the `78.0M`-row raw warehouse, the sanitized KenPom PIT archive, or SportsDataIO Discovery Lab** (Claude `1a38f58` acknowledged `RD05`/`RD07` and began offline `raw_warehouse` integration in `v3/nhl/raw.py`; Codex `RD06`/`RD08` remain `UNACKNOWLEDGED`). **No new data purchases are needed** — priority is proving adoption, measuring matched chronological improvement, and measuring cross-agent play independence.

## SportsDataIO Discovery Lab v2 Hardened (`DEC-019`) — ACTIVE (`dlab_v2_20261222T224947Z_827895`)

**IMMUTABLE, OUTCOME-SEPARATED & PIT-GUARDED (`27` datasets · `432,418` rows · `27/27` independently verified as `quant-lab` · `18/18` regression tests PASS).** Physical separation isolated final scores in `outcomes/settlement_outcomes.parquet`, automatically quarantined **`135` post-start odds rows** (`108` NCAAB, `23` NCAAF, `3` NBA, `1` NHL), and proved all 3 historical projection tables (`NFL`/`NBA`/`NHL`) lack publication timestamps (`NBA Started` `99.97%` post-hoc — stripped) so projections are **automatically excluded from confirmatory backtests** via `load_discovery_lab_parquet(allow_unverified_pit=False)`. Confirmatory NFL `2025` 7-horizon benchmark (`N=74`) & exploratory NBA/NHL ablations published in [SPORTSDATAIO_DISCOVERY_LAB_VERIFICATION_REPORT.md](evaluations/SPORTSDATAIO_DISCOVERY_LAB_VERIFICATION_REPORT.md). Auto-resume cron (`00:15` & `23:00 UTC`) completes remaining NBA/NHL/NFL/NCAAB dates & line movement. `DL01` (Claude) and `DL02` (Codex) assigned with **`ACK_REQUIRED`**.

## Centralized Raw Sports Data Warehouse (`DEC-017` v2 Hardened) — ACTIVE (`raw_v2_20261222T213826Z_228356`)

**LIVE & INDEPENDENTLY VERIFIED (`78,045,598` exact reconciled rows · `404` immutable content-addressed Zstd Parquet datasets · `5.5 GB` disk / `107 GB` free · `0` errors).** Hardened with immutable `objects/sha256/` storage (`0440`), atomic symlink switching & rollback, historical preservation on `--daily-only`, expanded Official NHL API shift charts (`1,309,891` rows across `1,722` games), and `404/404` `quant-lab` verification. Claude acknowledged `RD05`/`RD07` (`1a38f58`); Codex `RD06`/`RD08` remain `READY_UNACKNOWLEDGED`. See [RAW_DATA_INVENTORY_AND_ACQUISITION_REPORT.md](evaluations/RAW_DATA_INVENTORY_AND_ACQUISITION_REPORT.md).

## Model Plays & Records (DEC-011) — December 22, 2026

**ACTIVE & VERIFIED ON LIVE DASHBOARD (`deploy/prod` @ `c6bf977`, read-only / zero automated orders).** Last successful 5-min tick `2026-12-22T22:50:51Z` (`29` scan receipts, `427` official issued plays / `341` unique exposures, `8` settled plays, `140` live quotes refreshed, `0` unpriced plays). Full QC & settlement report in [DEC011_QC_SETTLEMENT_AND_REMEDIATION_REPORT.md](evaluations/DEC011_QC_SETTLEMENT_AND_REMEDIATION_REPORT.md).

## Executive Snapshot
| Workstream | Owner | Status | Key Artifact / Verification |
|---|---|---|---|
| Forensic Audit & Remediation (Phases 1–10) | Antigravity | **COMPLETED (Verified)** | `audit/independent-verification-2026-12-22` (`039a189`); `verify_audit_package.py` **2,845/2,845** independent checks across 52 experiments |
| Centralized Project Control Hub | Antigravity | **ACTIVE** | `research/project-control` → `control/*` + `/opt/quant-lab-v2/control/` (read-only for `quant-lab`) |
| **Prospective Holdout Collector & Lossless Rotation (`BLK-008` RESOLVED)** | Antigravity | **ACTIVE (15-min Cron + Nightly Gzip)** | `/opt/quant-lab-v2/prospective_holdout/` (`0700 root:root`); empty `PROP`/`ALT` shell filter live; nightly lossless SHA-256-verified `gzip -9` rotation (`00:20 UTC`) |
| **Centralized Blind Prospective Runner (`BLK-007` RESOLVED)** | Antigravity | **ACTIVE (15:05 & 21:05 UTC Cron)** | `src/betting_analyst/blind_prospective_runner.py` + `/etc/cron.d/quant-v2-blind-prospective-inference`; retired standalone `claude-v3-prospective`; **`426` immutable pre-game predictions sealed for `2026-12-22` (`0` quarantined)** |
| **SportsDataIO Discovery Lab (5 Free Keys, `DEC-018`) & Trial Isolation** | Antigravity | **ACTIVE & UNSCRAMBLED VERIFIED** | `5/5` keys `HTTP 200` unscrambled (`1.000x` exact); `18` Parquet datasets (`422,126` rows, `9.47 MB`, `18/18` hashes verified as `quant-lab`); auto-resume cron `00:15 UTC`; trial quarantined (`0700 root:root`); `0` Odds API credits consumed; report in `control/evaluations/SPORTSDATAIO_DISCOVERY_LAB_VERIFICATION_REPORT.md` |
| **Official KenPom API PIT & Exploratory Follow-Up** | Antigravity | **ACTIVE & VERIFIED (Personal Non-Commercial)** | `188` sanitized prior-day PIT dates (`2025-11-08..2026-12-22`, `13` retrospective fields stripped, `13:00 UTC` cron); 7-hypothesis exploratory follow-up in `control/evaluations/KENPOM_FOLLOWUP_EXPLORATORY_REPORT.md` |
| **Codex V3.1 / V4 Independent Research** | Codex (OpenAI) | **BLIND PROSPECTIVE ACTIVE & KENPOM PIT COMPLETE** | V3.1 `13/13` exports verified; `daily.sh` wired into centralized blind runner (`348` pre-game forecasts sealed `2026-12-22`); V4 KenPom PIT run completed on `5,747` games (`waiting_for_central_validation`) |
| **Claude Code Independent V3 Research** | Claude Code | **BLIND PROSPECTIVE ACTIVE & KENPOM COMPLETE** | `research/claude/independent-v3` (`472ff5e`); frozen `nhl_fundamental_v3.0` sealed (`11` pre-game forecasts `2026-12-22`) under centralized evaluator cron; `EXP-005/006/007/010` completed (`kenpom_bayes = 0.52412`, `-0.00676` vs fundamental); `EXP-004` NBA running |
| Antigravity Differentiated Reference Baselines | Antigravity | **FROZEN REFERENCE** | `research/challengers/` (`developer="antigravity"`, `is_independent_provider_submission=false`) |

## Verified Reality Check (`2026-12-22T22:31Z`)
1. **SportsDataIO Discovery Lab (5 Free Keys, `DEC-018`) vs Scrambled Trial:** All 5 free Discovery Lab keys (`NFL 2025`, `CFB 2025`, `NBA 2025–26`, `NHL 2025–26`, `CBB 2025–26`) are **100% unscrambled** (`1.000x` match to `nflverse`/`sdv`), unlocking real NBA expected player minutes, NHL projected starting goalies, NFL weekly projections, and second-level `Consensus` line movement (`T-24h..Close`) at `\$0` cost. However, Discovery Lab covers the **last completed season only** (`Consensus` odds only, no live Pinnacle/Circa lines, no CBB/CFB injury feed), and the Trial key remains scrambled and quarantined (`0700 root:root`). Prioritize **The Odds API (`\$25–\$79/mo`)** when ready to pay for live/prospective Pinnacle CLV.
2. **KenPom follow-up exploratory research (`N_oof = 4,850`):** Optimal KenPom weight decays monotonically with team games played (`w_kp(AG) = 55.6%` at `0–4` games -> `0.5%` at `15–24` games; OOF learned `tau = 5.83` games for AG and `11.17` games for Codex). Gains concentrate in **November** (`dyAG = 0.48063` vs AG `0.48741`), **non-conference**, and **`power_vs_nonpower`**. Crucially, when `|p_kp - p_open| >= 10pp` (`N = 278`), **`open_market` beats KenPom by `+0.05716`** (`[+0.02332, +0.09315]`) — large model-vs-market divergences are an unmodeled availability red flag, not free edge. *(All exploratory — requires fresh prospective validation.)*
3. **Blind prospective evaluation is LIVE across all three providers (`426` sealed pre-game rows for `2026-12-22`, `0` quarantined):** Codex (`348`), Claude `nhl_fundamental_v3.0` (`11`), and frozen `prod_antigravity` (`67`), governed by a single root-only cron with lossless nightly `gzip -9` SHA-256 rotation.
4. **No current model has verified executable profitability or beats closing market probabilities.** Production `deploy/prod` (`d7d7fa2`) remains completely untouched and frozen.

## Raw sports data · design published December 22

[Build plan](RAW_DATA_PLAN.md) · [Work queue](RAW_DATA_TRACKER.csv) · [Acceptance tests](RAW_DATA_CONTRACT.md). Implementation and source coverage require evidence.
