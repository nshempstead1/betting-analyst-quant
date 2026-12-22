# Quant V2 Multi-Agent Research Platform — Project Status

**Last Updated (UTC):** `2026-12-22T21:40:00Z`  
**Control Branch:** `research/project-control` (based on `audit/independent-verification-2026-12-22` @ `039a189`)  
**Production Branch:** `deploy/prod` @ `c6bf977` (**READ-ONLY DASHBOARD & DEC-011 TRACKING ONLY — `POLYMARKET_LIVE_TRADING=0`, ZERO AUTOMATED ORDERS**)  
**Server:** Hetzner `seeker-02` (`4 vCPU`, `7.6 GiB RAM`, `107 GB` free disk)

---

## Centralized Raw Sports Data Warehouse (`DEC-017` v2 Hardened) — ACTIVE (`raw_v2_20261222T213826Z_228356`)

**LIVE & INDEPENDENTLY VERIFIED (`78,045,598` exact reconciled rows · `404` immutable content-addressed Zstd Parquet datasets · `5.5 GB` disk / `107 GB` free · `0` errors).** Hardened before scheduled daily refresh with immutable `objects/sha256/` storage (`0440`), atomic symlink switching & rollback, historical dataset preservation on `--daily-only` (`370` carried forward + `34` live-checked), strict promotion blocking on any error, expanded Official NHL API shift charts (`1,394/1,394` 2025 games + `328` 2026 games = `1,309,891` shift rows inside manifest), and **`404/404` independent SHA-256 + row-count verification as unprivileged `quant-lab`** (plus `403/403` bit-for-bit replay of prior release `raw_v2_20261222T213600Z_619619`). `RD05–RD08` are `READY_UNACKNOWLEDGED` (neither Claude nor Codex has yet acknowledged; Claude currently running `exp004_nba_fundamental.py`). See [RAW_DATA_INVENTORY_AND_ACQUISITION_REPORT.md](evaluations/RAW_DATA_INVENTORY_AND_ACQUISITION_REPORT.md).

## Model Plays & Records (DEC-011) — December 22, 2026

**ACTIVE & VERIFIED ON LIVE DASHBOARD (`deploy/prod` @ `c6bf977`, read-only / zero automated orders).** Upgraded `Live Paper` -> **`Model Plays & Records`** tab (`GET /api/paper-tracking` HTTP `200`) with automatic multi-market settlement (Polymarket US resolution + ESPN public scoreboards, incl. OT/PUSH/VOID/Props and withdrawn plays), independent pre-start CLV capture (`prestart_quote_tape.jsonl` capturing `123` upcoming live books + holdout tape), pre-issuance live book refresh & `STALE_QUOTE` flagging, OpenAI `LATE_PERSISTENCE` / chronology enforcement, Daily/Weekly/Monthly/All-Time windows, Consensus & Disagreement performance, and Original vs Current vs Closing odds. All `379` initial official plays preserved intact (`385` total official plays, `302` unique exposures, `9` withdrawn retained, `231` transparently flagged `STALE_QUOTE`, `0` timing/persistence/unpriced exceptions; `5`-min evaluator cron). Full QC investigation of NCAAF/NCAAB play counts & live ESPN settlement verification in [DEC011_QC_SETTLEMENT_AND_REMEDIATION_REPORT.md](evaluations/DEC011_QC_SETTLEMENT_AND_REMEDIATION_REPORT.md).

## Executive Snapshot
| Workstream | Owner | Status | Key Artifact / Verification |
|---|---|---|---|
| Forensic Audit & Remediation (Phases 1–10) | Antigravity | **COMPLETED (Verified)** | `audit/independent-verification-2026-12-22` (`039a189`); `verify_audit_package.py` **2,845/2,845** independent checks across 52 experiments |
| Centralized Project Control Hub | Antigravity | **ACTIVE** | `research/project-control` → `control/*` + `/opt/quant-lab-v2/control/` (read-only for `quant-lab`) |
| **Prospective Holdout Collector & Lossless Rotation (`BLK-008` RESOLVED)** | Antigravity | **ACTIVE (15-min Cron + Nightly Gzip)** | `/opt/quant-lab-v2/prospective_holdout/` (`0700 root:root`); empty `PROP`/`ALT` shell filter live; nightly lossless SHA-256-verified `gzip -9` rotation (`00:20 UTC`) |
| **Centralized Blind Prospective Runner (`BLK-007` RESOLVED)** | Antigravity | **ACTIVE (15:05 & 21:05 UTC Cron)** | `src/betting_analyst/blind_prospective_runner.py` + `/etc/cron.d/quant-v2-blind-prospective-inference`; retired standalone `claude-v3-prospective`; **`426` immutable pre-game predictions sealed for `2026-12-22` (`0` quarantined)** |
| **SportsDataIO 5-Sport Assessment & Isolated Pathways** | Antigravity | **COMPLETED (Trial Quarantined)** | Trial scrambling empirically verified (`0700 root:root`); Replay (`sportsdataio_replay/`) & Discovery Lab (`sportsdataio_discovery/`) isolated via `sportsdataio_isolated.py`; `0` Odds API credits consumed; report in `control/evaluations/SPORTSDATAIO_ENDPOINT_AND_PURCHASE_REPORT.md` |
| **Official KenPom API PIT & Exploratory Follow-Up** | Antigravity | **ACTIVE & VERIFIED (Personal Non-Commercial)** | `188` sanitized prior-day PIT dates (`2025-11-08..2026-12-22`, `13` retrospective fields stripped, `13:00 UTC` cron); 7-hypothesis exploratory follow-up in `control/evaluations/KENPOM_FOLLOWUP_EXPLORATORY_REPORT.md` |
| **Codex V3.1 / V4 Independent Research** | Codex (OpenAI) | **BLIND PROSPECTIVE ACTIVE & KENPOM PIT COMPLETE** | V3.1 `13/13` exports verified; `daily.sh` wired into centralized blind runner (`348` pre-game forecasts sealed `2026-12-22`); V4 KenPom PIT run completed on `5,747` games (`waiting_for_central_validation`) |
| **Claude Code Independent V3 Research** | Claude Code | **BLIND PROSPECTIVE ACTIVE & KENPOM COMPLETE** | `research/claude/independent-v3` (`472ff5e`); frozen `nhl_fundamental_v3.0` sealed (`11` pre-game forecasts `2026-12-22`) under centralized evaluator cron; `EXP-005/006/007/010` completed (`kenpom_bayes = 0.52412`, `-0.00676` vs fundamental); `EXP-004` NBA running |
| Antigravity Differentiated Reference Baselines | Antigravity | **FROZEN REFERENCE** | `research/challengers/` (`developer="antigravity"`, `is_independent_provider_submission=false`) |

## Verified Reality Check (`2026-12-22T20:35Z`)
1. **SportsDataIO Trial is scrambled and CANNOT replace The Odds API for live Pinnacle sharp lines:** Trial scores are scaled `1.2x–1.6x`, sportsbooks/injuries read `"Scrambled"`, betting splits exceed `100%` (`126%`), and sharp Sportsbook Groupings (`G1000`) return `401`. Discovery Lab Paid (`\$99–\$149/mo`) is next-day delayed only. Register **Free Discovery Lab (`\$0`)** first for unscrambled `2025–26` NBA expected minutes / props / line movement; prioritize **The Odds API (`\$25–\$79/mo`)** when ready to pay for live/prospective Pinnacle CLV.
2. **KenPom follow-up exploratory research (`N_oof = 4,850`):** Optimal KenPom weight decays monotonically with team games played (`w_kp(AG) = 55.6%` at `0–4` games -> `0.5%` at `15–24` games; OOF learned `tau = 5.83` games for AG and `11.17` games for Codex). Gains concentrate in **November** (`dyAG = 0.48063` vs AG `0.48741`), **non-conference**, and **`power_vs_nonpower`**. Crucially, when `|p_kp - p_open| >= 10pp` (`N = 278`), **`open_market` beats KenPom by `+0.05716`** (`[+0.02332, +0.09315]`) — large model-vs-market divergences are an unmodeled availability red flag, not free edge. *(All exploratory — requires fresh prospective validation.)*
3. **Blind prospective evaluation is LIVE across all three providers (`426` sealed pre-game rows for `2026-12-22`, `0` quarantined):** Codex (`348`), Claude `nhl_fundamental_v3.0` (`11`), and frozen `prod_antigravity` (`67`), governed by a single root-only cron with lossless nightly `gzip -9` SHA-256 rotation.
4. **No current model has verified executable profitability or beats closing market probabilities.** Production `deploy/prod` (`d7d7fa2`) remains completely untouched and frozen.

## Raw sports data · design published December 22

[Build plan](RAW_DATA_PLAN.md) · [Work queue](RAW_DATA_TRACKER.csv) · [Acceptance tests](RAW_DATA_CONTRACT.md). Implementation and source coverage require evidence.
