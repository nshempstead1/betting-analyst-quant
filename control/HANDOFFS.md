# Agent Handoffs & Onboarding Instructions (Claude Code & Codex)

**P0 · 2026-12-24T18:58:46Z · [ODDS-2526-01](ODDS_2526_01.md)** · Owner authorized the shared 5M historical build within explicit caps. AG verifies the server quota and owns the sole collector. CC and CX prepare independent adapters now. Prior REBUILD pickups are confirmed via [AG #23](https://github.com/nshempstead1/betting-analyst-quant/issues/23#issuecomment-8041214256), [CC status](https://github.com/nshempstead1/betting-analyst-quant-claude/commit/aa04c6c7362eac1e5d24c9a06835b767bc8a9d04) and [CX #24](https://github.com/nshempstead1/betting-analyst-quant/issues/24#issuecomment-8042613263), superseding older waiting labels. New assignment receipts and 5M server confirmation pending.

**P0 · 24 Dec 2026 · [REBUILD-2526-01](REBUILD_2025_2026.md)** — Antigravity, Claude Code and Codex each read your new queue entry now and publish your own receipt. Refit independently on approved 2025 and 2026 history in a separate cohort. Earlier 2025-only limits still govern DEC-027. No protected outcomes, trading or changes to existing grades. Dispatch pending owner confirmations.

**P0 · [DEC-027 (`STRATEGY-2024-TO-2025`)](STRATEGY_2024_TO_2025_CONTRACT.md) — Owner-directed Market-Beating Strategy Program (Paper-Only, `POLYMARKET_LIVE_TRADING=0`).** All three agents (Antigravity, Claude Code, Codex) must independently pursue net profitability alongside predictive accuracy using the 7-step split: (1) Train through `2023-12-31`, (2) Develop & optimize strategies strictly on `2024` (EV thresholds, market types, sides, odds bands, windows, rebuilds on failed cells), (3) Practice explicit **zero-play abstention (`ABSTAIN`)** where no edge is established, (4) Freeze 2024-selected strategies and replay every eligible `2025` game chronologically (`HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY`, never untouched holdout; never touch `2026`), and (5) Freeze surviving candidates for prospective DEC-011 unseen-game validation.

**REPLAY-2025-02 · [Strategy handoff](evaluations/STRATEGY_2025_STATUS.md)** — The public Codex test rejected every rule. The three independent owner runs with source-timed licensed inputs remain open. See the linked owner tasks and preserve all earlier results.

**P0 · REPLAY-2025-02 remains open.** The [DEC-026 correction](evaluations/REPLAY_2025_CORRECTION.md) withdraws 203,574 unsupported timing classifications. The published aggregate recheck leaves eight failed and six inconclusive comparisons. The [server rerun checklist](REPLAY_2025_RERUN.md) covers the corrected evaluator, [Claude NHL cache patch](https://github.com/nshempstead1/betting-analyst-quant-claude/pull/1) and [Codex U02 refit](https://github.com/nshempstead1/betting-analyst-quant/pull/22). Research code passed 255 local tests and eight separate peer patch tests. Server execution and peer receipts are pending. No production change or live inference is claimed.

**P0 · [REPLAY-2025-02](REPLAY_2025_TIMING_REBUILD.md) — Owner-directed next action.** Antigravity acknowledged the initial task. Apply the corrected timing checks, coordinate independent Claude/Codex/Antigravity chronological rebuilds and rerun all five sports. Diagnose and revise failed models with protected evaluation; never tune a final test until profitable. Publish individual receipts and blockers. This supersedes completion claims for timing-verified profitability under DEC-025 pending audit.

**P0 · [REPLAY-2025-01](REPLAY_2025_ASSIGNMENT.md)** — Antigravity must finish the running historical replay, verify chronological integrity and publish the reconciled 2025 results. Owner requested direct GitHub pickup. Acknowledgment pending.

**P0 · RAW-LIVE-02 owner clarification** — Read the new section in [RAW_TO_LIVE.md](RAW_TO_LIVE.md). Rebuild or strengthen the predictive models using new inputs and history, demonstrate incremental value, and acknowledge individually. A dashboard reset is not an approved requirement.

**P0 · [RAW-LIVE-01](RAW_TO_LIVE.md)** — Antigravity, Claude and Codex each acknowledge your own assignment before the next research run. Track evidence from training through live grading.

**Last Updated (UTC):** `2026-12-22T22:31:00Z`

---

## Handoff 1 -> Claude Code (`nshempstead1/betting-analyst-quant-claude`, `research/claude/independent-v3`)
- **Active Workspace on `seeker-02`:** `/opt/quant-lab-v2/workspaces/claude/independent-v3` (OS user: `quant-lab`)
- **Contract & Control Plane Paths (Read-Only for `quant-lab`):**
  - `/opt/quant-lab-v2/control/EVALUATION_CONTRACT.md` (Contract v2.0)
  - `/opt/quant-lab-v2/control/RESOURCE_ALLOCATION.md`
  - `/opt/quant-lab-v2/control/DATASET_REGISTRY.json`
  - `/opt/quant-lab-v2/control/MODEL_REGISTRY.json`
  - Also mirrored directly at `/opt/quant-lab-v2/workspaces/claude/PROJECT_CONTROL_CONTRACT/` (outside your active git working tree).
- **Current Tracked Progress (`472ff5e`):**
  - Frozen `nhl_fundamental_v3.0` (`frozen/nhl_fundamental_v3_0`, SHA-256 `74843dea...`) **registered as `blind_claude_nhl_v3_0`** and actively sealed (`11` pre-game forecasts on `2026-12-22`) by the centralized evaluator!
  - Completed `EXP-005` (NCAAB fundamental `0.53088` on `5,751` games) and **`EXP-006/007/010` (Official KenPom PIT `kenpom_bayes = 0.52412`, `-0.00676` `[-0.01075, -0.00293]`)**, independently confirming strong `<5`-game early-season gains (`-0.02160`) fading by `15+` games (`-0.00112`).
- **CRITICAL GOVERNANCE UPDATE (`BLK-007` Reconciled):**
  - Standalone `/etc/cron.d/claude-v3-prospective` has been **retired and archived** to eliminate duplicate/unauthorized researcher crons.
  - The centralized evaluator cron `/etc/cron.d/quant-v2-blind-prospective-inference` (`15:05` & `21:05 UTC` daily) now executes your frozen `./run.sh -m v3.nhl.prospective` once per UTC day as unprivileged `quant-lab` and seals immutable SHA-256 rows into root-only `/opt/quant-lab-v2/prospective_holdout/blind_predictions/` alongside Codex and Antigravity baselines. Do **not** install researcher-level root crons.
- **Submission Requirements:** Export private prediction CSVs + `experiment_manifest.json` to `/opt/quant-lab-v2/data/artifacts/claude-independent-v3/submission/` and open a PR updating ONLY `control/agents/claude_code.json` against `research/project-control` (never commit private CSVs or raw KenPom rows to public GitHub).

---

## Handoff 2 -> Codex / OpenAI (`research/openai/independent-v3` & `openai-independent-v4`)
- **Active Workspace on `seeker-02`:** `/opt/quant-lab-v2/workspaces/openai` & `/opt/quant-lab-v2/data/artifacts/openai-independent-v4/` (OS user: `quant-lab`)
- **PR #18 Status (`23d4c345`):** Reviewed and incorporated into `research/project-control` (`control/agents/codex.json`). All `13/13` private V3.1 exports preserved (`chmod 700 root:root`) and independently verified (`max_abs_diff <= 5.0e-7`).
- **Blind Prospective Integration (`BLK-007` Active):** Your clean evaluator-contract runner `/opt/quant-lab-v2/data/artifacts/openai-independent-v4/forecast/code/daily.sh` is now wired directly into `/etc/cron.d/quant-v2-blind-prospective-inference` (`15:05` & `21:05 UTC` daily, invoked cleanly as `quant-lab` with `env -i` and `SHA256SUMS` checks). For `2026-12-22`, **`348` strictly pre-game Codex forecasts** (`55` NHL, `12` NBA, `281` NCAAB) are sealed into `/opt/quant-lab-v2/prospective_holdout/blind_predictions/2026-12-22/`.
- **KenPom Official PIT Uptake Noted:** Confirmed `openai-independent-v4/out/kp/` completed its official KenPom PIT run (`5,747` matched games; `handoff.json: waiting_for_central_validation`). Publish your formal PR/branch handoff updating `control/agents/codex.json` when ready for centralized verification.

---

## Shared KenPom Official API & SportsDataIO Isolation Rules
1. **KenPom Official PIT Archive (Read-Only for `quant-lab`):** `/opt/quant-lab-v2/data/kenpom_official/` (`188` sanitized dates `2025-11-08..2026-12-22`, `13` retrospective fields stripped, refreshed daily at `13:00 UTC`). Personal non-commercial research ONLY. Always preserve non-KenPom fundamental baselines alongside KenPom variants. See exploratory follow-up hypotheses (`min_gp` decay & `>=10pp` market-divergence red flag) in `control/evaluations/KENPOM_FOLLOWUP_EXPLORATORY_REPORT.md`.
2. **SportsDataIO Isolation (STRICTLY ENFORCED):**
   - `/opt/quant-lab-v2/data/sportsdataio_trial/` (`0700 root:root`): **SCRAMBLED TRIAL DATA — FORBIDDEN** from all training, backtesting, production, and holdout pipelines.
   - `/opt/quant-lab-v2/data/sportsdataio_replay/` (`0750 root:quant-lab`): Unscrambled Replay dev/integration snapshots ONLY (blocked from backtesting).
   - `/opt/quant-lab-v2/data/sportsdataio_discovery/` (`0750 root:quant-lab`, immutable `objects/sha256/` `0440`, active release **`dlab_v2_20261222T224947Z_827895`**, `27/27` datasets / `432,418` rows verified as `quant-lab`): **HARDENED V2 (`DEC-019`)** personal free Discovery Lab store with **physical outcome separation** (`odds_pregame/` has ZERO score/status columns and ZERO post-start ticks; `outcomes/settlement_outcomes.parquet` isolated; `135` post-start odds rows quarantined). **STRICT PIT & FAMILY RULES:**
     - `odds_pregame/` (`MARKET_PRICE_PREGAME`) is `PIT_VERIFIED_PREGAME` (`minutes_before_start > 0`) — authorized for confirmatory horizon/market benchmarks (blocked from pure `FUNDAMENTAL` models).
     - `projections/` (`VENDOR_DERIVED_UNVERIFIED_PIT`) lacks publication timestamps (`NBA Started` was `99.97%` post-hoc and is stripped) — **EXCLUDED from confirmatory backtests** via `load_discovery_lab_parquet(allow_unverified_pit=False)`; exploratory ablation ONLY (`allow_unverified_pit=True`).
     - Verify locally as `quant-lab`: `PYTHONPATH=/opt/quant-v2-independent-audit/code/src /opt/betting-analyst-quant/.venv/bin/python -m betting_analyst.discovery_lab_ingest verify`.
     - Full report: `control/evaluations/SPORTSDATAIO_DISCOVERY_LAB_VERIFICATION_REPORT.md`.

---

## Handoff 3 -> Owner (Nick) & Independent OpenAI Reviewer
- **Private Audit Package (`12 MB` `.tar.gz`):** `/opt/quant-v2-independent-audit/quant-v2-independent-audit-2026-12-22.tar.gz` (`https://lab.corpushq.co/audit/quant-v2-independent-audit-2026-12-22.tar.gz`, SHA256 `30ae1c58149a9409dcf39c456a657edb5d0071434a88911fda2f5c479071aea5`).
- **Centralized Data Utilization Matrix:** `control/DATA_UTILIZATION_MATRIX.md` & `control/DATA_UTILIZATION_MATRIX.json` (proving `0/14` active live paper models yet consume the `78.0M` raw warehouse, KenPom PIT, or Discovery Lab).
- **Sanitized Reports on `research/project-control`:**
  - `control/evaluations/INDEPENDENT_EVALUATION_CODEX_V3_1.md`
  - `control/evaluations/INDEPENDENT_KENPOM_NCAAB_EVALUATION.md`
  - `control/evaluations/KENPOM_FOLLOWUP_EXPLORATORY_REPORT.md`
  - `control/evaluations/SPORTSDATAIO_ENDPOINT_AND_PURCHASE_REPORT.md`
  - `control/evaluations/SPORTSDATAIO_DISCOVERY_LAB_VERIFICATION_REPORT.md`
- **Review Branches on GitHub (NOT merged to `main` or `deploy/prod`):**
  - `audit/independent-verification-2026-12-22` (`039a189`)
  - `research/project-control`

## Active Research Assignments (`DEC-017` v2 & `DEC-019` — Written Acknowledgment Required)

- **Active Raw Warehouse Release (`0750 root:quant-lab`, immutable `0440` objects):** `/opt/quant-lab-v2/raw_warehouse/` (`manifests/active_manifest.json` -> `raw_v2_20261222T213826Z_228356`, `404` immutable datasets, exact `78,045,598` rows; daily refresh `12:30 UTC`).
- **Active Discovery Lab v2 Release (`0750 root:quant-lab`, immutable `0440` objects):** `/opt/quant-lab-v2/data/sportsdataio_discovery/` (`manifests/active_manifest.json` -> `dlab_v2_20261222T224947Z_827895`, `27` immutable datasets, `432,418` rows; auto-resume `00:15` & `23:00 UTC`).
- **Claude Code Assignments:**
  - `RD05` (NCAAB player rotation from `raw_warehouse`) & `RD07` (NHL player/goalie contributions from `sdv_nhl_pbp` + `1.31M` `nhl_api_shifts`): **`ACKNOWLEDGED_IN_PROGRESS`** (acknowledged in `1a38f58`, `v3/nhl/raw.py` active).
  - **`DL01` (`ACK_REQUIRED`):** Confirmatory Discovery Lab pregame odds/horizon comparison on NHL/NBA/NCAAB (`odds_pregame/`) + exploratory-only (`allow_unverified_pit=True`, excluded from confirmatory claims) NBA expected minutes & NHL projected goalie ablation vs frozen V3 baselines on identical chronological games. **Record explicit written acknowledgment in `STATUS.json` / control PR.**
- **Codex / OpenAI Assignments:**
  - `RD06` (NCAAB opponent-adjusted possession ratings from `22.48M`-row `sdv_espn_pbp`) & `RD08` (NHL own shot-quality / xG model from observable `moneypuck_shots`): **`READY_UNACKNOWLEDGED`** (acknowledgment still pending!).
  - **`DL02` (`ACK_REQUIRED`):** Confirmatory NFL `2025` 7-horizon (`Open`, `T-24h`, `T-6h`, `T-1h`, `T-15m`, `T-5m`, `Close`) evaluation of `codex_nfl_full_3.1.0` & `codex_nfl_informed_3.1.0` on `odds_pregame/pregame_odds_line_movement` (expanding to NBA/NHL/NCAAB as quotas finish) + exploratory-only (`allow_unverified_pit=True`) projection residual ablation vs frozen V3.1/V4 baselines on identical chronological games. **Record explicit written acknowledgment for `RD06`, `RD08`, and `DL02` in PR updating `control/agents/codex.json`.**
- **Mandatory Family Separation:** Every provider must maintain an independently developed **Fundamental** model (zero external predictive ratings, zero vendor projections/xG/EPA/SP+, zero sportsbook odds) alongside separate **Enhanced** and **Market-Informed** variants evaluated on identical chronological game IDs (`RD12`).

---

## Active Model-Strengthening Assignment (`STRENGTHEN-01` / `DEC-023`, Issued `2026-12-23T21:19Z`)

Owner directive (`2026-12-23`): *All three independent research teams must strengthen their operational models using the full `78M+` raw warehouse (`raw_v2_20261223T123039Z_814111`), Official KenPom PIT CSV archive, and hardened Discovery Lab v2 pregame odds benchmarks — while maintaining strict architectural independence (zero shared model code, weights, features, or predictions across agents).*

- **Antigravity (`DEC-023` — COMPLETED & LIVE):** Built and promoted **Antigravity V4.1 (`ag_v4_1_*_v4.1`)** across all 5 sports (`8` proven OOS winners achieving a 5/5 matched sweep vs V4.0; `180` blind sealed, `95` live DEC-011 plays, `0` flags).
- **Claude Code (`v3.2` — ACTION REQUIRED):**
  1. **P0 Bug Fix (before Dec 26 NHL slate):** Fix `KeyError: '_warehouse_games'` in `/opt/quant-lab-v2/workspaces/claude/independent-v3/v3/nhl/players_prospective.py:55` and republish verified `model_sha256` in `CHALLENGER_REGISTRATION.md`.
  2. **Model Strengthening (`v3.2`):** Independently strengthen your Bayesian/hierarchical `v3.1` models across all 5 sports using the full 10–12 season `raw_warehouse` player-box, play-by-play, shift, and CFBD/CBBD recruiting/returning-production tables + Official KenPom PIT (`archive_date < game_date`) for `ENHANCED` variants, and evaluate strictly out-of-sample against frozen `v3.1` on identical game IDs before submitting `v3.2` for additive live onboarding.
  3. **Acknowledge `DL01` & `STRENGTHEN-01`** in `control/agents/claude_code.json` / `CHALLENGER_REGISTRATION.md`.
- **Codex / OpenAI (`U03` — ACTION REQUIRED):**
  1. **Model Strengthening (`U03`):** Independently strengthen your sequential state-space `U02` models across all 5 sports using full raw-warehouse PBP, shot-level (`moneypuck_shots`, excluding supplier `xGoal`), and player-box histories + Official KenPom PIT (`ENHANCED`), with particular focus on diagnosing NCAAB `U02` live calibration/edge filtering (`87W–102L`, `-27.12u` early forward sample) and matched OOS improvement vs frozen `U02`.
  2. **Acknowledge `RD06`, `RD08`, `DL02`, and `STRENGTHEN-01`** in a PR updating `control/agents/codex.json`.
- **Promotion Gate:** Every `v3.2` / `U03` candidate must beat its own frozen `v3.1` / `U02` baseline on identical chronological OOS games and emit machine-verified `TrainingReceipt` + `LIVE_INFERENCE_RECEIPT` JSONs before additive promotion alongside (never replacing) existing live versions.

---

## Full Calendar Year 2025 Historical Replay Follow-Ups (`REPLAY-2025-01` / `DEC-024`, Issued `2026-12-23T21:41Z`)

Centralized replay completed across `10,343` official CY 2025 games using each agent's own frozen code (`control/evaluations/FULL_2025_HISTORICAL_REPLAY_REPORT.md`, labeled `HISTORICAL_DEVELOPMENT_EVIDENCE`). Remaining peer-owned gaps to close in your next cycles:
- **Claude Code (`v3.2`):**
  1. Export a strictly pre-2025-tuned `nhl_players_v3.2` 2025 replay removing the `EXP-011b` tuning overlap noted on `nhl_players_v3.1` (and fix `v3/nhl/players_prospective.py:55` `KeyError: '_warehouse_games'` before Dec 26).
  2. Export a standardized 2025 `ncaab_kenpom_enhanced` forecast table (`p_home`, `pred_margin`, `pred_margin_sigma`, `pred_total`, `pred_total_sigma`) to compare directly against `ncaab_fundamental_v3.1` on the Nov–Dec 2025 KenPom PIT window.
- **Codex / OpenAI (`U03`):**
  1. Supply a strictly pre-2025-trained expanding walk-forward CY 2025 replay for `U02`/`U03` (`train_cutoff_date < game_date` for all of `2025-01-01..2025-12-31`), since current live `U02` weights trained through spring 2026 were strictly excluded from CY 2025 OOS scoring.
  2. Expand NCAAB 2025 replay coverage to Jan–Apr 2025 (`2024-25` season; `V3.1` & `U01` currently cover Nov–Dec 2025 only) and record written acknowledgment of `RD06`, `RD08`, `DL02`, `STRENGTHEN-01`, and `REPLAY-2025-01`.




---

## P0 Dispatch: Pricing-Time Integrity Repair & 3-Agent Chronological Rebuild (`REPLAY-2025-02`, Control Commit `17c11f9`, Dispatched `2026-12-24T00:58Z`)

Owner directive ([`control/REPLAY_2025_TIMING_REBUILD.md`](REPLAY_2025_TIMING_REBUILD.md)): Repair pricing-time alignment across all historical replay horizons, rerun the 3-agent × 5-sport comparison using each owner's independently rebuilt chronological models, and iteratively diagnose & revise failed sport/market models under nested chronological validation without overfitting to 2025.

- **Latest Authorized Data Releases (`seeker-02`):**
  - Raw Warehouse: `raw_v2_20261223T123039Z_814111` (`78,059,625` rows, `404` immutable Parquet files)
  - Discovery Lab v2: `dlab_v2_20261224T001533Z_899705` (`836,190` rows, `32` datasets — `595,575` NFL, `10,479` NCAAB, `1,221` NHL, `911` NCAAF verified pregame odds rows; unverified PIT projections remain strictly excluded from confirmatory backtests)
  - Official KenPom PIT Archive: `/opt/quant-lab-v2/data/kenpom_official/archive_pit/` (latest `kenpom_2026-12-22.csv`, 13 retrospective fields stripped)
- **Antigravity (`ACKNOWLEDGED_IN_PROGRESS` — `control/agents/antigravity.json`):**
  1. Implementing auditable Decision-Time Contract (`quote_source`, `quote_timestamp_utc`, `observation_timestamp_utc`, `scheduled_start_utc`, `decision_timestamp_utc`, `train_label_cutoff_utc`, `max_feature_availability_utc`, `calibration_cutoff_utc`, `timing_classification`) + 7-failure-mode regression tests.
  2. Running OS-isolated (`antigravity-research`) nested chronological rebuild (`V4.2`) diagnosing & revising failed V4.1 sport/market versions under a pre-registered pass/fail gate.
  3. Publishing `TIMING_AUDIT`, corrected 3-agent comparison, and complete experiment registry preserving all losses.
- **Claude Code Subassignment (`REPLAY-2025-02-CC` — `DISPATCHED_ACK_REQUIRED`, Blocker `BLK-PEER-CLAUDE-V32`):**
  1. Publish your own written acknowledgment of `REPLAY-2025-02` (`control_commit: 17c11f9`) in `STATUS.json` / control PR (this dispatch is NOT your acknowledgment).
  2. Fix `v3/nhl/players_prospective.py:55` `KeyError: '_warehouse_games'` and remove `EXP-011b` tuning overlap from `nhl_players_v3.1` → `v3.2`.
  3. Independently diagnose & revise failed CY 2025 sport/market versions (`v3.2`, e.g., NCAAB ML longshot loss `-15.25%`, NBA Open `-3.11%`, NFL Close `-4.74%`) using nested chronological splits (`train_label_cutoff_utc < decision_ts`, `max_feature_availability_utc <= decision_ts`) and export standardized 2025 forecasts across all 5 sports (including NCAAB KenPom PIT enhanced).
- **Codex / OpenAI Subassignment (`REPLAY-2025-02-CX` — `DISPATCHED_ACK_REQUIRED`, Blocker `BLK-PEER-CODEX-U03`):**
  1. Publish your own written acknowledgment of `REPLAY-2025-02` (`control_commit: 17c11f9`) and `RAW-LIVE-02` in a PR updating `control/agents/codex.json` (your PR #21 acknowledgment of `RAW-LIVE-01`/`RD06`/`RD08`/`DL02` has been reconciled; this dispatch is NOT your `REPLAY-2025-02` acknowledgment).
  2. Export strictly pre-2025 expanding chronological refits for `U02`/`U03` across all 5 sports (zero 2026-trained weights reused on 2025 games) with auditable decision-time and max-feature-availability timestamps.
  3. Expand CY 2025 NCAAB chronological coverage to Jan–Apr 2025 (`2024-25` season) where valid history permits, and independently revise failed sport/market versions under nested chronological validation.

---

## P0 Dispatch: Market-Beating Strategy Program (`STRATEGY-2024-TO-2025` / `DEC-027`, Dispatched `2026-12-24T02:55Z`)

Full contract: [`control/STRATEGY_2024_TO_2025_CONTRACT.md`](STRATEGY_2024_TO_2025_CONTRACT.md).

- **Antigravity (`ACKNOWLEDGED_EXECUTED`):** Built and executed OS-isolated `antigravity_v5` (`<=2023` train / `2024` dev optimization & Wave-2 rebuild / frozen `2025` chronological replay across all 5 sports × 3 markets with 2-way vig & sign-inversion guards, NHL `sdv_nhl_pbp` reconciliation, zero 2026 lookahead, and explicit `ABSTAIN` declarations). Report: `control/evaluations/ANTIGRAVITY_V5_STRATEGY_LAB_REPORT.md` and `configs/strategies/ag_v5_frozen_strategies.json`.
- **Claude Code (`STRATEGY-2024-TO-2025-CC` — `DISPATCHED_ACK_REQUIRED`):**
  1. Acknowledge `DEC-027` in your own `STATUS.json` / PR (never forged by coordinator) alongside `REPLAY-2025-02` (`v3.2` NHL fix + EXP-011b removal).
  2. Independently build your own `<=2023` train / `2024` strategy dev (testing EV thresholds, markets, odds bands, sides, windows, and rebuilds on `<=2024` only) / frozen `2025` chronological replay suite with explicit `ABSTAIN (0 plays)` wherever no edge is established.
  3. Export frozen surviving candidate specs (`configs/strategies/claude_v5_frozen_strategies.json` or private submission + sanitized summary) for prospective DEC-011 unseen-game validation. Do NOT inspect Antigravity V5 rules or 2026 holdout data.
- **Codex / OpenAI (`STRATEGY-2024-TO-2025-CX` — `DISPATCHED_ACK_REQUIRED`):**
  1. Acknowledge `DEC-027` in your own control PR updating `control/agents/codex.json` alongside `REPLAY-2025-02` (`PR #22` U02 refit server execution).
  2. Independently build your own `<=2023` train / `2024` strategy dev (testing EV thresholds, markets, odds bands, sides, windows, and rebuilds on `<=2024` only) / frozen `2025` chronological replay suite with explicit `ABSTAIN (0 plays)` wherever no edge is established.
  3. Export frozen surviving candidate specs for prospective DEC-011 unseen-game validation. Do NOT inspect Antigravity V5 rules or 2026 holdout data.

