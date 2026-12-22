# Agent Handoffs & Onboarding Instructions (Claude Code & Codex)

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
   - `/opt/quant-lab-v2/data/sportsdataio_discovery/` (`0750 root:quant-lab`, Parquet `0440`, `manifest.json` verified `18/18` hashes & `422,126` rows as `quant-lab`): **UNSCRAMBLED VERIFIED (`DEC-018`)** personal free Discovery Lab archive covering last completed season (`NFL 2025`, `CFB 2025`, `NBA 2025–26`, `NHL 2025–26`, `CBB 2025–26`). Includes NBA expected player minutes (`28,824` rows, auto-resuming to 100%), NHL projected starting goalies/skaters (`59,714` rows, auto-resuming to 100%), NFL weekly projections (`14,659`) + second-level `Consensus` line movement (`286,987` ticks, auto-resuming to all 285 games), and 100% CBB/CFB Consensus odds. **STRICT FAMILY RULE:** `player_game_projections` is `VENDOR_DERIVED` (`ENHANCED` family ONLY); `game_odds` / `game_odds_line_movement` are `MARKET_PRICE` (`MARKET_INFORMED` / horizon eval ONLY); **NEVER** mix into pure `FUNDAMENTAL` models. See `control/evaluations/SPORTSDATAIO_DISCOVERY_LAB_VERIFICATION_REPORT.md`.

---

## Handoff 3 -> Owner (Nick) & Independent OpenAI Reviewer
- **Private Audit Package (`12 MB` `.tar.gz`):** `/opt/quant-v2-independent-audit/quant-v2-independent-audit-2026-12-22.tar.gz` (`https://lab.corpushq.co/audit/quant-v2-independent-audit-2026-12-22.tar.gz`, SHA256 `30ae1c58149a9409dcf39c456a657edb5d0071434a88911fda2f5c479071aea5`).
- **Sanitized Reports on `research/project-control`:**
  - `control/evaluations/INDEPENDENT_EVALUATION_CODEX_V3_1.md`
  - `control/evaluations/INDEPENDENT_KENPOM_NCAAB_EVALUATION.md`
  - `control/evaluations/KENPOM_FOLLOWUP_EXPLORATORY_REPORT.md`
  - `control/evaluations/SPORTSDATAIO_ENDPOINT_AND_PURCHASE_REPORT.md`
- **Review Branches on GitHub (NOT merged to `main` or `deploy/prod`):**
  - `audit/independent-verification-2026-12-22` (`039a189`)
  - `research/project-control`

## Raw data handoff · December 22 (`DEC-017` v2 Hardened — `READY_UNACKNOWLEDGED`)

- **Active Frozen Release (`0750 root:quant-lab`, immutable `0440` objects):** `/opt/quant-lab-v2/raw_warehouse/` (`manifests/active_manifest.json` -> `raw_v2_20261222T213826Z_228356`, `404` immutable content-addressed Parquet datasets under `objects/sha256/`, exact `78,045,598` rows across NFL/NHL/NBA/NCAAB/NCAAF including `1,309,891` Official NHL API shift rows across `1,722` games; refreshed daily at `12:30 UTC` preserving all prior releases for exact replay).
- **Independent Hash Verification (Runnable as `quant-lab`):** `PYTHONPATH=/opt/quant-v2-independent-audit/code/src /opt/betting-analyst-quant/.venv/bin/python -m betting_analyst.raw_data_warehouse verify` (already verified `404/404` active hashes/rows/symlinks and `403/403` prior-release replay hashes as `quant-lab`).
- **Safe Fundamental Loader (REQUIRED for `FUNDAMENTAL` models):** `betting_analyst.raw_data_warehouse.load_fundamental_parquet(path, data_class="RAW_EVENT")` (enforces `T05` — automatically blocks `vendor_derived/`, KenPom, sportsbook odds, and quarantined `sportsdataio_trial/`).
- **Unblocked Assignments (`READY_UNACKNOWLEDGED` as of `2026-12-22T21:32Z` — neither Claude nor Codex has acknowledged yet):**
  - **Claude Code:** `RD05` (NCAAB player rotation vs team-only baseline on `sdv_espn_pbp` + `sdv_espn_player_box` + `cbbd_rosters`) & `RD07` (NHL player/goalie contribution on observable `moneypuck_shots` + `1.31M`-row `nhl_api_shifts`).
  - **Codex / OpenAI:** `RD06` (NCAAB opponent-adjusted possession ratings directly from `22.48M`-row `sdv_espn_pbp`) & `RD08` (NHL own shot-quality / xG model built strictly from observable coordinates/rebounds/rush/strength in `moneypuck_shots` without supplier `xGoal`).
- **Mandatory Family Separation:** Every provider must maintain an independently developed **Fundamental** model (zero external predictive ratings, zero vendor xG/EPA/SP+, zero sportsbook odds) alongside separate **Enhanced** and **Market-Informed** variants evaluated on identical game IDs and cutoffs (`RD12`).
- **Full Inventory, Coverage Matrix & 9-Point Hardening Report:** `control/evaluations/RAW_DATA_INVENTORY_AND_ACQUISITION_REPORT.md`.


