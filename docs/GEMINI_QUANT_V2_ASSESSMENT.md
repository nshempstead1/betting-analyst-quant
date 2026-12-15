# Quant Lab V2 — Gemini Initial Assessment, Audit & Implementation Plan

**Date:** 2026-12-15 (UTC)  
**Author / Role:** Gemini Research Team & Infrastructure Coordinator  
**Branch:** `research/gemini-quant-v2-assessment` (documentation-only draft PR; zero production, model, service, or trading changes)  
**Base Commit Inspected:** `main` @ `f2649f68d49215f44731d6a7d53381666c3b2dee`  
**Related Draft PRs Inspected (NOT merged):**
- PR #2 (`docs/quant-v2-development-plan` @ `d1491510548d2ace1eea08d24b6cc59134a4675b`)
- PR #3 (`research/quant-lab-v2-foundation` @ `e9c5c64ef66667dff6c9204771543f29a3c8b624`)
- Historical reference: PR #1 (`claude/optimistic-heisenberg-rvk13j`, CLOSED)

> **Non-Negotiable Safety & Scope Statement:** This assessment is strictly read-only. No existing models were overwritten, no pending PRs were merged, no services or schedules were modified, no trading credentials or environment files were read or logged, and no live trading behavior was changed.

---

## 1. Verified Findings — Repositories & Recent Changes

### 1.1 Primary Repository (`nshempstead1/betting-analyst-quant`, public)
- **`main` HEAD (`f2649f6`):** Recently shipped OOS-verified v4/v6 model promotions (`8379a85`), Market Maker v1–v3 (`42bbb34`, `72520fa`, `dba2b69`), Smart Execution Advisor + date-aware 70% EOY API taker rebate (`f2bcbe9`), and direct real-time Pinnacle Arcadia guest API + WebSocket L2 overlay (`f2649f6`).
- **Verified Serving Default Drift (Audit Item A11):**
  - `AGENTS.md` still lists `ncaab_v5.json`, `nba_v1.json`, `nhl_v1.json`, `nfl_v1.json`, `nfl_props_v1.json`.
  - Actual live serving defaults in code are:
    - `src/betting_analyst/pm_us_paper.py` (`DEFAULT_SPORT_CONFIGS`, lines 97–102): **`nfl_v4.json`**, **`nba_v4.json`**, **`nhl_v4.json`**, **`ncaab_v6.json`**.
    - `src/betting_analyst/pm_us_props.py` (`DEFAULT_PROPS_CONFIG`, line 51): **`nfl_props_v3.json`**.
  - Total versioned model configs currently in `configs/models/`: 21 files (`nfl_v1–v4`, `nba_v1–v4`, `nhl_v1–v4`, `ncaab_v1–v6`, `nfl_props_v1–v3`).
- **Committed Backtest Coverage (`data/models/backtest_report.json`):** Contains `NFL`, `NBA`, and `NHL` sections only; `market_benchmark` is present **only for `NFL`** (absent for `NBA`, `NHL`, and `NCAAB` is absent from `backtest_report.json`).
- **PR #1 (CLOSED, `claude/optimistic-heisenberg-rvk13j`):** Authored by Claude Code; proposed challenger `nfl_v4.json` / `nfl_props_v4.json` + `props_lab.py` + `VS CLOSING MARKET` paired bootstrap in `model_lab.py`. Notably reported that neither `nfl_v3` nor `nfl_v4` beat the NFL closing market (`LL 0.6181 / 0.6161` vs closing `0.6062` across 1,045 OOS games), reinforcing why market benchmarks and common-cohort evaluation are mandatory.
- **PR #2 (DRAFT, `docs/quant-v2-development-plan`, `d149151`):** Adds `docs/QUANT_V2_DEVELOPMENT_PLAN.md` (187 lines) containing the Dec 15 read-only audit (`A1–A11`), data contracts, 7 proposed PR packages, evaluation gates, risk register, and governance rules.
- **PR #3 (DRAFT, `research/quant-lab-v2-foundation`, `e9c5c64`):** Adds `docs/QUANT_LAB_V2.md`, `research/quant_lab/__init__.py`, `research/quant_lab/contracts.py` (12 `(provider, sport)` families, immutable `Experiment` and `Forecast` dataclasses, and `evaluate_binary`), and `tests/test_quant_lab_foundation.py`. Zero imports of production or trading code.

### 1.2 Claude Repository (`nshempstead1/betting-analyst-quant-claude`)
- **Verified Status: INACCESSIBLE (Unresolved Blocker #1).**
- Attempting `gh repo view nshempstead1/betting-analyst-quant-claude` from the scoped Antigravity GitHub integration returned: `GraphQL: Resource not accessible by integration (repository)`.
- `gh repo list nshempstead1` confirms only public repos (`betting-analyst-quant`, `USCIS-Translator`, `uscis-translation-guide`) are visible to the current GitHub App token.
- Confirmed via SSH that `/opt/` on `seeker-02` contains only `/opt/betting-analyst-quant` (no local clone of `betting-analyst-quant-claude` exists on the server).
- Per strict access-control boundaries, server-side GitHub tokens were **not** used to bypass the Antigravity GitHub App scope.

---

## 2. Test Results — Quant Lab V2 Foundation Branch (`PR #3`)

Executed directly on `origin/research/quant-lab-v2-foundation` (`e9c5c64ef66667dff6c9204771543f29a3c8b624`) inside a clean, isolated detached `git worktree` (`/tmp/qlv2-test-wt`, deleted immediately after execution).

| Command | Result | Details |
|---|---|---|
| `PYTHONPATH=. python3 -m unittest -v tests/test_quant_lab_foundation.py` | **PASS (5/5 in 0.001s)** | `test_matrix`, `test_manifest`, `test_score`, `test_invalid_forecasts`, `test_cohort_integrity` all passed. |
| `PYTHONPATH=.:src python3 -W ignore -m unittest discover -s tests -v` | **PASS (49/49 in 14.953s)** | All 44 inherited repo tests + 5 new Quant Lab foundation tests passed with zero regressions. |

### Code Review Findings on `research/quant_lab/contracts.py` (PR #3)
- **Strengths:** Clean stdlib-only design; strictly requires timezone-aware `datetime`; rejects lookahead (`available_at > cutoff`), non-finite/out-of-range probabilities, duplicate/empty/mismatched cohort keys, and non-`int` labels (using `type(v) is not int`, which properly rejects Python `bool`s).
- **Packaging & Contract Gaps to Address in Follow-up PRs:**
  1. **Packaging path:** `pyproject.toml` currently discovers packages under `src/` only; `research/quant_lab` is not installed by `pip install -e .` and requires repo-root on `PYTHONPATH`.
  2. **Binary-only scoring:** Does not yet model `push`/`void` settlement outcomes, multi-market types (`ML`, `SPREAD`, `TOTAL`, `PROP`), calibration/ECE bins, paired event-clustered bootstrap CIs, or contemporaneous market-benchmark fields (exact line, two-way odds, timestamp).
  3. **No persistence schema yet:** `Experiment` and `Forecast` have no canonical JSONL/Parquet serializer or deterministic content hashing helper.

---

## 3. Verified Findings — Live Server Infrastructure (`seeker-02`)

Inspected read-only via SSH (`root@5.78.210.190`) on `2026-12-15T20:23–20:24Z`.

### 3.1 Compute, Memory & Storage
| Resource | Verified Capacity / Usage | Operational Implication for Quant Lab V2 |
|---|---|---|
| **Host / OS** | `seeker-02`, Ubuntu 24.04.4 LTS, kernel `6.8.0-151-generic`, uptime 5d 16h | Stable Linux systemd host (Tailscale `1.106.5` + Nginx + UFW active). |
| **CPU** | **4 vCPU** (AMD EPYC-Rome @ 2.0 GHz, 1 thread/core), load avg `0.06` | Sufficient for sequential or 2-worker backtests; **must cap parallel XGBoost/MC threads** (`OMP_NUM_THREADS=2`, `CPUQuota=150%`) to avoid starving co-hosted APIs. |
| **RAM** | **7.6 GiB total** — `3.8 GiB` used, **`3.8 GiB` available** (`4.0 GiB` swap, `4.5 MiB` used) | **Primary resource constraint.** OpenClaw gateway alone consumes **2.71 GB RSS (34.0%)**. Cannot run heavy JVM/container stacks (MLflow server, Spark, Redis, Docker). Must use **zero-daemon storage (Parquet + DuckDB/SQLite)** and hard systemd `MemoryMax` limits per research worker. |
| **Disk** | **150 GB** SSD (`/dev/sda1`) — `17 GB` used (**`127 GB` free**, 12%) | Plenty of room for immutable Parquet historical snapshots, L2 WebSocket tapes, and experiment artifacts (current quant `data/` is only **`44 MB`** total). |

### 3.2 Co-Hosted Services & Quant Processes
- **Active Quant Services (lean — ~382 MB RSS combined):**
  - `polymarket-quant-dashboard.service`: `214 MB` RSS, loopback `127.0.0.1:8787` (proxied by Nginx at `https://edge.corpushq.co` with HTTP Basic Auth + Let's Encrypt TLS), runs read-only Polymarket US WebSocket L2 & Trade Tape recorder (`55` books into `data/mm/ws_books_latest.json`).
  - `polymarket-quant-daemon.service`: `168 MB` RSS, strictly read-only zero-key 300s loop (`snapshot`, `book_edge`, `clv_capture`, `mm_scan`, `morning_grade`).
- **CRITICAL OPERATIONAL FINDING — `polymarket-quant-autodeploy.timer`:**
  - Runs every **60 seconds** (`/usr/local/bin/polymarket-quant-autodeploy.sh`): checks `origin/main`, executes `git pull --ff-only origin main`, and immediately runs `systemctl restart polymarket-quant-dashboard polymarket-quant-daemon`.
  - **Risk:** Merging any experimental Quant Lab V2 code into `main` automatically deploys to live production within 60 seconds and restarts the live WebSocket recorder!
  - **Required Safeguard:** Keep Quant Lab V2 work on isolated branches/worktrees, or pin autodeploy to a dedicated release branch/tag (`deploy/prod`) before high-frequency multi-provider merges to `main`.
- **Co-Hosted Non-Quant Workloads (MUST NOT be disrupted):**
  - `openclaw` gateway (`2.71 GB` RSS + worker processes + 11 `/root/.openclaw/workspace-*` repos)
  - `hq-api.service` (`160 MB` RSS), `corpus-matters-demo.service` (`82 MB` RSS), `pm2-root.service` (`85 MB` RSS)
  - `postgresql@16-main.service` (`~54 MB` RSS), hosting 4 Corpus databases (`hq_app`, `hq_r1_test`, `corpus_matters_demo`, `corpus_matters_test` — ~40 MB total)
  - `nginx`, `tailscaled`, `fail2ban`, `cron` (`hq-backup`, `hq-cf-ufw`, `hq-needrestart`, `certbot`), timers (`hq-agents-run.timer`, `hq-retention.timer`).

### 3.3 Databases, Runtimes & Quant Data Footprint
- **Installed:** `Python 3.12.3`, `Node v24.22.3` / `npm 11.19.1`, `PostgreSQL 16.16` (`postgresql@16-main.service`), `sqlite3 3.45.1`, `git 2.43.0`, `gh 2.45.0`.
- **Installed in `/opt/betting-analyst-quant/.venv`:** `polars 2.2.0`, `pandas`, `numpy`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `xgboost 3.4.1`, `polymarket-us 2.4.1`.
- **NOT installed:** `docker`, `podman`, `duckdb`, `pyarrow`, `mlflow`, `redis-server`, `mongod`.
- **Current Quant Data Footprint (`44 MB` total):** `data/cache` (`43 MB`: `ncaab_games.csv` 18.9 MB, `nba_games.csv` 6.5 MB, `nhl_games.csv` 6.2 MB, `nfl_games.csv` 3.1 MB, `nfl_player_weeks.csv` 3.0 MB, plus `pinnacle_direct_*.json`, injuries, weather, goalies), `data/snapshots` (`612 KB`), `data/mm` (`440 KB`), `data/paper_trades` (`380 KB`), `data/reports` (`380 KB`).

---

## 4. Verified Findings — AI Provider Integrations & Auth Capabilities (Zero Secrets Exposed)

Checked binary presence, package lists, and path existence only (zero credential files read, printed, or inspected):

| Provider / Tool | CLI / SDK on `seeker-02` | Auth / Config Path Presence | Status for Quant Lab V2 |
|---|---|---|---|
| **Claude (Anthropic)** | `@anthropic-ai/claude-code@2.1.323` (`/usr/bin/claude`) installed globally; no `anthropic` Python SDK in quant `.venv`. | `/root/.claude` directory present. | CLI present as `root`, **not** yet isolated under an unprivileged `quant-lab` user or scoped budget wrapper. |
| **OpenAI / Codex** | **Not installed** (`codex`, `openai` CLIs absent; no `openai` Python SDK). | `/root/.codex`, `/root/.openai` absent. | Contributes via GitHub PRs today; server-side worker requires separate install & scoped key outside repo. |
| **Gemini (Google)** | **Not installed** (`gemini` CLI, `gcloud`, `google-genai` SDK absent). | `/root/.gemini`, `/root/.config/gcloud` absent. | Contributes via Antigravity / GitHub PRs today; server-side worker requires separate install & scoped key outside repo. |
| **OpenClaw** | `openclaw@2026.11.3` (`/usr/bin/openclaw`) running gateway (`2.71 GB` RSS). | Separate Corpus HQ ops stack (`/root/.openclaw/*`). | **Do not couple** Quant Lab V2 to OpenClaw (separate business domain and memory budget). |
| **GitHub (`gh`)** | `gh 2.45.0` installed. | Authenticated on `seeker-02` as `nshempstead1` (`/root/.config/gh/hosts.yml`). | Production server has root `gh` auth; research workers must use dedicated least-privilege repo-scoped tokens (never root credentials). |
| **Quant Env Files** | N/A | `/etc/polymarket-quant-account.env` (`0600 root:root`, dashboard only); `/etc/polymarket-quant-odds.env` (`0600 root:root`, daemon & dashboard). | **Hard security boundary:** Must remain `root`-only (`0600`) and completely unreadable by any Quant Lab V2 research user/workspace. |

---

## 5. Market-Making Simulator Audit Reconciliation (`A1–A11`)

Re-audited every item from PR #2 (`docs/QUANT_V2_DEVELOPMENT_PLAN.md` §2.2) directly against `main` @ `f2649f6` (`src/betting_analyst/pm_us_mm.py`, `pm_us_ws_recorder.py`, `daemon_24x7.py`, `pm_us_paper.py`).

| ID | Sev | Status on `main` (`f2649f6`) | Exact Code Evidence & Remaining Defect |
|---|---|---|---|
| **A1** | **P0** | **UNRESOLVED** | `pm_us_mm.py` L1936–1957: Toxicity (`>=70`) and stale-fair cancel checks still execute **before** `_check_conservative_maker_fill()`, giving free lookahead cancels during adverse jumps with zero cancel-ack latency model. |
| **A2** | **P0** | **PARTIAL — UNRESOLVED in polling path** | `dba2b69` added WS trade-tape queue depletion (`WS_QUEUE_CLEARED`, `ws_queue_verified=True` in `pm_us_ws_recorder.py`). However, `_check_conservative_maker_fill()` (`pm_us_mm.py` L1675–1686) still runs on 20-min REST ticks and grants full fills on `ASK_CROSSED`, `TRADED_THROUGH` (bid disappearance/cancel), and `FRONT_QUEUE_PASSIVE` (20-min heuristic) with no partial fills and no `UNKNOWN` state on WS tape gaps. |
| **A3** | **P0** | **UNRESOLVED** | `pm_us_mm.py` L1989–2000: `live_mid_side >= 0.99` or `<= 0.01` still sets `status = "SETTLED"` and realizes terminal P&L without official exchange settlement, void/refund handling, or distinguishing near-99¢ live comebacks/halted markets. |
| **A4** | **P0** | **UNRESOLVED** | `pm_us_mm.py` L2029–2030: Two-sided quotes still size each leg with equal USD (`contracts = notional_per_leg_usd / q_px`), creating mismatched contract counts (e.g., 200 YES @ 25¢ vs 66.7 NO @ 75¢). Summary pairs `min(yes, no)` contracts without separately reconciling the residual unmatched leg under both terminal outcomes. |
| **A5** | **P0** | **PARTIAL — UNRESOLVED hard gate** | `72520fa` + `f2649f6` wired `feed_age_min` from `pinnacle_fetched_utc` (+10 toxicity at `>=45m`, +24 at `>=90m`, L342–347). Still unresolved: `+24` alone is below the `>=60` block and `>=70` pull thresholds, so a 3-hour-stale anchor on an otherwise quiet book still scores `24` (`SAFE`); `model_by_slug` anchors have `feed_age_min = None` (no hard expiry). |
| **A6** | **P0** | **UNRESOLVED** | `pm_us_mm.py` L306–308: `LIVE_IN_PLAY` (`minutes_to_start <= 0`) adds only `+60` toxicity (blocks new quotes at `>=60`, L2014, but **fails to trigger** existing-order pull at `>=70`, L1937). Also `if not bbo:` (L1918–1924) leaves an `OPEN` quote resting for **36 hours** instead of fail-closed invalidation. |
| **A7** | **P1** | **PARTIAL — UNRESOLVED isolation** | `dba2b69` added the read-only WS L2 recorder inside `dashboard.py` (55/55 books into `ws_books_latest.json`). However, `daemon_24x7.py` L209–210 & L256 still runs `mm_scan` every `1,200s` with `max_book_checks=24` REST fallback, and the WS recorder does not persist an immutable raw event tape (sequence IDs, monotonic timestamps, reconnect gap markers) for deterministic replay. |
| **A8** | **P1** | **PARTIAL — UNRESOLVED headline metric** | `72520fa` + `dba2b69` added fixed-horizon checkpoints (`5s/30s/5m` via WS; `20m/30m/60m/240m/terminal` via MM scan, L1980–1988). However, `markout_cents` (L1974) is still overwritten by `latest_mid_side` on every tick and drives headline `avg_markout_cents` (L1765) and `compute_hostile_stress_test` (L1724). |
| **A9** | **P1** | **PARTIAL — UNRESOLVED schedule/weights** | `f2bcbe9` added date-aware `polymarket_us_net_api_taker_theta` (70% EOY API rebate through 2026-12-31). Maker fees are still hardcoded to `$0.00` without an effective-dated fee schedule / unknown-fee state, and anchor blend weights (`0.55/0.35/0.10`, `sigma_fair` coefficients) remain fixed heuristics. |
| **A10** | **P1** | **UNRESOLVED** | `pm_us_paper.py` L1932–1943: `maker_paper_pnl_usd` still assumes 100% deterministic fill at `maker_bid_price` for every paper bet (counterfactual entry price, not exchange-verified fills) and is reported alongside taker ROI in `daily_health_*.json`. |
| **A11** | **P1** | **UNRESOLVED** | Serving defaults (`nfl_v4`, `nba_v4`, `nhl_v4`, `ncaab_v6`, `nfl_props_v3`) still diverge from `AGENTS.md` (`v1`/`v5`). Historical closing-market benchmarks remain absent for NBA, NHL, and NCAAB in `backtest_report.json`. |

**Summary:** **6 defects remain fully unresolved (`A1, A3, A4, A6, A10, A11`)** and **5 are partially improved in MM v2/v3 but still require offline integrity fixes (`A2, A5, A7, A8, A9`)**.

---

## 6. Proposed Quant Lab V2 Architecture (Preserving Incumbents + 3 Isolated Providers)

### 6.1 Preserving Existing Production Models (Zero-Regression Guarantee)
1. **Incumbent Freeze Manifest (`configs/models/INCUMBENT_FREEZE.json`):** Record exact SHA-256 hashes of the 5 live serving configs (`nfl_v4.json`, `nba_v4.json`, `nhl_v4.json`, `ncaab_v6.json`, `nfl_props_v3.json`), the git commit SHA, and frozen OOS baseline metrics before any challenger work begins.
2. **Hard Namespace Separation:**
   - `src/betting_analyst/` and `configs/models/` remain the **production incumbent** (read-only for provider research PRs).
   - All multi-provider V2 research lives strictly under `research/`:
     ```text
     research/
       quant_lab/                  # Shared infrastructure (contracts, data_loader, evaluator, registry, leaderboard, memory)
       providers/
         gemini/{nfl,ncaab,nba,nhl}/   # Gemini-owned candidate model code & configs
         claude/{nfl,ncaab,nba,nhl}/   # Claude-owned candidate model code & configs
         openai/{nfl,ncaab,nba,nhl}/   # OpenAI-owned candidate model code & configs
       registry/
         experiments.jsonl         # Append-only pre-registered & evaluated experiment ledger
         leaderboard.json          # Reproducibly generated common-cohort rankings
       memory/
         findings.jsonl            # Append-only structured positive + negative research findings
         briefs/{NFL,NCAAB,NBA,NHL}.md # Curated per-sport research state & dead-end log
     ```
3. **Branch & Review Isolation:**
   - Each provider works on isolated branches (`research/gemini/<sport>-<slug>`, `research/claude/...`, `research/openai/...`).
   - CI diff-allowlist verifies a provider PR edits **only** its own `research/providers/<provider>/` subtree + appends to `research/registry/` / `research/memory/`, with **zero** touches to `src/betting_analyst/pm_us_trade.py`, `pm_us_bot.py`, `DEFAULT_SPORT_CONFIGS`, or secrets.
   - Cross-review matrix (per PR #3): **OpenAI reviews Claude**, **Claude reviews Gemini**, **Gemini reviews OpenAI**; an independent human/auditor owns final holdout evaluation and any separate production promotion decision.

### 6.2 Server Layout on `seeker-02` (Designed for 4 vCPU / 3.8 GiB Available RAM / 127 GB Free Disk)
Because `seeker-02` has `3.8 GiB` available RAM and no Docker, we **avoid Docker, MLflow servers, and Redis** and instead use lightweight OS-native isolation:

```text
/opt/quant-lab-v2/                        # Owned by root:quant-lab
├── repo.git/                             # Shared bare git mirror (read-only fetch)
├── workspaces/                           # 3 separate git worktrees (process-isolated, non-root UID `quant-lab`)
│   ├── gemini/                           # Checked out to research/gemini/*
│   ├── claude/                           # Checked out to research/claude/*
│   └── openai/                           # Checked out to research/openai/*
├── data/
│   ├── immutable/                        # Mode 0550 (root write, quant-lab READ-ONLY)
│   │   ├── snapshots/YYYY-MM-DD/         # Frozen as-of Parquet tables (games, odds, injuries, weather, goalies)
│   │   └── tapes/YYYY-MM-DD/             # Immutable WS L2 & trade tape Parquet logs (with seq & receipt_ns)
│   ├── holdout/                          # Mode 0700 (auditor-only UID; NEVER readable by provider workspaces!)
│   └── artifacts/                        # Mode 0770 (run outputs, calibration plots, DuckDB temp files)
└── venv/                                 # Dedicated research venv (polars, duckdb, pyarrow, xgboost, scipy, scikit-learn)
```

- **Resource & Security Enforcement via systemd slice (`quant-lab.slice`):**
  - `User=quant-lab` (zero access to `/etc/polymarket-quant-account.env`, `/etc/polymarket-quant-odds.env`, `/root/.claude`, `/root/.openclaw`, or `/root/.config/gh/hosts.yml`).
  - `MemoryMax=1.5G`, `MemoryHigh=1.2G`, `CPUQuota=150%`, `Nice=10`, `IOSchedulingClass=best-effort` — guarantees research runs can **never** OOM or starve OpenClaw, PostgreSQL, Corpus HQ, or the live Polymarket dashboard.
  - Sequential job queue (1 backtest worker at a time via `flock` or systemd templated oneshot) so peak RAM stays under `1.5 GiB` even during XGBoost/MC sweeps.

### 6.3 Shared Data Infrastructure, Experiment Registry, Leaderboard & Research Memory
1. **Shared Immutable As-Of Data Lake (Parquet + DuckDB + Polars):**
   - **Zero-daemon architecture:** Polars (`2.2.0`, already installed) + `duckdb` (~15 MB wheel, in-process SQL) + `pyarrow` over immutable Parquet files. Zero idle RAM usage; trivially backed up and SHA-256 hashed.
   - **Strict Point-in-Time Schema:** Every row in `games.parquet`, `odds_asof.parquet`, `injuries_asof.parquet`, `weather_asof.parquet`, and `ws_tape.parquet` carries `schema_version`, `source`, `source_ts_utc`, `observed_utc`, `available_at_utc`, `ingest_utc`, `event_id`, `rules_hash`, and `quality_flag` (`OK | MISSING | STALE | AMBIGUOUS | MISMATCHED`).
   - **Live Archive Capture (Zero Extra Odds Credits):** Add a standalone, read-only archiver (separate from the dashboard HTTP process) that appends:
     - Direct Pinnacle Arcadia snapshots (`NFL`, `NBA`, `NHL`, `NCAAB` — main + all alternate spreads/totals, 0 credits) every 5–15 min pregame into immutable daily Parquet (`odds_asof/pinnacle/YYYY-MM-DD.parquet`).
     - Polymarket US WebSocket L2 deltas + trade prints with monotonic `receipt_ns`, sequence numbers, and explicit `RECONNECT_GAP` markers into `tapes/polymarket_us/YYYY-MM-DD.parquet`.
   - **PostgreSQL 16 (Optional Phase 4+):** Only create an isolated `quant_lab_v2` database owned by a separate `quant_lab` Postgres role if cross-query concurrency outgrows SQLite/DuckDB; never touch `hq_app` or `corpus_matters_*` DBs.
2. **Standardized Backtester & Evaluator (`research/quant_lab/evaluator.py`):**
   - Extends PR #3's `contracts.py` to support `ML`, `SPREAD`, `TOTAL`, and `PROP` with explicit `WIN / LOSS / PUSH / VOID` settlement rules.
   - **Chronological Split Protocol:** Expanding/rolling outer OOS folds + nested inner hyperparameter selection + untouched final holdout stored under `/opt/quant-lab-v2/data/holdout/` (mode `0700`, auditor-only).
   - **Mandatory Benchmarks on Common Cohorts:** Every candidate is scored on the **exact same `(event_id, market_type, line, decision_cutoff)` cohort** against:
     1. Frozen **Incumbent** (`nfl_v4`, `nba_v4`, `nhl_v4`, `ncaab_v6`)
     2. **Contemporaneous Market Benchmark** (power-devigged Pinnacle/sharp odds at `<= decision_cutoff`)
     3. **Simple Elo/Baseline**
   - **Metrics Reported:** Paired Log-Loss & Brier difference with **event/date-clustered bootstrap 95% CIs**, ECE & reliability bins, Margin/Total MAE, signed CLV on exact matched lines, coverage/abstention rate, and explicit missingness counts (unknown displayed as `N/A`, never `0`).
   - **Leakage Guard Suite:** Automated future-row perturbation test (`available_at > cutoff` raises hard error), same-day ordering test, and training-serving parity test.
3. **Shared Experiment Registry (`research/registry/experiments.jsonl`) & Leaderboard (`leaderboard.json`):**
   - Append-only manifest per experiment with `experiment_id`, `provider`, `sport`, `version`, `code_sha`, `data_sha`, `config_sha`, `split_id`, `hypothesis`, `status`, `dev_metrics`, `paired_vs_incumbent`, `paired_vs_market`, `reviewer_provider`, `review_decision`, and `holdout_release_id` (populated only once per pre-registered release).
   - **Leaderboard Views:** (a) Single-provider per-sport table (12 families), (b) Multi-provider **Stacked Meta-Ensemble** (trained strictly on paired OOS dev folds, never fit on final holdout, reporting inter-provider disagreement & epistemic uncertainty), (c) Audit-grade execution replay metrics (strictly separated from pure forecast metrics!).
4. **Shared Research Memory (`research/memory/`):**
   - `findings.jsonl` (append-only): every completed experiment—**including negative/null results**—records hypothesis, feature set, exact OOS delta vs incumbent and market, clustered p-value, failure mode, and "do-not-repeat" lessons.
   - `briefs/{NFL,NCAAB,NBA,NHL}.md`: concise per-sport living summaries updated via peer-reviewed PRs so Gemini, Claude, and OpenAI build on verified discoveries rather than re-running failed ideas.

---

## 7. Phased Implementation Plan (Tailored to `seeker-02` & Repo State)

| Phase | Scope & Deliverables | Concrete Acceptance Gate | Rollback |
|---|---|---|---|
| **Phase 0: Pre-Flight & Safety Pinning** *(Unblocks all later phases)* | 1. Grant Antigravity GitHub App access to `nshempstead1/betting-analyst-quant-claude` and audit its diff vs `main`.<br>2. Pin `polymarket-quant-autodeploy.sh` on `seeker-02` to a release branch/tag (`deploy/prod`) so research PRs merged to `main` never auto-restart live services.<br>3. Reconcile `AGENTS.md` with actual serving defaults (`A11`) and commit `INCUMBENT_FREEZE.json` with SHA-256 hashes. | Claude repo audited & inventoried; autodeploy decoupled from `main`; incumbent hashes frozen & verified. | Restore autodeploy script to `main` if needed; docs-only revert. |
| **Phase 1: Foundation Merge & MM Integrity (`PR #2`, `PR #3`, `A1–A10`)** | 1. Review & merge PR #2 and PR #3 (add `research` package discovery in `pyproject.toml`).<br>2. Execute Roadmap PR 1 (offline MM simulator integrity): fix causal fill-before-cancel ordering (`A1`), remove snapshot fantasy fills / add partial fills & `UNKNOWN` (`A2`), official settlement & void fixtures (`A3`), equal-contract paired legs + residual leg reconciliation (`A4`), hard stale-feed & `LIVE_IN_PLAY` pull/invalidation gates (`A5`, `A6`), immutable fixed-horizon headline markouts (`A8`), dated fee schedules (`A9`), and label `maker_paper_pnl_usd` counterfactual (`A10`). | 100% deterministic offline regression fixtures for `A1–A10` pass; zero cash/contract reconciliation errors; legacy ledgers preserved read-only. | Keep legacy ledger untouched; revert offline simulator PR without touching production services. |
| **Phase 2: Shared Immutable As-Of Data Lake & Standalone Tape Archiver** | 1. Provision `/opt/quant-lab-v2/data/immutable` (`0550 root:quant-lab`) + dedicated `quant-lab` venv (`polars`, `duckdb`, `pyarrow`).<br>2. Snapshot existing 4-sport historical CSVs + KenPom + NFL player-weeks into versioned Parquet with SHA-256 manifests.<br>3. Deploy read-only systemd archiver (separate from dashboard HTTP) capturing live direct Pinnacle Arcadia snapshots (`0` credits) + raw Polymarket US WS L2/trade tapes (`A7`) with sequence/gap markers.<br>4. Complete licensed historical odds inventory & cost/rights approval for pre-Dec-2026 NBA/NHL/NCAAB closing lines. | As-of schema & sequence/gap replay tests pass offline; zero impact on live dashboard RAM/CPU; disk growth capped with retention policy. | Stop archiver unit; retain captured Parquet archives. |
| **Phase 3: Standardized Backtester, Registry, Leaderboard & Research Memory** | 1. Extend `research/quant_lab/` with `evaluator.py` (ML/Spread/Total/Prop + push/void + event-clustered paired bootstrap + market benchmark), `registry.py`, `leaderboard.py`, and `memory.py`.<br>2. Reproduce frozen incumbent baselines (`nfl_v4`, `nba_v4`, `nhl_v4`, `ncaab_v6`, `nfl_props_v3`) on identical chronological dev folds; lock holdout directory (`0700` auditor-only).<br>3. Add GitHub Actions offline CI workflow running `unittest` + diff allowlist + leakage perturbation suite on every provider PR. | Incumbent baselines reproduced with exact code/data/config hashes; CI blocks cross-provider edits, lookahead, or trading-path edits. | Version evaluator; keep frozen baselines immutable. |
| **Phase 4: 3-Provider Isolated Workspaces & Research Loops (Gemini, Claude, OpenAI)** | 1. Create `research/providers/{gemini,claude,openai}/{nfl,ncaab,nba,nhl}/` scaffolds + `CODEOWNERS` + cross-review templates.<br>2. Provision `quant-lab` Linux user, `quant-lab.slice` (`MemoryMax=1.5G`, `CPUQuota=150%`), and 3 isolated git worktrees under `/opt/quant-lab-v2/workspaces/` (separate approval before enabling any provider API credentials or budget caps).<br>3. Run Round 1 independent challenger hypotheses across all 12 `(provider, sport)` families, log all positive & negative results to `research/memory/findings.jsonl`, and complete cross-provider peer reviews. | Each provider runs cleanly within `1.5G` RAM cap with zero access to `/etc/polymarket-quant-*.env`; paired OOS leaderboard populated for all 12 families. | Disable `quant-lab.slice` / remove worktrees; zero effect on production services. |
| **Phase 5: Multi-Provider Meta-Ensemble & Read-Only Quant Lab V2 Dashboard** | 1. Train OOS dev-fold stacked meta-ensemble across qualifying provider families (reporting inter-provider disagreement & uncertainty).<br>2. Build isolated read-only Quant Lab V2 report/dashboard view separating forecast quality, market comparison, counterfactual entry ROI, and evidence-based replay metrics.<br>3. Run single-shot locked holdout evaluation per pre-registered release; any production incumbent promotion requires explicit separate human approval. | Holdout evaluated once per release; zero mixing of simulated vs realized metrics; unknown displayed as `N/A`. | Keep existing dashboard & incumbent defaults unchanged. |

---

## 8. Unresolved Blockers Requiring User Decision / Action

1. **Blocker 1 — Private Claude Repository Access (`nshempstead1/betting-analyst-quant-claude`):**
   - Not accessible to the Antigravity GitHub integration (`Resource not accessible by integration`) and not cloned on `seeker-02`.
   - **Action needed:** Grant the **Antigravity for GitHub** app access to `nshempstead1/betting-analyst-quant-claude` and attach it to the project resources so Gemini can complete the exact commit/model comparison against `main` (Stage B of PR #3).
2. **Blocker 2 — Live Autodeploy Coupling to `main` (`polymarket-quant-autodeploy.timer`):**
   - `seeker-02` currently pulls `origin/main` every 60 seconds and restarts both live services.
   - **Action needed:** Approve decoupling autodeploy to a `deploy/prod` branch (or signed release tags) before merging PR #2, PR #3, or any Quant Lab V2 code into `main`.
3. **Blocker 3 — Historical As-Of Sportsbook Odds for NBA, NHL & NCAAB:**
   - Direct Pinnacle Arcadia provides free real-time forward capture starting Dec 15, 2026, and `nflreadpy` includes historical NFL closing lines, but **historical point-in-time odds for past NBA, NHL, and NCAAB seasons are absent** from the repo and server.
   - **Action needed:** Decide whether to license historical odds data (e.g., The Odds API historical endpoints / OddsPortal / SportsDataIO — requires explicit cost/rights approval) or run initial multi-provider OOS benchmarks on NFL (with closing market) + pure proper-scoring calibration on NBA/NHL/NCAAB while forward-capturing live Pinnacle Arcadia daily.
4. **Blocker 4 — Provider Server Runtime & Budget Governance:**
   - Only `claude` CLI is currently installed on `seeker-02` (under `root`); `openai`/`codex` and `gemini` CLIs/SDKs are not installed, and no per-provider spend caps or unprivileged `quant-lab` service user exist yet.
   - **Action needed:** Confirm whether Claude and OpenAI will continue contributing exclusively via GitHub PRs from their respective cloud/desktop environments (recommended initially — zero extra server RAM or provider key risk on `seeker-02`!) while `seeker-02` runs only deterministic Python backtests/evaluators under `quant-lab`.
5. **Blocker 5 — `seeker-02` RAM Headroom (`3.8 GiB` Available):**
   - OpenClaw consumes `2.71 GB` RSS on the shared `7.6 GiB` host. Running concurrent multi-provider training + Monte Carlo sweeps alongside OpenClaw risks OOM kills unless strictly serialized under `MemoryMax=1.5G` (or offloaded to a dedicated research VM if heavy deep-learning/large-grid sweeps are later desired).
