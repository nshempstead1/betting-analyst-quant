# Quant Lab V2 — Persistent On-Server Multi-Agent Architecture & Setup Runbook

**Date:** 2026-12-15 (UTC)  
**Target Server:** `seeker-02` (`5.78.210.190`, Ubuntu 24.04.4 LTS, 4 vCPU, 7.6 GiB RAM / `3.8 GiB` available, `127 GB` free SSD)  
**Status:** Repository-only design, runtime code, dashboard & provisioning templates — **NOT deployed to `seeker-02`**.

---

## 1. Updated Four-Component On-Server Architecture

All three AI research agents run directly on `seeker-02` under `/opt/quant-lab-v2`, orchestrated **sequentially** (1 heavy turn/job at a time) by the `Shared Quant Controller` so they continuously conduct research, build and test models, exchange findings, and peer-review one another without interfering with co-hosted Corpus HQ, PostgreSQL 16, OpenClaw, or the live Polymarket US dashboard.

| Component | Runtime / CLI | Responsibilities | Peer Reviews |
|---|---|---|---|
| **OpenAI Quant** | `@openai/codex` (`0.177.4`, `codex exec --json`) | Independent models (NFL/NCAAB/NBA/NHL), statistical research & calibration | `Claude Quant` |
| **Claude Quant** | `@anthropic-ai/claude-code` (`2.1.323`, `claude -p --output-format json`) | Independent models (NFL/NCAAB/NBA/NHL), feature engineering & optimization | `Gemini Quant` |
| **Gemini Quant** | `@google/gemini-cli` (`0.73.0`, `gemini --non-interactive --output-format json -p`) | Independent models (NFL/NCAAB/NBA/NHL), research & infrastructure coordination | `OpenAI Quant` |
| **Shared Quant Controller** | `research/quant_lab/controller.py` (Python 3.12 + SQLite + `flock`) | Serialized scheduling, RAM guard (`>=1200 MB` free), crash recovery, rate-limit backoff, USD spending caps, diff-guard & handoffs | N/A |
| **Quant Lab Command Center** | `research/quant_lab/command_center.py` (`127.0.0.1:8788`, read-only) | Unified monitoring UI (3 agent cards, 4 KPI tiles, 7 views, `Live Trading: Disabled`) | N/A |

---

## 2. Verified Provider Authentication Options (Inspected Dec 15, 2026 — Zero Secrets Read)

| Provider | Current State on `seeker-02` | Option A: Reuse Existing Subscription (Recommended Where Supported) | Option B: Metered API Key | Critical Gotcha / Security Rule |
|---|---|---|---|---|
| **Claude Quant** | **CLI ALREADY INSTALLED** (`/usr/bin/claude`, v`2.1.323`); `/root/.claude` exists (root-owned — must NOT be reused by unprivileged worker). | Generate a long-lived OAuth token via `claude setup-token` (`CLAUDE_CODE_OAUTH_TOKEN`) stored `0600` in `/etc/quant-lab-v2/claude.env` (owned by `quant-lab`). Reuses existing Claude Pro/Max/Team subscription! | `ANTHROPIC_API_KEY` in `/etc/quant-lab-v2/claude.env` (`0600`). | **CRITICAL:** In headless `-p` mode, any `ANTHROPIC_API_KEY` in the shell environment **overrides** subscription login and bills API rates! `sanitize_worker_env()` automatically strips `ANTHROPIC_API_KEY` when `auth_mode="subscription"`. |
| **OpenAI Quant** | **Not installed** (`@openai/codex@0.177.4` verified on npm registry; Node `v24.22.3` already installed). | Run `sudo -u quant-lab HOME=/opt/quant-lab-v2/home/openai codex login --device-auth` (or SSH port-forward `ssh -L 1455:localhost:1455`) to reuse existing ChatGPT Plus/Pro/Team subscription! | `printenv OPENAI_API_KEY \| codex login --with-api-key` or `CODEX_API_KEY`. | Verify active auth with `codex login status` (never prints secrets). `sanitize_worker_env()` strips `OPENAI_API_KEY`/`CODEX_API_KEY` in subscription mode. |
| **Gemini Quant** | **Not installed** (`@google/gemini-cli@0.73.0` verified on npm registry). | Google Code Assist Standard/Enterprise OAuth (one-time browser URL + paste code as `quant-lab`, cached under `/opt/quant-lab-v2/home/gemini`). *(Note: Free individual Gemini Code Assist ended June 18, 2026.)* | **Recommended for headless VPS:** Paid Google AI Studio `GEMINI_API_KEY` in `/etc/quant-lab-v2/gemini.env` (`0600`), or Vertex AI service account ADC. | Enforce hard daily/monthly USD caps via `SpendTracker` before every run. |

---

## 3. Isolated `/opt/quant-lab-v2` Filesystem & Security Boundary

```text
/opt/quant-lab-v2/                      # root:quant-lab (0750)
├── repo.git/                           # Bare git mirror (read-only fetch)
├── workspaces/                         # 3 separate git worktrees (owned by quant-lab)
│   ├── openai/                         # Branch: research/openai/*
│   ├── claude/                         # Branch: research/claude/*
│   └── gemini/                         # Branch: research/gemini/*
├── home/                               # Per-provider isolated HOME dirs (mode 0700)
│   ├── openai/                         # ~/.codex/auth.json
│   ├── claude/                         # ~/.claude/
│   └── gemini/                         # ~/.gemini/
├── data/
│   ├── immutable/                      # Mode 0550 (root write, quant-lab READ-ONLY)
│   ├── holdout/                        # Mode 0700 (auditor/root ONLY — InaccessiblePaths in systemd!)
│   └── artifacts/                      # Mode 0770 (backtest outputs, calibration JSON)
├── state/                              # Mode 0770 (controller.sqlite3, usage_ledger.jsonl, controller_status.json)
└── venv/                               # Isolated Python 3.12 venv (polars, duckdb, pyarrow, xgboost, scipy, sklearn)
```

### Hard Non-Interference & Safety Invariants
1. **Unprivileged User (`quant-lab`):** Cannot read `/etc/polymarket-quant-account.env`, `/etc/polymarket-quant-odds.env`, `/root`, `/srv/app`, `/srv/matters-demo`, or `/opt/quant-lab-v2/data/holdout` — enforced both by Unix permissions AND systemd `InaccessiblePaths=`.
2. **Serialized Resource Cap (`quant-lab.slice`):** `MemoryHigh=1200M`, `MemoryMax=1536M`, `CPUQuota=150%`, `OMP_NUM_THREADS=2`, plus `controller.py` pre-flight check requiring `MemAvailable >= 1200 MB` (defers cleanly if OpenClaw or Corpus HQ spikes RAM).
3. **Zero Live Trading / Zero Auto-Promotion:** `POLYMARKET_LIVE_TRADING=0` forced in every worker environment; trading env keys stripped; agents push ONLY to `research/<provider>/*` branches and open draft PRs (never `main`, never `deploy/prod`).
4. **Kill Switch:** Creating `/opt/quant-lab-v2/state/STOP` (`touch /opt/quant-lab-v2/state/STOP`) immediately halts all scheduled agent runs.

---

## 4. Exact Interventions Required From Operator (`nshempstead1`) Before Server Rollout

1. **Approve PR #5 `deploy/prod` autodeploy cutover** (`docs/PROD_AUTODEPLOY_MIGRATION_PLAN.md`) so merges into `main` stop auto-restarting live Polymarket services.
2. **Grant Antigravity access to `nshempstead1/betting-analyst-quant-claude`** so Claude's existing models can be audited and imported into `research/providers/claude/`.
3. **Approve running `deploy/quant-lab-v2/setup_quant_lab_v2.sh`** on `seeker-02` (creates `quant-lab` user, `/opt/quant-lab-v2`, installs `@openai/codex` & `@google/gemini-cli` globally via npm, builds research venv).
4. **Complete one-time provider authentication (under `quant-lab`, never committed to git):**
   - **Claude:** Run `claude setup-token` and place `CLAUDE_CODE_OAUTH_TOKEN=...` (or `ANTHROPIC_API_KEY=...`) in `/etc/quant-lab-v2/claude.env` (`0600`).
   - **OpenAI:** Run `sudo -u quant-lab HOME=/opt/quant-lab-v2/home/openai codex login --device-auth` (reusing ChatGPT subscription) OR place API key via `codex login --with-api-key`.
   - **Gemini:** Place `GEMINI_API_KEY=...` in `/etc/quant-lab-v2/gemini.env` (`0600`) OR complete Workspace Code Assist OAuth login.
   - **GitHub:** Provision a least-privilege fine-grained PAT scoped strictly to `nshempstead1/betting-analyst-quant` (`contents: write` on `research/*`, `pull_requests: write`) for `quant-lab` (never share `/root/.config/gh/hosts.yml`).
5. **Confirm daily/monthly USD spend caps** (defaults in `SpendLimits`: `$10/day` and `$150/month` per provider, `$25/day` global) and preferred URL for the Command Center (`127.0.0.1:8788` → optional Nginx subdomain `https://lab.corpushq.co` with Basic Auth, or Tailscale Serve).
