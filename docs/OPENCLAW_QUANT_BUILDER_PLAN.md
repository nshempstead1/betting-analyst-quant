# OpenClaw `quant-builder` Agent — Isolated Server-Wide Build Architecture

## 1. Current `seeker-02` State (Verified Read-Only)
- **Host Resources:** `7.6 GiB` RAM (`3.4 GiB` available), `122 GiB` disk free (`16%` used).
- **Existing OpenClaw Gateway (`port 18789`):** Already running under `root` (`--max-old-space-size=3875`) with 6 agents: `plan` (Chief HQ, Telegram-routed), `code-plan` (HQ Engineering), `plan-product`, `plan-design`, `plan-growth`, `plan-ads`.
- **Existing Quant Services:**
  - `polymarket-quant-daemon.service` (Read-Only, Zero Keys)
  - `polymarket-quant-dashboard.service` (`edge.corpushq.co`, loopback `127.0.0.1:8787`, PWA app + API trade desk)
  - `quant-lab-controller.service` (`/opt/quant-lab-v2`, running unprivileged as `quant-lab`, serialized 3-provider research across Claude, OpenAI, and Gemini)
  - `quant-lab-dashboard.service` (`lab.corpushq.co`, loopback `127.0.0.1:8788`, strictly read-only)

> **Why NOT run a second OpenClaw gateway:** A second Node gateway on `7.6 GiB` RAM risks OOM-crashing PostgreSQL, Corpus HQ, and Quant Lab V2. Instead, add **one isolated `quant-builder` agent inside the existing OpenClaw gateway** with strict unprivileged/sandboxed execution.

---

## 2. Hard Security Boundary (Non-Negotiable)
Because the existing OpenClaw gateway runs as `root` and Polymarket US has **NO retail sandbox** (every signed order is real money):

1. **Zero Access to Trading Keys or Secrets:**
   - `/etc/polymarket-quant-account.env` stays `0600 root:root`.
   - `quant-builder` executes ALL code/shell commands strictly inside an **unprivileged `quant-lab` wrapper or Docker sandbox** mounting ONLY `/opt/quant-lab-v2/workspaces/openclaw-builder` (NEVER `/etc/polymarket-quant-account.env`, `/etc/nginx/`, `/root/`, or Corpus PostgreSQL).
   - `POLYMARKET_KEY_ID`, `POLYMARKET_SECRET_KEY`, and `POLYMARKET_LIVE_TRADING=1` are NEVER passed into `quant-builder`.
2. **PR-Only Code Delivery (Zero Direct Production Push):**
   - `quant-builder` works exclusively on GitHub branches `openclaw/<slug>` in `nshempstead1/betting-analyst-quant`.
   - It runs the full `unittest` suite (`python3 -m unittest discover -s tests -v`), verifies `node --check` on dashboard JS, refreshes `INCUMBENT_FREEZE.json` when needed, pushes the feature branch, and opens a **GitHub Pull Request**.
   - It NEVER pushes to `deploy/prod`, NEVER runs `/usr/local/bin/polymarket-quant-autodeploy.sh`, and NEVER restarts systemd services.
   - **Human gate:** You review & merge approved PRs onto `deploy/prod` (or explicitly run `/usr/local/bin/polymarket-quant-autodeploy.sh` yourself).
3. **Zero Collision With Quant Lab V2 Controller:**
   - `quant-lab-controller.service` continues running serialized Claude/OpenAI/Gemini OOS research.
   - `quant-builder` reads `/opt/quant-lab-v2/state/shared/` and read-only local APIs (`http://127.0.0.1:8787/api/overview`, `http://127.0.0.1:8788/api/overview`) to monitor progress, build UI/PWA features, fix bugs, wire free data feeds, and enqueue new research tasks via `/opt/quant-lab-v2/state/shared/task_queue.json`.

---

## 3. Division of Responsibilities

| Component | Owner | Capabilities |
|---|---|---|
| **Mobile App & Trade Desk** (`edge.corpushq.co`) | `quant-builder` (via PRs) | Mobile PWA UX, order-book tooling, Model Tracking charts, fee/rebate calculators, bug fixes |
| **3-Provider Model Research** (`lab.corpushq.co`) | `quant-lab-controller` (Claude / OpenAI / Gemini) | Automated OOS walk-forward A/B tests, holdout protection, shared research memory |
| **Daily Briefings & Build Queue** (Telegram) | `quant-builder` | Daily calibration/CLV/MAE summaries, Quant Lab leaderboard updates, accepting phone build requests |
| **Live Order Execution & Deploy Promotion** | **Nick (Human Only)** | Clicking Confirm & Place in `edge.corpushq.co`, merging to `deploy/prod` |

---

## 4. Exact Setup Steps (Run Only After Your Approval)

### Step A — Create Isolated Unprivileged Workspace (as `root` on `seeker-02`)
```bash
install -d -m 0750 -o quant-lab -g quant-lab /opt/quant-lab-v2/workspaces/openclaw-builder
sudo -u quant-lab git clone https://github.com/nshempstead1/betting-analyst-quant.git \
  /opt/quant-lab-v2/workspaces/openclaw-builder/repo
```

### Step B — Register `quant-builder` Agent Inside Existing OpenClaw Gateway
- Add agent `quant-builder` pointing to workspace `/opt/quant-lab-v2/workspaces/openclaw-builder` with:
  - **Model:** `anthropic/claude-sonnet-5-5` (fast, economical for continuous engineering; escalate to Opus only on complex model refactors).
  - **Sandbox / Exec Policy:** Docker sandbox (`sandbox.mode: "all"`, `workspaceAccess: "rw"` mounted strictly to `/opt/quant-lab-v2/workspaces/openclaw-builder`, read-only mount to `/opt/quant-lab-v2/state/shared`) OR strict `sudo -u quant-lab` execution wrapper with `/etc/polymarket-quant-account.env` unreachable.
  - **Routing:** Dedicated Telegram bot (e.g., `@EdgeQuantBuilderBot`) or a dedicated Telegram group/topic routed strictly to `quant-builder` so it never mixes with Corpus HQ (`plan`).

### Step C — Agent Charter (`SOUL.md` / `AGENTS.md` inside `openclaw-builder`)
- Always follow `AGENTS.md` strict safety rules (read-only Polymarket US API, never trade, never read secrets).
- Never push directly to `main` or `deploy/prod` — always open PRs from `openclaw/<task>` branches after passing `unittest discover -s tests -v`.
- Never run heavy backtests while `quant-lab-controller.service` has an active worker above `65%` RAM (check `free -m` first).
- Never touch Corpus HQ (`/opt/corpus*`, `hq-api`, `postgresql@16-main`) or Nginx/systemd configs.
