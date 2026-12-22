# Compute, Storage & Safety Resource Allocation (`seeker-02`)

**Host:** Hetzner `seeker-02` (`4 vCPU`, `7.6 GiB RAM`, `150 GB` disk / `114 GB` free)  
**Production Services (PROTECTED — NEVER INTERRUPT):**
- `polymarket-quant-dashboard.service` (loopback read-only dashboard)
- `polymarket-quant-daemon.service` (read-only scanner & grader, `POLYMARKET_LIVE_TRADING=0`)
- `edge-comparison.timer`, `quant-lab-controller.service`, `quant-lab-forward-tape.timer`

## Strict Per-Agent Compute Budgets
| Agent | Workspace Path | OS User | Max Concurrent CPU | Required Thread Env | Max RAM Soft Cap | Scheduling Priority |
|---|---|---|---|---|---|---|
| **Antigravity** (Infra / Control / Verifier) | `/opt/quant-v2-independent-audit/code` | `root` (audit/holdout only) | 1 vCPU | `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1` | 1.5 GiB | `nice -n 15` |
| **Claude Code** (Independent Researcher) | `/opt/quant-lab-v2/workspaces/claude` | `quant-lab` | 1 vCPU | `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1` | 1.5 GiB | `nice -n 15` |
| **Codex / OpenAI** (Independent Researcher) | `/opt/quant-lab-v2/workspaces/openai` | `quant-lab` | 1 vCPU | `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1` | 1.5 GiB | `nice -n 15` |
| **Production Services Reserve** | `/opt/betting-analyst-quant` | `root` / service | ≥1 vCPU always free | N/A | ≥2.5 GiB always free | Default (`0`) |

## Filesystem Access & Holdout Isolation Matrix
| Path | Claude Code (`quant-lab`) | Codex (`quant-lab`) | Antigravity / Evaluator (`root`) | Purpose |
|---|---|---|---|---|
| `/opt/betting-analyst-quant/data/cache/` | **Read-Only** | **Read-Only** | Read-Only | Historical game caches (`31,466` games through `2026-12-21`) |
| `/opt/quant-lab-v2/data/research_lake/` | **Read-Only** | **Read-Only** | Read-Only | Shared DuckDB & immutable snapshots |
| `/opt/quant-lab-v2/control/` | **Read-Only** (own agent status writable via PR) | **Read-Only** (own agent status writable via PR) | Read/Write | Centralized control registries & contracts |
| `/opt/quant-lab-v2/workspaces/claude/` | **Read/Write** | No Write | Audit Read | Claude Code isolated research branch (`research/claude/*`) |
| `/opt/quant-lab-v2/workspaces/openai/` | No Write | **Read/Write** | Audit Read | Codex isolated research branch (`research/openai/*`) |
| `/opt/quant-lab-v2/prospective_holdout/` | **DENIED (`chmod 700 root:root`)** | **DENIED (`chmod 700 root:root`)** | **Read/Write (`root`)** | Protected prospective holdout tape (`2026-12-22+`) |
| `/etc/polymarket-quant-account.env` | **DENIED** | **DENIED** | **DENIED (Policy)** | Live trading keys — NEVER accessed by any research agent |

## Universal Non-Negotiable Safety Rules
1. **NO** live trading, order creation, order modification, or cancellation (`POLYMARKET_LIVE_TRADING=0` always).
2. **NO** merging into `main` or `deploy/prod` and **NO** restarting production daemons.
3. **NO** paid API calls or subscriptions without explicit owner approval.
4. **NO** committing private datasets, licensed CSVs, credentials, or `.env` files to public GitHub.
