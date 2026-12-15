# Claude Repository Integration Readiness Plan (`betting-analyst-quant-claude`)

**Date:** 2026-12-15 (UTC)  
**Target Source Repository:** `https://github.com/nshempstead1/betting-analyst-quant-claude`  
**Target Destination Namespace:** `research/providers/claude/{nfl,ncaab,nba,nhl}/`  
**Current Access Status:** **BLOCKED (Pending Antigravity GitHub App attachment)**

---

## 1. Verified Access Status (Re-Checked `2026-12-15T20:54Z`)
- `gh repo view nshempstead1/betting-analyst-quant-claude` currently returns:
  `GraphQL: Resource not accessible by integration (repository)`
- No local clone exists on `seeker-02` (`/opt/` contains only `/opt/betting-analyst-quant`).
- Per strict access-control rules, no server-side credentials were used to bypass the Antigravity GitHub App scope.

---

## 2. Prior Claude Work Already Visible in `betting-analyst-quant` (PR #1, CLOSED)
From closed PR #1 (`claude/optimistic-heisenberg-rvk13j`), we already have verified context on Claude's earlier NFL challenger design:
- **Games (`nfl_v4.json` challenger in PR #1):** Market-implied team ratings from prior weeks' closing spreads/totals, closing-line-denoised targets (`ensemble.market_label_weight`), per-market blend weights (`ML 0.10`, `SPREAD 0.08`, `TOTAL 0.0`).
- **Props (`nfl_props_v4.json` + `props_lab.py`):** 50/50 recent form + slow-decay baseline, 4% mean deflator, Empirical-Bayes positional prior for TD/INT/pass-TD rates, plus a 98k-rung walk-forward calibration backtester (`props_lab.py`).
- **Shared Eval Improvements in PR #1:** `VS CLOSING MARKET` table and paired bootstrap lines in `model_lab.py`.

---

## 3. Immediate Integration Procedure Once Access Is Granted
As soon as `nshempstead1/betting-analyst-quant-claude` is attached to the project resources / Antigravity GitHub App:
1. **Read-Only Diff Audit:** Compare `betting-analyst-quant-claude` `HEAD` and all branches against frozen `main` (`f2649f6`) to catalog:
   - Exact commit SHAs, file diffs, and SHA-256 hashes of every Claude model config.
   - Any bug fixes to shared ingest/sim code vs Claude-specific model hypotheses.
   - Verification that zero credentials, `.env` files, or private/license-restricted raw datasets are copied into the public primary repo.
2. **Non-Destructive Import into Isolated Namespace:**
   - Import Claude's model configs and candidate code strictly under `research/providers/claude/{nfl,ncaab,nba,nhl}/` (never overwriting frozen incumbents in `configs/models/` or `src/betting_analyst/`).
   - Register each imported candidate in `research/registry/models.jsonl` and `research/registry/experiments.jsonl` with original source commit SHA + data/config SHA-256 hashes.
3. **Common-Cohort Validation & Cross-Review:**
   - Run the shared offline evaluator (`research/quant_lab/evaluator.py`) on identical chronological dev folds against frozen incumbents (`nfl_v4`, `nba_v4`, `nhl_v4`, `ncaab_v6`) and contemporaneous market benchmarks.
   - Assign **OpenAI** (per PR #3 cross-review matrix) to independently review Claude's imported candidates and log both positive and negative findings into `research/memory/findings.jsonl`.
4. **Open Dedicated Draft PR:** Commit the clean import on `research/claude-repo-import` for independent review before any merge.
