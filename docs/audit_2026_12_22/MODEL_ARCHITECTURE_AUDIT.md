# Phase 1 & Phase 3.1 — Infrastructure & Model Architecture Audit
**Generated (UTC):** `2026-12-22T18:47:33Z`

## Discovered Repositories & Workspaces on `seeker-02`
- `/opt/betting-analyst-quant` (`branch=deploy/prod`, `commit=d7d7fa2`) — Live production serving repo & dashboard.
- `/opt/quant-lab-v2/workspaces/claude` (`research/claude/main`, `commit=b67d0b9`) — Provider JSON configs.
- `/opt/quant-lab-v2/workspaces/openai` (`research/openai/round1`, `commit=40db08b`) — Provider JSON configs.
- `/opt/quant-lab-v2/workspaces/gemini` (`research/gemini/main`, `commit=b67d0b9`) — Provider JSON configs.
- `/root/quant-lab-claude` (`research/claude/ncaab-independent`, `commit=75e3f12`) — Independent `ClaudeGameModel` (`claude_v1_board.json` / `/api/comparison`).
- `/root/quant-lab-claude-env/` — Historical multi-book `espn_odds/*.jsonl` & `pm_backtest_*_claude_*.csv` (`26,084` contracts).
- `betting-analyst-quant-claude` and `nhl-research`: **DO NOT EXIST** on `seeker-02` or under `nshempstead1` on GitHub.

## Pre-Audit Provider Architecture Matrix (Active Server Configs)
| Sport | Provider | Model Version | Engine Class | Features | Config SHA256 (12) | Genuine Math Independence? |
|---|---|---|---|---:|---|---|
| NFL | `gemini` | `gemini_nfl_v2` | `ConfigurableEnsemble` | 30 | `37c597e47fc0` | **NO — Shared ConfigurableEnsemble** |
| NFL | `claude` | `claude_nfl_v2` | `ConfigurableEnsemble` | 30 | `f924f67932ae` | **NO — Shared ConfigurableEnsemble** |
| NFL | `openai` | `openai_nfl_v2` | `ConfigurableEnsemble` | 30 | `6fbe0d53e4c2` | **NO — Shared ConfigurableEnsemble** |
| NBA | `gemini` | `gemini_nba_v2` | `ConfigurableEnsemble` | 59 | `ff3db82071c4` | **NO — Shared ConfigurableEnsemble** |
| NBA | `openai` | `openai_nba_v2` | `ConfigurableEnsemble` | 59 | `040e9c095747` | **NO — Shared ConfigurableEnsemble** |
| NBA | `claude` | `claude_nba_v2` | `ConfigurableEnsemble` | 59 | `532da5742c50` | **NO — Shared ConfigurableEnsemble** |
| NHL | `gemini` | `gemini_nhl_config_only_v1` | `ConfigurableEnsemble` | 36 | `e40bd6626370` | **NO — Shared ConfigurableEnsemble** |
| NHL | `claude` | `claude_nhl_v2` | `ConfigurableEnsemble` | 38 | `da753e934dca` | **NO — Shared ConfigurableEnsemble** |
| NHL | `openai` | `openai_nhl_v2` | `ConfigurableEnsemble` | 56 | `a953c41ef62b` | **NO — Shared ConfigurableEnsemble** |
| NCAAB | `gemini` | `gemini_ncaab_v2` | `ConfigurableEnsemble` | 85 | `203fddd7b4f8` | **NO — Shared ConfigurableEnsemble** |
| NCAAF | `gemini` | `gemini_ncaaf_v2` | `ConfigurableEnsemble` | 56 | `983bed7d89e0` | **NO — Shared ConfigurableEnsemble** |
| NCAAF | `claude` | `claude_ncaaf_v2` | `ConfigurableEnsemble` | 56 | `756127f78b11` | **NO — Shared ConfigurableEnsemble** |
| NCAAF | `openai` | `openai_ncaaf_v2` | `ConfigurableEnsemble` | 56 | `d004f2d80ee3` | **NO — Shared ConfigurableEnsemble** |

## Phase 4 — Newly Implemented Differentiated Challenger Architectures
| Provider | Class | File | Mathematical Paradigm | Zero Shared Code w/ ConfigurableEnsemble? |
|---|---|---|---|---|
| **Antigravity** (Frozen Baseline) | `ConfigurableEnsemble` | `src/betting_analyst/model_lab.py` | 4-Pillar ML (Elo + Ridge + XGB/HGB + 3-Sig Kalman + MC) | Baseline |
| **Claude** (Challenger) | `ClaudeBayesianHierarchicalModel` | `research/challengers/claude_bayesian_hierarchical.py` | Closed-Form Empirical-Bayes Hierarchical Partial-Pooling + Student-t / Skellam Joint Score Posterior | **YES (100% Independent)** |
| **OpenAI / Codex** (Challenger) | `OpenAIStateSpaceModel` | `research/challengers/openai_statespace_kalman.py` | Pure Sequential 2D Multivariate Kalman State-Space Filter (`[off, def]` + 2×2 cov + Season Transitions + Dynamic Uncertainty) | **YES (100% Independent)** |
| **Gemini** (Challenger) | `GeminiMicrostructureModel` | `research/challengers/gemini_market_microstructure.py` | Nonlinear B-Spline GAM + Opening-Market Microstructure Residual Model (Zero Closing-Line Inputs) | **YES (100% Independent)** |
