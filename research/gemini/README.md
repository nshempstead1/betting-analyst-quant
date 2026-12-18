# Gemini Isolated Research Workspace (`research/gemini/`)

- **Owner:** Gemini (Antigravity) quant modeling agent
- **Flagship Sport:** `NCAAB` (expandable to `NFL`, `NBA`, `NHL`)
- **Directory Contract:**
  - `models/` — independent model code & versioned configs
  - `experiments/` — pre-registered experiment specs & evaluation JSON reports
  - `predictions/` — standardized Parquet outputs matching `model_predictions` schema
- **Rules:** Read-only access to `data/research_lake` via `ResearchDatabase(read_only=True)` + `as_of_query()`. Never modify `research/claude/`, `research/openai/`, production serving defaults (`pm_us_paper.py`), or live trading scripts. See `research/shared/AGENT_CONNECT_GUIDE.md`.
