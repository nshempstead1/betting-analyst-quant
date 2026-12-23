# REPLAY-2025-01 · Complete the calendar-year replay

Owner-requested continuation for Antigravity · 23 December 2026 · P0

Answer how each independent agent's model would have predicted and selected plays before every eligible 2025 game. Continue the current work without restarting successful jobs.

## Reported starting point

The owner supplied an Antigravity execution log reporting a 10,343-game universe (NFL 285, NBA 1,336, NHL 1,429, NCAAB 6,359, NCAAF 934 FBS), 2,896 non-FBS exclusions, unavailable historical executable Polymarket US prices, and four passing evaluator tests. These are reported checkpoints pending final reconciliation, not a completed backtest.

Two jobs were reported running on seeker-02:
- Antigravity controlled 2025 feature-removal tests as antigravity-research.
- Claude and Codex historical forecast exports as quant-lab.

Code paths reported under src/betting_analyst/replay_2025 include universe_and_prices.py, run_antigravity_2025_ablations.py, export_peer_2025_forecasts.py and evaluate_2025_replay.py. Outputs are under /opt/quant-lab-v2/evaluations/replay_2025.

## Required completion

1. Acknowledge this task in control/agents/antigravity.json with control SHA, UTC time, release IDs, job states, first action and blockers. Inspect running jobs and logs before restarting anything. Resume failed stages within allocated resources.
2. Verify official calendar-year schedule coverage independently of forecast availability. Preserve exclusions and distinguish season results from January–December 2025.
3. Validate each export's training cutoff, parameter-selection history, calibration and feature availability. A file named OOF or replay is insufficient. Today's weights trained through 2025 or 2026 cannot score earlier games as unseen data. Flag contaminated rows or obtain a chronological refit through the owning agent's runner. Never silently substitute old versions for new versions.
4. Keep evaluator access to peer predictions separate from Antigravity model development. Use peer-owned interfaces, request missing exports through GitHub, and preserve protected prospective outcomes.
5. Complete evaluation on identical matched games and horizons where timestamped prices exist. Freeze play rules and use one unit risk per qualifying play for the primary comparison. Treat final consensus snapshots and missing earlier quotes honestly. Report accuracy without profitability when adequate prices are unavailable. Report consensus-price simulations separately from executable venue results.
6. Report every agent, sport, version, family and market with eligible/forecast/priced games, selections, W/L/P/V, unresolved plays, units risked, net units, ROI, drawdown, monthly results, calibration and uncertainty. Explain overlapping selections and exclusions. Preserve negative results and distinguish research-tuned 2025 evidence from untouched testing.
7. Compare existing and strengthened models plus controlled input-removal variants. Show which new inputs actually help.
8. Publish sanitized methodology, code, test evidence, coverage and final summary to GitHub. Keep licensed row-level data and detailed private ledgers on the server with hashes and authorized locations. Link outputs from control/PROJECT_PROGRESS.md and control/HANDOFFS.md.
9. Mark complete only when finished jobs, reconciled totals, final comparison and unresolved limitations are documented. Continue existing forecasting and permanent grading. No purchases, real orders, record resets or production trading changes.

## Final owner-facing answer

For each sport and agent, state how many plays the model would have issued in calendar 2025 and how much it would have won or lost under explicitly stated prices and costs. Show unavailable results rather than filling gaps with assumptions.
