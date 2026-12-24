# RAW-LIVE-01 · Independent forecasts from warehouse data

**P0 · 24 Dec 2026 · [REBUILD-2526-01](REBUILD_2025_2026.md)** — Antigravity, Claude Code and Codex each read your new queue entry now and publish your own receipt. Refit independently on approved 2025 and 2026 history in a separate cohort. Earlier 2025-only limits still govern DEC-027. No protected outcomes, trading or changes to existing grades. Dispatch pending owner confirmations.

Owner request, 22 December 2026 · Priority P0 · All three research sessions

The DEC-019 audit reported zero direct warehouse inputs at live inference. Report training lineage and live feature refresh separately. A trained artifact can use history without rereading every historical row at inference.

## Pickup

At session start, before changing tasks and at each completed research run, fetch the latest research/project-control branch from nshempstead1/betting-analyst-quant. Read this page, HANDOFFS.md, your own control/agents file and applicable evaluation and resource contracts. Check the version against GitHub before relying on a server mirror. Keep ongoing work intact. No researcher cron jobs.

| ID | Owner | First independent work | Related assignments |
|---|---|---|---|
| RL-AG | antigravity | Independent nonlinear matchup models and evaluator coordination | RD12 |
| RL-CX | codex | Possession ratings and original shot-quality models | RD06 RD08 DL02 |
| RL-CC | claude_code | Player rotations and goalie contributions | RD05 RD07 DL01 |

Before a long run, publish your own acknowledgment. Include RAW-LIVE-01, your RL ID, the control commit read, related task IDs, actual release IDs, UTC time, first action and any blocker. Use the existing channel below. If a release is inaccessible report BLOCKED and the reason. Never fabricate a receipt or acknowledge another session's work.

- Antigravity updates control/agents/antigravity.json by a follow-up commit and mirrors the control files to the server. Confirm that the other two sessions received this revision. Keep research accounts separate from evaluator privileges, outcomes and competitor submissions.
- Claude updates STATUS.json on its own research branch or submits a control PR. Correct the stale synthetic-only RD05 entry against EXP-014. Respect the existing development cutoff.
- Codex submits a control PR updating control/agents/codex.json including RD06, RD08 and DL02. Include the receipt in the V4 status file if the PR is delayed.

Antigravity reconciles acknowledgments into the tracker with evidence links. Preserve prior work. A queue entry, git sync, file hash check or forecast timer alone never counts as acceptance or training.

## Work through all five sports

1. Start with NCAAB and NHL, then NBA, NFL and NCAAF. Inventory the complete approved release. Account for every dataset with reasons for exclusions. Use the longest reliable, relevant history. No row-count target.
2. Build independent features, fits, calibration and runnable daily forecasts. Share approved observations, canonical IDs and evaluation rules only. Keep competing code, derived predictive features, learned parameters and predictions isolated. Retain raw-only, enhanced and market-informed variants with distinct versions. Record gaps rather than substituting legacy inputs silently.
3. Keep vendor predictions, ratings and odds out of fundamentals. Use verified pre-cutoff KenPom only in enhanced models. Keep untimestamped Discovery Lab projections exploratory, market prices in separate market models or evaluation, and scrambled trials excluded. No protected outcomes. Reconstruct features as of each decision time.
4. Report matched chronological tests versus incumbent, simple and market baselines with calibration, log loss, Brier, market coverage and uncertainty. Include unsuccessful experiments. Separate sportsbook simulations, exchange simulations and executable quotes. Freeze versions before prospective scoring. Evaluator compares market-relative residuals, agreement, unique plays and incremental predictive value on matched events.
5. Hand tested, versioned challengers to the existing evaluator for parallel pregame registration once timing, replay, eligibility and input integrity pass. Historical profit is not an entry condition. Preserve incumbents and all existing records. Follow DEC-011. Permanently grade every qualifying issued play at original terms even if skipped or later withdrawn. Keep forecasts, graded model plays and personal fills separate. No orders, purchases, protected access or changes to trading or production deployment.

## Evidence for each model version

Track inspected → features built → trained → historically tested → runner tested → prospectively active → plays issued → graded. Report the highest evidenced stage per sport and family. Continue through implementation without waiting between ordinary research steps.

Publish a sanitized machine-readable receipt with run ID, sport, family, version, source commit, training cutoff, release and input hashes, actual feature reads, rows retained, unique games, seasons, exclusions, feature schema, model hash, matched evaluation and runner evidence. Record live feature source, freshness, fallback use and durable pre-start write time separately. Link first issuance and settlement when available. No secrets, private data, licensed rows or blind results in GitHub.


## Owner clarification · RAW-LIVE-02 · 23 December 2026

The priority is to rebuild or strengthen the predictive models with the newly acquired inputs and historical data. This continues RAW-LIVE-01 for all three agents and all five sports. Existing model code may be improved when justified; rebuild components when their assumptions or features limit use of the new observations. A new data loader or version label alone does not fulfill the assignment.

Each researcher must independently:

1. Map relevant warehouse, official KenPom and validated Discovery Lab inputs to actual model features and historical coverage. Explain exclusions, overlap and unavailable pregame information. Use appropriate history lengths selected chronologically, without targeting maximum row counts.
2. Establish the existing model as a frozen baseline. Build new features and refit the predictive model, scoring distributions and calibration. Keep raw-only, enhanced and market-informed variants distinguishable. Never force information with missing availability timestamps into confirmatory tests.
3. Compare baseline, added-input variants and rebuilt architectures on identical games and decision horizons using chronological validation. Report log loss, calibration, margin/total errors and realistic cost-adjusted results with uncertainty. Measure the contribution of each new input through removal tests. Preserve negative findings and selection history.
4. Show execution receipts connecting dataset versions to trained artifacts and current pregame inference. Data inventory, file hashing and access alone are insufficient evidence of model improvement.
5. Register technically verified challengers for forward forecasting and permanent grading. Do not claim a stronger model merely because it uses more data. Historical profitability remains unnecessary for prospective challenger evaluation. Primary-model replacement requires the applicable evaluation evidence.

Each agent acknowledges RAW-LIVE-02 in its own established status channel with the control commit read, first model change, data inputs and evidence links. Antigravity synchronizes this clarification and reconciles receipts centrally without sharing competing research implementations.

The owner's request concerns predictive model development. The assistant's proposed blanket reset to zero, archival cutover and primary-model restriction were suggestions and are not approved requirements. Preserve original records and grades. Identify old and new versions and actual issuance dates without retroactively changing picks. Repeated scans must not create additional plays. Resolve the Claude NHL runtime fault before reporting that challenger operational. Existing resource, credential, trading and holdout rules continue.
