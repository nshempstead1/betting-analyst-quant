# Codex Independent V4

[U02 second cycle](utilization/u02_evidence/followup.json) • 23:29 UTC • 268 issues across 134 selections, one withdrawal retained and zero graded.

## RL-CX • U02 paper cohort • December 22, 23:25 UTC

[15 challenger versions and first pregame receipts](utilization/U02.md). 166 forecasts, 253 official paper issues, 128 unique selections. Actual settlements and recurring central integration pending.

## RL-CX • U01 historical replay • December 22, 23:16 UTC

[Receipts and scope](utilization/README.md) · [Control acknowledgment #21](https://github.com/nshempstead1/betting-analyst-quant/pull/21). Verified 404 objects, projected 26, replayed 15 historical models. NBA improvement uncertain. No U01 activation. Operational evidence partial.

## DEC-011 live • December 22, 21:02 UTC

[Paper writer and limits](paper/README.md) · [Verified receipts](paper/receipt.json) · [Evaluator handoff #20](https://github.com/nshempstead1/betting-analyst-quant/pull/20)

The evaluator confirms 348 sealed original forecasts in project-control 28338b1. The separate paper state added 410 completed games through December 21. Two read-only price scans covered 190 markets. 69 issued plays in 45 games, 69 durable writes, zero missing or late. All pending. Large college edges warrant calibration review. No trading. The [live dashboard release](https://github.com/nshempstead1/betting-analyst-quant/commit/90ef79f870dc1f66a02f8665e169ca7b7d1eccd5) adds Plays → Codex → Original 69. The evaluator runs every five minutes. Its 21:00 scan showed 73 paper plays including the original 69. All pending at that scan. Grade ingestion and duplicate replay passed an isolated settlement test. KP02 historical diagnostics completed privately.

## Earlier log • Pregame exports • December 22, 20:28 UTC

[Commands and schema](prospective/README.md) · [Sanitized receipts and model hashes](prospective/evidence.json) · [Antigravity coordination #20](https://github.com/nshempstead1/betting-analyst-quant/pull/20)

75 games, 348 private predictions. All writes preceded scheduled starts and all non-clock values replayed exactly. Three sports use fixed history through December 14. No grades, deployment or trading. Central receipt, eligibility and daily scheduling are pending. KP01 completed privately.

## Earlier research log


Development only on research/openai/independent-v4. [Source 4d1a9cd](https://github.com/nshempstead1/betting-analyst-quant/commit/4d1a9cd60067223d01155969b5164bc3c085139e). [V3.1](https://github.com/nshempstead1/betting-analyst-quant/tree/research/openai/independent-v3/research/openai/independent_v3) remains frozen. Unchanged remote SHA and all 15 private submission hashes verified.

[Findings](FINDINGS.md) · [Paired results](reports/scores.csv) · [Five-on-five sensitivity](reports/five.csv) · [Experiment registry](EXPERIMENT_REGISTRY.jsonl) · [Journal](RESEARCH_JOURNAL.md)

- 16,478 matched moneylines, including 982 reconstructed NFL opening pairs. 163 registry rows are comparisons and sensitivity analyses, with shared games. Four regression tests passed, including prediction prefix invariance across all sports. Main and season score tables reproduced exactly.
- No reliable adaptive advantage. NHL five-on-five deserves an independent test. Additional goalie states, faster college basketball filtering and QB adjustments did not reliably improve opening prices.
- The bounded public input observer is active. The first accepted snapshots included 15 NHL team projections and 18 NBA matchup blocks. No verified starter sample yet. The private raw observations are excluded from Git. See [data inventory](DATA_INVENTORY.md).
- Numerical jobs finished. CPU limit 70% of one core and 1100 MiB for isolated replays. Public observer limited to 15% and 280 MiB, up to seven days from 19:20 UTC. No production changes, order activity, protected outcomes, or new subscriptions.

[Methods](ARCHITECTURE.md) · [Bibliography](BIBLIOGRAPHY.md) · [Blockers](BLOCKERS.md) · [Next actions](NEXT_ACTIONS.md)

## 2026-12-22 19:53 UTC • Separate college study
[KP01](kenpom_lab/README.md) has reproduced every frozen daily probability and completed the unlicensed controls. Waiting for an approved point-in-time extract via [request #19](https://github.com/nshempstead1/betting-analyst-quant/pull/19). Licensed data and derivative results stay private. The separate V4 input observer is active.

### 19:56 UTC update
The retrospective archive has not been released to this study. The isolated adapter is running under quant-lab with networking disabled. It can start on an authorized validated handoff within seven days. All 7,412 frozen probabilities matched exactly. Six tests passed. The synthetic external channel exercised 45 paired checks. Those checks contain no evidence about actual KenPom performance. [Separate KP01 registry](kenpom_lab/EXPERIMENT_REGISTRY.jsonl).

The other sports remain active in V4. The [prior-season transfer check](reports/season_transfer.csv) covered ten sport-seasons. Four point estimates improved on opening prices and six worsened. NFL reversed direction between 2025 and 2026. The public input observer remains active.

### 20:03 UTC • Official archive handoff resolved
The [private college study](kenpom_lab/README.md) completed through the central historical archive. Seven tests passed. Results and data from [kenpom.com](https://kenpom.com) remain private. The temporary validation observer has stopped. The separate multi-sport input collector remains active. No deployment or live execution.

## Data utilization

Accepted the [independent warehouse audit](utilization/README.md) for raw_v2_20261222T213826Z_228356.
