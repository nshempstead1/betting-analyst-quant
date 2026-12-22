# Quant V2 raw data and independent models

**Design baseline · 2026-12-22 · Implementation evidence pending**

Build ratings and predictions from events we can reconstruct. A researcher should be able to reproduce a team rating from source observations, explain which inputs were available when the prediction was made, and measure what KenPom or market prices added on the same games.

[Work queue](RAW_DATA_TRACKER.csv) · [Data contract and tests](RAW_DATA_CONTRACT.md) · [Registered datasets](DATASET_REGISTRY.json) · [Evaluation contract](EVALUATION_CONTRACT.md) · [Official model plays](PAPER_TRACKING.md)

## Start here

1. **Antigravity** reconciles existing stores against schedules before downloading more. Start with one completed NCAAB game containing a substitution and one NHL game containing a goalie change or empty-net attempt. Trace each from source through a replayable prediction on the next game. Publish sanitized counts and failures.
2. **Claude** checks substitution and player-minute reconstruction, then tests player impact and availability against a team-only baseline. **Codex** independently reconstructs possession efficiency and shot quality, then tests whether dynamic ratings improve on a simple baseline. Both use the same versioned inputs and separate model code.
3. **Antigravity** evaluates frozen submissions on identical game IDs, forecast times and markets. Keep existing forecasts and grading running during development. A new dataset does not change a previously issued play.

These are proposed work assignments. A task is complete only when its evidence is linked in the queue. A scheduled job, working API key or downloaded file alone does not establish coverage.

## Evidence at the starting point

The [registry at dfb0988](https://github.com/nshempstead1/betting-analyst-quant/blob/dfb0988/control/DATASET_REGISTRY.json) reports the following development tables through December 21, 2026. The **31,466 rows** include game results and engineered columns. Recount unique events and audit missing games against authoritative schedules before treating them as complete.

| Sport | Rows | First game | Evidence already available | Next raw input to verify |
|---|---:|---|---|---|
| NCAAB | 13,781 | 2024-11-04 | Game results and derived features | NCAA or CBBD plays, player boxes, substitutions and roster changes |
| NHL | 5,837 | 2022-10-07 | Team xG and NHL box-score research | NHL individual events and shifts, MoneyPuck shot observations, goalie changes |
| NBA | 5,358 | 2022-10-18 | Team cache and separately reported player boxes | Play sequences, shot coordinates, substitutions, minutes and availability publication times |
| NFL | 1,917 | 2020-09-10 | nflverse play research and game cache containing closing prices | Snaps, personnel, drives, QB changes and inactive announcements |
| NCAAF | 4,573 | 2022-08-27 | Game cache and reported drive data | CFBD plays, possessions, roster membership, transfers and effective dates |

Additional inventories are [Claude's source notes](https://github.com/nshempstead1/betting-analyst-quant-claude/blob/7eba333/DATA_INVENTORY.md) and [Codex's V4 notes](https://github.com/nshempstead1/betting-analyst-quant/blob/e0a241b/research/openai/independent_v4/DATA_INVENTORY.md). These describe separate snapshots. Reconcile overlaps by game ID and version. Do not sum inventories. A later retrieval cannot prove what was known before a historical start.

## Model families and comparisons

| Family | Allowed inputs | Required comparison |
|---|---|---|
| Fundamental | Observable events, schedules, rosters, timely availability and independently computed features | Simple own-data baseline and prior frozen version |
| Enhanced | Fundamental plus named external ratings or derived supplier metrics | Same model without that input, plus external-only benchmark |
| Market-informed | Explicitly timestamped prices and a declared fundamental or enhanced parent | Same parent, market alone and an earlier-fitted blend on matched games |

Classify models by actual upstream dependencies, including training targets, priors, calibration and stacking. A model trained on past closing prices belongs in the market family. Vendor xG, EPA, BPI and KenPom are derived products. To test a truly independent model, calculate expected goals or expected points from underlying events using only earlier training data. A frozen fundamental forecast can be compared to a line by a separate selection step without feeding that price into the forecast.

For every version record the developer, input manifest, feature list, model hash, source commit, training and calibration windows, seed, scoring rules and first eligible issue time. Preserve unsuccessful experiments. Publish separate results by version and family, with and without optional sources. Never relabel a fallback as official data.

## Acquisition order and stop conditions

- **First** audit mounted data and run the two small pilots above. Next, validate one completed season per sport. Expand season by season toward ten reliable seasons where available. Report gaps by field and season. Do not invent earlier lineup coverage.
- **Keep separate** the licensed [KenPom archive](evaluations/INDEPENDENT_KENPOM_NCAAB_EVALUATION.md), [scrambled SportsDataIO trial](evaluations/SPORTSDATAIO_ENDPOINT_AND_PURCHASE_REPORT.md), sportsbook data and protected evaluator outcomes. A trial response proves connectivity only. Replay is an integration fixture. Verify Discovery Lab rights, real values, delay and coverage before any research use.
- **Before paying** document the missing field, historical depth, sample, clock semantics, retention rights, overlap, cost and a paired experiment that could change the decision. Stats Perform is an inquiry. No quote, purchase or new access is assumed.
- **Before scaling** measure free disk, bytes per game, peak RAM, expected calls and retry costs. Respect [resource limits](RESOURCE_ALLOCATION.md). Pause only the affected ingest on schema changes, quota exhaustion or capacity risk. Preserve prior snapshots and surface staleness.

## Handoff and acceptance

Use [the queue](RAW_DATA_TRACKER.csv) for status and [the dataset registry](DATASET_REGISTRY.json) for accepted releases. Append evidence with UTC run time, source revision, test results, before/after coverage, failures and next action. Link sanitized artifacts only. The evaluator keeps private fixtures, predictions and holdout outcomes outside GitHub.

Report performance on all eligible games and on the exact matched subset, including exclusions. Show paired log loss, Brier score, calibration and margin/total MAE with week-block uncertainty. Include pushes in margin and total error. Assess provider overlap using market-relative differences and leave-one-out comparisons. Freeze the hypothesis and decision rule before exposing new outcomes. An inconclusive study can close a research task without promoting a model.
