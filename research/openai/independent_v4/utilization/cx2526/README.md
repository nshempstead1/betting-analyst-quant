# Codex REBUILD-2526-01-CX • U03.1

EVALUATED on seeker-02, December 24 2026 UTC. [Issue 24](https://github.com/nshempstead1/betting-analyst-quant/issues/24) · [Policy](../CX_POLICY.md) · [Training](../cx_fit.py) · [Independent features](../cx_features.py) · [Scoring](../cx_eval.py)

20,229 historical games across 2025 and 2026 through December 21. Both calendar years are development evidence. The score baseline and challengers refit at the decision date using dates through D−2. A second test holds coefficients fixed through December 30 2025, the last admissible day for January 1. Lagged team states continue to refresh. All 21 tests passed. Daily score-only probabilities reproduced the independent baseline within 1e-7. No peer features, picks, code, weights or evaluation labels entered training. No new live inference, grades or deployment.

## Calendar results

Log loss on home wins, lower is better. Counts include ties, which are omitted for binary scoring. Event adds prior efficiency, rotation also includes recent form, variability and workload changes. Full adds dated KenPom for NCAAB. The fixed column is the full challenger with frozen parameters.

|Sport|Year|Games|Score|Event|Rotation|Full|Fixed|
|---|---:|---:|---:|---:|---:|---:|---:|
|NCAAB|2025|6,363|0.50781|0.50786|0.50326|0.49510|—|
|NCAAB|2026|6,214|0.52856|0.52873|0.51958|0.51368|0.51352|
|NHL|2025|1,343|0.68554|0.67799|0.68000|0.68000|—|
|NHL|2026|1,270|0.68239|0.67459|0.67508|0.67508|0.67450|
|NBA|2025|1,336|0.61724|0.61732|0.61926|0.61926|—|
|NBA|2026|1,262|0.61076|0.61074|0.60751|0.60751|0.60739|
|NFL|2025|285|0.64027|0.64103|0.64480|0.64480|—|
|NFL|2026|253|0.62229|0.62020|0.62029|0.62029|0.62056|
|NCAAF|2025|959|0.50635|0.50680|0.50589|0.50589|—|
|NCAAF|2026|944|0.52726|0.52526|0.51939|0.51939|0.51934|

On the exact subset with KenPom, 2025 log loss fell from .54700 to .53630 across 4,890 games. The paired difference was −.01069 with a date-clustered 95% interval [−.01510, −.00629]. In 2026 it fell from .56547 to .55770 on 4,761 games, difference −.00777 [−.01171, −.00383]. The coefficients were estimated only on prior observations. Official flags distinguish preseason, with a two-day archive lag and a preseason fallback when recent daily ratings were absent. No retrospective changes or final-season fields. Availability by archive date is reconstructed. Mapping uses unique normalized school names. Missing pairs have zero inputs and an availability flag.

Hockey shot quality helps in both years. NFL and NBA regress in 2025 when adding all channels. These channels measure historical playing time, snaps, passer/rusher participation or goaltender workload. They cannot confirm future starters or injury availability. No undated player projections were used.

## Pregame moneyline comparisons

**No verified executable ROI.** Neither approved price-only export contains independent observation timestamps. These illustrative stress simulations assume every listed quote could be filled and charge 0.01 units per settled unit. The final column is especially unstable in small samples. The threshold and fixed 80% no-vig market logit weight were frozen before scoring. No sport demonstrated a consistent advantage across both years.

|Sport|Year|Paired quotes|Consensus loss|Informed loss|Selections|Simulated ROI|
|---|---:|---:|---:|---:|---:|---:|
|NCAAB|2025|1592|0.41625|0.41828|432|-32.1%|
|NCAAB|2026|3310|0.57235|0.57276|269|-14.7%|
|NHL|2025|591|0.68724|0.68748|5|-30.6%|
|NHL|2026|589|0.68313|0.68309|7|+78.6%|
|NBA|2025|369|0.62453|0.62306|71|+21.6%|
|NBA|2026|728|0.54274|0.54636|192|-35.7%|
|NFL|2025|256|0.61304|0.61477|35|-23.4%|
|NFL|2026|29|0.55808|0.55813|8|-45.2%|
|NCAAF|2025|596|0.48403|0.48378|167|-27.0%|
|NCAAF|2026|10|0.54253|0.52948|2|+42.5%|

The 2025 export starts August 23. The separately supplied 2026 export ends April 12 and lacks spread quotes. Earlier or later game outcomes still contribute to eligible model evaluation. The 2025 join uses exact fixture ID and day. For 2026, use Discovery Lab ID and exact scheduled start, then unique date and ordered teams. The expanded college mapping requires at least three repeated distinct opponents, one-to-one names and no contrary fixture. It added 556 matches relative to the first audit, whose digest is retained. This retrospective crosswalk uses schedules only. Ninety-five 2026 rows remain unmatched. An additional 519 quotes in 2025 exceed the five-minute descriptive age ceiling. All estimates lack independent proof of quote availability and market settlement rules. Abstain for actual trading. No verified CLV, fill or fee source. Drawdown uses decision order. Date-clustered intervals are marginal, with no multiple-testing claims.

## Reproduction and receipts

Use the dedicated private quant-lab research environment and a new empty output directory. Run the unittest suites test_cx, test_refit_2026, test_refit_2025 and test_strategy_trial under run.sh. For each sport use cx_history.py SPORT, cx_features.py SPORT, cx_fit.py SPORT v1 and cx_eval.py SPORT in that order. Preserve the initial evaluation and use the second evaluation for the college mapping. Run cx_seal.py only after checking forecast artifacts. Historical input projections use raw_v2_20261222T213826Z_228356, the archived release with eligible event history through Dec 21, and the hash-pinned pre-holdout NHL schedule from 2022 onward. Newer raw partitions include protected dates. The latest Discovery Lab crosswalk uses dlab_v2_20261224T001533Z_899705. Exclusions include two ambiguous rows apiece in NBA and NCAAB. Source coverage does not certify complete seasons. Current-season playoffs and other missing schedule events cannot be inferred from absent rows.

Receipts list each source projection, counts before filtering, missing coverage, monthly game counts, forecast and fold hashes, feature names and model hashes. Inputs used for more than one projection count once by hash in the object total. Market prices are used at evaluation time only. The sealed post-evaluation fit used all eligible non-tied games and remains a private research candidate. The score files contain both years, all price windows, all ablations, log loss, Brier, calibration, margin and total errors, cluster intervals, unit returns and stress drawdowns. Missing markets are abstentions. All per-game information remains private.

- NCAAB [receipt](NCAAB-receipt.json) · [results](NCAAB-scores.json)
- NHL [receipt](NHL-receipt.json) · [results](NHL-scores.json)
- NBA [receipt](NBA-receipt.json) · [results](NBA-scores.json)
- NFL [receipt](NFL-receipt.json) · [results](NFL-scores.json)
- NCAAF [receipt](NCAAF-receipt.json) · [results](NCAAF-scores.json)
