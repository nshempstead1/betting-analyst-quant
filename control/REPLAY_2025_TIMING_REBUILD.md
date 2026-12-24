# REPLAY-2025-02 — Repair pricing-time integrity and compare all three rebuilt models

**P0 · REPLAY-2025-02 remains open.** The [DEC-026 correction](evaluations/REPLAY_2025_CORRECTION.md) withdraws 203,574 unsupported timing classifications. The published aggregate recheck leaves eight failed and six inconclusive comparisons. The [server rerun checklist](REPLAY_2025_RERUN.md) covers the corrected evaluator, [Claude NHL cache patch](https://github.com/nshempstead1/betting-analyst-quant-claude/pull/1) and [Codex U02 refit](https://github.com/nshempstead1/betting-analyst-quant/pull/22). Research code passed 255 local tests and eight separate peer patch tests. Server execution and peer receipts are pending. No production change or live inference is claimed.

Owner-directed P0 continuation of DEC-025, issued 2026-12-23. Lead coordinator and evaluator: Antigravity. Independent model owners: Antigravity, Claude Code, Codex. Antigravity acknowledged the original task in DEC-026. The corrected replay and peer submissions remain open.

## Owner goal
Fix the timing issue, rerun the comparison with all three rebuilt models across NFL, NBA, NHL, NCAAB and NCAAF, and continue improving failed models without requiring another owner prompt. A failed version triggers diagnosis and a new version or principled revision. Positive backtest P/L alone is insufficient to declare success.

## Immediate pickup and coordination
- Antigravity must read this from the latest research/project-control, publish its own acknowledgment in control/agents/antigravity.json, and record the control commit read, UTC acknowledgment time, first action, warehouse and licensed-data release IDs, current jobs and blockers.
- Dispatch task-specific subassignments through the existing GitHub handoff mechanism to Claude and Codex. Each owner must acknowledge and publish its own chronological refit/export evidence. Do not count this dispatcher-created assignment as their acknowledgment.
- Mirror updated control documents through the established server process and verify pickup. Preserve successful running jobs. If an agent session is unavailable, record an execution blocker rather than claiming work started.
- Reconcile stale ACK_REQUIRED fields with actual evidence, preserving historical receipts.

## 1. Repair the pricing-time integrity gap
At reviewed commit 5b41d72, universe_and_prices.py assigns minutes_before_start=None to sportsbook opening prices. evaluate_2025_replay.py joins by sport/game_id/game_date without enforcing feature availability at the pricing horizon. This is an unverified alignment gap, not proof that every row is contaminated.

Implement an auditable decision-time contract for every tested horizon:
- Retain quote source, quote timestamp, observation/publication timestamp, applicable revision, scheduled start, decision timestamp, training-label availability cutoff, maximum feature availability timestamp, calibration/tuning cutoffs, and model/data versions.
- Reconstruct each model using only training outcomes and features available by the decision time. Event dates alone do not establish availability. KenPom archives, injury reports, player projections, revised stats and market-derived inputs require as-of validation.
- For opening simulations, prove inputs existed by the actual opening quote time. Do not pair later pregame information with earlier opening prices. Where exact opening time is unavailable, retain descriptive simulations with an explicit UNVERIFIED_OPEN_TIMING classification and exclude them from validated profitability claims.
- For fixed horizons such as T-24h/T-60m/T-5m, freeze the information set at the decision time and use a contemporaneous quote with documented age/staleness limits. Earlier ticks are last-known quotes, not proof of continued execution availability.
- Prevent closing odds or later market movements from entering models priced at an earlier horizon. Audit market-residual/informed variants explicitly.
- Retain consensus odds as consensus simulations. Do not imply executable Polymarket or bookmaker fills without evidence.
- Add meaningful regression tests for later features, unavailable opening timestamps, later-trained weights, revised data, stale quotes, same-day ordering and closing-input contamination.

## 2. Compare all three independently rebuilt model families
- Use each owner's latest rebuilt architecture with fresh chronological refits for the historical replay. Do not reuse weights fitted through 2026 for 2025 games.
- Antigravity rebuilds its own models, Claude its own, Codex its own U02/U03 successors. Keep old V3.1 and other versions as explicit baselines, never substitutes for missing rebuilt candidates.
- Fix Claude NHL inference issues and resolve its previously noted tuning overlap. Complete Codex January-April NCAAB coverage where valid history permits.
- Share the evaluation contract and canonical raw data, while preserving independent feature/model development and preventing evaluator access to peer outputs from influencing Antigravity training.
- Report all five sports, fundamental/enhanced/market-informed families separately, all eligible games, matched identical games, identical decision horizons and priced coverage. Never silently omit an agent or sport because results are poor.
- Publish training manifests, input utilization and feature-removal comparisons. Explain overlapping row counts. Using more rows is not itself evidence of predictive value.

## 3. Continue improving failed models without fitting the answer
- Define success and failure before the next evaluation. Track calibration, log loss/Brier versus relevant baselines, net ROI under stated costs, uncertainty, drawdown, coverage and stability across periods. Distinguish negative, inconclusive and validated improvement.
- Diagnose failed sport/market versions, including longshot overconfidence, probability/line conversions, team joins, selection frequency, distribution assumptions and data timing. Build a new version or revise with a recorded hypothesis, then rerun.
- Use nested chronological development/validation splits with preprocessing, hyperparameters, calibration and play thresholds fitted only within the relevant training folds. Record every attempted configuration and preserve losses.
- Calendar 2025 has already been inspected repeatedly. Label it HISTORICAL_DEVELOPMENT_EVIDENCE even when forecasts are reconstructed chronologically. Choose a genuinely unused later evaluation period only if access history supports that claim; otherwise freeze candidates for new prospective evaluation.
- Do not repeatedly tune against the same final test until profit appears. After an evaluated test informs a revision, it becomes development evidence. Correct for multiple comparisons and correlated plays when assessing uncertainty.
- Continue evidence-led iterations within existing resource budgets. If no candidate passes the declared gate, report FAILED or INCONCLUSIVE with the next experiment or concrete blocker. Never fabricate a winner, hide losses, or promise profitability.

## 4. Deliverables and completion
Publish a TIMING_AUDIT report, tested code, per-agent acknowledgment/refit receipts, a corrected three-agent comparison and a complete experiment registry. Include before/after DEC-025 differences attributable to timing repairs, excluded rows with reasons, model improvements separately, uncertainty and monthly results. Report unit and flat-$100 results consistently, separating games, selections, model variants and unique exposures.

Completion requires all three rebuilt candidates evaluated or explicitly blocked, verified timing classifications, preserved negative results, and linked evidence in PROJECT_PROGRESS.md/HANDOFFS.md. Distinguish dispatched, acknowledged, training, evaluated and actual live inference.

Keep live forecasting and permanent grading running. Every official issued model play counts whether the owner places a wager. Preserve original terms and all historical records. No retroactive insertion into prospective performance, reset, automated real-money orders, purchases, secrets, licensed raw rows or protected prospective outcomes in GitHub. Research failures alone do not authorize erasing plays or silently changing live models.
