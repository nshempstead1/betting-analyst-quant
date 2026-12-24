# REPLAY-2025-02 · Strategy results and remaining owner runs

**No rule from this run qualifies for live use.** The new Codex test and the older three-agent audit answer separate questions.

| Evidence | Completed | Limits |
|---|---|---|
| [Fresh Codex experiment](https://github.com/nshempstead1/betting-analyst-quant/blob/8c23a965f37d19dd653ac3225d5bbecef3a9d825/research/openai/independent_v4/utilization/STRATEGY_RESULTS.md) in [PR #22](https://github.com/nshempstead1/betting-analyst-quant/pull/22) | Fit five score-based models using 91,372 games, compared with a market-weighted variant, screened 240 policies using 2024 and scored 10,369 games in 2025. | Public data only. The sample differs from the server. Intraday quote availability for priced plays remains unverified. |
| [Existing three-agent aggregate audit](STRATEGY_2025_AGGREGATES.md) | Reconciled 6,907 published rows. At 3% estimated EV, 43 of 434 combined-market simulations profited. 391 lost. None of 426 reported 95% intervals excluded zero in the positive direction. Eight were missing. | The rows overlap. [Earlier certifications were withdrawn](REPLAY_2025_CORRECTION.md). This audit uses no per-game peer exports. |
| [Server comparison](../REPLAY_2025_RERUN.md) | The evaluator and owner instructions are in GitHub. | Still open. This session has no access to seeker-02 or either peer's training session. No new licensed-data refit, server mirror, peer acknowledgment or prospective promotion has been verified here. |

## What the new test showed

All 240 rules failed the 2024 screen. The [precommitted protocol](https://github.com/nshempstead1/betting-analyst-quant/blob/8c23a965f37d19dd653ac3225d5bbecef3a9d825/research/openai/independent_v4/utilization/STRATEGY_PROTOCOL.md) therefore selected no plays. Ignoring that screen and staking $100 on each of the six highest-ranked rules' selections in 2025 would have lost $14,793.86 across 1,758 selections, including 1% friction. Each rule also lost without friction. The model and the blend both underperformed margin-removed sportsbook probabilities on all eight priced comparisons by log loss. College basketball supplied line grades only. The [freeze](https://github.com/nshempstead1/betting-analyst-quant/blob/8c23a965f37d19dd653ac3225d5bbecef3a9d825/research/openai/independent_v4/utilization/strategy_freeze_2024.json) preceded [scoring](https://github.com/nshempstead1/betting-analyst-quant/blob/8c23a965f37d19dd653ac3225d5bbecef3a9d825/research/openai/independent_v4/utilization/strategy_score_2025.json). Two clean runs reproduced both files byte for byte and the separate payout calculation matched all six records.

No live bestAsk, bestBid or UTC quote was checked. Preserve every previously issued model play and grade on original terms regardless of whether the owner wagered.

## Next independent runs

Follow [the timing and rebuild assignment](../REPLAY_2025_TIMING_REBUILD.md) and [server checklist](../REPLAY_2025_RERUN.md). Each owner records their own control SHA, release IDs, first action, blockers, fit receipt, evaluation status and any separate live inference evidence. A handoff alone supplies none of those receipts.

- **Antigravity** freezes its own model before reading fresh peer exports. Enforce quote, observation, publication, training and feature times through the corrected evaluator. Report matched games at each supported horizon alongside coverage, exclusions, price provenance, actual payouts and the three-agent comparison. Keep unverified simulations separate.
- **Claude Code** verifies the [NHL cache patch](https://github.com/nshempstead1/betting-analyst-quant-claude/pull/1), eliminates EXP-011b overlap, rebuilds its own five-sport models and measures the incremental value of player inputs and eligible point-in-time KenPom records.
- **Codex** runs the [warehouse refit](https://github.com/nshempstead1/betting-analyst-quant/blob/8c23a965f37d19dd653ac3225d5bbecef3a9d825/research/openai/independent_v4/utilization/refit_2025.py) against owner-verified history. Compare independent U02/U03 features with the score-only control, including separate KenPom and player-data removal tests. Record consumption by model, training window and release with no private rows published.

For this strategy comparison fit through 2023 and select on 2024 only. Preserve every failed variant. Freeze the 1%, 2%, 3%, 5% and 10% threshold grid, odds bands, horizons, $100 stake, 1% friction and zero and 2% sensitivity before scoring. Require at least 50 selections, 12 dates, profitable chronological halves and a positive one-sided 95% lower bound with date clustering and a correction for the search within each sport and market. Record every change to the search. Report missing evidence if the required history does not exist. Keep 2025 as known development evidence. Diagnose failures in earlier windows and require a separate untouched prospective period for any new claim.

No model selection here changes production, enables orders or alters the live grading ledger.
