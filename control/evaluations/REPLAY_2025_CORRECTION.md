# REPLAY-2025-02 · Correction to DEC-026

**The published evidence supports zero validated improvements.** Reapplying the [validation gate](../../src/betting_analyst/replay_2025/validation_gate.py) to all 14 Antigravity comparisons leaves eight failed and six inconclusive. NBA fundamental V4.2 loses the sole previous pass. Its simulated closing ROI improved from −6.24% to −5.52%, still a $14,042.36 loss over 2,546 selections at $100 each.

This correction supersedes certification claims in the [timing audit](REPLAY_2025_TIMING_AUDIT.md) and [comparison](REPLAY_2025_TIMING_REPAIRED_COMPARISON.md). It uses only the published [aggregate JSON](replay_2025_v2/timing_repaired_2025_summary.json) at `9223190`. No private game records were replayed, and all prior results and live grades are preserved. Calendar 2025 remains historical development evidence.

## Reconciliation

The audit counted model × game × pricing horizon combinations. The 10,343 eligible games can appear many times.

| DEC-026 classification | Pairs | Treatment pending a fresh replay |
|---|---:|---|
| `VERIFIED_PREGAME_CLOSE_SIM` | 132,060 | Withdraw verification. The builder assigned scheduled start as quote time. |
| `VERIFIED_DECISION_TIME` | 71,514 | Withdraw verification. The evaluator estimated feature availability from earlier game dates and could fall back to those estimates for training and calibration. |
| `UNVERIFIED_OPEN_TIMING` | 130,366 | Keep descriptive. Opening timestamps were absent. |
| `UNVERIFIED_FEATURE_TIMING` | 7,572 | Keep descriptive. Input publication times were missing. |
| `STALE_QUOTE_EXCLUDED` | 925 | Keep excluded. |
| `LATER_TRAINED_WEIGHTS_REJECTED` | 50 | Keep excluded. |
| **Total** | **342,487** | **203,574 withdrawn + 137,938 previously unverified + 975 excluded** |

These counts describe evidence quality. The number of rows that would pass fresh timestamp checks is unknown. Missing evidence alone cannot establish that future data was used.

- The earlier NBA +$4,723 and NHL +$9,109 opening simulations remain descriptive. The earlier NFL enhanced +$1,113 at 24 hours lacks injury publication times.
- At the 3% threshold, NFL V4.2 fundamental showed +$85.75 (+0.26%, 335 selections) at 24 hours. The historical weather fields lack proof of availability by that deadline. Claude NHL v3.1 showed +$1,846.74 (+1.77%, 1,044 selections) in the matched pregame simulation. Its feature chronology and earlier tuning overlap remain unresolved.

## Recheck of all published gate rows

For each `v42_vs_v41_preregistered_gate` row, the screen used the reported log loss and Brier deltas, candidate calibration error and slope, and matched game count. It set `timing_verified=False` and left the violation count and timing-dependent ROI, interval, drawdown and bias inputs unknown. Positive log loss deltas fail under the [written criteria](../experiments/V42_PREREGISTERED_GATE.md). Both college football fundamental variants also exceeded the 0.035 calibration error limit. Closing ROI below is the old simulation for context only. N counts forecast matches against V4.1.

| Sport | Candidate | N | Δ log loss | Prior close ROI | Prior verdict | Recheck |
|---|---|---:|---:|---:|---|---|
| NFL | fundamental v4.2 | 284 | +0.00486 | -5.95% | FAILED | FAILED |
| NFL | enhanced v4.2 | 284 | +0.00503 | -3.36% | FAILED | FAILED |
| NFL | fundamental v4.2d | 284 | +0.00635 | -7.08% | FAILED | FAILED |
| NFL | enhanced v4.2d | 284 | +0.00731 | -4.54% | FAILED | FAILED |
| NBA | fundamental v4.2 | 1,336 | -0.00003 | -5.52% | VALIDATED_IMPROVEMENT | INCONCLUSIVE |
| NBA | market residual v4.2 | 1,243 | -0.00024 | -6.99% | INCONCLUSIVE | INCONCLUSIVE |
| NHL | fundamental v4.2 | 1,266 | -0.00258 | -1.81% | INCONCLUSIVE | INCONCLUSIVE |
| NCAAB | fundamental v4.2 | 6,359 | +0.00358 | -7.96% | FAILED | FAILED |
| NCAAB | enhanced v4.2 | 6,359 | +0.00341 | -8.16% | FAILED | FAILED |
| NCAAB | market residual v4.2 | 4,738 | -0.00046 | -7.95% | INCONCLUSIVE | INCONCLUSIVE |
| NCAAF | fundamental v4.2 | 934 | +0.00019 | -6.02% | FAILED | FAILED |
| NCAAF | market residual v4.2 | 849 | -0.00145 | -5.70% | INCONCLUSIVE | INCONCLUSIVE |
| NCAAF | fundamental v4.2d | 934 | +0.00009 | -5.37% | FAILED | FAILED |
| NCAAF | market residual v4.2d | 849 | -0.00124 | -4.43% | INCONCLUSIVE | INCONCLUSIVE |

## Remaining work

The [server rerun checklist](../REPLAY_2025_RERUN.md) covers the submission contract, isolated jobs and owner-specific blockers. The revised evaluator and draft peer patches have only been tested locally.

The [assignment](../REPLAY_2025_TIMING_REBUILD.md) still requires independent Claude v3.2 and Codex U02/U03 chronological refits. DEC-026 used older Claude v3.0/v3.1 and Codex V3.1/U01 baselines. Claude needs the NHL runner repair and removal of the EXP-011b tuning overlap. Codex needs pre-decision weights and January–April college basketball coverage where history permits.

Rebuild the comparison on a common set of eligible games per horizon before selecting plays. The prior three-agent table included 1,803 and 1,925 games for different NCAAB models, and 838 and 923 for NCAAF. Require original price and observation times, actual feature availability and training/calibration cutoffs. Report exclusions and paired uncertainty before reconsidering any pass.
