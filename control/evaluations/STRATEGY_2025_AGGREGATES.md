# Calendar 2025 strategy audit · DEC-026

**43 of 434 combined-market simulations gained money at the 3% estimated edge cutoff. 391 lost money.** None of the 426 published 95% ROI intervals was wholly positive. The other 8 were missing. The [timing correction](REPLAY_2025_CORRECTION.md) withdraws all previous verification. No strategy here establishes positive expected value.

The [published CSV](replay_2025_v2/timing_repaired_2025_betting.csv) at `e84a4a8` contains 6,907 rows covering 76 agent × sport × model versions. Each combined result counts one version at one price horizon. A single-market result adds moneyline, spread or total as a separate dimension. Never add these two views. Games overlap across agents, variants, horizons and thresholds. These counts cannot measure independent trials, unique wagers or portfolio profit.

## Gains and losses at the fixed 3% cutoff

Each pair gives **positive / negative** counts by simulated net dollars. No result broke even. Each section partitions the same sample. Build families follow the original CSV labels, including controls. Comparisons use different game sets.

| Group | Combined | Single markets |
|---|---:|---:|
| **All** | **43 / 391** | **314 / 982** |
| Antigravity | 31 / 252 | 220 / 629 |
| Claude | 3 / 29 | 16 / 80 |
| Codex | 9 / 110 | 78 / 273 |
| Antigravity GLM | 0 / 29 | 20 / 67 |
| Antigravity ablations | 3 / 42 | 33 / 102 |
| Antigravity V4.0 | 18 / 45 | 58 / 131 |
| Antigravity V4.1 | 4 / 59 | 49 / 140 |
| Antigravity V4.2 | 6 / 77 | 60 / 189 |
| Claude v3.0 | 1 / 2 | 5 / 4 |
| Claude v3.1 | 2 / 27 | 11 / 76 |
| Codex V3.1 | 5 / 53 | 40 / 134 |
| Codex U01 and KenPom | 4 / 57 | 38 / 139 |
| NBA | 24 / 96 | 135 / 225 |
| NCAAB | 0 / 132 | 21 / 369 |
| NCAAF | 4 / 44 | 39 / 105 |
| NFL | 8 / 90 | 84 / 210 |
| NHL | 7 / 29 | 35 / 73 |
| Sportsbook opening | 20 / 42 | 68 / 116 |
| Consensus T−24h | 5 / 39 | 43 / 89 |
| Consensus T−6h | 4 / 40 | 38 / 94 |
| Consensus T−60m | 4 / 40 | 27 / 105 |
| Consensus T−15m | 2 / 42 | 32 / 100 |
| Consensus T−5m | 2 / 42 | 30 / 102 |
| Consensus pregame | 4 / 72 | 52 / 174 |
| Sportsbook closing | 2 / 74 | 24 / 202 |
| Moneyline | — | 155 / 279 |
| Spread | — | 88 / 343 |
| Total | — | 71 / 360 |

## Sensitivity across all published cutoffs

Cost columns count strictly positive published ROI after subtracting one or two percentage points. CI columns count nominal 95% ROI intervals entirely above or below zero. The last column shifts the lower bound by two points under the same constant cost assumption. No interval adjusts for searching multiple strategies.

| View and cutoff | Rows | Gain / loss | +1 cost | +2 cost | CI above | CI below | CI missing | CI above after +2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Combined 1% | 434 | 39 / 395 | 29 | 23 | 0 | 133 | 2 | 0 |
| Combined 3% | 434 | 43 / 391 | 30 | 25 | 0 | 128 | 8 | 0 |
| Combined 5% | 434 | 53 / 381 | 40 | 30 | 0 | 121 | 12 | 0 |
| Combined 10% | 434 | 77 / 357 | 61 | 42 | 2 | 119 | 18 | 0 |
| Single 1% | 1,296 | 302 / 994 | 251 | 214 | 1 | 275 | 46 | 0 |
| Single 3% | 1,296 | 314 / 982 | 253 | 210 | 5 | 258 | 72 | 0 |
| Single 5% | 1,295 | 333 / 962 | 274 | 238 | 2 | 225 | 87 | 1 |
| Single 10% | 1,284 | 356 / 928 | 308 | 261 | 7 | 189 | 108 | 2 |

The following counts require the same version, sport, horizon and market to satisfy each condition at **all four** cutoffs. An absent row contributes no result.

| View | Complete series | Incomplete | Always positive | Always positive after +2 | CI always above zero |
|---|---:|---:|---:|---:|---:|
| Combined | 434 | 0 | 25 | 12 | 0 |
| Single | 1,284 | 12 | 179 | 114 | 0 |

## Evidence limits

- At 3%, 5 single-market intervals were wholly positive. 3 came from undated openings and the rest from pregame simulations with unverified input timing. The highest lower bound was 0.96%. A one-point cost increase removes all five nominal interval gains.
- 75 combined rows and 236 single-market rows had fewer than 30 selections at 3%. The CSV has no NFL opening rows or fixed-hour/minute NHL or NCAAF rows. Six component rows are absent at 3%. Missing evidence counts as unknown.
- The CSV lacks game identifiers, original UTC quote and observation times, input availability, fit cutoffs and executable Polymarket US `bestAsk` or `bestBid`. It cannot establish fills, causal timing, paired comparisons, fresh peer rebuilds or live results. Historical 2025 outcomes were already known.

## Reproduction

Run `python scripts/audit_replay_strategy_aggregates.py` from the repository root. The [script](../../scripts/audit_replay_strategy_aggregates.py) checks the CSV digest, row keys, outcomes, flat $100 ROI and all 1,736 combined rows against their component counts and net dollars within one cent. It reads no game records.
