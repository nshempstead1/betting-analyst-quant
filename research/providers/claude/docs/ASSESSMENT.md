# Claude Quant: initial assessment

Research only. Nothing here changes production, a shared model or a live setting. Server and repository state were checked on 2026-12-15 between 22:41 and 23:15 UTC. The Claude repository was reviewed on 2026-12-16.

## Main conclusions

1. **The NFL model does not beat the closing line on moneylines, spreads or totals.** It is measurably worse on moneyline log loss, margin error and total error.
2. **The recorded claim that `nfl_v4` beats Vegas on margin error is a scoring mistake.** The lab drops pushes from the line's average but not from the model's. On the same 1,046 games the line's error is 9.700 points and the model's is 9.924, not 9.937 against 9.924.
3. **The NBA, NHL and college basketball models beat simple ratings, but nobody knows whether they beat the market.** Their historical data has no prices. The server has recorded Pinnacle odds every 30 minutes since 2026-12-15, so new games can be tested at no cost once enough have been played.
4. **No Round 1 tuning result is real.** The best of 28 NFL variants has a selection-adjusted p-value of 0.92.
5. **The separate Claude repository's NFL model is not better.** Its win probabilities are indistinguishable from `main`'s, and it also loses to the closing line.
6. **The market-making simulator still has 13 integrity gaps,** although PR #7 describes findings A1–A10 as resolved.

**Update, 2026-12-16:** a new four-sport model, `claude_v1`, beats the current NBA and college basketball models. See [CLAUDE_V1.md](CLAUDE_V1.md).

## What changed since the brief was written

| The brief says | Current state |
|---|---|
| Pull requests are open for review | #2–#8 are merged and #1 is closed |
| Production deploys `main` every 60 seconds | The deploy script follows `deploy/prod` and only fast-forwards. During this work `main` and production moved separately |
| Claude has no persistent worker | One is running on the server and has finished its first NFL job |
| Four sports | `main` now also has college football; it is outside this assessment |

The service descriptions still say "main", and GitHub reports no branch protection on `main` or `deploy/prod`.

## Verified baselines

Each sport uses the shared walk-forward lab: 45% warm-up, then six refits on past data only. All four log losses match the shared record. Intervals resample whole weeks.

| Sport | Games | Log loss | Brier | Calibration error | Calibration slope | Change from Elo (95% interval) | Change from linear model (95% interval) |
|---|---|---|---|---|---|---|---|
| NFL | 1,046 | 0.61835 | 0.21482 | 0.0193 | 1.09 | −0.0011 (−0.0096 to +0.0074) | −0.0009 (−0.0056 to +0.0036) |
| NBA | 2,918 | 0.60102 | 0.20718 | 0.0191 | 1.13 | −0.0148 (−0.0218 to −0.0080) | −0.0003 (−0.0031 to +0.0024) |
| NHL | 3,166 | 0.66963 | 0.23862 | 0.0237 | 1.04 | −0.0065 (−0.0097 to −0.0032) | +0.0015 (−0.0007 to +0.0037) |
| NCAAB | 7,353 | 0.52872 | 0.17990 | 0.0225 | 1.07 | −0.0155 (−0.0186 to −0.0127) | −0.0034 (−0.0060 to −0.0009) |

Lower log loss is better, so a negative change favours the ensemble. A slope of 1 is perfect; below 1 is overconfident and above 1 is underconfident.

- **NFL:** the ensemble is not distinguishable from Elo alone.
- **NBA:** the gain over Elo is real, but the linear model alone does as well as the full ensemble.
- **NHL:** the gain over Elo is real. The linear model alone scores slightly better than the ensemble, though not conclusively.
- **College basketball:** the full ensemble beats both Elo and its linear component.

An Elo rating I built separately from raw results agrees with the stored one (correlation 0.976–0.997), so I found no sign of future data leaking into that feature. I did not audit every feature this way.

### NFL against the closing line

| Market | Model | Closing line | Difference (95% interval) |
|---|---|---|---|
| Moneyline log loss, 1,046 games | 0.61815 | 0.60598 | +0.0122 (+0.0022 to +0.0221), worse |
| Margin error in points, 1,046 games | 9.924 | 9.700 | +0.224 (+0.064 to +0.379), worse |
| Total error in points, 1,046 games | 10.567 | 10.239 | +0.328 (+0.181 to +0.473), worse |
| Spread cover log loss, 1,021 games | 0.69335 | 0.69315 (coin flip) | +0.0002 (−0.0037 to +0.0041), no skill shown |
| Total over/under log loss, 1,039 games | 0.69457 | 0.69315 (coin flip) | +0.0014 (−0.0007 to +0.0036), no skill shown |

Blending does not rescue the moneyline model. The best weight on the model is 0.11, with an interval from −0.21 to 0.44. Fitted on past games only, the blend is 0.0015 *worse* than the line alone. The paper-trading config gives the NFL model a weight of 0.22.

This compares against the closing line, which is the hardest benchmark. It does not test earlier prices.

### Do starter features help?

The backtest uses the quarterback or goalie who actually started, which is not always known at bet time. Removing those features shows how much is at stake:

| Sport | Log loss added by removing them | 95% interval |
|---|---|---|
| NFL quarterback | +0.0016 | −0.0023 to +0.0056 |
| NHL goalie | +0.0009 | +0.0002 to +0.0017 |

The NHL gain is real but small, and it depends on knowing the starter. Live pricing handles injuries through a separate path, which the backtest code I read does not exercise.

### Round 1 results

- **Claude's sweep:** the best variant improves log loss by 0.0004. Trying 28 variants with no real effect would be expected to produce a best of about 0.0009. The result is null.
- **OpenAI's question,** whether its XGBoost gain survives the ensemble: it does not. The change is −0.0013 for XGBoost alone, −0.00002 after stacking and +0.00003 after the simulation blend. Even the first interval includes zero.

## Model inventory

| Sport | Current | Earlier versions | Markets scored against real prices |
|---|---|---|---|
| NFL | `nfl_v4`, 26 features | v1–v3 | Moneyline, spread, total |
| NBA | `nba_v4`, 54 features | v1–v3 | None |
| NHL | `nhl_v4`, 43 features | v1–v3 | None |
| College basketball | `ncaab_v6`, 78 features | v1–v5 | None |
| NFL props | `nfl_props_v3`, 12 prop types | v1–v2 | None found; its 12,804-prop result was not re-run here |

### The separate Claude repository

Reviewed on 2026-12-16, once access was granted. It is the branch from closed PR #1 made standalone, with its own NFL models as the defaults. Its NBA, NHL and college basketball configs are older than those on `main`: v3 for NBA and NHL, and v5 for college basketball.

Its game model is also called `nfl_v4`, but it is a different model. It adds team ratings built from past closing lines, trains toward the market, and uses separate blend weights per market. I tested it once against `main` on the same 1,046 games:

| Measure | `main` | Claude repository | Closing line | Claude minus `main` (95% interval) |
|---|---|---|---|---|
| Moneyline log loss (primary) | 0.61815 | 0.61622 | 0.60598 | −0.0019 (−0.0065 to +0.0029) |
| Margin error, points | 9.924 | 9.915 | 9.700 | −0.009 (−0.097 to +0.081) |
| Total error, points | 10.567 | 10.429 | 10.239 | −0.137 (−0.246 to −0.029) |

**The primary result is null.** Win probabilities and margins are not distinguishable. Totals are closer, but that was a secondary measure. Both models are worse than the closing line on all three measures, which agrees with the Claude repository's own README.

| Claude repository component | Recommendation |
|---|---|
| Its `nfl_v4` | Do not promote. Rename it, so two models do not share one name |
| Market-based total ratings | Retest on unseen games as a single pre-stated hypothesis |
| Separate blend weights: 0.10 moneyline, 0.08 spread, 0 total | Adopt the idea; low weights match the evidence here |
| `props_lab.py` and `nfl_props_v4` | Port the evaluation code first, then re-run its results, which I have not checked |

## Market-making simulator

`tests/test_claude_mm_simulator_probes.py` has 17 probes. Four pass and 13 reproduce gaps:

| Area | Gaps |
|---|---|
| Fill evidence | Fills before the order was posted; one print fills several of our orders beyond its size |
| Timing | Receipt times that run backwards are not flagged; one late quote fills every markout horizon; a sequence gap is not marked ambiguous |
| Stale data | Missing market status counts as open; missing feed age counts as fresh; quotes stay fillable after 36 hours of silence |
| Settlement | A conflicting second result is accepted; orders are allowed after settlement |
| Cash and fees | Cash can go negative; fee periods overlap at the boundary; cash is reported as conserved when fees are unknown |

Cancel latency, leftover inventory under both outcomes, explicit corrections and the cap at printed size all hold up.

The live shadow market maker, `pm_us_mm.py`, is separate code. By reading it, findings A1, A2 (polling path), A3, A4, A6 and A8 are still present. Its ledger is also too small to judge: 16 filled rows, 10 without trade evidence, and none settled. **Its profit figures should not be used.**

## Roadmap

| Order | Sport | Work | Finished when |
|---|---|---|---|
| 1 | NBA, NHL, NCAAB | Match recorded Pinnacle prices to games and results | Each new game has its last price before the start, with the capture time |
| 2 | All | Seal a holdout before more tuning | The sealed range is recorded and no provider can read it |
| 3 | NFL | Fix the push mismatch; retest market-based total ratings on unseen games | One pre-stated test beats the line on unseen games, or a null is recorded |
| 4 | NBA | Compare the linear model with the ensemble against prices | The simpler model is chosen unless the ensemble adds something |
| 5 | NHL | Use announced goalies with their announcement time | The goalie gain is measured on what was known at bet time |
| 6 | NCAAB | Test early-season and neutral-site games separately | Calibration is reported for each group |
| 7 | Props | Port `props_lab.py`; score against recorded prop prices | Results cover each prop type with sample sizes |
| 8 | Market making | Close the 13 gaps, then replay recorded data | All 17 probes pass without expected failures |

Further tuning on the current NFL games is not worth doing: 31 configurations, including the baseline, have now been scored on the same 1,046 games.

## Recorded prices

The server's forward-tape service saves Pinnacle odds every 30 minutes for all sports. Checked on 2026-12-16 at 14:59 UTC:

- NFL, NBA, NHL and college basketball each had 34 captures since 2026-12-15 22:15 UTC. None failed, and the longest gap was 31 minutes.
- Moneylines, spreads, totals and team totals are recorded with prices, limits and scheduled start times.

Limits to allow for:

- It covers new games only. Few have been played so far, so no model result can be drawn from it yet.
- The last price before a game can be up to about 30 minutes old, so it is close to the closing line but not exactly it.
- College basketball has fewer moneylines than spreads and totals.
- Pinnacle's team names and game IDs still have to be matched to the lab's games.

## Server setup

The server has 4 CPU cores, 7.6 GB of memory (about 3 GB free) and 125 GB of free disk. That is enough for one capped research job at a time. My runs used a private environment with no credentials, limited to 1.2 GB and 1.5 cores. No new service or subscription is needed.

Worker gaps, the proposed fixes and authentication are in [PERSISTENT_AGENT.md](PERSISTENT_AGENT.md).

## Test results

The full suite ran 127 tests on this branch: `OK (expected failures=19)`. An expected failure is a reproduced defect, not a passing check. When the defect is fixed, the marker must be removed or the run fails.

| File | Tests | Expected failures |
|---|---|---|
| `test_claude_mm_simulator_probes.py` | 17 | 13 |
| `test_claude_controller_probes.py` | 7 | 6 |
| `test_claude_evaluation_stats.py` | 7 | 0 |
| `test_claude_memory_ledger.py` | 3 | 0 |
| `test_claude_game_model.py` | 12 | 0 |
| `test_claude_board.py` | 11 | 0 |

To reproduce the baselines and the spread and total results, put the snapshot CSVs in `data/cache/` and run:

```bash
PYTHONPATH=.:src python research/providers/claude/experiments/2026-12-15-round1-verification/run.py
PYTHONPATH=.:src python research/providers/claude/experiments/2026-12-15-nfl-spreads-totals/run.py
```

The first script was run twice and gave the same results both times.

## Blockers

1. There are no prices for past NBA, NHL or college basketball games. New games are covered; see below.
2. No holdout is sealed by any code path outside the tests. I did not open the holdout directory.
3. Gemini's Round 1 NFL job failed both attempts, so there is no three-way comparison.
4. The Claude worker's own Round 1 files are uncommitted on the server.

## Needs Nick's approval

1. **Decide whether past seasons are worth paying for** in NBA, NHL and college basketball. New games need no purchase.
2. **Approve a holdout range.** I suggest every game from 2026-12-16 onward, because no model has seen those.
3. **Lower the NFL model weight in the paper-trading config,** currently 0.22. The evidence supports a value near zero against the closing line.
4. **Turn on branch protection** for `main` and `deploy/prod`.
5. **Approve the controller fixes** in PERSISTENT_AGENT.md, which touch shared code.
