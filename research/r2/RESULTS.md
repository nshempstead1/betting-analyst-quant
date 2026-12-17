# Round 2: pregame feature diversity (NBA, NCAAB) - results

Research only. Offline walk-forward on the immutable DEV snapshot `snapshot_2026-12-15` (final holdout untouched),
unchanged `model_lab.evaluate_config_walk_forward`, 6 refits, 45% warm-up, 500 MC sims, one thread-capped run at a
time behind the shared eval lock. No network, secrets, orders or serving-module edits.

Full numeric tables: [`TABLES.md`](TABLES.md) (generated from `results/*.json` by `make_report.py`).
Challenger configs (base config + new columns only; nothing overwritten): `configs/challengers/r2/`.
Reproduce: `research/r2/run_r2_ab.py` (usage in its docstring).

## Headline

**The new features did not produce a measurable improvement.** Every paired 95% interval on ML log loss and Brier
includes zero, for every family, on all four base models. Bundling all five families (30 columns for NBA, 36 for NCAAB, which also gets the FT-rate columns) was slightly *worse*
on log loss and Brier in all four bases (+0.0003 to +0.0007), the usual symptom of adding noisy columns to a heavily
regularised stack. Margin and total MAE moved by at most ~0.05 points; prediction-interval coverage is unchanged.

Against closing lines (below) the live NBA model trails by 0.022 log loss and the live NCAAB model by 0.004; no feature family closes either gap.

Determinism control (same features, new config name) gives exactly 0.00000 difference, so the differences above are real
measurements, not run-to-run noise - they are simply small relative to the sampling error of ~3k (NBA) / ~7k (NCAAB) games.

## What moved, what did not (single-family ablations on the live base, `nba_v6` / `ncaab_v8`)

Weak, non-significant leads (treat as hypotheses; picking the best of six variants on one split carries selection bias):

- NBA **P** (pace x efficiency-volatility): dLL -0.00019 [-0.00047, +0.00011], P(better) 0.89.
- NBA **V** (scoring variance): dLL -0.00027 [-0.00104, +0.00048], P(better) 0.75.
- NCAAB **D** (decayed rest/density x pace): dLL -0.00015 [-0.00057, +0.00026], P(better) 0.75.
- NBA **T** (tempo clash): dLL -0.00011 [-0.00061, +0.00038], P(better) 0.67 - indistinguishable from zero.

Did not help:

- NBA **D** fatigue decay: +0.00031 (P(better) 0.16). NCAAB **V**, **P**: +0.0003/+0.0004. NCAAB **T**: +0.0001.
- NBA **F** and NCAAB **F** (FT-rate / 3PA mismatch): ~0 on log loss; NCAAB F lowers ECE (0.0210 -> 0.0191) but that is within noise.
- **Margin MAE / total MAE**: no family moved either by a practically meaningful amount (<= 0.05 pts), and interval coverage stayed at ~50%/~90%.

## Why so little

1. The incumbents already contain the main signal these features try to re-express (ridge ratings, Elo, ortg/drtg, pace,
   pace x ortg interactions, 3PA/FT-rate sums, back-to-back fatigue).
2. **Variance features cannot improve a mean predictor.** Scoring variance matters for the *width* of the margin/total
   distribution (win probability and over/under tails), not for its centre. That idea was tested directly (see the
   variance-scaling tail test below): it gave no benefit and was worse on held-out games when it was switched on.
3. Per-team rolling std from ~20 games is noisy.
4. Data limits: no arena geography (so no real travel distance; `r2_road_streak_away` is only a proxy), and the NBA
   snapshot has no per-game free-throw/3PA allowed (so the opponent-adjusted FT-rate feature exists for NCAAB only).

## Closing-line benchmark (added after fetching ESPN's public closing-line history)

Full tables: [`MARKET.md`](MARKET.md). Closing lines are used only to *score* predictions (and, as the evaluator is built,
to fit the spread/total cover temperature on earlier folds); they are never model features, and attaching them leaves the
win-probability / margin / total models bit-identical (base ML log loss unchanged to the 5th decimal).

| | NBA `nba_v6` (2,918 OOS games) | NCAAB `ncaab_v8` (7,353 OOS games) |
|---|---:|---:|
| ML log loss: model / closing line | 0.59953 / 0.57715 | 0.52797 / 0.52438 |
| gap to the close | **+0.0224** | **+0.0036** |
| Brier skill vs market | -0.0467 | -0.0128 |
| margin MAE: model / closing spread | 11.13 / 10.71 | 9.51 / 8.96 |
| total MAE: model / closing total | 14.98 / 14.33 | 13.81 / 13.29 |
| spread-cover log loss (coin flip = 0.6931) | 0.6945 | 0.6941 |
| total-over log loss | 0.6957 | 0.6939 |

- **Neither live model beats the closing line.** NBA trails it by a wide margin; NCAAB is close on the moneyline but still behind.
- **The model's disagreement with the line carries no demonstrated information** about which side covers or goes over
  (cover/over log loss at or slightly above a coin flip), in every variant tested.
- None of the new feature families changes any market metric by more than ~0.0004 (cover/over log loss) or ~0.001 (Brier skill).

## Does the model know anything the closing line does not? (the long-term-edge test)

Full tables: [`MARKET_INFO.md`](MARKET_INFO.md). Blend weight and scale factor are chosen on the first half of the out-of-sample period and
scored on the second half (paired bootstrap), so a positive result cannot come from selection. Validated on synthetic worlds with known answers
(`tests/test_r2_market_info.py`): it reports "nothing" when the model is noise around an informed market and finds the information when it is real.

- **Moneyline blend** (`logit(p) = a*logit(model) + (1-a)*logit(close)`): the first half chose a = 0.05 for `nba_v6` and a = 0.00 for `nba_v4`, `ncaab_v8`
  and `ncaab_v6`, i.e. the closing line gets all the weight. Held-out, the blend is no better than the close alone (NBA +0.0003 [-0.0002, +0.0008]),
  while the model alone is worse than the close by +0.024 (NBA) and +0.019 (NCAAB), intervals well above zero.
- **Margin and total** (`close + k*(model - close)`): k is between -0.11 and +0.01 for margin in every model and the held-out MAE is unchanged to the second decimal; for NBA totals the best adjustment improves MAE by 0.02 points
  with an interval that includes zero.
- **Where the gap sits:** it is significantly positive in *every* segment (favourite strength, home/away side, total line, back-to-backs, rotation-impact
  proxy, history length), not concentrated in one fixable niche. NBA games with a high missing-player proxy are only modestly worse than low-impact ones
  (+0.0255 vs +0.0177, overlapping intervals); back-to-backs show no difference (+0.0221 vs +0.0221). NCAAB is worse on neutral sites (+0.0367 vs +0.0226)
  and for teams with a short history in the dataset (+0.0396). NB: "history length" counts prior games over every season in the dataset, not progress within a season.

Conclusion: on these data the live models carry no demonstrated information beyond the closing line, and the shortfall is broad. A long-term edge would have to come
from something the market does not price (or prices late), which has to be shown on the held-out/forward data with the same test before it is believed.

## Variance-scaling tail test (the "asymmetric variance for tail calibration" idea, tested directly)

Using the base model's own OOS predictions, each game's uncertainty was rescaled by its pregame scoring-variance estimate
(`r2_sigma_margin_hat` / `r2_sigma_total_hat`) with strength gamma chosen on the first half of the OOS period and scored on the second.

- No benefit anywhere. In 4 of 6 cases the first half picked gamma = 0 (no scaling).
- Where it did pick a non-zero gamma it was **worse on the held-out half**: NBA win probability +0.0017 [+0.0003, +0.0032], NCAAB spread cover +0.0040 [+0.0021, +0.0062].
- So a game-level variance estimate from ~20 prior games does not improve tail calibration; changing the simulator's sigma is not supported by the data and was not attempted.

Data handling: the closing lines came from ESPN's public odds API using the downloader on `research/claude/initial-assessment`
(`research/providers/claude/evaluation/espn_odds.py`), reviewed first and run from a scratch copy. Raw odds are stored outside the repo and
are not committed; this repo holds only aggregate metrics (`results/`) and the join/scoring code (`market_join.py`, `sigma_test.py`).
The join validates every line because ESPN sometimes stores odds prices (e.g. -110) in the line fields and leaves older close snapshots null:
it prefers a plausible close snapshot (NBA 4,073 games, NCAAB 12,937), falls back to plausible top-level numbers (NBA 1,230, NCAAB 2), else no line
(coverage NBA 100%, NCAAB 96.1%), and verifies the spread sign from its correlation with the margin.

## Remaining limits

- Dev snapshot only (final holdout untouched); one split, so the family ablations are hypotheses, not findings.
- In the lab, `nba_v6` runs with 50 of its 56 listed features: `tz_shift_edge_home`, `away_road_trip_len`,
  `sd_ortg_ridge_net_diff`, `cur_ortg_ridge_net_diff`, `sd_pace_x_ortg_margin`, `pace_ridge_expected` are absent from the
  snapshot (they are added at live-build time), and 2 of its 18 total-features. The lab `nba_v6` is therefore not exactly the live model.
- No arena geography, so no true travel distance (`r2_road_streak_away` is a proxy); the NBA snapshot has no per-game FT/3PA allowed, so the
  opponent-adjusted FT-rate feature exists for NCAAB only.

## Leakage controls (tests/test_r2_features.py, all passing)

- Deleting every game after a date leaves all earlier rows' features **bit-for-bit identical** (real NBA and NCAAB snapshots, two cut dates each, plus synthetic).
- Overwriting a game's own scores/pace/FT-rate does not change that game's own features.
- A team playing twice on one date does not see the other game (NCAAB has two such cases).
- Hand-built schedule checks the 7-day density and road/home-stand streak counters.
- The existing EWMA columns used as inputs were checked to be pregame (correlation with the game's own score is far below that with the next game's: NBA 0.23 vs 0.50, NCAAB 0.35 vs 0.61).

## Suggested next steps (none done)

1. Stop adding box-score-derived features to these models: five families, a variance tail test, and the existing ridge/Elo/ortg/pace/EWMA set all land within noise of each other.
   The remaining gap to the close (large in NBA) points to information the market has and the dataset lacks (injury/lineup news, rest-of-roster changes, late line moves).
2. If any family is revisited, choose the 3-4 best single columns on the warm-up window only and confirm on the untouched tail and the forward tape (selection bias applies to the leads above).
3. The live pipeline (`stage3_ingest`, `pm_us_paper`) computes none of the `r2_*` columns; promoting anything needs that wiring plus a freeze/PR review.
