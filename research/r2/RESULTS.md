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
   distribution (win probability and over/under tails), which in `model_lab` comes from the Monte Carlo sigma, not from
   the feature set. Testing that properly needs the simulator to consume `r2_sigma_margin_hat` / `r2_sigma_total_hat`,
   which means editing frozen serving code - not done here.
3. Per-team rolling std from ~20 games is noisy.
4. Data limits: no arena geography (so no real travel distance; `r2_road_streak_away` is only a proxy), and the NBA
   snapshot has no per-game free-throw/3PA allowed (so the opponent-adjusted FT-rate feature exists for NCAAB only).

## What could not be measured

- `spread_ats_ll`, `total_ou_ll`, `brier_skill_vs_market` are **null for NBA and NCAAB**: the dev snapshots contain no
  closing lines for these sports and the server holds only today's odds. Historical ESPN odds would have to be downloaded
  (public API) and kept out of the repo; not done without approval. So "beats the closing line" is untested here.
- In the lab, `nba_v6` runs with 50 of its 56 listed features: `tz_shift_edge_home`, `away_road_trip_len`,
  `sd_ortg_ridge_net_diff`, `cur_ortg_ridge_net_diff`, `sd_pace_x_ortg_margin`, `pace_ridge_expected` are absent from the
  snapshot (they are added at live-build time), and 2 of its 18 total-features. The lab `nba_v6` is therefore not exactly the live model.

## Leakage controls (tests/test_r2_features.py, all passing)

- Deleting every game after a date leaves all earlier rows' features **bit-for-bit identical** (real NBA and NCAAB snapshots, two cut dates each, plus synthetic).
- Overwriting a game's own scores/pace/FT-rate does not change that game's own features.
- A team playing twice on one date does not see the other game (NCAAB has two such cases).
- Hand-built schedule checks the 7-day density and road/home-stand streak counters.
- The existing EWMA columns used as inputs were checked to be pregame (correlation with the game's own score is far below that with the next game's: NBA 0.23 vs 0.50, NCAAB 0.35 vs 0.61).

## Suggested next steps (none done)

1. Feed the variance features into the simulator's sigma (frozen-module change, needs sign-off) and re-test ML calibration and total/margin intervals.
2. Authorise a one-off download of ESPN historical closing lines (kept local, never committed) so the spread/total/market-skill metrics can be computed.
3. Replace family dumps with the 3-4 best single columns chosen on the warm-up window only, then confirm on the untouched tail and the forward tape.
4. The live pipeline (`stage3_ingest`, `pm_us_paper`) does not compute any `r2_*` column; promoting any of this needs that wiring plus a freeze/PR review.
