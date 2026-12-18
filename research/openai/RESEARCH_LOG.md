# Independent quantitative audit • December 17, 2026

**Development finding.** The new dynamic ratings materially improve on V8. The empirical residual model has the best observed individual log loss. There is no demonstrated advantage against the closing market. No promotion or order action.

## Moneyline leaderboard

Matched NCAAB games from November 9, 2025 through December 14, 2026. Lower losses are better. Deltas compare with the same V8 games. Intervals use 3,000 paired calendar-week bootstrap draws. No adjustment for repeated experiments or model selection. The confidence intervals are descriptive.

| Model | Games | Log loss | Brier | ECE | Log loss delta vs V8, 95% interval |
|---|---:|---:|---:|---:|---|
| Dynamic empirical v3 | 7353 | .52146 | .17779 | .01141 | −.00674 [−.01005, −.00341] |
| Dynamic Gaussian v3 | 7353 | .52156 | .17780 | .01129 | −.00663 [−.00992, −.00335] |
| Dynamic possessions v3 | 7353 | .52384 | .17821 | .01989 | −.00435 [−.00777, −.00089] |
| Existing ncaab_v8 | 7353 | .52819 | .18005 | .02372 | Reference |
| Claude Round 1 worker | 7353 | .52859 | .18009 | .02397 | +.00040, includes zero |
| Gemini config-only worker | 7353 | .53006 | .18043 | .02297 | +.00186 [.00121, .00254] |
| Initial possessions v1 | 7353 | .53489 | .18246 | .01346 | +.00670 [.00312, .01072] |
| Elo | 7353 | .54433 | .18523 | .01730 | +.01614 [.01324, .01921] |
| Historical home rate | 7353 | .65019 | .22881 | .00456 | +.12200 [.11203, .13210] |

![Reliability diagram](reports/reliability.svg)

The historical baseline illustrates why calibration alone is insufficient. V3 simulation calibration intercept −.008, slope 1.180 indicates forecasts too compressed on average. The home favorite forecast was 71.45% versus 74.60% observed. Home underdogs were 39.62% versus 35.18%. Large spreads (at least 10 points) had a 3.84 pp home underprediction. Neutral courts averaged 55.55% versus 55.64%. See [monthly, seasonal, conference and probability slices](reports/slices.csv). Conference membership is a proxy. Ranked status, liquidity, injury news and lead time were unavailable.

## What changed

The first forecast was saved before matching to other predictions. After reviewing v1, v2 added a dynamic filter and extra features. V2 simulation scored .52377, with .52168 for Gaussian. Two pairs of rating differences were numerically redundant. Removing the duplicates in v3 preserved the gain. With the same expanded inputs but the four filter terms removed, Gaussian loss rose to .53337. The filter difference was −.01181 [−.01702, −.00692]. Current and longer-run offensive strength differences remain correlated at .973. Treat coefficients cautiously. Changing outcomes from November 25, 2026 forward left 12,704 dynamic state rows through that date unchanged. The shared reconstruction separately reported 92 inputs passing a 59-game date perturbation. Neither check establishes exact feed publication times.

## Distribution and market tests

| Target | MAE | RMSE | CRPS | 90% coverage | Mean width |
|---|---:|---:|---:|---:|---:|
| Home margin | 9.374 | 11.946 | 6.696 | 93.85% | 43.67 |
| Total | 13.723 | 17.352 | 9.723 | 90.38% | 56.22 |

Ridge means alone had MAE 9.340 and 13.663. Margin intervals are wide. Closing-handicap cover loss was .70912 on 7,311 games and over loss .70834 on 7,313. Both trailed a .69315 constant half-probability diagnostic. The diagnostic is not an observed quote. No pushes occurred on the matched line samples. Verify whole-number coverage before extrapolating.

On 7,043 common no-vig closing references, closing loss was .52310, empirical .54243, simulation .54455 and V8 .54916. Closing prices are available only retrospectively. No contemporaneous paired consensus, timestamped depth or fills were established. Opening comparisons, residual trading signals, CLV, cost-adjusted ROI and drawdown remain unscored.

After one third of dates for stacker warmup, six chronological updates scored 4,849 games. V8 .54080, equal .53927, simplex .53776, logistic .53646, predictive-likelihood averaging .53847 and 60-day half-life averaging .53877. These combine V8, Claude, Gemini and possession forecasts. Residual correlations with the simulation exceeded .990. The BMA proxy uses uniform priors and cumulative out-of-fold likelihood. Adding the close retrospectively on 4,686 games gave logistic .53908 versus close .53897, delta +.00011 [−.00074, .00096]. The last simplex assigned 97% to close. No reliable incremental signal.

## Code review and scope

- Reviewed AGENTS.md, README, the Quant V2 plan, Quant Lab contracts, prior reports, incumbent configs and future-feature tests at primary base 4f74d1f. The README and agent examples describe older defaults. The V8 SHA-256 is 86940aa376ed17fabaf3d7188d3bb2cd18ffb4389badf006284b032c0da00814. The config's 7,372-game narrative differs from this frozen 7,353-game cohort.
- stage3_ingest shifts by row. ncaab_data updates ratings after each row. model_lab uses index splits including inner TimeSeriesSplit. These permit same-date contamination when only dates are known. The frozen Round 3 inputs use deferred updates and date-grouped refits. The first test day straddled the 45% warmup. V1 exported two extra rows, excluded before scoring. V2 and v3 export the exact matched IDs.
- stage5_sim uses continuous pace-scaled scores, rounding, floors, a capped OT loop and a forced final tiebreak. Those choices impose tails and correlation. pm_us_paper can add external anchors and market adjustments absent from model_lab. backtest_runner reports different benchmark coverage. These results concern the frozen sports model, not the serving pipeline.
- Claude repository main e251db6 was readable through the connector. Its README describes NFL overrides. The matched worker configurations share the Quant Lab evaluator. No claim is made that these represent the latest standalone Claude or Antigravity systems. [Other sports](reports/archived.csv) are rechecked archived worker results only.
- Eight seeded symmetric fixtures per simulation count yielded probability RMSE .00821, .00436 and .00245 at 1k, 10k and 100k. Observed runtime 7.74, 64.91 and 555.73 ms per game on a shared host. Eight seeds are insufficient to estimate subtle bias. For 1,500 independent draws worst-case SE is 1.29 pp.
- [Full metrics](reports/results.csv), [weights](reports/stack_weights.csv), [correlations](reports/correlation.csv), [input hashes](reports/sources.json). Only aggregate diagnostics are published. No holdout access or live price check.

## Follow-up

[Possession efficiency and timestamped market tests](market/README.md) extend the original comparison. V5 improved sports-only log loss to .52031. The one-hour exchange price remained more accurate. Confirmed availability coverage remains incomplete.

[Five-sport price and availability audit](efficiency_scan/README.md) evaluates market rules after modeled costs. No strategy qualified.

[NBA report-time replay](nba_reaction/README.md) extends the availability screen to 846 games. Replacement minutes improved slightly. The later sample did not confirm a reliable net advantage.
