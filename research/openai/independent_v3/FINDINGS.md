# What the historical tests support
2026-12-22 UTC. Lower log loss is better. Reported differences are model minus reference with 95% paired calendar-week intervals, 3,000 draws. Development sets have been studied repeatedly. Differences are descriptive and unadjusted for selection.

| Sport | Paired games | Opening | Sports only | Informed | Residual | Informed difference [95%] |
|---|---:|---:|---:|---:|---:|---:|
| NHL | 3,177 | .669810 | .672378 | .669360 | .669643 | −.000450 [−.001176, .000241] |
| NBA | 2,929 | .590357 | .607927 | .590311 | .590488 | −.000046 [−.001531, .001466] |
| NCAAB | 7,067 | .527292 | .546556 | .528089 | .527391 | +.000797 [−.000018, .001589] |
| NCAAF | 2,323 | .523202 | .557159 | .523535 | .523791 | +.000333 [−.002239, .002872] |

NHL informed was worse than the close by .003035 [.001000, .005222]. None of the four opening tests resolves a gain. NFL had 1,044 graded non-tie moneylines and no openings. Its sports-only loss .640542 exceeded closing .605939 by .034603 [.021815, .047151]. See opening.csv for exact matched cohorts. No execution or profit claim.

## What changed the forecast
The full sports model beat the slow graph in every sport. NHL moved by −.00630 [−.00969, −.00266]. Multi-speed scores alone nearly matched the slow graph. Adding xG, shots and innovation features as a group helped. Causal attribution to one feature is unwarranted. In NFL the simple Elo baseline .63750 was stronger than full .64054. The adaptive two-rate gate increased loss in all sports, with all intervals spanning zero. The previous 12-game feature blocks and goalie mixture also increased point losses. Keep those negative results.

NCAAB on 7,412 games demonstrates a benchmarking hazard. Held fixed for each outer block, the earlier Kalman scored .53021. Replaying its actual pre-update predictions with daily assimilation and temperature fitted only to prior dates yielded .51638. Full scored .52284, worse by .00646 [.00389, .00931]. Do not replace sequential Kalman. Opening coverage selects a different 7,067-game cohort.

## Uncertainty and lines
Nominal 90% full-game margin intervals covered 92.0–96.8% and total intervals 91.5–93.0%. Discreteness and excessive width matter. In NHL the high volatility quartile had margin MAE 2.07, low 2.17. This diagnostic fails as a simple reliability screen. Injury timing and source revision uncertainty remain unquantified.

The exploratory one-hour market residual improved point loss slightly for NHL, NCAAB and NCAAF, with every interval spanning zero. It worsened total probability loss in every sport. Spread differences varied. These are historical threshold estimates, never execution metrics. See reports/lines.csv. No order book or live quotes were queried for this research.
