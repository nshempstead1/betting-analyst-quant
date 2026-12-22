# Independent V4 development results
Lower home-win log loss is better. Numerical differences below are forecast minus reference. Unadjusted paired 95% intervals resample calendar weeks. Model selection, repeated historical use and uncertain source vintages preclude confirmatory inference.

| Sport | Games | Open | Fundamental | Fixed 20% | Adaptive | Online | 150-day decay |
|---|---:|---:|---:|---:|---:|---:|---:|
| NHL | 3,177 | .669810 | .672378 | .669360 | .669667 | .669456 | .669433 |
| NCAAB | 7,067 | .527292 | .538993 | .527794 | .527387 | .527433 | .527475 |
| NBA | 2,929 | .590357 | .607927 | .590311 | .590353 | .590237 | .590181 |
| NFL | 982 | .621592 | .639553 | .621989 | .621799 | .621997 | .621172 |
| NCAAF | 2,323 | .523202 | .557159 | .523535 | .523315 | .523334 | .523436 |

Primary NHL uncertainty gate −.000143 [−.001089, +.000816]. None of the five gates established a gain. Average gate weights on sports information were 21.38% NHL, 12.28% NBA, 2.77% NCAAF, 2.14% NCAAB and 1.52% NFL. These measure fitted reliance and do not establish optimal weights. At one hour the adaptive gate slightly worsened loss in every sport. Full results in [paired scores](reports/scores.csv) and [seasons](reports/seasons.csv).

## Exploratory NHL signal
After inspecting the components, the symmetric five-on-five-only xG correction with .12 gain produced .669004 against .669810 over 3,177 games. Brier .238222 versus .238599. Paired difference −.000806 [−.001392, −.000226]. Week sign-flip p=.00755 before correcting for search. It fails a conservative 12-variant Bonferroni screen even before considering other experiments. It did not clearly improve on the fixed blend, Δ −.000356 [−.001268, +.000540]. It lost to the close, Δ +.002679 [+.000760, +.004688].

Without the latest partial season Δ was −.000264 [−.000751, +.000203]. The latest 535 games alone yielded −.003486 [−.005158, −.002015]. Freezing the coefficient using earlier games still produced −.003027 [−.004438, −.001587] on these same games. The feature choice came after inspecting this period. Re-anchoring at one hour on 316 games yielded −.000133 [−.000592, +.000312]. This is a candidate for future scrutiny. See [sensitivity](reports/hockey.csv), [single signal](reports/five.csv) and [season freezes](reports/static.csv).

## Negative results
- NHL goalie selection mixture worsened loss by .000462 [−.000255, +.001195]. It does not answer whether confirmed starters help.
- All four Kalman modifications and their online combination lost to the default on the 7,067 matched games. Faster drift was worse by .000900 [+.000075, +.001848]. Keep sequential Kalman. Its V3.1 full development score is a different cohort.
- NBA usage redistribution at T−60 improved slightly against openings on 1,004 matched games, Δ −.000460 [−.001527, +.000667]. Against the one-hour midpoint on 222 games it was worse by .000870 [+.000227, +.001649]. Information arriving after open cannot be claimed as opening-time skill.
- NFL passer state improved the fundamental point estimate but worsened opening loss by .000241 [−.000110, +.000595]. Missing confirmed starters and opponent context remain serious limitations.

No evidence of consistent after-cost profitability. This research evaluates prediction only.
