# Market movement and matchup study

The Dec 21, 2026 research build compares forecasts on matched games. It does not submit orders or change the live model. All returns are estimates. No after-fee advantage was established.

## Historical Kalshi simulation

Minute bars were available for 6,354 of 6,356 archived lines. Filtering for a valid two-sided quote within five minutes of the decision and at most 8¢ wide left 5,270 lines across 2,149 games. There were 1,971 matching Polymarket US observations. Coverage depends on the previously sampled ladder, settled results and earlier quote availability.

Each market type gets a separate model across five sports with sport indicators and price interactions. The movement model uses 5, 15 and 30 minute changes, trading volume, volatility, quote updates and cross-venue prices where available. Matchups use prior worker and hybrid predictions, Elo, rest, experience, expected margin or total, and sport-specific quarterback, goalie or rotation features where available. Inputs missing in a sport are mean-imputed in the training window. Combined fits a penalized logistic adjustment to the market log odds. Trees fit probability residuals. Agreement uses the median of the two forecasts and the market. US trades uses the last matched print or the market midpoint if unavailable.

Fit through Nov 12 for Nov 15–30, then through Nov 28 for Dec 1–14. All dates in 2026. The evaluation periods were seen in other historical studies. They are exploratory. Lines are selected at 60 minutes pregame, with a 2¢ threshold after gross fees and a 12–88¢ price range. Estimate one purchase at the following minute's offer up to 1¢ worse. If no such offer is observed, no purchase is counted. Size unknown. Each purchase is limited to $25 including modeled fees. Stress adds 2¢ to priced purchases. Intervals resample game dates, with no multiple-test correction. Negative Brier difference favors the forecast. A missing return means no priced signals.

## Separate sportsbook reference

Compare the latest saved pregame Codex predictions and Polymarket US offers from Dec 17–21 to open two-way Pinnacle prices with matching teams, market, exact line, start within 15 minutes and timestamps no more than 35 minutes before the prediction check. Normalize implied probabilities to sum to one. College football had no qualifying matches. Estimated returns use a 2¢ after-fee hurdle and $25 budget at displayed prices, with no fill evidence. Of 531 lines, the blend of 80% Pinnacle and 20% Codex selected 11. Estimated ROI was +10.61%, +6.02% with 2¢ worse prices and −5.31% without its best game. Original Codex selected 262 and returned −3.10%.

The separate Arena forward collector now saves earlier public books at 180, 120, 90, 75 and 65 minutes where available. It records the same blend only on fresh matched sportsbook inputs, using the Arena's current Codex prediction. The existing two-book checks still apply. Forward bands measure gross forecast minus offer, so they differ from the historical after-fee signal threshold.

## Reproduction

Use the isolated study directory and frozen inputs for the previous game-line study. Run collect.py with a bars subdirectory for public quote downloads. Near the venue archive cutoff some settled games require the recent batch endpoint. Then run features.py and train.py under the research lock. Run sharp.py with access to the dated research tape, comparison history, results cache and project normalization module. Replays on changing source data may differ. Only aggregates are served. The summary files contain the two historical windows and the separate reference comparison.
