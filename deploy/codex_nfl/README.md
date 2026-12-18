# NFL moneyline study · December 18, 2026

The 60% Codex and 40% form challenger is under forward evaluation. No model has demonstrated consistent after-cost profitability. All historical comparisons are exploratory and use partially overlapping games. A betting signal requires a two-cent estimated advantage after fees at decision time. Each priced signal uses one contract paying one dollar on a win.

|Source|Season|Priced blend signals|Estimated ROI|3¢ stress|
|---|---|---:|---:|---:|
|Kalshi quotes|2025|138|+3.52%|−3.70%|
|Kalshi quotes|2026|111|+14.50%|+6.75%|
|Polymarket US trades|2025|58|+7.92%|+2.73%|
|Polymarket US trades|2026|118|+12.02%|+6.91%|

Kalshi combined ROI was +8.48% with a weekly bootstrap interval of −3.55% to +20.19%. Original Codex returned +5.64%. On Polymarket US trade proxies the blend returned +10.72% versus +11.10% for Codex. The blend lost 1.54% across the available sportsbook sample. On Kalshi the blend's Brier score was 0.0031 worse than the midpoint. Bootstrap intervals do not adjust for searching multiple models.

## Historical scope

- [nflverse games](https://github.com/nflverse/nfldata/blob/master/data/games.csv) provides the schedule, results and American odds. Snapshot SHA-256 is 32e68c583d3dd698d0497e048ea96c36b1f48c0f97f465b92ab3ddf9ae050ea2. Team ratings start in 1999. A total of 5,488 untied games have paired odds from 2006 through December 14, 2026. Some seasons are partial. The sportsbook margin is included. Times, book depth and ability to buy are unverified. No exchange fee is added to sportsbook prices.
- The original frozen Codex forecast starts in September 2023, covering 1,044 sportsbook games. Older seasons test the schedule-based challengers only. Form estimates away win probability using rolling Elo, adjusted margins, short and long form, rest and divisional effects. Weights fit on up to ten preceding seasons. Ratings update after all games on a date and regress toward average between seasons. Agreement uses the median of Codex, form and market. Market correction estimates a penalized deviation from no-vig sportsbook odds using previous seasons starting with five years of training.
- [Kalshi historical candles](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks) and recent candles yielded 484 eligible games. We matched 487 by date, team and settlement, obtained minute bars for 485 and used valid 60-minute quotes with spreads up to 10¢. Use home YES ask and one minus YES bid for away. Estimate entry one minute later. Gross [Kalshi fees](https://kalshi.com/docs/kalshi-fee-schedule.pdf) use 7% × price × (1 − price), rounded up to cents. Depth is unavailable. A displayed quote does not establish a fill.
- Polymarket US uses the earlier 317-game trade sample. Decision and entry windows are 60–90 and 15–45 minutes before start. Use 1¢ slippage and a gross [API fee](https://docs.polymarket.us/fees.md) rate of 6.95%. Stress uses 3¢ in place of 1¢. Missing subsequent prices are excluded from ROI. All windows use UTC. Historical rates are scenarios. Season labels use NFL seasons including playoffs.
- To reproduce in an isolated study directory, supply schedule.csv, ../current/NFL.csv and ../refreshed.parquet from the previous game-line study. Use archived bars and links.json or collect.py for a fresh public download with a bars directory. Run models.py, evaluate.py and pm.py in order under the research lock. Upstream revisions can change results. The dashboard reads summary.json from the combined all.csv.

## Forward validation

The two read-only timers record public NFL books and update schedule forecasts. Capture every half hour and every minute in the two hours before kickoff. Require a fresh model, quotes no more than two minutes old, and at least one contract displayed on the chosen side at both checks near 60 and 59 minutes before kickoff. Grade the latter offer with estimated gross fees. No orders are sent. A daily 10:05 UTC refresh records settled results and updates the form forecast. Zero graded picks means there is no forward return estimate. Protect the private quote archive. Only summary metrics are exposed by the dashboard.
