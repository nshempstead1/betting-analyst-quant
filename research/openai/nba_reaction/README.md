# NBA injury reports, replacement minutes and prices

18 December 2026 · retrospective development research · no reliable net advantage

We matched 1,332 injury or illness status changes in 846 games to settled home-win markets, excluding one unmatched game. The earlier sample includes 663 games from April 2025 through April 2026. The 183 later games run from October 20 through December 14, 2026. These are available subsets, with gaps including the 2026 postseason. The later season was excluded from coefficient fitting but overlaps prior exploratory research. This is not an independent confirmation sample.

## Did speed help?

The event is the first report per game, 10 minutes to 24 hours before scheduled tip, changing an explicitly listed Available, Probable, Questionable or Doubtful player to Out for injury or illness. Aggregate simultaneous changes. The report timestamp may lag team announcements or precede public delivery. We cannot time the first public disclosure.

| Delay | Later games with net absence | Net ROI | Same 62 games | Same games with 3¢ slippage |
|---|---:|---:|---:|---:|
| 1 minute |172|−7.10%|+1.25%|−2.24%|
| 5 minutes |168|−7.24%|+1.25%|−2.24%|
| 15 minutes |139|−4.63%|+1.31%|−2.21%|
| 30 minutes |122|−2.49%|+1.34%|−2.24%|
| 60 minutes |77|+1.33%|+1.04%|−2.52%|

The broad rule selects the team with fewer new absences. The changing sample makes waiting look better. The matched sample requires quotes at every measured offset, including one hour before and after the report. This uses future availability for diagnostic comparison only. In those 62 games, 85.5% of midpoints were unchanged after one minute and 64.5% after one hour relative to one minute before publication. Average movement toward the less affected side was −0.14¢ after one minute and +0.01¢ after an hour. In 192 earlier matched games it was +0.05¢ and +0.17¢. There is no stable adjustment window. Midpoint changes are descriptive and can reflect other information.

The strongest plausible later result for rotation players was +5.52% at 60 minutes in 36 games, with a rough 95% weekly interval of −20.4% to +31.4%. The same rule lost 5.60% at one minute. This differs from the prior hourly scan in timing, injury-only filtering and use of team games for minutes. No later rule survived multiple testing.

## Models

* **Rotation.** Estimate each player's minutes from up to ten strictly earlier non-preseason team dates, counting missed games as zero. Exclude known Out players and redistribute 240 minutes with a 42-minute cap, weighting spare capacity by the square root of recent minutes. Scale recent point, rebound and assist rates by projected minutes. This roster proxy can miss new signings or retain departed players. It assumes no overtime and does not infer confirmed starters. Grade only historical rotation candidates, once per team and player at their first eligible update.
* **Replacement impact.** Compare the rotation with and without newly unavailable players. Estimate lost box-score game value using prior per-minute game score shrunk toward 0.30 with 80 prior minutes, subtract the incremental substitutes' weighted rate and scale by baseline minutes. Assumed prior availability weights are 0.15, 0.50, 0.85 and 1.00 from Doubtful through Available. The regular rule counts those averaging at least 20 minutes. The replacement rule follows net lost value. It returned −4.36% to −0.99% at the one- and 60-minute endpoints and lost at every later delay.
* **Reaction.** Fit ridge regression on 430 earlier games with complete inputs to predict the 15-minute home midpoint change from signed absence count, regular count, weighted minutes and replacement impact. Add the change to the pre-report midpoint. Later mean absolute error was 0.490¢ versus 0.418¢ for predicting no change on 134 games. Positive after-cost signals at 1, 5 and 15 minutes covered only 3, 4 and 3 later games. A separate regularized game-outcome model offsets the pre-report log odds using the same inputs. It lost at every later delay. Both models require estimated advantage over modeled cost. The simpler directional controls do not.
* **Player results.** Across 3,059 later candidate forecasts, minutes MAE improved from 7.565 to 7.371. Points worsened from 4.620 to 4.689, rebounds from 1.835 to 1.874 and assists from 1.232 to 1.259. These are player forecast errors, not prop returns.

## Prices and uncertainty

[Historical Kalshi candles](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks) from 2025-04-16 22:15 to 2026-12-15 01:45 UTC. Use exact minute YES ask close for home, one minus YES bid close for away, positive spread at most 10¢, at least five minutes before tip. No live bestAsk or bestBid check. One contract per eligible game per rule. Add 1¢ adverse movement or 3¢ for stress, then a [fee scenario](https://kalshi.com/docs/kalshi-fee-schedule.pdf) of 7% of p(1−p) rounded up to a cent. No guarantee of depth, execution or historical fee tier. No orders. ROI equals payouts divided by cost minus one. Raw includes spread alone. Weekly cluster t intervals are approximate, particularly with nine later weeks. One-sided p values are adjusted across 60 rule, delay and period combinations. Active count additionally requires positive minute volume. Avoid pooling overlapping rules.

[Returns](returns.csv) · [Matched games](paired.csv) · [Price response](response.csv) · [Reaction errors](accuracy.csv) · [Player errors](errors.csv)

## Replay

Use a private research directory directly below the [price audit](../efficiency_scan/README.md) scratch directory. Keep live trading off and respect the lab lock and STOP flag. Supply archived NBA player_game_logs, games and injury_report parquet for season ending 2025 with the year appended to each filename, from the same [NBA archive](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md) as the parent inputs. Parent files include games.csv, the 2026 and 2027 parquet files and exchange/NBAGAME.json. Run history.py and schedule.py for historical contracts and ESPN schedules, events.py, candles.py for minute data, rotation.py and study.py. Reuse frozen snapshots because archive boundaries move. Public data requests can be retried before scoring. Verify with unittest discovery on test_reaction.py. Only aggregates are distributed.
