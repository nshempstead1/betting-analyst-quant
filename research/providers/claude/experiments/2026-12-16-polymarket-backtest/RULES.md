# Rules for the Polymarket backtest

Written and committed before any Polymarket price was compared with a forecast or a result.

**Question.** Would our model have made money on Polymarket US, and does it know anything the Polymarket price does not?

**Forecasts.** The versions now on the board: claude_v2 for NBA and college, claude_v1 for NHL and NFL. Each forecast comes from the same walk-forward fits already scored, so no game was in its own training data. NHL claude_v2 is a named secondary, because it returned +12% at sportsbook opening prices.

**Prices.** Every trade in the exchange's daily Time & Sales files. The files have no bids or asks, so they are estimated, against us:

- Decision time: 60 minutes before the scheduled start.
- Use the last 10 trades in the 2 hours before that. Skip the market if there are fewer than 3.
- Buying price for YES: the highest of those trades, and at least 1¢ above the last one. For NO: 1 minus the lowest, and at least 1¢ worse than the last one.
- Market probability: the midpoint of the highest and lowest of those trades.
- Skip if the highest and lowest are more than 6¢ apart, or if a buying price is outside 2¢ to 98¢.
- Spreads and totals: only the line whose midpoint is nearest 50%.

**Taker bets.** Buy 100 contracts when forecast − price − fee is at least 3¢. Fee 0.0695 × p × (1 − p), without the temporary rebate. At most one bet per game and market type.

**Maker bets.** Bid 1¢ below the last trade when the forecast is at least 3¢ above the bid, and hold until the start. Filled only if at least 100 contracts then trade beyond the bid. "Touched" also counts trades at the bid. No fee.

**Primary, per sport, moneylines only.**

1. Log loss: forecast minus Polymarket midpoint. Below zero means we forecast better.
2. Return on taker bets.

**Secondary.** Spreads and totals; every edge above 0¢, as the tab shows; maker returns on fills against the return if all had filled; the weight the forecast earns beside the Polymarket price; taker bets where the sportsbook closing line also shows an edge. That last one is an upper bound, because the closing line is later than the decision.

Intervals are 95%, resampling whole weeks. Each sport is scored once. Nothing in the model, the tab or these rules is changed after seeing the results.

**Known limits.** These games already helped choose claude_v2 over claude_v1, though not with these prices. The NBA forecasts know who actually missed the game, and the NHL forecasts know the actual starting goalie, which is not always public an hour ahead.
