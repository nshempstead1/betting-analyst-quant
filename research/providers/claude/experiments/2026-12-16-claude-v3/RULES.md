# Rules for claude_v3

Written and committed before claude_v3 was scored on any game from November 2025 on.

## What was wrong (games before November 2025 only)

Walk-forward claude_v2 forecasts against closing sportsbook lines. "Real share" is how much of the gap between the model's margin and the line showed up in the results.

| Sport | Games | Log loss, model / line | Typical gap, points | Real share |
|---|---|---|---|---|
| NBA | 2,075 | 0.5944 / 0.5830 | 2.8 | 0.13 |
| NFL | 842 | 0.6128 / 0.5945 | 2.3 | −0.09 |
| NHL | 2,238 | 0.6570 / 0.6551 | 0.2 | 0.19 |
| College | 3,173 | 0.5523 / 0.5472 | 1.6 | 0.02 |

The model is well calibrated alone, but its disagreements with the line are mostly its own error. Three changes to the model itself (`variants.py`: train only on lines, ratings and roster only, no short-form inputs) improved no sport. All three are rejected.

## The change

`claude_v3 = line + w × (claude_v2 − line)`, in log-odds, one `w` per sport, moneylines. Spreads and totals use w = 0.

- `w` is fitted by log loss on the games above and nothing later.
- It is then shrunk by its own uncertainty: `max(0, w − SE² / w)`, and 0 if w ≤ 0. The standard error comes from resampling whole weeks.
- With no sportsbook price, claude_v3 gives no edge.

## The test, scored once, moneylines from November 2025 on

1. Log loss of claude_v3 against claude_v2, and against the closing line.
2. Taker bets on Polymarket **at the start of the game**, so that the closing line and the Polymarket price are from about the same time. Prices use the rules of the Polymarket backtest, but from the last 10 trades in the final 15 minutes. Bet when claude_v3 − price − fee is above 0. claude_v2 is run on the same prices for comparison.

claude_v3 replaces the number on the tab if its log loss beats claude_v2 with a 95% interval entirely below zero in NBA, college and NHL or NFL, and is worse in none. That is a low bar, because it leans on the line. **Beating claude_v2 is not evidence of a betting edge.** Only the taker result speaks to that, and it must have an interval above zero to count.

## Limits

- These later games already scored claude_v2, and the Polymarket backtest showed it losing there. The change was chosen from older games, but not by someone who had never seen those results.
- The closing lines are from sportsbooks carried by ESPN (nflverse for NFL), not Pinnacle, which the tab uses.
- A sportsbook closing line may be a few minutes newer than the trades it is compared with.
