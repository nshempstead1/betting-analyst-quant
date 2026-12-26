# claude_v1 against the market, and the data it needs

## Result

`claude_v1` does not beat the closing moneyline in any sport. ESPN serves past opening and closing odds free, which corrects the earlier statement that NBA, NHL and college prices were missing. Log loss, lower is better:

| Sport | Games | claude_v1 | Closing line | Gap (95% interval) | Weight beside the closing line | Return at opening moneylines |
|---|---|---|---|---|---|---|
| NHL | 3,166 | 0.6682 | 0.6663 | +0.0019 (−0.0008 to +0.0047) | 0.30 (0.01 to 0.58) | +3.7% (−1.2% to +8.4%), 1,418 bets |
| NBA | 2,918 | 0.5973 | 0.5767 | +0.0206 (+0.0120 to +0.0291) | 0.05 (−0.15 to 0.23) | −0.2% (−7.4% to +7.0%), 1,894 bets |
| College basketball | 7,043 | 0.5388 | 0.5231 | +0.0157 (+0.0106 to +0.0214) | −0.13 (−0.27 to −0.00) | −5.6% (−10.6% to −0.7%), 3,318 bets |

- **NHL** is the only encouraging one. The backtest knew the actual starting goalie, which opening prices often did not, so its return is probably flattered.
- **College** bets at opening prices lost money, and the interval excludes zero.
- In every sport, adding `claude_v1` to the closing line gave no out-of-sample gain.
- `nba_v4`, `nhl_v4` and `ncaab_v6` were also worse than the closing line. The v5 and v7 models promoted on 2026-12-16 have not been tested this way.

## Against real Polymarket prices

Tested on past Polymarket US trades, with prices estimated one hour before the start, the model does not beat Polymarket. Taker bets on 3¢ moneyline edges returned −11.1% in NBA and −10.7% in college, both with intervals below zero. NHL (+1.4%) and NFL (−1.5%) are inconclusive. Maker fills in college and NHL were positive but are only leads. See `experiments/2026-12-16-polymarket-backtest/README.md`.

## The live board

Since claude_v3, NBA and college fair prices come from Pinnacle, not our model. See `CLAUDE_V3.md`.

`models/board.py` compares the model with live Polymarket US prices every 15 minutes and shows two edges:

- **Taker:** buy now at the ask, less the 0.0695 API fee before its rebate.
- **Maker:** post a bid one tick under the ask. There is no fee, but it may not fill, and fills are likelier when the price is moving against the bid.

Pinnacle is a check beside each pick, not part of either edge. The board uses public data, no keys and no Odds API credits, and has no order code. It makes no order book calls, because those share a rate limit with live trading.

### Paper maker bids

`models/maker.py` tests whether those bids would have filled. The rules were fixed before any result:

- One 100-contract paper bid per game and market type, at the first maker price shown, held until the start or until the model's edge at that price is gone.
- Fills come from the exchange's public daily file of every trade. "Filled" means at least 100 contracts traded beyond the bid, or at it while it was first in line. "Maybe" means the price was reached but the queue ahead is unknown.
- The comparison that matters is the return on fills against the return if every bid had filled. A lower return on fills means the bids fill when they are wrong.

The bid itself could have changed what traded, and "first in line" assumes nobody bids higher later and takes the trades at that price. No results yet.

## Data sources

| Source | Status | Use |
|---|---|---|
| Polymarket US prices | Working, public | On the board. No trading key needed |
| Pinnacle prices | Working, public | Basis of the fair price |
| The Odds API | Key present, 29 credits left at 14:42 UTC on 2026-12-16 | Not used. A $30 plan has 20,000 credits a month |
| KenPom | One ratings file, no API key | Shown for comparison only. One snapshot cannot be backtested |
| ESPN past odds | New, free | Market benchmark, and the best next model input |
| Who played (ESPN box scores), NFL injury history | Free, reachable, not yet used | Player availability, the likeliest cause of the NBA gap |
| KenPom dated archive | Paid, terms not confirmed at the source | Would allow a fair college backtest |

**Best next step: learn from earlier closing lines**, as the NFL model already does. On older games only:

| Sport | Games | Now | With past lines | Change (95% interval) |
|---|---|---|---|---|
| NBA | 1,193 | 0.6123 | 0.6025 | −0.0098 (−0.0149 to −0.0043) |
| College basketball | 2,989 | 0.5370 | 0.5343 | −0.0026 (−0.0053 to +0.0008) |
| NHL | 1,269 | 0.6580 | 0.6563 | −0.0017 (−0.0051 to +0.0018) |

This became claude_v2, since scored on the later games: see [CLAUDE_V2.md](CLAUDE_V2.md).

ESPN's 2022-23 files for NBA and NHL hold prices in the line fields. The loader rejects them. None of the scored games were affected.
