# The model against real Polymarket prices

**The model does not beat Polymarket.** Its moneyline forecasts are measurably worse than the Polymarket price in NBA, college and NHL (claude_v1), and not distinguishable from it in NFL. Taker bets on its 3¢ edges lost about 11% in NBA and college.

The rules were committed in `113b22b`, before any price was compared with a forecast or result. Prices are estimated from trades one hour before the start, because the files hold no bids or asks.

## Moneylines (primary)

| Sport | Version | Games | Log loss, model / Polymarket | Difference (95% interval) | Taker bets | Return (95% interval) |
|---|---|---|---|---|---|---|
| NBA | claude_v2 | 1,314 | 0.5992 / 0.5817 | +0.0175 (+0.0109 to +0.0241) | 471 | −11.1% (−17.7 to −4.0) |
| College | claude_v2 | 4,267 | 0.5657 / 0.5579 | +0.0078 (+0.0029 to +0.0132) | 863 | −10.7% (−16.7 to −4.9) |
| NHL | claude_v1 | 1,213 | 0.6659 / 0.6622 | +0.0037 (+0.0003 to +0.0070) | 247 | +1.4% (−9.0 to +12.4) |
| NFL | claude_v1 | 314 | 0.6165 / 0.6100 | +0.0065 (−0.0082 to +0.0207) | 104 | −1.5% (−26.5 to +21.2) |

A positive difference means the model is worse. In no sport is the weight the model earns beside the Polymarket price distinguishable from zero.

## Secondary

- **Spreads and totals** (3¢ taker bets): NBA −14.6% and −16.5%, college −8.9% and −7.6%, NFL totals −31.0%, all with intervals below zero. NFL spreads and both NHL types are inconclusive.
- **Every edge above 0¢**, as the tab shows: NBA −10.4%, college −5.5%, NHL −6.4%, all below zero. NFL +3.7% (−8.4 to +16.3).
- **Line agreement did not rescue the bets.** Where the sportsbook closing line also showed an edge: NBA −5.0% on 34 bets, college −8.3% on 97. Both intervals include zero. The tab uses Pinnacle's current price, which this does not test.
- **Maker moneyline fills:** college +6.3% (+0.1 to +12.7, 543 fills), NHL claude_v1 +17.9% (+3.3 to +34.6, 115), NBA −7.3% (−17.4 to +3.1, 251), NFL +19.2% (−12.0 to +55.5, 50). These are two positives among many secondary comparisons, with estimated prices and fills. They are leads, not evidence.
- **NHL claude_v2**, the named secondary: level with Polymarket on log loss (+0.0002), and +27.5% (+14.7 to +40.6) on 84 taker bets.

## Checks after seeing the results (`followup.py`)

- **The losses are not only our cautious prices.** The same NBA and college picks at the midpoint with no fee still return −6.0% and −6.2%. The NBA interval (−13.1 to +1.5) then includes zero.
- **The NHL claude_v2 result depends on the goalie.** Refitted without goalie inputs, it returns +4.3% (−15.1 to +18.8) on 85 bets. The backtest knows who actually started, which may not be public an hour ahead. At a 2¢ threshold the original also falls to +4.8% (−9.6 to +16.7).
- **Maker fills without the model:** bidding on both sides of every college moneyline returned +2.6% on fills (+0.3 to +4.8), so part of the college maker result needs no model.

## Limits

- NBA forecasts also know who actually missed the game. That should help the model, and it still lost.
- These games already helped choose claude_v2 over claude_v1.
- Spreads and totals start in March 2026 for NBA, NHL and college, and in September 2026 for NFL.
- After the rules were committed and before scoring, the market-name pattern was corrected to include NFL totals.
- The raw trades, start times and per-game bets are not committed.
