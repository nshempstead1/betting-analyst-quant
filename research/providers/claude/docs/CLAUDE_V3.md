# claude_v3: start from the market

**On older games, the model's disagreements with the market carried no reliable information, so claude_v3 gives them zero weight.** It is therefore the sportsbook price itself, not a better forecaster. It shows no betting edge.

The rules were committed in `b03ef5f` before claude_v3 was scored (`experiments/2026-12-16-claude-v3/RULES.md`).

## The weight, from games before November 2025

| Sport | Games | Fitted weight | Standard error | Weight used |
|---|---|---|---|---|
| NBA | 2,075 | 0.14 | 0.15 | 0 |
| NFL | 842 | −0.26 | 0.21 | 0 |
| NHL | 2,238 | 0.03 | 0.37 | 0 |
| College | 3,173 | 0.04 | 0.22 | 0 |

Three changes to the model itself improved no sport (`variants.txt`) and were dropped.

## Scored once on games from November 2025

| Sport | Games | Log loss, claude_v2 | claude_v3 | Change (95% interval) | Passed |
|---|---|---|---|---|---|
| NBA | 1,532 | 0.5922 | 0.5752 | −0.0170 (−0.0240 to −0.0099) | Yes |
| College | 7,043 | 0.5323 | 0.5231 | −0.0092 (−0.0131 to −0.0057) | Yes |
| NHL | 1,667 | 0.6720 | 0.6710 | −0.0010 (−0.0037 to +0.0016) | No |
| NFL | 371 | 0.6170 | 0.6117 | −0.0053 (−0.0193 to +0.0095) | No |

**The pre-set rule was not met.** It asked for a pass in NBA, college and one of NHL or NFL before replacing the number on the tab. claude_v3 is therefore used only in NBA and college, where it passed. Applying it by sport is a departure from that rule, decided after seeing the result.

## Moneyline taker bets at the start of the game, all sports

| Edge shown | claude_v2 | claude_v3 |
|---|---|---|
| Above 0¢ | −6.3% (−9.5 to −3.1), 3,374 bets | −4.2% (−7.8 to −0.5), 518 bets |
| Above 1¢ | −7.6% (−11.2 to −3.7), 2,509 | +0.4% (−5.8 to +6.2), 145 |
| Above 2¢ | −6.9% (−11.7 to −2.0), 1,855 | +0.6% (−15.7 to +12.0), 48 |

claude_v3 loses less mainly because it bets far less. Nothing here shows a profit.

## On the live board

- NBA and college, all market types: the fair price is Pinnacle's, and edges are measured against it. The raw forecast is shown beside it. With no Pinnacle price, no edge is shown.
- Spreads and totals use weight 0 by rule; the weight was not fitted for them. The raw model's spread and total bets lost in both sports in the Polymarket backtest.
- NFL and NHL still use claude_v1, marked as not proven.
- The paper maker bids still follow the raw model in every sport, so that test is unchanged.

The closing lines tested are from sportsbooks carried by ESPN, not Pinnacle. Polymarket prices are estimated from trades.
