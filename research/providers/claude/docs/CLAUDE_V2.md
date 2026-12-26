# claude_v2: learning from earlier closing lines

claude_v2 is claude_v1 plus one input: team ratings learned from the closing lines of **earlier** games. The NFL model already did this, so it is unchanged.

## Result

The rule was fixed before scoring: claude_v2 replaces claude_v1 in a sport only if the 95% interval for the log loss change is entirely below zero. Each sport was scored once on the same later games as claude_v1. Log loss, lower is better:

| Sport | Games | claude_v1 | claude_v2 | Change (95% interval) | In use |
|---|---|---|---|---|---|
| NBA | 2,918 | 0.5973 | 0.5917 | −0.0056 (−0.0093 to −0.0016) | claude_v2 |
| College basketball | 7,353 | 0.5176 | 0.5113 | −0.0063 (−0.0088 to −0.0042) | claude_v2 |
| NHL | 3,166 | 0.6682 | 0.6676 | −0.0006 (−0.0025 to +0.0013) | claude_v1 |

## Against the market

claude_v2 is closer to the closing line but still does not beat it:

| Sport | Games | claude_v2 | Closing line | Gap (95% interval) | Return at opening moneylines |
|---|---|---|---|---|---|
| NBA | 2,918 | 0.5917 | 0.5767 | +0.0150 (+0.0081 to +0.0218) | +3.6% (−4.0% to +11.4%), 1,540 bets |
| College basketball | 7,043 | 0.5323 | 0.5231 | +0.0092 (+0.0057 to +0.0131) | −3.3% (−9.4% to +3.0%), 2,765 bets |
| NHL | 3,166 | 0.6676 | 0.6663 | +0.0013 (−0.0009 to +0.0037) | +12.2% (+5.3% to +19.1%), 693 bets |

**The NHL return is a lead, not a finding.** Three reasons for caution:

- It was a secondary measure, in the sport where claude_v2 did not pass its main test.
- Opening prices are posted before some of the results and lines the model had already seen, and may not have been available at any size.
- The starting goalie was known in the backtest. Removing all goalie inputs still leaves +10.3% (+1.7% to +19.0%) on 621 bets, so this is not the whole explanation. That check was run after seeing the result.

The live board therefore keeps claude_v1 for NHL and saves the claude_v2 forecast beside it, unused, as a forward test.

## How it runs

- `models/lines.py` keeps the closing lines in `/root/quant-lab-claude-env/lines`, outside the repository, which is public. Each refresh adds newly finished games from ESPN.
- If that folder is missing, or fewer than half of the latest 60 games have a line, the sport falls back to claude_v1 and the dashboard says so.
- Fitted models are saved and reused until the games, lines or code change.

Checks: scrambling a day's lines and every later line changes no rating or forecast for that day. claude_v1 still reproduces its scored forecasts exactly.
