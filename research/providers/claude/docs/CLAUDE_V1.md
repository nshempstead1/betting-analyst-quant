# claude_v1: a four-sport game model

Gives moneyline, spread and total probabilities for NFL, NBA, NHL and college basketball. Research only: it is not connected to any live or paper-trading path.

## Result

Scored once on the shared cohort, with the same games, training rows and refit dates as the current models. The measure is log loss of the home-win probability, where lower is better.

| Sport | Games | Current model | claude_v1 | Change (95% interval) | Result |
|---|---|---|---|---|---|
| NBA | 2,918 | 0.6011 | 0.5973 | −0.0038 (−0.0066 to −0.0011) | Better |
| College basketball | 7,353 | 0.5288 | 0.5176 | −0.0112 (−0.0161 to −0.0067) | Better |
| NHL | 3,166 | 0.6692 | 0.6682 | −0.0010 (−0.0029 to +0.0010) | Leans better, not proven |
| NFL | 1,046 | 0.6178 | 0.6191 | +0.0013 (−0.0038 to +0.0068) | Tie |

Margin and total errors, in points or goals:

| Sport | Margin error: current → claude_v1 | Change | Total error: current → claude_v1 | Change |
|---|---|---|---|---|
| NBA | 11.161 → 11.088 | −0.073 (−0.137 to −0.010) | 14.998 → 14.843 | −0.155 (−0.262 to −0.048) |
| College basketball | 9.601 → 9.284 | −0.317 (−0.458 to −0.188) | 13.831 → 13.693 | −0.138 (−0.232 to −0.045) |
| NHL | 2.082 → 2.076 | −0.006 (−0.013 to +0.001) | 1.853 → 1.854 | +0.002 (−0.003 to +0.006) |
| NFL | 9.924 → 9.924 | +0.000 (−0.100 to +0.100) | 10.567 → 10.448 | −0.119 (−0.229 to −0.007) |

Most of the college gain comes early in the season, when few games have been played and the current model is too sure of its ratings.

## It still does not beat the NFL closing line

| NFL measure | claude_v1 minus closing line |
|---|---|
| Moneyline log loss | +0.0131 (+0.0041 to +0.0221) |
| Margin error | +0.224 (+0.082 to +0.370) |
| Total error | +0.209 (+0.096 to +0.321) |
| Spread cover log loss, against a coin flip | +0.0118 (+0.0013 to +0.0223) |
| Over/under log loss, against a coin flip | +0.0134 (+0.0055 to +0.0212) |

All five are worse than the line or a coin flip. **Do not bet NFL spreads or totals from this model:** its cover and over probabilities are overconfident when it disagrees with the line. Whether the NBA, NHL and college models beat the market is still unknown, because past prices are missing. A gap from Pinnacle is not evidence of an edge.

## How it works

1. **Team ratings** (`ratings.py`). A Kalman filter tracks each team's attack and defence from scores and from a steadier efficiency measure. It knows how uncertain each rating is. The NFL adds a third signal: the closing lines of *earlier* games.
2. **Corrections** (`game_model.py`). Heavily shrunken regressions, a logistic model and a small boosted model adjust the ratings using the platform's pre-game features. Their blend weights are learned on inner walk-forward folds.
3. **One score distribution.** Margins and totals are whole-number distributions, so the win, spread and total probabilities agree. Key numbers such as 3 and 7 come from the training data.

## Safeguards and limits

- Settings were chosen on the first 45% of games only. All sports share one set of regression settings; the rating parameters are fitted per sport.
- Scrambling all results from a date onward changes earlier and same-day ratings by exactly zero.
- The platform's feature lists were chosen earlier by others on data that overlaps the scoring cohort. Both models use them.
- The backtest knows the actual starting quarterback and goalie. Live pricing has to use the expected one.
- Live injury adjustments come from the platform's injury feed and have not been backtested. College basketball has none.
- Pinnacle does not mark neutral sites, so live prices assume a normal home game.

## Use it

```bash
PYTHONPATH=.:src python -m research.providers.claude.models.price --cache <live cache copy> --tape <forward tape> --out research/providers/claude/forecasts
PYTHONPATH=.:src python -m research.providers.claude.models.grade --forecasts research/providers/claude/forecasts --cache <live cache copy>
```

The first forecasts, 77 games priced on 2026-12-16 before any had started, are in `forecasts/`. `grade` scores them against Pinnacle once results arrive, using only the last forecast saved before each start.

## Next

1. Grade the saved forecasts as games finish. This is the first real market test for NBA, NHL and college basketball.
2. Backtest the injury adjustments.
3. Have OpenAI re-run `experiments/2026-12-16-claude-v1/run.py` before anyone considers promotion.
