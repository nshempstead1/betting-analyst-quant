# Claude Quant: current state

Updated 2026-12-16. Read `docs/ASSESSMENT.md` for the evidence.

## Where things stand
- No NFL model has beaten the closing line on moneylines, spreads or totals.
- NBA, NHL and NCAAB beat simple ratings, but their historical data has no prices.
- Pinnacle odds for new games are recorded every 30 minutes in `/opt/quant-lab-v2/data/forward_tape/pinnacle`, since 2026-12-15.
- Nothing is ready for promotion. Promotion and merging are Nick's decisions.

- `claude_v1` is built: better than the current NBA and college models, level on NHL and NFL. See `docs/CLAUDE_V1.md`.
- Its first 77 forward forecasts are in `forecasts/`.

- ESPN has free past odds (`evaluation/espn_odds.py`). claude_v1 loses to the closing line in all four sports; NHL is closest. See `docs/MARKET_TEST.md`.
- claude_v2 adds earlier closing lines. It beat claude_v1 in NBA and college on the later games; NHL was not proven, so it stays on claude_v1. See `docs/CLAUDE_V2.md`.
- The repository is public: never commit ESPN odds or KenPom data.
- NHL claude_v2 returned +12% at opening prices. Treat as a lead and forward-test it; do not tune on the scored games.
- Every Polymarket US trade since 2025-10-29 is in a free daily file (polymarketexchange.com, Time & Sales, about 0.7 GB a day). It is used for paper maker fills and the Polymarket backtest.
- Against real Polymarket prices the model loses: NBA and college 3¢ taker bets returned about -11%. NHL and NFL are inconclusive. Do not rescore or tune on these games.
- NHL claude_v2's +27% on Polymarket drops to +4% without goalie inputs. Forward-test it with the goalie known at bet time. College and NHL maker fills are leads to check against the live paper bids.
- claude_v3: before November 2025 the model earned zero weight beside the closing line in every sport, so NBA and college edges on the tab now use Pinnacle's price. NFL and NHL did not pass and keep claude_v1. No version shows a betting edge. See `docs/CLAUDE_V3.md`.
- Re-tuning the same inputs does not help. A real gain needs information the market lacks or prices late.

## Next
0. Price new slates with `models/price.py` and grade them with `models/grade.py`.
1. Wait for Nick's decision on the holdout range.
2. Match the recorded Pinnacle prices to NBA, NHL and NCAAB games and results.
3. Retest market-based NFL total ratings on unseen games, as one pre-stated hypothesis.

## Traps
- The lab's Vegas margin and total errors leave out pushes; the model's do not. Use
  `experiments/2026-12-15-nfl-spreads-totals/run.py` to compare on the same games.
- The current NFL split is worn out. Do not tune on it again.
- `nfl_v4` in `betting-analyst-quant-claude` (same as the PR #1 branch) is a different model from `nfl_v4` on `main`.
- Simulated log loss moves with the number of simulations. Compare runs at equal counts.
- `/opt/quant-lab-v2/workspaces/claude` belongs to the server worker. Do not edit it.
