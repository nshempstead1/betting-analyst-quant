# Claude Quant: current state

Updated 2026-12-15. Read `docs/ASSESSMENT.md` for the evidence.

## Where things stand
- No NFL model has beaten the closing line on moneylines, spreads or totals.
- NBA, NHL and NCAAB beat simple ratings, but have no price data to test against.
- Nothing is ready for promotion. Promotion and merging are Nick's decisions.

## Next
1. Wait for Nick's decisions on prices, the holdout range and repository access.
2. Join prices for NBA, NHL and NCAAB once a source is approved.
3. Test ratings built from past closing spreads on NFL, as one pre-stated hypothesis.

## Traps
- The lab's Vegas margin and total errors leave out pushes; the model's do not. Use
  `experiments/2026-12-15-nfl-spreads-totals/run.py` to compare on the same games.
- The current NFL split is worn out. Do not tune on it again.
- `nfl_v4` on the PR #1 branch is a different model from `nfl_v4` on `main`.
- Simulated log loss moves with the number of simulations. Compare runs at equal counts.
- `/opt/quant-lab-v2/workspaces/claude` belongs to the server worker. Do not edit it.
