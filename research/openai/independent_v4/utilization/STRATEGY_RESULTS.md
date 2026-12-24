# Would the Codex model have beaten the 2025 lines?

**No rule qualified.** All 240 rules missed at least one requirement in 2024. The best eligible rule in each of six priced markets lost money in the 2025 replay. The screening rule itself would have issued zero plays, with no stake and undefined ROI. The six tests below show the cost of ignoring that decision.

I fitted five score-based U02 models on **91,372 games** through December 2023, then compared them with a version that gives 75% weight to the two-sided, margin-removed sportsbook probability. I scored **10,369 games** in calendar 2025. Availability of prices varied by sport. This public-data experiment is separate from the server's private warehouse, paid KenPom features, Discovery Lab data, other agents' models and live graded plays.

## Six rules selected using 2024 alone

Each row uses $100 per selection at the archived payout less $1 per selection for hypothetical friction, including pushes. All six selections of rules favored the score-only model. The percentages in the rule column are the minimum estimated return **after** friction. The 2024 ranking maximized an uncertainty-adjusted lower bound within each sport and market.

| Market | 2024 rule and decimal odds | 2024 plays | 2024 net ROI | 2025 W–L–P | 2025 net | 2025 net ROI |
|---|---|---:|---:|---:|---:|---:|
| NBA moneyline | Open, 2%, 1.80–2.20 | 57 | +25.56% | 41–46–0 | −$673.00 | −7.74% |
| NFL moneyline | Undated, 2%, all | 210 | −14.22% | 72–142–1 | −$1,563.09 | −7.27% |
| NFL spread | Undated, 2%, 1.80–2.20 | 206 | +3.10% | 81–86–1 | −$1,327.85 | −7.90% |
| NFL total | Undated, 5%, 1.80–2.20 | 150 | +1.06% | 68–80–0 | −$1,834.74 | −12.40% |
| NHL moneyline | Close, 1%, up to 5.00 | 492 | −2.73% | 241–423–0 | −$8,356.00 | −12.58% |
| NCAAF moneyline | Undated, 1%, up to 5.00 | 424 | −0.88% | 208–268–0 | −$1,039.19 | −2.18% |

All six also lost before the hypothetical cost. For scale, staking every selection across these rejected rules would have risked $175,800 over 1,758 selections and lost $14,793.86 (−8.42%). This adds unrounded returns. Rounded rows differ by one cent. NFL markets overlap on the same games. No real wager, fill or live play is represented.

The [fixed 3% reference](strategy_score_2025.json) also lost in all eight available combinations of sport, market and price snapshot. That comparison uses all odds. Opening and closing versions of a game are alternative scenarios.

## Did the model improve on the book?

Lower log loss is better. Each comparison uses the same priced games, removing pushes when scoring probabilities. The blend improved on U02 in all eight comparisons. The book alone was more accurate in every one.

| Market and snapshot | Valid price pairs | U02 | Blend | Book without margin |
|---|---:|---:|---:|---:|
| NBA moneyline open | 836 | 0.61795 | 0.58839 | 0.58619 |
| NBA moneyline close | 835 | 0.61770 | 0.58216 | 0.57907 |
| NHL moneyline open | 796 | 0.67613 | 0.65997 | 0.65792 |
| NHL moneyline close | 796 | 0.67613 | 0.65499 | 0.65192 |
| NFL moneyline | 285 | 0.63986 | 0.61396 | 0.61034 |
| NFL spread | 285 | 0.71373 | 0.69441 | 0.69257 |
| NFL total | 285 | 0.71939 | 0.69692 | 0.69402 |
| NCAAF moneyline | 797 | 0.55991 | 0.53157 | 0.53085 |

## Coverage and timing

| Sport | Fitting games | Scored games in 2025 | Available pricing |
|---|---:|---:|---|
| NBA | 16,990 | 1,333 | Moneylines through June 22. One closing pair failed the price checks. |
| NHL | 12,186 | 1,429 | Moneylines through June 17. |
| NFL | 6,649 | 285 | Undated moneylines, spreads and totals. One tied game pushed on the moneyline. |
| NCAAB | 48,749 | 6,363 | 5,362 line matches. One had no final score, leaving 5,361 distinct finals and 5,359 lines per market. |
| NCAAF | 6,798 | 959 | 805 moneyline pairs before exclusions. Eight failed price checks. The separate handicap and total series covers 947 games. |

NCAAB picked 2,674–2,650–35 against the spread and 2,675–2,665–19 on totals. That is 50.23% and 50.09% excluding pushes. NCAAF picked 490–457–0 on spreads and 482–465–0 on totals using the schedule series. These counts compare predicted direction with the posted line. Payouts were missing. No profit or EV threshold can be inferred from those picks.

NBA and NHL price coverage begins in October 2024 and ends in June 2025. Their development and evaluation prices cover two parts of one season. Team history updates exclude ties and use a full intervening calendar day. Coefficients remain fixed. The NFL moneyline model conditions on decisive outcomes and grades realized ties as pushes. No moneyline tie probability was fitted. The tests use listed prices and cannot prove when a sportsbook would have accepted them. No Polymarket US bestAsk, bestBid or UTC quote was used.

The game set differs from the earlier server schedule. This experiment uses public completed-game filters and a broader college football schedule. It excludes the 2024 NBA Cup final with conflicting home labels, ambiguous college fixtures and administrative basketball scores. Existing project reports had already exposed 2025 outcomes, so this is development evidence. Future changes need fresh evaluation.

## Reproduction

1. Read the [precommitted protocol](https://github.com/nshempstead1/betting-analyst-quant/commit/d59ec81ad44c9a71902d145ded9bbb8659f2eb04) and [2024 grid frozen before scoring](https://github.com/nshempstead1/betting-analyst-quant/commit/d2134d43d53fc6170b37e4a494122d9e7c4ace5f). Reconstruct inputs with the [source guide](strategy_inputs/README.md). The [2024 freeze](strategy_freeze_2024.json) and [2025 results](strategy_score_2025.json) contain all published figures and reference results.
2. From this directory set INPUT to the normalized public input directory and OUT to a fresh run directory. Use one BLAS thread for reproducibility.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m unittest test_refit_2025 test_strategy_trial
python3 strategy_trial.py freeze "$INPUT" "$OUT"
cmp "$OUT/freeze.json" strategy_freeze_2024.json
python3 strategy_trial.py score "$INPUT" "$OUT" --freeze-sha256 eac360f78fcc9885890ff357ae6335f023df919028a4d8c2895097fadec0d82a
cmp "$OUT/score.json" strategy_score_2025.json
python3 verify_strategy_settlement.py "$INPUT"
```

Two clean runs produced byte-identical files. A separate scalar calculation reused the forecasts, reselected sides and graded all six records with decimal settlement. All six matched. The NCAAB CSV can raise a pandas type warning for the optional odds format column. Entries are blank for games without quotes or marked American for line records. Neither case supplies payouts.

Data credits include [SportsDataverse](https://sportsdataverse.org) and [minmaxxxer, Pinnacle Historical Odds](https://github.com/minmaxxxer/pinnacle-historical-odds/tree/b258978927f8bab0b6b6b2998f27a33f0b4c50c0), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Schedule fields, team names, dates and market columns were normalized. See the source guide for all suppliers and transformations.
