# Do independent ratings add information to the market?

Research update, 17 December 2026. **No demonstrated edge.** The new efficiency model improved the previous sports-only forecast. Prices still had lower log loss at all four horizons. The largest disagreements are particularly unreliable. On 532 one-hour observations with at least 10 percentage points of disagreement, Codex averaged 52.75% on its preferred side, the last trade implied 38.62% and that side won 37.97%. Every [disagreement band](reports/gaps.csv) has a weekly paired interval spanning zero for observed frequency minus market.

## Independent ML development replay

| Candidate | Log loss | Margin MAE | Total MAE |
|---|---:|---:|---:|
| V8 reference | .52819 | — | — |
| v3 dynamic empirical | .52146 | 9.340 | 13.663 |
| v4 prior regulation averages | .52169 | 9.336 | 13.606 |
| v4 plus prior rotation history | .52278 | 9.369 | 13.682 |
| v5 opponent-adjusted efficiency | .52031 | 9.321 | 13.566 |

All 7,353 IDs match v3. Its probabilities were reproduced to 1e-10. V5 models separate offense, defense and tempo innovations based on earlier regulation possessions, clipping extreme updates and shrinking across seasons. It augments v3 ridge regression with six latent features and uses the empirical margin residual distribution. Probability is the fraction of training residuals yielding a positive margin. The three extra scenarios are analytical, with no additional Monte Carlo draws. No market inputs enter those fits. The v5 minus v3 loss difference was −.00114 (paired 95% interval −.00199 to −.00031). Brier improved from .17779 to .17731 but ten-bin ECE worsened from .01141 to .01425. V5 was developed after seeing v4 outcomes on this same sample. Bootstrap intervals are exploratory and do not correct for selection.

## Timestamped US exchange moneyline trades

| Before scheduled start | Matched games | v5 | Last trade | v5 minus trade, 95% interval |
|---|---:|---:|---:|---|
| 6 hours | 2,668 | .54030 | .53230 | −.00191 to .01738 |
| 1 hour | 4,198 | .53097 | .51953 | .00272 to .02011 |
| 15 min | 4,821 | .53516 | .52245 | .00625 to .02208 |
| 1 min | 5,147 | .52927 | .51731 | .00422 to .01970 |

[Metrics](reports/results.csv) include window VWAP and date-block residual fits. Using the same 2,163 games across horizons, the market still had lower point estimates, though all four paired intervals included zero. See [freshness and multiple-print checks](reports/robust.csv). Do not pool repeated games. Weekly bootstrap uses 3,000 resamples. Trade timestamps precede each cutoff by at most 30 minutes (integer seconds). AEC CBB YES is treated as away. Home is 1 − YES. At one hour YES correlated −.997 with the independently archived home closing probability. The contract crosswalk uses repeated schedule overlaps, home/away and Eastern date, with a minimum five common appearances, at least 72% overlap and a three-occurrence lead over the runner-up. It inferred 367 distinct team aliases. All 5,751 matched development start times agreed with the second schedule file, which can share the same upstream provider. Linkage is retrospective and inferred. Scheduled starts can differ from actual tips.

A bounded, regularized logistic model added Codex log-odds disagreement to a calibrated price baseline, using six expanding blocks after one third of dates. At one hour the later 2,873 games scored .51565 raw, .51627 calibrated market and .51716 assisted. The assisted minus calibrated interval was −.00088 to .00329. There is no reliable incremental gain. For 7,040 matched bookmaker open/close pairs, normalized inverse odds gave .52804 and .52448 versus .54163 for v5. These retrospective pairs lack exact timestamps. The separate 7,043-game archived close uses a different devig procedure. None of these are executable prices. No bid, ask, fill, fee-adjusted return or order claim.

## Data and limitations

- [hoopR release definitions](https://github.com/sportsdataverse/hoopR/blob/main/R/load_mbb.R) provide the play-by-play and player-box file layout. Six 2025–27 season files matched 13,282 games by ESPN ID and final score, including 264,760 positive-minute player rows. Regulation pace approximates possessions per team as half the highest tagged possession number in periods one and two. 13,276 passed the 45–100 range check. No OT scoring enters these extra efficiency updates. Missing games receive no state update. Revisions may postdate the original games.
- Prior rotations summarize recent minutes concentration, season carryover, changes and missing recent contributors. They are never treated as confirmed lineups. The [SEC](https://www.secsports.com/mbbreports-archive) and [Big 12](https://big12sports.com/sports/2026/1/1/MBBreportarchive.aspx) public archive pages did not supply a usable historical panel in this environment. [Kentucky](https://ukathletics.com/news/2026/01/12/kentucky-guard-jaland-lowe-out-for-the-season/) and [Michigan](https://mgoblue.com/news/2026/2/28/mens-basketball-knee-injury-sidelines-lj-cason-for-remainder-of-season) provided two season-ending announcements covering 31 matched team-games, with zero participation conflicts. Michigan was gated conservatively from the next day at noon UTC. This sample was excluded from model fitting. Absence of a report is unknown.
- The separate research Pinnacle tape had 1,146 pregame two-sided open ML snapshots across 49 matchup IDs from December 15 22:15:50 to December 17 23:23:36 UTC. Those dates are beyond the development period. No outcomes joined. The historic exchange records are trades, not paired sportsbook snapshots.
- Features update after a full date. Exact publication and arrival times for historical sports data remain unavailable. This is a retrospective comparison to timed trades. No forward or holdout result. No production dependency.

## Reproduce privately

From a fresh restricted scratch directory set PYTHONPATH to the checkout root. Use the parent environment plus Polars 2.2.0 and PyArrow 26.0.1. Coordinate with the lab's serial lock and STOP. Never publish raw inputs. Run get_public.sh from this directory via its absolute script path where authorized. Public files can change. Verify reports/public.sha256 and reports/private.sha256. The latter refers to the dated development export, original v3 ledger, schedule, price and slug inputs. Supply the authorized daily CSV.gz tape to the extract module or use the matching trades.gz subset. Announcements and forward tape are optional separate checks.

```bash
python -m research.openai.market.extract "$DAILY_TRADE_DIR"
for module in prepare model efficiency map ticks study robustness disagreement; do
  python -m "research.openai.market.$module" || exit 1
done
```

inventory.py accepts the forward Pinnacle directory and a local announcements.csv with team_id, athlete_id, effective_after and ends_before in UTC. Raw data, local predictions and private joins stay outside the repository. A second scratch replay from frozen public inputs and extracted trades reproduced results.csv and robust.csv byte for byte. The independent model IDs and forecasts precede the score joins.
