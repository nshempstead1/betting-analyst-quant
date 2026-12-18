# Five-sport price and news audit

Development replay • 18 December 2026 • [147 aggregate tests](screen.csv)

**No reliable after-cost advantage.** Of 66 historical quote tests, six were positive in both periods. These six describe one NBA injury pattern, including two duplicate active-volume checks. None survived the statistical screen. There were only four or five later calendar weeks per sport, so the eight-week requirement could never be satisfied. No live quotes, fills, orders, production changes or reserved evaluation data were used.

## Codex moneyline replay

Take the model side only with at least five percentage points of advantage over the quoted purchase price before costs. Model inputs came from archived OpenAI worker predictions for four sports and the independent V5 efficiency study for NCAAB. This is a retrospective diagnostic. Some model inputs have no verified intraday release time.

| Sport | Earlier games | Earlier ROI | Later games | Later ROI | Total ROI |
|---|---:|---:|---:|---:|---:|
| NBA |101|−25.5%|67|−0.7%|−15.5%|
| NCAAB |256|−18.8%|182|−11.6%|−15.9%|
| NCAAF |40|−5.7%|58|+4.9%|+0.6%|
| NFL |21|−6.8%|21|+41.0%|+12.2%|
| NHL |25|+47.7%|19|−36.1%|+12.5%|
| Pooled by cost |443|−15.0%|347|−5.3%|−10.9%|

319 wins on 790 contracts cost 357.84 payout units. Increasing slippage from one to three cents changes pooled ROI to −14.6%. The pooled sample is heavily weighted toward college basketball.

## What repeated?

* **NBA availability.** Count players newly ruled out following an explicit possible or available status, using the latest report known at least 15 minutes before the quote. Select the team with fewer such changes. Earlier +15.0% (41), later +5.3% (36), later stress +1.6%. The approximate later 95% interval runs from −12.6% to +23.1%. Removing the most favorable game leaves +1.3%. A favorite-only control on these games returned −6.2% later. With reports at least 75 minutes old the eligible set changes and the later result drops to 0% (23). This cannot establish a decay rate.
* Requiring a prior average of at least 20 minutes over up to ten appearances (minimum three) gave +4.5% (27) then +27.7% (24). The later interval spans −14.9% to +70.3%. The CSV calls these players starter as shorthand. Starting status is unknown. Recent changes compare net counts at two cutoffs. They can include reversals. The active checks require positive hourly volume. Other sports lack comparable verified publication times. Limited NCAAB absence records are diagnostic only.
* **Openers.** NHL bookmaker openers returned +2.2% then +3.0% on 495 and 217 selections. Model availability at opening is unverified. We discarded first-trade model comparisons because trades often predated game-day inputs. The delayed tests use the first qualifying game-day print from 9 am Eastern at least six hours before start, then a print 5 or 30 minutes later within a 30-minute window.
* **Cross-market.** Following a de-vigged sportsbook opening probability against later Polymarket US trades lost in the later period in every sport. Book timestamps are missing. Earlier trade signals against exchange quotes are sparse. These comparisons do not demonstrate simultaneous arbitrage.
* **Thin markets and conferences.** Low volume means at most 100 units in the observation window. NCAAB games outside the five specified conference IDs returned −19.7% then −17.9% under the model rule. Other leagues used volume as a proxy. No verified NCAAF conference grouping.
* **Alternate lines.** All five sports had spread and total pairs. We compared a normal distribution anchored to the line closest to even with a farther line and also tested favorites. Some five-point thresholds produced no qualifying selections. No quote rule repeated gains. Selection requires matched grades and can exclude disputed settlements.
* **Props.** NBA 20+ points, NFL 225+ passing yards and NHL 1+ goal tests used settled contracts. For NBA, 239 contracts had prior minutes standard deviation of at least eight over five to ten prior appearances. Later returns were −11.9% over and −4.7% under. Exact unique name matches only. Appearances omit missed games. No equivalent minutes test for football or hockey, or usable college prop sample.

## Measurement

Kalshi hourly YES bid and ask closes from 60 to under 120 minutes before scheduled start, 2026-10-11 23:00 through 2026-12-15 02:00 UTC for game moneylines. Buy YES at ask or NO at one minus bid. Exclude widths above ten cents and extreme quotes. Historical candles have no guaranteed depth or fills. No live bestAsk or bestBid check. Add one cent adverse movement (three for stress) before applying a rounded-up single-contract fee. We use 7% of p(1−p) for [Kalshi](https://kalshi.com/docs/kalshi-fee-schedule.pdf) and 6.95% for [Polymarket US](https://www.polymarketexchange.com/files/notices/Exchange%20Notice%20-%20Weekly%20Notification%20%282026.09.21%29.pdf) as scenarios, without reconstructing historical incentives. Polymarket prices are last trades, typically 60–90 minutes before start. Sportsbook tests retain vig and stress cost by one percentage point. Neither source supplies a verified executable quote.

Average contracts within a game before summing payouts and costs. ROI equals payouts divided by cost minus one. Split by first 60% of active dates per sport and source. The cut date starts the later period. Net and worst leave-one-out refer to that later period. Weekly cluster t intervals are approximate and unadjusted. One-sided p values use Bonferroni across all rows. Require quoted prices, positive returns in both periods under both costs, 50 games in each, eight later weeks and adjusted p below .05. Missing observations are excluded. Sparse samples and adaptive exploration preclude confirmation. The next independent test should freeze the broad NBA news rule before collecting fresh timestamped reports, depth and fees.

## Reproduction

Run from a private scratch directory with the lab Python environment, live trading disabled, STOP checks and serialized resource use. No private inputs are distributed. Keep the generated ledger outside Git.

1. Supply sibling r3/results sport directories with frozen data and openai CSVs, sibling market files from the V5 study, SPORTS_ARCHIVE with start_times.csv, espn_odds and pm_trades archives, and SPORTS_LAKE with historical_sportsbook_odds. Run dates.py, games.py and football.py for ESPN schedules and sampled openers.
2. Run scan.sh and extra.sh with Bash, then tape.py, quotes.py and delayed.py. Use a clean scratch directory to avoid stale chunks.
3. Run contracts.py, exchange.py with arguments NFLPASSYDS NBAGAME NHLGAME NFLGAME NCAAMBGAME NCAAFGAME NBAPTS NHLGOAL, then alternate.py and ladder.py. These use public settled Kalshi data. Reuse the original snapshots for exact reproduction because public archives roll.
4. From the [NBA data archive](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md) supply seasons 2026 and 2027 of injury_report, games and player_game_logs as nbaYYYY.parquet, gamesYYYY.parquet and player_game_logsYYYY.parquet, plus player_seasons 2027 as players.parquet.
5. Run screen.py then stats.py. Test with unittest discovery in this directory. The aggregate CSV reproduced byte for byte from the cached inputs.
