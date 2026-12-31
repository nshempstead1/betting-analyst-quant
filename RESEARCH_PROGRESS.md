# Codex research progress · STAT6-01

Updated 2026-12-31T21:22:34Z · Current assignment started 2026-12-31 19:39:54 UTC at first host check. Independent statistical audit began around 18:58 UTC.

Test incremental personnel and team-strength information for NFL moneylines and NFL, NBA and NCAAF spreads against matched multi-book prices.

**Historical development replay complete. Prospective comparison and grading under observation.** NFL spreads were positive in each development year but the pooled date-clustered interval includes losses. The 92 later same-line matches returned 2.35% at original quotes. Personnel added no statistically clear improvement. NFL moneylines and NBA spreads lost money. NCAAF spread returns turned negative under a 1% stake cost.

## Matched six-hour replay · 2024 through December 14, 2026

|Sport|Market|Final training rows|Evaluated|Selected|Loss change|Quote ROI|95% interval|3% cost stress|
|---|---|---:|---:|---:|---:|---:|---|---:|
|NBA|SPREAD|6303|2983|29|+0.00105|-33.31%|-67.75% to +1.14%|-36.31%|
|NCAAF|SPREAD|2881|1659|315|-0.00033|+0.88%|-10.17% to +11.92%|-2.12%|
|NFL|ML|1555|752|92|+0.00113|-23.43%|-47.46% to +0.60%|-26.43%|
|NFL|SPREAD|1294|633|139|-0.00279|+8.08%|-8.35% to +24.50%|+5.08%|

Negative loss change favors the model. Earlier-year fits only. Across 5,394 games and 6,027 decisions the replay required two matching books from DraftKings, FanDuel and BetMGM. Quoted returns use best posted decimal payout at a 3% expected return screen. Additional stake costs are hypothetical. All historical results are development evidence. No exchange execution or verified after-fee return.

## Data utilization

Verified 404 warehouse objects and 78,443,429 rows in raw_v2_20261231T123042Z_821943. The following counts come from rebuilding the personnel inputs. Player-game aggregates precede eligibility filtering. Final fit counts above overlap across markets.

|Source|Player-game aggregates|History games|Both teams covered|
|---|---:|---:|---:|
|NBA ESPN minutes and production|311,594|14,531|14,447|
|NFL nflverse passing and snaps|224,959|2,969|2,842|
|NCAAF ESPN passing plays|30,545|9,537|8,240|

## Prospective collection

Latest forecast 2026-12-31T21:18:46.891976Z. STAT6 recorded 180 snapshots across 11 games and 12 game-markets through 2026-12-31T21:18:46.891976Z. The separate STAT5 ledger contains 826 rows through 2026-12-31T20:57:19.879439Z. Repeated snapshots are correlated. No individual forecasts are published.

Running workers at check time — STAT5, STAT6. Host load averaged 1.32 over one minute on 4 logical CPUs. Available memory was 4260 of 7751 MiB. These are host measurements.

## Completed

- Rebuilt and verified personnel features from prior participation.
- Compared ratings, personnel and the combined adjustment with consensus and earlier fundamentals. Completed 48 fit records including final refits.
- Replayed delayed prices, price selection, stake-cost sensitivity and injury timing. Tested grading and duplicate protection in isolation.

## Remaining work

- Accumulate independent six-hour decisions and settled outcomes. Keep first observations separate.
- Check incremental value of confirmed starters when timestamp coverage permits.
- Reconcile observed fills, available depth and fees before making execution claims.

## Blockers and negative tests

- College depth charts empty and injury reports stale. NBA and NFL depth charts do not confirm starters.
- NFL historical injury modification clocks incomplete. Only three qualifying NBA six-hour news matches.
- Exchange fills, depth and actual per-fill charges unmatched. One polling cycle failed and later collection resumed.

Historical work finished. Local checkpoint target every 20–22 minutes while active. GitHub publication depends on the active connector session. Forward validation has no defensible finish date until games settle and sufficient independent samples accumulate.


## Weekly sensitivity check

Resampling active Wednesday–Tuesday weeks 10,000 times gives the following 95% quoted return intervals. All include a loss.

- NBA SPREAD across 23 active weeks, -64.20% to 0.18%
- NCAAF SPREAD across 48 active weeks, -9.96% to 12.50%
- NFL ML across 44 active weeks, -46.49% to 2.56%
- NFL SPREAD across 47 active weeks, -7.75% to 24.17%

## Forward evaluation coverage

- 6h cohort across all methods, 12 decisions with 0 above threshold and 0 qualified grades.
- first cohort across all methods, 48 decisions with 0 above threshold and 0 qualified grades.

The cohorts overlap. Execution remains unverified.

## Five-sport program · STAT5 and STAT7

Warehouse inputs include ESPN schedules and team box scores, NFL play records, college football drives and MoneyPuck shot coordinates. Counts below are games and scored game-market-horizon rows. Forward snapshots are repeated observations, not independent plays.

|Sport|History games|Final training games|Scored games|Scored rows|Forward games|Forecast rows|
|---|---:|---:|---:|---:|---:|---:|
|NHL|5783|5590|3466|25390|4|88|
|NCAAB|67309|60495|14157|100623|24|433|
|NBA|14531|14083|3691|28394|8|237|
|NFL|2969|2792|754|5949|1|33|
|NCAAF|9537|8049|2200|18397|2|35|

STAT5 compared 45 selected forecasts across 15 markets. None cleared Holm adjustment. Hierarchical pooling scored 0.71191 vs 0.65360 consensus log loss.

STAT7 tests whether early independent team ratings add information after accounting for matched market movement. Chronological development evidence only.

### STAT7 v2 earlier and six-hour paired study

2026 paired readout at six hours. Earlier fits only. Negative incremental loss favors the extra team signal over the movement adjustment. The one-hour observation is for evaluation only.

|Sport|Market|Games|Incremental loss|95% lower|95% upper|
|---|---|---:|---:|---:|---:|
|NHL|ML|558|-0.000786|-0.002775|0.001204|
|NHL|TOTAL|537|0.00052|-0.00051|0.001549|
|NHL|SPREAD|555|0.000218|-4.4e-05|0.000479|
|NCAAB|TOTAL|2142|-0.000546|-0.001137|4.5e-05|
|NCAAB|SPREAD|2133|0.000351|-0.000327|0.001028|
|NCAAB|ML|1669|0.000692|-0.000287|0.001671|
|NBA|TOTAL|716|-0.000505|-0.001285|0.000275|
|NBA|ML|768|0.000165|-0.000152|0.000481|
|NBA|SPREAD|717|0.00064|-0.000504|0.001784|
|NFL|TOTAL|218|-0.001108|-0.004977|0.002761|
|NFL|SPREAD|215|0.001389|-0.008193|0.010971|
|NFL|ML|219|0.003053|-0.00296|0.009065|
|NCAAF|SPREAD|686|7.2e-05|-0.000849|0.000993|
|NCAAF|ML|692|0.00056|-0.000128|0.001247|
|NCAAF|TOTAL|702|0.004569|0.000257|0.008882|

11 comparisons had no observed improvement. Results are exploratory.

Connector scheduling trial, slot 3. The active session must stay available.

### NHL settlement correction and five-sport validation

The old hockey cache omitted the shootout winner in 415 games. The new NHL replay uses 42,801 scoring and terminal events from 5,783 completed games. All 50 independent score checks matched. Across the six-hour history 372 moneyline and 104 total labels changed. Spread labels stayed the same. Earlier NHL evaluations remain archived.

In 2026 the combined model scored 0.65357 average log loss across 15 markets, compared with 0.65295 for movement alone and 0.65296 for consensus. The same-book, same-line check had 7,455 observations across 15 cells. Seven showed lower loss with team data. No primary comparison cleared Holm adjustment.

Prospective STAT7 capture recorded 128 early quote snapshots across 7 events. There are 0 forecasts and 0 settled evaluations. Early quotes alone are ineligible as forecasts.

## STAT7 utilization and further tests

The broad movement study uses prior-only annual refits. The restricted comparison uses DraftKings, FanDuel and BetMGM. Quote rows are filtered records processed before the common-book screen, including later diagnostic observations. Training counts sum final eligible rows across markets once. The two replay columns show the 2024–26 development period. They overlap.

|Sport|Broad replay rows|Distinct games|Quote rows|Restricted replay rows|Restricted games|Final training rows|
|---|---:|---:|---:|---:|---:|---:|
|NHL|8863|3012|106907|7582|3006|12119|
|NCAAB|18364|7164|188591|6535|4772|8777|
|NBA|7692|2784|81937|3311|2715|5903|
|NFL|2240|752|24776|1662|752|3320|
|NCAAF|6450|2188|79159|4307|2171|7583|

**Current research.** The STAT7 pipeline is collecting prospective prices. A valid decision needs a 24-hour snapshot and a later six-hour observation on the same contract at two or more common books. All 270 historical inference checks matched. No later quote is used in earlier forecasts.

**Negative tests.** On 6,863 restricted observations the adaptive mix had 0.65324 loss versus 0.65312 for consensus. Its 91 hypothetical selections lost 35.11% at the best posted price. These are modeled returns without fill evidence.

**Exploratory margin adjustment.** Across 3,753 moneylines, power normalization improved average 2026 loss in every sport. No individual comparison survived Holm adjustment. Among 280 longshots above 10 decimal odds, eight won compared with 18.27 expected under proportional normalization and 10.55 under power normalization. The power-only method produced no selections at a 3% threshold.

### Generalization check

The 3,361 additional 2026 games outside the matched-moneyline cohort included 378 NBA, 2,596 NCAAB, 386 NHL, one NCAAF and zero NFL games. Power normalization helped NBA and NCAAB and hurt NHL. Across the original five-sport sample the 100,000 whole-week resamples gave a 95% loss-change interval of −0.002405 to +0.000521. This is exploratory evidence only.

### STAT7-NFL-C1 • Prospective confirmation

Registered 2026-12-31T21:04:30.232282+00:00 with SHA-256 `9687db8a77c6541ccc4408a90d025a3868c9f735c9aa0cfd0951c73e05c85d61`. Across 470 matched historical games the earlier STAT6 combined model returned +15.27% on 102 selections at common-book quotes. The weekly bootstrap interval spans −4.24% to +33.67%. Movement alone returned −6.25% on 46 selections. The portfolios differ. This was a retrospective filter discovered in development. Neither result establishes executable profitability.

Forward evaluation requires at least two of the same books with the identical home line near 24 and six hours. The 3% expected-return screen is fixed. No retrospective additions. The registered observation minimum is 100 settled qualifying picks over 30 NFL weeks. There are 0 pairs, 0 qualified and 0 qualified settlements.
