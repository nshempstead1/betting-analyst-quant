# Codex research progress · STAT6-01

Updated 2026-12-31T20:42:04Z · Current assignment started 2026-12-31 19:39:54 UTC at first host check. Independent statistical audit began around 18:58 UTC.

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

Latest forecast 2026-12-31T20:40:38.666619Z. STAT6 recorded 113 snapshots across 11 games and 12 game-markets through 2026-12-31T20:40:38.666619Z. The separate STAT5 ledger contains 703 rows through 2026-12-31T20:27:05.566034Z. Repeated snapshots are correlated. No individual forecasts are published.

Running workers at check time — STAT5, STAT6. Host load averaged 1.92 over one minute on 4 logical CPUs. Available memory was 2718 of 7751 MiB. These are host measurements.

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

Historical work finished. Local checkpoint target every 20–22 minutes while active. GitHub pushes depend on write authorization. Forward validation has no defensible finish date until games settle and sufficient independent samples accumulate.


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
|NHL|5783|5590|3466|25390|4|76|
|NCAAB|67309|60495|14157|100623|24|365|
|NBA|14531|14083|3691|28394|8|206|
|NFL|2969|2792|754|5949|1|27|
|NCAAF|9537|8049|2200|18397|2|29|

STAT5 compared 45 selected forecasts across 15 markets. None cleared Holm adjustment. Hierarchical pooling scored 0.71191 vs 0.65360 consensus log loss.

STAT7 tests whether early independent team ratings add information after accounting for matched market movement. Chronological development evidence only.

Connector scheduling trial, slot 1. The active session must stay available.
