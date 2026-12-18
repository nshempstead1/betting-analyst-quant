# NFL moneyline and sport-specific score rebuild

December 18, 2026 · Frozen historical research through December 14. All methods are exploratory. No live pricing or order routing changes.

## NFL moneylines

Polymarket US estimated returns use a later trade as the purchase proxy, gross fees and 1¢ slippage. The calendar years represent partial samples. The six-hour variant uses a 360–390 minute pregame trade for the signal and a 60–90 minute trade for pricing on the existing sample. The standard windows are 60–90 and 15–45 minutes before start. Prices use UTC. Neither window establishes an executable offer. The six-hour sensitivity check also depends on the availability of the original 60-minute sample and cannot establish earlier feature availability.

|Method|2025|2026|Combined|Priced|3¢ stress|Without best week|
|---|---:|---:|---:|---:|---:|---:|
|Original Codex|−6.15%|+17.26%|+11.10%|176|+5.91%|+7.98%|
|Score hybrid|−7.67%|+10.60%|+6.39%|178|+1.53%|+3.67%|
|Agreement|−7.53%|+16.60%|+10.64%|141|+5.35%|+7.14%|

Original Codex led these alternatives. Its combined weekly bootstrap interval spans −3.47% to +25.15%. The two venues overlap. Earlier calendar results and later performance disagree. No validated advantage emerged. See nfl_checks.csv for full timing and sensitivity results. The move column measures the change in selected side trade price between signal and purchase, before costs.

## Score hybrid on later dates

|Sport|Polymarket spread|Polymarket total|Kalshi spread|Kalshi total|
|---|---:|---:|---:|---:|
|NFL|+2.4%|−12.4%|+22.8%|+0.4%|
|College football|+15.6%|−3.7%|−2.6%|+7.9%|
|NBA|−14.0%|−9.4%|−11.0%|−16.7%|
|College basketball|−12.1%|−9.9%|−6.8%|−13.6%|
|NHL|−18.3%|−8.4%|−30.0%|−6.7%|

None of the new spread or total methods produced positive stressed returns in both time periods on even one venue with at least ten priced signals per period. Methods were explored on previously viewed history. Bootstrap intervals are descriptive and unadjusted for model searches. Keep the NFL worker fixed for evaluation on new dates with executable prices and available size.

## Methods

Train each sport separately on the original Codex pregame feature list. Monthly historical refits use only games before the month with a two-day buffer. Earlier completed evaluation months can inform later refits. Missing values and scaling are fitted within each training period. Coefficients and model settings are fixed in code. Weight older games with a two-year half-life. Training labels are away margin and total points. Convert each line to a probability using the distribution of past out-of-sample errors. Each sport and target has its own error distribution.

- Score ridge uses regularized linear predictions.
- Score hybrid mixes 65% ridge and 35% boosted trees. Moneylines also blend in a separate win classifier at equal weight.
- Agreement takes the median of Codex, hybrid and market. A pick requires both forecasts to clear the same hurdle.
- 30% hybrid combines the hybrid with 70% market.
- Fitted blend estimates nonnegative weights on the original, ridge and hybrid relative to market.
- Market correction fits a regularized adjustment to market log odds using disagreement, home or away strength and line direction.

The last two methods train separately by sport and market on earlier Polymarket games only to avoid duplicate outcomes. Freeze their weights before either venue reaches its later period. With insufficient prior examples they return market probability. See README.md for original pricing and period rules. The history panel compares ten methods including the four existing ones. Zero priced signals give no ROI.

## Reproduce offline

Use a private child directory of the original study. Parent refreshed.parquet and refreshed.csv refer to the original private.parquet and scores.csv. Use the existing frozen configurations and r3 environment from README.md. Copy the Python files including study.py to the child directory. Use the lab Python with pinned source on PYTHONPATH, one numerical thread and trading disabled. Respect STOP and take the lab serial worker lock per run. Run train.py once for each sport, then score.py and robustness.py. Run unittest test_rebuild for calibration cutoffs. The scoring step checks all original Codex rows and requires identical line keys. Keep game-level inputs and predictions private.
