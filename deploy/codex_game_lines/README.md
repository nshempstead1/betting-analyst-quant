# Codex game lines · 18 December 2026

The replay covers NFL, college football, NBA, NHL and men's college basketball through December 14. The later period starts at the 60% mark of each sport's observed dates per venue. These are exploratory splits of previously studied history. Compare within a venue. Some games appear on both venues and can have multiple market types.

## Later dates, all five sports

ROI uses net payout divided by estimated purchase cost. Intervals resample active weeks 3,000 times and do not adjust for multiple searches. Brier difference below zero favors the forecast over the market on all matched lines. A dash means insufficient observations.

|Source|Market|Model|Lines|Signals|Priced|ROI|95% interval|3¢ stress|Brier difference|
|---|---|---|---:|---:|---:|---:|---|---:|---:|
|Kalshi quotes|ml|worker|871|455|455|-6.63%|-10.35% to +0.73%|-10.90%|+0.005756|
|Kalshi quotes|ml|blend|871|15|15|+25.79%|-83.66% to +221.64%|+18.11%|+0.000129|
|Kalshi quotes|ml|learned|871|0|0|—|— to —|—|-0.000011|
|Kalshi quotes|ml|archived|871|454|454|-7.99%|-10.56% to -1.59%|-12.17%|+0.005808|
|Kalshi quotes|spread|worker|912|531|531|-6.60%|-14.68% to +6.57%|-11.03%|+0.007869|
|Kalshi quotes|spread|blend|912|23|23|-21.10%|-100.00% to +88.03%|-28.32%|+0.000330|
|Kalshi quotes|spread|learned|912|0|0|—|— to —|—|-0.000059|
|Kalshi quotes|spread|archived|912|524|524|-8.33%|-15.76% to +4.07%|-12.69%|+0.008203|
|Kalshi quotes|total|worker|926|554|554|-11.38%|-16.02% to -6.47%|-14.96%|+0.009204|
|Kalshi quotes|total|blend|926|17|17|-27.01%|-63.64% to +10.06%|-30.46%|+0.000495|
|Kalshi quotes|total|learned|926|0|0|—|— to —|—|-0.000210|
|Kalshi quotes|total|archived|926|554|554|-11.79%|-16.22% to -6.95%|-15.36%|+0.009213|
|Kalshi quotes|all|worker|2709|1540|1540|-8.47%|-11.01% to -2.42%|-12.52%|+0.007646|
|Kalshi quotes|all|blend|2709|55|55|-10.13%|-59.53% to +88.34%|-15.97%|+0.000322|
|Kalshi quotes|all|learned|2709|0|0|—|— to —|—|-0.000095|
|Kalshi quotes|all|archived|2709|1532|1532|-9.59%|-11.83% to -3.97%|-13.58%|+0.007779|
|PM prints|ml|worker|2430|1464|1375|-16.20%|-22.25% to -10.45%|-20.32%|+0.011253|
|PM prints|ml|blend|2430|119|110|-3.96%|-29.47% to +11.25%|-9.82%|+0.000954|
|PM prints|ml|learned|2430|0|0|—|— to —|—|+0.000066|
|PM prints|ml|archived|2430|1457|1368|-15.87%|-21.14% to -10.97%|-19.97%|+0.011052|
|PM prints|spread|worker|2653|1655|1407|-12.76%|-16.09% to -9.76%|-15.99%|+0.016601|
|PM prints|spread|blend|2653|223|177|-4.94%|-12.40% to +5.28%|-8.44%|+0.001338|
|PM prints|spread|learned|2653|0|0|—|— to —|—|+0.000033|
|PM prints|spread|archived|2653|1665|1416|-13.46%|-16.89% to -10.64%|-16.67%|+0.016534|
|PM prints|total|worker|2416|1623|1305|-10.43%|-14.80% to -5.37%|-13.74%|+0.009897|
|PM prints|total|blend|2416|78|52|-8.31%|-26.85% to +10.53%|-11.68%|+0.000652|
|PM prints|total|learned|2416|0|0|—|— to —|—|+0.000047|
|PM prints|total|archived|2416|1621|1303|-10.45%|-15.02% to -5.13%|-13.76%|+0.009860|
|PM prints|all|worker|7499|4742|4087|-12.90%|-15.51% to -10.79%|-16.41%|+0.012708|
|PM prints|all|blend|7499|420|339|-5.31%|-14.11% to +1.57%|-9.33%|+0.000993|
|PM prints|all|learned|7499|0|0|—|— to —|—|+0.000048|
|PM prints|all|archived|7499|4743|4087|-13.08%|-15.81% to -10.84%|-16.58%|+0.012607|

## How to read the evidence

- Worker uses the December 18 Codex configurations on frozen lab inputs. Archived uses the earlier NFL and NBA configurations. Other sports are unchanged. Each uses six chronological tests with whole-date splits for fitting, tuning and calibration, with 1,500 simulations per game. We checked game IDs and folds against the saved run. The replay cannot verify every upstream feature's intraday publication time or replicate every serving adjustment.
- Blend uses 20% worker and 80% market. Learned fits a regularized correction to market log odds by venue and market type. It pools sports, refits monthly and leaves a two-day gap. It uses market probabilities until 120 earlier examples are available.
- One line per game and type, closest to even pricing among observed lines at decision time. This approximates the main line. Spread and total coverage is partial. Games with tied final scores are excluded. Non-moneyline lines are half points.
- Polymarket US uses the last trade in the 60–90 minute pregame window and a later trade 15–45 minutes before start, with at least one contract reported per window. Missing later prices can bias returns. These trades do not establish executable offers.
- Kalshi uses hourly yes_ask and yes_bid closing quotes 60–120 minutes before start with a maximum 10¢ spread. NO costs one minus the YES bid. No depth or fill guarantee. All times use UTC.
- A signal requires at least 2¢ forecast advantage after estimated fees at decision time. Model one contract per signal. Add 1¢ to the purchase price or 3¢ for stress, then charge gross fees rounded up to cents using rate × price × (1 − price). Use [Polymarket US API](https://docs.polymarket.us/fees.md) 6.95% and [Kalshi](https://kalshi.com/docs/kalshi-fee-schedule.pdf) 7% as uniform scenarios. Historical schedules, rebates and order sizes may differ. Skip unavailable or full-dollar entries in the base case. Stress uses the same picks.
- No forward results, account activity or real orders are included. Freeze a rule before testing on new dates with recorded executable prices and available size.

## Reproduction

The dashboard reads scores.json only. Offline replay needs the private lab environment, sibling games.csv, quotes.parquet, totals.parquet, exchange and alt CSVs and the frozen r3 evaluation two levels up. Copy the scripts into an isolated study directory with current/NFL.json and current/NBA.json. Run bash batch NFL NCAAF NBA NHL NCAAB, then MODE=--updated bash batch NFL NBA. Run the tests and study.py with the lab Python under the serial lock. Keep private.parquet local.

## Input SHA-256

- `../games.csv`  `409a1a079fef0cd5258d81aa2ab8094e911d6102970cb6943ffd434af4559308`
- `../quotes.parquet`  `d5375603a847b29c6be15ee81a293aa45191f21d01b5fcc394954e1e5d0ec4d0`
- `../totals.parquet`  `4c7c0e7abfeae5ffbb5e43a6a6922f032f727651e3ca15c81792f43d7828c083`
- `../exchange/NBAGAME.csv`  `c87280897fc5e8e769d156561d1ffa63c987ef51bfe1f4b9ba94fe3a0e41624b`
- `../exchange/NCAAFGAME.csv`  `9bd102733312da6e0b896c23c3e3985ce3ed31808bf6f80eaa9e4fcbb981497e`
- `../exchange/NCAAMBGAME.csv`  `a0d02a13c86c1da82879d6afced41b6962781911ba8e71074c2162db93c1a355`
- `../exchange/NFLGAME.csv`  `4ff45514abc072afc3f18b22681493e4a3db0a171f14d66b26452c4f5ac58ee5`
- `../exchange/NHLGAME.csv`  `dc8ea7419bfd93f327ec96795ac74a656c7ffbf254cbc69302e299cc402a5082`
- `../alt/KXNBASPREAD.csv`  `60726182a7b8d1ce1ca04860a2c071ebb734cb93e6697e1bdf8367aab131ed39`
- `../alt/KXNBATOTAL.csv`  `27a5f268b10a081c45c89c842b3663d5afbd0fd0e758964cb8ee9a2ac8f189cc`
- `../alt/KXNCAAFSPREAD.csv`  `510716655106229d85cbb9966d74e4b387b52fc962eb471ea39dce8463691b0f`
- `../alt/KXNCAAFTOTAL.csv`  `47fb7f3d4beb34f4461ce5b1af582f34a937df031635728d9896f2505b891ab2`
- `../alt/KXNCAAMBSPREAD.csv`  `85e6e6e34aee9ef0dffab517bb8b449108f7674780da9ab9e83aa27478a7c852`
- `../alt/KXNCAAMBTOTAL.csv`  `7cf2cc775f2043ca651e2f9332d0f853fd8a09bde24a9dfe2a3e8356beaec6e9`
- `../alt/KXNFLSPREAD.csv`  `49d88b5004d35028e14862b66bf95a8a547dc09b1bd82d4ae0ce1409aaf6747f`
- `../alt/KXNFLTOTAL.csv`  `d2400db32c6e3ac0af8690a3d7721ab78319fd92245a6c7f3d25c83a1cd3515f`
- `../alt/KXNHLSPREAD.csv`  `62593d2370d698b56c73f2f3e0666c86be52332c1a329079497d51bfa3a25997`
- `../alt/KXNHLTOTAL.csv`  `7017bd5342c0140ac8f8b916f6bfd023fdf8b571b88c03b3e85042eb5a92dbe7`
- `current/NBA.json`  `3dd2adf8bcdc696de1728e1feb3adb8c0fba86ef5b004c9416ebdfeedddd0471`
- `current/NFL.json`  `c5cdcc3a6947e87cbae7121d46b76c4e6df1d5fa54b09e67d47c20f4960b9031`
- `../../r3/configs/NBA-openai.json`  `019cac7d72b4c8979da3811e6abb5a426d2459fe454333a736fda0aef8b7f98d`
- `../../r3/configs/NCAAB-openai.json`  `45163dda6913e7a2c4e0b399df12a7fd4fb77995516ceb33e3a9130019c32fdc`
- `../../r3/configs/NCAAF-openai.json`  `f7740ff6c7bd48d66054ad959ed1c38b78cc3bcf2e84fa0ee7e09d8bc1fc9244`
- `../../r3/configs/NFL-openai.json`  `7313b6cf36abdc28998ccd415ebc38485224c044432c99bf17405a16fa090dac`
- `../../r3/configs/NHL-openai.json`  `2b0f11134ceed0c2b163d9329bcd9e33c4ec2077fc6332a4d26ea719d82ac06b`
- `../../r3/results/NBA/data.csv`  `932153673f6587a38f10cfb8a634bd2b265231e44fb133f4628234e55bd60534`
- `../../r3/results/NCAAB/data.csv`  `35357de575f4c6104108b4521c9f4fded2ba54c8beaf9ccb1226feb522018438`
- `../../r3/results/NCAAF/data.csv`  `422182fb079c3bf79688fccff9df067b39ace9fb6789a1bdd8098e012f6fa0a2`
- `../../r3/results/NFL/data.csv`  `d9d6bf2dadd464d88d12bf87b2436ec041ee03e10eab043a4162af882055ed6d`
- `../../r3/results/NHL/data.csv`  `6ec8c75d32f2354a2ef1a57a161cc77996b3836808314fb13b99af2db3a0eaf7`
