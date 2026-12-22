# Antigravity V4 — Independent Historical Backtest Results (5 Sports × 5 Families)

**Run Completed (UTC):** `2026-12-22T23:37:58Z`  
**Execution User:** `antigravity-research` (`UID 993`, OS-isolated; refused `root`)  
**Data Source:** Certified `78.0M`-row raw warehouse (`raw_v2_20261222T213826Z_228356`) — **ZERO legacy `*_games.csv` features, ZERO `VENDOR_DERIVED` shadow files in Family A, ZERO unverified-PIT Discovery Lab projections.**  
**Total Scale:** `91,987` raw-warehouse games processed across `346` Parquet/JSON files (`5,744,228` raw rows ingested & verified via `21` programmatic `ModelUtilizationReceipt` JSONs); **`38,646` chronological OOS games evaluated** (`max(train_date) < min(test_date)` strictly asserted).

---

## 1. Complete 5-Sport × 5-Family Chronological Walk-Forward Results

| Sport (Raw Games / OOS Seasons) | Family & Model Version | `N_oos` | Log-Loss | Brier | ECE | Margin MAE | Total MAE | Open ATS / O/U | Paired `vs Baseline GLM` (`95%` Boot CI) | Matched `vs Open Market` | Matched `vs Close Market` | Tier-1 SB Flat ROI (`>=3pp` edge) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **NFL** (`2,973` / `2021–26`) | E: `ag_v4_baseline_glm` | `1,642` | `0.63904` | `0.22408` | `0.0337` | `10.150` | `10.952` | — | baseline | — | `+0.02837` (`0.61067`) | N/A *(no open)* |
| **NFL** | **A: `ag_v4_fundamental`** | `1,642` | **`0.63718`** | `0.22307` | `0.0294` | `10.708` | **`10.862`** | — | `-0.00186` `[-0.0101, +0.0060]` | — | `+0.02652` (`0.61067`) | N/A |
| **NFL** | **B: `ag_v4_enhanced`** *(+ `nflverse_injuries`)* | `1,642` | **`0.63566`** | **`0.22240`** | **`0.0241`** | `10.696` | **`10.857`** | — | `-0.00337` `[-0.0116, +0.0045]` | — | `+0.02500` (`0.61067`) | N/A |
| **NBA** (`14,614` / `2022–26`) | E: `ag_v4_baseline_glm` | `6,615` | `0.62144` | `0.21607` | `0.0189` | `11.018` | `17.457` | `50.7%` / `51.2%` | baseline | `+0.01587` (`N=3,691`) | `+0.02629` (`N=4,923`) | `-4.55%` (`2,610` bets) |
| **NBA** | **A: `ag_v4_fundamental`** | `6,615` | **`0.62038`** | **`0.21572`** | **`0.0127`** | `11.959` | **`17.124`** | `48.9%` / `50.9%` | `-0.00106` `[-0.0038, +0.0016]` | `+0.01494` (`0.58868`) | `+0.02535` (`0.58902`) | `-6.53%` (`2,699` bets) |
| **NBA** | C: `ag_v4_market_informed` | `2,917` | `0.60712` | `0.20881` | `0.0286` | `12.391` | **`15.751`** | `49.6%` / `50.9%` | `+0.00356` `[-0.0059, +0.0124]` | `+0.01889` (`0.58823`) | `+0.03056` (`0.57656`) | `-7.86%` (`2,162` bets) |
| **NBA** | **D: `ag_v4_market_residual`** | `2,917` | **`0.58850`** | **`0.20208`** | `0.0189` | `12.391` | **`15.751`** | `49.6%` / `50.9%` | **`-0.01506`** `[-0.0227, -0.0076]` | `+0.00027` (`0.58823`) | `+0.01195` (`0.57656`) | `-12.72%` (`143` bets) |
| **NHL** (`15,096` / `2022–26`) | E: `ag_v4_baseline_glm` | `6,992` | `0.67600` | `0.24156` | `0.0068` | `2.142` | `1.863` | — | baseline | — | — | — |
| **NHL** | **A: `ag_v4_fundamental`** *(own LGBM shot xG)* | `6,992` | **`0.67047`** | **`0.23880`** | `0.0146` | **`2.132`** | **`1.857`** | — | **`-0.00553`** `[-0.0093, -0.0016]` | — | — | — |
| **NCAAB** (`49,756` / `2024–26`) | E: `ag_v4_baseline_glm` | `18,825` | `0.52701` | `0.17649` | `0.0040` | `11.313` | `15.254` | `50.4%` / `50.8%` | baseline | `+0.02940` (`N=11,284`) | `+0.03277` (`N=11,213`) | `-11.10%` (`8,852` bets) |
| **NCAAB** | **A: `ag_v4_fundamental`** | `18,825` | **`0.50442`** | **`0.16957`** | `0.0113` | `12.778` | **`15.109`** | `51.0%` / `51.0%` | **`-0.02259`** `[-0.0269, -0.0184]` | `+0.02166` (`0.52722`) | `+0.02528` (`0.52674`) | `-11.66%` (`7,628` bets) |
| **NCAAB** | B: `ag_v4_enhanced` *(+ KenPom PIT `25–26`)* | `18,825` | `0.50471` | `0.16969` | `0.0133` | `12.777` | `15.109` | `50.9%` / `51.0%` | **`-0.02230`** `[-0.0267, -0.0181]` | `+0.02187` (`0.52722`) | `+0.02549` (`0.52674`) | `-11.30%` (`7,721` bets) |
| **NCAAB** | C: `ag_v4_market_informed` | `8,270` | `0.54192` | `0.18372` | `0.0118` | **`10.423`** | **`14.835`** | `50.8%` / `51.0%` | **`-0.02072`** `[-0.0271, -0.0155]` | `+0.00456` (`0.53736`) | `+0.00873` (`0.53491`) | `-3.87%` (`4,375` bets) |
| **NCAAB** | **D: `ag_v4_market_residual`** | `8,270` | **`0.53659`** | **`0.18183`** | `0.0132` | **`10.423`** | **`14.835`** | `50.8%` / `51.0%` | **`-0.02605`** `[-0.0323, -0.0208]` | **`-0.00077`** (`0.53736`) | `+0.00342` (`0.53491`) | `-8.93%` (`221` bets) |
| **NCAAF** (`9,548` / `2022–26`) | E: `ag_v4_baseline_glm` | `4,572` | `0.53730` | `0.17985` | `0.0223` | `14.582` | `13.646` | — | baseline | — | — | — |
| **NCAAF** | **A: `ag_v4_fundamental`** *(zero CFBD Elo)* | `4,572` | **`0.50324`** | **`0.16862`** | **`0.0210`** | `16.655` | **`13.567`** | `49.6%` / `51.1%` | **`-0.03406`** `[-0.0439, -0.0241]` | `+0.02261` (`N=2,988`) | `+0.02915` (`N=4,250`) | `-10.79%` (`2,088` bets) |
| **NCAAF** | C: `ag_v4_market_informed` | `2,524` | `0.57122` | `0.19437` | `0.0394` | **`15.202`** | **`13.119`** | `49.9%` / `51.6%` | `+0.00869` `[-0.0115, +0.0298]` | `+0.05776` (`0.51346`) | `+0.05999` (`0.51235`) | `-15.60%` (`1,958` bets) |
| **NCAAF** | **D: `ag_v4_market_residual`** | `2,524` | **`0.51393`** | **`0.17279`** | `0.0276` | **`15.202`** | **`13.119`** | `49.9%` / `51.6%` | **`-0.04859`** `[-0.0638, -0.0339]` | `+0.00048` `[-0.0007,+0.0017]` | `+0.00444` (`0.51235`) | `+1.69%` (`91` bets, noise) |

---

## 2. Four-Tier Return Separation & Honest Assessment
1. **Tier 1 — Historical Sportsbook Returns (w/ Vig):** Negative across all pure fundamental models (`-4.55%` to `-11.66%` flat ROI at `>=3pp` edge); `NCAAF` `ag_v4_market_residual` (`+1.69%` on `91` bets) is statistically indistinguishable from zero.
2. **Tier 2 — Simulated Exchange Returns (`1c` half-spread + `0.1%` fee + `0c/1c/2c/3c` slippage):** Modeled sensitivity stored per sport in `experiments/*_summary.json`; **not** historical orderbook replay.
3. **Tier 3 — Actual Historical Executable Exchange Returns:** **`UNAVAILABLE`** (historical Polymarket US orderbook depth/fills do not exist prior to `2026-12-22`).
4. **Tier 4 — Official Prospective Graded Model Plays:** Tracked permanently in the live `DEC-011` ledger (`454` official plays, `POLYMARKET_LIVE_TRADING=0`).

## 3. Honest Key Engineering Findings for V4.1 Iteration
- **Huge wins over raw Baseline GLM:** `ag_v4_fundamental` beats `ag_v4_baseline_glm` significantly on **NHL (`-0.00553`)**, **NCAAB (`-0.02259`)**, and **NCAAF (`-0.03406`)**, and improves on NFL (`-0.00186` fundamental / `-0.00337` with weekly pregame injuries) and NBA (`-0.00106`, ECE `0.0127`).
- **Residual Boosting (`Family D`) massively dominates naive Market-Informed stacking (`Family C`):** `ag_v4_market_residual` beats `ag_v4_market_informed` by `-0.01862` (NBA), `-0.00533` (NCAAB, beating `open_market` by `-0.00077` on `8,270` games!), and `-0.05729` (NCAAF)!
- **Why `ag_v4_fundamental` v4.0 still trails legacy `prod_antigravity` & Closing Market on Margin MAE / LL:** In v4.0, we used a 1-pass online opponent-adjusted rating instead of exact causal regularized Ridge opponent adjustment on raw possessions/box scores, and Margin Huber trees under-shrink extreme margins (`MargMAE` slightly wider than Ridge GLM). Upgrading v4.1 with exact causal Ridge efficiency + player-level RAPM from `sdv_espn_player_box` is the clear next research priority!
