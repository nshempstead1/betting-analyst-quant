# Consolidated Calendar Year 2025 Apples-to-Apples Evaluation (Antigravity, Claude & Codex)

**Generated (UTC):** `2026-12-23T21:46:30Z`  
**Decision Reference:** `DEC-025` (extending `DEC-024`)  
**Evaluation Period:** Calendar Year 2025 (`2025-01-01` through `2025-12-31`, `10,343` official eligible games)  
**Primary Stake Convention:** Flat `$100.00` per qualifying play (`487,423` plays graded at `>=1%` EV across all regimes/models)  
**Evidence Classification:** `HISTORICAL_DEVELOPMENT_EVIDENCE` (NOT an untouched blind holdout; strictly separated from live prospective DEC-011 grading)  
**Polymarket US 2025 Historical Order Book:** `UNAVAILABLE` (never fabricated; sportsbook consensus/open/close prices explicitly labeled)  
**Execution Safety:** Paper-only historical evaluation (`POLYMARKET_LIVE_TRADING=0`). No investment advice.

---

## 1. Executive Verdicts: Which Models Show Credible Signal & Did New Data Help?

1. **Against Closing Sportsbook Lines (`SPORTSBOOK_CLOSE_SIM`), ZERO pure fundamental models were profitable in 2025.** Across all 3 agents and all 5 sports on strictly matched games at `3%` EV (`$100` flat stake), every model lost `-1.48%` to `-13.02%` against closing prices (after realistic vig, zero double-vig subtraction). Beating closing lines purely from historical game/player statistics without live injury/lineup/starting-goalie news feeds was not achieved by any agent.
2. **Against Opening Sportsbook Lines (`SPORTSBOOK_OPEN_SIM`), two credible positive pockets emerged — NBA and NHL — and both scale monotonically with edge threshold (`1% → 10%`), though 95% game-clustered CIs still span zero:**
   - **NBA (`N=1,243` matched games):** Antigravity `ag_v4_1_market_residual_v4.1` led all models in accuracy (`LL 0.59612`, beating Open `0.59754` by `-0.00269`, `p=0.167`) and posted `+$4,723.36 (+2.41%)` at `3%` EV (`+$6,291.37 / +5.80%` at `10%` EV). Antigravity's pure raw-warehouse `ag_v4_1_fundamental_v4.1` (`REBUILT`) posted `+$4,282.55 (+1.77%)` at `3%` EV and climbed monotonically to **`+$9,725.49 (+6.42%)`** at `10%` EV (surviving `+1%` and `+2%` slippage at `5%` and `10%` EV).
   - **NHL (`N=1,278` matched games):** Claude `nhl_fundamental_v3.0` (`EXISTING`) posted the best matched Log-Loss (`0.67624`) and **`+$6,888.10 (+3.27%)`** at `3%` EV (`+$9,109.10 / +4.09%` on its full `1,343`-game slice; positive across ALL 5 thresholds `1%–10%`, `+5.65%` at `10%` EV). Antigravity `ag_v4_1_fundamental_v4.1` (`REBUILT`) posted `+$4,988.07 (+2.02%)` on the matched slice (`+$7,360.15 / +2.83%` on all `1,429` games; positive across ALL 5 thresholds `1%–10%`, `+4.51%` at `10%` EV).
   - **NFL (`T-24h` Discovery Lab verified-timestamp horizon, `N=75` priced games):** Open lines are `UNAVAILABLE` in historical warehouse for NFL (never substituted with Close). On the verified `T-24h` Discovery Lab consensus slice, Antigravity `ag_v4_1_enhanced_v4.1` (`REBUILT` with causal Ridge + nflverse position-weighted injuries) led all agents in matched accuracy (`LL 0.61598` on `N=255`, best Close ROI `-1.48%`) and stayed positive across all 5 thresholds at `T-24h` (`+$1,113 / +7.4%` at `3%` EV, `+$1,482 / +17.0%` at `10%` EV), though `N=75` has wide CIs spanning zero.
   - **NCAAB & NCAAF:** Claude `v3.1` led matched Log-Loss in both NCAAB (`0.46020` on `N=1,925` Nov–Dec games) and NCAAF (`0.47934` on `N=923` FBS games), while Antigravity `V4.1` beat Claude on full-year NCAAB (`0.48953` vs `0.51476`). However, **all three agents lost money at both Open and Close in NCAAB (`-4.3%` to `-7.5%`) and NCAAF (`-1.5%` to `-3.6%`) across every threshold from `1%` to `10%`**, demonstrating that raw historical box/game stats without real-time rosters/injuries/transfers cannot yet overcome college pricing.
3. **Did the newly acquired/licensed data materially improve performance? YES — measurably on accuracy and Open-line P&L, with specific caveats:**
   - **12-season `sdv_espn_player_box` (Free Raw Warehouse):** Biggest verified gain. Removing `player_box` hurt NBA Log-Loss by `+0.00379` (`p=0.030`) and wiped out `-$10,564` of NBA Open P&L (`+$4,283` → `-$6,281`); removing it from NCAAB hurt Log-Loss by `+0.00307` (`p=0.000`) and cost `-$14,839` at Open.
   - **Strictly Causal Opponent-Adjusted Ridge (`causal_ridge.py` on Raw Warehouse):** Significantly improved NCAAB (`-0.00209` LL, `p=0.000`, `+$8,874` Open P&L), NHL (`-0.00064` LL, `p=0.020`, `+$3,077` Open P&L), and NFL (`-0.00526` LL, `+$3,100` Close P&L).
   - **`nflverse` Position-Weighted Pregame Injuries:** Improved NFL Log-Loss by `-0.00362` (`0.62643 → 0.62281`) and Close P&L by `+$1,774` (`-$3,772` → `-$1,998`).
   - **Official KenPom PIT API (`Nov–Dec 2025` covered slice, `N=2,385`):** Positive incremental lift (`-0.00042` LL, Margin MAE `-0.036 pts`, Open P&L `+$862` from `-5.30%` to `-5.09%`), while Jan–Apr 2025 archives remain unavailable under current sync window (`Nov 2025..Dec 2026`).
   - **SportsDataIO Discovery Lab v2:** Provided `295,298` verified-timestamp historical line-movement observations (`T-24h / T-60m / T-5m` benchmarks), while its `103,197` historical projections remain **strictly excluded** from confirmatory training/backtests (`DEC-019`: unverifiable historical PIT revision status).
   - **Antigravity V4.0 → V4.1 Rebuild Net Effect:** Improved Log-Loss in `5/5` sports, flipped NBA Open P&L by **`+$14,625`** (`-$10,342` → `+$4,283`), and cut NCAAB Open losses by **`+$22,879`** (`-$87,420` → `-$64,541`).

---

## 2. Strict 3-Agent Matched Identical-Game Comparison (Flat `$100` Stakes at `3%` EV)

Every row within a sport is evaluated on the **exact identical set of `N` games** where Antigravity, Claude, and Codex all emitted valid strictly pregame forecasts. `EXISTING_MODEL_REPLAY` vs `REBUILT_NEW_DATA_MODEL` is explicitly tagged. Codex `U02` (trained into 2026) is **strictly excluded** from 2025 OOS.

| Sport | Identical Games (`N`) | Agent | Model Version | Build Class | Acc % | Log-Loss | Brier | Open 3% EV (`Plays \| P&L \| ROI`) | Close 3% EV (`Plays \| P&L \| ROI`) |
|---|---:|---|---|---|---:|---:|---:|---|---|
| NFL | 255 | antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | 63.53% | **0.61598** | 0.21442 | UNAVAILABLE | 503 / -$743.73 (-1.48%) |
| NFL | 255 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | 62.75% | **0.61889** | 0.21569 | UNAVAILABLE | 512 / -$1,998.90 (-3.90%) |
| NFL | 255 | claude | `nfl_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | 64.31% | **0.63357** | 0.22171 | UNAVAILABLE | 507 / -$2,401.55 (-4.74%) |
| NFL | 255 | codex | `codex_nfl_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | 62.35% | **0.63934** | 0.22495 | UNAVAILABLE | 537 / -$2,548.07 (-4.75%) |
| NFL | 255 | codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | 63.92% | **0.65193** | 0.22968 | UNAVAILABLE | 520 / -$6,772.53 (-13.02%) |
| NBA | 1,243 | antigravity | `ag_v4_1_market_residual_v4.1` | `REBUILT_NEW_DATA_MODEL` | 68.14% | **0.59612** | 0.20539 | 1,962 / +$4,723.36 (+2.41%) | 2,334 / -$13,661.69 (-5.85%) |
| NBA | 1,243 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | 67.34% | **0.60135** | 0.20766 | 2,418 / +$4,282.55 (+1.77%) | 2,539 / -$15,844.55 (-6.24%) |
| NBA | 1,243 | claude | `nba_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | 67.02% | **0.60828** | 0.21038 | 2,518 / -$7,829.13 (-3.11%) | 2,636 / -$15,236.22 (-5.78%) |
| NBA | 1,243 | codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | 65.97% | **0.61374** | 0.21312 | 2,418 / -$1,715.75 (-0.71%) | 2,520 / -$17,306.66 (-6.87%) |
| NHL | 1,278 | claude | `nhl_fundamental_v3.0` | `EXISTING_MODEL_REPLAY` | 54.93% | **0.67624** | 0.24190 | 2,108 / +$6,888.10 (+3.27%) | 1,964 / -$3,262.67 (-1.66%) |
| NHL | 1,278 | claude | `nhl_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | 55.40% | **0.67783** | 0.24248 | 2,256 / +$2,122.49 (+0.94%) | 2,441 / -$4,762.56 (-1.95%) |
| NHL | 1,278 | codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | 56.03% | **0.67796** | 0.24265 | 2,065 / -$5,834.17 (-2.83%) | 2,125 / -$10,778.18 (-5.07%) |
| NHL | 1,278 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | 57.98% | **0.68097** | 0.24388 | 2,466 / +$4,988.07 (+2.02%) | 2,478 / -$6,039.84 (-2.44%) |
| NCAAB | 1,925 | claude | `ncaab_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | 76.26% | **0.46020** | 0.15338 | 3,428 / -$21,193.73 (-6.18%) | 3,652 / -$21,669.70 (-5.93%) |
| NCAAB | 1,925 | codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | 76.26% | **0.47247** | 0.15824 | 3,823 / -$1,955.50 (-0.51%) | 3,775 / -$17,420.42 (-4.61%) |
| NCAAB | 1,925 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | 75.53% | **0.48679** | 0.16176 | 4,209 / -$19,155.65 (-4.55%) | 4,189 / -$30,469.57 (-7.27%) |
| NCAAB | 1,925 | antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | 75.58% | **0.48687** | 0.16174 | 4,219 / -$18,127.11 (-4.30%) | 4,209 / -$30,263.99 (-7.19%) |
| NCAAF | 923 | claude | `ncaaf_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | 75.19% | **0.47934** | 0.15957 | 1,835 / -$4,782.60 (-2.61%) | 1,827 / -$6,369.96 (-3.49%) |
| NCAAF | 923 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | 75.73% | **0.48699** | 0.16276 | 1,800 / -$4,724.82 (-2.62%) | 1,801 / -$6,506.36 (-3.61%) |
| NCAAF | 923 | codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | 73.46% | **0.49880** | 0.16827 | 1,907 / -$2,947.03 (-1.55%) | 1,927 / -$3,976.09 (-2.06%) |
| NCAAF | 923 | codex | `codex_ncaaf_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | 74.97% | **0.50442** | 0.16819 | 1,936 / -$3,808.46 (-1.97%) | 1,963 / -$4,048.58 (-2.06%) |

> **Important Coverage Note on Matched Intersections:** In NCAAB (`N=1,925`), Codex `codex_full_3.1.0` only emitted forecasts for Nov–Dec 2025 (`2025-26` early season); full-year `6,359`-game Antigravity vs Claude comparisons appear in Section 3 below. In NFL (`N=255`), regular-season 2025 games had `0%` warehouse Open coverage (Close `100%`, Discovery Lab `T-24h` `75` games).

---

## 3. Master Accuracy, Calibration, Market Benchmark & Provenance Matrix (All 62 Evaluated Variants)

Includes exact eligible vs predicted game counts, verifiable pregame price coverage (`Open %`, `Close %`, `Discovery Lab verified-TS %`), ML accuracy, Log-Loss, Brier, ECE, calibration slope/intercept, Margin/Total MAE, paired Log-Loss delta vs Opening & Closing sportsbook benchmarks (`ΔLL < 0` beats market), training cutoffs, dataset release IDs, and feature availability guarantees.

### 3.1 NFL (`285` Official CY 2025 Eligible Games)

| Agent | Model Version | Family | Build Class | Pred / Elig | Open% / Close% / DLab% | Acc% | LL | Brier | ECE | Cal Slope | Margin MAE | Total MAE | ΔLL vs Open | ΔLL vs Close |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| antigravity | `ag_v4_1_enhanced_v4.1` | `ENHANCED` | `REBUILT_NEW_DATA_MODEL` | 284/285 | 0.0% / 99.6% / 89.5% | 63.73% | 0.62281 | 0.21744 | 0.0421 | 1.018 | 10.195 | 10.537 | UNAVAILABLE | +0.01247 (mkt 0.61034, p=0.227, n=284) |
| antigravity | `ag_v4_1_fundamental_v4.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 284/285 | 0.0% / 99.6% / 89.5% | 63.03% | 0.62643 | 0.21900 | 0.0491 | 1.018 | 10.245 | 10.478 | UNAVAILABLE | +0.01609 (mkt 0.61034, p=0.133, n=284) |
| antigravity | `ag_v4_enhanced_v4.0` | `ENHANCED` | `EXISTING_MODEL_REPLAY` | 284/285 | 0.0% / 99.6% / 89.5% | 63.73% | 0.62942 | 0.22037 | 0.0596 | 0.979 | 10.878 | 10.687 | UNAVAILABLE | +0.01908 (mkt 0.61034, p=0.073, n=284) |
| antigravity | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 284/285 | 0.0% / 99.6% / 89.5% | 63.38% | 0.63032 | 0.22077 | 0.0364 | 1.011 | 10.900 | 10.691 | UNAVAILABLE | +0.01999 (mkt 0.61034, p=0.073, n=284) |
| antigravity | `ag_v4_1_no_causal_ridge` | `ABLATION` | `CONTROLLED_ABLATION` | 284/285 | 0.0% / 99.6% / 89.5% | 62.32% | 0.63169 | 0.22104 | 0.0427 | 0.940 | 10.295 | 10.529 | UNAVAILABLE | +0.02135 (mkt 0.61034, p=0.040, n=284) |
| antigravity | `ag_v4_baseline_glm` | `BASELINE` | `EXISTING_BASELINE` | 284/285 | 0.0% / 99.6% / 89.5% | 61.27% | 0.64338 | 0.22614 | 0.0446 | 0.874 | 10.429 | 10.742 | UNAVAILABLE | +0.03304 (mkt 0.61034, p=0.000, n=284) |
| claude | `nfl_fundamental_v3.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 285/285 | 0.0% / 100.0% / 89.8% | 63.03% | 0.64163 | 0.22548 | 0.0385 | 1.055 | 10.333 | 10.477 | UNAVAILABLE | +0.03129 (mkt 0.61034, p=0.007, n=284) |
| codex | `codex_nfl_enhanced_U01` | `ENHANCED` | `REBUILT_NEW_DATA_MODEL` | 255/285 | 0.0% / 89.5% / 89.5% | 62.75% | 0.63917 | 0.22464 | 0.0682 | 1.183 | 10.346 | 10.731 | UNAVAILABLE | +0.02750 (mkt 0.61167, p=0.027, n=255) |
| codex | `codex_nfl_raw_only_U01` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 255/285 | 0.0% / 89.5% / 89.5% | 62.35% | 0.63934 | 0.22495 | 0.0720 | 1.241 | 10.331 | 10.734 | UNAVAILABLE | +0.02767 (mkt 0.61167, p=0.033, n=255) |
| codex | `codex_full_3.1.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 284/285 | 0.0% / 99.6% / 89.5% | 63.73% | 0.65518 | 0.23124 | 0.0603 | 0.765 | 10.638 | 10.426 | UNAVAILABLE | +0.04484 (mkt 0.61034, p=0.000, n=284) |

### 3.2 NBA (`1,336` Official CY 2025 Eligible Games)

| Agent | Model Version | Family | Build Class | Pred / Elig | Open% / Close% / DLab% | Acc% | LL | Brier | ECE | Cal Slope | Margin MAE | Total MAE | ΔLL vs Open | ΔLL vs Close |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| antigravity | `ag_v4_1_market_residual_v4.1` | `MARKET_RESIDUAL` | `REBUILT_NEW_DATA_MODEL` | 1,243/1,336 | 92.6% / 92.1% / 27.7% | 68.14% | 0.59612 | 0.20539 | 0.0265 | 0.989 | 11.013 | 14.808 | -0.00269 (mkt 0.59754, p=0.167, n=1237) | +0.00727 (mkt 0.58818, p=0.060, n=1231) |
| antigravity | `ag_v4_market_residual_v4.0` | `MARKET_RESIDUAL` | `EXISTING_MODEL_REPLAY` | 1,243/1,336 | 92.6% / 92.1% / 27.7% | 68.30% | 0.59857 | 0.20630 | 0.0317 | 0.960 | 12.232 | 15.495 | -0.00008 (mkt 0.59754, p=0.960, n=1237) | +0.00991 (mkt 0.58818, p=0.007, n=1231) |
| antigravity | `ag_v4_1_fundamental_v4.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 1,336/1,336 | 92.6% / 92.1% / 27.7% | 66.92% | 0.60527 | 0.20941 | 0.0157 | 0.972 | 11.119 | 15.004 | +0.00221 (mkt 0.59754, p=0.667, n=1237) | +0.01220 (mkt 0.58818, p=0.033, n=1231) |
| antigravity | `ag_v4_1_no_causal_ridge` | `ABLATION` | `CONTROLLED_ABLATION` | 1,336/1,336 | 92.6% / 92.1% / 27.7% | 66.54% | 0.60550 | 0.20941 | 0.0167 | 0.946 | 11.114 | 15.010 | +0.00220 (mkt 0.59754, p=0.667, n=1237) | +0.01218 (mkt 0.58818, p=0.027, n=1231) |
| antigravity | `ag_v4_1_no_player_box` | `ABLATION` | `CONTROLLED_ABLATION` | 1,336/1,336 | 92.6% / 92.1% / 27.7% | 65.49% | 0.60906 | 0.21093 | 0.0233 | 0.940 | 11.175 | 15.014 | +0.00592 (mkt 0.59754, p=0.313, n=1237) | +0.01587 (mkt 0.58818, p=0.007, n=1231) |
| antigravity | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 1,336/1,336 | 92.6% / 92.1% / 27.7% | 65.94% | 0.60987 | 0.21106 | 0.0121 | 0.972 | 12.362 | 17.451 | +0.00681 (mkt 0.59754, p=0.280, n=1237) | +0.01684 (mkt 0.58818, p=0.013, n=1231) |
| antigravity | `ag_v4_baseline_glm` | `BASELINE` | `EXISTING_BASELINE` | 1,336/1,336 | 92.6% / 92.1% / 27.7% | 66.02% | 0.61518 | 0.21349 | 0.0221 | 0.944 | 11.282 | 17.823 | +0.01133 (mkt 0.59754, p=0.040, n=1237) | +0.02137 (mkt 0.58818, p=0.000, n=1231) |
| claude | `nba_players_v3.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 1,243/1,336 | 92.6% / 92.1% / 27.7% | 67.02% | 0.60828 | 0.21038 | 0.0237 | 1.127 | 11.107 | 14.960 | +0.01007 (mkt 0.59754, p=0.040, n=1237) | +0.01978 (mkt 0.58818, p=0.000, n=1231) |
| codex | `codex_informed_3.1.0` | `MARKET_INFORMED` | `EXISTING_MODEL_REPLAY` | 1,243/1,336 | 92.6% / 92.1% / 27.7% | 68.46% | 0.59833 | 0.20618 | 0.0307 | 1.013 | 10.948 | 14.594 | -0.00026 (mkt 0.59754, p=0.887, n=1237) | +0.00964 (mkt 0.58818, p=0.000, n=1231) |
| codex | `codex_residual_open_3.1.0` | `MARKET_RESIDUAL` | `EXISTING_MODEL_REPLAY` | 1,243/1,336 | 92.6% / 92.1% / 27.7% | 68.54% | 0.59856 | 0.20629 | 0.0301 | 1.009 | 10.950 | 14.594 | -0.00003 (mkt 0.59754, p=0.973, n=1237) | +0.00987 (mkt 0.58818, p=0.000, n=1231) |
| codex | `codex_full_3.1.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 1,243/1,336 | 92.6% / 92.1% / 27.7% | 65.97% | 0.61374 | 0.21312 | 0.0271 | 0.999 | 11.245 | 14.747 | +0.01518 (mkt 0.59754, p=0.013, n=1237) | +0.02513 (mkt 0.58818, p=0.000, n=1231) |
| codex | `codex_nba_enhanced_U01` | `ENHANCED` | `REBUILT_NEW_DATA_MODEL` | 497/1,336 | 36.8% / 36.3% / 27.7% | 65.79% | 0.61435 | 0.21288 | 0.0251 | 1.222 | 10.863 | 15.705 | -0.00641 (mkt 0.61824, p=0.600, n=491) | +0.00049 (mkt 0.61269, p=0.980, n=485) |
| codex | `codex_nba_raw_only_U01` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 497/1,336 | 36.8% / 36.3% / 27.7% | 65.39% | 0.61435 | 0.21289 | 0.0364 | 1.222 | 10.865 | 15.733 | -0.00648 (mkt 0.61824, p=0.593, n=491) | +0.00043 (mkt 0.61269, p=0.980, n=485) |

### 3.3 NHL (`1,429` Official CY 2025 Eligible Games)

| Agent | Model Version | Family | Build Class | Pred / Elig | Open% / Close% / DLab% | Acc% | LL | Brier | ECE | Cal Slope | Margin MAE | Total MAE | ΔLL vs Open | ΔLL vs Close |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| antigravity | `ag_v4_1_fundamental_v4.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 1,429/1,429 | 94.0% / 94.0% / 32.5% | 57.87% | 0.68124 | 0.24403 | 0.0315 | 0.620 | 2.131 | 1.872 | +0.00767 (mkt 0.67326, p=0.133, n=1343) | +0.01175 (mkt 0.66918, p=0.013, n=1343) |
| antigravity | `ag_v4_1_no_causal_ridge` | `ABLATION` | `CONTROLLED_ABLATION` | 1,266/1,429 | 88.5% / 88.5% / 31.4% | 57.42% | 0.68188 | 0.24422 | 0.0316 | 0.607 | 2.141 | 1.895 | +0.01059 (mkt 0.67095, p=0.040, n=1264) | +0.01441 (mkt 0.66713, p=0.000, n=1264) |
| antigravity | `ag_v4_baseline_glm` | `BASELINE` | `EXISTING_BASELINE` | 1,429/1,429 | 94.0% / 94.0% / 32.5% | 55.56% | 0.68258 | 0.24482 | 0.0219 | 0.805 | 2.162 | 1.868 | +0.00939 (mkt 0.67326, p=0.020, n=1343) | +0.01347 (mkt 0.66918, p=0.000, n=1343) |
| antigravity | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 1,429/1,429 | 94.0% / 94.0% / 32.5% | 58.15% | 0.68277 | 0.24470 | 0.0406 | 0.570 | 2.142 | 1.864 | +0.00917 (mkt 0.67326, p=0.093, n=1343) | +0.01325 (mkt 0.66918, p=0.013, n=1343) |
| claude | `nhl_fundamental_v3.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 1,343/1,429 | 94.0% / 94.0% / 32.5% | 54.95% | 0.67552 | 0.24157 | 0.0476 | 0.801 | 2.109 | 1.870 | +0.00226 (mkt 0.67326, p=0.573, n=1343) | +0.00634 (mkt 0.66918, p=0.080, n=1343) |
| claude | `nhl_players_v3.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 1,278/1,429 | 89.4% / 89.4% / 32.4% | 55.40% | 0.67783 | 0.24248 | 0.0269 | 1.214 | 2.190 | 1.843 | +0.00494 (mkt 0.67289, p=0.093, n=1278) | +0.00899 (mkt 0.66884, p=0.000, n=1278) |
| codex | `codex_informed_3.1.0` | `MARKET_INFORMED` | `EXISTING_MODEL_REPLAY` | 1,343/1,429 | 94.0% / 94.0% / 32.5% | 56.89% | 0.67289 | 0.24019 | 0.0248 | 0.902 | 2.086 | 1.892 | -0.00038 (mkt 0.67326, p=0.607, n=1343) | +0.00370 (mkt 0.66918, p=0.027, n=1343) |
| codex | `codex_residual_open_3.1.0` | `MARKET_RESIDUAL` | `EXISTING_MODEL_REPLAY` | 1,343/1,429 | 94.0% / 94.0% / 32.5% | 57.04% | 0.67317 | 0.24032 | 0.0208 | 0.895 | 2.086 | 1.892 | -0.00009 (mkt 0.67326, p=0.887, n=1343) | +0.00399 (mkt 0.66918, p=0.013, n=1343) |
| codex | `codex_full_3.1.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 1,343/1,429 | 94.0% / 94.0% / 32.5% | 56.22% | 0.67700 | 0.24222 | 0.0328 | 0.788 | 2.110 | 1.888 | +0.00374 (mkt 0.67326, p=0.247, n=1343) | +0.00782 (mkt 0.66918, p=0.033, n=1343) |
| codex | `codex_nhl_enhanced_U01` | `ENHANCED` | `REBUILT_NEW_DATA_MODEL` | 568/1,429 | 39.7% / 39.7% / 29.3% | 54.05% | 0.68742 | 0.24715 | 0.0339 | 0.732 | 2.220 | 1.842 | +0.00397 (mkt 0.68345, p=0.387, n=568) | +0.00922 (mkt 0.67820, p=0.047, n=568) |
| codex | `codex_nhl_raw_only_U01` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 568/1,429 | 39.7% / 39.7% / 29.3% | 52.64% | 0.69073 | 0.24888 | 0.0456 | 0.726 | 2.241 | 1.842 | +0.00728 (mkt 0.68345, p=0.180, n=568) | +0.01253 (mkt 0.67820, p=0.013, n=568) |

### 3.4 NCAAB (`6,359` Official CY 2025 Eligible Games)

| Agent | Model Version | Family | Build Class | Pred / Elig | Open% / Close% / DLab% | Acc% | LL | Brier | ECE | Cal Slope | Margin MAE | Total MAE | ΔLL vs Open | ΔLL vs Close |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| antigravity | `ag_v4_1_fundamental_v4.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 6,359/6,359 | 88.1% / 87.4% / 0.0% | 75.12% | 0.48953 | 0.16377 | 0.0108 | 1.060 | 9.978 | 13.711 | +0.02198 (mkt 0.51691, p=0.000, n=5600) | +0.02675 (mkt 0.51404, p=0.000, n=5558) |
| antigravity | `ag_v4_1_enhanced_v4.1` | `ENHANCED` | `REBUILT_NEW_DATA_MODEL` | 6,359/6,359 | 88.1% / 87.4% / 0.0% | 75.03% | 0.48979 | 0.16381 | 0.0086 | 1.060 | 9.978 | 13.710 | +0.02216 (mkt 0.51691, p=0.000, n=5600) | +0.02694 (mkt 0.51404, p=0.000, n=5558) |
| antigravity | `ag_v4_enhanced_v4.0` | `ENHANCED` | `EXISTING_MODEL_REPLAY` | 6,359/6,359 | 88.1% / 87.4% / 0.0% | 74.96% | 0.49030 | 0.16384 | 0.0082 | 1.062 | 13.148 | 15.457 | +0.02228 (mkt 0.51691, p=0.000, n=5600) | +0.02716 (mkt 0.51404, p=0.000, n=5558) |
| antigravity | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 6,359/6,359 | 88.1% / 87.4% / 0.0% | 75.31% | 0.49052 | 0.16382 | 0.0123 | 1.061 | 13.148 | 15.458 | +0.02231 (mkt 0.51691, p=0.000, n=5600) | +0.02719 (mkt 0.51404, p=0.000, n=5558) |
| antigravity | `ag_v4_1_no_causal_ridge` | `ABLATION` | `CONTROLLED_ABLATION` | 6,359/6,359 | 88.1% / 87.4% / 0.0% | 75.01% | 0.49162 | 0.16438 | 0.0112 | 1.059 | 10.084 | 13.714 | +0.02349 (mkt 0.51691, p=0.000, n=5600) | +0.02819 (mkt 0.51404, p=0.000, n=5558) |
| antigravity | `ag_v4_1_no_player_box` | `ABLATION` | `CONTROLLED_ABLATION` | 6,359/6,359 | 88.1% / 87.4% / 0.0% | 74.92% | 0.49260 | 0.16457 | 0.0082 | 1.061 | 10.121 | 13.750 | +0.02447 (mkt 0.51691, p=0.000, n=5600) | +0.02922 (mkt 0.51404, p=0.000, n=5558) |
| antigravity | `ag_v4_market_residual_v4.0` | `MARKET_RESIDUAL` | `EXISTING_MODEL_REPLAY` | 4,738/6,359 | 73.5% / 72.8% / 0.0% | 74.44% | 0.50878 | 0.17058 | 0.0249 | 1.193 | 10.824 | 14.709 | -0.00089 (mkt 0.50882, p=0.067, n=4673) | +0.00432 (mkt 0.50624, p=0.000, n=4631) |
| antigravity | `ag_v4_1_market_residual_v4.1` | `MARKET_RESIDUAL` | `REBUILT_NEW_DATA_MODEL` | 4,738/6,359 | 73.5% / 72.8% / 0.0% | 73.91% | 0.51119 | 0.17143 | 0.0200 | 1.186 | 9.379 | 13.478 | +0.00147 (mkt 0.50882, p=0.213, n=4673) | +0.00653 (mkt 0.50624, p=0.000, n=4631) |
| antigravity | `ag_v4_baseline_glm` | `BASELINE` | `EXISTING_BASELINE` | 6,359/6,359 | 88.1% / 87.4% / 0.0% | 74.65% | 0.51357 | 0.17097 | 0.0111 | 1.074 | 11.482 | 15.582 | +0.02900 (mkt 0.51691, p=0.000, n=5600) | +0.03350 (mkt 0.51404, p=0.000, n=5558) |
| claude | `ncaab_fundamental_v3.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 5,809/6,359 | 88.1% / 87.4% / 0.0% | 73.33% | 0.51476 | 0.17327 | 0.0284 | 1.211 | 9.134 | 13.443 | +0.00908 (mkt 0.51691, p=0.000, n=5600) | +0.01425 (mkt 0.51404, p=0.000, n=5558) |
| codex | `codex_ncaab_enhanced_U01` | `ENHANCED` | `REBUILT_NEW_DATA_MODEL` | 2,745/6,359 | 31.5% / 30.8% / 0.0% | 79.42% | 0.42204 | 0.13748 | 0.0273 | 1.188 | 12.550 | 14.575 | +0.07075 (mkt 0.45215, p=0.000, n=2002) | +0.07780 (mkt 0.44955, p=0.000, n=1960) |
| codex | `codex_ncaab_raw_only_U01` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 2,745/6,359 | 31.5% / 30.8% / 0.0% | 79.31% | 0.42217 | 0.13753 | 0.0311 | 1.209 | 12.603 | 14.585 | +0.07028 (mkt 0.45215, p=0.000, n=2002) | +0.07725 (mkt 0.44955, p=0.000, n=1960) |
| codex | `codex_full_3.1.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 1,939/6,359 | 27.3% / 26.9% / 0.0% | 76.43% | 0.46921 | 0.15711 | 0.0374 | 0.930 | 11.916 | 14.171 | +0.02887 (mkt 0.46970, p=0.000, n=1738) | +0.03587 (mkt 0.46570, p=0.000, n=1711) |
| codex | `codex_residual_open_3.1.0` | `MARKET_RESIDUAL` | `EXISTING_MODEL_REPLAY` | 1,803/6,359 | 27.3% / 26.9% / 0.0% | 76.93% | 0.47383 | 0.15687 | 0.0301 | 1.217 | 10.448 | 13.931 | +0.00076 (mkt 0.46970, p=0.253, n=1738) | +0.00715 (mkt 0.46570, p=0.000, n=1711) |
| codex | `codex_informed_3.1.0` | `MARKET_INFORMED` | `EXISTING_MODEL_REPLAY` | 1,803/6,359 | 27.3% / 26.9% / 0.0% | 76.76% | 0.47401 | 0.15724 | 0.0258 | 1.193 | 10.486 | 13.930 | +0.00101 (mkt 0.46970, p=0.467, n=1738) | +0.00748 (mkt 0.46570, p=0.000, n=1711) |
| codex | `codex_ncaab_kenpom_enhanced_v4` | `ENHANCED` | `REBUILT_NEW_DATA_MODEL` | 1,352/6,359 | 20.4% / 20.1% / 0.0% | 75.59% | 0.49135 | 0.16439 | 0.0284 | 1.130 | — | — | +0.00634 (mkt 0.48059, p=0.073, n=1297) | +0.01326 (mkt 0.47463, p=0.000, n=1280) |

### 3.5 NCAAF (`934` Official CY 2025 Eligible Games)

| Agent | Model Version | Family | Build Class | Pred / Elig | Open% / Close% / DLab% | Acc% | LL | Brier | ECE | Cal Slope | Margin MAE | Total MAE | ΔLL vs Open | ΔLL vs Close |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| antigravity | `ag_v4_1_fundamental_v4.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 934/934 | 87.2% / 86.7% / 0.0% | 75.59% | 0.48807 | 0.16323 | 0.0210 | 1.122 | 12.295 | 12.623 | +0.01653 (mkt 0.51759, p=0.013, n=814) | +0.02149 (mkt 0.51427, p=0.000, n=810) |
| antigravity | `ag_v4_1_no_causal_ridge` | `ABLATION` | `CONTROLLED_ABLATION` | 934/934 | 87.2% / 86.7% / 0.0% | 75.80% | 0.48826 | 0.16324 | 0.0287 | 1.105 | 12.306 | 12.627 | +0.01651 (mkt 0.51759, p=0.013, n=814) | +0.02152 (mkt 0.51427, p=0.000, n=810) |
| antigravity | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 934/934 | 87.2% / 86.7% / 0.0% | 76.45% | 0.49227 | 0.16430 | 0.0269 | 1.098 | 16.916 | 13.267 | +0.01914 (mkt 0.51759, p=0.007, n=814) | +0.02412 (mkt 0.51427, p=0.000, n=810) |
| antigravity | `ag_v4_market_residual_v4.0` | `MARKET_RESIDUAL` | `EXISTING_MODEL_REPLAY` | 849/934 | 87.2% / 86.4% / 0.0% | 74.91% | 0.51483 | 0.17287 | 0.0335 | 1.077 | 15.267 | 13.124 | +0.00113 (mkt 0.51759, p=0.300, n=814) | +0.00619 (mkt 0.51601, p=0.087, n=807) |
| antigravity | `ag_v4_1_market_residual_v4.1` | `MARKET_RESIDUAL` | `REBUILT_NEW_DATA_MODEL` | 849/934 | 87.2% / 86.4% / 0.0% | 74.20% | 0.51547 | 0.17278 | 0.0245 | 1.140 | 12.233 | 12.756 | +0.00093 (mkt 0.51759, p=0.633, n=814) | +0.00593 (mkt 0.51601, p=0.127, n=807) |
| antigravity | `ag_v4_baseline_glm` | `BASELINE` | `EXISTING_BASELINE` | 934/934 | 87.2% / 86.7% / 0.0% | 74.52% | 0.51600 | 0.17221 | 0.0352 | 1.154 | 14.315 | 13.334 | +0.03918 (mkt 0.51759, p=0.000, n=814) | +0.04315 (mkt 0.51427, p=0.000, n=810) |
| claude | `ncaaf_fundamental_v3.1` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 933/934 | 87.0% / 86.6% / 0.0% | 75.35% | 0.47993 | 0.15975 | 0.0442 | 1.351 | 12.396 | 12.943 | +0.00855 (mkt 0.51664, p=0.187, n=813) | +0.01250 (mkt 0.51457, p=0.040, n=809) |
| codex | `codex_full_3.1.0` | `FUNDAMENTAL` | `EXISTING_MODEL_REPLAY` | 934/934 | 87.2% / 86.7% / 0.0% | 73.55% | 0.49977 | 0.16861 | 0.0213 | 1.087 | 12.645 | 12.752 | +0.03034 (mkt 0.51759, p=0.000, n=814) | +0.03600 (mkt 0.51427, p=0.000, n=810) |
| codex | `codex_ncaaf_raw_only_U01` | `FUNDAMENTAL` | `REBUILT_NEW_DATA_MODEL` | 923/934 | 86.0% / 85.5% / 0.0% | 74.43% | 0.50433 | 0.16792 | 0.0536 | 1.268 | 13.520 | 12.787 | +0.03342 (mkt 0.51661, p=0.000, n=803) | +0.03544 (mkt 0.51600, p=0.000, n=799) |
| codex | `codex_ncaaf_enhanced_U01` | `ENHANCED` | `REBUILT_NEW_DATA_MODEL` | 923/934 | 86.0% / 85.5% / 0.0% | 74.97% | 0.50442 | 0.16819 | 0.0444 | 1.225 | 13.459 | 12.755 | +0.03360 (mkt 0.51661, p=0.000, n=803) | +0.03562 (mkt 0.51600, p=0.000, n=799) |
| codex | `codex_informed_3.1.0` | `MARKET_INFORMED` | `EXISTING_MODEL_REPLAY` | 849/934 | 87.2% / 86.4% / 0.0% | 74.09% | 0.51355 | 0.17222 | 0.0239 | 1.153 | 11.947 | 12.764 | -0.00041 (mkt 0.51759, p=0.760, n=814) | +0.00476 (mkt 0.51601, p=0.173, n=807) |
| codex | `codex_residual_open_3.1.0` | `MARKET_RESIDUAL` | `EXISTING_MODEL_REPLAY` | 849/934 | 87.2% / 86.4% / 0.0% | 74.68% | 0.51365 | 0.17231 | 0.0290 | 1.108 | 11.964 | 12.764 | -0.00016 (mkt 0.51759, p=0.640, n=814) | +0.00489 (mkt 0.51601, p=0.113, n=807) |

### 3.6 Exact Training Cutoffs, Dataset Versions, Feature Availability & Anti-Optimization Policy

| Agent | Model Family / Series | Build Class | Dataset Version / Release ID | Exact Training Cutoff | Feature Availability Guarantee | Selection vs Validation Window Policy |
|---|---|---|---|---|---|---|
| antigravity | `ag_v4_1_fundamental_v4.1` (series) | `REBUILT_NEW_DATA_MODEL` | `raw_v2_20261223T123039Z_814111` | `expanding_chronological_lt_game_date` | Strictly causal < block_start_date Ridge + shift(1) 12-season player-box + own NHL xG | Expanding chronological walk-forward (train < eval_season; NonNegativeLogitStacker) |
| antigravity | `ag_v4_1_no_causal_ridge` (series) | `CONTROLLED_ABLATION` | `raw_v2_20261223T123039Z_814111` | `2024-12-31` | Strictly < quarter_start; all ridge_* columns removed | Quarterly CY25 expanding walk-forward (train < quarter_start) |
| antigravity | `ag_v4_baseline_glm` (series) | `EXISTING_BASELINE` | `raw_v2_20261223T123039Z_814111` | `2024-06-17` | Strictly prior completed game_date (< game_date) | Expanding chronological walk-forward (train < eval_season; frozen L2 GLM) |
| antigravity | `ag_v4_fundamental_v4.0` (series) | `EXISTING_MODEL_REPLAY` | `raw_v2_20261223T123039Z_814111` | `2024-06-17` | Strictly prior completed game_date (shift(1) EWMA + own NHL xG) | Expanding chronological walk-forward (train < eval_season; inner-val 80/20 split) |
| antigravity | `ag_v4_baseline_glm` (series) | `EXISTING_BASELINE` | `raw_v2_20261223T123039Z_814111` | `2024-04-08` | Strictly prior completed game_date (< game_date) | Expanding chronological walk-forward (train < eval_season; frozen L2 GLM) |
| antigravity | `ag_v4_enhanced_v4.0` (series) | `EXISTING_MODEL_REPLAY` | `raw_v2_20261223T123039Z_814111` | `2024-04-08` | Prior completed game_date (Note: V4.0 KenPom *.json glob loaded 0 historical KP rows) | Expanding chronological walk-forward (train < eval_season) |
| antigravity | `ag_v4_market_residual_v4.0` (series) | `EXISTING_MODEL_REPLAY` | `raw_v2_20261223T123039Z_814111` | `2025-01-19` | Prior completed game_date + historical opening quote | Expanding chronological walk-forward (init=logit(open)) |
| antigravity | `ag_v4_baseline_glm` (series) | `EXISTING_BASELINE` | `raw_v2_20261223T123039Z_814111` | `2024-10-30` | Strictly prior completed game_date (< game_date) | Expanding chronological walk-forward (train < eval_season; frozen L2 GLM) |
| antigravity | `ag_v4_fundamental_v4.0` (series) | `EXISTING_MODEL_REPLAY` | `raw_v2_20261223T123039Z_814111` | `2024-10-30` | Strictly prior completed game_date (shift(1) EWMA + own NHL xG) | Expanding chronological walk-forward (train < eval_season; inner-val 80/20 split) |
| antigravity | `ag_v4_1_no_causal_ridge` (series) | `CONTROLLED_ABLATION` | `raw_v2_20261223T123039Z_814111` | `2024-12-30` | Strictly < quarter_start; all ridge_* columns removed | Quarterly CY25 expanding walk-forward (train < quarter_start) |
| antigravity | `ag_v4_baseline_glm` (series) | `EXISTING_BASELINE` | `raw_v2_20261223T123039Z_814111` | `2024-11-14` | Strictly prior completed game_date (< game_date) | Expanding chronological walk-forward (train < eval_season; frozen L2 GLM) |
| antigravity | `ag_v4_enhanced_v4.0` (series) | `EXISTING_MODEL_REPLAY` | `raw_v2_20261223T123039Z_814111` | `2024-11-14` | Prior completed game_date (Note: V4.0 KenPom *.json glob loaded 0 historical KP rows) | Expanding chronological walk-forward (train < eval_season) |
| antigravity | `ag_v4_baseline_glm` (series) | `EXISTING_BASELINE` | `raw_v2_20261223T123039Z_814111` | `2024-04-18` | Strictly prior completed game_date (< game_date) | Expanding chronological walk-forward (train < eval_season; frozen L2 GLM) |
| antigravity | `ag_v4_fundamental_v4.0` (series) | `EXISTING_MODEL_REPLAY` | `raw_v2_20261223T123039Z_814111` | `2024-04-18` | Strictly prior completed game_date (shift(1) EWMA + own NHL xG) | Expanding chronological walk-forward (train < eval_season; inner-val 80/20 split) |
| claude | `nba_players_v3.1` (series) | `REBUILT_NEW_DATA_MODEL` | `raw_warehouse` | `2024-season-frozen-online` | Strictly prior finished games (`usual` 5-game rotation; tonight's inactives/minutes excluded) | Tuned 2020-24 (EXP-004/019); frozen online filter on 2025-26 (strict pregame `usual` mode) |
| claude | `ncaaf_fundamental_v3.1` (series) | `REBUILT_NEW_DATA_MODEL` | `raw_warehouse` | `2022-season-frozen-online` | Strictly prior completed games (< game_date) | Tuned 2018-22 (EXP-021); frozen online filter on 2023-25 |
| claude | `nhl_fundamental_v3.0` (series) | `EXISTING_MODEL_REPLAY` | `nhl_box_v3_0` | `2024-season-frozen-online` | Strictly prior finished games (expected goalie from prior starts, no confirmed starters) | Tuned 2021-24; frozen sequential online filter on 2024-26 (expected goalie mode) |
| claude | `nhl_players_v3.1` (series) | `REBUILT_NEW_DATA_MODEL` | `raw_warehouse+nhl_shifts` | `2023-xg-frozen-descriptive` | Strictly prior game stints & 10-game expected rotation; no confirmed lineups | Own xG fit 2021-23; DESCRIPTIVE on 2025 (skater spread saw 2025 in EXP-011b) |
| codex | `codex_full_3.1.0` (series) | `EXISTING_MODEL_REPLAY` | `codex_v3_1_frozen_submission` | `2024-12-31` | Strictly < game_date (legacy cached game tables) | Expanding chronological OOF (train_cutoff_date < game_date verified on every row; PR #18) |
| codex | `codex_nba_enhanced_U01` (series) | `REBUILT_NEW_DATA_MODEL` | `raw_warehouse_u01` | `2025-06-22` | Strictly game_day - 2 calendar days inclusive (future-label deletion verified) | Strict pre-season train cutoff (<= 2025-06-22); strictly OOS on 2025 / 2025-26 season; game_day - 2d state lag |
| codex | `codex_full_3.1.0` (series) | `EXISTING_MODEL_REPLAY` | `codex_v3_1_frozen_submission` | `2025-11-08` | Strictly < game_date (legacy cached game tables) | Expanding chronological OOF (train_cutoff_date < game_date verified on every row; PR #18) |
| codex | `codex_ncaab_enhanced_U01` (series) | `REBUILT_NEW_DATA_MODEL` | `raw_warehouse_u01` | `2025-04-07` | Strictly game_day - 2 calendar days inclusive (future-label deletion verified) | Strict pre-season train cutoff (<= 2025-06-22); strictly OOS on 2025 / 2025-26 season; game_day - 2d state lag |
| codex | `codex_ncaab_kenpom_enhanced_v4` (series) | `REBUILT_NEW_DATA_MODEL` | `kenpom_official_pit` | `prior_day_kenpom_pit` | Strictly prior-day Official KenPom PIT archive (< game_date) | Chronological PIT KenPom combined (Nov-Dec 2025 covered slice) |
| codex | `codex_ncaaf_enhanced_U01` (series) | `REBUILT_NEW_DATA_MODEL` | `raw_warehouse_u01` | `2025-01-20` | Strictly game_day - 2 calendar days inclusive (future-label deletion verified) | Strict pre-season train cutoff (<= 2025-06-22); strictly OOS on 2025 / 2025-26 season; game_day - 2d state lag |
| codex | `codex_full_3.1.0` (series) | `EXISTING_MODEL_REPLAY` | `codex_v3_1_frozen_submission` | `2024-12-30` | Strictly < game_date (legacy cached game tables) | Expanding chronological OOF (train_cutoff_date < game_date verified on every row; PR #18) |
| codex | `codex_nfl_enhanced_U01` (series) | `REBUILT_NEW_DATA_MODEL` | `raw_warehouse_u01` | `2025-02-09` | Strictly game_day - 2 calendar days inclusive (future-label deletion verified) | Strict pre-season train cutoff (<= 2025-06-22); strictly OOS on 2025 / 2025-26 season; game_day - 2d state lag |
| codex | `codex_nhl_enhanced_U01` (series) | `REBUILT_NEW_DATA_MODEL` | `raw_warehouse_u01` | `2025-04-17` | Strictly game_day - 2 calendar days inclusive (future-label deletion verified) | Strict pre-season train cutoff (<= 2025-06-22); strictly OOS on 2025 / 2025-26 season; game_day - 2d state lag |

> **Anti-Optimization Disclosure:** Because 2025 historical games were previously inspected during model architecture design (`DEC-023`, Claude `v3.1`, Codex `V3.1`/`U01`), all CY 2025 results are explicitly classified as **`HISTORICAL_DEVELOPMENT_EVIDENCE`**. Strict chronological walk-forward training (`train_season < eval_season` or `train_date < game_date`) prevents in-sample weight leakage, and model hyperparameters were selected strictly on earlier inner-chronological folds, but truly untouched out-of-sample verification happens exclusively in the live blind prospective evaluator (`DEC-011` / `blind_prospective_runner.py`, Dec 2026 onward).

---

## 4. Moneyline, Spread & Total Results Separately (`3%` EV, Flat `$100` Stakes)

Reports each primary model's `ML`, `SPREAD`, and `TOTAL` performance separately under the primary pregame price regime (`SPORTSBOOK_OPEN_SIM` for NBA/NHL/NCAAB/NCAAF; `SPORTSBOOK_CLOSE_SIM` + verified `CONSENSUS_DLAB_T24H` for NFL), including ROI after `+1%` and `+2%` additional adverse slippage and maximum dollar drawdown (`Max DD`).

### 4.1 NFL — Market Breakdown (`ML` / `SPREAD` / `TOTAL`, `3%` EV, `$100` Stake)

| Agent | Model Version | Build Class | Regime | Market | Plays | W-L-P | Net P&L ($) | ROI % | ROI (+1% Slip) | ROI (+2% Slip) | Max DD ($) |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 190 | 73-117-0 | +$437.27 | +2.30% | +1.30% | +0.30% | -$1,356.67 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 179 | 92-86-1 | -$136.24 | -0.76% | -1.76% | -2.76% | -$1,250.25 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 198 | 95-103-0 | -$1,606.51 | -8.11% | -9.11% | -10.11% | -$2,861.97 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 200 | 77-123-0 | +$186.79 | +0.93% | -0.07% | -1.07% | -$1,456.67 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 182 | 87-94-1 | -$1,389.61 | -7.64% | -8.64% | -9.64% | -$1,870.27 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 196 | 96-100-0 | -$1,199.36 | -6.12% | -7.12% | -8.12% | -$2,545.73 |
| antigravity | `ag_v4_enhanced_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 208 | 81-127-0 | +$370.56 | +1.78% | +0.78% | -0.22% | -$1,865.71 |
| antigravity | `ag_v4_enhanced_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 239 | 127-112-0 | +$471.47 | +1.97% | +0.97% | -0.03% | -$1,672.16 |
| antigravity | `ag_v4_enhanced_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 214 | 108-106-0 | -$641.88 | -3.00% | -4.00% | -5.00% | -$1,957.89 |
| claude | `nfl_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 218 | 69-148-1 | -$1,614.71 | -7.41% | -8.41% | -9.41% | -$2,599.07 |
| claude | `nfl_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 174 | 82-91-1 | -$1,507.69 | -8.66% | -9.66% | -10.66% | -$2,198.47 |
| claude | `nfl_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 182 | 98-84-0 | +$583.06 | +3.20% | +2.20% | +1.20% | -$1,063.01 |
| codex | `codex_nfl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 195 | 65-130-0 | -$1,858.72 | -9.53% | -10.53% | -11.53% | -$2,278.72 |
| codex | `codex_nfl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 158 | 72-86-0 | -$1,996.10 | -12.63% | -13.63% | -14.63% | -$2,530.22 |
| codex | `codex_nfl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 184 | 93-91-0 | -$523.95 | -2.85% | -3.85% | -4.85% | -$1,913.44 |
| codex | `codex_nfl_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 197 | 69-128-0 | -$361.24 | -1.83% | -2.83% | -3.83% | -$1,584.04 |
| codex | `codex_nfl_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 155 | 71-83-1 | -$1,746.37 | -11.27% | -12.27% | -13.27% | -$1,994.87 |
| codex | `codex_nfl_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 185 | 94-91-0 | -$440.45 | -2.38% | -3.38% | -4.38% | -$1,820.85 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 203 | 62-141-0 | -$3,897.95 | -19.20% | -20.20% | -21.20% | -$4,225.74 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 192 | 83-109-0 | -$3,269.34 | -17.03% | -18.03% | -19.03% | -$3,671.98 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 190 | 99-91-0 | -$27.55 | -0.14% | -1.14% | -2.14% | -$1,800.46 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **ML** | 54 | 26-28-0 | +$1,331.41 | +24.66% | +23.66% | +22.66% | -$748.53 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **SPREAD** | 48 | 25-23-0 | -$9.59 | -0.20% | -1.20% | -2.20% | -$762.30 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **TOTAL** | 48 | 23-23-2 | -$208.79 | -4.35% | -5.35% | -6.35% | -$717.35 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **ML** | 51 | 23-28-0 | +$769.73 | +15.09% | +14.09% | +13.09% | -$664.50 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **SPREAD** | 48 | 27-21-0 | +$371.54 | +7.74% | +6.74% | +5.74% | -$633.64 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **TOTAL** | 46 | 23-21-2 | -$7.95 | -0.17% | -1.17% | -2.17% | -$424.76 |
| antigravity | `ag_v4_enhanced_v4.0` | `EXISTING_MODEL_REPLAY` | `CONSENSUS_DLAB_T24H` | **ML** | 58 | 28-30-0 | +$1,300.92 | +22.43% | +21.43% | +20.43% | -$864.50 |
| antigravity | `ag_v4_enhanced_v4.0` | `EXISTING_MODEL_REPLAY` | `CONSENSUS_DLAB_T24H` | **SPREAD** | 58 | 30-28-0 | -$64.29 | -1.11% | -2.11% | -3.11% | -$1,025.20 |
| antigravity | `ag_v4_enhanced_v4.0` | `EXISTING_MODEL_REPLAY` | `CONSENSUS_DLAB_T24H` | **TOTAL** | 51 | 25-24-2 | -$125.15 | -2.45% | -3.45% | -4.45% | -$790.67 |
| claude | `nfl_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **ML** | 58 | 21-36-1 | +$149.78 | +2.58% | +1.58% | +0.58% | -$1,182.50 |
| claude | `nfl_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **SPREAD** | 38 | 25-13-0 | +$975.99 | +25.68% | +24.68% | +23.68% | -$220.91 |
| claude | `nfl_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **TOTAL** | 47 | 23-22-2 | -$110.52 | -2.35% | -3.35% | -4.35% | -$537.94 |
| codex | `codex_nfl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **ML** | 55 | 17-38-0 | -$861.29 | -15.66% | -16.66% | -17.66% | -$1,295.89 |
| codex | `codex_nfl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **SPREAD** | 43 | 22-21-0 | -$99.11 | -2.30% | -3.30% | -4.30% | -$567.35 |
| codex | `codex_nfl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **TOTAL** | 49 | 28-20-1 | +$545.11 | +11.12% | +10.12% | +9.12% | -$546.13 |
| codex | `codex_nfl_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **ML** | 57 | 20-37-0 | -$139.99 | -2.46% | -3.46% | -4.46% | -$1,412.89 |
| codex | `codex_nfl_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **SPREAD** | 45 | 24-21-0 | +$92.31 | +2.05% | +1.05% | +0.05% | -$456.37 |
| codex | `codex_nfl_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `CONSENSUS_DLAB_T24H` | **TOTAL** | 49 | 28-20-1 | +$543.46 | +11.09% | +10.09% | +9.09% | -$546.13 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `CONSENSUS_DLAB_T24H` | **ML** | 55 | 22-33-0 | +$52.59 | +0.96% | -0.04% | -1.04% | -$1,165.85 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `CONSENSUS_DLAB_T24H` | **SPREAD** | 46 | 22-24-0 | -$383.76 | -8.34% | -9.34% | -10.34% | -$712.95 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `CONSENSUS_DLAB_T24H` | **TOTAL** | 50 | 26-22-2 | +$162.31 | +3.25% | +2.25% | +1.25% | -$759.45 |

### 4.2 NBA — Market Breakdown (`ML` / `SPREAD` / `TOTAL`, `3%` EV, `$100` Stake)

| Agent | Model Version | Build Class | Regime | Market | Plays | W-L-P | Net P&L ($) | ROI % | ROI (+1% Slip) | ROI (+2% Slip) | Max DD ($) |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_market_residual_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 362 | 148-214-0 | +$6,064.56 | +16.75% | +15.75% | +14.75% | -$2,337.11 |
| antigravity | `ag_v4_1_market_residual_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 782 | 404-378-0 | -$856.85 | -1.10% | -2.10% | -3.10% | -$3,791.45 |
| antigravity | `ag_v4_1_market_residual_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 818 | 426-392-0 | -$484.35 | -0.59% | -1.59% | -2.59% | -$3,286.80 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 818 | 343-475-0 | +$5,623.75 | +6.87% | +5.87% | +4.87% | -$3,318.14 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 782 | 404-378-0 | -$856.85 | -1.10% | -2.10% | -3.10% | -$3,791.45 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 818 | 426-392-0 | -$484.35 | -0.59% | -1.59% | -2.59% | -$3,286.80 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 875 | 362-513-0 | +$3,294.35 | +3.76% | +2.76% | +1.76% | -$5,612.60 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 1,091 | 538-553-0 | -$6,389.91 | -5.86% | -6.86% | -7.86% | -$8,950.71 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 1,142 | 560-582-0 | -$7,243.74 | -6.34% | -7.34% | -8.34% | -$7,809.79 |
| claude | `nba_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 876 | 291-585-0 | -$1,121.66 | -1.28% | -2.28% | -3.28% | -$7,499.16 |
| claude | `nba_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 767 | 383-384-0 | -$3,376.84 | -4.40% | -5.40% | -6.40% | -$5,212.20 |
| claude | `nba_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 875 | 441-434-0 | -$3,330.63 | -3.81% | -4.81% | -5.81% | -$4,480.96 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 257 | 68-189-0 | +$135.97 | +0.53% | -0.47% | -1.47% | -$2,776.03 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 205 | 105-100-0 | -$154.83 | -0.76% | -1.76% | -2.76% | -$1,304.11 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 150 | 78-72-0 | +$35.80 | +0.24% | -0.76% | -1.76% | -$1,004.67 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 879 | 324-555-0 | +$389.84 | +0.44% | -0.56% | -1.56% | -$6,293.71 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 780 | 388-392-0 | -$3,753.51 | -4.81% | -5.81% | -6.81% | -$4,174.77 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 759 | 406-353-0 | +$1,647.92 | +2.17% | +1.17% | +0.17% | -$2,374.84 |
| codex | `codex_nba_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 372 | 152-220-0 | +$4,714.06 | +12.67% | +11.67% | +10.67% | -$2,925.05 |
| codex | `codex_nba_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 346 | 180-166-0 | -$165.25 | -0.48% | -1.48% | -2.48% | -$2,308.65 |
| codex | `codex_nba_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 332 | 171-161-0 | -$553.80 | -1.67% | -2.67% | -3.67% | -$2,062.50 |
| antigravity | `ag_v4_1_market_residual_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 645 | 231-414-0 | -$2,271.05 | -3.52% | -4.52% | -5.52% | -$4,922.85 |
| antigravity | `ag_v4_1_market_residual_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 824 | 413-411-0 | -$3,418.45 | -4.15% | -5.15% | -6.15% | -$5,002.72 |
| antigravity | `ag_v4_1_market_residual_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 865 | 411-454-0 | -$7,972.19 | -9.22% | -10.22% | -11.22% | -$8,308.82 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 850 | 319-531-0 | -$4,453.91 | -5.24% | -6.24% | -7.24% | -$7,385.34 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 824 | 413-411-0 | -$3,418.45 | -4.15% | -5.15% | -6.15% | -$5,002.72 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 865 | 411-454-0 | -$7,972.19 | -9.22% | -10.22% | -11.22% | -$8,308.82 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 858 | 316-542-0 | -$6,396.04 | -7.45% | -8.45% | -9.45% | -$8,723.08 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 1,077 | 544-533-0 | -$3,822.03 | -3.55% | -4.55% | -5.55% | -$7,159.22 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 1,137 | 532-605-0 | -$12,058.06 | -10.61% | -11.61% | -12.61% | -$12,411.04 |
| claude | `nba_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 932 | 309-623-0 | -$4,243.01 | -4.55% | -5.55% | -6.55% | -$10,129.32 |
| claude | `nba_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 811 | 399-412-0 | -$4,814.15 | -5.94% | -6.94% | -7.94% | -$6,138.49 |
| claude | `nba_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 893 | 435-458-0 | -$6,179.06 | -6.92% | -7.92% | -8.92% | -$6,728.12 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 655 | 206-449-0 | -$7,931.21 | -12.11% | -13.11% | -14.11% | -$10,256.15 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 537 | 260-277-0 | -$4,002.22 | -7.45% | -8.45% | -9.45% | -$4,171.70 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 677 | 324-353-0 | -$5,701.55 | -8.42% | -9.42% | -10.42% | -$6,359.99 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 889 | 302-587-0 | -$7,364.89 | -8.28% | -9.28% | -10.28% | -$10,462.66 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 820 | 404-416-0 | -$4,677.05 | -5.70% | -6.70% | -7.70% | -$4,888.53 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 811 | 397-414-0 | -$5,264.71 | -6.49% | -7.49% | -8.49% | -$6,407.59 |
| codex | `codex_nba_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 367 | 142-225-0 | +$2,428.52 | +6.62% | +5.62% | +4.62% | -$2,899.99 |
| codex | `codex_nba_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 330 | 176-154-0 | +$597.50 | +1.81% | +0.81% | -0.19% | -$2,097.68 |
| codex | `codex_nba_raw_only_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 361 | 169-192-0 | -$3,887.82 | -10.77% | -11.77% | -12.77% | -$3,977.10 |

### 4.3 NHL — Market Breakdown (`ML` / `SPREAD` / `TOTAL`, `3%` EV, `$100` Stake)

| Agent | Model Version | Build Class | Regime | Market | Plays | W-L-P | Net P&L ($) | ROI % | ROI (+1% Slip) | ROI (+2% Slip) | Max DD ($) |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| claude | `nhl_fundamental_v3.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 747 | 350-397-0 | +$1,829.06 | +2.45% | +1.45% | +0.45% | -$1,975.94 |
| claude | `nhl_fundamental_v3.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 728 | 457-271-0 | +$4,205.86 | +5.78% | +4.78% | +3.78% | -$1,669.45 |
| claude | `nhl_fundamental_v3.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 753 | 412-341-0 | +$3,074.39 | +4.08% | +3.08% | +2.08% | -$2,584.12 |
| claude | `nhl_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 734 | 292-442-0 | -$824.14 | -1.12% | -2.12% | -3.12% | -$6,275.45 |
| claude | `nhl_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 973 | 631-342-0 | +$2,192.51 | +2.25% | +1.25% | +0.25% | -$2,453.82 |
| claude | `nhl_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 549 | 305-244-0 | +$754.12 | +1.37% | +0.37% | -0.63% | -$2,170.30 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 916 | 453-463-0 | +$1,469.21 | +1.60% | +0.60% | -0.40% | -$2,587.63 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 791 | 497-294-0 | +$5,695.98 | +7.20% | +6.20% | +5.20% | -$2,600.88 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 894 | 489-405-0 | +$195.02 | +0.22% | -0.78% | -1.78% | -$2,557.00 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 938 | 477-461-0 | +$2,069.78 | +2.21% | +1.21% | +0.21% | -$2,780.77 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 878 | 550-328-0 | +$2,005.65 | +2.28% | +1.28% | +0.28% | -$2,154.28 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 713 | 413-300-0 | +$4,266.69 | +5.98% | +4.98% | +3.98% | -$1,393.41 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 16 | 7-9-0 | +$415.00 | +25.94% | +24.94% | +23.94% | -$600.00 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 168 | 66-102-0 | -$67.52 | -0.40% | -1.40% | -2.40% | -$1,756.00 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 346 | 155-191-0 | -$2,294.60 | -6.63% | -7.63% | -8.63% | -$3,026.09 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 735 | 342-393-0 | -$496.23 | -0.68% | -1.68% | -2.68% | -$2,468.45 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 601 | 343-258-0 | +$1,001.14 | +1.67% | +0.67% | -0.33% | -$1,964.78 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 859 | 446-413-0 | -$4,245.67 | -4.94% | -5.94% | -6.94% | -$6,027.97 |
| codex | `codex_nhl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 339 | 160-179-0 | +$801.64 | +2.36% | +1.36% | +0.36% | -$1,426.67 |
| codex | `codex_nhl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 281 | 167-114-0 | +$715.83 | +2.55% | +1.55% | +0.55% | -$2,301.24 |
| codex | `codex_nhl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 347 | 179-168-0 | -$2,323.80 | -6.70% | -7.70% | -8.70% | -$3,187.21 |
| claude | `nhl_fundamental_v3.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 700 | 312-388-0 | -$523.24 | -0.75% | -1.75% | -2.75% | -$3,920.84 |
| claude | `nhl_fundamental_v3.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 679 | 410-269-0 | +$1,317.64 | +1.94% | +0.94% | -0.06% | -$2,190.70 |
| claude | `nhl_fundamental_v3.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 716 | 364-352-0 | -$2,425.60 | -3.39% | -4.39% | -5.39% | -$4,699.22 |
| claude | `nhl_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 775 | 300-475-0 | -$3,301.92 | -4.26% | -5.26% | -6.26% | -$7,003.93 |
| claude | `nhl_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 947 | 605-342-0 | +$854.49 | +0.90% | -0.10% | -1.10% | -$2,839.94 |
| claude | `nhl_players_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 719 | 370-349-0 | -$2,315.13 | -3.22% | -4.22% | -5.22% | -$4,138.20 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 881 | 408-473-0 | -$2,568.84 | -2.92% | -3.92% | -4.92% | -$5,984.06 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 808 | 479-329-0 | +$1,230.62 | +1.52% | +0.52% | -0.48% | -$3,076.07 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 924 | 476-448-0 | -$3,219.30 | -3.48% | -4.48% | -5.48% | -$3,955.54 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 900 | 432-468-0 | -$2,833.90 | -3.15% | -4.15% | -5.15% | -$5,044.71 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 870 | 524-346-0 | -$78.31 | -0.09% | -1.09% | -2.09% | -$2,706.22 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 897 | 473-424-0 | -$953.68 | -1.06% | -2.06% | -3.06% | -$2,308.77 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 395 | 164-231-0 | -$1,151.00 | -2.91% | -3.91% | -4.91% | -$4,345.74 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 447 | 170-277-0 | -$7,080.71 | -15.84% | -16.84% | -17.84% | -$7,473.76 |
| codex | `codex_informed_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 557 | 265-292-0 | -$5,171.58 | -9.28% | -10.28% | -11.28% | -$5,171.58 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 745 | 326-419-0 | -$3,210.81 | -4.31% | -5.31% | -6.31% | -$5,358.85 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 615 | 334-281-0 | -$1,000.92 | -1.63% | -2.63% | -3.63% | -$3,574.23 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 897 | 451-446-0 | -$4,980.74 | -5.55% | -6.55% | -7.55% | -$5,800.51 |
| codex | `codex_nhl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 311 | 137-174-0 | -$1,437.77 | -4.62% | -5.62% | -6.62% | -$1,786.84 |
| codex | `codex_nhl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 269 | 137-132-0 | -$1,792.76 | -6.66% | -7.66% | -8.66% | -$3,548.96 |
| codex | `codex_nhl_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 382 | 187-195-0 | -$3,401.30 | -8.90% | -9.90% | -10.90% | -$4,505.94 |

### 4.4 NCAAB — Market Breakdown (`ML` / `SPREAD` / `TOTAL`, `3%` EV, `$100` Stake)

| Agent | Model Version | Build Class | Regime | Market | Plays | W-L-P | Net P&L ($) | ROI % | ROI (+1% Slip) | ROI (+2% Slip) | Max DD ($) |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 3,511 | 1421-2090-0 | -$55,322.91 | -15.76% | -16.76% | -17.76% | -$55,467.91 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 3,983 | 2029-1954-0 | -$9,166.74 | -2.30% | -3.30% | -4.30% | -$12,752.07 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 4,090 | 2144-1946-0 | +$629.73 | +0.15% | -0.85% | -1.85% | -$6,200.76 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 3,496 | 1417-2079-0 | -$53,600.66 | -15.33% | -16.33% | -17.33% | -$53,745.66 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 3,957 | 2002-1955-0 | -$11,689.19 | -2.95% | -3.95% | -4.95% | -$14,859.89 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 4,087 | 2143-1944-0 | +$747.38 | +0.18% | -0.82% | -1.82% | -$5,684.57 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 3,478 | 1444-2034-0 | -$52,306.69 | -15.04% | -16.04% | -17.04% | -$52,361.69 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 4,994 | 2501-2493-0 | -$21,083.59 | -4.22% | -5.22% | -6.22% | -$21,514.20 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 4,937 | 2512-2425-0 | -$14,028.25 | -2.84% | -3.84% | -4.84% | -$15,778.36 |
| claude | `ncaab_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 2,897 | 981-1916-0 | -$44,171.81 | -15.25% | -16.25% | -17.25% | -$44,226.81 |
| claude | `ncaab_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 3,097 | 1537-1560-0 | -$15,407.23 | -4.97% | -5.97% | -6.97% | -$16,801.12 |
| claude | `ncaab_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 3,491 | 1764-1727-0 | -$11,956.93 | -3.43% | -4.43% | -5.43% | -$12,906.23 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 1,019 | 486-533-0 | -$6,665.02 | -6.54% | -7.54% | -8.54% | -$8,481.87 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 1,443 | 744-699-0 | -$2,061.40 | -1.43% | -2.43% | -3.43% | -$4,091.09 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 1,361 | 748-613-0 | +$6,770.92 | +4.97% | +3.97% | +2.97% | -$1,945.63 |
| codex | `codex_ncaab_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 1,531 | 523-1008-0 | -$29,715.62 | -19.41% | -20.41% | -21.41% | -$29,815.62 |
| codex | `codex_ncaab_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 1,833 | 957-876-0 | -$610.70 | -0.33% | -1.33% | -2.33% | -$2,990.49 |
| codex | `codex_ncaab_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 1,662 | 865-797-0 | -$1,059.09 | -0.64% | -1.64% | -2.64% | -$3,700.92 |
| codex | `codex_ncaab_kenpom_enhanced_v4` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 627 | 243-384-0 | -$7,444.78 | -11.87% | -12.87% | -13.87% | -$7,816.24 |
| codex | `codex_ncaab_kenpom_enhanced_v4` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 0 | 0-0-0 | $0.00 | — | — | — | $0.00 |
| codex | `codex_ncaab_kenpom_enhanced_v4` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 0 | 0-0-0 | $0.00 | — | — | — | $0.00 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 3,578 | 1338-2240-0 | -$55,871.00 | -15.62% | -16.62% | -17.62% | -$56,040.44 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 4,014 | 2005-2009-0 | -$17,946.01 | -4.47% | -5.47% | -6.47% | -$18,956.63 |
| antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 4,075 | 2035-2040-0 | -$18,829.16 | -4.62% | -5.62% | -6.62% | -$19,359.10 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 3,574 | 1339-2235-0 | -$54,340.01 | -15.20% | -16.20% | -17.20% | -$54,509.45 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 3,959 | 1969-1990-0 | -$19,263.94 | -4.87% | -5.87% | -6.87% | -$20,121.15 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 4,072 | 2042-2030-0 | -$17,202.33 | -4.22% | -5.22% | -6.22% | -$17,732.27 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 3,548 | 1349-2199-0 | -$53,725.89 | -15.14% | -16.14% | -17.14% | -$53,819.89 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 4,919 | 2448-2471-0 | -$23,942.25 | -4.87% | -5.87% | -6.87% | -$23,942.25 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 4,924 | 2460-2464-0 | -$22,566.45 | -4.58% | -5.58% | -6.58% | -$22,653.40 |
| claude | `ncaab_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 3,233 | 1012-2221-0 | -$45,902.57 | -14.20% | -15.20% | -16.20% | -$45,902.57 |
| claude | `ncaab_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 3,354 | 1637-1717-0 | -$22,184.16 | -6.61% | -7.61% | -8.61% | -$22,906.30 |
| claude | `ncaab_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 3,721 | 1813-1908-0 | -$25,909.96 | -6.96% | -7.96% | -8.96% | -$26,678.04 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 1,011 | 420-591-0 | -$10,912.54 | -10.79% | -11.79% | -12.79% | -$13,088.10 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 1,414 | 695-719-0 | -$8,464.06 | -5.99% | -6.99% | -7.99% | -$10,634.54 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 1,350 | 717-633-0 | +$1,956.18 | +1.45% | +0.45% | -0.55% | -$2,583.85 |
| codex | `codex_ncaab_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 1,553 | 498-1055-0 | -$27,341.77 | -17.61% | -18.61% | -19.61% | -$27,415.84 |
| codex | `codex_ncaab_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 1,835 | 945-890-0 | -$2,737.69 | -1.49% | -2.49% | -3.49% | -$5,176.96 |
| codex | `codex_ncaab_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 1,654 | 800-854-0 | -$12,656.71 | -7.65% | -8.65% | -9.65% | -$13,451.69 |
| codex | `codex_ncaab_kenpom_enhanced_v4` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 654 | 213-441-0 | -$6,847.93 | -10.47% | -11.47% | -12.47% | -$8,650.14 |
| codex | `codex_ncaab_kenpom_enhanced_v4` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 0 | 0-0-0 | $0.00 | — | — | — | $0.00 |
| codex | `codex_ncaab_kenpom_enhanced_v4` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 0 | 0-0-0 | $0.00 | — | — | — | $0.00 |

### 4.5 NCAAF — Market Breakdown (`ML` / `SPREAD` / `TOTAL`, `3%` EV, `$100` Stake)

| Agent | Model Version | Build Class | Regime | Market | Plays | W-L-P | Net P&L ($) | ROI % | ROI (+1% Slip) | ROI (+2% Slip) | Max DD ($) |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| claude | `ncaaf_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 594 | 189-405-0 | -$3,291.54 | -5.54% | -6.54% | -7.54% | -$3,984.05 |
| claude | `ncaaf_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 630 | 332-297-1 | +$696.62 | +1.11% | +0.11% | -0.89% | -$1,847.01 |
| claude | `ncaaf_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 637 | 319-318-0 | -$2,813.66 | -4.42% | -5.42% | -6.42% | -$3,183.42 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 531 | 174-357-0 | -$6,841.81 | -12.88% | -13.88% | -14.88% | -$8,050.56 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 658 | 341-316-1 | -$315.51 | -0.48% | -1.48% | -2.48% | -$2,051.22 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 639 | 344-295-0 | +$1,792.76 | +2.81% | +1.81% | +0.81% | -$2,198.73 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 541 | 193-348-0 | -$5,866.41 | -10.84% | -11.84% | -12.84% | -$6,778.11 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 782 | 380-401-1 | -$5,393.99 | -6.90% | -7.90% | -8.90% | -$5,928.73 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 746 | 400-346-0 | +$1,742.89 | +2.34% | +1.34% | +0.34% | -$1,972.83 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **ML** | 594 | 203-391-0 | -$4,976.11 | -8.38% | -9.38% | -10.38% | -$6,444.33 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 686 | 364-320-2 | +$1,404.97 | +2.05% | +1.05% | +0.05% | -$1,408.53 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 647 | 339-308-0 | +$12.08 | +0.02% | -0.98% | -1.98% | -$2,611.79 |
| codex | `codex_ncaaf_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **ML** | 615 | 197-418-0 | -$5,919.66 | -9.63% | -10.63% | -11.63% | -$7,902.85 |
| codex | `codex_ncaaf_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **SPREAD** | 691 | 360-329-2 | +$34.17 | +0.05% | -0.95% | -1.95% | -$2,397.72 |
| codex | `codex_ncaaf_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_OPEN_SIM` | **TOTAL** | 630 | 341-289-0 | +$2,077.04 | +3.30% | +2.30% | +1.30% | -$2,032.90 |
| claude | `ncaaf_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 583 | 184-399-0 | -$2,332.93 | -4.00% | -5.00% | -6.00% | -$4,065.67 |
| claude | `ncaaf_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 653 | 332-321-0 | -$1,451.07 | -2.22% | -3.22% | -4.22% | -$2,756.11 |
| claude | `ncaaf_fundamental_v3.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 619 | 304-315-0 | -$3,659.43 | -5.91% | -6.91% | -7.91% | -$4,275.16 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 539 | 180-359-0 | -$6,408.60 | -11.89% | -12.89% | -13.89% | -$6,858.82 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 668 | 345-321-2 | -$406.87 | -0.61% | -1.61% | -2.61% | -$2,217.07 |
| antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 625 | 322-303-0 | -$949.16 | -1.52% | -2.52% | -3.52% | -$2,404.12 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 554 | 198-356-0 | -$6,261.07 | -11.30% | -12.30% | -13.30% | -$6,621.05 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 785 | 382-401-2 | -$5,131.05 | -6.54% | -7.54% | -8.54% | -$5,613.46 |
| antigravity | `ag_v4_fundamental_v4.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 758 | 398-360-0 | +$259.92 | +0.34% | -0.66% | -1.66% | -$2,210.58 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 593 | 202-391-0 | -$5,659.61 | -9.54% | -10.54% | -11.54% | -$5,887.38 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 682 | 353-326-3 | +$87.45 | +0.13% | -0.87% | -1.87% | -$1,924.81 |
| codex | `codex_full_3.1.0` | `EXISTING_MODEL_REPLAY` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 679 | 357-322-0 | +$418.82 | +0.62% | -0.38% | -1.38% | -$3,482.61 |
| codex | `codex_ncaaf_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **ML** | 599 | 198-401-0 | -$3,724.70 | -6.22% | -7.22% | -8.22% | -$6,232.78 |
| codex | `codex_ncaaf_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **SPREAD** | 700 | 362-336-2 | -$397.77 | -0.57% | -1.57% | -2.57% | -$2,501.25 |
| codex | `codex_ncaaf_enhanced_U01` | `REBUILT_NEW_DATA_MODEL` | `SPORTSBOOK_CLOSE_SIM` | **TOTAL** | 664 | 348-316-0 | +$73.90 | +0.11% | -0.89% | -1.89% | -$1,807.10 |

> Full `1,424`-row machine-readable breakdown across every model, market (`ALL/ML/SPREAD/TOTAL`), regime, and threshold is committed at [`control/evaluations/replay_2025/consolidated_2025_edge_thresholds_usd100.csv`](replay_2025/consolidated_2025_edge_thresholds_usd100.csv).

---

## 5. Complete Edge Threshold Sweep: `1%, 2%, 3%, 5%, and 10%` (All Markets Combined, Flat `$100` Stakes)

Tests whether higher edge thresholds isolate true mispricings or merely amplify model miscalibration. Primary pregame regime shown per sport (`SPORTSBOOK_OPEN_SIM` for NBA/NHL/NCAAB/NCAAF; `SPORTSBOOK_CLOSE_SIM` and `CONSENSUS_DLAB_T24H` for NFL).

### 5.1 NFL Edge Threshold Curve (`$100` Flat Stake)

| Agent | Model Version | Regime | `1%` EV (`Plays / P&L / ROI`) | `2%` EV (`Plays / P&L / ROI`) | `3%` EV (`Plays / P&L / ROI`) | `5%` EV (`Plays / P&L / ROI`) | `10%` EV (`Plays / P&L / ROI`) |
|---|---|---|---|---|---|---|---|
| antigravity | `ag_v4_1_enhanced_v4.1` | `SPORTSBOOK_CLOSE_SIM` | 640 / -$894.13 / -1.4% | 604 / -$1,107.92 / -1.8% | 567 / -$1,305.49 / -2.3% | 502 / -$1,214.33 / -2.4% | 347 / -$1,633.98 / -4.7% |
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_CLOSE_SIM` | 637 / -$2,404.40 / -3.8% | 599 / -$2,123.16 / -3.5% | 578 / -$2,402.18 / -4.2% | 505 / -$2,123.79 / -4.2% | 362 / -$2,565.86 / -7.1% |
| antigravity | `ag_v4_enhanced_v4.0` | `SPORTSBOOK_CLOSE_SIM` | 708 / -$421.22 / -0.6% | 689 / +$58.95 / +0.1% | 661 / +$200.15 / +0.3% | 612 / -$448.18 / -0.7% | 501 / -$617.36 / -1.2% |
| claude | `nfl_fundamental_v3.1` | `SPORTSBOOK_CLOSE_SIM` | 650 / -$3,614.90 / -5.6% | 617 / -$2,991.96 / -4.8% | 574 / -$2,539.34 / -4.4% | 498 / -$1,907.61 / -3.8% | 362 / -$1,900.26 / -5.2% |
| codex | `codex_nfl_enhanced_U01` | `SPORTSBOOK_CLOSE_SIM` | 588 / -$4,835.51 / -8.2% | 570 / -$4,631.73 / -8.1% | 537 / -$4,378.77 / -8.2% | 480 / -$3,962.07 / -8.2% | 375 / -$4,745.58 / -12.7% |
| codex | `codex_nfl_raw_only_U01` | `SPORTSBOOK_CLOSE_SIM` | 596 / -$3,002.79 / -5.0% | 556 / -$2,394.98 / -4.3% | 537 / -$2,548.07 / -4.8% | 484 / -$3,200.26 / -6.6% | 370 / -$3,293.44 / -8.9% |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_CLOSE_SIM` | 658 / -$8,029.33 / -12.2% | 620 / -$7,859.14 / -12.7% | 585 / -$7,194.84 / -12.3% | 517 / -$4,971.86 / -9.6% | 372 / -$4,349.32 / -11.7% |
| antigravity | `ag_v4_1_enhanced_v4.1` | `CONSENSUS_DLAB_T24H` | 164 / +$1,498.42 / +9.1% | 156 / +$1,195.19 / +7.7% | 150 / +$1,113.03 / +7.4% | 134 / +$934.86 / +7.0% | 87 / +$1,482.25 / +17.0% |
| antigravity | `ag_v4_1_fundamental_v4.1` | `CONSENSUS_DLAB_T24H` | 167 / +$1,068.17 / +6.4% | 158 / +$953.79 / +6.0% | 145 / +$1,133.32 / +7.8% | 126 / +$1,295.90 / +10.3% | 89 / +$965.72 / +10.8% |
| antigravity | `ag_v4_enhanced_v4.0` | `CONSENSUS_DLAB_T24H` | 180 / +$1,668.73 / +9.3% | 174 / +$1,315.64 / +7.6% | 167 / +$1,111.48 / +6.7% | 154 / +$809.10 / +5.2% | 113 / +$413.86 / +3.7% |
| claude | `nfl_fundamental_v3.1` | `CONSENSUS_DLAB_T24H` | 173 / +$1,124.94 / +6.5% | 159 / +$934.53 / +5.9% | 143 / +$1,015.25 / +7.1% | 124 / +$575.77 / +4.6% | 83 / +$41.44 / +0.5% |
| codex | `codex_nfl_enhanced_U01` | `CONSENSUS_DLAB_T24H` | 164 / +$27.95 / +0.2% | 158 / -$378.12 / -2.4% | 147 / -$415.29 / -2.8% | 128 / -$540.77 / -4.2% | 99 / -$1,545.61 / -15.6% |
| codex | `codex_nfl_raw_only_U01` | `CONSENSUS_DLAB_T24H` | 172 / +$692.42 / +4.0% | 163 / +$602.30 / +3.7% | 151 / +$495.78 / +3.3% | 131 / +$294.10 / +2.2% | 100 / -$1,561.31 / -15.6% |
| codex | `codex_full_3.1.0` | `CONSENSUS_DLAB_T24H` | 172 / +$133.16 / +0.8% | 162 / -$13.99 / -0.1% | 151 / -$168.86 / -1.1% | 135 / +$31.13 / +0.2% | 99 / -$653.75 / -6.6% |

### 5.2 NBA Edge Threshold Curve (`$100` Flat Stake)

| Agent | Model Version | Regime | `1%` EV (`Plays / P&L / ROI`) | `2%` EV (`Plays / P&L / ROI`) | `3%` EV (`Plays / P&L / ROI`) | `5%` EV (`Plays / P&L / ROI`) | `10%` EV (`Plays / P&L / ROI`) |
|---|---|---|---|---|---|---|---|
| antigravity | `ag_v4_1_market_residual_v4.1` | `SPORTSBOOK_OPEN_SIM` | 2,312 / +$2,224.22 / +1.0% | 2,118 / +$4,746.65 / +2.2% | 1,962 / +$4,723.36 / +2.4% | 1,640 / +$5,586.38 / +3.4% | 1,089 / +$6,291.21 / +5.8% |
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_OPEN_SIM` | 2,750 / +$3,178.71 / +1.2% | 2,578 / +$4,606.25 / +1.8% | 2,418 / +$4,282.55 / +1.8% | 2,115 / +$4,773.73 / +2.3% | 1,518 / +$9,724.86 / +6.4% |
| antigravity | `ag_v4_fundamental_v4.0` | `SPORTSBOOK_OPEN_SIM` | 3,266 / -$11,227.41 / -3.4% | 3,185 / -$11,512.57 / -3.6% | 3,108 / -$10,339.30 / -3.3% | 2,972 / -$11,658.93 / -3.9% | 2,630 / -$8,254.75 / -3.1% |
| claude | `nba_players_v3.1` | `SPORTSBOOK_OPEN_SIM` | 2,833 / -$7,110.60 / -2.5% | 2,679 / -$9,340.62 / -3.5% | 2,518 / -$7,829.13 / -3.1% | 2,207 / -$8,617.60 / -3.9% | 1,619 / -$2,806.07 / -1.7% |
| codex | `codex_informed_3.1.0` | `SPORTSBOOK_OPEN_SIM` | 1,056 / -$826.88 / -0.8% | 807 / -$2,586.47 / -3.2% | 612 / +$16.94 / +0.0% | 385 / +$2,361.15 / +6.1% | 112 / +$689.15 / +6.2% |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_OPEN_SIM` | 2,751 / -$2,128.43 / -0.8% | 2,595 / -$2,237.88 / -0.9% | 2,418 / -$1,715.75 / -0.7% | 2,121 / -$3,767.20 / -1.8% | 1,519 / -$4,643.04 / -3.1% |
| codex | `codex_nba_raw_only_U01` | `SPORTSBOOK_OPEN_SIM` | 1,161 / +$4,207.14 / +3.6% | 1,108 / +$3,443.34 / +3.1% | 1,050 / +$3,995.01 / +3.8% | 950 / +$4,409.19 / +4.6% | 752 / +$3,601.42 / +4.8% |

### 5.3 NHL Edge Threshold Curve (`$100` Flat Stake)

| Agent | Model Version | Regime | `1%` EV (`Plays / P&L / ROI`) | `2%` EV (`Plays / P&L / ROI`) | `3%` EV (`Plays / P&L / ROI`) | `5%` EV (`Plays / P&L / ROI`) | `10%` EV (`Plays / P&L / ROI`) |
|---|---|---|---|---|---|---|---|
| claude | `nhl_fundamental_v3.0` | `SPORTSBOOK_OPEN_SIM` | 2,688 / +$8,447.06 / +3.1% | 2,455 / +$9,062.07 / +3.7% | 2,228 / +$9,109.31 / +4.1% | 1,801 / +$6,780.45 / +3.8% | 948 / +$5,379.95 / +5.7% |
| claude | `nhl_players_v3.1` | `SPORTSBOOK_OPEN_SIM` | 2,549 / -$606.42 / -0.2% | 2,395 / +$2,430.38 / +1.0% | 2,256 / +$2,122.49 / +0.9% | 1,947 / +$2,059.94 / +1.1% | 1,168 / +$2,324.22 / +2.0% |
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_OPEN_SIM` | 3,011 / +$5,583.97 / +1.9% | 2,818 / +$5,738.63 / +2.0% | 2,601 / +$7,360.21 / +2.8% | 2,184 / +$3,065.55 / +1.4% | 1,360 / +$6,071.36 / +4.5% |
| antigravity | `ag_v4_fundamental_v4.0` | `SPORTSBOOK_OPEN_SIM` | 2,962 / +$6,756.93 / +2.3% | 2,755 / +$7,976.81 / +2.9% | 2,529 / +$8,342.11 / +3.3% | 2,076 / +$9,651.05 / +4.7% | 1,203 / +$8,031.97 / +6.7% |
| codex | `codex_informed_3.1.0` | `SPORTSBOOK_OPEN_SIM` | 961 / -$1,430.38 / -1.5% | 710 / -$3,010.69 / -4.2% | 530 / -$1,947.12 / -3.7% | 274 / -$1,304.63 / -4.8% | 49 / -$1,365.00 / -27.9% |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_OPEN_SIM` | 2,669 / -$4,660.17 / -1.8% | 2,405 / -$5,373.10 / -2.2% | 2,195 / -$3,740.76 / -1.7% | 1,750 / -$1,734.06 / -1.0% | 926 / -$877.71 / -0.9% |
| codex | `codex_nhl_enhanced_U01` | `SPORTSBOOK_OPEN_SIM` | 1,156 / -$2,989.75 / -2.6% | 1,064 / -$2,696.68 / -2.5% | 967 / -$806.33 / -0.8% | 793 / +$1,440.42 / +1.8% | 408 / +$1,140.54 / +2.8% |

### 5.4 NCAAB Edge Threshold Curve (`$100` Flat Stake)

| Agent | Model Version | Regime | `1%` EV (`Plays / P&L / ROI`) | `2%` EV (`Plays / P&L / ROI`) | `3%` EV (`Plays / P&L / ROI`) | `5%` EV (`Plays / P&L / ROI`) | `10%` EV (`Plays / P&L / ROI`) |
|---|---|---|---|---|---|---|---|
| antigravity | `ag_v4_1_enhanced_v4.1` | `SPORTSBOOK_OPEN_SIM` | 12,872 / -$64,710.18 / -5.0% | 12,209 / -$62,808.26 / -5.1% | 11,584 / -$63,859.91 / -5.5% | 10,340 / -$58,418.29 / -5.7% | 7,621 / -$41,519.82 / -5.5% |
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_OPEN_SIM` | 12,860 / -$61,106.81 / -4.8% | 12,190 / -$63,520.21 / -5.2% | 11,540 / -$64,542.47 / -5.6% | 10,313 / -$57,961.95 / -5.6% | 7,553 / -$42,682.17 / -5.7% |
| antigravity | `ag_v4_fundamental_v4.0` | `SPORTSBOOK_OPEN_SIM` | 14,238 / -$94,012.09 / -6.6% | 13,787 / -$90,250.75 / -6.5% | 13,409 / -$87,418.53 / -6.5% | 12,657 / -$81,453.08 / -6.4% | 10,843 / -$72,011.99 / -6.6% |
| claude | `ncaab_fundamental_v3.1` | `SPORTSBOOK_OPEN_SIM` | 11,250 / -$82,547.33 / -7.3% | 10,340 / -$78,484.17 / -7.6% | 9,485 / -$71,535.96 / -7.5% | 7,919 / -$55,843.08 / -7.0% | 4,926 / -$37,369.19 / -7.6% |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_OPEN_SIM` | 4,145 / -$2,479.61 / -0.6% | 3,993 / -$3,097.81 / -0.8% | 3,823 / -$1,955.50 / -0.5% | 3,487 / -$1,804.50 / -0.5% | 2,688 / -$2,313.54 / -0.9% |
| codex | `codex_ncaab_enhanced_U01` | `SPORTSBOOK_OPEN_SIM` | 5,310 / -$32,037.79 / -6.0% | 5,161 / -$30,384.38 / -5.9% | 5,026 / -$31,385.41 / -6.2% | 4,715 / -$29,943.54 / -6.3% | 4,003 / -$33,018.01 / -8.2% |
| codex | `codex_ncaab_kenpom_enhanced_v4` | `SPORTSBOOK_OPEN_SIM` | 727 / -$9,470.70 / -13.0% | 680 / -$8,236.02 / -12.1% | 627 / -$7,444.78 / -11.9% | 528 / -$6,180.99 / -11.7% | 354 / -$3,163.94 / -8.9% |

### 5.5 NCAAF Edge Threshold Curve (`$100` Flat Stake)

| Agent | Model Version | Regime | `1%` EV (`Plays / P&L / ROI`) | `2%` EV (`Plays / P&L / ROI`) | `3%` EV (`Plays / P&L / ROI`) | `5%` EV (`Plays / P&L / ROI`) | `10%` EV (`Plays / P&L / ROI`) |
|---|---|---|---|---|---|---|---|
| claude | `ncaaf_fundamental_v3.1` | `SPORTSBOOK_OPEN_SIM` | 2,038 / -$6,165.84 / -3.0% | 1,947 / -$5,721.51 / -2.9% | 1,861 / -$5,408.58 / -2.9% | 1,663 / -$6,137.80 / -3.7% | 1,251 / -$2,690.05 / -2.1% |
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_OPEN_SIM` | 2,011 / -$6,173.77 / -3.1% | 1,912 / -$4,806.04 / -2.5% | 1,828 / -$5,364.56 / -2.9% | 1,634 / -$5,315.77 / -3.2% | 1,263 / -$3,455.15 / -2.7% |
| antigravity | `ag_v4_fundamental_v4.0` | `SPORTSBOOK_OPEN_SIM` | 2,197 / -$11,785.59 / -5.4% | 2,128 / -$10,648.64 / -5.0% | 2,069 / -$9,517.51 / -4.6% | 1,948 / -$7,761.55 / -4.0% | 1,681 / -$8,301.40 / -4.9% |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_OPEN_SIM` | 2,116 / -$2,898.48 / -1.4% | 2,022 / -$4,007.68 / -2.0% | 1,927 / -$3,559.07 / -1.9% | 1,764 / -$1,926.87 / -1.1% | 1,392 / -$1,964.40 / -1.4% |
| codex | `codex_ncaaf_enhanced_U01` | `SPORTSBOOK_OPEN_SIM` | 2,108 / -$4,877.83 / -2.3% | 2,008 / -$4,818.21 / -2.4% | 1,936 / -$3,808.46 / -2.0% | 1,764 / -$3,320.62 / -1.9% | 1,394 / -$2,709.52 / -1.9% |

---

## 6. Controlled Feature-Group Ablations: Accuracy & Flat `$100` Betting Impact (`3%` EV)

Every ablation holds training window, architecture, and game universe identical while toggling exactly one newly available data/feature group.

| Sport | Evaluation Slice | Model / Ablation Variant | Games (`N`) | Log-Loss | Margin MAE | Regime | Plays | W-L-P | Net P&L ($) | ROI % | ROI (+1% Slip) | Max DD ($) |
|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| NFL | `CY2025_FULL` | `ag_v4_baseline_glm` | 284 | 0.64338 | 10.429 | `SPORTSBOOK_CLOSE_SIM` | 575 | 248-326-1 | -$4,586.35 | -7.98% | -8.98% | -$4,955.22 |
| NFL | `CY2025_FULL` | `ag_v4_fundamental_v4.0` | 284 | 0.63032 | 10.900 | `SPORTSBOOK_CLOSE_SIM` | 666 | 316-350-0 | -$655.03 | -0.98% | -1.98% | -$2,807.05 |
| NFL | `CY2025_FULL` | `ag_v4_1_no_causal_ridge` | 284 | 0.63169 | 10.295 | `SPORTSBOOK_CLOSE_SIM` | 563 | 250-312-1 | -$3,701.34 | -6.57% | -7.57% | -$4,139.44 |
| NFL | `CY2025_FULL` | `ag_v4_1_fundamental_v4.1` | 284 | 0.62643 | 10.245 | `SPORTSBOOK_CLOSE_SIM` | 578 | 260-317-1 | -$2,402.18 | -4.16% | -5.16% | -$2,908.44 |
| NFL | `CY2025_FULL` | `ag_v4_1_enhanced_v4.1` | 284 | 0.62281 | 10.195 | `SPORTSBOOK_CLOSE_SIM` | 567 | 260-306-1 | -$1,305.49 | -2.30% | -3.30% | -$2,313.68 |
| NBA | `CY2025_FULL` | `ag_v4_baseline_glm` | 1,336 | 0.61518 | 11.282 | `SPORTSBOOK_OPEN_SIM` | 2,816 | 1315-1501-0 | -$8,943.62 | -3.18% | -4.18% | -$15,431.17 |
| NBA | `CY2025_FULL` | `ag_v4_fundamental_v4.0` | 1,336 | 0.60987 | 12.362 | `SPORTSBOOK_OPEN_SIM` | 3,108 | 1460-1648-0 | -$10,339.30 | -3.33% | -4.33% | -$17,657.17 |
| NBA | `CY2025_FULL` | `ag_v4_1_no_causal_ridge` | 1,336 | 0.60550 | 11.114 | `SPORTSBOOK_OPEN_SIM` | 2,420 | 1184-1236-0 | +$5,201.87 | +2.15% | +1.15% | -$5,644.82 |
| NBA | `CY2025_FULL` | `ag_v4_1_no_player_box` | 1,336 | 0.60906 | 11.175 | `SPORTSBOOK_OPEN_SIM` | 2,494 | 1203-1291-0 | +$344.44 | +0.14% | -0.86% | -$6,338.08 |
| NBA | `CY2025_FULL` | `ag_v4_1_fundamental_v4.1` | 1,336 | 0.60527 | 11.119 | `SPORTSBOOK_OPEN_SIM` | 2,418 | 1173-1245-0 | +$4,282.55 | +1.77% | +0.77% | -$5,598.45 |
| NHL | `CY2025_FULL` | `ag_v4_baseline_glm` | 1,429 | 0.68258 | 2.162 | `SPORTSBOOK_OPEN_SIM` | 2,543 | 1333-1210-0 | -$411.65 | -0.16% | -1.16% | -$7,002.51 |
| NHL | `CY2025_FULL` | `ag_v4_fundamental_v4.0` | 1,429 | 0.68277 | 2.142 | `SPORTSBOOK_OPEN_SIM` | 2,529 | 1440-1089-0 | +$8,342.11 | +3.30% | +2.30% | -$3,301.99 |
| NHL | `CY2025_FULL` | `ag_v4_1_no_causal_ridge` | 1,266 | 0.68188 | 2.141 | `SPORTSBOOK_OPEN_SIM` | 2,444 | 1324-1120-0 | +$34.07 | +0.01% | -0.99% | -$5,101.19 |
| NHL | `CY2025_FULL` | `ag_v4_1_fundamental_v4.1` | 1,429 | 0.68124 | 2.131 | `SPORTSBOOK_OPEN_SIM` | 2,601 | 1439-1162-0 | +$7,360.21 | +2.83% | +1.83% | -$4,076.93 |
| NCAAB | `CY2025_FULL` | `ag_v4_baseline_glm` | 6,359 | 0.51357 | 11.482 | `SPORTSBOOK_OPEN_SIM` | 13,220 | 6478-6742-0 | -$76,928.29 | -5.82% | -6.82% | -$76,928.29 |
| NCAAB | `CY2025_FULL` | `ag_v4_fundamental_v4.0` | 6,359 | 0.49052 | 13.148 | `SPORTSBOOK_OPEN_SIM` | 13,409 | 6457-6952-0 | -$87,418.53 | -6.52% | -7.52% | -$87,418.53 |
| NCAAB | `NOV_DEC_2025_KP_COVERED` | `ag_v4_fundamental_v4.0` | 2,385 | 0.41437 | 15.842 | `SPORTSBOOK_OPEN_SIM` | 4,693 | 2201-2492-0 | -$34,326.54 | -7.31% | -8.31% | -$34,326.54 |
| NCAAB | `CY2025_FULL` | `ag_v4_1_no_causal_ridge` | 6,359 | 0.49162 | 10.084 | `SPORTSBOOK_OPEN_SIM` | 11,657 | 5631-6026-0 | -$67,015.98 | -5.75% | -6.75% | -$67,773.53 |
| NCAAB | `NOV_DEC_2025_KP_COVERED` | `ag_v4_1_no_causal_ridge` | 2,385 | 0.41640 | 11.154 | `SPORTSBOOK_OPEN_SIM` | 4,381 | 2077-2304-0 | -$23,105.81 | -5.27% | -6.27% | -$23,105.81 |
| NCAAB | `CY2025_FULL` | `ag_v4_1_no_player_box` | 6,359 | 0.49260 | 10.121 | `SPORTSBOOK_OPEN_SIM` | 11,646 | 5648-5998-0 | -$61,942.66 | -5.32% | -6.32% | -$62,592.43 |
| NCAAB | `NOV_DEC_2025_KP_COVERED` | `ag_v4_1_no_player_box` | 2,385 | 0.41796 | 11.147 | `SPORTSBOOK_OPEN_SIM` | 4,363 | 2087-2276-0 | -$20,285.70 | -4.65% | -5.65% | -$20,287.00 |
| NCAAB | `CY2025_FULL` | `ag_v4_1_fundamental_v4.1` | 6,359 | 0.48953 | 9.978 | `SPORTSBOOK_OPEN_SIM` | 11,540 | 5562-5978-0 | -$64,542.47 | -5.59% | -6.59% | -$65,000.02 |
| NCAAB | `NOV_DEC_2025_KP_COVERED` | `ag_v4_1_fundamental_v4.1` | 2,385 | 0.41298 | 10.948 | `SPORTSBOOK_OPEN_SIM` | 4,343 | 2057-2286-0 | -$23,026.34 | -5.30% | -6.30% | -$23,026.34 |
| NCAAB | `CY2025_FULL` | `ag_v4_1_enhanced_v4.1` | 6,359 | 0.48979 | 9.978 | `SPORTSBOOK_OPEN_SIM` | 11,584 | 5594-5990-0 | -$63,859.91 | -5.51% | -6.51% | -$64,217.46 |
| NCAAB | `NOV_DEC_2025_KP_COVERED` | `ag_v4_1_enhanced_v4.1` | 2,385 | 0.41324 | 10.949 | `SPORTSBOOK_OPEN_SIM` | 4,358 | 2071-2287-0 | -$22,164.33 | -5.09% | -6.09% | -$22,164.33 |
| NCAAF | `CY2025_FULL` | `ag_v4_baseline_glm` | 934 | 0.51600 | 14.315 | `SPORTSBOOK_OPEN_SIM` | 2,056 | 971-1083-2 | -$8,395.00 | -4.08% | -5.08% | -$10,685.82 |
| NCAAF | `CY2025_FULL` | `ag_v4_fundamental_v4.0` | 934 | 0.49227 | 16.916 | `SPORTSBOOK_OPEN_SIM` | 2,069 | 973-1095-1 | -$9,517.51 | -4.60% | -5.60% | -$11,511.30 |
| NCAAF | `CY2025_FULL` | `ag_v4_1_no_causal_ridge` | 934 | 0.48826 | 12.306 | `SPORTSBOOK_OPEN_SIM` | 1,824 | 861-962-1 | -$5,725.70 | -3.14% | -4.14% | -$7,914.94 |
| NCAAF | `CY2025_FULL` | `ag_v4_1_fundamental_v4.1` | 934 | 0.48807 | 12.295 | `SPORTSBOOK_OPEN_SIM` | 1,828 | 859-968-1 | -$5,364.56 | -2.93% | -3.93% | -$7,925.19 |

---

## 7. Monthly Hypothetical Performance Across 2025 (`3%` EV, Flat `$100` Stakes)

### 7.1 NFL Monthly Net P&L (`$100` Flat Stake, Primary Regime)

| Agent | Model Version | Regime | 2025-01 | 2025-02 | 2025-09 | 2025-10 | 2025-11 | 2025-12 | CY 2025 Total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_enhanced_v4.1` | `SPORTSBOOK_CLOSE_SIM` | -$648.71 | +$86.96 | -$593.81 | -$977.92 | +$895.82 | -$67.82 | **-$1,305.48** |
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_CLOSE_SIM` | -$490.24 | +$86.96 | -$864.80 | -$566.68 | +$414.77 | -$982.19 | **-$2,402.18** |
| claude | `nfl_fundamental_v3.1` | `SPORTSBOOK_CLOSE_SIM` | -$124.75 | +$86.96 | -$1,503.66 | -$571.64 | -$34.39 | -$391.86 | **-$2,539.34** |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_CLOSE_SIM` | -$409.26 | -$13.04 | -$1,806.38 | +$246.64 | -$1,522.12 | -$3,690.67 | **-$7,194.83** |
| codex | `codex_nfl_raw_only_U01` | `SPORTSBOOK_CLOSE_SIM` | — | — | -$312.90 | -$664.07 | -$1,171.96 | -$399.13 | **-$2,548.06** |

### 7.2 NBA Monthly Net P&L (`$100` Flat Stake, Primary Regime)

| Agent | Model Version | Regime | 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-10 | 2025-11 | 2025-12 | CY 2025 Total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_OPEN_SIM` | -$72.66 | +$1,536.15 | +$1,898.29 | +$256.98 | -$449.93 | -$795.27 | +$1,908.99 | **+$4,282.55** |
| antigravity | `ag_v4_1_market_residual_v4.1` | `SPORTSBOOK_OPEN_SIM` | -$949.85 | +$1,057.13 | +$2,299.07 | +$943.69 | -$47.49 | +$17.90 | +$1,402.90 | **+$4,723.35** |
| claude | `nba_players_v3.1` | `SPORTSBOOK_OPEN_SIM` | -$1,610.06 | -$3,570.09 | +$2,674.92 | -$2,365.55 | -$1,905.10 | -$5,470.25 | +$4,417.00 | **-$7,829.13** |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_OPEN_SIM` | -$2,881.96 | +$74.77 | +$1,124.06 | -$2,275.17 | -$901.01 | -$338.43 | +$3,481.99 | **-$1,715.75** |

### 7.3 NHL Monthly Net P&L (`$100` Flat Stake, Primary Regime)

| Agent | Model Version | Regime | 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-10 | 2025-11 | 2025-12 | CY 2025 Total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_OPEN_SIM` | +$4,482.16 | -$353.98 | -$10.54 | +$2,298.85 | +$2,903.88 | -$1,876.68 | -$83.47 | **+$7,360.22** |
| claude | `nhl_fundamental_v3.0` | `SPORTSBOOK_OPEN_SIM` | +$4,103.09 | +$1,077.76 | +$2,311.31 | -$100.14 | +$2,509.84 | -$468.74 | -$323.80 | **+$9,109.32** |
| claude | `nhl_players_v3.1` | `SPORTSBOOK_OPEN_SIM` | +$3,770.32 | -$1,283.28 | -$3,820.97 | -$1,689.99 | +$1,898.94 | +$1,907.22 | +$1,340.25 | **+$2,122.49** |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_OPEN_SIM` | +$340.50 | -$1,440.15 | -$1,783.23 | +$245.89 | +$1,154.35 | -$845.30 | -$1,412.81 | **-$3,740.75** |

### 7.4 NCAAB Monthly Net P&L (`$100` Flat Stake, Primary Regime)

| Agent | Model Version | Regime | 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-11 | 2025-12 | CY 2025 Total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_enhanced_v4.1` | `SPORTSBOOK_OPEN_SIM` | -$21,969.07 | -$9,364.62 | -$5,330.88 | -$621.42 | -$9,200.49 | -$17,373.43 | **-$63,859.91** |
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_OPEN_SIM` | -$21,854.51 | -$8,514.84 | -$6,001.76 | -$708.37 | -$9,505.10 | -$17,957.89 | **-$64,542.47** |
| claude | `ncaab_fundamental_v3.1` | `SPORTSBOOK_OPEN_SIM` | -$20,160.93 | -$10,080.73 | -$8,330.02 | -$1,004.79 | -$18,734.13 | -$13,225.36 | **-$71,535.96** |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_OPEN_SIM` | — | — | — | — | +$2,096.96 | -$4,052.46 | **-$1,955.50** |

### 7.5 NCAAF Monthly Net P&L (`$100` Flat Stake, Primary Regime)

| Agent | Model Version | Regime | 2025-01 | 2025-08 | 2025-09 | 2025-10 | 2025-11 | 2025-12 | CY 2025 Total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_fundamental_v4.1` | `SPORTSBOOK_OPEN_SIM` | -$639.74 | -$3,497.55 | -$1,345.94 | +$570.63 | -$1,459.45 | +$1,007.50 | **-$5,364.55** |
| claude | `ncaaf_fundamental_v3.1` | `SPORTSBOOK_OPEN_SIM` | -$625.97 | -$2,569.23 | -$292.26 | -$2,091.19 | +$582.26 | -$412.19 | **-$5,408.58** |
| codex | `codex_full_3.1.0` | `SPORTSBOOK_OPEN_SIM` | -$612.03 | -$2,284.48 | -$855.66 | +$1,679.37 | -$2,460.81 | +$974.55 | **-$3,559.06** |
| codex | `codex_ncaaf_enhanced_U01` | `SPORTSBOOK_OPEN_SIM` | — | -$4,572.95 | -$2,615.82 | +$1,970.78 | +$381.90 | +$1,027.64 | **-$3,808.45** |

---

## 8. Private Ledger & Reproducibility Artifacts

- **Sanitized Consolidated JSON:** [`control/evaluations/replay_2025/consolidated_2025_apples_to_apples.json`](replay_2025/consolidated_2025_apples_to_apples.json)
- **Sanitized `1%–10%` Edge & Market CSV (`1,424` rows):** [`control/evaluations/replay_2025/consolidated_2025_edge_thresholds_usd100.csv`](replay_2025/consolidated_2025_edge_thresholds_usd100.csv)
- **78M-Row Warehouse Accounting Report:** [`control/WAREHOUSE_78M_ROW_ACCOUNTING.md`](../WAREHOUSE_78M_ROW_ACCOUNTING.md)
- **Analysis & Rendering Source Code:** [`src/betting_analyst/replay_2025/extended_2025_analysis.py`](../../src/betting_analyst/replay_2025/extended_2025_analysis.py) and [`src/betting_analyst/replay_2025/render_consolidated_reports.py`](../../src/betting_analyst/replay_2025/render_consolidated_reports.py)
- **Private Sealed Play Ledger (`0700 root:root` on `seeker-02`, never committed to GitHub):** `/opt/quant-lab-v2/evaluations/replay_2025/plays_2025_ev1pct_usd100.parquet` (`487,423` plays)
