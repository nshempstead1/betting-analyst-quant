# Antigravity V6 — Independent 5-Sport 2025 & 2026 Rebuild Report (`REBUILD-2526-01-AG`)

- **Model Owner / Isolation:** Antigravity (`antigravity-research`, UID `993`, `POLYMARKET_LIVE_TRADING=0`, zero peer inputs, zero protected holdout access).
- **Ordinary Historical Cutoff:** `<= 2026-12-21` (strictly BEFORE `2026-12-22` protected prospective holdout).
- **Evaluation Tracks:**
  - **Track A (Expanding Walk-Forward):** Quarterly chronological expanding refits (semi-annual H1/H2 for NCAAB >20k rows) with 1-day embargo across both Calendar 2025 and Completed Ordinary 2026 (reported separately).
  - **Track B (Fixed End-2025 Fit on 2026):** Single frozen fit on `<= 2025-12-30` evaluated untouched on eligible 2026 games (`2026-01-01 .. 2026-12-21`).
- **Classification:** `HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY` — zero production deployment or live order changes.

## 1. Programmatic Data Utilization & Coverage Receipts (`raw_v2_20261224T123054Z_622015` + 340-Date KenPom PIT)

| Sport | History Window | Total Games | 2025 Games | 2026 Games | Fund Feats | Enh Feats | Files Read | Raw Rows Read | Duration | Predictions SHA-256 (12c) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **NFL** | `2016-09-08..2026-12-21` | 2,973 | 284 | 251 | 84 | 84 | 54 | 1,402,471 | 30.7s | `ec502847632b` |
| **NBA** | `2015-10-27..2026-12-21` | 14,614 | 1,336 | 1,264 | 86 | 86 | 36 | 786,766 | 177.1s | `33fff820a2a1` |
| **NHL** | `2015-10-05..2026-12-21` | 15,050 | 1,405 | 1,315 | 77 | 77 | 26 | 3,909,442 | 149.8s | `f5bbb79c68e5` |
| **NCAAB** | `2018-11-06..2026-12-21` | 49,756 | 6,359 | 6,213 | 80 | 89 | 1082 | 26,270,001 | 428.7s | `bc42a85c4815` |
| **NCAAF** | `2016-08-27..2026-12-21` | 9,548 | 934 | 924 | 72 | 72 | 72 | 638,403 | 130.8s | `e1fdeeebf13c` |
| **Total** | — | — | — | — | — | — | **1270** | **33,007,083** | — | — |

## 2. Dual-Track Forecasting Accuracy, Calibration & Matched Market Comparison (2025 vs. 2026)

| Sport | Family | Track / Year | N Games | Acc % | Log-Loss | Brier | ECE | Margin MAE | Total MAE | Matched Mkt N | ΔLL vs Mkt | Mkt-Res Corr |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NFL** | `V6_FUNDAMENTAL` | WF 2025 | 284 | 61.27% | 0.64217 | 0.22582 | 0.0535 | 10.412 | 10.511 | 284 | +0.03183 | -0.0485 |
| **NFL** | `V6_FUNDAMENTAL` | WF 2026 | 251 | 63.75% | 0.61971 | 0.21606 | 0.0494 | 9.552 | 11.142 | 251 | +0.01198 | 0.0548 |
| **NFL** | `V6_FUNDAMENTAL` | Fixed End-25 -> 2026 | 251 | 64.54% | 0.61978 | 0.21592 | 0.0526 | 9.566 | 11.128 | 251 | +0.01204 | 0.0547 |
| **NFL** | `V6_MARKET_INFORMED` | WF 2025 | 284 | 65.85% | 0.61771 | 0.21504 | 0.0612 | 10.412 | 10.511 | 284 | +0.00737 | -0.0167 |
| **NFL** | `V6_MARKET_INFORMED` | WF 2026 | 251 | 65.34% | 0.61303 | 0.21329 | 0.0590 | 9.552 | 11.142 | 251 | +0.00529 | -0.0782 |
| **NBA** | `V6_FUNDAMENTAL` | WF 2025 | 1,336 | 67.96% | 0.60575 | 0.20939 | 0.0343 | 11.126 | 15.089 | 1,241 | +0.00316 | 0.0767 |
| **NBA** | `V6_FUNDAMENTAL` | WF 2026 | 1,264 | 67.33% | 0.59652 | 0.20525 | 0.0296 | 11.433 | 15.137 | 728 | +0.03038 | -0.0311 |
| **NBA** | `V6_FUNDAMENTAL` | Fixed End-25 -> 2026 | 1,264 | 67.01% | 0.59660 | 0.20526 | 0.0295 | 11.441 | 15.114 | 728 | +0.02994 | -0.0292 |
| **NBA** | `V6_MARKET_INFORMED` | WF 2025 | 1,336 | 68.26% | 0.60281 | 0.20831 | 0.0363 | 11.126 | 15.089 | 1,241 | -0.00001 | 0.0338 |
| **NBA** | `V6_MARKET_INFORMED` | WF 2026 | 1,264 | 69.54% | 0.58318 | 0.19987 | 0.0196 | 11.433 | 15.137 | 728 | +0.01406 | -0.0419 |
| **NHL** | `V6_FUNDAMENTAL` | WF 2025 | 1,405 | 57.08% | 0.67446 | 0.24084 | 0.0137 | 2.060 | 1.850 | 1,321 | +0.00681 | 0.0272 |
| **NHL** | `V6_FUNDAMENTAL` | WF 2026 | 1,315 | 57.79% | 0.67095 | 0.23922 | 0.0333 | 2.077 | 1.832 | 37 | +0.00804 | 0.0216 |
| **NHL** | `V6_FUNDAMENTAL` | Fixed End-25 -> 2026 | 1,315 | 57.64% | 0.67116 | 0.23932 | 0.0278 | 2.079 | 1.831 | 37 | +0.00829 | 0.0141 |
| **NHL** | `V6_MARKET_INFORMED` | WF 2025 | 1,405 | 56.73% | 0.66823 | 0.23798 | 0.0360 | 2.060 | 1.850 | 1,321 | +0.00018 | 0.0382 |
| **NHL** | `V6_MARKET_INFORMED` | WF 2026 | 1,315 | 57.95% | 0.66945 | 0.23836 | 0.0286 | 2.077 | 1.832 | 37 | -0.03352 | 0.3085 |
| **NCAAB** | `V6_FUNDAMENTAL` | WF 2025 | 6,359 | 75.23% | 0.49163 | 0.16354 | 0.0149 | 9.985 | 13.894 | 5,637 | +0.01968 | 0.0068 |
| **NCAAB** | `V6_FUNDAMENTAL` | WF 2026 | 6,213 | 73.12% | 0.50943 | 0.17231 | 0.0203 | 10.121 | 13.940 | 0 | N/A | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | Fixed End-25 -> 2026 | 6,213 | 73.10% | 0.50916 | 0.17221 | 0.0215 | 10.113 | 13.954 | 0 | N/A | N/A |
| **NCAAB** | `V6_MARKET_INFORMED` | WF 2025 | 6,359 | 76.33% | 0.47197 | 0.15666 | 0.0165 | 9.985 | 13.894 | 5,637 | -0.00203 | 0.0468 |
| **NCAAB** | `V6_MARKET_INFORMED` | WF 2026 | 6,213 | 73.36% | 0.49039 | 0.16618 | 0.0285 | 10.121 | 13.940 | 0 | N/A | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | WF 2025 | 6,359 | 75.55% | 0.48669 | 0.16183 | 0.0143 | 9.947 | 13.803 | 5,637 | +0.01457 | 0.0275 |
| **NCAAB** | `V6_ENHANCED_KENPOM` | WF 2026 | 6,213 | 73.39% | 0.50551 | 0.17114 | 0.0263 | 10.026 | 13.846 | 0 | N/A | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | Fixed End-25 -> 2026 | 6,213 | 73.51% | 0.50519 | 0.17103 | 0.0259 | 10.002 | 13.856 | 0 | N/A | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | WF 2025 | 934 | 75.05% | 0.48791 | 0.16341 | 0.0338 | 12.308 | 12.626 | 847 | +0.01985 | -0.0055 |
| **NCAAF** | `V6_FUNDAMENTAL` | WF 2026 | 924 | 74.78% | 0.49641 | 0.16502 | 0.0335 | 12.781 | 12.381 | 0 | N/A | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | Fixed End-25 -> 2026 | 924 | 75.32% | 0.49652 | 0.16500 | 0.0311 | 12.785 | 12.362 | 0 | N/A | N/A |
| **NCAAF** | `V6_MARKET_INFORMED` | WF 2025 | 934 | 76.34% | 0.47380 | 0.15838 | 0.0383 | 12.308 | 12.626 | 847 | +0.00429 | -0.0213 |
| **NCAAF** | `V6_MARKET_INFORMED` | WF 2026 | 924 | 77.16% | 0.47618 | 0.15845 | 0.0287 | 12.781 | 12.381 | 0 | N/A | N/A |

## 3. Controlled Chronological Feature Ablations (ΔLog-Loss Impact on 2025 & 2026)

*Note: For `drop_*` ablations, **positive** `ΔLL when dropped` means dropping that feature group worsened log-loss (i.e., the feature group **helped**). For `add_official_kenpom_pit`, **negative** `ΔLL` means adding prior-day Official KenPom PIT **improved** log-loss.*

| Sport | Ablation Variant | Feats | 2025 LL | ΔLL 2025 | 2026 LL | ΔLL 2026 | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **NFL** | `full_v6_fundamental` | 84 | 0.64217 | +0.00000 | 0.61971 | +0.00000 | BASELINE |
| **NFL** | `drop_player_roster` | 82 | 0.64057 | -0.00160 | 0.62205 | +0.00234 | MIXED |
| **NFL** | `drop_schedule_fatigue` | 74 | 0.64079 | -0.00138 | 0.62159 | +0.00188 | MIXED |
| **NFL** | `drop_v6_matchup_interactions` | 75 | 0.64219 | +0.00002 | 0.61998 | +0.00027 | HELPED BOTH YEARS |
| **NFL** | `drop_ridge_opponent` | 70 | 0.64217 | +0.00000 | 0.61971 | +0.00000 | MIXED |
| **NBA** | `full_v6_fundamental` | 86 | 0.60575 | +0.00000 | 0.59652 | +0.00000 | BASELINE |
| **NBA** | `drop_player_roster` | 76 | 0.60823 | +0.00248 | 0.59976 | +0.00324 | HELPED BOTH YEARS |
| **NBA** | `drop_schedule_fatigue` | 75 | 0.60780 | +0.00205 | 0.59708 | +0.00056 | HELPED BOTH YEARS |
| **NBA** | `drop_v6_matchup_interactions` | 77 | 0.60571 | -0.00004 | 0.59547 | -0.00105 | HURT BOTH YEARS |
| **NBA** | `drop_ridge_opponent` | 72 | 0.60575 | +0.00000 | 0.59652 | +0.00000 | MIXED |
| **NHL** | `full_v6_fundamental` | 77 | 0.67446 | +0.00000 | 0.67095 | +0.00000 | BASELINE |
| **NHL** | `drop_schedule_fatigue` | 66 | 0.67336 | -0.00110 | 0.67165 | +0.00070 | MIXED |
| **NHL** | `drop_v6_matchup_interactions` | 68 | 0.67433 | -0.00013 | 0.67097 | +0.00002 | MIXED |
| **NHL** | `drop_ridge_opponent` | 53 | 0.67446 | +0.00000 | 0.67095 | +0.00000 | MIXED |
| **NCAAB** | `full_v6_fundamental` | 80 | 0.49163 | +0.00000 | 0.50943 | +0.00000 | BASELINE |
| **NCAAB** | `drop_player_roster` | 70 | 0.49312 | +0.00149 | 0.51165 | +0.00222 | HELPED BOTH YEARS |
| **NCAAB** | `drop_schedule_fatigue` | 70 | 0.49214 | +0.00051 | 0.50985 | +0.00042 | HELPED BOTH YEARS |
| **NCAAB** | `drop_v6_matchup_interactions` | 71 | 0.49597 | +0.00434 | 0.51433 | +0.00490 | HELPED BOTH YEARS |
| **NCAAB** | `drop_ridge_opponent` | 66 | 0.49163 | +0.00000 | 0.50943 | +0.00000 | MIXED |
| **NCAAB** | `add_official_kenpom_pit` (All) | 89 | 0.48669 | -0.00494 | 0.50551 | -0.00392 | HELPED BOTH YEARS |
| **NCAAB** | `paired_kenpom_matched` (N25=4,796, N26=4,679) | 89 | 0.52044 vs 0.52701 | -0.00657 | 0.54678 vs 0.55230 | -0.00552 | Margin MAE 25: 9.50->9.46; 26: 9.69->9.56 |
| **NCAAF** | `full_v6_fundamental` | 72 | 0.48791 | +0.00000 | 0.49641 | +0.00000 | BASELINE |
| **NCAAF** | `drop_player_roster` | 71 | 0.48777 | -0.00014 | 0.49629 | -0.00012 | HURT BOTH YEARS |
| **NCAAF** | `drop_schedule_fatigue` | 62 | 0.48751 | -0.00040 | 0.49668 | +0.00027 | MIXED |
| **NCAAF** | `drop_v6_matchup_interactions` | 63 | 0.48795 | +0.00004 | 0.49535 | -0.00106 | MIXED |
| **NCAAF** | `drop_ridge_opponent` | 58 | 0.48791 | +0.00000 | 0.49641 | +0.00000 | MIXED |

## 4. Predeclared Primary Betting Strategy Evaluation (`2024` Dev Selection -> Frozen `2025` & `2026` Replay)

| Sport | Family | Market | Regime (Provenance) | Rule | Yr | Priced | Plays (Uniq) | W-L-P | Flat $100 P&L (1u) | ROI % | Slip+1% | Slip+2% | MaxDD $ | 95% CI % | CLV bps |
|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|
| **NFL** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 284 | 197 (197) | 72-125-0 | -812 (-8.12u) | -4.12% | -7.00% | -9.68% | 1,411 | [-23.7, +14.4] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 251 | 178 (178) | 72-106-0 | +426 (+4.26u) | +2.39% | -0.58% | -3.36% | 2,230 | [-17.5, +23.1] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 251 | 180 (180) | 74-106-0 | +147 (+1.47u) | +0.81% | -2.04% | -4.71% | 2,400 | [-16.8, +20.4] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 255 | 179 (179) | 68-111-0 | +107 (+1.07u) | +0.60% | -2.40% | -5.21% | 1,669 | [-20.3, +26.8] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026 | 29 | 24 (24) | 9-15-0 | -535 (-5.34u) | -22.27% | -23.96% | -25.57% | 792 | [-43.7, +17.4] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026-Fix | 29 | 24 (24) | 9-15-0 | -535 (-5.34u) | -22.27% | -23.96% | -25.57% | 792 | [-43.7, +17.4] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ACTIVE_RULE` (EV>=2%) | 2025 | 284 | 202 (202) | 98-103-1 | -1,325 (-13.25u) | -6.56% | -8.31% | -9.99% | 1,520 | [-17.7, +5.2] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ACTIVE_RULE` (EV>=2%) | 2026 | 251 | 184 (184) | 95-84-5 | +295 (+2.95u) | +1.60% | -0.26% | -2.05% | 2,150 | [-13.3, +17.4] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ACTIVE_RULE` (EV>=2%) | 2026-Fix | 251 | 184 (184) | 92-88-4 | -391 (-3.91u) | -2.12% | -3.92% | -5.66% | 2,456 | [-17.4, +16.1] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | SPREAD | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 255 | 168 (168) | 84-84-0 | -766 (-7.66u) | -4.56% | -6.35% | -8.07% | 1,416 | [-17.4, +9.9] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 284 | 201 (201) | 96-105-0 | -1,692 (-16.92u) | -8.42% | -10.14% | -11.80% | 3,222 | [-21.2, +4.9] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 251 | 183 (183) | 84-99-0 | -2,212 (-22.12u) | -12.09% | -13.74% | -15.33% | 2,763 | [-23.8, +0.7] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 251 | 191 (191) | 88-103-0 | -2,242 (-22.42u) | -11.74% | -13.40% | -15.00% | 2,880 | [-23.1, +0.2] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 255 | 171 (171) | 75-92-4 | -2,398 (-23.98u) | -14.02% | -15.59% | -17.10% | 2,960 | [-27.0, -1.2] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026 | 29 | 22 (22) | 13-9-0 | +277 (+2.77u) | +12.61% | +10.50% | +8.48% | 200 | [-30.3, +45.5] | N/A |
| **NFL** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026-Fix | 29 | 22 (22) | 13-9-0 | +277 (+2.77u) | +12.61% | +10.50% | +8.48% | 200 | [-30.3, +45.5] | N/A |
| **NFL** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 284 | 102 (102) | 56-46-0 | -1,164 (-11.64u) | -11.42% | -12.90% | -14.33% | 1,513 | [-29.3, +7.0] | N/A |
| **NFL** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 251 | 45 (45) | 17-28-0 | -668 (-6.68u) | -14.84% | -17.16% | -19.34% | 1,005 | [-52.6, +15.3] | N/A |
| **NFL** | `V6_MARKET_INFORMED` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 255 | 99 (99) | 56-43-0 | -947 (-9.47u) | -9.56% | -11.07% | -12.52% | 1,324 | [-25.4, +9.4] | N/A |
| **NFL** | `V6_MARKET_INFORMED` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026 | 29 | 14 (14) | 5-9-0 | -507 (-5.07u) | -36.21% | -37.42% | -38.59% | 694 | [-79.4, -4.2] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,241 | 848 (848) | 324-524-0 | +1,493 (+14.93u) | +1.76% | -1.72% | -4.89% | 6,351 | [-9.7, +14.7] | +77.5 |
| **NBA** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,164 | 764 (764) | 280-484-0 | -8,573 (-85.73u) | -11.22% | -13.85% | -16.28% | 14,215 | [-21.6, -0.4] | +70.1 |
| **NBA** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,164 | 763 (763) | 275-488-0 | -9,622 (-96.22u) | -12.61% | -15.19% | -17.59% | 14,716 | [-21.4, -3.0] | +78.3 |
| **NBA** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,242 | 868 (868) | 308-560-0 | -5,293 (-52.93u) | -6.10% | -9.03% | -11.74% | 8,847 | [-15.6, +3.6] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,169 | 796 (796) | 253-543-0 | -16,774 (-167.74u) | -21.07% | -23.40% | -25.56% | 19,513 | [-30.8, -11.4] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,169 | 806 (806) | 257-549-0 | -16,611 (-166.11u) | -20.61% | -22.96% | -25.15% | 19,030 | [-29.7, -11.3] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 369 | 246 (246) | 85-161-0 | -261 (-2.61u) | -1.06% | -4.25% | -7.21% | 3,407 | [-20.6, +18.8] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026 | 728 | 533 (533) | 159-374-0 | -10,901 (-109.01u) | -20.45% | -23.01% | -25.38% | 13,574 | [-32.0, -6.7] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026-Fix | 728 | 533 (533) | 166-367-0 | -9,708 (-97.08u) | -18.21% | -20.81% | -23.22% | 12,707 | [-31.3, -5.2] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,242 | 805 (805) | 407-398-0 | -2,568 (-25.68u) | -3.19% | -5.01% | -6.76% | 3,699 | [-9.2, +3.5] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,169 | 755 (755) | 391-364-0 | -806 (-8.06u) | -1.07% | -2.92% | -4.71% | 2,830 | [-7.9, +5.9] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,169 | 759 (759) | 396-363-0 | -246 (-2.46u) | -0.32% | -2.19% | -3.99% | 2,854 | [-7.5, +6.6] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,242 | 853 (853) | 427-426-0 | -3,649 (-36.49u) | -4.28% | -6.07% | -7.80% | 4,930 | [-10.5, +2.2] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,169 | 788 (788) | 372-416-0 | -7,704 (-77.04u) | -9.78% | -11.47% | -13.10% | 8,348 | [-16.6, -3.5] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,169 | 781 (781) | 375-406-0 | -6,445 (-64.45u) | -8.25% | -9.97% | -11.63% | 7,104 | [-15.0, -2.0] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | SPREAD | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 369 | 241 (241) | 124-114-3 | -120 (-1.20u) | -0.50% | -2.34% | -4.11% | 1,941 | [-12.5, +10.6] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2025 | 1,243 | 707 (707) | 371-336-0 | +119 (+1.19u) | +0.17% | -1.71% | -3.52% | 2,971 | [-7.9, +8.0] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2026 | 1,169 | 625 (625) | 327-298-0 | -49 (-0.49u) | -0.08% | -1.95% | -3.76% | 2,606 | [-7.6, +7.1] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2026-Fix | 1,169 | 641 (641) | 333-308-0 | -504 (-5.04u) | -0.79% | -2.65% | -4.44% | 2,919 | [-8.8, +6.3] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,242 | 866 (866) | 406-460-0 | -9,025 (-90.25u) | -10.42% | -12.10% | -13.72% | 9,697 | [-17.5, -3.9] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,169 | 787 (787) | 389-398-0 | -4,457 (-44.57u) | -5.66% | -7.43% | -9.13% | 5,177 | [-11.9, +0.2] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,169 | 793 (793) | 394-399-0 | -4,110 (-41.10u) | -5.18% | -6.96% | -8.67% | 4,957 | [-11.0, +0.7] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 369 | 245 (245) | 111-133-1 | -3,215 (-32.15u) | -13.12% | -14.74% | -16.30% | 3,457 | [-23.8, -2.7] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026 | 728 | 472 (472) | 235-234-3 | -2,125 (-21.25u) | -4.50% | -6.28% | -7.98% | 3,585 | [-13.9, +4.0] | N/A |
| **NBA** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026-Fix | 728 | 477 (477) | 234-239-4 | -2,716 (-27.16u) | -5.69% | -7.44% | -9.13% | 3,588 | [-14.7, +2.9] | N/A |
| **NBA** | `V6_MARKET_INFORMED` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=3%) | 2025 | 1,241 | 210 (210) | 93-117-0 | +518 (+5.18u) | +2.46% | +0.08% | -2.19% | 1,446 | [-15.3, +19.8] | +60.9 |
| **NBA** | `V6_MARKET_INFORMED` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=3%) | 2026 | 1,164 | 142 (142) | 58-84-0 | -1,757 (-17.57u) | -12.38% | -14.30% | -16.13% | 3,610 | [-29.6, +4.3] | +118.3 |
| **NBA** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,242 | 665 (665) | 223-442-0 | -6,854 (-68.54u) | -10.31% | -13.14% | -15.76% | 7,820 | [-20.8, -0.1] | N/A |
| **NBA** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,169 | 597 (597) | 175-422-0 | -15,020 (-150.20u) | -25.16% | -27.44% | -29.56% | 16,016 | [-36.7, -11.8] | N/A |
| **NBA** | `V6_MARKET_INFORMED` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 369 | 192 (192) | 64-128-0 | -1,505 (-15.05u) | -7.84% | -10.67% | -13.32% | 3,492 | [-27.0, +9.5] | N/A |
| **NBA** | `V6_MARKET_INFORMED` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026 | 728 | 406 (406) | 103-303-0 | -11,189 (-111.89u) | -27.56% | -30.02% | -32.28% | 12,090 | [-42.7, -13.9] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,321 | 837 (837) | 333-428-76 | -2,914 (-29.14u) | -3.48% | -5.44% | -7.30% | 6,185 | [-11.0, +3.2] | +90.2 |
| **NHL** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,311 | 694 (694) | 294-347-53 | -1,262 (-12.62u) | -1.82% | -3.80% | -5.70% | 3,884 | [-10.1, +7.2] | +77.4 |
| **NHL** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,311 | 699 (699) | 307-339-53 | +906 (+9.06u) | +1.30% | -0.75% | -2.71% | 2,595 | [-6.5, +10.8] | +78.1 |
| **NHL** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,321 | 819 (819) | 302-442-75 | -6,844 (-68.44u) | -8.36% | -10.24% | -12.04% | 9,484 | [-15.3, -0.8] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,311 | 735 (735) | 309-377-49 | -2,053 (-20.53u) | -2.79% | -4.79% | -6.70% | 5,514 | [-9.9, +5.5] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,311 | 714 (714) | 294-376-44 | -3,532 (-35.32u) | -4.95% | -6.92% | -8.80% | 5,812 | [-13.2, +3.4] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026 | 37 | 20 (20) | 7-12-1 | -389 (-3.89u) | -19.45% | -21.13% | -22.73% | 544 | [-56.1, +24.4] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026-Fix | 37 | 20 (20) | 9-11-0 | -84 (-0.84u) | -4.19% | -6.29% | -8.29% | 344 | [-46.3, +40.5] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,320 | 720 (720) | 437-283-0 | +1,902 (+19.02u) | +2.64% | +0.86% | -0.85% | 2,218 | [-4.1, +9.1] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,311 | 703 (703) | 436-267-0 | +2,034 (+20.34u) | +2.89% | +1.14% | -0.55% | 1,559 | [-3.9, +9.5] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,311 | 717 (717) | 445-272-0 | +2,298 (+22.98u) | +3.20% | +1.43% | -0.27% | 1,648 | [-3.7, +9.4] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,320 | 708 (708) | 408-300-0 | -2,215 (-22.15u) | -3.13% | -4.79% | -6.40% | 3,146 | [-9.2, +3.6] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,311 | 726 (726) | 426-300-0 | -2,248 (-22.48u) | -3.10% | -4.74% | -6.33% | 3,817 | [-9.9, +3.5] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,311 | 730 (730) | 431-299-0 | -1,087 (-10.87u) | -1.49% | -3.18% | -4.82% | 3,518 | [-7.7, +4.5] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2025 | 1,321 | 719 (719) | 399-320-0 | +1,476 (+14.76u) | +2.05% | +0.20% | -1.58% | 2,193 | [-5.5, +9.3] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2026 | 1,311 | 632 (632) | 359-273-0 | +2,771 (+27.71u) | +4.39% | +2.50% | +0.67% | 1,885 | [-3.3, +12.0] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2026-Fix | 1,311 | 630 (630) | 359-271-0 | +2,890 (+28.90u) | +4.59% | +2.70% | +0.87% | 1,919 | [-2.4, +10.9] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,321 | 915 (915) | 486-429-0 | -418 (-4.18u) | -0.46% | -2.29% | -4.07% | 2,156 | [-6.5, +5.0] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,311 | 806 (806) | 407-399-0 | -3,616 (-36.16u) | -4.49% | -6.27% | -7.98% | 5,353 | [-11.1, +3.0] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 1,311 | 812 (812) | 410-402-0 | -3,845 (-38.45u) | -4.74% | -6.51% | -8.22% | 5,265 | [-11.3, +2.2] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026 | 37 | 23 (23) | 15-7-1 | +668 (+6.68u) | +29.04% | +26.69% | +24.43% | 300 | [-14.1, +61.9] | N/A |
| **NHL** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026-Fix | 37 | 22 (22) | 14-7-1 | +578 (+5.78u) | +26.26% | +23.97% | +21.77% | 300 | [-14.1, +60.9] | N/A |
| **NHL** | `V6_MARKET_INFORMED` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,321 | 523 (523) | 271-207-45 | +1,332 (+13.32u) | +2.55% | +0.80% | -0.89% | 1,744 | [-5.5, +10.8] | +105.1 |
| **NHL** | `V6_MARKET_INFORMED` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,311 | 306 (306) | 154-130-22 | -161 (-1.61u) | -0.53% | -2.24% | -3.90% | 1,315 | [-11.4, +9.7] | +89.1 |
| **NHL** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 1,321 | 567 (567) | 271-251-45 | -403 (-4.03u) | -0.71% | -2.51% | -4.24% | 2,777 | [-8.9, +7.1] | N/A |
| **NHL** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 1,311 | 476 (476) | 214-228-34 | -2,203 (-22.03u) | -4.63% | -6.39% | -8.09% | 3,697 | [-14.3, +5.9] | N/A |
| **NHL** | `V6_MARKET_INFORMED` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2026 | 37 | 25 (25) | 15-9-1 | +796 (+7.96u) | +31.85% | +29.07% | +26.41% | 400 | [-4.4, +64.5] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,637 | 3,645 (3,645) | 1412-2233-0 | -61,166 (-611.66u) | -16.78% | -19.48% | -21.86% | 61,166 | [-21.7, -12.0] | +50.7 |
| **NCAAB** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,465 | 3,510 (3,510) | 1401-2109-0 | -46,258 (-462.58u) | -13.18% | -16.28% | -18.86% | 46,913 | [-17.5, -7.2] | +55.2 |
| **NCAAB** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,465 | 3,514 (3,514) | 1411-2103-0 | -44,577 (-445.76u) | -12.69% | -15.79% | -18.39% | 45,132 | [-17.6, -7.2] | +55.1 |
| **NCAAB** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,636 | 3,771 (3,771) | 1343-2428-0 | -61,562 (-615.62u) | -16.33% | -19.42% | -22.11% | 61,562 | [-21.6, -11.0] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,501 | 3,603 (3,603) | 1348-2255-0 | -55,574 (-555.74u) | -15.42% | -18.48% | -21.05% | 55,748 | [-20.2, -9.7] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,501 | 3,602 (3,602) | 1346-2256-0 | -55,371 (-553.71u) | -15.37% | -18.44% | -21.01% | 55,545 | [-20.2, -9.9] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 1,592 | 1,269 (1,269) | 340-929-0 | -38,162 (-381.62u) | -30.07% | -33.39% | -36.19% | 40,167 | [-37.9, -21.6] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,801 | 4,021 (4,021) | 2079-1942-0 | -3,282 (-32.82u) | -0.82% | -2.69% | -4.50% | 8,563 | [-3.7, +1.8] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,662 | 3,931 (3,931) | 2025-1906-0 | -6,512 (-65.11u) | -1.66% | -3.50% | -5.28% | 8,454 | [-4.2, +1.2] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,662 | 3,919 (3,919) | 1997-1922-0 | -10,605 (-106.05u) | -2.71% | -4.53% | -6.29% | 12,345 | [-5.3, +0.5] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,800 | 4,098 (4,098) | 2069-2029-0 | -13,970 (-139.69u) | -3.41% | -5.22% | -6.97% | 15,337 | [-6.1, -0.3] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,662 | 4,029 (4,029) | 2046-1983-0 | -12,132 (-121.32u) | -3.01% | -4.83% | -6.58% | 14,936 | [-6.3, -0.0] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,662 | 4,006 (4,006) | 2030-1976-0 | -12,859 (-128.59u) | -3.21% | -5.02% | -6.77% | 15,797 | [-6.7, -0.0] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | SPREAD | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 1,663 | 1,400 (1,400) | 699-693-8 | -6,304 (-63.04u) | -4.50% | -6.27% | -7.98% | 7,839 | [-9.2, -0.1] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,806 | 4,438 (4,438) | 2308-2130-0 | -3,294 (-32.94u) | -0.74% | -2.60% | -4.39% | 8,824 | [-3.3, +2.1] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,662 | 4,168 (4,168) | 2203-1965-0 | +3,802 (+38.02u) | +0.91% | -0.98% | -2.80% | 6,772 | [-2.6, +4.6] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,662 | 4,196 (4,196) | 2199-1997-0 | +240 (+2.40u) | +0.06% | -1.82% | -3.62% | 8,496 | [-3.4, +3.5] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,805 | 4,388 (4,388) | 2184-2204-0 | -21,794 (-217.94u) | -4.97% | -6.75% | -8.46% | 22,347 | [-7.5, -2.2] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,662 | 4,184 (4,184) | 2101-2083-0 | -17,333 (-173.33u) | -4.14% | -5.94% | -7.67% | 18,413 | [-6.9, -1.2] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,662 | 4,221 (4,221) | 2124-2097-0 | -16,620 (-166.20u) | -3.94% | -5.74% | -7.47% | 17,498 | [-6.5, -1.0] | N/A |
| **NCAAB** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 1,663 | 1,247 (1,247) | 612-630-5 | -7,854 (-78.54u) | -6.30% | -8.04% | -9.72% | 8,016 | [-10.9, -1.0] | N/A |
| **NCAAB** | `V6_MARKET_INFORMED` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,637 | 371 (371) | 147-224-0 | -7,315 (-73.15u) | -19.72% | -21.71% | -23.59% | 8,080 | [-33.6, -4.8] | +61.4 |
| **NCAAB** | `V6_MARKET_INFORMED` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,465 | 71 (71) | 45-26-0 | -258 (-2.58u) | -3.64% | -5.12% | -6.56% | 691 | [-27.1, +13.5] | +86.5 |
| **NCAAB** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,636 | 1,864 (1,864) | 711-1153-0 | -25,312 (-253.12u) | -13.58% | -16.09% | -18.40% | 25,968 | [-20.1, -7.5] | N/A |
| **NCAAB** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,501 | 1,573 (1,573) | 771-802-0 | -10,134 (-101.34u) | -6.44% | -8.52% | -10.48% | 12,716 | [-11.8, -0.8] | N/A |
| **NCAAB** | `V6_MARKET_INFORMED` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 1,592 | 459 (459) | 180-279-0 | -9,462 (-94.62u) | -20.61% | -22.93% | -25.03% | 9,893 | [-31.7, -8.8] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,637 | 3,512 (3,512) | 1645-1867-0 | -38,354 (-383.54u) | -10.92% | -13.36% | -15.54% | 38,509 | [-15.9, -5.8] | +68.0 |
| **NCAAB** | `V6_ENHANCED_KENPOM` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,465 | 3,254 (3,254) | 1448-1806-0 | -39,564 (-395.64u) | -12.16% | -14.86% | -17.13% | 39,862 | [-17.2, -7.2] | +62.4 |
| **NCAAB** | `V6_ENHANCED_KENPOM` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,465 | 3,239 (3,239) | 1431-1808-0 | -40,541 (-405.41u) | -12.52% | -15.22% | -17.49% | 40,839 | [-17.2, -7.3] | +63.8 |
| **NCAAB** | `V6_ENHANCED_KENPOM` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,636 | 3,602 (3,602) | 1541-2061-0 | -38,374 (-383.74u) | -10.65% | -13.49% | -15.99% | 38,399 | [-15.7, -5.6] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,501 | 3,350 (3,350) | 1391-1959-0 | -44,779 (-447.79u) | -13.37% | -16.17% | -18.53% | 45,053 | [-18.7, -6.9] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,501 | 3,352 (3,352) | 1396-1956-0 | -42,271 (-422.71u) | -12.61% | -15.49% | -17.91% | 42,545 | [-18.1, -6.8] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 1,592 | 1,091 (1,091) | 344-747-0 | -31,290 (-312.90u) | -28.68% | -31.55% | -34.00% | 33,392 | [-37.4, -19.4] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,801 | 4,234 (4,234) | 2149-2085-0 | -11,218 (-112.18u) | -2.65% | -4.49% | -6.26% | 14,655 | [-5.5, +0.1] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,662 | 3,867 (3,867) | 1972-1895-0 | -10,054 (-100.54u) | -2.60% | -4.43% | -6.19% | 10,517 | [-4.9, +0.4] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,662 | 3,868 (3,868) | 1970-1898-0 | -10,580 (-105.80u) | -2.74% | -4.56% | -6.32% | 11,332 | [-5.1, +0.3] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,800 | 4,282 (4,282) | 2138-2144-0 | -19,271 (-192.71u) | -4.50% | -6.29% | -8.02% | 20,472 | [-7.4, -1.7] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,662 | 3,950 (3,950) | 2001-1949-0 | -12,749 (-127.49u) | -3.23% | -5.04% | -6.79% | 14,687 | [-6.7, +0.1] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,662 | 3,932 (3,932) | 1977-1955-0 | -15,500 (-155.00u) | -3.94% | -5.74% | -7.48% | 17,469 | [-7.4, -0.6] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | SPREAD | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 1,663 | 1,364 (1,364) | 682-674-8 | -5,914 (-59.14u) | -4.34% | -6.11% | -7.82% | 7,261 | [-8.9, +0.1] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,806 | 4,272 (4,272) | 2238-2034-0 | +35 (+0.35u) | +0.01% | -1.87% | -3.67% | 7,943 | [-3.4, +3.0] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,662 | 3,988 (3,988) | 2104-1884-0 | +2,915 (+29.15u) | +0.73% | -1.16% | -2.97% | 6,679 | [-2.6, +3.8] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,662 | 3,982 (3,982) | 2100-1882-0 | +2,698 (+26.98u) | +0.68% | -1.21% | -3.03% | 7,662 | [-2.7, +3.9] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 5,805 | 4,230 (4,230) | 2141-2089-0 | -14,029 (-140.29u) | -3.32% | -5.13% | -6.88% | 16,161 | [-6.5, -0.4] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 5,662 | 3,893 (3,893) | 1958-1935-0 | -15,450 (-154.50u) | -3.97% | -5.77% | -7.50% | 16,703 | [-6.3, -1.4] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 5,662 | 3,958 (3,958) | 1994-1964-0 | -15,031 (-150.31u) | -3.80% | -5.60% | -7.34% | 16,073 | [-6.4, -1.2] | N/A |
| **NCAAB** | `V6_ENHANCED_KENPOM` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 1,663 | 1,190 (1,190) | 601-585-4 | -4,354 (-43.54u) | -3.66% | -5.45% | -7.18% | 4,617 | [-8.2, +1.7] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 847 | 551 (551) | 185-366-0 | -6,451 (-64.51u) | -11.71% | -14.92% | -17.80% | 7,066 | [-24.1, +4.1] | +59.8 |
| **NCAAF** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 847 | 590 (590) | 219-371-0 | -13,147 (-131.47u) | -22.28% | -24.26% | -26.12% | 14,465 | [-33.0, -9.5] | +224.2 |
| **NCAAF** | `V6_FUNDAMENTAL` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 847 | 583 (583) | 215-368-0 | -12,486 (-124.86u) | -21.42% | -23.50% | -25.44% | 13,630 | [-32.2, -6.2] | +235.3 |
| **NCAAF** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 845 | 571 (571) | 194-377-0 | -7,979 (-79.80u) | -13.97% | -17.09% | -19.87% | 8,105 | [-24.4, +0.6] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 848 | 572 (572) | 195-377-0 | -9,542 (-95.42u) | -16.68% | -19.58% | -22.18% | 11,318 | [-28.6, -2.7] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 848 | 572 (572) | 199-373-0 | -9,510 (-95.10u) | -16.63% | -19.46% | -22.01% | 11,003 | [-27.9, -5.3] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 596 | 388 (388) | 125-263-0 | -8,939 (-89.39u) | -23.04% | -25.57% | -27.85% | 9,070 | [-34.8, -11.8] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 924 | 652 (652) | 331-320-1 | -1,645 (-16.45u) | -2.52% | -4.35% | -6.12% | 3,275 | [-10.9, +4.7] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 924 | 685 (685) | 354-325-6 | -248 (-2.48u) | -0.36% | -2.21% | -4.00% | 3,129 | [-7.7, +9.2] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | SPREAD | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 924 | 687 (687) | 358-323-6 | +316 (+3.16u) | +0.46% | -1.41% | -3.21% | 3,229 | [-7.8, +8.6] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2025 | 922 | 669 (669) | 342-325-2 | -1,039 (-10.39u) | -1.55% | -3.40% | -5.19% | 2,371 | [-7.3, +4.0] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026 | 924 | 680 (680) | 325-343-12 | -4,565 (-45.66u) | -6.71% | -8.43% | -10.09% | 5,205 | [-14.1, -0.7] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | SPREAD | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ABSTAIN` (EV>=3%) | 2026-Fix | 924 | 676 (676) | 326-339-11 | -4,059 (-40.59u) | -6.00% | -7.74% | -9.41% | 4,853 | [-12.9, +0.6] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | SPREAD | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 652 | 464 (464) | 237-222-5 | -823 (-8.23u) | -1.77% | -3.59% | -5.33% | 2,162 | [-8.1, +5.0] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2025 | 931 | 595 (595) | 322-273-0 | +1,977 (+19.77u) | +3.32% | +1.39% | -0.48% | 1,886 | [-6.7, +12.3] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2026 | 924 | 563 (563) | 328-235-0 | +6,342 (+63.42u) | +11.26% | +9.18% | +7.17% | 951 | [+3.7, +20.2] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | TOTAL | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2026-Fix | 924 | 564 (564) | 328-236-0 | +6,237 (+62.37u) | +11.06% | +8.98% | +6.97% | 860 | [+4.4, +19.4] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ACTIVE_RULE` (EV>=3%) | 2025 | 930 | 647 (647) | 333-314-0 | -1,064 (-10.64u) | -1.65% | -3.49% | -5.27% | 2,704 | [-10.2, +6.8] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ACTIVE_RULE` (EV>=3%) | 2026 | 924 | 618 (618) | 324-294-0 | +185 (+1.84u) | +0.30% | -1.59% | -3.40% | 2,205 | [-6.7, +6.4] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | TOTAL | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ACTIVE_RULE` (EV>=3%) | 2026-Fix | 924 | 611 (611) | 318-293-0 | -268 (-2.68u) | -0.44% | -2.31% | -4.11% | 2,314 | [-7.0, +5.5] | N/A |
| **NCAAF** | `V6_FUNDAMENTAL` | TOTAL | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 652 | 452 (452) | 229-220-3 | -1,348 (-13.48u) | -2.98% | -4.78% | -6.51% | 2,326 | [-13.6, +7.8] | N/A |
| **NCAAF** | `V6_MARKET_INFORMED` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2025 | 847 | 248 (248) | 60-188-0 | -3,751 (-37.51u) | -15.13% | -18.87% | -22.20% | 4,065 | [-35.6, +16.6] | +10.5 |
| **NCAAF** | `V6_MARKET_INFORMED` | ML | `OPEN` (`DATE_ONLY_OPEN_SIM`) | `ACTIVE_RULE` (EV>=5%) | 2026 | 847 | 147 (147) | 34-113-0 | -2,569 (-25.69u) | -17.47% | -20.57% | -23.43% | 3,380 | [-43.4, +15.4] | +101.2 |
| **NCAAF** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ACTIVE_RULE` (EV>=3%) | 2025 | 845 | 446 (446) | 168-278-0 | -2,844 (-28.44u) | -6.38% | -9.65% | -12.57% | 3,620 | [-23.1, +10.6] | N/A |
| **NCAAF** | `V6_MARKET_INFORMED` | ML | `CLOSE` (`DATE_ONLY_CLOSE_SIM`) | `ACTIVE_RULE` (EV>=3%) | 2026 | 848 | 431 (431) | 151-280-0 | -6,635 (-66.35u) | -15.39% | -18.11% | -20.58% | 7,643 | [-29.7, -2.6] | N/A |
| **NCAAF** | `V6_MARKET_INFORMED` | ML | `DLAB` (`PROVIDER_UPDATED_TS_ONLY`) | `DESCRIPTIVE_NO_2024_DEV` (EV>=3%) | 2025 | 596 | 303 (303) | 108-195-0 | -3,776 (-37.76u) | -12.46% | -15.48% | -18.20% | 3,861 | [-32.5, +9.0] | N/A |
