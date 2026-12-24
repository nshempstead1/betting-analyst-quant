# REPLAY-2025-02 — Timing-Repaired 3-Agent × 5-Sport Comparison & Antigravity V4.2 Gate Results

> **Superseded.** Read the [DEC-026 correction](REPLAY_2025_CORRECTION.md) before using these tables. The pricing and feature timestamps do not support the reported verification. The original historical results follow for audit purposes.

**Generated (UTC):** `2026-12-24T01:42:06Z`  
**Evidence Classification:** `HISTORICAL_DEVELOPMENT_EVIDENCE` (CY 2025 `2025-01-01..2025-12-31`, `10,343` official eligible games; strictly separate from live prospective DEC-011 grading)  
**Stake Conventions:** Reported consistently in BOTH flat **`1.00u`** AND flat **`$100.00`** per qualifying play (`3%` EV primary; `1%/3%/5%/10%` in CSV)  
**Peer Rebuilt-Model Status (Zero Substitution Policy):**  
- **Antigravity:** Newly rebuilt **`V4.2` (`ag_v4_2_*_v4.2`)** evaluated side-by-side against frozen `V4.1` and `V4.0` baselines under pre-registered gate ([`V42_PREREGISTERED_GATE.md`](../experiments/V42_PREREGISTERED_GATE.md)).  
- **Claude Code:** Existing frozen `v3.1` & `v3.0` models re-evaluated under the repaired timing contract; **`v3.2` BLOCKED (`BLK-PEER-CLAUDE-V32`)** — Claude remote UI session idle since `2026-12-22T23:56Z` (awaiting Claude owner acknowledgment, NHL `players_prospective.py:55` fix, `EXP-011b` overlap removal, and `v3.2` refits).  
- **Codex / OpenAI:** Existing strictly pre-2025 `U01` & `V3.1` baselines re-evaluated under the repaired timing contract (live `U02` 2026 weights strictly excluded as `LATER_TRAINED_WEIGHTS_REJECTED`); **`U02/U03` 2025 chronological refit BLOCKED (`BLK-PEER-CODEX-U03`)** — Codex app-server session idle since `2026-12-22T23:30Z`.

---

## 1. Pre-Registered Gate Evaluation: Antigravity V4.2 vs Frozen V4.1 (All Losses Preserved)

Evaluated strictly against the pre-registered rules in [`control/experiments/V42_PREREGISTERED_GATE.md`](../experiments/V42_PREREGISTERED_GATE.md) on identical CY 2025 games.

| Sport | V4.2 Candidate | Matched `N` | LL (`V4.1 → V4.2`) | ΔLL | Brier (`V4.1 → V4.2`) | ECE (`V4.1 → V4.2`) | Cal Slope (`V4.1 → V4.2`) | Margin MAE | Total MAE | Close `3%` ROI | Open ML `3%` ROI (Desc) | Longshot `dec>5` Bias | Pre-Registered Verdict |
|---|---|---:|---|---:|---|---|---|---|---|---|---|---|---|
| NFL | `ag_v4_2_fundamental_v4.2` | 284 | `0.62643 → 0.63128` | **+0.00486** | `0.21900 → 0.22093` | `0.0491 → 0.0310` | `1.018 → 1.076` | `10.245 → 10.294` | `10.478 → 10.514` | `-4.16% → -5.95%` | `+0.00% → +0.00%` | `— → —` | **`FAILED`** |
| NFL | `ag_v4_2_enhanced_v4.2` | 284 | `0.62281 → 0.62784` | **+0.00503** | `0.21744 → 0.21937` | `0.0421 → 0.0299` | `1.018 → 1.080` | `10.195 → 10.259` | `10.537 → 10.499` | `-2.30% → -3.36%` | `+0.00% → +0.00%` | `— → —` | **`FAILED`** |
| NFL | `ag_v4_2_fundamental_v4.2d` | 284 | `0.62643 → 0.63277` | **+0.00635** | `0.21900 → 0.22165` | `0.0491 → 0.0253` | `1.018 → 1.031` | `10.245 → 10.304` | `10.478 → 10.523` | `-4.16% → -7.08%` | `+0.00% → +0.00%` | `— → —` | **`FAILED`** |
| NFL | `ag_v4_2_enhanced_v4.2d` | 284 | `0.62281 → 0.63012` | **+0.00731** | `0.21744 → 0.22046` | `0.0421 → 0.0280` | `1.018 → 1.040` | `10.195 → 10.285` | `10.537 → 10.548` | `-2.30% → -4.54%` | `+0.00% → +0.00%` | `— → —` | **`FAILED`** |
| NBA | `ag_v4_2_fundamental_v4.2` | 1,336 | `0.60527 → 0.60524` | **-0.00003** | `0.20941 → 0.20932` | `0.0157 → 0.0158` | `0.972 → 1.001` | `11.119 → 11.126` | `15.004 → 14.998` | `-6.24% → -5.52%` | `+6.88% → +5.64%` | `+0.039 → +0.048` | **`VALIDATED_IMPROVEMENT`** |
| NBA | `ag_v4_2_market_residual_v4.2` | 1,243 | `0.59612 → 0.59588` | **-0.00024** | `0.20539 → 0.20519` | `0.0265 → 0.0341` | `0.989 → 1.017` | `11.013 → 11.021` | `14.808 → 14.812` | `-5.85% → -6.99%` | `+16.75% → +18.68%` | `-0.013 → +0.019` | **`INCONCLUSIVE`** |
| NHL | `ag_v4_2_fundamental_v4.2` | 1,266 | `0.67988 → 0.67730` | **-0.00258** | `0.24335 → 0.24214` | `0.0328 → 0.0260` | `0.652 → 0.686` | `2.138 → 2.136` | `1.895 → 1.895` | `-1.74% → -1.81%` | `+1.60% → +0.64%` | `— → —` | **`INCONCLUSIVE`** |
| NCAAB | `ag_v4_2_fundamental_v4.2` | 6,359 | `0.48953 → 0.49311` | **+0.00358** | `0.16377 → 0.16467` | `0.0108 → 0.0183` | `1.060 → 1.065` | `9.978 → 10.103` | `13.711 → 14.098` | `-8.11% → -7.96%` | `-16.43% → -16.22%` | `+0.097 → +0.098` | **`FAILED`** |
| NCAAB | `ag_v4_2_enhanced_v4.2` | 6,359 | `0.48979 → 0.49319` | **+0.00341** | `0.16381 → 0.16470` | `0.0086 → 0.0189` | `1.060 → 1.062` | `9.978 → 10.098` | `13.710 → 14.111` | `-8.20% → -8.16%` | `-16.78% → -16.52%` | `+0.097 → +0.098` | **`FAILED`** |
| NCAAB | `ag_v4_2_market_residual_v4.2` | 4,738 | `0.51119 → 0.51073` | **-0.00046** | `0.17143 → 0.17115` | `0.0200 → 0.0264` | `1.186 → 1.233` | `9.379 → 9.416` | `13.478 → 14.003` | `-6.48% → -7.95%` | `-23.49% → -31.65%` | `+0.048 → +0.040` | **`INCONCLUSIVE`** |
| NCAAF | `ag_v4_2_fundamental_v4.2` | 934 | `0.48807 → 0.48826` | **+0.00019** | `0.16323 → 0.16361` | `0.0210 → 0.0387` | `1.122 → 1.131` | `12.295 → 12.319` | `12.623 → 12.618` | `-4.61% → -6.02%` | `-13.49% → -13.68%` | `+0.104 → +0.092` | **`FAILED`** |
| NCAAF | `ag_v4_2_market_residual_v4.2` | 849 | `0.51547 → 0.51401` | **-0.00145** | `0.17278 → 0.17242` | `0.0245 → 0.0326` | `1.140 → 1.109` | `12.233 → 12.263` | `12.756 → 12.744` | `-4.41% → -5.70%` | `-14.93% → -69.29%` | `+0.064 → +0.070` | **`INCONCLUSIVE`** |
| NCAAF | `ag_v4_2_fundamental_v4.2d` | 934 | `0.48807 → 0.48816` | **+0.00009** | `0.16323 → 0.16348` | `0.0210 → 0.0390` | `1.122 → 1.139` | `12.295 → 12.315` | `12.623 → 12.614` | `-4.61% → -5.37%` | `-13.49% → -16.31%` | `+0.104 → +0.100` | **`FAILED`** |
| NCAAF | `ag_v4_2_market_residual_v4.2d` | 849 | `0.51547 → 0.51423` | **-0.00124** | `0.17278 → 0.17256` | `0.0245 → 0.0293` | `1.140 → 1.103` | `12.233 → 12.257` | `12.756 → 12.743` | `-4.41% → -4.43%` | `-14.93% → +7.50%` | `+0.064 → +0.103` | **`INCONCLUSIVE`** |

---

## 2. Strict 3-Agent Matched Identical-Game Comparison (`3%` EV, `1u` & Flat `$100`)

**Timing-Verified Profitability Horizons (`VERIFIED_PREGAME_CLOSE_SIM`, `CONSENSUS_DLAB_PREGAME`, `CONSENSUS_DLAB_T24H`) are explicitly separated from `UNVERIFIED_OPEN_TIMING` descriptive simulations.**

| Sport | `N` | Agent | Model Version | Build Class | Acc% | LL | Brier | ECE | Verified Close `3%` (`Plays / u / $ / ROI`) | Verified DLab Pregame `3%` | Verified DLab `T-24h` `3%` | Descriptive Open `3%` (`UNVERIFIED_OPEN_TIMING`) |
|---|---:|---|---|---|---:|---:|---:|---:|---|---|---|---|
| NFL | 255 | antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_V41_BASELINE` | 63.53% | **0.61598** | 0.21442 | 0.0470 | 503 / -7.44u / -$743.70 (-1.48%) [UNVERIFIED_FEATURE_TIMING] | 491 / -15.26u / -$1,526.25 (-3.11%) [UNVERIFIED_FEATURE_TIMING] | 345 / +2.28u / +$227.71 (+0.66%) [UNVERIFIED_FEATURE_TIMING] | UNAVAILABLE |
| NFL | 255 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_V41_BASELINE` | 62.75% | **0.61889** | 0.21569 | 0.0667 | 512 / -19.99u / -$1,998.87 (-3.90%) [VERIFIED] | 496 / -17.15u / -$1,714.77 (-3.46%) [VERIFIED] | 335 / -4.71u / -$471.32 (-1.41%) [VERIFIED] | UNAVAILABLE |
| NFL | 255 | antigravity | `ag_v4_2_enhanced_v4.2` | `REBUILT_V42_NEW_DATA` | 64.31% | **0.61913** | 0.21563 | 0.0506 | 530 / -19.79u / -$1,978.97 (-3.73%) [UNVERIFIED_FEATURE_TIMING] | 518 / -28.29u / -$2,829.18 (-5.46%) [UNVERIFIED_FEATURE_TIMING] | 342 / -3.80u / -$379.58 (-1.11%) [UNVERIFIED_FEATURE_TIMING] | UNAVAILABLE |
| NFL | 255 | antigravity | `ag_v4_2_fundamental_v4.2` | `REBUILT_V42_NEW_DATA` | 62.35% | **0.62105** | 0.21651 | 0.0656 | 515 / -26.77u / -$2,677.02 (-5.20%) [VERIFIED] | 510 / -27.27u / -$2,727.45 (-5.35%) [VERIFIED] | 335 / +0.86u / +$85.75 (+0.26%) [VERIFIED] | UNAVAILABLE |
| NFL | 255 | antigravity | `ag_v4_2_enhanced_v4.2d` | `REBUILT_V42_NEW_DATA` | 63.92% | **0.62172** | 0.21688 | 0.0569 | 524 / -23.69u / -$2,368.88 (-4.52%) [UNVERIFIED_FEATURE_TIMING] | 519 / -31.70u / -$3,169.99 (-6.11%) [UNVERIFIED_FEATURE_TIMING] | 348 / -4.55u / -$455.48 (-1.31%) [UNVERIFIED_FEATURE_TIMING] | UNAVAILABLE |
| NFL | 255 | antigravity | `ag_v4_2_fundamental_v4.2d` | `REBUILT_V42_NEW_DATA` | 63.14% | **0.62283** | 0.21738 | 0.0472 | 513 / -33.24u / -$3,323.53 (-6.48%) [VERIFIED] | 507 / -24.62u / -$2,461.82 (-4.86%) [VERIFIED] | 346 / -13.17u / -$1,316.61 (-3.81%) [VERIFIED] | UNAVAILABLE |
| NFL | 255 | claude | `nfl_fundamental_v3.1` | `CLAUDE_V31_REBUILT` | 64.31% | **0.63357** | 0.22171 | 0.0281 | 507 / -24.02u / -$2,401.53 (-4.74%) [VERIFIED] | 501 / -28.05u / -$2,805.23 (-5.60%) [VERIFIED] | 335 / -14.31u / -$1,431.18 (-4.27%) [VERIFIED] | UNAVAILABLE |
| NFL | 255 | codex | `codex_nfl_raw_only_U01` | `CODEX_U01_REBUILT` | 62.35% | **0.63934** | 0.22495 | 0.0720 | 537 / -25.48u / -$2,548.05 (-4.74%) [VERIFIED] | 526 / -33.71u / -$3,371.25 (-6.41%) [VERIFIED] | 349 / -15.57u / -$1,557.47 (-4.46%) [VERIFIED] | UNAVAILABLE |
| NFL | 255 | codex | `codex_full_3.1.0` | `CODEX_V31_BASELINE` | 63.92% | **0.65193** | 0.22968 | 0.0579 | 520 / -67.73u / -$6,772.51 (-13.02%) [VERIFIED] | 509 / -62.90u / -$6,289.57 (-12.36%) [VERIFIED] | 339 / -27.90u / -$2,789.63 (-8.23%) [VERIFIED] | UNAVAILABLE |
| NBA | 1,243 | antigravity | `ag_v4_2_market_residual_v4.2` | `REBUILT_V42_NEW_DATA` | 68.70% | **0.59588** | 0.20519 | 0.0341 | 2,332 / -162.93u / -$16,292.59 (-6.99%) [VERIFIED] | 662 / -26.90u / -$2,690.05 (-4.06%) [VERIFIED] | 15 / -4.92u / -$492.05 (-32.80%) [UNVERIFIED_FEATURE_TIMING] | 1,930 / +44.34u / +$4,434.06 (+2.30%) [UNVERIFIED_OPEN_TIMING] |
| NBA | 1,243 | antigravity | `ag_v4_1_market_residual_v4.1` | `REBUILT_V41_BASELINE` | 68.14% | **0.59612** | 0.20539 | 0.0265 | 2,334 / -136.62u / -$13,661.62 (-5.85%) [VERIFIED] | 651 / -39.11u / -$3,911.21 (-6.01%) [VERIFIED] | 16 / -3.12u / -$312.05 (-19.50%) [UNVERIFIED_FEATURE_TIMING] | 1,963 / +48.10u / +$4,810.33 (+2.45%) [UNVERIFIED_OPEN_TIMING] |
| NBA | 1,243 | antigravity | `ag_v4_2_fundamental_v4.2` | `REBUILT_V42_NEW_DATA` | 67.18% | **0.60117** | 0.20750 | 0.0179 | 2,546 / -140.42u / -$14,042.36 (-5.52%) [VERIFIED] | 726 / -24.37u / -$2,436.59 (-3.36%) [VERIFIED] | 16 / -3.12u / -$312.05 (-19.50%) [VERIFIED] | 2,413 / +28.55u / +$2,855.28 (+1.18%) [UNVERIFIED_OPEN_TIMING] |
| NBA | 1,243 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_V41_BASELINE` | 67.34% | **0.60135** | 0.20766 | 0.0178 | 2,539 / -158.44u / -$15,844.48 (-6.24%) [VERIFIED] | 714 / -25.72u / -$2,571.98 (-3.60%) [VERIFIED] | 16 / -3.12u / -$312.05 (-19.50%) [VERIFIED] | 2,419 / +43.70u / +$4,369.53 (+1.81%) [UNVERIFIED_OPEN_TIMING] |
| NBA | 1,243 | claude | `nba_players_v3.1` | `CLAUDE_V31_REBUILT` | 67.02% | **0.60828** | 0.21038 | 0.0237 | 2,636 / -152.36u / -$15,236.16 (-5.78%) [VERIFIED] | 794 / -2.73u / -$273.36 (-0.34%) [VERIFIED] | 14 / -7.71u / -$770.63 (-55.05%) [VERIFIED] | 2,518 / -78.29u / -$7,829.11 (-3.11%) [UNVERIFIED_OPEN_TIMING] |
| NBA | 1,243 | codex | `codex_full_3.1.0` | `CODEX_V31_BASELINE` | 65.97% | **0.61374** | 0.21312 | 0.0271 | 2,520 / -173.07u / -$17,306.59 (-6.87%) [VERIFIED] | 718 / -9.68u / -$968.23 (-1.35%) [VERIFIED] | 11 / -4.71u / -$470.63 (-42.78%) [VERIFIED] | 2,418 / -17.16u / -$1,715.73 (-0.71%) [UNVERIFIED_OPEN_TIMING] |
| NHL | 1,201 | claude | `nhl_fundamental_v3.0` | `CLAUDE_V30_BASELINE` | 55.62% | **0.67357** | 0.24059 | 0.0443 | 1,835 / -42.80u / -$4,280.21 (-2.33%) [VERIFIED] | 820 / -30.35u / -$3,034.97 (-3.70%) [VERIFIED] | UNAVAILABLE | 1,982 / +51.63u / +$5,162.68 (+2.60%) [UNVERIFIED_OPEN_TIMING] |
| NHL | 1,201 | codex | `codex_full_3.1.0` | `CODEX_V31_BASELINE` | 56.70% | **0.67465** | 0.24103 | 0.0247 | 1,987 / -90.23u / -$9,022.90 (-4.54%) [VERIFIED] | 800 / -28.62u / -$2,862.23 (-3.58%) [VERIFIED] | UNAVAILABLE | 1,940 / -46.42u / -$4,641.52 (-2.39%) [UNVERIFIED_OPEN_TIMING] |
| NHL | 1,201 | claude | `nhl_players_v3.1` | `CLAUDE_V31_REBUILT` | 56.12% | **0.67617** | 0.24166 | 0.0302 | 2,295 / -61.03u / -$6,102.55 (-2.66%) [VERIFIED] | 1,044 / +18.47u / +$1,846.74 (+1.77%) [VERIFIED] | UNAVAILABLE | 2,109 / -8.28u / -$827.69 (-0.39%) [UNVERIFIED_OPEN_TIMING] |
| NHL | 1,201 | antigravity | `ag_v4_2_fundamental_v4.2` | `REBUILT_V42_NEW_DATA` | 57.70% | **0.67727** | 0.24211 | 0.0244 | 2,167 / -56.95u / -$5,695.21 (-2.63%) [VERIFIED] | 958 / -33.28u / -$3,328.21 (-3.47%) [VERIFIED] | UNAVAILABLE | 2,201 / +30.06u / +$3,005.74 (+1.37%) [UNVERIFIED_OPEN_TIMING] |
| NHL | 1,201 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_V41_BASELINE` | 58.20% | **0.67984** | 0.24333 | 0.0347 | 2,306 / -65.76u / -$6,576.45 (-2.85%) [VERIFIED] | 998 / -49.18u / -$4,917.51 (-4.93%) [VERIFIED] | UNAVAILABLE | 2,308 / +33.64u / +$3,364.48 (+1.46%) [UNVERIFIED_OPEN_TIMING] |
| NCAAB | 1,925 | claude | `ncaab_fundamental_v3.1` | `CLAUDE_V31_REBUILT` | 76.26% | **0.46020** | 0.15338 | 0.0274 | 3,684 / -246.02u / -$24,602.38 (-6.68%) [VERIFIED] | 2,928 / -226.96u / -$22,696.29 (-7.75%) [VERIFIED] | UNAVAILABLE | 3,464 / -238.69u / -$23,868.64 (-6.89%) [UNVERIFIED_OPEN_TIMING] |
| NCAAB | 1,925 | codex | `codex_full_3.1.0` | `CODEX_V31_BASELINE` | 76.26% | **0.47247** | 0.15824 | 0.0378 | 3,852 / -198.88u / -$19,887.73 (-5.16%) [VERIFIED] | 3,118 / -83.63u / -$8,362.94 (-2.68%) [VERIFIED] | UNAVAILABLE | 3,919 / -38.66u / -$3,865.79 (-0.99%) [UNVERIFIED_OPEN_TIMING] |
| NCAAB | 1,803 | antigravity | `ag_v4_2_market_residual_v4.2` | `REBUILT_V42_NEW_DATA` | 76.21% | **0.47673** | 0.15799 | 0.0335 | 3,719 / -284.07u / -$28,406.78 (-7.64%) [VERIFIED] | 2,925 / -274.51u / -$27,450.74 (-9.38%) [VERIFIED] | UNAVAILABLE | 3,485 / -189.34u / -$18,934.19 (-5.43%) [UNVERIFIED_OPEN_TIMING] |
| NCAAB | 1,925 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_V41_BASELINE` | 75.53% | **0.48679** | 0.16176 | 0.0320 | 4,219 / -319.65u / -$31,965.45 (-7.58%) [VERIFIED] | 3,477 / -402.60u / -$40,260.37 (-11.58%) [VERIFIED] | UNAVAILABLE | 4,250 / -209.53u / -$20,953.46 (-4.93%) [UNVERIFIED_OPEN_TIMING] |
| NCAAB | 1,925 | antigravity | `ag_v4_1_enhanced_v4.1` | `REBUILT_V41_BASELINE` | 75.58% | **0.48687** | 0.16174 | 0.0287 | 4,236 / -317.57u / -$31,756.56 (-7.50%) [VERIFIED] | 3,500 / -401.43u / -$40,143.26 (-11.47%) [VERIFIED] | UNAVAILABLE | 4,260 / -198.41u / -$19,841.41 (-4.66%) [UNVERIFIED_OPEN_TIMING] |
| NCAAB | 1,925 | antigravity | `ag_v4_2_fundamental_v4.2` | `REBUILT_V42_NEW_DATA` | 75.17% | **0.49168** | 0.16377 | 0.0463 | 4,332 / -354.27u / -$35,426.68 (-8.18%) [VERIFIED] | 3,572 / -392.38u / -$39,238.46 (-10.99%) [VERIFIED] | UNAVAILABLE | 4,381 / -303.69u / -$30,369.39 (-6.93%) [UNVERIFIED_OPEN_TIMING] |
| NCAAB | 1,925 | antigravity | `ag_v4_2_enhanced_v4.2` | `REBUILT_V42_NEW_DATA` | 75.17% | **0.49200** | 0.16387 | 0.0463 | 4,342 / -369.20u / -$36,920.40 (-8.50%) [VERIFIED] | 3,579 / -382.85u / -$38,284.98 (-10.70%) [VERIFIED] | UNAVAILABLE | 4,393 / -276.59u / -$27,659.48 (-6.30%) [UNVERIFIED_OPEN_TIMING] |
| NCAAF | 923 | claude | `ncaaf_fundamental_v3.1` | `CLAUDE_V31_REBUILT` | 75.19% | **0.47934** | 0.15957 | 0.0466 | 1,836 / -71.57u / -$7,157.43 (-3.90%) [VERIFIED] | 1,368 / -102.65u / -$10,264.66 (-7.50%) [VERIFIED] | UNAVAILABLE | 1,841 / -52.71u / -$5,271.47 (-2.86%) [UNVERIFIED_OPEN_TIMING] |
| NCAAF | 923 | antigravity | `ag_v4_2_fundamental_v4.2d` | `REBUILT_V42_NEW_DATA` | 75.41% | **0.48673** | 0.16286 | 0.0399 | 1,813 / -83.27u / -$8,326.64 (-4.59%) [VERIFIED] | 1,346 / -120.84u / -$12,083.89 (-8.98%) [VERIFIED] | UNAVAILABLE | 1,801 / -58.78u / -$5,877.79 (-3.26%) [UNVERIFIED_OPEN_TIMING] |
| NCAAF | 923 | antigravity | `ag_v4_2_fundamental_v4.2` | `REBUILT_V42_NEW_DATA` | 75.30% | **0.48682** | 0.16299 | 0.0399 | 1,805 / -94.74u / -$9,474.25 (-5.25%) [VERIFIED] | 1,340 / -116.82u / -$11,681.91 (-8.72%) [VERIFIED] | UNAVAILABLE | 1,790 / -44.49u / -$4,449.37 (-2.49%) [UNVERIFIED_OPEN_TIMING] |
| NCAAF | 923 | antigravity | `ag_v4_1_fundamental_v4.1` | `REBUILT_V41_BASELINE` | 75.73% | **0.48699** | 0.16276 | 0.0246 | 1,814 / -72.42u / -$7,241.78 (-3.99%) [VERIFIED] | 1,347 / -129.50u / -$12,949.74 (-9.61%) [VERIFIED] | UNAVAILABLE | 1,813 / -52.21u / -$5,220.87 (-2.88%) [UNVERIFIED_OPEN_TIMING] |
| NCAAF | 923 | codex | `codex_full_3.1.0` | `CODEX_V31_BASELINE` | 73.46% | **0.49880** | 0.16827 | 0.0242 | 1,935 / -45.52u / -$4,552.46 (-2.35%) [VERIFIED] | 1,441 / -95.60u / -$9,559.91 (-6.63%) [VERIFIED] | UNAVAILABLE | 1,915 / -35.31u / -$3,530.90 (-1.84%) [UNVERIFIED_OPEN_TIMING] |
| NCAAF | 923 | codex | `codex_ncaaf_enhanced_U01` | `CODEX_U01_REBUILT` | 74.97% | **0.50442** | 0.16819 | 0.0444 | 1,964 / -39.53u / -$3,953.32 (-2.01%) [VERIFIED] | 1,438 / -112.48u / -$11,248.30 (-7.82%) [VERIFIED] | UNAVAILABLE | 1,938 / -39.00u / -$3,900.12 (-2.01%) [UNVERIFIED_OPEN_TIMING] |
| NCAAF | 838 | antigravity | `ag_v4_2_market_residual_v4.2` | `REBUILT_V42_NEW_DATA` | 74.46% | **0.51283** | 0.17192 | 0.0305 | 1,456 / -71.86u / -$7,185.83 (-4.94%) [VERIFIED] | 984 / -26.28u / -$2,627.70 (-2.67%) [VERIFIED] | UNAVAILABLE | 1,147 / +17.84u / +$1,784.27 (+1.56%) [UNVERIFIED_OPEN_TIMING] |
| NCAAF | 838 | antigravity | `ag_v4_2_market_residual_v4.2d` | `REBUILT_V42_NEW_DATA` | 74.82% | **0.51304** | 0.17206 | 0.0287 | 1,455 / -52.98u / -$5,297.65 (-3.64%) [VERIFIED] | 986 / -27.61u / -$2,761.16 (-2.80%) [VERIFIED] | UNAVAILABLE | 1,145 / +25.61u / +$2,560.95 (+2.24%) [UNVERIFIED_OPEN_TIMING] |

---

## 3. Timing-Verified Multi-Horizon Consensus Results (`VERIFIED_DECISION_TIME` ONLY, `3%` EV)

Includes ONLY rows passing `validated_for_profitability == True` (`STALE_QUOTE_EXCLUDED` and `UNVERIFIED_FEATURE_TIMING` strictly excluded). Shows total selections vs unique game-market exposures, `1u` & `$100` P&L, ROI, `+1%` slippage ROI, game-clustered 95% CI, and Max DD.

| Sport | Verified Horizon | Agent | Model Version | Plays | Unique Exp. | W-L-P | Net (`u`) | Net (`$100`) | ROI % | +1% Slip ROI | 95% Clustered CI | Max DD (`$`) |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---:|
| NBA | `CONSENSUS_DLAB_PREGAME` | claude | `nba_players_v3.1` | 794 | 794 | 358-431-5 | -2.73u | -$273.36 | -0.34% | -1.34% | [-9.8%, +9.2%] | -$6,997.81 |
| NBA | `CONSENSUS_DLAB_PREGAME` | codex | `codex_full_3.1.0` | 718 | 718 | 336-379-3 | -9.68u | -$968.23 | -1.35% | -2.35% | [-10.8%, +8.5%] | -$4,275.06 |
| NBA | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_2_fundamental_v4.2` | 726 | 726 | 321-401-4 | -24.37u | -$2,436.59 | -3.36% | -4.36% | [-14.8%, +7.1%] | -$6,285.98 |
| NBA | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_1_fundamental_v4.1` | 714 | 714 | 326-384-4 | -25.72u | -$2,571.98 | -3.60% | -4.60% | [-13.9%, +7.7%] | -$5,596.21 |
| NBA | `CONSENSUS_DLAB_T24H` | antigravity | `ag_v4_1_fundamental_v4.1` | 16 | 16 | 6-10-0 | -3.12u | -$312.05 | -19.50% | -20.50% | [-78.5%, +56.3%] | -$636.45 |
| NBA | `CONSENSUS_DLAB_T24H` | antigravity | `ag_v4_2_fundamental_v4.2` | 16 | 16 | 6-10-0 | -3.12u | -$312.05 | -19.50% | -20.50% | [-78.5%, +56.3%] | -$636.45 |
| NBA | `CONSENSUS_DLAB_T24H` | codex | `codex_full_3.1.0` | 11 | 11 | 3-8-0 | -4.71u | -$470.63 | -42.78% | -43.78% | [-100.0%, +33.2%] | -$706.54 |
| NBA | `CONSENSUS_DLAB_T24H` | claude | `nba_players_v3.1` | 14 | 14 | 3-11-0 | -7.71u | -$770.63 | -55.05% | -56.05% | [-100.0%, +20.0%] | -$1,006.54 |
| NBA | `CONSENSUS_DLAB_T5M` | antigravity | `ag_v4_1_fundamental_v4.1` | 17 | 17 | 7-10-0 | -2.91u | -$291.22 | -17.13% | -18.13% | [-73.9%, +53.8%] | -$641.62 |
| NBA | `CONSENSUS_DLAB_T5M` | antigravity | `ag_v4_2_fundamental_v4.2` | 16 | 16 | 6-10-0 | -3.31u | -$331.39 | -20.71% | -21.71% | [-76.3%, +53.8%] | -$641.62 |
| NBA | `CONSENSUS_DLAB_T5M` | codex | `codex_full_3.1.0` | 13 | 13 | 5-8-0 | -3.13u | -$312.84 | -24.06% | -25.06% | [-86.4%, +59.6%] | -$621.43 |
| NBA | `CONSENSUS_DLAB_T5M` | claude | `nba_players_v3.1` | 14 | 14 | 4-10-0 | -6.02u | -$602.13 | -43.01% | -44.01% | [-89.2%, +34.0%] | -$910.71 |
| NBA | `CONSENSUS_DLAB_T60M` | antigravity | `ag_v4_1_fundamental_v4.1` | 17 | 17 | 7-10-0 | -2.87u | -$286.72 | -16.87% | -17.87% | [-73.5%, +54.3%] | -$634.12 |
| NBA | `CONSENSUS_DLAB_T60M` | antigravity | `ag_v4_2_fundamental_v4.2` | 16 | 16 | 6-10-0 | -3.26u | -$326.09 | -20.38% | -21.38% | [-76.3%, +54.3%] | -$634.12 |
| NBA | `CONSENSUS_DLAB_T60M` | codex | `codex_full_3.1.0` | 11 | 11 | 4-7-0 | -3.03u | -$302.68 | -27.52% | -28.52% | [+nan%, +nan%] | -$518.97 |
| NBA | `CONSENSUS_DLAB_T60M` | claude | `nba_players_v3.1` | 13 | 13 | 3-10-0 | -6.94u | -$694.43 | -53.42% | -54.42% | [-100.0%, +30.7%] | -$910.71 |
| NBA | `CONSENSUS_DLAB_T6H` | antigravity | `ag_v4_1_fundamental_v4.1` | 15 | 15 | 6-9-0 | -2.29u | -$228.86 | -15.26% | -16.26% | [-76.4%, +59.1%] | -$533.91 |
| NBA | `CONSENSUS_DLAB_T6H` | antigravity | `ag_v4_2_fundamental_v4.2` | 15 | 15 | 6-9-0 | -2.29u | -$228.86 | -15.26% | -16.26% | [-76.4%, +59.1%] | -$533.91 |
| NBA | `CONSENSUS_DLAB_T6H` | codex | `codex_full_3.1.0` | 12 | 12 | 5-7-0 | -2.17u | -$217.17 | -18.10% | -19.10% | [+nan%, +nan%] | -$522.22 |
| NBA | `CONSENSUS_DLAB_T6H` | claude | `nba_players_v3.1` | 13 | 13 | 3-10-0 | -6.99u | -$699.05 | -53.77% | -54.77% | [-100.0%, +29.6%] | -$911.50 |
| NCAAB | `CONSENSUS_DLAB_PREGAME` | codex | `codex_full_3.1.0` | 3,118 | 3,118 | 1574-1530-14 | -83.63u | -$8,362.94 | -2.68% | -3.68% | [-7.3%, +2.0%] | -$13,110.42 |
| NCAAB | `CONSENSUS_DLAB_PREGAME` | claude | `ncaab_fundamental_v3.1` | 3,455 | 3,455 | 1457-1986-12 | -342.81u | -$34,280.72 | -9.92% | -10.92% | [-14.5%, -5.3%] | -$34,370.81 |
| NCAAB | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_2_enhanced_v4.2` | 4,193 | 4,193 | 1845-2334-14 | -510.00u | -$51,000.28 | -12.16% | -13.16% | [-16.1%, -7.4%] | -$53,322.05 |
| NCAAB | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_1_enhanced_v4.1` | 4,082 | 4,082 | 1780-2290-12 | -505.91u | -$50,590.59 | -12.39% | -13.39% | [-16.5%, -8.6%] | -$52,916.03 |
| NCAAB | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_2_fundamental_v4.2` | 4,190 | 4,190 | 1837-2339-14 | -523.57u | -$52,357.16 | -12.50% | -13.50% | [-16.7%, -9.0%] | -$54,588.84 |
| NCAAB | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_1_fundamental_v4.1` | 4,053 | 4,053 | 1760-2281-12 | -537.57u | -$53,757.11 | -13.26% | -14.26% | [-17.7%, -9.8%] | -$54,149.55 |
| NCAAB | `CONSENSUS_DLAB_T24H` | antigravity | `ag_v4_1_enhanced_v4.1` | 169 | 169 | 78-91-0 | -15.22u | -$1,521.55 | -9.00% | -10.00% | [-29.7%, +15.5%] | -$3,288.91 |
| NCAAB | `CONSENSUS_DLAB_T24H` | antigravity | `ag_v4_1_fundamental_v4.1` | 173 | 173 | 78-95-0 | -19.22u | -$1,921.55 | -11.11% | -12.11% | [-30.4%, +9.3%] | -$3,388.91 |
| NCAAB | `CONSENSUS_DLAB_T24H` | antigravity | `ag_v4_2_enhanced_v4.2` | 161 | 161 | 70-91-0 | -20.86u | -$2,086.12 | -12.96% | -13.96% | [-34.8%, +11.6%] | -$3,375.22 |
| NCAAB | `CONSENSUS_DLAB_T24H` | antigravity | `ag_v4_2_fundamental_v4.2` | 162 | 162 | 69-93-0 | -23.76u | -$2,376.20 | -14.67% | -15.67% | [-34.8%, +9.9%] | -$3,549.32 |
| NCAAB | `CONSENSUS_DLAB_T24H` | claude | `ncaab_fundamental_v3.1` | 153 | 153 | 56-97-0 | -32.14u | -$3,214.32 | -21.01% | -22.01% | [-41.8%, +5.7%] | -$3,871.49 |
| NCAAB | `CONSENSUS_DLAB_T5M` | antigravity | `ag_v4_1_enhanced_v4.1` | 216 | 216 | 89-127-0 | -36.90u | -$3,689.83 | -17.08% | -18.08% | [-35.4%, +7.5%] | -$5,929.21 |
| NCAAB | `CONSENSUS_DLAB_T5M` | antigravity | `ag_v4_2_fundamental_v4.2` | 226 | 226 | 90-136-0 | -44.81u | -$4,480.69 | -19.83% | -20.83% | [-35.7%, +2.3%] | -$6,720.07 |
| NCAAB | `CONSENSUS_DLAB_T5M` | antigravity | `ag_v4_2_enhanced_v4.2` | 227 | 227 | 90-137-0 | -45.77u | -$4,577.25 | -20.16% | -21.16% | [-35.9%, -0.9%] | -$6,816.64 |
| NCAAB | `CONSENSUS_DLAB_T5M` | claude | `ncaab_fundamental_v3.1` | 201 | 201 | 74-127-0 | -55.22u | -$5,522.24 | -27.47% | -28.47% | [-42.1%, -13.0%] | -$5,538.54 |
| NCAAB | `CONSENSUS_DLAB_T5M` | antigravity | `ag_v4_1_fundamental_v4.1` | 216 | 216 | 86-130-0 | -61.07u | -$6,107.19 | -28.27% | -29.27% | [-37.4%, -16.9%] | -$6,413.58 |
| NCAAB | `CONSENSUS_DLAB_T60M` | antigravity | `ag_v4_1_enhanced_v4.1` | 261 | 261 | 106-154-1 | -33.10u | -$3,309.98 | -12.68% | -13.68% | [-30.2%, +10.7%] | -$6,732.01 |
| NCAAB | `CONSENSUS_DLAB_T60M` | antigravity | `ag_v4_2_fundamental_v4.2` | 264 | 264 | 101-162-1 | -51.96u | -$5,196.20 | -19.68% | -20.68% | [-35.6%, +1.3%] | -$7,533.83 |
| NCAAB | `CONSENSUS_DLAB_T60M` | antigravity | `ag_v4_2_enhanced_v4.2` | 265 | 265 | 101-163-1 | -52.95u | -$5,294.57 | -19.98% | -20.98% | [-36.8%, +0.7%] | -$7,632.21 |
| NCAAB | `CONSENSUS_DLAB_T60M` | antigravity | `ag_v4_1_fundamental_v4.1` | 261 | 261 | 103-157-1 | -56.41u | -$5,641.50 | -21.61% | -22.61% | [-36.3%, -7.6%] | -$6,941.24 |
| NCAAB | `CONSENSUS_DLAB_T60M` | claude | `ncaab_fundamental_v3.1` | 237 | 237 | 82-154-1 | -64.03u | -$6,402.93 | -27.02% | -28.02% | [-42.3%, -11.6%] | -$7,252.18 |
| NCAAB | `CONSENSUS_DLAB_T6H` | antigravity | `ag_v4_1_enhanced_v4.1` | 274 | 274 | 110-164-0 | -38.80u | -$3,879.53 | -14.16% | -15.16% | [-30.5%, +8.2%] | -$7,348.27 |
| NCAAB | `CONSENSUS_DLAB_T6H` | antigravity | `ag_v4_2_enhanced_v4.2` | 275 | 275 | 104-171-0 | -58.27u | -$5,827.07 | -21.19% | -22.19% | [-37.3%, -0.4%] | -$8,044.44 |
| NCAAB | `CONSENSUS_DLAB_T6H` | antigravity | `ag_v4_2_fundamental_v4.2` | 278 | 278 | 105-173-0 | -59.36u | -$5,936.16 | -21.35% | -22.35% | [-37.3%, -1.0%] | -$8,244.44 |
| NCAAB | `CONSENSUS_DLAB_T6H` | antigravity | `ag_v4_1_fundamental_v4.1` | 280 | 280 | 110-170-0 | -63.12u | -$6,312.16 | -22.54% | -23.54% | [-38.1%, -7.5%] | -$7,634.13 |
| NCAAB | `CONSENSUS_DLAB_T6H` | claude | `ncaab_fundamental_v3.1` | 251 | 251 | 86-165-0 | -70.74u | -$7,074.12 | -28.18% | -29.18% | [-44.5%, -11.7%] | -$7,775.02 |
| NCAAF | `CONSENSUS_DLAB_PREGAME` | codex | `codex_full_3.1.0` | 1,441 | 1,441 | 654-777-10 | -95.60u | -$9,559.91 | -6.63% | -7.63% | [-13.8%, +0.5%] | -$10,694.73 |
| NCAAF | `CONSENSUS_DLAB_PREGAME` | claude | `ncaaf_fundamental_v3.1` | 1,368 | 1,368 | 594-762-12 | -102.65u | -$10,264.66 | -7.50% | -8.50% | [-14.9%, +0.2%] | -$10,772.47 |
| NCAAF | `CONSENSUS_DLAB_PREGAME` | codex | `codex_ncaaf_enhanced_U01` | 1,438 | 1,438 | 632-797-9 | -112.48u | -$11,248.30 | -7.82% | -8.82% | [-14.6%, -0.5%] | -$12,265.51 |
| NCAAF | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_2_fundamental_v4.2` | 1,340 | 1,340 | 600-729-11 | -116.82u | -$11,681.91 | -8.72% | -9.72% | [-15.2%, -2.0%] | -$12,601.58 |
| NCAAF | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_1_fundamental_v4.1` | 1,347 | 1,347 | 599-740-8 | -129.50u | -$12,949.74 | -9.61% | -10.61% | [-15.9%, -1.9%] | -$13,812.98 |
| NFL | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_1_fundamental_v4.1` | 496 | 496 | 222-271-3 | -17.15u | -$1,714.77 | -3.46% | -4.46% | [-14.1%, +9.0%] | -$3,103.75 |
| NFL | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_2_fundamental_v4.2` | 510 | 510 | 223-284-3 | -27.27u | -$2,727.45 | -5.35% | -6.35% | [-14.2%, +6.4%] | -$3,908.67 |
| NFL | `CONSENSUS_DLAB_PREGAME` | claude | `nfl_fundamental_v3.1` | 502 | 502 | 213-284-5 | -28.05u | -$2,805.23 | -5.59% | -6.59% | [-17.2%, +5.4%] | -$4,684.46 |
| NFL | `CONSENSUS_DLAB_PREGAME` | codex | `codex_nfl_raw_only_U01` | 526 | 526 | 224-298-4 | -33.71u | -$3,371.25 | -6.41% | -7.41% | [-17.0%, +4.4%] | -$4,421.22 |
| NFL | `CONSENSUS_DLAB_PREGAME` | codex | `codex_full_3.1.0` | 509 | 509 | 210-295-4 | -62.90u | -$6,289.57 | -12.36% | -13.36% | [-23.7%, -1.5%] | -$6,734.98 |
| NFL | `CONSENSUS_DLAB_T24H` | antigravity | `ag_v4_2_fundamental_v4.2` | 335 | 335 | 152-179-4 | +0.86u | +$85.75 | +0.26% | -0.74% | [-13.5%, +13.2%] | -$1,644.39 |
| NFL | `CONSENSUS_DLAB_T24H` | antigravity | `ag_v4_1_fundamental_v4.1` | 335 | 335 | 150-181-4 | -4.71u | -$471.32 | -1.41% | -2.41% | [-15.7%, +11.8%] | -$2,089.94 |
| NFL | `CONSENSUS_DLAB_T24H` | claude | `nfl_fundamental_v3.1` | 336 | 336 | 143-188-5 | -14.31u | -$1,431.19 | -4.26% | -5.26% | [-16.9%, +9.6%] | -$2,749.36 |
| NFL | `CONSENSUS_DLAB_T24H` | codex | `codex_nfl_raw_only_U01` | 349 | 349 | 151-194-4 | -15.57u | -$1,557.47 | -4.46% | -5.46% | [-18.6%, +8.8%] | -$2,517.48 |
| NFL | `CONSENSUS_DLAB_T24H` | codex | `codex_full_3.1.0` | 339 | 339 | 143-192-4 | -27.90u | -$2,789.63 | -8.23% | -9.23% | [-22.3%, +5.2%] | -$3,186.82 |
| NFL | `CONSENSUS_DLAB_T5M` | antigravity | `ag_v4_1_fundamental_v4.1` | 335 | 335 | 144-188-3 | -13.55u | -$1,355.04 | -4.04% | -5.04% | [-17.6%, +10.8%] | -$2,391.78 |
| NFL | `CONSENSUS_DLAB_T5M` | codex | `codex_nfl_raw_only_U01` | 351 | 351 | 153-194-4 | -14.98u | -$1,497.54 | -4.27% | -5.27% | [-17.0%, +9.9%] | -$2,546.01 |
| NFL | `CONSENSUS_DLAB_T5M` | antigravity | `ag_v4_2_fundamental_v4.2` | 335 | 335 | 145-187-3 | -15.03u | -$1,503.34 | -4.49% | -5.49% | [-18.2%, +11.1%] | -$2,468.94 |
| NFL | `CONSENSUS_DLAB_T5M` | codex | `codex_full_3.1.0` | 345 | 345 | 151-190-4 | -18.00u | -$1,800.40 | -5.22% | -6.22% | [-18.8%, +7.9%] | -$2,291.09 |
| NFL | `CONSENSUS_DLAB_T5M` | claude | `nfl_fundamental_v3.1` | 339 | 339 | 143-192-4 | -18.88u | -$1,887.85 | -5.57% | -6.57% | [-19.3%, +8.0%] | -$3,672.29 |
| NFL | `CONSENSUS_DLAB_T60M` | antigravity | `ag_v4_2_fundamental_v4.2` | 343 | 343 | 150-191-2 | -12.15u | -$1,214.57 | -3.54% | -4.54% | [-16.5%, +11.2%] | -$2,188.49 |
| NFL | `CONSENSUS_DLAB_T60M` | antigravity | `ag_v4_1_fundamental_v4.1` | 342 | 342 | 148-192-2 | -12.66u | -$1,266.13 | -3.70% | -4.70% | [-16.2%, +10.6%] | -$2,357.07 |
| NFL | `CONSENSUS_DLAB_T60M` | claude | `nfl_fundamental_v3.1` | 345 | 345 | 147-195-3 | -16.75u | -$1,675.08 | -4.86% | -5.86% | [-17.0%, +9.0%] | -$2,779.82 |
| NFL | `CONSENSUS_DLAB_T60M` | codex | `codex_full_3.1.0` | 344 | 344 | 151-191-2 | -18.16u | -$1,816.10 | -5.28% | -6.28% | [-16.9%, +8.2%] | -$2,373.96 |
| NFL | `CONSENSUS_DLAB_T60M` | codex | `codex_nfl_raw_only_U01` | 354 | 354 | 152-200-2 | -20.41u | -$2,041.31 | -5.77% | -6.77% | [-19.6%, +9.4%] | -$3,132.02 |
| NFL | `CONSENSUS_DLAB_T6H` | antigravity | `ag_v4_2_fundamental_v4.2` | 339 | 339 | 151-185-3 | -5.23u | -$523.05 | -1.54% | -2.54% | [-14.4%, +12.8%] | -$1,646.76 |
| NFL | `CONSENSUS_DLAB_T6H` | antigravity | `ag_v4_1_fundamental_v4.1` | 338 | 338 | 149-186-3 | -9.26u | -$925.76 | -2.74% | -3.74% | [-17.5%, +9.7%] | -$2,103.04 |
| NFL | `CONSENSUS_DLAB_T6H` | codex | `codex_nfl_raw_only_U01` | 356 | 356 | 156-196-4 | -11.92u | -$1,191.53 | -3.35% | -4.35% | [-16.5%, +10.4%] | -$2,382.70 |
| NFL | `CONSENSUS_DLAB_T6H` | codex | `codex_full_3.1.0` | 346 | 346 | 152-190-4 | -14.64u | -$1,463.94 | -4.23% | -5.23% | [-17.1%, +9.5%] | -$2,221.01 |
| NFL | `CONSENSUS_DLAB_T6H` | claude | `nfl_fundamental_v3.1` | 334 | 334 | 140-189-5 | -16.65u | -$1,664.58 | -4.98% | -5.98% | [-17.7%, +7.9%] | -$2,744.95 |
| NHL | `CONSENSUS_DLAB_PREGAME` | claude | `nhl_fundamental_v3.0` | 884 | 884 | 457-416-11 | -20.77u | -$2,077.00 | -2.35% | -3.35% | [-8.7%, +4.6%] | -$4,812.21 |
| NHL | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_2_fundamental_v4.2` | 962 | 962 | 501-453-8 | -31.42u | -$3,141.93 | -3.27% | -4.27% | [-10.5%, +3.3%] | -$6,173.00 |
| NHL | `CONSENSUS_DLAB_PREGAME` | antigravity | `ag_v4_1_fundamental_v4.1` | 1,076 | 1,076 | 561-507-8 | -38.38u | -$3,838.45 | -3.57% | -4.57% | [-10.0%, +3.0%] | -$6,906.61 |
| NHL | `CONSENSUS_DLAB_PREGAME` | codex | `codex_full_3.1.0` | 864 | 864 | 438-422-4 | -32.21u | -$3,220.89 | -3.73% | -4.73% | [-11.3%, +2.4%] | -$6,998.13 |

---

## 4. Antigravity V4.2 vs V4.1 Market-Level Breakdown (`ML` / `SPREAD` / `TOTAL`, `3%` EV)

| Sport | Regime | Timing Class | Market | Model Version | Plays | W-L-P | Net (`u`) | Net (`$100`) | ROI % | Max DD (`$`) | Longshot `dec>5` Bias |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_1_fundamental_v4.1` | 850 | 319-531-0 | -44.54u | -$4,453.90 | -5.24% | -$7,385.34 | +0.107 (n=155) |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_1_market_residual_v4.1` | 645 | 231-414-0 | -22.71u | -$2,271.04 | -3.52% | -$4,922.84 | +0.062 (n=117) |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_2_fundamental_v4.2` | 852 | 311-541-0 | -38.78u | -$3,878.38 | -4.55% | -$8,068.62 | +0.106 (n=168) |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_2_market_residual_v4.2` | 638 | 210-428-0 | -61.29u | -$6,128.61 | -9.61% | -$7,582.54 | +0.073 (n=125) |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_1_fundamental_v4.1` | 824 | 413-411-0 | -34.18u | -$3,418.42 | -4.15% | -$5,002.72 | — |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_1_market_residual_v4.1` | 824 | 413-411-0 | -34.18u | -$3,418.42 | -4.15% | -$5,002.72 | — |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_2_fundamental_v4.2` | 847 | 427-420-0 | -30.49u | -$3,048.75 | -3.60% | -$4,808.18 | — |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_2_market_residual_v4.2` | 847 | 427-420-0 | -30.49u | -$3,048.75 | -3.60% | -$4,808.18 | — |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_1_fundamental_v4.1` | 865 | 411-454-0 | -79.72u | -$7,972.16 | -9.22% | -$8,308.79 | — |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_1_market_residual_v4.1` | 865 | 411-454-0 | -79.72u | -$7,972.16 | -9.22% | -$8,308.79 | — |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_2_fundamental_v4.2` | 847 | 406-441-0 | -71.15u | -$7,115.23 | -8.40% | -$7,286.33 | — |
| NBA | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_2_market_residual_v4.2` | 847 | 406-441-0 | -71.15u | -$7,115.23 | -8.40% | -$7,286.33 | — |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_1_fundamental_v4.1` | 818 | 343-475-0 | +56.24u | +$5,623.76 | +6.88% | -$3,318.14 | +0.039 (n=138) |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_1_market_residual_v4.1` | 362 | 148-214-0 | +60.65u | +$6,064.56 | +16.75% | -$2,337.11 | -0.013 (n=67) |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_2_fundamental_v4.2` | 813 | 328-485-0 | +45.85u | +$4,584.58 | +5.64% | -$4,223.84 | +0.048 (n=149) |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_2_market_residual_v4.2` | 330 | 125-205-0 | +61.63u | +$6,163.35 | +18.68% | -$1,382.61 | +0.019 (n=87) |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_1_fundamental_v4.1` | 782 | 404-378-0 | -8.57u | -$856.85 | -1.10% | -$3,791.45 | — |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_1_market_residual_v4.1` | 782 | 404-378-0 | -8.57u | -$856.85 | -1.10% | -$3,791.45 | — |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_2_fundamental_v4.2` | 799 | 409-390-0 | -16.05u | -$1,605.45 | -2.01% | -$3,579.54 | — |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_2_market_residual_v4.2` | 799 | 409-390-0 | -16.05u | -$1,605.45 | -2.01% | -$3,579.54 | — |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_1_fundamental_v4.1` | 819 | 427-392-0 | -3.97u | -$397.38 | -0.49% | -$3,286.79 | — |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_1_market_residual_v4.1` | 819 | 427-392-0 | -3.97u | -$397.38 | -0.49% | -$3,286.79 | — |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_2_fundamental_v4.2` | 801 | 419-382-0 | -1.24u | -$123.84 | -0.15% | -$2,662.60 | — |
| NBA | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_2_market_residual_v4.2` | 801 | 419-382-0 | -1.24u | -$123.84 | -0.15% | -$2,662.60 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_1_enhanced_v4.1` | 3,630 | 1351-2279-0 | -595.67u | -$59,567.00 | -16.41% | -$59,736.44 | +0.095 (n=886) |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_1_fundamental_v4.1` | 3,630 | 1352-2278-0 | -584.36u | -$58,435.74 | -16.10% | -$58,605.19 | +0.093 (n=883) |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_1_market_residual_v4.1` | 1,997 | 670-1327-0 | -265.92u | -$26,592.42 | -13.32% | -$28,752.77 | +0.044 (n=580) |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_2_enhanced_v4.2` | 3,719 | 1472-2247-0 | -625.68u | -$62,568.37 | -16.82% | -$62,737.82 | +0.094 (n=876) |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_2_fundamental_v4.2` | 3,740 | 1477-2263-0 | -608.46u | -$60,846.03 | -16.27% | -$61,015.48 | +0.092 (n=883) |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_2_market_residual_v4.2` | 2,422 | 650-1772-0 | -470.53u | -$47,052.65 | -19.43% | -$47,576.65 | +0.050 (n=811) |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_1_enhanced_v4.1` | 4,017 | 2006-2011-0 | -180.55u | -$18,054.95 | -4.49% | -$19,065.58 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_1_fundamental_v4.1` | 3,962 | 1970-1992-0 | -193.73u | -$19,372.89 | -4.89% | -$20,230.11 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_1_market_residual_v4.1` | 3,208 | 1605-1603-0 | -138.61u | -$13,860.97 | -4.32% | -$14,551.22 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_2_enhanced_v4.2` | 4,124 | 2072-2052-0 | -161.46u | -$16,145.53 | -3.92% | -$17,030.90 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_2_fundamental_v4.2` | 4,124 | 2077-2047-0 | -151.22u | -$15,122.30 | -3.67% | -$15,918.39 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_2_market_residual_v4.2` | 3,990 | 2005-1985-0 | -155.08u | -$15,508.28 | -3.89% | -$16,271.00 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_1_enhanced_v4.1` | 4,078 | 2038-2040-0 | -185.52u | -$18,551.94 | -4.55% | -$19,081.89 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_1_fundamental_v4.1` | 4,076 | 2046-2030-0 | -168.36u | -$16,835.82 | -4.13% | -$17,365.76 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_1_market_residual_v4.1` | 3,333 | 1667-1666-0 | -148.74u | -$14,873.58 | -4.46% | -$16,363.87 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_2_enhanced_v4.2` | 4,459 | 2222-2237-0 | -216.85u | -$21,684.56 | -4.86% | -$22,127.19 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_2_fundamental_v4.2` | 4,451 | 2216-2235-0 | -220.34u | -$22,033.80 | -4.95% | -$22,294.62 | — |
| NCAAB | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_2_market_residual_v4.2` | 4,342 | 2154-2188-0 | -229.33u | -$22,933.45 | -5.28% | -$23,170.19 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_1_enhanced_v4.1` | 3,579 | 1439-2140-0 | -600.68u | -$60,067.80 | -16.78% | -$60,212.80 | +0.097 (n=786) |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_1_fundamental_v4.1` | 3,569 | 1437-2132-0 | -586.25u | -$58,624.84 | -16.43% | -$58,769.84 | +0.097 (n=780) |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_1_market_residual_v4.1` | 1,052 | 374-678-0 | -247.11u | -$24,711.07 | -23.49% | -$24,768.47 | +0.048 (n=334) |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_2_enhanced_v4.2` | 3,695 | 1580-2115-0 | -610.38u | -$61,037.95 | -16.52% | -$61,037.95 | +0.098 (n=766) |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_2_fundamental_v4.2` | 3,709 | 1587-2122-0 | -601.42u | -$60,142.25 | -16.22% | -$60,142.25 | +0.098 (n=770) |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_2_market_residual_v4.2` | 812 | 204-608-0 | -257.01u | -$25,700.56 | -31.65% | -$25,965.44 | +0.040 (n=404) |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_1_enhanced_v4.1` | 3,990 | 2035-1955-0 | -87.21u | -$8,721.36 | -2.19% | -$12,761.18 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_1_fundamental_v4.1` | 3,963 | 2007-1956-0 | -113.35u | -$11,334.72 | -2.86% | -$14,869.00 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_1_market_residual_v4.1` | 3,206 | 1629-1577-0 | -79.95u | -$7,994.67 | -2.49% | -$10,251.17 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_2_enhanced_v4.2` | 4,106 | 2094-2012-0 | -95.17u | -$9,517.29 | -2.32% | -$13,229.77 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_2_fundamental_v4.2` | 4,095 | 2072-2023-0 | -127.27u | -$12,727.21 | -3.11% | -$14,721.82 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_2_market_residual_v4.2` | 3,962 | 2003-1959-0 | -125.84u | -$12,583.55 | -3.18% | -$13,950.98 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_1_enhanced_v4.1` | 4,095 | 2146-1949-0 | +5.12u | +$511.74 | +0.12% | -$6,400.66 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_1_fundamental_v4.1` | 4,092 | 2145-1947-0 | +6.29u | +$629.38 | +0.15% | -$5,884.47 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_1_market_residual_v4.1` | 3,350 | 1762-1588-0 | +16.70u | +$1,670.23 | +0.50% | -$6,346.45 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_2_enhanced_v4.2` | 4,519 | 2331-2188-0 | -71.91u | -$7,191.45 | -1.59% | -$9,255.32 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_2_fundamental_v4.2` | 4,514 | 2327-2187-0 | -74.04u | -$7,404.19 | -1.64% | -$9,621.28 | — |
| NCAAB | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_2_market_residual_v4.2` | 4,407 | 2261-2146-0 | -93.24u | -$9,324.34 | -2.12% | -$10,164.48 | — |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_1_fundamental_v4.1` | 552 | 185-367-0 | -71.44u | -$7,144.03 | -12.94% | -$7,594.26 | +0.094 (n=153) |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_1_market_residual_v4.1` | 392 | 114-278-0 | -60.56u | -$6,055.95 | -15.45% | -$6,191.18 | +0.060 (n=128) |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_2_fundamental_v4.2` | 550 | 184-366-0 | -76.27u | -$7,626.84 | -13.87% | -$8,113.80 | +0.100 (n=150) |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_2_market_residual_v4.2` | 313 | 94-219-0 | -56.26u | -$5,626.12 | -17.97% | -$5,730.57 | +0.064 (n=102) |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_1_fundamental_v4.1` | 668 | 345-321-2 | -4.07u | -$406.86 | -0.61% | -$2,217.07 | — |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_1_market_residual_v4.1` | 604 | 309-293-2 | -9.54u | -$953.94 | -1.58% | -$2,391.55 | — |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_2_fundamental_v4.2` | 675 | 343-330-2 | -14.12u | -$1,411.62 | -2.09% | -$2,691.35 | — |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_2_market_residual_v4.2` | 612 | 310-300-2 | -14.89u | -$1,489.22 | -2.43% | -$2,792.30 | — |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_1_fundamental_v4.1` | 625 | 322-303-0 | -9.49u | -$949.14 | -1.52% | -$2,404.11 | — |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_1_market_residual_v4.1` | 575 | 301-274-0 | +0.85u | +$84.93 | +0.15% | -$2,217.22 | — |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_2_fundamental_v4.2` | 607 | 307-300-0 | -19.88u | -$1,987.82 | -3.27% | -$3,025.92 | — |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_2_market_residual_v4.2` | 555 | 283-272-0 | -13.23u | -$1,322.53 | -2.38% | -$3,016.83 | — |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_1_fundamental_v4.1` | 544 | 181-363-0 | -73.38u | -$7,337.87 | -13.49% | -$8,546.62 | +0.104 (n=148) |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_1_market_residual_v4.1` | 339 | 97-242-0 | -50.60u | -$5,060.48 | -14.93% | -$6,329.50 | +0.064 (n=117) |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_2_fundamental_v4.2` | 550 | 180-370-0 | -75.22u | -$7,522.17 | -13.68% | -$8,360.10 | +0.092 (n=151) |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_2_market_residual_v4.2` | 14 | 1-13-0 | -9.70u | -$970.00 | -69.29% | -$1,200.00 | +0.070 (n=12) |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_1_fundamental_v4.1` | 658 | 341-316-1 | -3.16u | -$315.50 | -0.48% | -$2,051.22 | — |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_1_market_residual_v4.1` | 597 | 307-289-1 | -7.42u | -$742.40 | -1.24% | -$2,016.84 | — |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_2_fundamental_v4.2` | 655 | 338-316-1 | -6.05u | -$604.84 | -0.92% | -$2,599.08 | — |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_2_market_residual_v4.2` | 596 | 307-288-1 | -6.63u | -$662.96 | -1.11% | -$2,650.75 | — |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_1_fundamental_v4.1` | 639 | 344-295-0 | +17.93u | +$1,792.76 | +2.81% | -$2,198.73 | — |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_1_market_residual_v4.1` | 581 | 314-267-0 | +18.88u | +$1,888.45 | +3.25% | -$2,085.68 | — |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_2_fundamental_v4.2` | 610 | 332-278-0 | +24.11u | +$2,410.84 | +3.95% | -$1,988.40 | — |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_2_market_residual_v4.2` | 554 | 304-250-0 | +26.80u | +$2,680.44 | +4.84% | -$1,639.19 | — |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `UNVERIFIED_FEATURE_TIMING` | **ML** | `ag_v4_1_enhanced_v4.1` | 190 | 73-117-0 | +4.37u | +$437.27 | +2.30% | -$1,356.67 | +0.102 (n=28) |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_1_fundamental_v4.1` | 200 | 77-123-0 | +1.87u | +$186.79 | +0.93% | -$1,456.67 | +0.108 (n=29) |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `UNVERIFIED_FEATURE_TIMING` | **ML** | `ag_v4_2_enhanced_v4.2` | 206 | 74-132-0 | -5.24u | -$523.54 | -2.54% | -$1,326.16 | +0.118 (n=29) |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_2_fundamental_v4.2` | 201 | 69-132-0 | -10.79u | -$1,078.52 | -5.37% | -$1,796.14 | +0.121 (n=30) |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `UNVERIFIED_FEATURE_TIMING` | **SPREAD** | `ag_v4_1_enhanced_v4.1` | 179 | 92-86-1 | -1.36u | -$136.24 | -0.76% | -$1,250.24 | — |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_1_fundamental_v4.1` | 182 | 87-94-1 | -13.90u | -$1,389.60 | -7.64% | -$1,870.27 | — |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `UNVERIFIED_FEATURE_TIMING` | **SPREAD** | `ag_v4_2_enhanced_v4.2` | 191 | 99-91-1 | +0.18u | +$18.09 | +0.09% | -$943.16 | — |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_2_fundamental_v4.2` | 191 | 94-96-1 | -9.42u | -$941.69 | -4.93% | -$1,233.88 | — |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `UNVERIFIED_FEATURE_TIMING` | **TOTAL** | `ag_v4_1_enhanced_v4.1` | 198 | 95-103-0 | -16.06u | -$1,606.50 | -8.11% | -$2,861.96 | — |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_1_fundamental_v4.1` | 196 | 96-100-0 | -11.99u | -$1,199.34 | -6.12% | -$2,545.71 | — |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `UNVERIFIED_FEATURE_TIMING` | **TOTAL** | `ag_v4_2_enhanced_v4.2` | 199 | 96-103-0 | -14.97u | -$1,496.60 | -7.52% | -$3,086.65 | — |
| NFL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_2_fundamental_v4.2` | 193 | 93-100-0 | -14.60u | -$1,460.09 | -7.57% | -$2,715.55 | — |
| NHL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_1_fundamental_v4.1` | 881 | 408-473-0 | -25.69u | -$2,568.82 | -2.92% | -$6,535.53 | — |
| NHL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **ML** | `ag_v4_2_fundamental_v4.2` | 773 | 360-413-0 | -25.42u | -$2,542.02 | -3.29% | -$4,769.33 | — |
| NHL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_1_fundamental_v4.1` | 808 | 479-329-0 | +12.31u | +$1,230.65 | +1.52% | -$3,701.32 | — |
| NHL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **SPREAD** | `ag_v4_2_fundamental_v4.2` | 675 | 396-279-0 | -10.67u | -$1,067.28 | -1.58% | -$2,970.20 | — |
| NHL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_1_fundamental_v4.1` | 924 | 476-448-0 | -32.19u | -$3,219.31 | -3.48% | -$3,911.17 | — |
| NHL | `SPORTSBOOK_CLOSE_SIM` | `VERIFIED_PREGAME_CLOSE_SIM` | **TOTAL** | `ag_v4_2_fundamental_v4.2` | 844 | 447-397-0 | -5.29u | -$528.69 | -0.63% | -$2,640.26 | — |
| NHL | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_1_fundamental_v4.1` | 916 | 453-463-0 | +14.69u | +$1,469.23 | +1.60% | -$2,994.91 | — |
| NHL | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **ML** | `ag_v4_2_fundamental_v4.2` | 834 | 414-420-0 | +5.33u | +$533.41 | +0.64% | -$2,756.41 | — |
| NHL | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_1_fundamental_v4.1` | 792 | 498-294-0 | +57.40u | +$5,740.45 | +7.25% | -$2,823.95 | — |
| NHL | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **SPREAD** | `ag_v4_2_fundamental_v4.2` | 693 | 431-262-0 | +39.41u | +$3,941.44 | +5.69% | -$1,887.32 | — |
| NHL | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_1_fundamental_v4.1` | 894 | 489-405-0 | +1.95u | +$195.00 | +0.22% | -$2,019.42 | — |
| NHL | `SPORTSBOOK_OPEN_SIM` | `UNVERIFIED_OPEN_TIMING` | **TOTAL** | `ag_v4_2_fundamental_v4.2` | 800 | 437-363-0 | +2.93u | +$292.72 | +0.37% | -$1,885.98 | — |

---

## 5. Monthly Verified Close Performance (`SPORTSBOOK_CLOSE_SIM`, `3%` EV, Flat `$100`)

### 5.1 NFL Monthly Net P&L (`SPORTSBOOK_CLOSE_SIM`, `$100` Stake)

| Agent | Model Version | 2025-01 | 2025-02 | 2025-09 | 2025-10 | 2025-11 | 2025-12 | CY 2025 Total (`$` / `u`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_enhanced_v4.1` | -$648.71 | +$86.96 | -$593.81 | -$977.92 | +$895.83 | -$67.81 | **-$1,305.46 (-13.06u)** |
| antigravity | `ag_v4_1_fundamental_v4.1` | -$490.23 | +$86.96 | -$864.79 | -$566.68 | +$414.78 | -$982.18 | **-$2,402.14 (-24.02u)** |
| antigravity | `ag_v4_2_enhanced_v4.2` | -$110.04 | +$86.96 | -$341.41 | -$1,099.75 | +$488.65 | -$1,026.47 | **-$2,002.06 (-20.01u)** |
| antigravity | `ag_v4_2_enhanced_v4.2d` | -$400.95 | +$86.96 | -$470.08 | -$1,227.27 | +$185.51 | -$857.03 | **-$2,682.86 (-26.82u)** |
| antigravity | `ag_v4_2_fundamental_v4.2` | -$890.23 | +$86.96 | -$654.69 | -$587.13 | +$117.46 | -$1,552.66 | **-$3,480.29 (-34.81u)** |
| antigravity | `ag_v4_2_fundamental_v4.2d` | -$888.61 | +$86.96 | -$664.16 | -$591.40 | -$544.25 | -$1,523.72 | **-$4,125.18 (-41.25u)** |
| claude | `nfl_fundamental_v3.1` | -$124.74 | +$86.96 | -$1,503.65 | -$571.64 | -$34.39 | -$391.85 | **-$2,539.31 (-25.40u)** |
| codex | `codex_full_3.1.0` | -$409.25 | -$13.04 | -$1,806.38 | +$246.64 | -$1,522.12 | -$3,690.66 | **-$7,194.81 (-71.94u)** |
| codex | `codex_nfl_raw_only_U01` | — | — | -$312.90 | -$664.07 | -$1,171.96 | -$399.13 | **-$2,548.06 (-25.48u)** |

### 5.2 NBA Monthly Net P&L (`SPORTSBOOK_CLOSE_SIM`, `$100` Stake)

| Agent | Model Version | 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-10 | 2025-11 | 2025-12 | CY 2025 Total (`$` / `u`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_fundamental_v4.1` | -$6,079.30 | +$698.23 | -$2,932.79 | -$1,451.82 | -$1,614.78 | -$4,418.86 | -$45.17 | **-$15,844.49 (-158.45u)** |
| antigravity | `ag_v4_2_fundamental_v4.2` | -$5,886.05 | +$1,125.75 | -$3,364.83 | -$1,482.42 | -$1,790.54 | -$4,080.52 | +$1,436.25 | **-$14,042.36 (-140.43u)** |
| antigravity | `ag_v4_2_market_residual_v4.2` | -$5,539.79 | +$450.70 | -$3,420.11 | -$1,059.97 | -$1,732.33 | -$4,027.81 | -$963.28 | **-$16,292.59 (-162.92u)** |
| claude | `nba_players_v3.1` | -$3,349.90 | -$1,771.74 | -$802.86 | -$4,628.05 | -$1,785.01 | -$5,978.91 | +$3,080.30 | **-$15,236.17 (-152.37u)** |
| codex | `codex_full_3.1.0` | -$4,746.05 | -$1,590.17 | -$1,872.57 | -$4,419.38 | -$844.06 | -$3,167.07 | -$667.31 | **-$17,306.61 (-173.06u)** |

### 5.3 NHL Monthly Net P&L (`SPORTSBOOK_CLOSE_SIM`, `$100` Stake)

| Agent | Model Version | 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-10 | 2025-11 | 2025-12 | CY 2025 Total (`$` / `u`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_fundamental_v4.1` | +$2,812.49 | -$952.62 | -$1,588.25 | -$389.82 | -$715.60 | -$1,197.55 | -$2,526.12 | **-$4,557.47 (-45.59u)** |
| antigravity | `ag_v4_2_fundamental_v4.2` | +$1,987.65 | -$259.63 | -$3,104.29 | -$41.45 | +$841.42 | -$1,412.05 | -$2,149.63 | **-$4,137.98 (-41.38u)** |
| claude | `nhl_fundamental_v3.0` | +$2,397.19 | +$234.37 | +$202.78 | -$566.70 | -$195.98 | -$218.88 | -$3,483.96 | **-$1,631.18 (-16.32u)** |
| codex | `codex_full_3.1.0` | -$191.98 | -$1,934.86 | -$1,411.98 | -$774.09 | -$725.39 | -$1,030.32 | -$3,123.82 | **-$9,192.44 (-91.92u)** |

### 5.4 NCAAB Monthly Net P&L (`SPORTSBOOK_CLOSE_SIM`, `$100` Stake)

| Agent | Model Version | 2025-01 | 2025-02 | 2025-03 | 2025-04 | 2025-11 | 2025-12 | CY 2025 Total (`$` / `u`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_enhanced_v4.1` | -$25,004.44 | -$14,743.99 | -$13,879.93 | -$231.86 | -$15,703.80 | -$26,609.87 | **-$96,173.89 (-961.74u)** |
| antigravity | `ag_v4_1_fundamental_v4.1` | -$23,380.51 | -$14,674.41 | -$13,227.49 | -$231.86 | -$16,063.20 | -$27,066.99 | **-$94,644.46 (-946.44u)** |
| antigravity | `ag_v4_2_enhanced_v4.2` | -$23,886.07 | -$15,408.13 | -$10,099.10 | -$1,910.16 | -$22,062.40 | -$27,032.60 | **-$100,398.46 (-1003.98u)** |
| antigravity | `ag_v4_2_fundamental_v4.2` | -$23,307.82 | -$15,474.87 | -$9,966.13 | -$1,910.16 | -$20,375.07 | -$26,968.09 | **-$98,002.14 (-980.02u)** |
| antigravity | `ag_v4_2_market_residual_v4.2` | -$18,156.58 | -$13,596.02 | -$14,962.25 | -$1,153.69 | -$16,931.21 | -$20,694.64 | **-$85,494.39 (-854.95u)** |
| claude | `ncaab_fundamental_v3.1` | -$31,167.10 | -$14,368.22 | -$14,234.89 | -$610.41 | -$23,077.60 | -$15,180.12 | **-$98,638.34 (-986.38u)** |
| codex | `codex_full_3.1.0` | — | — | — | — | -$6,464.65 | -$13,423.07 | **-$19,887.72 (-198.88u)** |

### 5.5 NCAAF Monthly Net P&L (`SPORTSBOOK_CLOSE_SIM`, `$100` Stake)

| Agent | Model Version | 2025-01 | 2025-08 | 2025-09 | 2025-10 | 2025-11 | 2025-12 | CY 2025 Total (`$` / `u`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| antigravity | `ag_v4_1_fundamental_v4.1` | -$1,258.26 | -$2,625.41 | -$1,885.34 | +$25.89 | -$2,207.56 | -$549.36 | **-$8,500.04 (-84.99u)** |
| antigravity | `ag_v4_2_fundamental_v4.2` | -$1,552.04 | -$2,418.40 | -$1,633.49 | -$285.85 | -$4,435.83 | -$700.67 | **-$11,026.28 (-110.26u)** |
| antigravity | `ag_v4_2_fundamental_v4.2d` | -$1,552.04 | -$2,648.22 | -$1,147.11 | +$32.61 | -$3,612.24 | -$951.69 | **-$9,878.69 (-98.78u)** |
| antigravity | `ag_v4_2_market_residual_v4.2` | -$1,252.04 | -$1,732.83 | -$1,535.81 | +$1,019.36 | -$3,998.37 | -$938.18 | **-$8,437.87 (-84.38u)** |
| antigravity | `ag_v4_2_market_residual_v4.2d` | -$1,252.04 | -$1,919.79 | -$1,377.96 | +$2,080.27 | -$2,957.46 | -$1,122.70 | **-$6,549.68 (-65.50u)** |
| claude | `ncaaf_fundamental_v3.1` | -$1,073.46 | -$2,941.63 | -$306.35 | -$529.48 | -$1,546.54 | -$1,833.44 | **-$8,230.90 (-82.30u)** |
| codex | `codex_full_3.1.0` | -$1,177.25 | -$1,192.22 | -$116.67 | +$1,627.67 | -$4,155.71 | -$715.53 | **-$5,729.71 (-57.30u)** |
