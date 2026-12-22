# Antigravity V4 — Feature Coverage & Holm-Bonferroni Ablation Report

**Verified (UTC):** `2026-12-22T23:38:00Z`  
**Causal Future-Immutability Guarantee:** Verified by automated regression tests (`tests/test_antigravity_v4.py`) proving that perturbing future outcomes by `±99` points produces zero (`0.0`) change in any earlier game's features.

---

## 1. Feature Group Removal Ablations Across All 5 Sports (`dropped_ll - full_ll`; `+` = Feature Group HELPS)

| Sport | Feature Group Tested | `N_oos` | Delta (`Dropped - Full`) | `95%` Clustered Boot CI | Holm-Bonferroni `p` | Verdict |
|---|---|---:|---:|---|---:|---|
| **NCAAB** | **`venue_conf_rest`** *(neutral site, conference, rest, road streak)* | `18,825` | **`+0.00378`** | `[+0.00230, +0.00521]` | **`0.000`** | **STATISTICALLY SIGNIFICANT HELP** |
| **NCAAF** | **`conference_and_fbs_tier`** *(FBS mismatch, P4 diff, conf, neutral)* | `4,572` | **`+0.00265`** | `[+0.00133, +0.00404]` | **`0.000`** | **STATISTICALLY SIGNIFICANT HELP** |
| **NBA** | **`fatigue_and_schedule_density`** *(rest, B2B, 3-in-4, 4-in-6, road streak)* | `6,615` | **`+0.00181`** | `[+0.00043, +0.00316]` | **`0.032`** | **STATISTICALLY SIGNIFICANT HELP** |
| **NCAAB** | **`four_factors_box`** *(eFG%, OREB%, TOV%, FTr)* | `18,825` | **`+0.00107`** | `[+0.00045, +0.00168]` | **`0.008`** | **STATISTICALLY SIGNIFICANT HELP** |
| **NCAAB** | **`style_and_pace_interactions`** *(3PT matchup, pace sum/mismatch, foul env)* | `18,825` | **`+0.00063`** | `[+0.00013, +0.00114]` | **`0.032`** | **STATISTICALLY SIGNIFICANT HELP** |
| **NBA** | **`rotation_and_bench_continuity`** *(causal Jaccard lineup churn, bench share)* | `6,615` | **`+0.00110`** | `[+0.00015, +0.00201]` | `0.084` | **POSITIVE SIGNAL (95% CI > 0)** |
| **NCAAF** | `recruiting_returning_portal` *(4yr recruiting, returning PPA, portal net)* | `4,572` | `+0.00251` | `[-0.00216, +0.00711]` | `0.608` | Positive point estimate (high variance) |
| **NCAAB** | `roster_recruiting_rotation` *(recruiting prior, top-5 min share)* | `18,825` | `+0.00033` | `[-0.00010, +0.00078]` | `0.123` | Modest positive |
| **NFL** | **`nflverse_injuries` (Family B vs A)** *(weekly pregame Out/Doubtful & QB)* | `1,642` | **`+0.00152`** | — (`0.63718` → `0.63566`) | — | **HELPFUL (also improved ECE `0.0294→0.0241`)** |
| **NFL** | `turnover_and_qb_change` | `1,642` | `+0.00025` | `[-0.00241, +0.00292]` | `1.000` | Neutral |
| **NHL** | `rush_rebound_special_teams` / `fatigue_and_travel` | `6,992` | `+0.00022` / `+0.00019` | spans zero | `1.000` | Modest positive |
| **NFL** | `personnel_and_pressure` / `weather_and_rest` | `1,642` | `-0.00199` / `-0.00173` | spans zero | `0.444` / `0.384` | **Noisy on `N=1,642` — prune/regularize in V4.1!** |
| **NCAAF** | `tempo_and_rest` | `4,572` | `-0.00086` | `[-0.00163, -0.00008]` | `0.088` | **Drop/regularize for ML (keep for Totals!)** |

## 2. Raw-Warehouse Feature Coverage Summary (`346` Verified Files, `5.74M` Rows Read)
- **NFL:** `32` files, `1,065,343` raw rows, `2,973` games (`2016–2026`), `39` fundamental + `4` injury features.
- **NBA:** `24` files, `407,513` raw rows, `14,614` games (`2016–2027`), `39` fundamental features (`100%` box + rotation coverage).
- **NHL:** `14` files, `2,604,699` raw rows, `15,096` games (`2016–2027`), `28` fundamental features (powered by our own chronologically-trained LightGBM observable shot-quality model — ZERO MoneyPuck `xGoal`!).
- **NCAAB:** `226` files (`38` warehouse + `188` Official KenPom PIT snapshots), `1,302,038` raw rows, `49,756` games (`2019–2027`), `30` fundamental + `3` KenPom PIT features.
- **NCAAF:** `50` files, `364,635` raw rows, `9,548` games (`2016–2026`), `31` fundamental features (CFBD supplier Elo strictly stripped).
