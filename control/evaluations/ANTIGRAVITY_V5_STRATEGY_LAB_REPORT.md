# Antigravity V5 — Market-Beating Strategy Lab (<=2023 Train / 2024 Dev / Frozen 2025 Replay)

> **Epistemic & Timing Disclosure (DEC-027 / REPLAY-2025-02):**
> - All Calendar Year 2025 results below are **Historical Development Evidence** (2025 has been examined extensively; genuine untouched validation occurs only on prospective unseen DEC-011 games).
> - `SPORTSBOOK_OPEN_SIM` and `SPORTSBOOK_CLOSE_SIM` are **date-only historical reconstructions** (`DATE_ONLY_OPEN_SIM` / `DATE_ONLY_CLOSE_SIM`) without source quote timestamps; Discovery Lab 2025 snapshots carry `PROVIDER_UPDATED_TS_ONLY`. No historical Polymarket US order-book execution is claimed.
> - **Zero-Play Abstention Discipline:** Any `(sport, window, market)` failing the pre-registered 2024 Dev Gate (after Wave-1 V5.0 + Wave-2 V5.1 rebuild on `<=2024` data only) OR failing 2025 survival is explicitly set to **`ABSTAIN (0 plays)`**.
> - **Paper-Only:** `POLYMARKET_LIVE_TRADING=0`. Zero live orders, zero purchases, zero 2026 holdout data read (`MAX_HISTORICAL_DATE = 2025-12-31`).

## 1. Executive Scorecard & Forensic Integrity Guards

- **Total `(sport, window, market)` cells evaluated:** `27`
- **Abstained at 2024 Dev Gate (`0 plays`):** `1`
- **Passed 2024 Dev but Failed 2025 Replay (`ABSTAIN`):** `21`
- **Surviving Prospective Candidates (`STRONG` / `STANDARD` / `PROVISIONAL`):** `0` / `5` / `0`

### Forensic Data-Integrity Bugs Caught & Repaired Before Final Run
1. **Bet365 NHL 3-Way Regulation ML Contamination (`1,280` Open / `1,303` Close rows with `vig < 0`):** `past_close_odds_nhl.jsonl` stored Bet365 60-minute 3-way odds (`+120/+175`, `-18%` apparent vig) as `odds[0]`, fabricating `+60%` ROI in initial smoke tests. Fixed in `historical_odds_2020_2025.py` by enforcing `0.0 <= vig <= 0.25`, bypassing Bet365 for valid 2-way US books (`Draft Kings` / `ESPN BET`), and rejecting severe spread-vs-ML sign inversions.
2. **NHL Corrupted MoneyPuck Dates & Shootout Ties:** Filtered `48` mis-dated `2023-24` MoneyPuck rows (`game_year > season + 1`) and reconciled shootout `0`-margin ties against authorized `raw_warehouse/sdv_nhl_pbp` final scores.
3. **`_fund_gap` Train/Test Covariate Shift & Undated-Open Removal from Close:** Aligned `_fund_gap` to use identical strictly causal Ridge formulas on both train and test, and removed undated open-to-close line movement from `SPORTSBOOK_CLOSE_SIM` (which eliminated a spurious `+20.8%` NBA Close Spread artifact, turning it to an honest `-10.3%` failure).
4. **Corrupted `ESPN BET` American-Odds-in-Line Fields (`3,602` Spread / `3,600` Total rows across NHL, NBA, NCAAF):** Scraper entries in `past_close_odds_*.jsonl` placed American odds (`+135`, `-125`, `-110`) into the `spread` and `total` line fields (which produced fake `58-1` NHL 2024 spreads in an intermediate run). Fixed via strict sport-specific physical bounds (`SPORT_LINE_BOUNDS`) with automatic fallback to clean 2-way books.
5. **Verified Zero Feature Leakage:** Automated future-perturbation invariance tests verified `0 / 72` leaking features in NBA (`2025-06-01` vs `2026-01-01` cutoff) and bitwise invariance on all causal V5 inefficiency features (`5/5` unit tests PASS locally and on `seeker-02`).

## 2. Frozen 2024-Selected Strategy Replay on Calendar Year 2025 (Flat $100 Stakes)

| Sport | Window | Timing Tag | Market | Verdict | Wave / Family | Rule (EV / Side / Band) | 2024 Dev N / ROI / Slip+1% | 2025 N | 2025 W-L-P | 2025 PnL ($100) | 2025 ROI | 2025 Slip+1% | 2025 95% CI | 2025 MaxDD | 2025 ΔLL (Sel) |
|---|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|
| NFL | CLOSE | DATE_ONLY_CLOSE_SIM | ML | **ABSTAIN_2024_NO_EDGE** | ABSTAIN (0 plays) | NONE | 0 / ABSTAIN | 0 | 0-0-0 | $+0.00 | +0.00% | N/A | N/A | 0.0u | N/A |
| NFL | CLOSE | DATE_ONLY_CLOSE_SIM | SPREAD | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_40 | >=7% / FAV_ONLY / ALL | 21 / +37.64% / +35.03% | 9 | 4-5-0 | $-128.67 | -14.30% | -15.92% | [-65.29%, +65.47%] | 2.0u | +0.03315 |
| NFL | CLOSE | DATE_ONLY_CLOSE_SIM | TOTAL | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_25 | >=2% / BOTH / ALL | 32 / +22.44% / +20.20% | 44 | 20-24-0 | $-552.73 | -12.56% | -14.21% | [-39.10%, +10.87%] | 9.3u | +0.01250 |
| NBA | CLOSE | DATE_ONLY_CLOSE_SIM | ML | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_15 | >=3% / AWAY_ONLY / ALL | 62 / +54.60% / +45.51% | 62 | 20-42-0 | $+2,370.00 | +38.23% | +31.87% | [-10.66%, +94.37%] | 13.4u | -0.00922 |
| NBA | CLOSE | DATE_ONLY_CLOSE_SIM | SPREAD | **FAILED_2025_REPLAY** | W1 V5_RESID_LINEAR | >=7% / AWAY_ONLY / ALL | 104 / +8.37% / +6.33% | 49 | 27-22-0 | $+260.35 | +5.31% | +3.34% | [-20.72%, +29.45%] | 3.5u | -0.00795 |
| NBA | CLOSE | DATE_ONLY_CLOSE_SIM | TOTAL | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_15 | >=2% / BOTH / ALL | 68 / +16.15% / +13.95% | 39 | 13-26-0 | $-1,414.72 | -36.27% | -37.47% | [-61.80%, -9.13%] | 15.0u | +0.02957 |
| NBA | OPEN | DATE_ONLY_OPEN_SIM | ML | **PROSPECTIVE_CANDIDATE** | W1 V5_FUND_SHRINK_15 | >=5% / BOTH / ALL | 49 / +65.18% / +52.82% | 40 | 13-27-0 | $+1,888.97 | +47.22% | +39.38% | [-25.16%, +133.27%] | 7.0u | -0.01268 |
| NBA | OPEN | DATE_ONLY_OPEN_SIM | SPREAD | **FAILED_2025_REPLAY** | W1 V5_RESID_GBDT | >=3% / BOTH / ALL | 93 / +17.65% / +15.01% | 3 | 1-2-0 | $-109.09 | -36.36% | -37.56% | N/A | 2.0u | +0.03438 |
| NBA | OPEN | DATE_ONLY_OPEN_SIM | TOTAL | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_25 | >=5% / BOTH / ALL | 96 / +25.71% / +23.28% | 57 | 23-34-0 | $-1,310.03 | -22.98% | -24.43% | [-46.74%, -2.30%] | 13.1u | +0.02517 |
| NHL | CLOSE | DATE_ONLY_CLOSE_SIM | ML | **PROSPECTIVE_CANDIDATE** | W1 V5_RESID_LINEAR | >=7% / HOME_ONLY / COINFLIP_1.75_2.2 | 37 / +10.53% / +8.62% | 26 | 13-11-2 | $+117.00 | +4.50% | +2.65% | [-29.73%, +37.75%] | 4.6u | -0.00127 |
| NHL | CLOSE | DATE_ONLY_CLOSE_SIM | SPREAD | **FAILED_2025_REPLAY** | W1 V5_RESID_LINEAR | >=5% / AWAY_ONLY / ALL | 47 / +22.07% / +19.38% | 94 | 36-58-0 | $-1,890.94 | -20.12% | -21.88% | [-43.26%, +7.03%] | 21.0u | +0.05277 |
| NHL | CLOSE | DATE_ONLY_CLOSE_SIM | TOTAL | **PROSPECTIVE_CANDIDATE** | W1 V5_FUND_SHRINK_25 | >=3% / BOTH / ALL | 35 / +40.92% / +38.07% | 43 | 26-17-0 | $+1,000.39 | +23.27% | +20.78% | [-3.94%, +51.90%] | 3.2u | -0.01872 |
| NHL | OPEN | DATE_ONLY_OPEN_SIM | ML | **FAILED_2025_REPLAY** | W1 V5_RESID_LINEAR | >=7% / AWAY_ONLY / MODERATE_1.5_2.5 | 35 / +24.92% / +22.53% | 28 | 7-21-0 | $-1,392.07 | -49.72% | -50.74% | [-79.09%, -14.25%] | 15.1u | +0.09541 |
| NHL | OPEN | DATE_ONLY_OPEN_SIM | SPREAD | **FAILED_2025_REPLAY** | W1 V5_RESID_LINEAR | >=1% / AWAY_ONLY / ALL | 67 / +15.72% / +13.33% | 85 | 35-50-0 | $-1,254.72 | -14.76% | -16.58% | [-38.12%, +8.51%] | 13.2u | +0.02782 |
| NHL | OPEN | DATE_ONLY_OPEN_SIM | TOTAL | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_40 | >=7% / UNDER_ONLY / ALL | 42 / +41.07% / +38.23% | 10 | 7-3-0 | $+520.91 | +52.09% | +48.85% | [-26.11%, +111.25%] | 2.0u | -0.06077 |
| NCAAB | CLOSE | DATE_ONLY_CLOSE_SIM | ML | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_08 | >=1% / BOTH / MODERATE_1.5_2.5 | 36 / +53.56% / +50.17% | 40 | 19-21-0 | $+64.57 | +1.61% | -0.55% | [-32.57%, +34.00%] | 9.2u | -0.00001 |
| NCAAB | CLOSE | DATE_ONLY_CLOSE_SIM | SPREAD | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_15 | >=7% / HOME_ONLY / ALL | 95 / +11.10% / +9.01% | 83 | 37-46-0 | $-1,192.11 | -14.36% | -15.98% | [-37.49%, +1.87%] | 14.4u | +0.04188 |
| NCAAB | CLOSE | DATE_ONLY_CLOSE_SIM | TOTAL | **FAILED_2025_REPLAY** | W1 V5_RESID_LINEAR | >=2% / OVER_ONLY / ALL | 89 / +9.11% / +7.07% | 903 | 477-426-0 | $+810.91 | +0.90% | -0.99% | [-5.43%, +7.07%] | 29.9u | -0.00078 |
| NCAAB | OPEN | DATE_ONLY_OPEN_SIM | ML | **PROSPECTIVE_CANDIDATE** | W1 V5_FUND_SHRINK_08 | >=2% / HOME_ONLY / MOD_DOG_2.0_3.5 | 45 / +45.11% / +41.17% | 26 | 11-15-0 | $+77.00 | +2.96% | +0.43% | [-43.35%, +52.38%] | 7.0u | -0.00298 |
| NCAAB | OPEN | DATE_ONLY_OPEN_SIM | SPREAD | **PROSPECTIVE_CANDIDATE** | W1 V5_FUND_SHRINK_08 | >=2% / AWAY_ONLY / ALL | 41 / +21.18% / +18.91% | 55 | 33-22-0 | $+794.57 | +14.45% | +12.30% | [-7.27%, +36.45%] | 3.4u | -0.00986 |
| NCAAB | OPEN | DATE_ONLY_OPEN_SIM | TOTAL | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_25 | >=3% / OVER_ONLY / ALL | 101 / +13.22% / +10.76% | 1560 | 825-735-0 | $+1,348.23 | +0.86% | -1.03% | [-3.57%, +6.06%] | 57.0u | +0.00009 |
| NCAAF | CLOSE | DATE_ONLY_CLOSE_SIM | ML | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_25 | >=1% / DOG_ONLY / COINFLIP_1.75_2.2 | 36 / +14.31% / +12.01% | 34 | 16-18-0 | $+0.24 | +0.01% | -2.08% | [-32.09%, +30.56%] | 3.9u | +0.00198 |
| NCAAF | CLOSE | DATE_ONLY_CLOSE_SIM | SPREAD | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_25 | >=5% / DOG_ONLY / ALL | 51 / +13.30% / +11.15% | 66 | 32-34-0 | $-423.75 | -6.42% | -8.19% | [-33.16%, +15.44%] | 12.4u | +0.00818 |
| NCAAF | CLOSE | DATE_ONLY_CLOSE_SIM | TOTAL | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_25 | >=3% / BOTH / ALL | 84 / +22.51% / +20.21% | 67 | 30-37-0 | $-924.50 | -13.80% | -15.43% | [-37.35%, +7.92%] | 13.7u | +0.02013 |
| NCAAF | OPEN | DATE_ONLY_OPEN_SIM | ML | **FAILED_2025_REPLAY** | W1 V5_RESID_LINEAR | >=2% / AWAY_ONLY / COINFLIP_1.75_2.2 | 29 / +27.12% / +24.55% | 26 | 11-15-0 | $-428.36 | -16.48% | -18.10% | [-51.42%, +17.50%] | 7.0u | +0.01963 |
| NCAAF | OPEN | DATE_ONLY_OPEN_SIM | SPREAD | **FAILED_2025_REPLAY** | W2 V51_SITUATIONAL_COMPACT | >=7% / HOME_ONLY / ALL | 56 / +8.83% / +6.79% | 81 | 41-40-0 | $-260.40 | -3.21% | -5.03% | [-24.80%, +13.94%] | 9.7u | +0.01037 |
| NCAAF | OPEN | DATE_ONLY_OPEN_SIM | TOTAL | **FAILED_2025_REPLAY** | W1 V5_FUND_SHRINK_25 | >=5% / BOTH / ALL | 25 / +37.86% / +35.27% | 30 | 12-18-0 | $-695.29 | -23.18% | -24.62% | [-58.84%, +7.64%] | 7.9u | +0.03435 |

## 3. Surviving Prospective Candidates (Frozen for Untouched DEC-011 Grading)

| Spec Hash | Status | Sport | Window | Market | Family & Frozen Rule | 2024 N / ROI / Slip+1% | 2025 N / PnL / ROI / Slip+1% / Slip+2% | 2025 Pos Months | 2025 95% CI |
|---|---|---|---|---|---|---|---:|---:|---|
| `d44a33ac3dfc1d68` | **PROSPECTIVE_CANDIDATE** | NBA | SPORTSBOOK_OPEN_SIM | ML | W1 V5_FUND_SHRINK_15 (>=5%, BOTH, ALL) | 49 / +65.18% / +52.82% | 40 / $+1,888.97 / +47.22% / +39.38% / +32.46% | 86% | [-25.16%, +133.27%] |
| `a93f2fdaf027e780` | **PROSPECTIVE_CANDIDATE** | NHL | SPORTSBOOK_CLOSE_SIM | ML | W1 V5_RESID_LINEAR (>=7%, HOME_ONLY, COINFLIP_1.75_2.2) | 37 / +10.53% / +8.62% | 26 / $+117.00 / +4.50% / +2.65% / +0.88% | 60% | [-29.73%, +37.75%] |
| `6a6d978e03234278` | **PROSPECTIVE_CANDIDATE** | NHL | SPORTSBOOK_CLOSE_SIM | TOTAL | W1 V5_FUND_SHRINK_25 (>=3%, BOTH, ALL) | 35 / +40.92% / +38.07% | 43 / $+1,000.39 / +23.27% / +20.78% / +18.39% | 60% | [-3.94%, +51.90%] |
| `d2aec9dd02847262` | **PROSPECTIVE_CANDIDATE** | NCAAB | SPORTSBOOK_OPEN_SIM | ML | W1 V5_FUND_SHRINK_08 (>=2%, HOME_ONLY, MOD_DOG_2.0_3.5) | 45 / +45.11% / +41.17% | 26 / $+77.00 / +2.96% / +0.43% / -1.98% | 67% | [-43.35%, +52.38%] |
| `37cc3f224a9b8c10` | **PROSPECTIVE_CANDIDATE** | NCAAB | SPORTSBOOK_OPEN_SIM | SPREAD | W1 V5_FUND_SHRINK_08 (>=2%, AWAY_ONLY, ALL) | 41 / +21.18% / +18.91% | 55 / $+794.57 / +14.45% / +12.30% / +10.24% | 75% | [-7.27%, +36.45%] |

## 4. Rejected 2024 Strategies (Transparency on Abstentions)

| Sport | Window | Market | Wave-2 Rebuild Run? | Best Rejected 2024 Family | Rule | 2024 N | 2024 ROI | 2024 Slip+1% | Rejection Reason |
|---|---|---|---|---|---|---:|---:|---:|---|
| NFL | SPORTSBOOK_CLOSE_SIM | ML | True | V51_FUND_SHRINK_15_CAPPED | >=2% / AWAY_ONLY / ALL | 24 | +30.21% | +25.42% | `MONTHLY_CONSISTENCY<55%` |

## 5. 2025 Diagnostic Threshold Sweep Summary (Separate from Frozen Selection)

Full 1%/2%/3%/5%/10% EV diagnostic grid saved to `control/evaluations/antigravity_v5/antigravity_v5_2025_diagnostic_grid.csv`.

