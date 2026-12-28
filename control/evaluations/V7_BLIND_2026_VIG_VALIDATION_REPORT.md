# Antigravity V7 — Locked Blind 2026 Vig-Beating Validation Report

- **Date Verified (UTC):** `2026-12-28T15:18:30Z`
- **Protocol:** Strictly same-second `requested_time_utc` multi-book snapshots (`odds_v4_2526_20261225T000451Z`), exact Power Devig, zero lookahead, `2025` DEV/selection ONLY, `2026` (`2026-01-01` to `2026-12-21`) locked blind out-of-sample validation, protected live holdout `>= 2026-12-22` excluded.
- **Execution Cost Discipline:** Real historical bookmaker vig (`DK`/`FD`/`MGM`/`CZR`), real `Kalshi` quotes, real Oct–Dec 2026 `Polymarket US` quotes (`72,526` quotes), `+1%` slippage stress, and full Polymarket taker fee `ceil(6.95 * p * (1-p)) / 100`.
- **Safety:** `POLYMARKET_LIVE_TRADING=0`, read-only historical research only.

## 1. Frozen 2025 Candidates — 2025 DEV vs. Blind 2026 OOS

| Candidate | 2025 n | 2025 ROI | 2025 Slip1 | 2026 Blind n | 2026 W-L | 2026 Blind ROI | 2026 Slip1 | 2026 CLV | 2026 $100 P&L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_US_EARLY_24H_PIN_3PCT` | 101 | 4.16 | 2.28 | 65 | 35-30 | **3.77** | 1.77 | 0.81c | 245.0 |
| `C1B_US_EARLY_24H_HYB_3PCT` | 157 | 10.3 | 8.22 | 103 | 56-46 | **4.89** | 2.91 | 0.91c | 503.0 |
| `C2_US_EARLY_6H_PIN_4PCT` | 241 | -1.17 | -3.07 | 244 | 135-107 | **7.91** | 5.84 | 0.3c | 1930.0 |
| `C2B_US_EARLY_6H_HYB_4PCT` | 340 | 6.86 | 4.8 | 288 | 152-135 | **3.32** | 1.32 | 0.36c | 956.0 |
| `C3_US_SAMELINE_6H_HYB_2PCT` | 315 | 8.81 | 6.55 | 272 | 143-128 | **8.19** | 5.82 | -0.16c | 2228.0 |
| `C4_NHL_TOT_24H_EXACTPUSH_2P` | 15 | 23.36 | 21.38 | 7 | 4-3 | **10.14** | 8.04 | 0.09c | 71.0 |
| `C4B_NHL_TOT_6H_EXACTPUSH_2P` | 16 | 20.98 | 18.67 | 29 | 7-18 | **-39.11** | -40.02 | 2.2c | -1134.0 |
| `C5_KALSHI_6H_PIN_2PCT_RAW` | 98 | 6.98 | 4.87 | 2290 | 1142-1148 | **2.28** | 0.18 | 0.39c | 5210.0 |
| `C5B_KALSHI_6H_HYB_2PCT_RAW` | 153 | -3.45 | -5.32 | 2967 | 1449-1518 | **-0.98** | -2.99 | 0.26c | -2918.0 |
| `C5C_KALSHI_5M_PIN_2PCT_RAW` | 144 | 10.81 | 8.63 | 2866 | 1393-1473 | **0.29** | -1.78 | Nonec | 825.0 |
| `C5D_KALSHI_6H_PIN_2PCT_PMFEE` | 7 | 71.95 | 68.57 | 146 | 84-62 | **10.78** | 8.68 | 0.9c | 1574.0 |
| `C5E_KALSHI_5M_PIN_2PCT_PMFEE` | 8 | 3.18 | 1.09 | 256 | 126-130 | **-4.48** | -6.31 | Nonec | -1148.0 |
| `C5F_KALSHI_ALL_PIN_3PCT_RAW` | 148 | 0.23 | -1.79 | 3315 | 1598-1717 | **0.42** | -1.66 | 0.73c | 1399.0 |
| `C5G_KALSHI_ALL_PIN_3PCT_PMFEE` | 11 | -9.96 | -11.71 | 337 | 176-161 | **0.7** | -1.22 | 1.11c | 236.0 |

## 2. Actual Historical Polymarket US Quotes (Oct–Dec 2026 Blind Test)

| Strategy | n | W-L | Avg Dec | ROI | Slip1 ROI | CLV | Units | $100 P&L | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PM_US_ALL_PIN_2PCT_0FEE` | 271 | 138-133 | 2.245 | **2.31** | 0.11 | 0.63c | 6.27u | 627.0 | 26.87u |
| `PM_US_ALL_HYB_2PCT_0FEE` | 423 | 189-234 | 2.358 | **-6.45** | -8.55 | 0.4c | -27.27u | -2727.0 | 52.53u |
| `PM_US_ALL_PIN_3PCT_0FEE` | 103 | 54-49 | 2.408 | **9.46** | 6.97 | 1.21c | 9.74u | 974.0 | 11.24u |
| `PM_US_ALL_PIN_2PCT_TAKERFEE` | 19 | 10-9 | 2.035 | **-10.14** | -11.69 | 2.8c | -1.93u | -193.0 | 4.0u |
| `PM_US_ALL_HYB_2PCT_TAKERFEE` | 19 | 10-9 | 2.046 | **-12.24** | -13.72 | 2.99c | -2.33u | -233.0 | 5.0u |
| `PM_US_6H_PIN_2PCT_0FEE` | 94 | 49-45 | 2.305 | **9.45** | 6.95 | 0.55c | 8.89u | 889.0 | 17.95u |
| `PM_US_60M_PIN_2PCT_0FEE` | 80 | 37-43 | 2.226 | **-11.09** | -12.96 | 0.88c | -8.87u | -887.0 | 13.77u |
| `PM_US_5M_PIN_2PCT_0FEE` | 105 | 53-52 | 2.316 | **3.3** | 1.06 | Nonec | 3.46u | 346.0 | 9.93u |
| `PM_US_60M_PIN_2PCT_TAKERFEE` | 6 | 2-4 | 2.454 | **-45.31** | -46.19 | 3.99c | -2.72u | -272.0 | 3.31u |
| `PM_US_5M_PIN_2PCT_TAKERFEE` | 7 | 4-3 | 1.791 | **-5.67** | -7.21 | Nonec | -0.4u | -40.0 | 2.0u |

## 3. Pure Predictive NHL xG/PDO/Goalie GSAx Residual Model Directly vs. Pinnacle Vig (Blind 2026)

- **6h Horizon:** `PIN_VIG` `n=540` (`232W-308L`), `ROI=-1.42%`, `dLL=+0.00115`; `US_BEST` `n=432`, `ROI=-0.11%` — **FAILED** to beat Pinnacle vig directly out-of-sample.
- **60m Horizon:** `PIN_VIG` `n=345` (`139W-206L`), `ROI=-6.44%`, `dLL=+0.00278`; `US_BEST` `n=289`, `ROI=-13.69%` — **FAILED**.
