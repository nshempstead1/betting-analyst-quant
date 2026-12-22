# Phase 2.2, 2.3, 2.4 & 6 — Execution Integrity & Realism Report
**Generated (UTC):** `2026-12-22T18:47:33Z`

## 1. Historical Arena Ledger Forensics (`/opt/betting-analyst-quant/data/archives/fresh_start_2026-12-22/paper_trades/model_arena_ledger.jsonl`)
- **Total historical Arena rows:** `8814` (`settled=6386`)
- **Provider row counts:** `{"incumbent": 1907, "openai": 1479, "claude": 1460, "gemini": 1984, "ensemble_3llm": 1984}`
- **Post-start contaminated settled rows (`snapshot_utc >= start_time`):** **`724`** (`>=15m late`: **`603`**, `>=60m late`: `270`)
- **Post-start breakdown by sport:** `{"NCAAB": 539, "NHL": 35, "NCAAF": 30, "NBA": 45, "NFL": 75}`
- **Closing-line placeholders (`closing_captured_utc == snapshot_utc`):** **`2707`** (`clv_cents == 0.0` placeholders: `673`)
- **Post-start closing quote contamination (`closing_captured_utc >= start_time`):** **`1021`**
- **Genuine distinct pregame CLV coverage:** **`3373` / `6386` (`52.82%`)**
- **Incomplete 3-LLM consensus markets emitted:** **`524` / `1984`**

## 2. Historical Exchange Order-Book Replay (`26,084` Contracts from `/root/quant-lab-claude-env/pm_backtest_*.csv`)
**Execution Source Type:** `HISTORICAL_EXCHANGE_ORDERBOOK_REPLAY` (actual historical Polymarket bid/ask/fee/through-bid trade replay; still NOT verified personal live fill receipts). Compares the modeled 100%-fill maker assumption vs actual `through`-bid fills vs quoted ask+fee taker replay:

| Dataset | Edge Thr | Taker N | Replay Taker ROI (ask+fee) | Modeled 100% Maker ROI | `through`-Bid Filled N (Fill%) | `through`-Bid Replay Maker ROI |
|---|---|---:|---:|---:|---:|---:|
| `pm_backtest_nba_claude_v2.csv` | 2% | 1142 | -13.63% | -6.67% *(MODELED 100%)* | 652 (30.2%) | -11.40% |
| `pm_backtest_nba_claude_v2.csv` | 3% | 936 | -13.57% | -6.27% *(MODELED 100%)* | 535 (29.2%) | -11.40% |
| `pm_backtest_nba_claude_v2.csv` | 5% | 624 | -9.82% | -5.02% *(MODELED 100%)* | 405 (30.6%) | -11.12% |
| `pm_backtest_nba_claude_v2.csv` | 10% | 206 | -3.89% | 1.12% *(MODELED 100%)* | 153 (32.4%) | -10.71% |
| `pm_backtest_ncaab_claude_v2.csv` | 2% | 2846 | -9.52% | 1.09% *(MODELED 100%)* | 1706 (27.4%) | 5.02% |
| `pm_backtest_ncaab_claude_v2.csv` | 3% | 2277 | -9.51% | 1.81% *(MODELED 100%)* | 1425 (27.7%) | 6.20% |
| `pm_backtest_ncaab_claude_v2.csv` | 5% | 1497 | -9.19% | -1.12% *(MODELED 100%)* | 898 (26.9%) | 1.79% |
| `pm_backtest_ncaab_claude_v2.csv` | 10% | 484 | -8.07% | 0.03% *(MODELED 100%)* | 295 (25.5%) | 7.48% |
| `pm_backtest_nfl_claude_v1.csv` | 2% | 334 | -9.96% | 3.45% *(MODELED 100%)* | 117 (18.3%) | -4.78% |
| `pm_backtest_nfl_claude_v1.csv` | 3% | 273 | -13.54% | -0.97% *(MODELED 100%)* | 105 (18.6%) | -1.36% |
| `pm_backtest_nfl_claude_v1.csv` | 5% | 180 | -9.20% | -2.22% *(MODELED 100%)* | 70 (17.8%) | -8.18% |
| `pm_backtest_nfl_claude_v1.csv` | 10% | 49 | -24.77% | 1.01% *(MODELED 100%)* | 26 (19.1%) | 10.61% |
| `pm_backtest_nhl_claude_v1.csv` | 2% | 709 | -5.61% | -1.70% *(MODELED 100%)* | 316 (15.6%) | 0.43% |
| `pm_backtest_nhl_claude_v1.csv` | 3% | 470 | -2.99% | -1.03% *(MODELED 100%)* | 246 (15.1%) | 10.11% |
| `pm_backtest_nhl_claude_v1.csv` | 5% | 205 | 0.25% | -0.15% *(MODELED 100%)* | 152 (16.4%) | 14.82% |
| `pm_backtest_nhl_claude_v1.csv` | 10% | 17 | 18.65% | 11.74% *(MODELED 100%)* | 26 (20.2%) | 15.79% |
| `pm_backtest_nhl_claude_v2.csv` | 2% | 383 | -2.16% | -0.04% *(MODELED 100%)* | 272 (15.0%) | 0.30% |
| `pm_backtest_nhl_claude_v2.csv` | 3% | 226 | 8.16% | 2.60% *(MODELED 100%)* | 193 (14.9%) | 5.71% |
| `pm_backtest_nhl_claude_v2.csv` | 5% | 80 | 12.45% | 1.69% *(MODELED 100%)* | 87 (15.6%) | 0.93% |
| `pm_backtest_nhl_claude_v2.csv` | 10% | 11 | -13.04% | 3.78% *(MODELED 100%)* | 11 (29.7%) | 5.00% |

## 3. Historical Sportsbook Price Simulation — Modeled Scenarios & Slippage Stress (+1¢ / +2¢ / +3¢)
**Execution Source Type:** `HISTORICAL_SPORTSBOOK_PRICE_SIMULATION` (**NOT** exchange order-book replay and **NOT** verified historical execution). Maker adverse-selection uses an explicit **modeled 100% / 35% / 0% fill scenario** (100% fill if close ≤ bid, 35% if bid < close ≤ bid+2¢, 0% if close > bid+2¢). **Verified live exchange fills:** `UNAVAILABLE`.

### NFL (`vs_closing_odds`, eligible games=1013, Source=`HISTORICAL_SPORTSBOOK_PRICE_SIMULATION`)
| Mode / Threshold | Theoretical Mid ROI | Modeled 100% Maker ROI | Modeled 100/35/0% Maker ROI (Fill%) | Modeled Sportsbook Taker ROI (95% CI) | Taker +1¢ | Taker +2¢ | Taker +3¢ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prob_point_edge` >= 1% | 9.18% (n=909) | 12.13% | 12.13% (35%) | 7.66% [-2.1%, 18.7%] (n=767) | 4.70% | 1.92% | -0.68% |
| `prob_point_edge` >= 2% | 13.09% (n=803) | 12.50% | 12.50% (35%) | 5.41% [-5.0%, 15.2%] (n=682) | 2.47% | -0.27% | -2.85% |
| `prob_point_edge` >= 3% | 10.49% (n=708) | 16.62% | 16.62% (35%) | 2.78% [-8.0%, 15.4%] (n=590) | -0.15% | -2.89% | -5.46% |
| `prob_point_edge` >= 5% | 6.58% (n=522) | 13.14% | 13.14% (35%) | 1.57% [-11.3%, 15.3%] (n=397) | -1.43% | -4.22% | -6.84% |
| `prob_point_edge` >= 7.5% | 5.21% (n=327) | 9.67% | 9.67% (35%) | -1.17% [-17.6%, 16.1%] (n=246) | -4.09% | -6.81% | -9.36% |
| `prob_point_edge` >= 10% | 3.70% (n=188) | 0.58% | 0.58% (35%) | 2.89% [-18.2%, 25.8%] (n=141) | -0.03% | -2.76% | -5.33% |
| `ev_pct_edge` >= 1% | 9.24% (n=960) | 12.13% | 12.13% (35%) | 7.73% [-1.6%, 16.7%] (n=821) | 4.76% | 1.98% | -0.63% |
| `ev_pct_edge` >= 2% | 9.00% (n=910) | 12.11% | 12.11% (35%) | 8.58% [-0.8%, 17.9%] (n=776) | 5.54% | 2.70% | 0.04% |
| `ev_pct_edge` >= 3% | 9.87% (n=864) | 12.05% | 12.05% (35%) | 7.92% [-1.2%, 17.8%] (n=731) | 4.83% | 1.95% | -0.75% |
| `ev_pct_edge` >= 5% | 11.56% (n=773) | 12.64% | 12.64% (35%) | 7.12% [-4.6%, 16.3%] (n=627) | 3.92% | 0.94% | -1.85% |
| `ev_pct_edge` >= 7.5% | 12.19% (n=649) | 14.13% | 14.13% (35%) | 6.58% [-5.5%, 19.1%] (n=558) | 3.27% | 0.19% | -2.68% |
| `ev_pct_edge` >= 10% | 12.45% (n=572) | 15.08% | 15.08% (35%) | 6.31% [-7.1%, 19.7%] (n=474) | 2.87% | -0.32% | -3.29% |

### NBA (`vs_opening_odds`, eligible games=2760, Source=`HISTORICAL_SPORTSBOOK_PRICE_SIMULATION`)
| Mode / Threshold | Theoretical Mid ROI | Modeled 100% Maker ROI | Modeled 100/35/0% Maker ROI (Fill%) | Modeled Sportsbook Taker ROI (95% CI) | Taker +1¢ | Taker +2¢ | Taker +3¢ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prob_point_edge` >= 1% | 4.53% (n=2427) | 6.17% | -12.52% (40%) | 0.76% [-5.1%, 5.6%] (n=1992) | -1.64% | -3.91% | -6.06% |
| `prob_point_edge` >= 2% | 4.44% (n=2092) | 7.32% | -11.65% (40%) | 0.84% [-5.0%, 6.6%] (n=1680) | -1.55% | -3.80% | -5.94% |
| `prob_point_edge` >= 3% | 4.39% (n=1776) | 7.22% | -11.59% (39%) | -0.61% [-7.2%, 5.4%] (n=1420) | -2.97% | -5.20% | -7.32% |
| `prob_point_edge` >= 5% | 3.84% (n=1243) | 6.25% | -13.25% (38%) | 3.63% [-3.8%, 11.0%] (n=961) | 1.12% | -1.24% | -3.48% |
| `prob_point_edge` >= 7.5% | 4.94% (n=761) | 9.20% | -13.34% (36%) | 3.57% [-6.2%, 12.9%] (n=567) | 1.01% | -1.41% | -3.69% |
| `prob_point_edge` >= 10% | 7.41% (n=451) | 10.66% | -10.07% (36%) | 0.58% [-11.7%, 14.2%] (n=338) | -1.98% | -4.39% | -6.66% |
| `ev_pct_edge` >= 1% | 4.80% (n=2606) | 6.17% | -12.52% (40%) | 1.26% [-4.4%, 6.3%] (n=2140) | -1.19% | -3.51% | -5.69% |
| `ev_pct_edge` >= 2% | 3.72% (n=2445) | 6.48% | -12.64% (40%) | 1.21% [-4.3%, 6.7%] (n=1994) | -1.28% | -3.62% | -5.83% |
| `ev_pct_edge` >= 3% | 4.15% (n=2275) | 7.03% | -12.39% (40%) | 0.39% [-5.4%, 5.7%] (n=1839) | -2.11% | -4.46% | -6.69% |
| `ev_pct_edge` >= 5% | 5.38% (n=1959) | 7.57% | -13.50% (40%) | 0.23% [-6.6%, 7.0%] (n=1557) | -2.36% | -4.80% | -7.09% |
| `ev_pct_edge` >= 7.5% | 3.66% (n=1618) | 7.81% | -15.25% (40%) | -0.83% [-8.2%, 6.9%] (n=1262) | -3.50% | -6.00% | -8.36% |
| `ev_pct_edge` >= 10% | 4.40% (n=1355) | 6.24% | -17.73% (39%) | -0.42% [-8.5%, 8.3%] (n=1039) | -3.21% | -5.82% | -8.28% |

### NHL (`vs_opening_odds`, eligible games=3207, Source=`HISTORICAL_SPORTSBOOK_PRICE_SIMULATION`)
| Mode / Threshold | Theoretical Mid ROI | Modeled 100% Maker ROI | Modeled 100/35/0% Maker ROI (Fill%) | Modeled Sportsbook Taker ROI (95% CI) | Taker +1¢ | Taker +2¢ | Taker +3¢ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prob_point_edge` >= 1% | 7.38% (n=2592) | 8.71% | -0.53% (35%) | 5.98% [1.0%, 10.6%] (n=1823) | 3.77% | 1.66% | -0.36% |
| `prob_point_edge` >= 2% | 9.17% (n=2021) | 9.77% | -0.93% (33%) | 5.42% [0.3%, 10.8%] (n=1349) | 3.22% | 1.11% | -0.91% |
| `prob_point_edge` >= 3% | 8.86% (n=1543) | 11.63% | 2.78% (32%) | 3.46% [-3.1%, 10.6%] (n=956) | 1.30% | -0.77% | -2.75% |
| `prob_point_edge` >= 5% | 6.34% (n=769) | 8.37% | 3.25% (27%) | 2.34% [-8.4%, 12.2%] (n=428) | 0.23% | -1.80% | -3.74% |
| `prob_point_edge` >= 7.5% | 5.52% (n=245) | 6.12% | -7.11% (21%) | 7.23% [-10.4%, 27.9%] (n=110) | 5.07% | 3.00% | 1.00% |
| `prob_point_edge` >= 10% | 12.72% (n=59) | 13.50% | -19.84% (13%) | 10.23% [-33.1%, 56.1%] (n=26) | 7.82% | 5.51% | 3.30% |
| `ev_pct_edge` >= 1% | 6.77% (n=2881) | 8.71% | -0.53% (35%) | 5.78% [1.5%, 10.3%] (n=2057) | 3.57% | 1.46% | -0.57% |
| `ev_pct_edge` >= 2% | 7.57% (n=2585) | 8.78% | -0.55% (35%) | 6.05% [0.9%, 10.6%] (n=1804) | 3.82% | 1.68% | -0.36% |
| `ev_pct_edge` >= 3% | 7.69% (n=2294) | 9.10% | -0.66% (35%) | 5.73% [0.7%, 10.7%] (n=1581) | 3.48% | 1.32% | -0.75% |
| `ev_pct_edge` >= 5% | 9.41% (n=1778) | 10.48% | -1.38% (33%) | 4.60% [-1.8%, 10.9%] (n=1155) | 2.32% | 0.13% | -1.96% |
| `ev_pct_edge` >= 7.5% | 10.49% (n=1279) | 11.60% | 3.15% (31%) | 4.47% [-2.9%, 11.8%] (n=773) | 2.13% | -0.10% | -2.24% |
| `ev_pct_edge` >= 10% | 8.58% (n=880) | 12.70% | 5.74% (29%) | 4.42% [-5.5%, 15.7%] (n=472) | 2.02% | -0.27% | -2.46% |

### NCAAB (`vs_opening_odds`, eligible games=5810, Source=`HISTORICAL_SPORTSBOOK_PRICE_SIMULATION`)
| Mode / Threshold | Theoretical Mid ROI | Modeled 100% Maker ROI | Modeled 100/35/0% Maker ROI (Fill%) | Modeled Sportsbook Taker ROI (95% CI) | Taker +1¢ | Taker +2¢ | Taker +3¢ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prob_point_edge` >= 1% | 2.02% (n=4961) | 3.48% | -9.63% (33%) | 0.40% [-3.0%, 3.9%] (n=3887) | -1.69% | -3.67% | -5.55% |
| `prob_point_edge` >= 2% | 2.90% (n=4149) | 4.40% | -9.56% (31%) | 0.30% [-3.5%, 4.0%] (n=3109) | -1.75% | -3.70% | -5.55% |
| `prob_point_edge` >= 3% | 3.37% (n=3346) | 5.29% | -8.38% (29%) | -0.14% [-4.1%, 4.1%] (n=2457) | -2.17% | -4.09% | -5.92% |
| `prob_point_edge` >= 5% | 3.16% (n=2061) | 5.28% | -9.64% (26%) | 0.22% [-4.8%, 5.8%] (n=1442) | -1.83% | -3.77% | -5.62% |
| `prob_point_edge` >= 7.5% | 4.51% (n=1037) | 5.03% | -8.57% (24%) | 3.99% [-2.7%, 10.5%] (n=725) | 1.89% | -0.11% | -2.03% |
| `prob_point_edge` >= 10% | 4.49% (n=520) | 8.89% | -11.54% (23%) | 6.32% [-4.5%, 16.0%] (n=358) | 4.09% | 1.97% | -0.06% |
| `ev_pct_edge` >= 1% | 0.81% (n=5386) | 3.48% | -9.63% (33%) | -0.47% [-3.6%, 2.7%] (n=4270) | -2.60% | -4.61% | -6.52% |
| `ev_pct_edge` >= 2% | 1.89% (n=4970) | 3.75% | -9.68% (32%) | 0.17% [-3.4%, 3.5%] (n=3823) | -2.01% | -4.07% | -6.03% |
| `ev_pct_edge` >= 3% | 1.83% (n=4520) | 3.47% | -10.54% (32%) | 0.64% [-2.9%, 4.2%] (n=3402) | -1.61% | -3.73% | -5.73% |
| `ev_pct_edge` >= 5% | 3.01% (n=3672) | 4.08% | -11.86% (31%) | -0.21% [-4.5%, 4.1%] (n=2627) | -2.52% | -4.69% | -6.74% |
| `ev_pct_edge` >= 7.5% | 3.75% (n=2747) | 4.10% | -13.49% (30%) | 1.25% [-3.4%, 6.6%] (n=1894) | -1.24% | -3.57% | -5.77% |
| `ev_pct_edge` >= 10% | 4.99% (n=2038) | 6.42% | -11.78% (29%) | 3.98% [-2.0%, 10.9%] (n=1392) | 1.24% | -1.32% | -3.72% |

### NCAAF (`vs_opening_odds`, eligible games=1912, Source=`HISTORICAL_SPORTSBOOK_PRICE_SIMULATION`)
| Mode / Threshold | Theoretical Mid ROI | Modeled 100% Maker ROI | Modeled 100/35/0% Maker ROI (Fill%) | Modeled Sportsbook Taker ROI (95% CI) | Taker +1¢ | Taker +2¢ | Taker +3¢ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `prob_point_edge` >= 1% | 0.99% (n=1713) | 3.48% | -9.98% (39%) | -0.67% [-6.8%, 6.0%] (n=1467) | -3.02% | -5.25% | -7.35% |
| `prob_point_edge` >= 2% | 2.16% (n=1538) | 3.65% | -11.92% (38%) | -2.50% [-9.2%, 4.9%] (n=1293) | -4.80% | -6.98% | -9.03% |
| `prob_point_edge` >= 3% | 2.01% (n=1361) | 4.86% | -12.67% (37%) | -2.43% [-9.2%, 3.8%] (n=1124) | -4.75% | -6.94% | -9.01% |
| `prob_point_edge` >= 5% | -0.33% (n=1020) | 3.33% | -16.20% (37%) | -2.06% [-9.2%, 4.9%] (n=837) | -4.39% | -6.59% | -8.67% |
| `prob_point_edge` >= 7.5% | 5.84% (n=685) | 5.19% | -15.04% (35%) | 1.77% [-6.8%, 12.2%] (n=540) | -0.68% | -3.00% | -5.19% |
| `prob_point_edge` >= 10% | 7.43% (n=448) | 8.83% | -12.49% (33%) | 4.03% [-7.1%, 15.4%] (n=356) | 1.38% | -1.11% | -3.47% |
| `ev_pct_edge` >= 1% | 0.52% (n=1807) | 3.48% | -9.98% (39%) | -1.62% [-7.7%, 4.8%] (n=1567) | -3.98% | -6.20% | -8.30% |
| `ev_pct_edge` >= 2% | 0.64% (n=1714) | 3.59% | -10.05% (38%) | -1.85% [-8.8%, 4.9%] (n=1471) | -4.24% | -6.49% | -8.62% |
| `ev_pct_edge` >= 3% | 0.70% (n=1630) | 3.99% | -11.22% (38%) | -2.08% [-8.7%, 4.6%] (n=1381) | -4.51% | -6.79% | -8.95% |
| `ev_pct_edge` >= 5% | 1.00% (n=1451) | 4.22% | -13.35% (37%) | -1.99% [-10.0%, 5.8%] (n=1188) | -4.51% | -6.89% | -9.12% |
| `ev_pct_edge` >= 7.5% | 0.52% (n=1227) | 4.51% | -14.80% (36%) | -3.14% [-10.4%, 4.2%] (n=1022) | -5.71% | -8.13% | -10.40% |
| `ev_pct_edge` >= 10% | 1.25% (n=1064) | 2.89% | -17.90% (35%) | -3.80% [-11.3%, 5.5%] (n=875) | -6.43% | -8.89% | -11.22% |

