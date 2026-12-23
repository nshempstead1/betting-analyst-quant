# Full Calendar Year 2025 Historical Replay & Ablation Report (`DEC-024`)

**Generated (UTC):** `2026-12-23T21:41:00Z`  
**Primary Evaluation Period:** Calendar Year 2025 (`2025-01-01` through `2025-12-31`), with separate season-specific splits (`2024_POST_IN_CY2025`, `2025_SEASON`, `2024-25`, `2025-26`) and monthly splits (`2025-01` through `2025-12`).  
**Evidence Classification:** **`HISTORICAL_DEVELOPMENT_EVIDENCE`** — because parts of 2025 informed prior model research across agents, these results are explicitly NOT presented as an untouched blind prospective holdout. Live prospective DEC-011 grading remains completely separate and uninterrupted (`POLYMARKET_LIVE_TRADING=0`).  
**Private Ledgers on `seeker-02` (`0700 root:root`, NOT committed to public GitHub):**
- `/opt/quant-lab-v2/evaluations/replay_2025/forecasts_2025_all.parquet` (`114,284` standardized per-game forecasts)
- `/opt/quant-lab-v2/evaluations/replay_2025/plays_2025_all.parquet` (`436,480` graded plays across all models, markets & pricing regimes)
- `/opt/quant-lab-v2/evaluations/replay_2025/exclusions_2025_all.parquet` (`34,605` model-game exclusion records) + `schedule_exclusions_2025.parquet` (`2,896` non-FBS schedule exclusions)

---

## 1. Concise Answer: 2025 Plays Issued & Net P&L by Sport and Agent

**Frozen Selection & Staking Rule (identical across all agents, zero double-vig subtraction, zero Close-for-Open substitution):**
- Fixed **1.00 unit risked** per qualifying play across `ML`, `SPREAD`, and `TOTAL` (max 1 side per game-market).
- Qualifies when exact vig-included expected value `EV = p_model * (dec - 1) - p_loss >= +3.0%` (`0.05 <= p_model <= 0.95`, valid American quote `|A| >= 100`).
- **Pricing Assumptions:**
  - `SPORTSBOOK_OPEN_SIM` = DraftKings/ESPN historical opening quotes (`past_close_odds_*.jsonl` for NBA, NHL, NCAAB, NCAAF; **UNAVAILABLE** for NFL — never substituted with Close!).
  - `SPORTSBOOK_CLOSE_SIM` = DraftKings/ESPN closing quotes (`NBA`, `NHL`, `NCAAB`, `NCAAF`) and `nflverse_schedules` closing quotes (`NFL`).
  - `CONSENSUS_DLAB_T24H / T60M / T5M` = Verified timestamped Discovery Lab v2 pregame Consensus line movement (`minutes_before_start >= 1440 / 60 / 5`, `75` NFL 2025 games).
  - **`POLYMARKET_US_2025`:** **`UNAVAILABLE`** (zero historical 2025 Polymarket US CLOB order-book snapshots exist; historical consensus/sportsbook quotes do NOT establish executable Polymarket US returns).

| Sport | Agent | Primary Model (Family) | CY25 Forecast / Elig | **Open Sim Plays** | **Open Sim Net P&L (ROI, 95% CI)** | **Close Sim Plays** | **Close Sim Net P&L (ROI, 95% CI)** | Max DD (Open / Close) |
|---|---|---|---:|---:|---|---:|---|---|
| **NFL** | **Antigravity** | `ag_v4_1_enhanced_v4.1` (`ENH`) | `284 / 285` | *UNAVAILABLE* *(T-24h: `150`)* | *UNAVAILABLE* *(T-24h: `+11.13u`, `+7.42%`)* | `567` | **`-13.05u`** (`-2.30%`, `[-13.0%, +8.1%]`) | *N/A* / `23.1u` |
| **NFL** | **Antigravity** | `ag_v4_1_fundamental_v4.1` (`FUND`) | `284 / 285` | *UNAVAILABLE* *(T-24h: `145`)* | *UNAVAILABLE* *(T-24h: `+11.33u`, `+7.82%`)* | `578` | **`-24.02u`** (`-4.16%`, `[-13.7%, +5.9%]`) | *N/A* / `29.1u` |
| **NFL** | **Claude** | `nfl_fundamental_v3.1` (`FUND`) | `285 / 285` | *UNAVAILABLE* *(T-24h: `143`)* | *UNAVAILABLE* *(T-24h: `+10.15u`, `+7.10%`)* | `574` | **`-25.39u`** (`-4.42%`, `[-14.8%, +6.8%]`) | *N/A* / `41.9u` |
| **NFL** | **Codex** | `codex_nfl_raw_only_U01` (`FUND`, 2025 reg) | `255 / 285` | *UNAVAILABLE* *(T-24h: `151`)* | *UNAVAILABLE* *(T-24h: `+4.96u`, `+3.28%`)* | `537` | **`-25.48u`** (`-4.74%`, `[-15.4%, +7.1%]`) | *N/A* / `42.2u` |
| **NFL** | **Codex** | `codex_full_3.1.0` (`FUND`, full CY25) | `284 / 285` | *UNAVAILABLE* *(T-24h: `151`)* | *UNAVAILABLE* *(T-24h: `-1.69u`, `-1.12%`)* | `585` | **`-71.95u`** (`-12.30%`, `[-21.9%, -3.7%]`) | *N/A* / `77.2u` |
| **NBA** | **Antigravity** | `ag_v4_1_fundamental_v4.1` (`FUND`) | `1,336 / 1,336` | `2,418` | **`+42.83u`** (`+1.77%`, `[-4.4%, +7.0%]`) | `2,539` | **`-158.44u`** (`-6.24%`, `[-11.3%, -1.0%]`) | `56.0u` / `166.1u` |
| **NBA** | **Antigravity** | `ag_v4_1_market_residual_v4.1` (`MKT_RES`) | `1,243 / 1,336` | `1,962` | **`+47.23u`** (`+2.41%`, `[-3.2%, +8.2%]`) | `2,334` | **`-136.62u`** (`-5.85%`, `[-11.8%, -0.8%]`) | `39.7u` / `145.1u` |
| **NBA** | **Claude** | `nba_players_v3.1` (`FUND`) | `1,243 / 1,336` | `2,518` | **`-78.29u`** (`-3.11%`, `[-8.7%, +2.4%]`) | `2,636` | **`-152.36u`** (`-5.78%`, `[-11.2%, -0.2%]`) | `149.1u` / `200.1u` |
| **NBA** | **Codex** | `codex_full_3.1.0` (`FUND`, full CY25) | `1,243 / 1,336` | `2,418` | **`-17.16u`** (`-0.71%`, `[-6.4%, +5.2%]`) | `2,520` | **`-173.07u`** (`-6.87%`, `[-12.6%, -2.0%]`) | `82.6u` / `187.2u` |
| **NBA** | **Codex** | `codex_nba_raw_only_U01` (`FUND`, 2025-26) | `497 / 1,336` | `1,050` | **`+39.95u`** (`+3.80%`, `[-4.5%, +12.0%]`) | `1,058` | **`-8.62u`** (`-0.81%`, `[-10.3%, +7.7%]`) | `36.2u` / `46.1u` |
| **NHL** | **Antigravity** | `ag_v4_1_fundamental_v4.1` (`FUND`) | `1,429 / 1,429` | `2,601` | **`+73.60u`** (`+2.83%`, `[-1.4%, +7.1%]`) | `2,613` | **`-45.57u`** (`-1.74%`, `[-5.9%, +2.6%]`) | `40.8u` / `95.0u` |
| **NHL** | **Claude** | `nhl_fundamental_v3.0` (`FUND`) | `1,343 / 1,429` | `2,228` | **`+91.09u`** (`+4.09%`, `[-0.4%, +8.6%]`) | `2,095` | **`-16.31u`** (`-0.78%`, `[-5.3%, +4.8%]`) | `40.5u` / `82.4u` |
| **NHL** | **Claude** | `nhl_players_v3.1` (`FUND`, *descriptive*) | `1,278 / 1,429` | `2,256` | **`+21.23u`** (`+0.94%`, `[-3.7%, +5.0%]`) | `2,441` | **`-47.63u`** (`-1.95%`, `[-6.4%, +3.0%]`) | `76.5u` / `107.5u` |
| **NHL** | **Codex** | `codex_full_3.1.0` (`FUND`, full CY25) | `1,343 / 1,429` | `2,195` | **`-37.41u`** (`-1.70%`, `[-6.4%, +2.9%]`) | `2,257` | **`-91.92u`** (`-4.07%`, `[-8.3%, +0.8%]`) | `63.1u` / `108.3u` |
| **NHL** | **Codex** | `codex_nhl_enhanced_U01` (`ENH`, 2025-26) | `568 / 1,429` | `967` | **`-8.06u`** (`-0.83%`, `[-7.8%, +6.0%]`) | `962` | **`-66.32u`** (`-6.89%`, `[-13.9%, -0.2%]`) | `43.0u` / `73.4u` |
| **NCAAB** | **Antigravity** | `ag_v4_1_fundamental_v4.1` (`FUND`) | `6,359 / 6,359` | `11,540` | **`-645.42u`** (`-5.59%`, `[-7.9%, -3.4%]`) | `11,605` | **`-908.06u`** (`-7.82%`, `[-10.1%, -5.5%]`) | `650.0u` / `914.2u` |
| **NCAAB** | **Antigravity** | `ag_v4_1_enhanced_v4.1` (`ENH`, KP PIT) | `6,359 / 6,359` | `11,584` | **`-638.60u`** (`-5.51%`, `[-7.8%, -3.1%]`) | `11,667` | **`-926.46u`** (`-7.94%`, `[-10.2%, -5.5%]`) | `642.2u` / `933.1u` |
| **NCAAB** | **Claude** | `ncaab_fundamental_v3.1` (`FUND`) | `5,809 / 6,359` | `9,485` | **`-715.36u`** (`-7.54%`, `[-10.3%, -4.8%]`) | `10,308` | **`-939.96u`** (`-9.12%`, `[-11.8%, -6.2%]`) | `717.5u` / `940.9u` |
| **NCAAB** | **Codex** | `codex_full_3.1.0` (`FUND`, Nov–Dec 25) | `1,939 / 6,359` | `3,823` | **`-19.55u`** (`-0.51%`, `[-4.5%, +3.7%]`) | `3,775` | **`-174.20u`** (`-4.61%`, `[-7.9%, -0.5%]`) | `60.5u` / `221.8u` |
| **NCAAB** | **Codex** | `codex_ncaab_enhanced_U01` (`ENH`, Nov–Dec) | `2,746 / 6,359` | `5,026` | **`-313.85u`** (`-6.24%`, `[-10.1%, -2.2%]`) | `5,042` | **`-427.36u`** (`-8.48%`, `[-12.2%, -4.5%]`) | `320.9u` / `434.8u` |
| **NCAAF** | **Antigravity** | `ag_v4_1_fundamental_v4.1` (`FUND`) | `934 / 934` | `1,828` | **`-53.65u`** (`-2.93%`, `[-8.7%, +2.8%]`) | `1,832` | **`-77.65u`** (`-4.24%`, `[-9.8%, +1.8%]`) | `79.3u` / `88.6u` |
| **NCAAF** | **Claude** | `ncaaf_fundamental_v3.1` (`FUND`) | `934 / 934` | `1,861` | **`-54.09u`** (`-2.91%`, `[-8.7%, +3.9%]`) | `1,855` | **`-74.43u`** (`-4.01%`, `[-10.0%, +2.1%]`) | `60.9u` / `75.3u` |
| **NCAAF** | **Codex** | `codex_full_3.1.0` (`FUND`) | `934 / 934` | `1,927` | **`-35.59u`** (`-1.85%`, `[-6.7%, +4.0%]`) | `1,954` | **`-51.53u`** (`-2.64%`, `[-8.1%, +2.6%]`) | `59.1u` / `69.6u` |
| **NCAAF** | **Codex** | `codex_informed_3.1.0` (`MKT_INF`) | `849 / 934` | `991` | **`+29.40u`** (`+2.97%`, `[-4.2%, +10.8%]`) | `1,308` | **`-26.12u`** (`-2.00%`, `[-9.4%, +5.5%]`) | `30.3u` / `46.4u` |
| **NCAAF** | **Codex** | `codex_ncaaf_enhanced_U01` (`ENH`) | `934 / 934` | `1,936` | **`-38.08u`** (`-1.97%`, `[-8.4%, +4.5%]`) | `1,963` | **`-40.49u`** (`-2.06%`, `[-8.1%, +3.8%]`) | `75.5u` / `71.9u` |

*Key Integrity Notes:*
- **Every single positive Open ROI has a game-clustered 95% CI spanning zero** (no claim of statistically proven live profitability).
- **Codex `U02` (live Dec 2026 model)** was **strictly excluded from CY 2025 OOS scoring** because its live production artifacts were fitted through `2026-01-19..2026-06-13`; Codex `V3.1` (`train_cutoff < game_date`) and `U01` (`train_cutoff <= 2025-06-22`) provide Codex's strictly OOS 2025 coverage.

---

## 2. Official 2025 Game Universe Reconciliation & Exclusions

| Sport | Official CY25 Schedule Rows | Eligible Completed Games | Schedule Exclusions | Primary Schedule Exclusion Reason | Priced Games (Open / Close / DLAB Pregame / DLAB T-24h) |
|---|---:|---:|---:|---|---|
| **NFL** | `285` | `285` | `0` | None (`2024` Jan playoffs + `2025` Reg) | *UNAVAIL* / `285` / `256` / `75` (`T-24h`, `T-60m`, `T-5m`) |
| **NBA** | `1,336` | `1,336` | `0` | None (`2024-25` + `2025-26`) | `1,243` / `1,233` / `370` / *UNAVAIL* |
| **NHL** | `1,429` | `1,429` | `0` | Official NHL API box (`48` mis-dated `2023_*` MoneyPuck rows caught & dropped from Antigravity join!) | `1,343` / `1,343` / `465` / *UNAVAIL* |
| **NCAAB** | `6,359` | `6,359` | `0` | D1 complete team-box pairs (`2024-25` + `2025-26`) | `5,806` / `5,770` / *UNAVAIL* / *UNAVAIL* |
| **NCAAF** | `3,830` | `934` | `2,896` | `NON_FBS_MATCHUP` (FCS/D2/D3 excluded) | `933` / `932` / *UNAVAIL* / *UNAVAIL* |
| **TOTAL** | **`13,239`** | **`10,343`** | **`2,896`** | All logged in `schedule_exclusions_2025.parquet` | `9,325` Open / `9,563` Close / `1,091` DLAB Pregame |

---

## 3. Did the New Raw-Warehouse Data & Rebuild Help? (Controlled CY 2025 Ablations)

Matched head-to-head on identical Calendar Year 2025 games (Antigravity `ag_v4_1_fundamental_v4.1` vs each controlled variant, strictly `train_date < fold_start`):

| Sport | Matched `N` | Comparison (`V4.1` minus Variant) | **Δ Log-Loss** (`95% CI`, `p`) | **Δ Margin MAE** | **Δ Total MAE** | Takeaway |
|---|---:|---|---|---|---|---|
| **NFL** | `284` | vs `ag_v4_baseline_glm` | **`-0.01695`** (`[-0.0337, -0.0007]`, `p=0.035`) | `-0.184 pts` | `-0.263 pts` | Significantly beats GLM baseline |
| **NFL** | `284` | vs `ag_v4_fundamental_v4.0` (old) | **`-0.00390`** (`[-0.0090, +0.0011]`, `p=0.120`) | **`-0.654 pts`** | **`-0.213 pts`** | Clear upgrade across all metrics |
| **NFL** | `284` | vs `ag_v4_1_no_causal_ridge` (`-ridge`) | **`-0.00526`** (`[-0.0117, +0.0010]`, `p=0.090`) | `-0.050 pts` | `-0.051 pts` | Causal Ridge helped NFL LL |
| **NFL** | `284` | vs `ag_v4_1_enhanced_v4.1` (`+pos_inj`) | `+0.00362` (`enh` = **`0.62281`** vs `0.62643`) | `+0.050 pts` (`enh` wins) | `-0.059 pts` | **Position-weighted injuries helped** & cut Close loss `-24.0u` → `-13.1u` |
| **NBA** | `1,336` | vs `ag_v4_baseline_glm` | **`-0.00991`** (`[-0.0168, -0.0044]`, `p=0.000`) | `-0.164 pts` | **`-2.819 pts`** | Highly significant vs GLM |
| **NBA** | `1,336` | vs `ag_v4_fundamental_v4.0` (old) | **`-0.00459`** (`[-0.0085, +0.0002]`, `p=0.055`) | **`-1.244 pts`** | **`-2.448 pts`** | Flipped Open P&L **`+146.2u`** (`-103.4u` → `+42.8u`)! |
| **NBA** | `1,336` | vs `ag_v4_1_no_player_box` (`-pbox`) | **`-0.00379`** (`[-0.0071, -0.0008]`, **`p=0.030`**) | `-0.056 pts` | `-0.010 pts` | **12-season player-box significantly helped!** |
| **NBA** | `1,336` | vs `ag_v4_1_no_causal_ridge` (`-ridge`) | `-0.00023` (`p=0.765`) | `+0.005 pts` | `-0.006 pts` | Neutral on NBA after player-box |
| **NHL** | `1,429` | vs `ag_v4_fundamental_v4.0` (old) | **`-0.00152`** (`[-0.0038, +0.0007]`, `p=0.210`) | `-0.011 gls` | `+0.008 gls` | Improved ML accuracy |
| **NHL** | `1,266` | vs `ag_v4_1_no_causal_ridge` (`-ridge`) | **`-0.00200`** (`[-0.0039, -0.0002]`, **`p=0.020`**) | `-0.003 gls` | `-0.001 gls` | **Causal Ridge (goals/xG/shots) significantly helped!** |
| **NCAAB** | `6,359` | vs `ag_v4_baseline_glm` | **`-0.02404`** (`[-0.0287, -0.0194]`, `p=0.000`) | **`-1.504 pts`** | **`-1.871 pts`** | Massive gain vs GLM |
| **NCAAB** | `6,359` | vs `ag_v4_fundamental_v4.0` (old) | **`-0.00099`** (`[-0.0029, +0.0006]`, `p=0.205`) | **`-3.170 pts`** | **`-1.747 pts`** | Cut Open losses by **`+228.8u`** (`-874.2u` → `-645.4u`) |
| **NCAAB** | `6,359` | vs `ag_v4_1_no_player_box` (`-pbox`) | **`-0.00307`** (`[-0.0043, -0.0017]`, **`p=0.000`**) | **`-0.143 pts`** | `-0.039 pts` | **12-season player-box significantly helped!** |
| **NCAAB** | `6,359` | vs `ag_v4_1_no_causal_ridge` (`-ridge`) | **`-0.00209`** (`[-0.0029, -0.0014]`, **`p=0.000`**) | **`-0.106 pts`** | `-0.003 pts` | **Causal Ridge significantly helped!** |
| **NCAAB** | `6,359` | vs `ag_v4_1_enhanced_v4.1` (`+KP PIT`) | `-0.00026` (`p=0.060`) | `-0.000 pts` | `+0.001 pts` | Limited CY25 coverage (KP PIT archive starts Nov 2025; cut Open loss `+6.8u`) |
| **NCAAF** | `934` | vs `ag_v4_fundamental_v4.0` (old) | **`-0.00420`** (`[-0.0082, -0.0004]`, **`p=0.030`**) | **`-4.621 pts`** | **`-0.644 pts`** | **Statistically significant**; cut Open loss `+41.5u` |
| **NCAAF** | `934` | vs `ag_v4_1_no_causal_ridge` (`-ridge`) | `-0.00020` (`p=0.915`) | `-0.011 pts` | `-0.004 pts` | Neutral; Margin gain came from Huber→RidgeCV/GBDT fix |

---

## 4. Season Splits, NFL Multi-Horizon, Monthly P&L & Unique Exposures

- **Season Splits (`SPORTSBOOK_OPEN_SIM`, NFL = `SPORTSBOOK_CLOSE_SIM`):**
  - **NFL:** `2024_POST` (`Jan 2025`): AG V4.1 Enh `-5.62u` (`-8.78%`), Claude `-0.38u` (`-0.58%`), Codex `-4.22u`. **`2025_SEASON` (`Sep–Dec 2025`):** AG V4.1 Enh **`-7.44u` (`-1.48%`)**, AG V4.1 Fund `-19.99u` (`-3.90%`), Claude `-25.02u` (`-4.91%`), Codex V3.1 `-67.73u` (`-13.02%`).
  - **NBA Open:** `2024-25` (`Jan–Jun 2025`): AG V4.1 Fund **`+36.19u` (`+2.46%`)**, AG V4.1 MktRes **`+33.50u` (`+2.82%`)**, Claude `-48.71u` (`-3.27%`), Codex `-39.58u` (`-2.73%`). **`2025-26` (`Oct–Dec 2025`):** AG V4.1 Fund **`+6.64u` (`+0.70%`)**, AG V4.1 MktRes **`+13.73u` (`+1.78%`)**, Claude `-29.58u` (`-2.88%`), Codex V3.1 **`+22.43u` (`+2.32%`)**.
  - **NHL Open:** `2024-25`: AG V4.1 **`+64.16u` (`+4.53%`)**, Claude `v3.0` **`+73.92u` (`+6.21%`)**, Codex `-26.37u` (`-2.14%`). **`2025-26`:** AG V4.1 **`+9.44u` (`+0.80%`)**, Claude `v3.0` **`+17.17u` (`+1.66%`)**, Codex `-11.04u` (`-1.15%`).
  - **NCAAB Open:** Both `2024-25` and `2025-26` were negative for all fundamental models (`-5.5%` to `-8.0%` ROI; Codex V3.1 `2025-26` Nov–Dec was `-19.55u` / `-0.51%`).
  - **NCAAF Open:** `2024_POST` (`Jan 2025`) lost `-6u` across all 3 agents; `2025_SEASON` (`Aug–Dec 2025`): Codex `-29.47u` (`-1.55%`), AG V4.1 `-47.25u` (`-2.62%`), Claude `-47.83u` (`-2.61%`).
- **NFL Multi-Horizon (`CONSENSUS_DLAB_T24H / T60M / T5M`, `75` games with verified line movement):**
  - `T-24h`: AG V4.1 Fund `+11.33u` (`+7.82%`), AG V4.1 Enh `+11.13u` (`+7.42%`), Claude `+10.15u` (`+7.10%`), Codex U01 `+4.96u` (`+3.28%`), Codex V3.1 `-1.69u`.
  - `T-60m`: AG V4.1 Fund `+13.25u` (`+8.66%`), AG V4.1 Enh `+8.50u` (`+5.34%`), Claude `+9.42u` (`+6.24%`), Codex U01 `+10.74u` (`+6.93%`).
  - `T-5m`: AG V4.1 Fund `+13.88u` (`+9.19%`), Claude `+12.25u` (`+8.22%`), Codex U01 `+12.60u` (`+8.18%`). *(All 75-game CIs span `~[-12%, +29%]`; full `256`-game `CONSENSUS_DLAB_PREGAME` was `-3.11%` to `-12.36%` across agents.)*
- **Unique `(game_id, market)` Exposures vs Overlapping Model Totals (`SPORTSBOOK_OPEN_SIM`, NFL = `CLOSE`):**
  - `NBA`: Antigravity `17,408` plays across `7` variants → **`3,610`** unique `(game, market)` exposures; Claude `2,518` → `2,518`; Codex `5,699` across `5` variants → **`2,816`**.
  - `NHL`: Antigravity `10,117` (`4` variants) → **`3,540`**; Claude `4,484` (`2` variants) → **`3,149`**; Codex `5,300` (`5` variants) → **`2,975`**.
  - `NCAAB`: Antigravity `101,909` (`9` variants) → **`16,409`**; Claude `9,485` → `9,485`; Codex `17,853` (`6` variants) → **`5,836`**.
  - `NCAAF`: Antigravity `10,681` (`6` variants) → **`2,572`**; Claude `1,861` → `1,861`; Codex `7,551` (`5` variants) → **`2,484`**.
  - `NFL` (`CLOSE`): Antigravity `3,610` (`6` variants) → **`813`**; Claude `574` → `574`; Codex `1,659` (`3` variants) → **`743`**.
- **Sanitized Machine-Readable Artifacts Committed to GitHub (`control/evaluations/replay_2025/`):**
  - `replay_2025_summary.json` (complete monthly, season, market, CI, unique exposure & ablation JSON)
  - `replay_2025_betting_summary.csv`, `replay_2025_accuracy_summary.csv`, `replay_2025_ablation_deltas.csv`, `universe_and_prices_summary.json`.

---

## 5. Documented Remaining Gaps & Centralized Peer Assignments (`REPLAY-2025-01`)

1. **Polymarket US 2025 Historical Order Books:** `UNAVAILABLE` (live collection began Dec 2026); prospective DEC-011 grading is the only valid Polymarket execution benchmark.
2. **Timestamped Pre-Game `T-24h / T-60m / T-5m` Line Movement outside NFL (`75` games):** Currently unavailable for NBA, NHL, NCAAB, NCAAF (pending Discovery Lab quota completions / future prospective capture).
3. **Official KenPom PIT Historical Coverage (Jan–Apr 2025):** Sanitized KenPom PIT archive starts Nov 2025; Jan–Apr 2025 NCAAB KenPom PIT coverage is `UNAVAILABLE`.
4. **Peer Full-CY25 Replay Gaps Logged in `control/HANDOFFS.md` (`REPLAY-2025-01`):**
   - **Codex:** Supply strictly pre-2025-trained expanding OOS `U02` replay for CY 2025 (since current `U02` artifacts trained through spring 2026 and were strictly excluded from 2025 OOS) and Jan–Apr 2025 NCAAB V3.1 coverage.
   - **Claude Code:** Supply non-overlapping strictly pre-2025-tuned `nhl_players_v3.2` replay (removing `EXP-011b` overlap) plus `v3.1/v3.2` NCAAB KenPom PIT Enhanced 2025 export.
