# SportsDataIO Discovery Lab v2 — Hardening, PIT Forensics, Reconciliation & Matched Chronological Benchmark Report

**Verification Timestamp (UTC):** `2026-12-22T22:52:00Z`  
**Active Immutable Release:** `dlab_v2_20261222T224947Z_827895` (`27` datasets · `432,418` rows · `objects/sha256/` `0440` + atomic `normalized/` symlinks)  
**Independent `quant-lab` Verification:** `verify_discovery_release()` **`ok: true` (`27/27` datasets, `0` errors)** — verified SHA-256 hashes, row counts, symlinks, zero outcome columns in pregame/reference/projection files, and zero post-start ticks in pregame odds/line movement.  
**Regression Tests:** `18/18` PASS (`tests/test_discovery_lab_ingest.py`, `tests/test_sportsdataio_isolated.py`, `tests/test_raw_data_warehouse.py`).  
**Safety Check:** Scrambled trial (`/etc/polymarket-quant-sportsdataio.env`, `/opt/quant-lab-v2/data/sportsdataio_trial/` `0700 root:root`), live trading (`POLYMARKET_LIVE_TRADING=0`), and all live paper/prospective services remain completely untouched.

---

## 1. Empirical Historical Projection Point-in-Time (PIT) Forensics (Requirement 3)

**Verdict:** **NONE of the three historical Discovery Lab projection tables (`NFL`, `NBA`, `NHL`) can be certified as `PIT_VERIFIED_PREGAME` for confirmatory backtesting.** All three are classified **`VENDOR_DERIVED_UNVERIFIED_PIT` (`confirmatory_backtest_eligible: false`)** and **automatically blocked** by `load_discovery_lab_parquet()` unless `allow_unverified_pit=True` is explicitly passed for exploratory work.

| Sport | Rows Audited | Publication Timestamp (`Updated`/`Created`) | Empirical Forensic Proof Against `78.0M`-Row Warehouse Actuals | Post-Hoc Contamination Verdict | Confirmatory Backtest Eligibility |
|---|---:|---|---|---|---|
| **NBA (`2025–26`)** | `28,824` (`20,282` joined to `sdv_espn_player_box`) | **ABSENT (`0` timestamp fields)** | `Started` matches actual starters **`99.97%` (`20,275/20,282`)**, with **`0` predicted starters who were DNP (`0/7,827`)** and `sum(Started)==5` in `1,639/1,640` team-games! Yet in-game injuries (`N=68` starters playing `<=10m`) keep median `proj_min = 26.5m` vs `act_min = 7.0m` (`corr_min=0.7783` non-zero, `MAE=4.46m`; `95` DNPs still projected `>=15m`). | **`Started` is post-hoc / tipoff-lock contaminated (`99.97%` exact) and physically STRIPPED.** `Minutes`/`Points` are pre-tipoff forecasts (not box-score overwrites), but exact horizon (`T-24h` vs `T-5m`) is **UNVERIFIABLE**. | **EXCLUDED (`False`)** — Exploratory only |
| **NFL (`2025`)** | `14,659` (`645` QB REG joined to `nflverse`) | **ABSENT (`0` timestamp fields)** | `corr(proj_pass_yds, actual) = 0.7437`, `MAE = 51.61 yds`, `0` exact matches. Joe Burrow Wk 2 (`284.8` proj) vs Jake Browning (`8.6` proj, 241 actual after Burrow's in-game injury) proves **no post-game stat overwrite** (`19/547` projected QBs threw `0` att; `28/537` actual QBs projected `<50` yds). `Started` is an active-roster flag (`2–3` QBs/team-week) and is **STRIPPED**. | No post-game overwrite, but **ZERO publication timestamp** to verify `T-24h` vs `T-5m` cutoff. | **EXCLUDED (`False`)** — Exploratory only |
| **NHL (`2025–26`)** | `59,714` (`728` single-site meetings vs MoneyPuck `2025`) | **ABSENT (`0` timestamp fields)** | Projected starting goalies (`GoaltendingMinutes > 0`) match actual starting goalies **`95.05%` (`692/728`)** with real missed late swaps (e.g., Markstrom projected vs Allen actual; Wedgewood vs Blackwood; Askarov vs Nedeljkovic). `Started` is `0` on `100%` of goalies and is **STRIPPED**. | Genuine pre-puck-drop projections (~95–96% goalie accuracy), but **ZERO publication timestamp** to prove availability horizon. | **EXCLUDED (`False`)** — Exploratory only |

---

## 2. Physical Separation of Outcomes & Post-Start Odds Quarantine (Requirement 4)

The legacy v1 flat `parquet/` directory (which stored `home_score`, `away_score`, and `status` inside `game_odds.parquet`) has been **removed** and replaced with strictly separated, immutable content-addressed tables:
- **`normalized/odds_pregame/*/pregame_odds.parquet` & `pregame_odds_line_movement.parquet` (`MARKET_PRICE_PREGAME`):** ZERO outcome/score/status columns (verified by `_assert_zero_leakage_dataframe()` & `verify`), strictly filtered to `minutes_before_start > 0` (`updated_utc < date_time_utc`).
- **`normalized/outcomes/*/settlement_outcomes.parquet` (`SETTLEMENT_OUTCOME`):** Physically isolated directory for final scores/statuses; blocked from feature loaders unless `allow_outcomes=True`.
- **`normalized/outcomes/*/poststart_odds.parquet` (`QUARANTINED_POSTSTART`):** Automatically caught and quarantined **`135` post-start odds rows** across 4 sports (`108` NCAAB, `23` NCAAF, `3` NBA, `1` NHL, `0` NFL) that previously sat mixed inside v1 `game_odds.parquet`.
- **`normalized/reference/*/games_schedule.parquet` (`SCHEDULE_VENUE`):** Stripped of BOTH final scores AND market-price columns.
- **`normalized/reference/*/team_season_stats.parquet` & `player_season_stats.parquet` (`RAW_BOX_STATS`):** Tagged `pit_status="SEASON_AGGREGATE_END_OF_SEASON"`, `confirmatory_backtest_eligible=False` to block end-of-season aggregate leakage.

---

## 3. Immutable Versioning, Complete-Manifest Preservation, Rollback & 5-Sport Line Movement (Requirements 2 & 5)

- **Storage Layout:** `objects/sha256/<ab>/<sha256>.parquet` (`0440`) + immutable `manifests/releases/<release_id>.json` (`0440`) + atomic `manifests/active_manifest.json` & root `manifest.json` symlinks + atomic `normalized/` symlinks.
- **Complete-Manifest Preservation & Failure Gate:** Unchanged prior datasets are preserved verbatim across quota-resumed runs; any fatal fetch error (non-403) or row-count shrink blocks promotion and preserves the last known good release. `rollback --release-id` atomically restores any prior immutable release.
- **5-Sport Line Movement Status (Auto-Resuming Twice Daily `00:15` & `23:00 UTC` via `/etc/cron.d/quant-v2-discovery-lab-resume`):**
  - **NFL (`2025`):** **SUPPORTED (`75/285` unique games cached = `286,987` strictly pregame ticks, `0` post-start)** — remaining `210` unique games prioritized (postseason first) and auto-resuming.
  - **NBA (`2025–26`):** **SUPPORTED (`~495` ticks/game verified)** — queued automatically after remaining `54` core projection/odds dates complete (`1,239` unique games prioritized).
  - **NHL (`2025–26`):** **SUPPORTED (`~531` ticks/game verified)** — queued automatically after remaining `81` core projection/odds dates complete (`1,313` unique games prioritized).
  - **NCAAB (`2025–26`):** **SUPPORTED (`~86` ticks/game verified)** — queued automatically after `3` remaining bulk reference endpoints complete (`5,557` priced unique games prioritized).
  - **NCAAF (`2025`):** **UNSUPPORTED (`single_closing_tick_only_verified_11_of_11`)** — empirical probe across Weeks 1, 5, 10, and Bowls proved `GameOddsLineMovement` returns only `1` closing tick per game (identical to `GameOddsByWeek`, occasionally `+2s` post-start like `gid=15682`), so quota is not wasted on redundant 1-tick duplicates.

---

## 4. Five-Sport Game, Odds, Postseason & Duplicate Reconciliation (Requirement 6)

| Sport | Season | Sched Unique Games | Outcomes Unique (`Final`) | Reg / Postseason | Pregame Odds Games (`% of Final`) | Missing Final Odds | Post-Start Quarantined | Min / Med Mins Before Start | LM Games (`Ticks`) | Dup Sched / Out Keys | Raw Warehouse Ref Games |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **NFL** | `2025` | `272` | `285` (`285`) | `272` / **`13`** | `285` (**`100.0%`**) | `0` | `0` | `0.02m` / `0.30m` | `75` (`286,987`) | `0` / `0` | `nflverse_schedules` (`285`) |
| **NBA** | `2026` | `1,239` | `1,239` (`1,230`) | `1,239` / `0` *(REG endpoint)* | `788` (`63.9%`, resuming) | `444` *(quota pending)* | `3` | `0.02m` / `0.23m` | `0` *(queued)* | `0` / `0` | `sdv_espn_schedules` (`1,330` incl. playoffs) |
| **NHL** | `2026` | `1,313` | `1,313` (`1,312`) | `1,313` / `0` *(REG endpoint)* | `635` (`48.32%`, resuming) | `678` *(quota pending)* | `1` | `0.02m` / `0.23m` | `0` *(queued)* | `0` / `0` | `sdv_nhl_pbp` (`1,394` incl. playoffs) |
| **NCAAB** | `2026` | `6,516` | `6,516` (`6,192`) | `6,516` / `0` | `5,557` (`89.53%`) | `648` *(non-D1/unpriced + 108 poststart)* | `108` | `0.02m` / `0.28m` | `0` *(queued)* | `0` / `0` | `sdv_espn_schedules` (`6,318`) |
| **NCAAF** | `2025` | `893` | `939` (`934`) | `893` / **`46`** | `911` (**`97.54%`**) | `23` *(exact 1:1 with 23 quarantined)* | `23` | `0.02m` / `0.28m` | `0` *(1-tick only)* | `0` / `0` | `cfbd_games` (`3,830` incl. FCS/D2/D3) |

---

## 5. Matched Chronological Benchmark Comparisons (Requirement 9)

### A. CONFIRMATORY (`PIT_VERIFIED_PREGAME`): NFL `2025` 7-Horizon Benchmark (`N = 74` matched non-tie games)
Exact pregame Consensus moneyline & spread snapshots from `pregame_odds_line_movement` compared head-to-head against frozen `prod_antigravity (nfl_v6)` (**LL `0.63792`**, Brier `0.22160`, Margin MAE `8.586`):

| Pregame Horizon | Market Log-Loss | Market Brier | Market Spread MAE | `AG (nfl_v6) - Horizon` LL (`95%` Boot CI) | Interpretation |
|---|---:|---:|---:|---:|---|
| **`open_first_tick`** | `0.65765` | `0.23363` | `8.736` | **`-0.01972`** `[-0.08703, +0.05004]` | AG improves on stale months-early opening line (CI spans zero on `N=74`) |
| **`T-24h`** | **`0.61871`** | `0.21418` | `8.061` | `+0.01921` `[-0.01822, +0.05910]` | Market Consensus absorbs injury/practice news by `T-24h` and beats `nfl_v6` |
| **`T-6h`** | `0.62119` | `0.21522` | `8.122` | `+0.01673` `[-0.02058, +0.05650]` | `nfl_v6` trails `T-6h` Consensus |
| **`T-1h`** | `0.62372` | `0.21654` | `8.135` | `+0.01420` `[-0.02307, +0.05447]` | `nfl_v6` trails `T-1h` Consensus |
| **`T-15m`** | `0.62295` | `0.21649` | `8.196` | `+0.01497` `[-0.02327, +0.05483]` | `nfl_v6` trails `T-15m` Consensus |
| **`T-5m`** | `0.62375` | `0.21684` | `8.223` | `+0.01417` `[-0.02403, +0.05437]` | `nfl_v6` trails `T-5m` Consensus |
| **`close_last_pregame`** | `0.62542` | `0.21752` | `8.203` | `+0.01251` `[-0.02543, +0.05275]` | `nfl_v6` trails Closing Consensus |

### B. EXPLORATORY ONLY (`UNVERIFIABLE_HISTORICAL_PIT` — EXCLUDED from Confirmatory Claims)
Whole-date expanding chronological OOF logistic ablations on identical `2025–26` games (warmup `150` games; `Started` column stripped):
- **NBA `2025–26` (`N_oof = 664`):** `AG (nba_v8)` = `0.60286` | `SDIO-Proj-Pts-Diff-Only` = `0.65558` | `AG + SDIO-Proj` = `0.60261` (`-0.00025` `[-0.00626, +0.00615]` vs AG) | Matched `Close` = `0.58529` (`AG+SDIO` is **`+0.01733` `[+0.00540, +0.02987]` worse than Close**). Naive team projected-point sums add essentially zero; player-level minutes × player-impact modeling is required.
- **NHL `2025–26` (`N_oof = 511`):** `AG (nhl_v8)` = `0.69891` | `SDIO-Goalie-Only` = `0.69344` | `AG + SDIO-Goalie` = `0.69372` (**`-0.00519`** `[-0.01731, +0.00658]` vs AG) | Matched `Close` = `0.69292` (`+0.00081` `[-0.01054, +0.01164]` vs Close). Strong exploratory signal justifying **prospective timestamped starting-goalie collection** (`RD07` / `DL01`).
