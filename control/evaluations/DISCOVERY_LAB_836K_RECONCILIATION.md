# Discovery Lab 836,190-Row Reconciliation & Price-Only Bridge Audit (`REBUILD-2526-01-AG`)

- **Audit UTC:** `2026-12-24T17:46:38Z`
- **Active Release:** `dlab_v2_20261224T001533Z_899705`
- **Original DEC-018 Baseline:** `422,126` rows across `18` datasets
- **Current Verified Release:** `836,190` rows across `32` datasets (`+414,064` rows, `+14` datasets)
- **Safety / Isolation:** `POLYMARKET_LIVE_TRADING=0`; zero game-level rows published; `sportsdataio_trial/` completely excluded; settlement outcomes physically separated from pregame prices.

---

## 1. Original DEC-018 vs. Current 836,190-Row Release Reconciliation

| Sport | Original DEC-018 Rows | Current Release Rows | Delta Rows | Datasets | Key Additions & Status |
|---|---:|---:|---:|---:|---|
| **NFL** | 301,646+ | 610,851 | +309,205 | 6 | `pregame_odds_line_movement` expanded to `595,575` rows (`186` games, `2025-09-05..2026-02-08`), `pregame_odds` (`285`), `player_game_projections` (`14,659`, unverified PIT), `settlement_outcomes` (`285`), `games_schedule` (`272`), `stadiums` (`60`). |
| **NBA** | 29,615+ | 64,827 | +35,212 | 6 | `player_game_projections` (`43,316`, `1,230` games, unverified PIT), `pregame_odds_line_movement` (`17,799`, `9` games), `pregame_odds` (`1,231`, `2025-10-21..2026-04-13`), `games_schedule` (`1,239`), `settlement_outcomes` (`1,239`), `poststart_odds` (`3` quarantined). |
| **NHL** | 60,350+ | 108,411 | +48,061 | 5 | `player_game_projections` (`104,563`, `1,228` games, unverified PIT), `pregame_odds` (`1,221`, `2025-10-07..2026-04-05`), `games_schedule` (`1,313`), `settlement_outcomes` (`1,313`), `poststart_odds` (`1` quarantined). |
| **NCAAB** | 12,181+ | 35,708 | +23,527 | 8 | `pregame_odds` (`5,557`, `2025-11-03..2026-03-15`), `pregame_odds_line_movement` (`10,479`, `135` games), `games_schedule` (`6,516`), `settlement_outcomes` (`6,516`), `player_season_stats` (`5,164`), `team_season_stats` (`724`), `stadiums` (`648`), `poststart_odds` (`108` quarantined). |
| **NCAAF** | 14,026+ | 16,393 | +2,367 | 7 | `player_season_stats` (`12,862`), `pregame_odds` (`911`, `2025-08-23..2026-01-20`), `settlement_outcomes` (`939`), `games_schedule` (`893`), `stadiums` (`246`), `team_season_stats` (`230`), `poststart_odds` (`23` quarantined). |
| **Total** | **422,126** | **836,190** | **+414,064** | **32** | **100% row-for-row reconciled against `manifests/active_manifest.json`** |

---

## 2. Complete 32-Dataset Inventory (`dlab_v2_20261224T001533Z_899705`)

| Sport | Dataset | Rows | Unique Games | Date Range (UTC) | Data Class | Model Consumption Policy |
|---|---|---:|---:|---|---|---|
| NBA | `games_schedule` | 1,239 | 1,239 | 2025-10-21..2026-04-12 | `SCHEDULE_VENUE` | Schedule/start verification |
| NBA | `player_game_projections` | 43,316 | 1,230 | 2025-10-21..2026-04-12 | `VENDOR_DERIVED_UNVERIFIED_PIT` | **EXCLUDED** from confirmatory models (unverified pregame revision timestamp) |
| NBA | `poststart_odds` | 3 | 3 | 2025-10-23..2026-01-29 | `QUARANTINED_POSTSTART` | **QUARANTINED** (excluded from all pregame evaluation) |
| NBA | `pregame_odds` | 1,231 | 1,231 | 2025-10-21..2026-04-13 | `MARKET_PRICE_PREGAME` | Exported via price-only `dlab_bridge` (2025 & 2026) |
| NBA | `pregame_odds_line_movement` | 17,799 | 9 | 2025-10-21..2025-10-23 | `MARKET_PRICE_PREGAME` | Exported via `dlab_bridge` (2025 multi-horizon subset only) |
| NBA | `settlement_outcomes` | 1,239 | 1,239 | 2025-10-21..2026-04-13 | `SETTLEMENT_OUTCOME` | Physically separated; NEVER exposed in price exports |
| NCAAB | `games_schedule` | 6,516 | 6,516 | 2025-11-03..2026-03-15 | `SCHEDULE_VENUE` | Schedule/start verification |
| NCAAB | `player_season_stats` | 5,164 | 0 | Season aggregate | `RAW_BOX_STATS` | Excluded from historical in-season backtests (season-end aggregate) |
| NCAAB | `poststart_odds` | 108 | 108 | 2025-11-07..2026-03-15 | `QUARANTINED_POSTSTART` | **QUARANTINED** |
| NCAAB | `pregame_odds` | 5,557 | 5,557 | 2025-11-03..2026-03-15 | `MARKET_PRICE_PREGAME` | Exported via price-only `dlab_bridge` (2025 & 2026) |
| NCAAB | `pregame_odds_line_movement` | 10,479 | 135 | 2025-11-03..2025-11-06 | `MARKET_PRICE_PREGAME` | Exported via `dlab_bridge` (2025 multi-horizon subset only) |
| NCAAB | `settlement_outcomes` | 6,516 | 6,516 | 2025-11-03..2026-03-15 | `SETTLEMENT_OUTCOME` | Physically separated |
| NCAAB | `stadiums` | 648 | 0 | Static | `SCHEDULE_VENUE` | Venue metadata |
| NCAAB | `team_season_stats` | 724 | 0 | Season aggregate | `RAW_BOX_STATS` | Excluded from historical in-season backtests (season-end aggregate) |
| NCAAF | `games_schedule` | 893 | 893 | 2025-08-23..2025-12-13 | `SCHEDULE_VENUE` | Schedule/start verification |
| NCAAF | `player_season_stats` | 12,862 | 0 | Season aggregate | `RAW_BOX_STATS` | Excluded from historical in-season backtests (season-end aggregate) |
| NCAAF | `poststart_odds` | 23 | 23 | 2025-09-07..2025-11-08 | `QUARANTINED_POSTSTART` | **QUARANTINED** |
| NCAAF | `pregame_odds` | 911 | 911 | 2025-08-23..2026-01-20 | `MARKET_PRICE_PREGAME` | Exported via price-only `dlab_bridge` (2025 & 2026) |
| NCAAF | `settlement_outcomes` | 939 | 939 | 2025-08-23..2026-01-20 | `SETTLEMENT_OUTCOME` | Physically separated |
| NCAAF | `stadiums` | 246 | 0 | Static | `SCHEDULE_VENUE` | Venue metadata |
| NCAAF | `team_season_stats` | 230 | 0 | Season aggregate | `RAW_BOX_STATS` | Excluded from historical in-season backtests |
| NFL | `games_schedule` | 272 | 272 | 2025 regular season | `SCHEDULE_VENUE` | Schedule/start verification |
| NFL | `player_game_projections` | 14,659 | 285 | 2025-26 season | `VENDOR_DERIVED_UNVERIFIED_PIT` | **EXCLUDED** from confirmatory models (unverified PIT) |
| NFL | `pregame_odds` | 285 | 285 | 2025-09-05..2026-02-08 | `MARKET_PRICE_PREGAME` | Exported via price-only `dlab_bridge` (2025 & 2026) |
| NFL | `pregame_odds_line_movement` | 595,575 | 186 | 2025-09-05..2026-02-08 | `MARKET_PRICE_PREGAME` | Exported via `dlab_bridge` (2025 T-24h..T-5m) |
| NFL | `settlement_outcomes` | 285 | 285 | 2025-09-05..2026-02-08 | `SETTLEMENT_OUTCOME` | Physically separated |
| NFL | `stadiums` | 60 | 0 | Static | `SCHEDULE_VENUE` | Venue metadata |
| NHL | `games_schedule` | 1,313 | 1,313 | 2025-10-07..2026-04-16 | `SCHEDULE_VENUE` | Schedule/start verification |
| NHL | `player_game_projections` | 104,563 | 1,228 | 2025-10-07..2026-04-05 | `VENDOR_DERIVED_UNVERIFIED_PIT` | **EXCLUDED** from confirmatory models (unverified PIT) |
| NHL | `poststart_odds` | 1 | 1 | 2025-12-14 | `QUARANTINED_POSTSTART` | **QUARANTINED** |
| NHL | `pregame_odds` | 1,221 | 1,221 | 2025-10-07..2026-04-05 | `MARKET_PRICE_PREGAME` | Exported via price-only `dlab_bridge` (2025 & 2026) |
| NHL | `settlement_outcomes` | 1,313 | 1,313 | 2025-10-07..2026-04-17 | `SETTLEMENT_OUTCOME` | Physically separated |

---

## 3. Verified Price-Only Research Exports (`dlab_bridge.py`)

Both isolated read-only price exports passed all `dlab_bridge` schema, timing, line-bound, and two-way vig checks (`15/15` unit tests PASS on `seeker-02`), contain **zero** outcomes/forecasts/metadata, and are staged read-only (`0440 root:quant-lab`) under `/opt/quant-lab-v2/data/approved_price_exports/`:

### A. Calendar Year 2025 (`dlab_price_only_2025.parquet`)
- **SHA-256:** `258a3830f20907dd346f67b527a9f070f8692c8aed39ab0e02ce8ceb0d95690f`
- **Status:** `OK` | **Total Exported Rows:** `4,864` | **Duplicates:** `0` | **Provider-Only Rows (`observation_timestamp_utc = NULL`):** `4,864` (`100%`, descriptive benchmark only — never claimed as independently observed fills!)
- **By Sport:**
  - `NFL`: `1,121` rows (`256` PREGAME + `173` each at T-24h, T-6h, T-60m, T-15m, T-5m; `0` excluded)
  - `NBA`: `399` rows (`369` PREGAME + `6` each at T-24h..T-5m; `0` excluded)
  - `NHL`: `591` rows (`591` PREGAME; `0` multi-horizon line movement available; `0` excluded)
  - `NCAAB`: `2,101` rows (`1,663` PREGAME + `69` T-24h + `107` T-6h + `100` T-60m + `79` T-15m + `83` T-5m; `59` `STALE_QUOTE_EXCLUDED`)
  - `NCAAF`: `652` rows (`652` PREGAME; `0` multi-horizon line movement available; `0` excluded)

### B. Calendar Year 2026 Ordinary Cohort (`dlab_price_only_2026.parquet`, `--as-of-2026 2026-12-21T23:59:59Z`)
- **SHA-256:** `bbfbb40a6175f05b0c46f85df3506e18320f7799d7eafecf23e4241580746f76`
- **Status:** `OK` | **Total Exported Rows:** `4,761` | **Duplicates:** `0` | **Provider-Only Rows:** `4,761`
- **By Sport (`CONSENSUS_DLAB_PREGAME`):**
  - `NBA`: `729` rows (`8` `STALE_QUOTE_EXCLUDED`) — covers Jan–Apr 2026 (`2025–26` NBA season)
  - `NCAAB`: `3,403` rows (`11` `STALE_QUOTE_EXCLUDED`) — covers Jan–Mar 2026 (`2025–26` NCAAB season)
  - `NHL`: `590` rows (`1` `STALE_QUOTE_EXCLUDED`) — covers Jan–Apr 2026 (`2025–26` NHL season)
  - `NFL`: `29` rows (`0` excluded) — covers Jan–Feb 2026 (Week 18 + Playoffs + Super Bowl)
  - `NCAAF`: `10` rows (`0` excluded) — covers Jan 2026 CFP Bowls / Championship
- **Explicit Coverage Gaps:** Discovery Lab's free historical snapshot covers the **2025–26** seasons through April 2026 only; it does **not** cover the **Fall 2026** (`Aug–Dec 2026`) NFL/NCAAF/NBA/NHL/NCAAB slates (which are instead evaluated against `nflverse_schedules` and `past_close_odds_*.jsonl` where available, or marked priced-coverage unavailable).

---

## 4. Controlled V5 Discovery Lab Replay Diagnostic (`REBUILD_2526_SERVER.md`)

Executed strictly as isolated OS user `antigravity-research` (`POLYMARKET_LIVE_TRADING=0`) against `QUANT_V5_DLAB_PRICES=/opt/quant-lab-v2/data/approved_price_exports/dlab_price_only_2025.parquet` into fresh output directories under `/opt/quant-lab-v2/workspaces/antigravity/rebuild_2526/` (all original `DEC-027` files preserved untouched):

| Sport | `dlab_audit` Status | Blocker | Exported Rows | Matched Rows | Unique Matched Games | Join Exclusions | Observed Rows | Missing Windows | Scored Rule Windows | Evaluation Verdict |
|---|---|---|---:|---:|---:|---|---:|---|---:|---|
| **NFL** | `OK` | `None` | 1,121 | **1,115** | 255 | `UNMATCHED_ID: 6` | 0 | None | 10 | `DESCRIPTIVE_ONLY` |
| **NBA** | `OK` | `None` | 399 | **399** | 369 | None | 0 | None | 30 | `DESCRIPTIVE_ONLY` |
| **NCAAB** | `OK` | `None` | 2,101 | **2,101** | 1,663 | None | 0 | None | 30 | `DESCRIPTIVE_ONLY` |
| **NCAAF** | `OK` | `None` | 652 | **652** | 652 | None | 0 | `T24H, T6H, T60M, T15M, T5M` | 6 | `DESCRIPTIVE_ONLY` |
| **NHL** | **`BLOCKED`** | **`NO_MATCHED_EVENTS`** | 591 | **0** | 0 | **`UNMATCHED_ID: 591`** | 0 | All 6 windows | 0 | **`BLOCKED` (V5 MoneyPuck vs NHL numeric ID mismatch)** |
| **Total** | **4/5 OK, 1 BLOCKED** | `NHL UNMATCHED_ID` | **4,864** | **4,267** | **2,939** | `597` | **0** | — | **76** | **`DESCRIPTIVE_ONLY` (`0` independent observations)** |

- **Named Blocker Recorded:** `BLK-DLAB-NHL-V5-ID` — V5's ID-only join (`_dlab_rows`) failed to match `591/591` NHL Discovery Lab rows because `replay_2025_v3` used ESPN/NHL numeric IDs while V5 NHL used MoneyPuck IDs. (Resolved in Antigravity V6 via `(game_date, home_key, away_key)` canonical team matching alongside `game_id`.)
