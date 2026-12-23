# Complete 78,059,625-Row Raw Warehouse & Licensed Data Accounting

**Generated (UTC):** `2026-12-23T21:46:30Z`  
**Warehouse Release Audited:** `raw_v2_20261223T123039Z_814111` (`404` immutable Parquet files across `42` sport/table/source groups)  
**Decision Reference:** `DEC-025`

---

## 1. Executive Row-Level Reconciliation (Zero Missing Rows)

| Category | Rows | % of Total Raw Warehouse | % of Eligible Clean Rows | Governance Status |
|---|---:|---:|---:|---|
| **Total Immutable Raw Warehouse (`raw_v2_20261223T123039Z_814111`)** | **78,059,625** | **100.00%** | — | Audited across `42` table-source groups |
| Excluded by Governance (`VENDOR_DERIVED` — supplier predictions/WP/xG) | 26,171,244 | 33.53% | — | **EXCLUDED** from `FUNDAMENTAL` models (`DEC-017`/`DEC-019`) |
| **Eligible Clean Primary Observations (`RAW_EVENT` / `RAW_BOX`)** | **51,888,381** | **66.47%** | **100.00%** | Authorized for independent fundamental feature engineering |
| Consumed & Transformed into Active Features (Any Agent) | **18,023,530** | 23.09% | **34.74%** | Actively consumed in production/replay feature pipelines |
| — Consumed by **Antigravity V4.1** | 5,500,682 | 7.05% | 10.60% | `games`, `player_appearances` (12-season NBA/NCAAB), `plays_and_shots` (NHL MoneyPuck/NFL), `availability_and_injuries` |
| — Consumed by **Claude Code `v3.1`** | 7,158,769 | 9.17% | 13.80% | `games`, `player_appearances` (NBA/NHL), `plays_and_shots` (NFL/NHL) |
| — Consumed by **Codex `U01`/`U02`** | 11,785,339 | 15.10% | 22.71% | `games`, `plays_and_shots` (NBA `sdv_espn_pbp` + NFL/NHL/NCAAF), `player_appearances` |
| **Eligible but NOT Yet Consumed by Any Agent** | **33,864,851** | 43.38% | 65.26% | High-value research backlog (see Section 3) |

> Exact arithmetic check: `26,171,244` (excluded) + `18,023,530` (consumed) + `33,864,851` (unconsumed eligible) = **`78,059,625`** = `78,059,625` (`Δ = 0` rows).

---

## 2. External Licensed & Quarantined Data Stores (Outside the 78.06M Raw Warehouse)

| External Store | Release / Location | Rows / Files | Eligible for Confirmatory Training? | Actual Consumption & Exclusion Reason |
|---|---|---:|---|---|
| **Official KenPom PIT Archive** | `kenpom_official/archive_pit/` (`Nov 2025..Dec 2026`) | `67,890` rows (`186` daily CSVs) | **YES (`ENHANCED` only; 13 retro fields stripped)** | CONSUMED in Antigravity V4.1 NCAAB Enhanced & Codex KP Enhanced (13 retrospective cols stripped; archive covers Nov 2025..Dec 2026). Jan–Apr 2025 not in archive (`UNAVAILABLE`). |
| **SportsDataIO Discovery Lab v2** | `dlab_v2_20261223T001520Z_363170` | `432,418` total (`295,298` odds, `103,197` projections) | **ODDS: YES (Benchmark); PROJECTIONS: EXCLUDED** | Pregame odds CONSUMED as verified T-24h/T-60m/T-5m benchmark; historical projections EXCLUDED from confirmatory backtests per DEC-019 (missing publication timestamps; NBA Started 99.97% post-hoc). |
| **SportsDataIO Scrambled Trial** | `sportsdataio_trial/` (`0700 root:root`) | `0` eligible | **NO (STRICTLY QUARANTINED)** | QUARANTINED (0700 root:root) — 100% SCRAMBLED; ZERO rows eligible or consumed. |

---

## 3. Biggest Untapped Eligible Data Assets (`33,864,851` Unconsumed Clean Rows)

| Priority | Sport | Table | Source | Rows | Seasons | Status & Why Unconsumed Today |
|---:|---|---|---|---:|---|---|
| 1 | NCAAB | `plays_and_shots` | `sdv_espn_pbp` | 22,484,561 | `2016..2027` | NO (0 active features yet — largest untapped NCAAB asset) |
| 2 | NBA | `plays_and_shots` | `sdv_nba_stats_pbp` | 7,586,996 | `2016..2027` | NO (duplicate PBP provider kept for cross-verification) |
| 3 | NCAAF | `plays_and_shots` | `sdv_espn_pbp` | 1,670,184 | `2016..2026` | NO (next-wave V4.2/v3.2/U03 target) |
| 4 | NFL | `rosters_and_transfers` | `nflverse_depth_charts` | 886,389 | `2016..2025` | NO (not yet engineered) |
| 5 | NFL | `rosters_and_transfers` | `nflverse_roster_weekly` | 419,421 | `2016..2024` | NO (not yet engineered) |
| 6 | NFL | `player_appearances` | `nflverse_snap_counts` | 274,024 | `2016..2026` | NO (not yet engineered) |
| 7 | NCAAF | `rosters_and_transfers` | `cfbd_rosters` | 244,818 | `2016..2026` | NO (not yet engineered) |
| 8 | NFL | `player_appearances` | `nflverse_stats_player_week` | 197,544 | `2016..2026` | NO (not yet engineered) |
| 9 | NCAAF | `rosters_and_transfers` | `cfbd_recruiting_players` | 46,206 | `2016..2026` | NO (not yet engineered) |
| 10 | NFL | `rosters_and_transfers` | `nflverse_rosters` | 34,113 | `2016..2026` | NO (not yet engineered) |
| 11 | NCAAB | `rosters_and_transfers` | `cbbd_rosters` | 15,470 | `2018..2027` | NO (not yet engineered) |
| 12 | NCAAF | `rosters_and_transfers` | `cfbd_coaches` | 1,589 | `2016..2026` | NO (not yet engineered) |

---

## 4. Complete Table-by-Table Accounting (All `42` Groups = Exact `78,059,625` Rows)

| Sport | Table | Source | Data Class | Files | Rows | Seasons | Eligibility | Antigravity V4.1 | Claude v3.1 | Codex U01/U02 | Transformed into Features? |
|---|---|---|---|---:|---:|---|---|---|---|---|---|
| NBA | `plays_and_shots` | `sdv_nba_stats_pbp` | `RAW_EVENT` | 12 | 7,586,996 | `2016..2027` | ELIGIBLE_RAW_OVERLAPPING_PROVIDER (7.59M NBA stats PBP; overlaps sdv_espn_pbp) | EXCLUDED (avoids double-counting with team_box/player_box) | EXCLUDED (uses 10-season player_box) | EXCLUDED (uses sdv_espn_pbp) | NO (duplicate PBP provider kept for cross-verification) |
| NBA | `plays_and_shots` | `sdv_espn_pbp` | `RAW_EVENT` | 12 | 6,846,837 | `2016..2027` | ELIGIBLE_RAW (6.85M raw NBA PBP; vendor WP isolated) | EXCLUDED (uses team_box + player_box; PBP stint parser planned V4.2) | EXCLUDED (uses 10-season player_box) | CONSUMED (U01/U02 enhanced event margins) | PARTIAL (Codex U01/U02 enhanced; Antigravity/Claude V4.2 target) |
| NBA | `player_appearances` | `sdv_espn_player_box` | `RAW_BOX_STATS` | 12 | 378,285 | `2016..2027` | ELIGIBLE_RAW (12 seasons raw player box, 378k rows) | CONSUMED (top-3 GameScore/min, 5g continuity, returning min, bench share; p=0.030 gain) | CONSUMED (10-season hierarchical player-level impact model) | CONSUMED (U01/U02 enhanced) | YES (ALL 3 AGENTS) |
| NBA | `games` | `sdv_espn_team_box` | `RAW_BOX_STATS` | 12 | 29,228 | `2016..2027` | ELIGIBLE_RAW (12 seasons team box, 29k rows) | CONSUMED (Four Factors, EWMA, rest/B2B, causal sparse Ridge) | EXCLUDED (derives team totals directly from player_box) | CONSUMED (sequential state-space) | YES (Antigravity V4.1 & Codex U01/U02) |
| NBA | `schedules_and_venues` | `sdv_espn_schedules` | `RAW_BOX_STATS` | 12 | 15,485 | `2016..2027` | ELIGIBLE_RAW_BOX_STATS | CONSUMED | CONSUMED | CONSUMED | YES (Antigravity V4.1) |
| NCAAB | `plays_and_shots` | `sdv_espn_pbp` | `RAW_EVENT` | 12 | 22,484,561 | `2016..2027` | ELIGIBLE_RAW_UNCONSUMED (22.48M raw PBP; vendor WP isolated separately) | EXCLUDED (not yet parsed into lineup stints — V4.2 target) | EXCLUDED (uses team_box + schedules) | EXCLUDED (uses team_box + player_box) | NO (0 active features yet — largest untapped NCAAB asset) |
| NCAAB | `vendor_derived` | `sdv_espn_pbp` | `VENDOR_DERIVED` | 12 | 22,484,561 | `2016..2027` | EXCLUDED_VENDOR_DERIVED (supplier EPA/WP/xG/Elo isolated — forbidden from FUNDAMENTAL) | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | NO (forbidden vendor prediction) |
| NCAAB | `player_appearances` | `sdv_espn_player_box` | `RAW_BOX_STATS` | 12 | 2,130,811 | `2016..2027` | ELIGIBLE_RAW (12 seasons D1 player box, 2.13M rows) | CONSUMED (top-3 GS/min, continuity, returning minutes; p=0.000 gain) | TESTED_OFFLINE (EXP-014; not yet promoted into v3.1) | CONSUMED (U01/U02 enhanced) | YES (Antigravity V4.1 & Codex U01/U02) |
| NCAAB | `games` | `sdv_espn_team_box` | `RAW_BOX_STATS` | 12 | 135,296 | `2016..2027` | ELIGIBLE_RAW (12 seasons D1 team box, 135k rows) | CONSUMED (49,843 games -> causal Ridge, pace/3PT/paint matchups, EWMA) | CONSUMED (59,784 games -> tempo x efficiency + conf pooling) | CONSUMED (67,656 games -> sequential state-space) | YES (ALL 3 AGENTS) |
| NCAAB | `schedules_and_venues` | `sdv_espn_schedules` | `RAW_BOX_STATS` | 12 | 71,214 | `2016..2027` | ELIGIBLE_RAW_BOX_STATS | CONSUMED | CONSUMED | CONSUMED | YES (Antigravity V4.1) |
| NCAAB | `rosters_and_transfers` | `cbbd_rosters` | `ROSTER_AVAILABILITY` | 10 | 15,470 | `2018..2027` | ELIGIBLE_ROSTER_AVAILABILITY | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NCAAB | `rosters_and_transfers` | `cbbd_recruiting_players` | `ROSTER_AVAILABILITY` | 11 | 4,782 | `2016..2026` | ELIGIBLE_ROSTER_AVAILABILITY | CONSUMED | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | YES (Antigravity V4.1) |
| NCAAB | `schedules_and_venues` | `cbbd_teams` | `SCHEDULE_VENUE` | 1 | 1,547 | `all..all` | ELIGIBLE_SCHEDULE_VENUE | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NCAAB | `schedules_and_venues` | `cbbd_venues` | `SCHEDULE_VENUE` | 1 | 995 | `all..all` | ELIGIBLE_SCHEDULE_VENUE | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NCAAF | `plays_and_shots` | `sdv_espn_pbp` | `RAW_EVENT` | 11 | 1,670,184 | `2016..2026` | ELIGIBLE_RAW_UNCONSUMED (1.67M raw NCAAF plays; vendor WP isolated) | EXCLUDED (uses cfbd_drives 313k; play-level parser planned V4.2) | EXCLUDED (uses cfbd_drives) | EXCLUDED (uses cfbd_drives) | NO (next-wave V4.2/v3.2/U03 target) |
| NCAAF | `vendor_derived` | `sdv_espn_pbp` | `VENDOR_DERIVED` | 11 | 1,670,184 | `2016..2026` | EXCLUDED_VENDOR_DERIVED (supplier EPA/WP/xG/Elo isolated — forbidden from FUNDAMENTAL) | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | NO (forbidden vendor prediction) |
| NCAAF | `plays_and_shots` | `cfbd_drives` | `RAW_EVENT` | 11 | 313,075 | `2016..2026` | ELIGIBLE_RAW (313k drive-level records, 2016-2026) | CONSUMED (yards/drive, scoring drive rate, plays/drive, causal Ridge) | CONSUMED (own earned-points drive regression) | CONSUMED (U01/U02 enhanced) | YES (ALL 3 AGENTS) |
| NCAAF | `rosters_and_transfers` | `cfbd_rosters` | `ROSTER_AVAILABILITY` | 11 | 244,818 | `2016..2026` | ELIGIBLE_ROSTER_AVAILABILITY | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NCAAF | `rosters_and_transfers` | `cfbd_recruiting_players` | `ROSTER_AVAILABILITY` | 11 | 46,206 | `2016..2026` | ELIGIBLE_ROSTER_AVAILABILITY | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NCAAF | `games` | `cfbd_games` | `RAW_BOX_STATS` | 11 | 28,783 | `2016..2026` | ELIGIBLE_RAW (29k games; supplier Elo/WP stripped; non-FBS filtered) | CONSUMED (scores, neutral site, conf, causal Ridge) | CONSUMED (scores, conf pooling, neutral site) | CONSUMED (scores, sequential state-space) | YES (ALL 3 AGENTS) |
| NCAAF | `rosters_and_transfers` | `cfbd_transfer_portal` | `ROSTER_AVAILABILITY` | 6 | 19,087 | `2021..2026` | ELIGIBLE_ROSTER_AVAILABILITY | CONSUMED | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | YES (Antigravity V4.1) |
| NCAAF | `schedules_and_venues` | `sdv_espn_schedules` | `RAW_BOX_STATS` | 11 | 9,822 | `2016..2026` | ELIGIBLE_RAW_BOX_STATS | CONSUMED | CONSUMED | CONSUMED | YES (Antigravity V4.1) |
| NCAAF | `rosters_and_transfers` | `cfbd_recruiting_teams` | `ROSTER_AVAILABILITY` | 11 | 2,328 | `2016..2026` | ELIGIBLE_ROSTER_AVAILABILITY | CONSUMED | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | YES (Antigravity V4.1) |
| NCAAF | `rosters_and_transfers` | `cfbd_coaches` | `ROSTER_AVAILABILITY` | 11 | 1,589 | `2016..2026` | ELIGIBLE_ROSTER_AVAILABILITY | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NCAAF | `rosters_and_transfers` | `cfbd_returning_production` | `ROSTER_AVAILABILITY` | 11 | 1,438 | `2016..2026` | ELIGIBLE_ROSTER_AVAILABILITY | CONSUMED | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | YES (Antigravity V4.1) |
| NCAAF | `schedules_and_venues` | `cfbd_venues` | `SCHEDULE_VENUE` | 1 | 856 | `all..all` | ELIGIBLE_SCHEDULE_VENUE | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NCAAF | `schedules_and_venues` | `cfbd_teams_fbs` | `SCHEDULE_VENUE` | 1 | 138 | `all..all` | ELIGIBLE_SCHEDULE_VENUE | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NFL | `rosters_and_transfers` | `nflverse_depth_charts` | `RAW_BOX_STATS` | 10 | 886,389 | `2016..2025` | ELIGIBLE_RAW_BOX_STATS | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NFL | `plays_and_shots` | `nflverse_pbp` | `RAW_EVENT` | 11 | 523,250 | `2016..2026` | ELIGIBLE_RAW (523k raw plays; vendor EPA/WP/CPOE strictly isolated to VENDOR_DERIVED) | CONSUMED (success rate, YPP, explosive plays, sacks, TOs, RZ, causal Ridge) | CONSUMED (own earned-points regression + QB beliefs) | CONSUMED (U01/U02 enhanced raw play metrics) | YES (ALL 3 AGENTS) |
| NFL | `vendor_derived` | `nflverse_pbp` | `VENDOR_DERIVED` | 11 | 523,250 | `2016..2026` | EXCLUDED_VENDOR_DERIVED (supplier EPA/WP/xG/Elo isolated — forbidden from FUNDAMENTAL) | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | NO (forbidden vendor prediction) |
| NFL | `player_appearances` | `nflverse_pbp_participation` | `RAW_BOX_STATS` | 10 | 478,989 | `2016..2025` | ELIGIBLE_RAW (479k personnel groupings & box-defender rows) | CONSUMED (personnel & box-defender counts) | EXCLUDED (v3.2 target) | EXCLUDED | YES (Antigravity V4.1) |
| NFL | `rosters_and_transfers` | `nflverse_roster_weekly` | `RAW_BOX_STATS` | 9 | 419,421 | `2016..2024` | ELIGIBLE_RAW_BOX_STATS | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NFL | `player_appearances` | `nflverse_snap_counts` | `RAW_BOX_STATS` | 11 | 274,024 | `2016..2026` | ELIGIBLE_RAW_BOX_STATS | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NFL | `player_appearances` | `nflverse_stats_player_week` | `RAW_BOX_STATS` | 11 | 197,544 | `2016..2026` | ELIGIBLE_RAW_BOX_STATS | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NFL | `vendor_derived` | `nflverse_stats_player_week` | `VENDOR_DERIVED` | 11 | 197,544 | `2016..2026` | EXCLUDED_VENDOR_DERIVED (supplier EPA/WP/xG/Elo isolated — forbidden from FUNDAMENTAL) | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | NO (forbidden vendor prediction) |
| NFL | `availability_and_injuries` | `nflverse_injuries` | `RAW_BOX_STATS` | 10 | 55,556 | `2016..2025` | ELIGIBLE_PREGAME_ROSTER (56k weekly injury reports, 2016-2025) | CONSUMED in ENHANCED (position-weighted QB=5.0/OL/WR/CB/EDGE -> cut NFL Close loss -$2,402 to -$1,305) | EXCLUDED (v3.2 target) | EXCLUDED | YES (Antigravity V4.1 Enhanced) |
| NFL | `rosters_and_transfers` | `nflverse_rosters` | `RAW_BOX_STATS` | 11 | 34,113 | `2016..2026` | ELIGIBLE_RAW_BOX_STATS | AVAILABLE_UNCONSUMED (V4.2 candidate) | AVAILABLE_UNCONSUMED | AVAILABLE_UNCONSUMED | NO (not yet engineered) |
| NFL | `schedules_and_venues` | `nflverse_schedules` | `SCHEDULE_VENUE` | 1 | 7,548 | `all..all` | ELIGIBLE_SCHEDULE_VENUE | CONSUMED | CONSUMED | CONSUMED | YES (Antigravity V4.1) |
| NHL | `plays_and_shots` | `sdv_nhl_pbp` | `RAW_EVENT` | 11 | 4,357,979 | `2017..2027` | ELIGIBLE_RAW (4.36M raw NHL events) | EXCLUDED (uses moneypuck_shots 1.30M raw coords to avoid provider double-counting) | CONSUMED (nhl_players_v3.1 own shot-quality xG + stints) | EXCLUDED (uses moneypuck_shots) | YES (Claude v3.1 own xG + skater attack/defense) |
| NHL | `player_appearances` | `nhl_api_shifts` | `RAW_EVENT` | 2 | 1,318,032 | `2025..2026` | ELIGIBLE_RAW (1.32M shift rows across 1,722 games, 2025-2026) | EXCLUDED (only 2 seasons depth; V4.2 target once multi-season backfill expands) | CONSUMED (merged with NHL API shift charts in nhl_players_v3.1) | EXCLUDED | YES (Claude v3.1 on-ice skater stints) |
| NHL | `plays_and_shots` | `moneypuck_shots` | `RAW_EVENT` | 12 | 1,295,705 | `2015..2026` | ELIGIBLE_RAW (supplier xGoal strictly stripped; raw coords/angle/type used) | CONSUMED (1.30M raw shots -> own LGBM shot-quality xG + causal Ridge xG/shots) | EXCLUDED (uses sdv_nhl_pbp to avoid provider overlap) | CONSUMED (own shot model in U01/U02 enhanced) | YES (Antigravity V4.1 & Codex U01/U02 own xG) |
| NHL | `vendor_derived` | `moneypuck_shots` | `VENDOR_DERIVED` | 12 | 1,295,705 | `2015..2026` | EXCLUDED_VENDOR_DERIVED (supplier EPA/WP/xG/Elo isolated — forbidden from FUNDAMENTAL) | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | EXCLUDED_BY_GOVERNANCE | NO (forbidden vendor prediction) |

**Verified Column Sum:** `78,059,625` rows across `404` Parquet files. Machine-readable CSV: [`control/evaluations/replay_2025/warehouse_78m_accounting.csv`](evaluations/replay_2025/warehouse_78m_accounting.csv).
