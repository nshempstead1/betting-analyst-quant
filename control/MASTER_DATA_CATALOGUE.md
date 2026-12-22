# Master Data Catalogue — Quant V2 Certified Warehouse, Discovery Lab & Official KenPom Archive

**Certification Timestamp (UTC):** `2026-12-22T23:08:08Z`  
**Host:** Hetzner `seeker-02` (`106 GB` free disk)  
**Audit Method:** Programmatic full-scan certification across all `404` immutable raw-warehouse Parquet objects (`raw_v2_20261222T213826Z_228356`), all `27` immutable Discovery Lab v2 Parquet objects (`dlab_v2_20261222T224947Z_827895`), and all `188` sanitized Official KenPom PIT snapshots.

---

## 1. Honest Reconciliation: Gross Rows vs Unique Usable Raw Observations

A critical certification requirement is separating **gross stored rows** from **unique usable raw observations** (stripping isolated `VENDOR_DERIVED` companion tables and dual-provider overlaps):

| Category | Store / Release ID | Files | Gross Stored Rows | Notes on Duplication / Overlap / Derived Columns |
|---|---|---:|---:|---|
| **Pure `RAW_EVENT` Observations** | Raw Warehouse (`raw_v2_20261222T213826Z_228356`) | `82` | **`46,386,967`** | Includes dual NBA PBP (`sdv_espn_pbp` `6,846,837` overlaps `sdv_nba_stats_pbp` `7,586,996`) and NHL shots subset (`moneypuck_shots` `1,294,808` is shot-only subset of `sdv_nhl_pbp` `4,357,979`). |
| **Pure `RAW_BOX_STATS` Observations** | Raw Warehouse | `151` | **`5,142,020`** | Game/player/team box scores, snap counts, participation, injuries, rosters, schedules. |
| **Pure `ROSTER_AVAILABILITY` Observations** | Raw Warehouse | `61` | **`335,718`** | CFBD/CBBD recruiting, rosters, returning production, transfer portal, coaches. |
| **Pure `SCHEDULE_VENUE` Reference** | Raw Warehouse | `5` | **`11,084`** | Stadiums, venues, FBS/D1 teams, `nflverse_schedules`. |
| **Isolated `VENDOR_DERIVED` Companion Tables** | Raw Warehouse (`vendor_derived/`) | `56` | **`26,169,809`** | **NOT distinct events** — 1-to-1 isolated shadow columns (`epa`, `wp`, `xGoal`, `cpoe`, ESPN win-prob) stripped from `RAW_EVENT`/`RAW_BOX_STATS` (`22.48M` NCAAB PBP + `1.67M` NCAAF PBP + `1.29M` NHL MP + `0.52M` NFL PBP + `0.20M` NFL player stats). Blocked from `FUNDAMENTAL` models by `T05`. |
| **Total Gross Raw Warehouse** | **`raw_v2_20261222T213826Z_228356`** | **`404`** | **`78,045,598`** | **Exact `404/404` SHA-256 verified (`quant-lab` & `antigravity-research`).** |
| **Net Pure Raw-Class Rows (excl. `VENDOR_DERIVED`)** | Raw Warehouse | `348` | **`51,875,789`** | Zero vendor ratings/xG/EPA/SP+. |
| **Net Unique Primary Observations (excl. NBA/NHL dual-PBP overlap)** | Raw Warehouse | — | **`~43,734,144`** | Excludes `6,846,837` NBA ESPN/NBA-Stats PBP overlap and `1,294,808` NHL MoneyPuck/PBP shot overlap. |
| **Discovery Lab v2 (`DEC-019`)** | **`dlab_v2_20261222T224947Z_827895`** | **`27`** | **`432,418`** | `294,163` strictly pregame odds/LM ticks (`MARKET_PRICE_PREGAME`), `103,197` unverified-PIT projections (`EXCLUDED` from confirmatory), `10,292` isolated `SETTLEMENT_OUTCOME`, `135` quarantined post-start odds, `24,631` reference/end-of-season stats. |
| **Official KenPom PIT Archive (`DEC-010`)** | `/opt/quant-lab-v2/data/kenpom_official/` | `188` dates | `~68,620` team-days | Prior-day PIT (`2025-11-08..2026-12-22`), all `13` retrospective fields stripped (`ENHANCED` only). |
| **SportsDataIO Scrambled Trial** | `/opt/quant-lab-v2/data/sportsdataio_trial/` | Quarantined | `0` usable | **`0700 root:root` — PERMANENTLY QUARANTINED / FORBIDDEN.** |

---

## 2. Unified Raw Warehouse Data Catalogue (`raw_v2_20261222T213826Z_228356`)

**Storage:** `/opt/quant-lab-v2/raw_warehouse/` (`objects/sha256/` `0440` + atomic `normalized/` symlinks, `0750 root:quant-lab`)  
**Refresh Schedule:** Daily `12:30 UTC` (`/etc/cron.d/quant-v2-raw-warehouse-daily`), historical preservation + live ETag/SHA-256 freshness + error-blocking atomic promotion + rollback.  
**Licensing:** Open-source / authorized personal non-commercial research APIs (`nflverse` CC-BY, `sportsdataverse` MIT, `MoneyPuck` non-commercial attribution, `CFBD`/`CBBD` personal API, public `NHL API`).

| Sport | Dataset Name | Data Class | Seasons (`Files`) | Total Rows | Distinct Games | Distinct Teams | Distinct Players | Earliest .. Latest Obs | Key Missing % | Dups Removed | Permitted Model Families |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| **NFL** | `nflverse_pbp` | `RAW_EVENT` | `2016–2026` (`11`) | `523,250` | `2,985` | `32` | `424` (QB/passer) | `2016-09-08..2026-12-21` | `11.7%` *(non-pass plays)* | `0` | **A, B, C, D, E** |
| **NFL** | `nflverse_pbp` *(shadow)* | `VENDOR_DERIVED` | `2016–2026` (`11`) | `523,250` | `2,985` | — | — | `2016–2026` | `0.0%` | `0` | **B (Enhanced) ONLY** |
| **NFL** | `nflverse_pbp_participation` | `RAW_BOX_STATS` | `2016–2025` (`10`) | `478,989` | `2,713` | `32` | — | `2016–2025` | `0.0%` | `0` | **A, B, C, D, E** |
| **NFL** | `nflverse_snap_counts` | `RAW_BOX_STATS` | `2016–2026` (`11`) | `274,024` | `2,985` | `34` | `6,245` | `2016–2026` | `0.0%` | `0` | **A, B, C, D, E** |
| **NFL** | `nflverse_stats_player_week` | `RAW_BOX_STATS` | `2016–2026` (`11`) | `197,544` | `2,985` | `32` | `5,826` | `2016–2026` | `0.0%` | `0` | **A, B, C, D, E** |
| **NFL** | `nflverse_stats_player_week` *(shadow)* | `VENDOR_DERIVED` | `2016–2026` (`11`) | `197,544` | `2,985` | — | — | `2016–2026` | `0.0%` | `0` | **B ONLY** |
| **NFL** | `nflverse_injuries` | `RAW_BOX_STATS` | `2016–2025` (`10`) | `55,556` | weekly | `34` | `4,566` | `2016–2025` | `0.0%` | `0` | **A, B, C, D** *(pregame reports only)* |
| **NFL** | `nflverse_depth_charts` | `RAW_BOX_STATS` | `2016–2025` (`10`) | `886,389` | weekly | `32` | `6,199` | `2016–2025` | `0.4%` | `0` | **A, B, C, D** |
| **NFL** | `nflverse_roster_weekly` / `rosters` | `RAW_BOX_STATS` | `2016–2026` (`20`) | `453,531` | weekly | `34` | `10,134` | `2016–2026` | `0.0%` | `0` | **A, B, C, D** |
| **NFL** | `nflverse_schedules` | `SCHEDULE_VENUE` | `1999–2026` (`1`) | `7,548` | `7,548` | `35` | `0` | `1999–2026` | `0.0%` | `0` | **ALL** *(strip scores/odds for A)* |
| **NBA** | `sdv_espn_pbp` | `RAW_EVENT` | `2016–2027` (`12`) | `6,846,837` | `14,608` | `44` | — | `2015-10-27..2026-12-21` | `0.4%` | `0` | **A, B, C, D, E** |
| **NBA** | `sdv_nba_stats_pbp` *(overlaps ESPN)* | `RAW_EVENT` | `2016–2027` (`12`) | `7,586,996` | `15,409` | — | — | `2015–2026` | `0.0%` | `0` | **A, B, C, D, E** |
| **NBA** | `sdv_espn_player_box` | `RAW_BOX_STATS` | `2016–2027` (`12`) | `378,285` | `14,619` | `88` | `1,663` | `2015-10-27..2026-12-21` | `0.0%` | `0` | **A, B, C, D, E** |
| **NBA** | `sdv_espn_team_box` | `RAW_BOX_STATS` | `2016–2027` (`12`) | `29,228` | `14,614` | `88` | `0` | `2015-10-27..2026-12-21` | `0.0%` | `0` | **A, B, C, D, E** |
| **NBA** | `sdv_espn_schedules` | `RAW_BOX_STATS` | `2016–2027` (`12`) | `15,485` | `15,485` | — | `0` | `2015-10-27..2027-04-11` | `0.0%` | `0` | **ALL** |
| **NHL** | `sdv_nhl_pbp` | `RAW_EVENT` | `2016–2026` (`11`) | `4,357,979` | `13,776` | `32+` | — | `2015–2026` | `0.0%` | `0` | **A, B, C, D, E** |
| **NHL** | `moneypuck_shots` | `RAW_EVENT` | `2015–2026` (`12`) | `1,294,808` | `~14,500` *(per-season IDs)* | `39` | `3,452` | `2015–2026` | `0.0%` | `0` | **A, B, C, D, E** *(zero `xGoal`!)* |
| **NHL** | `moneypuck_shots` *(shadow `xGoal`)* | `VENDOR_DERIVED` | `2015–2026` (`12`) | `1,294,808` | `~14,500` | — | — | `2015–2026` | `0.0%` | `0` | **B ONLY** |
| **NHL** | `nhl_api_shifts` | `RAW_EVENT` | `2025–2026` (`2`) | `1,309,891` | `1,722` | `32` | `1,116` | `2024–2026` | `0.0%` | `0` | **A, B, C, D, E** |
| **NCAAB** | `sdv_espn_pbp` | `RAW_EVENT` | `2016–2027` (`12`) | `22,484,561` | `64,556` | `1,255` | — | `2015-11-13..2026-12-21` | `1.0%` | `0` | **A, B, C, D, E** |
| **NCAAB** | `sdv_espn_pbp` *(shadow)* | `VENDOR_DERIVED` | `2016–2027` (`12`) | `22,484,561` | `64,556` | — | — | `2015–2026` | `0.0%` | `0` | **B ONLY** |
| **NCAAB** | `sdv_espn_player_box` | `RAW_BOX_STATS` | `2016–2027` (`12`) | `2,128,051` | `67,582` | `2,944` | `72,839` | `2015-11-13..2026-12-21` | `0.0%` | `0` | **A, B, C, D, E** |
| **NCAAB** | `sdv_espn_team_box` | `RAW_BOX_STATS` | `2016–2027` (`12`) | `135,122` | `67,561` | `2,944` | `0` | `2015-11-13..2026-12-21` | `0.0%` | `0` | **A, B, C, D, E** |
| **NCAAB** | `sdv_espn_schedules` | `RAW_BOX_STATS` | `2016–2027` (`12`) | `71,214` | `71,214` | — | `0` | `2015-11-13..2027-04-05` | `0.0%` | `0` | **ALL** |
| **NCAAB** | `cbbd_recruiting_players` / `rosters` / `teams` / `venues` | `ROSTER_AVAILABILITY` / `SCHEDULE_VENUE` | `2016–2026` (`23`) | `22,794` | — | `1,466` | — | `2016–2026` | `0.0%` | `0` | **A, B, C, D** |
| **NCAAF** | `sdv_espn_pbp` | `RAW_EVENT` | `2016–2026` (`11`) | `1,669,646` | `9,511` | — | `4,243` | `2016–2026` | `31.2%` *(non-player plays)* | `0` | **A, B, C, D, E** |
| **NCAAF** | `sdv_espn_pbp` *(shadow)* | `VENDOR_DERIVED` | `2016–2026` (`11`) | `1,669,646` | `9,511` | — | — | `2016–2026` | `0.0%` | `0` | **B ONLY** |
| **NCAAF** | `cfbd_drives` | `RAW_EVENT` | `2016–2026` (`11`) | `312,999` | `~14,000` | — | `0` | `2016–2026` | `0.0%` | `0` | **A, B, C, D, E** |
| **NCAAF** | `cfbd_games` / `sdv_espn_schedules` | `RAW_BOX_STATS` | `2016–2026` (`22`) | `38,602` | `28,783` / `9,819` | `280+` | `0` | `2016-08-27..2026-12-21` | `0.0%` | `0` | **ALL** *(strip CFBD pregame Elo for A!)* |
| **NCAAF** | `cfbd_recruiting_*` / `rosters` / `transfer_portal` / `returning_production` / `coaches` / `teams_fbs` / `venues` | `ROSTER_AVAILABILITY` / `SCHEDULE_VENUE` | `2016–2026` (`47`) | `316,460` | — | `391` | — | `2016–2026` | `0.0%` | `0` | **A, B, C, D** |

---

## 3. Discovery Lab v2 (`dlab_v2_20261222T224947Z_827895`) & Official KenPom PIT Catalogue

- **Discovery Lab v2 (`/opt/quant-lab-v2/data/sportsdataio_discovery/`, `0750 root:quant-lab`, auto-resuming `00:15` & `23:00 UTC`):** `27` immutable datasets (`432,418` rows).
  - `odds_pregame/pregame_odds` & `pregame_odds_line_movement` (`MARKET_PRICE_PREGAME`, `294,163` ticks, `0` outcome columns, strictly `minutes_before_start > 0`): **Permitted in C, D & Confirmatory Horizon Benchmarks ONLY.**
  - `projections/player_game_projections` (`VENDOR_DERIVED_UNVERIFIED_PIT`, `103,197` rows, `Started` stripped): **EXCLUDED from confirmatory backtests; Exploratory ONLY (`allow_unverified_pit=True`).**
  - `outcomes/settlement_outcomes` (`10,292` rows) & `outcomes/poststart_odds` (`135` quarantined rows): **Physically isolated — Settlement/Audit ONLY.**
- **Official KenPom PIT (`/opt/quant-lab-v2/data/kenpom_official/`, `0750 root:quant-lab`, daily `13:00 UTC`):** `188` prior-day snapshots (`2025-11-08..2026-12-22`), `13` retrospective columns stripped. **Permitted in NCAAB Family B (Enhanced) ONLY; personal non-commercial use only.**
- **Source Limitations Explicitly Documented:**
  1. Historical sub-hour injury/starting-lineup announcement timestamps do not exist across NBA, NHL, NCAAB, or NCAAF (prospective timestamped capture started `2026-12-22`).
  2. NHL `nhl_api_shifts` covers `2025` & `2026` (`1,722` games); earlier seasons (`2016–2024`) rely on `moneypuck_shots` + `sdv_nhl_pbp`.
  3. `cfbd_games` includes `homePregameElo`/`awayPregameElo` (supplier Elo) — **MUST be stripped** by pure `FUNDAMENTAL` models!
  4. Discovery Lab covers the last completed season only (`Consensus` odds only, ~`250` calls/24h per key).
