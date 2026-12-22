# Quant V2 Centralized Raw Sports Data Inventory, Warehouse Release & Acquisition Report

**Published (UTC):** `2026-12-22T21:26:00Z`  
**Active Warehouse Release:** `raw_v1_20261222T212405Z` (`/opt/quant-lab-v2/raw_warehouse/`, `0750 root:quant-lab` read-only for Claude Code & Codex)  
**Total Normalized Warehouse:** **`402` Parquet datasets · `76,735,707` rows · `2.34 GB` normalized (`5.0 GB` total incl. immutable source archives) · `0` errors**  
**Server Capacity (`seeker-02`):** `107 GB` free disk remaining (`37 GB / 150 GB` = `26%` used), `7.6 GiB RAM`, `4 vCPU`; `polymarket-quant-dashboard` & `polymarket-quant-daemon` uninterrupted (`active`).

---

## Phase 1 — Comprehensive Pre-Existing Server Data Inventory (6-Category Taxonomy)

Every dataset present on `seeker-02` prior to the raw warehouse build, classified strictly into its true provenance category:

| Category | Dataset / Path on `seeker-02` | Sport(s) | Historical Coverage | Rows | Update Cadence / Timestamp | Source & Licensing |
|---|---|---|---|---:|---|---|
| **1. Raw Sporting Events** | `/opt/quant-lab-v2/data/artifacts/openai-independent-v4/inputs/2020..2026.parquet` | NFL | `2020–2026` (7 seasons) | `331,217` plays | Static research copy | `nflverse` CC-BY / MIT *(contained both raw plays and vendor EPA/WP)* |
| **1. Raw Sporting Events** | `/opt/quant-lab-v2/workspaces/claude/independent-v3/data_private/nhl_box.jsonl` | NHL | `2022–2026` | `9,746` game-team rows | Static Claude research pull | Official NHL public API (free public) |
| **2. Raw Player & Team Stats** | `/opt/betting-analyst-quant/data/cache/nfl_player_weeks.csv` | NFL | `2025–2026` (2 seasons) | `34,904` | Daily prod refresh | `nflverse` player weekly stats (CC-BY) |
| **2. Raw Player & Team Stats** | `/opt/quant-lab-v2/data/artifacts/openai-independent-v4/inputs/player_game_logs2026..2027.parquet` | NBA | `2025–27` (2 seasons) | `41,610` | Static Codex research pull | NBA player logs (public) |
| **2. Raw Player & Team Stats** | `/opt/quant-lab-v2/data/artifacts/openai-independent-v4/inputs/nba2026..2027.parquet` | NBA | `2025–27` (2 seasons) | `98,472` injury rows | Static Codex research pull | NBA official injury reports (scheduled proxy timestamps) |
| **2. Raw Player & Team Stats** | `/opt/quant-lab-v2/data/research_lake/parquet/{games,teams,players,rosters,injuries,weather_forecasts}` | NFL/NBA/NHL/NCAAB | `2020–2026` (subset) | Mixed (~`1.1 MB` DuckDB) | Dec 17–18 snapshot | Internal research lake snapshot (mixed raw + derived) |
| **3. Previously Calculated Features** | `/opt/betting-analyst-quant/data/cache/{nfl,nba,nhl,ncaab,ncaaf}_games.csv` | All 5 | NFL `2020–26` (`1,917`), NBA `2022–26` (`5,358`), NHL `2022–26` (`5,837`), NCAAB `2025–27` (`13,781`), NCAAF `2022–26` (`4,573`) | `31,466` unique games (`0` dupes) | Daily prod refresh (`2026-12-21`) | **MIXED:** Contains raw scores + engineered EWMA/Elo/Ridge features + `nflverse` EPA + MoneyPuck `xG` + CFBD `PPA`/`SP+` + closing odds. **NOT pure raw.** |
| **4. Third-Party Advanced Metrics** | Embedded `raw_game_xg*` (NHL), `raw_game_epa*` (NFL), `raw_game_ppa*` / `prior_sp*` (NCAAF), `bt_public_home_prob` (NCAAB) inside prod caches | NFL/NHL/NCAAB/NCAAF | Same as caches | Embedded in `31,466` rows | Daily | MoneyPuck xG, nflverse EPA/WP, CFBD PPA/SP+, BartTorvik. **Classified `VENDOR_DERIVED` / `EXTERNAL_RATING` — blocked from pure fundamental models.** |
| **5. External Predictive Ratings** | `/opt/quant-lab-v2/data/kenpom_official/archive_pit/` (`188` prior-day dates `2025-11-08..2026-12-22`, `13` retrospective fields stripped) + `preseason/` (`2025–2027`) | NCAAB | `2025–27` | `379` JSON files (`32.2 MB`) | Daily `13:00 UTC` cron | **Official KenPom API** (paid personal non-commercial subscription; NO redistribution/public exposure; `0750 root:quant-lab`) |
| **5. External Predictive Ratings** | `/opt/quant-lab-v2/data/kenpom_snapshots/*.csv` | NCAAB | Dec 15 & Dec 18 2026 | `365` teams × `6` tables | One-off manual browser export | KenPom personal export (non-commercial) |
| **6. Sportsbook & Prediction Market Data** | `/opt/betting-analyst-quant/data/cache/past_close_odds_{nba,nhl,ncaab,ncaaf}.jsonl` | NBA/NHL/NCAAB/NCAAF | `2022–2026` | `29,359` games (`open + close`) | Daily free ESPN refresh | ESPN public sportsbook odds (open/close; NFL close embedded in `nfl_games.csv`) |
| **6. Sportsbook & Prediction Market Data** | `/opt/quant-lab-v2/data/forward_tape/pinnacle/2026-12-16..22/*.jsonl` | All 5 | `2026-12-16..22` | `~35` daily JSONL files (`~340 MB`) | 30-min tape (paused when Odds API hit `1` credit) | The Odds API (EU Pinnacle + US books) |
| **6. Sportsbook & Prediction Market Data** | `/opt/quant-lab-v2/prospective_holdout/` (`0700 root:root` PROTECTED) | All 5 | `2026-12-22+` | `146,914+` Polymarket ticks + ESPN odds + availability + weather | 15-min evaluator cron + nightly lossless `gzip -9` | Polymarket US public REST, ESPN, DailyFaceoff, Open-Meteo (**Evaluator-only; DENIED to researchers**) |
| **QUARANTINED** | `/opt/quant-lab-v2/data/sportsdataio_trial/` (`0700 root:root`) | All 5 | Probe snapshots (`2026-12-22`) | `54` JSON files (`4.76 MB`) | One-off probe | **SportsDataIO Free Trial (SCRAMBLED — hard-blocked from all modeling via `sportsdataio_isolated.py`)** |

---

## Phase 2 — Newly Acquired 10+ Season Centralized Raw Warehouse (`raw_v1_20261222T212405Z`)

Every source below is **legally accessible, free/authorized, archived immutably with SHA-256 checksums & retrieval UTC**, and split automatically so **zero vendor xG, EPA, WP, PPA, SP+, KenPom, or odds columns exist in `normalized/plays_and_shots/`** (strictly isolated into `normalized/vendor_derived/` and blocked by `assert_fundamental_clean()`).

| Sport | Table (`normalized/`) | Source | Data Class | Seasons Covered | Rows | Zstd Parquet Size |
|---|---|---|---|---|---:|---:|
| **NFL** | `plays_and_shots` | `nflverse_pbp` (EPA/WP stripped) | `RAW_EVENT` | `2016–2026` (`11`) | `523,250` | `72.68 MB` |
| **NFL** | `player_appearances` | `nflverse_pbp_participation` (personnel + 22 players) | `RAW_BOX_STATS` | `2016–2025` (`10`) | `478,989` | `19.05 MB` |
| **NFL** | `player_appearances` | `nflverse_snap_counts` | `RAW_BOX_STATS` | `2016–2026` (`11`) | `274,024` | `2.47 MB` |
| **NFL** | `player_appearances` | `nflverse_stats_player_week` (raw box) | `RAW_BOX_STATS` | `2016–2026` (`11`) | `197,544` | `5.96 MB` |
| **NFL** | `availability_and_injuries` | `nflverse_injuries` | `RAW_BOX_STATS` | `2016–2025` (`10`) | `55,556` | `0.91 MB` |
| **NFL** | `rosters_and_transfers` | `nflverse_depth_charts` | `RAW_BOX_STATS` | `2016–2025` (`10`) | `886,389` | `4.42 MB` |
| **NFL** | `rosters_and_transfers` | `nflverse_roster_weekly` | `RAW_BOX_STATS` | `2016–2024` (`9`) | `419,421` | `4.77 MB` |
| **NFL** | `rosters_and_transfers` | `nflverse_rosters` | `RAW_BOX_STATS` | `2016–2026` (`11`) | `34,110` | `3.66 MB` |
| **NFL** | `schedules_and_venues` | `nflverse_schedules` (weather/roof/surface/QBs) | `SCHEDULE_VENUE` | `1999–2026` (`all`) | `7,548` | `0.26 MB` |
| **NFL** | `vendor_derived` *(isolated)* | `nflverse_pbp` + `stats_player_week` | `VENDOR_DERIVED` | `2016–2026` (`11`) | `720,794` | `87.63 MB` |
| **NHL** | `plays_and_shots` | `moneypuck_shots` (xGoal stripped; coords/goalie/rebound/rush/strength) | `RAW_EVENT` | `2015–2026` (`12`) | `1,294,808` | `139.19 MB` |
| **NHL** | `plays_and_shots` | `sdv_nhl_pbp` (Official NHL PBP) | `RAW_EVENT` | `2017–2027` (`11`) | `4,357,979` | `55.73 MB` |
| **NHL** | `player_appearances` | `nhl_api_shifts` (Official NHL Shift Charts pilot) | `RAW_EVENT` | `2025` (`16` games pilot) | `12,585` | `0.16 MB` |
| **NHL** | `vendor_derived` *(isolated)* | `moneypuck_shots` (7 supplier xG columns) | `VENDOR_DERIVED` | `2015–2026` (`12`) | `1,294,808` | `33.12 MB` |
| **NBA** | `plays_and_shots` | `sdv_espn_pbp` (coords/shot types/subs/clocks) | `RAW_EVENT` | `2016–2027` (`12`) | `6,846,837` | `297.63 MB` |
| **NBA** | `plays_and_shots` | `sdv_nba_stats_pbp` (Official NBA Stats PBP) | `RAW_EVENT` | `2016–2027` (`12`) | `7,586,996` | `132.08 MB` |
| **NBA** | `player_appearances` | `sdv_espn_player_box` (minutes/starters/DNP/usage) | `RAW_BOX_STATS` | `2016–2027` (`12`) | `378,285` | `7.14 MB` |
| **NBA** | `games` | `sdv_espn_team_box` | `RAW_BOX_STATS` | `2016–2027` (`12`) | `29,228` | `2.15 MB` |
| **NBA** | `schedules_and_venues` | `sdv_espn_schedules` | `RAW_BOX_STATS` | `2016–2027` (`12`) | `15,485` | `1.87 MB` |
| **NCAAB** | `plays_and_shots` | `sdv_espn_pbp` (coords/shot types/subs/clocks) | `RAW_EVENT` | `2016–2027` (`12`) | `22,484,561` | `827.53 MB` |
| **NCAAB** | `player_appearances` | `sdv_espn_player_box` (minutes/starters/DNP) | `RAW_BOX_STATS` | `2016–2027` (`12`) | `2,128,051` | `40.39 MB` |
| **NCAAB** | `games` | `sdv_espn_team_box` | `RAW_BOX_STATS` | `2016–2027` (`12`) | `135,122` | `9.91 MB` |
| **NCAAB** | `schedules_and_venues` | `sdv_espn_schedules` + `cbbd_teams` + `cbbd_venues` | `SCHEDULE_VENUE` | `2016–2027` (`12`) | `73,756` | `8.09 MB` |
| **NCAAB** | `rosters_and_transfers` | `cbbd_recruiting_players` (`2016–2026`) + `cbbd_rosters` (`2018–2027`) | `ROSTER_AVAILABILITY` | `10–11` seasons | `20,252` | `5.94 MB` |
| **NCAAB** | `vendor_derived` *(isolated)* | `sdv_espn_pbp` | `VENDOR_DERIVED` | `2016–2027` (`12`) | `22,484,561` | `38.43 MB` |
| **NCAAF** | `plays_and_shots` | `sdv_espn_pbp` (raw plays, EPA/WP/PPA stripped) | `RAW_EVENT` | `2016–2026` (`11`) | `1,669,646` | `291.93 MB` |
| **NCAAF** | `plays_and_shots` | `cfbd_drives` | `RAW_EVENT` | `2016–2026` (`11`) | `312,999` | `4.71 MB` |
| **NCAAF** | `games` | `cfbd_games` | `RAW_BOX_STATS` | `2016–2026` (`11`) | `28,783` | `1.28 MB` |
| **NCAAF** | `rosters_and_transfers` | `cfbd_rosters` (`244,818`), `recruiting_players` (`46,206`), `transfer_portal` (`19,087`), `recruiting_teams` (`2,328`), `coaches` (`1,589`), `returning_production` (`1,438`) | `ROSTER_AVAILABILITY` | `2016–2026` (`11`; portal `2021–2026`) | `315,466` | `8.35 MB` |
| **NCAAF** | `schedules_and_venues` | `sdv_espn_schedules` (`9,819`), `cfbd_venues` (`856`), `cfbd_teams_fbs` (`138`) | `SCHEDULE_VENUE` | `2016–2026` (`11`) | `10,813` | `0.37 MB` |
| **NCAAF** | `vendor_derived` *(isolated)* | `sdv_espn_pbp` | `VENDOR_DERIVED` | `2016–2026` (`11`) | `1,669,646` | `285.52 MB` |

**CFBD/CBBD API Quota Consumed:** Only `108` calls across all 11 seasons of NCAAF + NCAAB bulk tables; **`833 / 1,000` free monthly calls remain** (`resetAt: 2027-01-01T00:00:00Z`).

### Explicit Coverage Gaps Documented
1. **NFL `2026` in-progress releases:** `nflverse` `pbp_participation`, `injuries`, and `depth_charts` currently cover `2016–2025` (`10` full seasons); `roster_weekly` covers `2016–2024` (`9` seasons, supplemented by `rosters` `2016–2026`). `2026` weekly injuries are captured prospectively via `prospective_collector.py`.
2. **NHL Shift Charts (`nhl_api_shifts`):** Verified & normalized for `16` pilot games (`12,585` shifts, `0.16 MB`) including goalie-change/empty-net pilot `2025020045`. Full multi-season NHL shift backfill (~`1,312` games/season) requires ~`1` API call/game and can be backfilled incrementally via rate-limited batch without hitting any paid quota.
3. **NBA Historical Transactions & Pregame Injury Announcement Timestamps:** `sdv_espn_pbp` + `sdv_nba_stats_pbp` + `player_box` cover `12` full seasons (`2016–2027`), but historical pre-2025 sub-hour injury announcement timestamps are unavailable from free archives (NBA official PDFs captured prospectively every 15m starting `2026-12-22`, plus Codex's `2025–27` `98,472`-row NBA injury archive).
4. **NCAAB Historical Coaching Changes, Transfers & Pregame Injury Reports:** `sdv_espn_pbp` covers `6,275 / 6,318` scheduled games in `2025–26` (`43` non-D1/untracked games explicitly missing PBP); CBBD free tier provides `2018–2027` rosters and `2016–2026` recruiting (`4,782` players), while per-game CBBD `substitutions`/`lineups` bulk backfill exceeds the `1,000` free monthly call cap (solved cleanly either from our `22.48M`-row ESPN PBP substitution parser or by upgrading CFBD/CBBD Patreon Tier 2 at `\$5/mo`). Historical NCAAB coaching changes and transfer portal tables are not yet offered on CBBD free tier (can be derived from year-over-year `cbbd_rosters` player-school transitions).
5. **NCAAF Pregame Personnel Availability / Injuries:** CFBD provides `11` seasons of rosters, coaches, recruiting, returning production, and `6` seasons (`2021–2026`) of transfer portal (`19,087` rows), while historical weekly college injury reports have no authoritative pre-2025 free archive (captured prospectively going forward via ESPN/SEC/B1G availability reports).

---

## Verified 5-Sport Reconciliation & Pilot Traces (`T03`, `RD03`, `RD04`, `RD09`, `RD10`, `RD11`)

Full machine-readable audit saved at `/opt/quant-lab-v2/raw_warehouse/quality/reconciliation_reports/warehouse_reconciliation_2026-12-22.json`:

1. **NCAAB (`RD03`, `2025–26` full season + Substitution Pilot):**
   - `6,274 / 6,274` (`100.0%`) matched PBP games contain substitution events; **`6,269 / 6,274` (`99.92%`) exact score reconciliation** against official team box scores (`43` scheduled games lacked ESPN PBP).
   - **Pilot Trace (`game_id=401851487`, `Evansville @ Northern Iowa`, `59–68`):** `405` PBP events, **`90` substitution events**, exact final score `68–59`, exact player box minutes **`200.0` vs `200.0` (`delta = 0.0` for both teams)**, `reconciled = true`.
2. **NHL (`RD04`, `2025` full season + Goalie-Change & Empty-Net Pilot):**
   - `1,394` games, `119,271` observable shot attempts (`1,033` empty-net, `9,584` rebounds, `75` rush attempts, `99.997%` non-EN goalie ID coverage), **`0` supplier `xGoal` columns in `plays_and_shots`** (`7` vendor columns isolated in `vendor_derived/`).
   - **Pilot Trace (`nhl_game_id=2025020045`, `NJD @ CBJ`, `3–2`):** `92` shot attempts (`33` home SOG, `28` away SOG, `31` missed), **`1` goalie change + `2` empty-net attempts**, `0` missing non-EN goalies, `reconciled = true`, paired with `12,585` verified Official NHL API shift rows (`16` games including `2025020045`).
3. **NBA (`RD09`, `2025–26` full season):**
   - `1,325` PBP games, **`1,324 / 1,325` (`99.92%`) exact score reconciliation**, **`100.0%`** shot coordinates and substitutions, `34,883` player box-score rows.
4. **NFL (`RD10`, `2025` full season):**
   - **`285 / 285` (`100.0%`) exact score reconciliation** across `48,771` raw plays, `21.17` avg drives/game, `45,184` participation rows (**`100.0%` `offense_personnel` coverage**), `26,613` snap-count rows, `6,068` injury-report rows, **`0` vendor EPA/WP columns in `plays_and_shots`**.
5. **NCAAF (`RD11`, `2025` full season):**
   - `166,352` raw ESPN PBP plays (`956` games), `38,890` CFBD drives (`1,659` games), `3,830` CFBD games, `4,499` transfer portal rows, `134` returning production rows, `30,031` roster rows, `161` coaches, **`0` vendor PPA/SP+ columns in `plays_and_shots`**.

---

## Phase 3 — SportsDataIO Discovery Lab & Replay Assessment

- **Scrambled Trial Isolation (VERIFIED):** `/opt/quant-lab-v2/data/sportsdataio_trial/` stays `chmod 700 root:root` (`quant-lab` DENIED) and hard-blocked by `sportsdataio_isolated.py` + `raw_data_warehouse.py` (`T05`).
- **SportsDataIO Replay (`https://sportsdata.io/developers/replay`, `\$0`):** Unscrambled recorded event windows (e.g., NHL/CFB multi-day fixtures) isolated at `/opt/quant-lab-v2/data/sportsdataio_replay/`. Useful for parser/integration tests only — **not** multi-season modeling.
- **SportsDataIO Discovery Lab (`https://discoverylab.sportsdata.io/`):**
  - **Free Tier (`\$0`, no credit card):** Real, unscrambled **last completed season (`2025–26`)** across NFL, NBA, NHL, CFB, CBB — isolated at `/opt/quant-lab-v2/data/sportsdataio_discovery/`.
  - **Paid Tiers (`\$99/mo` Odds, `\$149/mo` Fantasy+Odds):** Personal non-commercial next-day delayed current-season data (**not real-time**).
- **What Commercial SportsDataIO Adds vs Duplicates:**
  - **Duplicates our free 76.7M-row warehouse:** Play-by-play, player box scores, season stats, stadiums, weather (all already free & richer in `nflverse`, `MoneyPuck`, `sdv_espn`, `CFBD`, `Open-Meteo`).
  - **Genuinely New Raw Information:** (1) Standardized NBA **expected player minutes** & rotation projections, (2) standardized **NCAAB/NCAAF injury tables**, (3) structured `RotoBaller` player news with exact announcement timestamps, (4) historical multi-book **second-level US retail line movement** & player prop markets (note: **no Pinnacle** on standard tier, and **no confirmation timestamp** on historical NHL goalies / NBA lineups).
  - **Verdict:** Sign up for **Free Discovery Lab (`\$0`)** first to test `2025–26` NBA expected minutes & standardized college injuries before spending a dollar on paid tiers.

---

## Phase 4 & 5 — Warehouse Infrastructure, Daily Refresh & Independent Researcher Access

- **Location & Permissions:** `/opt/quant-lab-v2/raw_warehouse/` (`root:quant-lab`, `0750` dirs / `0640` files).
- **Verified as unprivileged `quant-lab` (Claude Code & Codex):**
  - Native read-only Parquet access via `load_fundamental_parquet()` verified across all 5 sports (`NFL`, `NHL`, `NBA`, `NCAAB`, `NCAAF`).
  - Attempting to read `vendor_derived/` as `RAW_EVENT` raises `FundamentalContaminationError` (`T05` enforced).
  - Write access to `/opt/quant-lab-v2/raw_warehouse/`, and read access to `/opt/quant-lab-v2/prospective_holdout/`, `/opt/quant-lab-v2/data/sportsdataio_trial/`, and `/etc/polymarket-quant-*.env` all verified **DENIED (`PermissionError`)**.
- **Automated Daily Refresh:** `/etc/cron.d/quant-v2-raw-warehouse-daily` runs daily at `12:30 UTC` (`nice -n 15`, `POLARS_MAX_THREADS=1`, `--daily-only`), refreshing current-season tables across all 5 sports and preserving prior release manifests for rollback.
- **Model Family Enforcement (`RAW_DATA_PLAN.md`):**
  1. **Fundamental (`RAW_EVENT` + `RAW_BOX_STATS` + `ROSTER_AVAILABILITY` + `SCHEDULE_VENUE` ONLY):** Must build own team ratings, player valuations, shot xG, possession efficiency, and score distributions strictly from `/opt/quant-lab-v2/raw_warehouse/normalized/` (excluding `vendor_derived/`).
  2. **Enhanced:** Fundamental + named external rating (e.g., KenPom PIT or supplier xG), always paired against the identical Fundamental parent on matched games.
  3. **Market-Informed:** Fundamental/Enhanced + strictly timestamped odds, always paired against Fundamental parent + market-only baseline.

---

## Phase 6 — Additional Acquisition Recommendations (Zero Unauthorized Purchases Made)

| Priority | Source / Tier | Direct Signup Link | Verified 2026 Pricing | Historical Coverage | Specific Experiment Unlocked |
|---|---|---|---|---|---|
| **1 (`\$0` Free)** | **SportsDataIO Discovery Lab — Free Tier** | https://discoverylab.sportsdata.io/ | **`\$0`** (no credit card; personal non-commercial) | Last completed season (`2025–26`) across all 5 sports, **unscrambled** | Test NBA expected-minutes injury deltas, standardized NCAAB/NCAAF injury tables, and `2025–26` player prop benchmarks in Claude/Codex models |
| **2 (`\$5–\$10/mo`, Highest Raw-Data ROI)** | **CFBD + CBBD Patreon Tier 2 or Tier 3** *(one membership covers both APIs)* | https://www.patreon.com/collegefootballdata (tiers: https://collegebasketballdata.com/api-tiers) | **`\$5/mo`** Tier 2 (`30,000` calls/mo) or **`\$10/mo`** Tier 3 (`75,000` calls/mo + GraphQL) | CFB & CBB `2014–2027` | Unlocks full multi-season CBBD per-game substitution/lineup/shooting-profile ingestion, CFB historical game weather, and unlimited daily refreshes without the `1,000` calls/mo cap |
| **3 (`\$30–\$59/mo`, Best Sharp CLV Upgrade)** | **The Odds API — 20K or 100K Plan** *(evaluation/market-informed only; strictly excluded from fundamental models)* | https://the-odds-api.com/ | **`\$30/mo`** (`20,000` credits) or **`\$59/mo`** (`100,000` credits) | Live + historical odds since `2020` across Pinnacle (EU) + US books | Resolves `BLK-001` (`1` credit left); restores prospective `T-24h..Close` Pinnacle sharp CLV benchmarking across all 5 sports |
| **4 (Optional, Targeted NBA Lineup Depth)** | **BigDataBall NBA Play-by-Play** *(only if ESPN/NBA-Stats substitution parser leaves >2% ambiguous 5-man lineups)* | https://www.bigdataball.com/datasets/nba-data/ | **`\$40/season`** historical CSV or **`\$25/mo`** in-season | `2015–2026` NBA PBP with pre-reconciled 10-player on-court lineup columns | Direct RAPM / 5-man lineup on/off estimation if free PBP stint reconstruction shows significant ambiguity |
| **Defer / Do NOT Buy Now** | **SportsDataIO Commercial Live / Sportradar / Stats Perform / Genius Sports** | https://sportsdata.io/ / https://www.statsperform.com/ | **`\$500–\$5,000+/mo`** (enterprise contracts) | Multi-year commercial feeds | **Not justified** until our own fundamental models built on this `76.7M`-row free warehouse demonstrate statistically credible positive CLV on prospective blind holdout |

---

## Addendum — DEC-017 9-Point Review Corrections & Verification Evidence (`2026-12-22T21:38Z`)

All nine issues identified during independent GitHub review of DEC-017 were corrected and verified live on `seeker-02` prior to the first scheduled `12:30 UTC` daily refresh:

1. **Historical dataset preservation on `--daily-only`:** `run_bulk_ingestion(..., daily_only=True)` loads `active_manifest.json` keyed by `dataset_key`, carries forward every unchanged historical dataset (`CARRIED_FORWARD_HISTORICAL`), and overlays only refreshed current-season datasets. Live proof (`raw_v2_20261222T213826Z_228356`): `404/404` datasets preserved (`370` carried forward + `34` live-checked; `0` dropped).
2. **Stale-cache defeat & live freshness checks:** `download_to_immutable(..., refresh_live=True)` sends `If-None-Match` / `If-Modified-Since` across every current-season provider, handles `304 Not Modified`, archives changed raw payloads under `revisions/`, and re-normalizes whenever SHA-256 changes. Live proof: `3` `UPDATED_NEW_HASH` + `31` `VERIFIED_FRESH_UNCHANGED_HASH` across all 5 sports (`10` CFBD/CBBD calls used; `823/1,000` remaining).
3. **Immutable content-addressed storage (`objects/sha256/`):** Every normalized Parquet object is written once under `objects/sha256/<ab>/<sha256>.parquet` (`chmod 0440`) and never mutated across releases. Convenience paths under `normalized/.../part.parquet` are atomic symlinks switched only on verified promotion. Historical replay verified as `quant-lab`: prior release `raw_v2_20261222T213600Z_619619` (`403` datasets, `76,748,292` rows) verified `403/403` hashes & row counts even after two subsequent releases.
4. **Strict atomic promotion gate & rollback:** Any provider error, partial failure, missing object, hash mismatch, or row-sum discrepancy blocks promotion (`promoted: false`), logs a diagnostic under `manifests/failed/`, and leaves `active_manifest.json` + all symlinks on the last-known-good release. `rollback_to_release()` atomically restores any prior release.
5. **Exact row-sum reconciliation (`76,735,707` vs `76,748,292`):** Confirmed the exact `12,585`-row difference was the post-manifest `nhl_api_shifts` pilot. `nhl_api_shifts` is now built directly into `raw_data_warehouse.py` and `assert_manifest_invariants()` enforces `sum(rows_by_sport.values()) == manifest["total_rows"]`: migration release `raw_v2_20261222T213600Z_619619` reconciled to exact `76,748,292` rows, and expanded release `raw_v2_20261222T213826Z_228356` reconciles to exact **`78,045,598`** rows (`NBA 14,856,831 + NCAAB 47,326,303 + NCAAF 4,007,353 + NFL 3,597,625 + NHL 8,257,486`).
6. **Expanded Official NHL API shift history:** Expanded politely (`4` workers, `0.04s` throttle, `$0` public NHL REST API) from `16` games (`12,585` rows) to **`1,722` NHL games (`1,309,891` shift rows)**: full `2025` season **`1,394 / 1,394` games (`100.0%`, `1,061,857` rows, `0` failures)** + current `2026` season **`328` games with published shifts (`248,034` rows, `0` HTTP failures; `261` remaining 2026 MoneyPuck IDs had empty/unpublished NHL shift payloads)**.
7. **Lifecycle regression tests:** `tests/test_raw_data_warehouse.py` expanded to `9/9` passing tests covering full backfill -> daily refresh, stale cache (`304` + changed payload revisions), provider HTTP 500 & partial ingestion blocking promotion, content-addressed historical replay, rollback, and tamper detection.
8. **Independent `quant-lab` agent hash reproduction:** Verified live as unprivileged `quant-lab` via `verify_release_manifest()` on `raw_v2_20261222T213826Z_228356`: **`404/404` SHA-256 hashes, `404/404` Parquet row counts, and `404/404` symlinks verified (`failures_count: 0`)**.
9. **Honest Claude & Codex `RD05–RD08` acknowledgment status:** Inspected live workspaces, git logs, active processes, and GitHub PRs at `2026-12-22T21:32Z`: **neither Claude Code (latest commit `7eba333` at `20:24Z`, currently running `exp004_nba_fundamental.py`) nor Codex (latest PR `#20` at `20:21Z`) has yet acknowledged `RD05–RD08` or referenced `/opt/quant-lab-v2/raw_warehouse/`.** Marked `RD05–RD08` transparently as `READY_UNACKNOWLEDGED` in `control/RAW_DATA_TRACKER.csv` and `control/agents/{claude_code,codex}.json`.
