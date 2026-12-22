# SportsDataIO Existing Credentials Audit: Discovery Lab, Replay, Field-Level Scrambling & 78M-Row Warehouse Comparison

**Audited (UTC):** `2026-12-22T21:42Z – 2026-12-22T21:45Z`  
**Credentials Tested:** Existing key at `/etc/polymarket-quant-sportsdataio.env` (`0600 root:root`; zero secrets printed or exposed; zero purchases made; all trial outputs kept isolated under `0700 root:root` `/opt/quant-lab-v2/data/sportsdataio_trial/`).  
**Ground Truth Baseline:** Centralized Raw Sports Data Warehouse `raw_v2_20261222T213826Z_228356` (`78,045,598` rows across `404` immutable Zstd Parquet datasets, `11–12` seasons across NFL, NHL, NBA, NCAAB, NCAAF).

---

## 1. Executive Verdict: What Our Existing Key Actually Grants

1. **Account Tier Proven Empirically:** Our installed key is a **Scrambled Free Trial key** on `api.sportsdata.io/v3/...`.
2. **Discovery Lab Access:** **NO (`HTTP 404` on `discoverylab.sportsdata.io/api/v3/...`; historical `2025` endpoints on `api.sportsdata.io` remain actively scrambled).** Accessing Free Discovery Lab (`\$0`, unscrambled `2025–26` last completed season) requires creating a separate personal key at https://discoverylab.sportsdata.io/.
3. **API Replay Access:** **NO (`HTTP 404` on all `replay.sportsdata.io` REST paths).** Replay (`https://sportsdata.io/developers/replay`) is free for integration testing only (1–7 day recorded windows, NOT multi-season backtesting) and requires launching a portal session interactively.
4. **Season Depth Authorized on Existing Key:**
   - **NFL & CFB:** `2025` & `2026` return `HTTP 200`; **`2019–2024` return `HTTP 401 Unauthorized`**.
   - **NBA, NHL, CBB:** `2025`, `2026`, `2027` return `HTTP 200`; **`2020–2024` return `HTTP 401 Unauthorized`**.
   - **Sharp Sportsbook Groupings (`G1000`):** **`HTTP 401 Unauthorized Sportsbook Grouping`**.
5. **Quarantine Decision Unchanged:** Because numeric stats, projections, odds, sportsbooks, splits, and most injuries/goalie pairings are actively scrambled on this key — and Trial terms prohibit production/modeling use — **zero data from this Trial key may enter any model, backtest, or warehouse release.**

---

## 2. Field-Level Empirical Audit: Genuine vs Scrambled (Cross-Checked Against 78.0M-Row Warehouse)

| Sport | Endpoint Tested | Seasons (`HTTP 200`) | Empirically Verified Status | Concrete Ground-Truth Proof vs `78.0M`-Row Warehouse |
|---|---|---|---|---|
| **NFL** | `ScoresByWeek/2025REG/1` | `2025` | **MIXED (Scores genuine; Odds perturbed)** | `15/15` exact final scores (`DAL 20 @ PHI 24`, `KC 21 @ LAC 27`, etc. = `1.000x`), while `OverUnder` perturbed (`47.7` vs `47.5`) and `PointSpread` offset (`-8.0` vs `-8.5`). |
| **NFL** | `ScoresByWeek/2026REG/1` | `2026` | **SCRAMBLED** | `0/15` exact scores; scores scaled **`~1.146x`**. |
| **NFL** | `PlayerGameStatsByWeek/2025REG/1` | `2025–26` | **SCRAMBLED** | Scaled **`~1.165x`**: Josh Allen `459.0` pass yds / `2.7` TD (real `394` / `2`); Patrick Mahomes `300.6` (real `258`); Lamar Jackson `243.5` (real `209`). |
| **NFL** | `PlayerGameProjectionStatsByWeek/2025REG/1` | `2025–26` | **SCRAMBLED** | Scaled **`~0.5x`**: Lamar Jackson `122.0` pass yds / `0.5` TD; Jalen Hurts `114.6` / `0.4` TD. |
| **NFL** | `stats/Injuries/{2025,2026}REG` | `2025–26` | **SCRAMBLED** | `100%` (`294/294` in 2025 W1; `443/443` in 2026 W15) `Status = "Scrambled"`. (`scores/Injuries` returns `404`.) |
| **NFL** | `GameOddsByWeek/2025REG/1` | `2025–26` | **SCRAMBLED** | Books named `"Scrambled"`; `DAL@PHI` spread `-12.7`, O/U `71.2` (real `-8.5`, `47.5`). |
| **NFL** | `Stadiums`, `Players` (bio), `DepthCharts`, `News` | Current | **MOSTLY GENUINE** (`InjuryStatus="Scrambled"`) | `60` stadiums with exact lat/lon/surface/type; `6,253` player bios genuine (`InjuryStatus="Scrambled"`); `3` RotoBaller news items with exact ET timestamps. |
| **NBA** | `GamesByDate` (`2025` & `2026`) | `2025–27` | **SCRAMBLED** | `2025-JAN-15` scaled `~0.45x` (`NY 56 @ PHI 53`, O/U `97.5`); `2026-JAN-15` scaled `~0.94x` (`MEM 104 @ ORL 111` vs real `111–118`). |
| **NBA** | `PlayerGameStatsByDate` (`2025` & `2026`) | `2025–27` | **SCRAMBLED** | `2026-JAN-15` scaled `~0.55x` (`Luka Dončić min=17 pts=19.0`). |
| **NBA** | `PlayerGameProjectionStatsByDate` (`2026-DEC-22`) | `2025–27` | **SCRAMBLED** | Scaled **`~1.6x`**: Shai Gilgeous-Alexander `min=62, pts=52.2`; Cooper Flagg `min=58, pts=43.7`. |
| **NBA** | `StartingLineupsByDate` (`2025` & `2026`) | `2025–27` | **MIXED (Names genuine; `LineupStatus="Scrambled"`)** | `2026-JAN-15 MEM@ORL`: **10/10 starters matched ESPN `sdv_espn_player_box` exactly**, but `LineupStatus="Scrambled"` and **NO confirmation timestamp field exists**. |
| **NBA** | `Players` (injuries) | Current | **SCRAMBLED** | All `527/527` players flagged `InjuryStatus="Scrambled"`, `InjuryBodyPart="Scrambled"`. |
| **NBA** | `News` (`14` items) & `DepthCharts` (`30` teams) | Current | **GENUINE** | Real RotoBaller headlines + exact ET `Updated` timestamps (`"Stephen Curry Questionable vs. Mavericks"` at `2026-12-22T08:24:18`). |
| **NHL** | `GamesByDate` & `PlayerGameStatsByDate` | `2025–27` | **SCRAMBLED** | `2025-JAN-15` scores `1–2`, O/U `3.5` (`~0.55x`); `2026-DEC-21` `STL@FLA` `11–8` vs real `7–5` (`~1.6x`); player names replaced with literal `"Scrambled"`. |
| **NHL** | `StartingGoaltendersByDate` | `2025–27` | **SCRAMBLED (Current pairings & jerseys)** | `2026-DEC-21` paired `TOR` with `Sergei Bobrovsky`, `FLA` with `Jacob Markstrom`, `CBJ` with `Cam Talbot`, `PHI` with `Joseph Woll`. `2026-JAN-15` had `0/10` team mismatches but scrambled jerseys (`104`, `110`, `137`) and **no confirmation timestamp**. |
| **NHL** | `News` (`20` items) | Current | **GENUINE** | Real RotoBaller injury alerts + ET timestamps (`"Ilya Sorokin Day-to-Day with Lower-Body Injury"` at `2026-12-22T09:08:19`). |
| **CBB** | `GamesByDate`, `PlayerGameStatsByDate`, `InjuredPlayers` | `2025–27` | **SCRAMBLED** | `2025-FEB-15` scores scaled `~0.4x` (`26–31`, O/U `52.9`); `183` injured players all `InjuryStatus="Scrambled"`, `InjuryBodyPart="Scrambled"`; `News` returns `404`. |
| **CFB** | `GamesByWeek` & `PlayerGameStatsByWeek` | `2025–26` | **SCRAMBLED** | `2025 W1` scores & O/U scaled (`FORDM 6 @ BOSCOL 49`, O/U `40.1`); `News` returns `404`. |
| **CFB** | `InjuredPlayers` (`633` rows) | Current | **UNEXPECTEDLY UNSCRAMBLED SCHEMA** | Returned `0` `"Scrambled"` strings: `Questionable (394)`, `Out (235)`, `Probable (3)`, `Doubtful (1)` + real body parts (`Knee: 33`, `Ankle: 11`, `Concussion: 4`, etc.) + `InjuryStartDate`. *Still quarantined under Trial ToS — proves schema richness before any Discovery Lab / paid decision.* |
| **All 5** | `ActiveSportsbooks`, `BettingSplitsByGameId`, `GameOddsLineMovement` | `2025–27` | **SCRAMBLED** (timestamps genuine) | All `17` sportsbooks named `"Scrambled"`; splits exceed `100%` (`126%`/`136%`); line-movement `Created`/`Updated` second-level ET timestamps are structurally genuine. |

---

## 3. Head-to-Head Comparison Against Our `78.0M`-Row Free Raw Warehouse (`raw_v2_20261222T213826Z_228356`)

| Data Domain | Already In Our Free `78.0M`-Row Warehouse? | Available Unscrambled on Existing SDIO Key? | Incremental Modeling Value of Paid / Discovery Lab SDIO |
|---|---|---|---|
| **Play-by-Play, Drives, Shots, Coordinates** | **YES — 11–12 seasons (`78.0M` rows)** (`nflverse`, `MoneyPuck` raw shots, `sdv_nhl_pbp`, `sdv_espn_pbp`, `sdv_nba_stats_pbp`, `cfbd_drives`) | **NO** (scrambled & only 2–3 seasons) | **ZERO** — our free warehouse is deeper (`11–12` vs `2–3` seasons), richer, and 100% unscrambled. |
| **Player & Team Box Scores / Snaps / Shifts** | **YES — 10–12 seasons** (`nflverse` snaps + participation + weekly stats, `1.31M` NHL API shifts, `sdv_espn` NBA/NCAAB player & team boxes) | **NO** (scrambled) | **ZERO** — duplicates free warehouse at lower depth. |
| **Rosters, Transfers, Recruiting, Coaches, Venues, Weather** | **YES — 6–12 seasons** (`nflverse` rosters/depth charts/weather, `CFBD`/`CBBD` rosters/portal/recruiting/coaches/venues, Open-Meteo) | Reference metadata only (`Stadiums`/`DepthCharts`) | **NEGLIGIBLE** — already covered in free warehouse. |
| **NBA Expected Player Minutes (`PlayerGameProjectionStats`)** | **NO** (not in free warehouse) | **NO** (scrambled `~1.6x`, e.g., `min=62`) | **HIGH** — expected minutes & rotation shifts are a primary driver of NBA injury impact. Test first via **Free Discovery Lab (`\$0`, `2025–26`)**. |
| **Standardized College Injuries (`CFB` & `CBB` `InjuredPlayers`)** | **NO** (`CFBD` & `CBBD` lack injury tables; only prospective ESPN captures) | **CFB unscrambled (`633` rows, Trial-quarantined); CBB scrambled** | **HIGH for NCAAF/NCAAB** — standardized injury table fills a genuine gap vs our warehouse. Test first via **Free Discovery Lab (`\$0`, `2025–26`)**. |
| **Timestamped Player News (`RotoBaller` `News`)** | **NO** (we poll official NBA PDFs / DailyFaceoff / ESPN every 15m prospectively) | **YES (NFL/NBA/NHL; Trial-quarantined)** | **MEDIUM (prospective alert / red-flag filter)** — structured player-ID-linked news with exact ET announcement timestamps. |
| **Historical Second-Level US Retail Line Movement & Player Props** | **PARTIAL** (free ESPN open/close for 4 sports; no multi-book intra-day path or historical prop archive; no Pinnacle) | **NO** (scrambled books & prices; Pinnacle `401`) | **MEDIUM–HIGH (market-informed / prop research ONLY; NOT fundamental)** — test `2025–26` via **Free Discovery Lab (`\$0`)**; still **cannot** replace The Odds API for live Pinnacle CLV. |
| **Historical NHL Goalie / NBA Lineup *Confirmation Timestamps*** | **PROSPECTIVE ONLY** (starting `2026-12-22` via 15m collector) | **NO** (field does not exist in SDIO schema) | **ZERO historically** — SDIO has `Confirmed: true/false` without a per-player confirmation timestamp. |

---

## 4. Recommended Next Step (Zero Spend Required)

1. **Do NOT purchase any SportsDataIO commercial subscription now** — ~85% of its endpoints duplicate our superior `78.0M`-row (`11–12` season) free warehouse, and our existing key is confirmed to be a Scrambled Free Trial key (`0` modeling eligibility).
2. **Before paying for anything at SportsDataIO**, create a **free (`\$0`, no credit card) personal Discovery Lab key** at https://discoverylab.sportsdata.io/ (isolated into `/opt/quant-lab-v2/data/sportsdataio_discovery/` via `src/betting_analyst/sportsdataio_isolated.py`) to obtain **real, unscrambled `2025–26`** data exclusively for the 3 genuine gaps above:
   - NBA `PlayerGameProjectionStatsByDate` (expected minutes)
   - Standardized `CBB` & `CFB` `InjuredPlayers`
   - Second-level `2025–26` US retail line movement & NFL/NBA player props
3. Keep `/opt/quant-lab-v2/data/sportsdataio_trial/` strictly quarantined (`0700 root:root`, `quant-lab` DENIED) and hard-blocked from all training, backtesting, warehouse, and prospective holdout pipelines.
