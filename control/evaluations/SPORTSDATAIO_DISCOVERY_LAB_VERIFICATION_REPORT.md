# SportsDataIO Discovery Lab (5-Sport Free Keys) — Independent Verification & Integration Report

**Verification Timestamp (UTC):** `2026-12-22T22:29:40Z`  
**Host:** Hetzner `seeker-02`  
**Owner Authorization:** Five separate free personal SportsDataIO Discovery Lab API keys installed by owner via `/root/setup-discovery-lab-keys.sh` into `/etc/polymarket-quant-sportsdataio-discovery.env` (`0600 root:root`, `quant-lab` read access **DENIED**).  
**Credentials & Safety Check:** Existing scrambled trial key (`/etc/polymarket-quant-sportsdataio.env`, `/opt/quant-lab-v2/data/sportsdataio_trial/` `0700 root:root`), KenPom key, CFBD/CBBD key, The Odds API key (`1` credit untouched), live trading flag (`POLYMARKET_LIVE_TRADING=0`), and production services (`polymarket-quant-dashboard`, `polymarket-quant-daemon`) were **NOT modified**. Zero secrets logged, printed, or committed.

---

## 1. Key Authentication, Endpoint Base URL & Historical Coverage

SportsDataIO Discovery Lab keys authenticate strictly against the Discovery Lab base path:
- **Authorized Base URL:** `https://api.sportsdata.io/api/{sport}/{fantasy,odds}/json/...`
- **Standard `/v3/{sport}/...` URL:** Returns `HTTP 401` for Discovery Lab keys (verified empirically; `verify_discovery_lab_keys.py` was updated to probe `/api/{sport}/{fantasy,odds}/json/...`).

| Sport | Env Variable | Auth Status | Authorized Season | Earlier / Current Seasons | Available Endpoints (`/fantasy` + `/odds`) | Ground-Truth Unscrambled Proof (vs `78.0M`-row Warehouse) |
|---|---|---|---|---|---|---|
| **NFL** | `SPORTSDATAIO_DISCOVERY_NFL_KEY` | **HTTP 200 OK** | **`2025` (`2025REG` + `2025POST`)** | `2021–2024`, `2026` → `401` | **33** (`scores`, `stadiums`, `PlayerGameProjectionStatsByWeek`, `GameOddsByWeek`, `GameOddsLineMovement`, `PlayerGameStatsByWeek`, etc.) | **100% UNSCRAMBLED (`1.000x` exact vs `nflverse`):** Josh Allen `394.0 pass / 2.0 TD / 30.0 rush`, Patrick Mahomes `258.0 / 1.0 / 57.0`, Lamar Jackson `209.0 / 2.0 / 70.0`. Real `Consensus` line movement (`8,097` second-level ticks on Game `19039`, `2025-05-12` to 12s pre-kickoff `2025-09-04`). |
| **NBA** | `SPORTSDATAIO_DISCOVERY_NBA_KEY` | **HTTP 200 OK** | **`2026` (`2025–26` season)** | `2022–2025` → `401` | **22** (`Games`, `PlayerGameProjectionStatsByDate`, `GameOddsByDate`, `GameOddsLineMovement`, `PlayerGameStatsByDate`, etc.) | **100% UNSCRAMBLED:** `2026-JAN-15 MEM@ORL 111–118` exact match; real unscrambled **Expected Player Minutes & Projections** (`318`/day: Luka Doncic `37m / 32.85 pts`, Shai Gilgeous-Alexander `35m / 32.79 pts`, Giannis Antetokounmpo `33m / 31.12 pts`); real `Consensus` odds (`495` ticks/game). |
| **NHL** | `SPORTSDATAIO_DISCOVERY_NHL_KEY` | **HTTP 200 OK** | **`2026` (`2025–26` season)** | `2022–2025` → `401` | **21** (`Games`, `PlayerGameProjectionStatsByDate`, `GameOddsByDate`, `GameOddsLineMovement`, `PlayerGameStatsByDate`, etc.) | **100% UNSCRAMBLED:** `2026-JAN-15 VAN@CBJ 1–4` exact match; real unscrambled **Projected Goalies & Skaters** (`863`/day: Kevin Lankinen `57m / 26.34 SA / 2.70 GA`, Elvis Merzlikins `58m / 24.37 SA / 2.52 GA`); real `Consensus` odds (`531` ticks/game). |
| **NCAAB** | `SPORTSDATAIO_DISCOVERY_CBB_KEY` | **HTTP 200 OK** | **`2026` (`2025–26` season)** | `2022–2025` → `401` | **20** (`Games`, `GameOddsByDate`, `GameOddsLineMovement`, `Stadiums`, `TeamSeasonStats`, `PlayerSeasonStats`, etc.) | **100% UNSCRAMBLED:** `2026-FEB-15 Maryland@Rutgers 57–68` exact match; `6,516` games, `5,665` `Consensus` odds rows (`86` ticks/game). **Gap:** No `InjuredPlayers` endpoint on Discovery Lab (`Players` returns `injured=0`). |
| **NCAAF** | `SPORTSDATAIO_DISCOVERY_CFB_KEY` | **HTTP 200 OK** | **`2025` (`2025` season)** | `2021–2024`, `2026` → `401` | **23** (`Games`, `Stadiums`, `TeamSeasonStats`, `PlayerSeasonStats`, `GameOddsByWeek`, `GameOddsLineMovement`, etc.) | **100% UNSCRAMBLED:** `893` games, `246` stadiums, `230` team season stat rows, `12,862` player season stat rows, `934` `Consensus` odds rows. **Gap:** `InjuredPlayers` returns `HTTP 404` on Discovery Lab. |

---

## 2. Empirical Rate Limits & Resumable Completion Schedule

- **Observed Quota Limit:** `HTTP 403` `"Out of call volume quota. Quota will be replenished in 23:47:18."` (`Retry-After: ~85638`) — approximately **~250 API calls per rolling 24 hours per sport key**.
- **Short-Circuit & Resumable Design:** `src/betting_analyst/discovery_lab_ingest.py` caches every raw JSON response on disk (`raw_json/`) and immediately short-circuits any sport key upon hitting `HTTP 403` without wasting retries.
- **Automated Completion Cron:** `/etc/cron.d/quant-v2-discovery-lab-resume` runs daily at `00:15 UTC` (`nice -n 15`, `flock`, `POLARS_MAX_THREADS=1`) to finish remaining cached dates/games across NBA (`~54` remaining dates), NHL (`~81` remaining dates), NFL (`~210` remaining line-movement games), and CBB (`3` remaining bulk reference endpoints: `stadiums`, `team_season_stats`, `player_season_stats`). Once `100%` cached, the job becomes a zero-API-call no-op.

---

## 3. Integrated & Validated Parquet Datasets (`/opt/quant-lab-v2/data/sportsdataio_discovery/`)

**Manifest Published (UTC):** `2026-12-22T22:29:40Z`  
**Total Integrated (Pass 1):** **18 Zstd Parquet datasets · `422,126` rows · `9.47 MB`**  
**Independent `quant-lab` Verification:** `18/18` SHA-256 hashes & exact row counts matched as unprivileged user `quant-lab`; writes **DENIED** (`0750 root:quant-lab`, Parquet files `0440`); secret env files & quarantined `sportsdataio_trial/` **DENIED**.

| Sport | Season | Dataset | Data Class (Governance) | Rows | Bytes | Coverage Status (Pass 1) | SHA-256 (prefix) |
|---|---|---|---|---:|---:|---|---|
| **NFL** | `2025` | `scores` | `SCHEDULE_VENUE` | `272` | `27,661` | **100% Complete** | `98f4acdc…` |
| **NFL** | `2025` | `stadiums` | `SCHEDULE_VENUE` | `60` | `6,594` | **100% Complete** | `b78c7f67…` |
| **NFL** | `2025` | `player_game_projections` | `VENDOR_DERIVED` | `14,659` | `418,261` | **100% Complete (`2025REG+POST`)** | `2afcf5be…` |
| **NFL** | `2025` | `game_odds` | `MARKET_PRICE` | `285` | `22,529` | **100% Complete (`2025REG+POST`)** | `74569c48…` |
| **NFL** | `2025` | `game_odds_line_movement` | `MARKET_PRICE` | `286,987` | `6,035,859` | Partial (~75/285 games; ~210 queued for auto-resume) | `852a5d48…` |
| **NBA** | `2026` | `games` | `SCHEDULE_VENUE` | `1,239` | `38,063` | **100% Complete (`2025–26`)** | `7e665de1…` |
| **NBA** | `2026` | `player_game_projections` | `VENDOR_DERIVED` | `28,824` | `1,233,684` | Partial (~110/164 dates; ~54 queued for auto-resume) | `1b78e1d3…` |
| **NBA** | `2026` | `game_odds` | `MARKET_PRICE` | `791` | `42,400` | Partial (~110/164 dates; ~54 queued for auto-resume) | `0e6931e9…` |
| **NHL** | `2026` | `games` | `SCHEDULE_VENUE` | `1,313` | `36,385` | **100% Complete (`2025–26`)** | `4a0285b5…` |
| **NHL** | `2026` | `player_game_projections` | `VENDOR_DERIVED` | `59,714` | `1,121,882` | Partial (~86/167 dates; ~81 queued for auto-resume) | `85ca164e…` |
| **NHL** | `2026` | `game_odds` | `MARKET_PRICE` | `636` | `34,037` | Partial (~86/167 dates; ~81 queued for auto-resume) | `a55848e2…` |
| **NCAAB** | `2026` | `games` | `SCHEDULE_VENUE` | `6,516` | `194,473` | **100% Complete (`2025–26`)** | `13e09a10…` |
| **NCAAB** | `2026` | `game_odds` | `MARKET_PRICE` | `5,665` | `212,902` | **100% Complete (`130/130` game dates)** | `7281ae8f…` |
| **NCAAF** | `2025` | `games` | `SCHEDULE_VENUE` | `893` | `86,725` | **100% Complete** | `a05f0e84…` |
| **NCAAF** | `2025` | `stadiums` | `SCHEDULE_VENUE` | `246` | `11,019` | **100% Complete** | `ad195552…` |
| **NCAAF** | `2025` | `team_season_stats` | `RAW_BOX_STATS` | `230` | `45,849` | **100% Complete** | `dd4662a5…` |
| **NCAAF** | `2025` | `player_season_stats` | `RAW_BOX_STATS` | `12,862` | `308,388` | **100% Complete** | `6ca33584…` |
| **NCAAF** | `2025` | `game_odds` | `MARKET_PRICE` | `934` | `51,406` | **100% Complete (`17/17` weeks)** | `d870f5d5…` |

---

## 4. Incremental Modeling Value & Strict Family Governance (`T05`)

### High-Value Unique Additions (Not Present in the `78.0M`-Row Free Warehouse)
1. **NBA `2025–26` Expected Player Minutes & Projections (`28,824` rows, expanding to 100% of dates):** Quantifies pre-game rotation availability and injury-adjusted minutes (`Minutes`, `Points`, `Usage`) — enables testing whether expected minutes close the gap on NBA market surprises.
2. **NHL `2025–26` Projected Starting Goalies & Skaters (`59,714` rows, expanding to 100% of dates):** Provides pre-game projected goalie starts (`GoaltendingMinutes`, `ShotsAgainst`, `GoalsAgainst`) to isolate starting-goalie impact vs team-only and MoneyPuck shot models.
3. **NFL `2025` Weekly Player Projections (`14,659` rows) + Second-Level Consensus Line Movement (`286,987` ticks, expanding to all `285` games):** Enables exact `T-24h`, `T-6h`, `T-1h`, `T-15m`, and `T-5m` horizon backtesting on `2025` NFL games without fabricating horizons.
4. **5-Sport `Consensus` Odds Cross-Checks:** Independent validation of historical opening/closing Consensus spreads, totals, and moneylines across `2025–26` (note: Discovery Lab returns `Sportsbook="Consensus"` only — not individual Pinnacle/Circa lines).

### Mandatory Family Separation Rules (Strictly Enforced)
- **`FUNDAMENTAL` models MUST NOT consume `VENDOR_DERIVED` (`player_game_projections`) or `MARKET_PRICE` (`game_odds`, `game_odds_line_movement`)** — pure fundamental models must remain strictly built from raw sporting events in `/opt/quant-lab-v2/raw_warehouse/`.
- **`ENHANCED` models** may test `player_game_projections` (`VENDOR_DERIVED`) in isolated ablation experiments against the frozen `FUNDAMENTAL` baseline on identical `2025`/`2025–26` game IDs.
- **`MARKET_INFORMED` / Horizon Evaluation** may use `game_odds` and `game_odds_line_movement` (`MARKET_PRICE`) with strict point-in-time timestamp cutoffs (`Updated_utc < scheduled_start_utc`).
- **Zero Public Exposure:** Personal Discovery Lab data resides strictly on `seeker-02` (`/opt/quant-lab-v2/data/sportsdataio_discovery/`, `0750 root:quant-lab`) and is NEVER committed to GitHub or served via any web API.
