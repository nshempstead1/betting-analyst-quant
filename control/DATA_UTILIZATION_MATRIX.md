# Centralized Data Utilization Matrix — Live & 2025–2026 Rebuild (`REBUILD-2526-01-AG`)

- **Audited & Verified (UTC):** `2026-12-24T18:42:13Z`
- **Verification Standard:** Programmatic `DatasetAccessTracker` receipts, live DEC-011 scoreboard (`2026-12-24T17:53:58Z`), and verified server hashes on `seeker-02`. Available files are NEVER counted as model usage.
- **Live Operations:** `19,143` forecasts, `2,526` official DEC-011 plays (`1,271` settled, `926` unique exposures), `POLYMARKET_LIVE_TRADING=0`, zero legacy records altered.

## 1. Data Source Acquisition vs. Actual Utilization

| Data Source | Active Release / Path | Volume | Live Inference Usage | Offline / V6 Rebuild Usage | Verification Status |
|---|---|---|---|---|---|
| **Raw Sports Warehouse** | `raw_v2_20261224T123054Z_622015` (`/opt/quant-lab-v2/raw_warehouse/`) | `78.06M` rows (`404+` Parquet files) | **28 live models** across all 3 providers (`AG V4.0/V4.1`, `Claude v3.1`, `Codex U02`) | **Antigravity V6:** `1270` files / `33,007,083` raw rows programmatically read & transformed | **VERIFIED** (`DatasetAccessTracker`) |
| **Official KenPom PIT Archive** | `/opt/quant-lab-v2/data/kenpom_official/archive_pit/` (`kenpom_pit_YYYY-MM-DD.csv`) | **`340` daily dates** (`2024-11-04..2026-12-23`, `151` new 2024–25 dates, `0/340` retro columns) + `2026-12-24` prospective advanced snapshot | **Live `ag_v4_1_enhanced_v4.1`** verified resolving `kenpom_pit_2026-12-23.csv` (`365` teams) | **Antigravity V6 NCAAB Enhanced** paired 2025 & 2026 evaluation + Claude/Codex offline | **FIXED & VERIFIED** (filename bug eliminated) |
| **SportsDataIO Discovery Lab v2** | `dlab_v2_20261224T001533Z_899705` (`/opt/quant-lab-v2/data/sportsdataio_discovery/`) | **`836,190` rows / `32` datasets** (`4,864` 2025 + `4,761` 2026 price-only export rows) | **0 live models** (historical 2025–26 season only; projections `UNVERIFIED_PIT` excluded) | **V5 Discovery Lab diagnostic** + **Antigravity V6** 2025 & 2026 consensus price benchmarks | **RECONCILED** (`provider_only_rows=100%`, descriptive benchmark) |
| **The Odds API v4 Warehouse** | `src/betting_analyst/odds_api_warehouse.py` | Starter `499/500` used (`1` credit left); `0` paid calls | **0** (awaiting owner purchase authorization) | Fixture-tested (`9/9` tests PASS); exact 2yr 5-sport budget = `760,380` credits (`named_7_books_4h`) | **READY — NO PURCHASE MADE** |
| **Polymarket US Live Order Books** | Live read-only Polymarket US REST API | `19,143` forecasts / `2,526` DEC-011 plays | **All active DEC-011 models** (`Antigravity`, `Claude`, `Codex`) | Prospective blind holdout & CLV tape | **CONFIRMED ACTIVE** (`POLYMARKET_LIVE_TRADING=0`) |

## 2. Programmatic Antigravity V6 Utilization & Incremental Evidence (`2025` & `2026`)

| Provider | Sport | Model | Sources Consumed | Files Read | Raw Rows Read | Train/Eval Games (`2025` / `2026`) | Fund / Enh Feats | WF 2025 LL | WF 2026 LL | Incremental Evidence |
|---|---|---|---|---:|---:|---|---:|---:|---:|---|
| **Antigravity** | **NFL** | `antigravity_v6.0` | `nflverse_pbp`, `nflverse_rosters`, `nflverse_schedules`, `dlab_price_only` | 54 | 1,402,471 | 2,973 (`284` / `251`) | 84 / 84 | 0.64217 | 0.61971 | Raw-only + V6 matchup/fatigue ablations |
| **Antigravity** | **NBA** | `antigravity_v6.0` | `sdv_espn_team_box`, `sdv_espn_player_box`, `past_close_odds`, `dlab_price_only` | 36 | 786,766 | 14,614 (`1,336` / `1,264`) | 86 / 86 | 0.60575 | 0.59652 | Raw-only + V6 matchup/fatigue ablations |
| **Antigravity** | **NHL** | `antigravity_v6.0` | `moneypuck_shots`, `sdv_nhl_pbp`, `past_close_odds`, `dlab_price_only` | 26 | 3,909,442 | 15,050 (`1,405` / `1,315`) | 77 / 77 | 0.67446 | 0.67095 | Raw-only + V6 matchup/fatigue ablations |
| **Antigravity** | **NCAAB** | `antigravity_v6.0` | `sdv_espn_team_box`, `sdv_espn_player_box`, `sdv_espn_pbp`, `kenpom_pit` (`340d`), `past_close_odds`, `dlab_price_only` | 1082 | 26,270,001 | 49,756 (`6,359` / `6,213`) | 80 / 89 | 0.49163 | 0.50943 | Paired KenPom PIT ΔLL: 2025=-0.00657, 2026=-0.00552 |
| **Antigravity** | **NCAAF** | `antigravity_v6.0` | `cfbd_games`, `cfbd_drives`, `cfbd_returning_production/recruiting/portal`, `past_close_odds`, `dlab_price_only` | 72 | 638,403 | 9,548 (`934` / `924`) | 72 / 72 | 0.48791 | 0.49641 | Raw-only + V6 matchup/fatigue ablations |

## 3. Live Multi-Provider Inventory & Peer Rebuild Status (`2026-12-24T17:53:58Z`)

| Provider | Live DEC-011 Models (Active) | Live Forecasts | Live Official Plays | Latest Live Write (UTC) | `REBUILD-2526-01` Status |
|---|---|---:|---:|---|---|
| **Antigravity** | `V4.0` + `V4.1` (5/5 sports, raw warehouse + fixed KenPom PIT `2026-12-23`) + Preserved Legacy | `2,207` | `1,428` | `2026-12-24T15:10:40Z` | **`REBUILD-2526-01-AG` EXECUTED (`V6` Research Offline Only; Not Promoted Live Yet)** |
| **Claude Code** | `v3.1` (4/5 sports active; `nhl_players_v3.1` `KeyError` pending) + `nhl_fundamental_v3.0` + Legacy | `14,811` | `463` | `2026-12-24T17:35:39Z` | **`WAITING_FOR_OWNER`** (`REBUILD-2526-01-CC` mirrored to `/opt/quant-lab-v2/workspaces/claude/PROJECT_CONTROL_CONTRACT/`) |
| **Codex (OpenAI)** | `U02` (15/15 sports × families active) + `v4.1` paper baselines | `2,125` | `635` | `2026-12-24T17:45:43Z` | **`WAITING_FOR_OWNER`** (`REBUILD-2526-01-CX`, Issue #24 open with `0` peer comments; mirrored to `/opt/quant-lab-v2/control/`) |

*(Note: Antigravity NEVER uses peer code/outputs in V6 and NEVER forges peer acknowledgments or runs peer refits on their behalf.)*
