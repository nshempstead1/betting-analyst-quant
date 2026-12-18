# Phase 1 — Infrastructure & Data Source Audit

**Audit Date:** 2026-12-17 UTC  
**Branch:** `research/shared-data-eval-foundation`  
**Scope:** Existing repository (`betting-analyst-quant`) + read-only architecture inspection of `seeker-02` (`/opt/betting-analyst-quant`, `/var/lib/edge-comparison`, `/opt/quant-lab-v2`).  
**Safety Compliance:** Strictly read-only. No secrets, `.env` contents, signing headers, account balances, or order endpoints were accessed or logged.

---

## 1. Executive Summary & Server Architecture

The platform currently runs three separate data/cache silos on `seeker-02` (Ubuntu 24.04):
1. **Production Dashboard & Scanner (`/opt/betting-analyst-quant`)**: `polymarket-quant-dashboard.service` (loopback `:8787`), `polymarket-quant-daemon.service` (24x7 read-only scanner/grader), caches in `/opt/betting-analyst-quant/data/cache/` (`~50` flat CSV/JSON/Parquet files), ledgers in `data/paper_trades/`. Python `.venv` currently has `pandas`, `numpy`, `scipy`, `xgboost`, `sklearn`, `requests` (**missing `duckdb` and `pyarrow`** — must be installed in research venv before server rollout).
2. **Three-Model Public Comparison (`/var/lib/edge-comparison`)**: `edge-comparison.timer` (10-min cadence) maintains a **duplicated copy** of `nba_games.csv`, `ncaab_games.csv`, `nfl_games.csv`, `nhl_games.csv`, `pregame_injuries_*.json`, `pregame_weather_*.json`, `claude_fit_*.pkl`, plus `latest.json` and `history.json`.
3. **Quant Lab V2 Research Controller (`/opt/quant-lab-v2`)**: `quant-lab-controller.service` + `quant-lab-forward-tape.timer` (30-min cadence capturing Pinnacle Direct Arcadia odds & mirroring live pregame caches into `/opt/quant-lab-v2/data/forward_tape/`), isolated provider workspaces under `/opt/quant-lab-v2/workspaces/{claude,gemini,openai}`, and SQLite controller state (`controller.sqlite3`).

### Production Serving Defaults vs. `AGENTS.md` Drift
`AGENTS.md` still lists older model versions (`ncaab_v5`, `nba_v1`, `nhl_v1`, `nfl_v1`, `nfl_props_v1`), whereas actual serving defaults in `src/betting_analyst/pm_us_paper.py` (`DEFAULT_SPORT_CONFIGS`) and `configs/models/INCUMBENT_FREEZE.json` (frozen `2026-12-17T21:28:12Z`) are:
- **NCAAB:** `configs/models/ncaab_v8.json` (`78` features, `45%` live KenPom blend)
- **NBA:** `configs/models/nba_v6.json` (`56` features)
- **NHL:** `configs/models/nhl_v6.json` (`53` features)
- **NFL:** `configs/models/nfl_v6.json` (`30` features)
- **NFL Player Props:** `configs/models/nfl_props_v4.json` (Zero-Inflated Gamma / NegBin / Poisson + regime shift acceleration)

---

## 2. Complete Data Source Inventory (8 Domains)

| Domain | Provider | Existing Integration | Historical Coverage (Observed Local/Server) | Key Available Fields | Update Frequency | Missing Data / Gaps | Timestamp Reliability | Licensing / Redistribution | Cost | Credentials Configured? |
|---|---|---|---|---|---|---|---|---|---|---|
| **NFL** | `nflverse` (`nflreadpy`) | `stage3_ingest.py` (`fetch_and_cache_nfl`) | `1,901` games (`2020-09-10`–`2026-12-14`, 7 seasons) | Schedules, scores, PBP EPA/CPOE/success/sack, `home_qb_id`/`away_qb_id`, `roof`, `temp`, `wind`, `market_spread_home`, `market_total`, `market_fair_prob_home` | Daily / post-game via daemon | No historical pregame opening/T-24h/T-6h odds; no timestamped weekly injury reports joined; `home_qb_id` is post-game actual starter; `temp`/`wind` are kickoff actuals | **Low for pregame**: game date only, no publication/available-at timestamps for QB/weather/odds | Open (CC-BY-4.0 / MIT); safe to cache | Free | Not required |
| **NFL (Pregame)** | ESPN Injuries + Open-Meteo Forecast | `pregame_intel.py` (`fetch_nfl_injury_impacts`, `fetch_nfl_stadium_weather`) | Live snapshot only (`pregame_injuries_nfl.json`, `pregame_weather_nfl_*.json`) | Player status (Out/Doubtful/Questionable), hourly forecast temp/wind/precip | Cached 15–60 min; mirrored every 30 min by `forward_tape` | No historical pregame injury or weather forecast archive prior to Dec 15, 2026 | **Medium (forward)**: fetch UTC saved in `forward_tape`; no ESPN report publish ts | ESPN: informal/no redistribution; Open-Meteo: CC-BY-4.0 non-commercial | Free | Not required |
| **NBA** | `nba_api` / ESPN / SportsDataverse | `stage3_ingest.py` (`fetch_and_cache_nba`, `_build_nba_rotation_features`) | `5,306` games (`2022-10-18`–`2026-12-15`, 5 seasons) | Boxscores, Four Factors, pace, rest/B2B/3-in-4, causal `g-1` rotation missed-pts proxy (`rot_missed_pts_pre`) | Daily / post-game | **Zero historical sportsbook odds**; **zero historical official NBA injury reports**; no play-by-play lineup stints | **Medium**: boxscore dates reliable, no tipoff-time injury timestamps | Public stats; official NBA injury PDFs public, attribution recommended | Free | Not required |
| **NBA (Pregame)** | ESPN Injuries + `nba_api` season impacts | `pregame_intel.py` (`fetch_nba_injury_impacts`) | Live snapshot only (`pregame_injuries_nba.json`, `pregame_nba_player_impacts_2027.json`) | Active injuries, season-to-date BPM/net impact proxy | Cached 15–60 min | Official NBA timestamped PDF injury reports (`1:30/5:30/8:30 PM ET`) not yet parsed; no historical archive | **Low**: live scrape only, no official report publication timestamp | Informal public endpoint; do not redistribute raw feeds | Free | Not required |
| **NCAAB** | Bart Torvik (`super_sked.csv`) + ESPN/SDV fallback | `ncaab_data.py` (`fetch_and_cache_ncaab`) | `13,506`–`13,552` D1 games (`2024-11-04`–`2026-12-16`, 3 seasons) | Scores, possessions, Four Factors (`eFG%`, `TOV%`, `ORB%`, `FTr`), conference, neutral site, `bt_public_home_prob` | Daily | **Zero historical sportsbook odds**; only 3 seasons cached (2025–2027); no player rosters/transfers/injuries; no play-by-play | **Medium**: date-level only; neutral-site tags occasionally disagree with exchange home/away order | Bart Torvik: public non-commercial; do not bulk-redistribute | Free | Not required |
| **NCAAB (Ratings)** | KenPom CSV + ESPN BPI fallback | `ncaab_data.py` (`load_optional_kenpom_csv`, `fetch_espn_ncaab_bpi_cached`) | **Single static snapshot** (`data/kenpom_ratings.csv`, `2026-12-15`, 365 teams) + `ncaab_bpi.json` | `AdjEM`, `AdjOE`, `AdjDE`, `AdjTempo` (+ ranks) | Manual CSV export (last updated Dec 15) | **Zero point-in-time historical archive** (`archive` endpoint requires paid KenPom API); missing Four Factors/Height/Experience | **Fail for historical backtests**: static file has no daily historical snapshots | **Proprietary / Strict**: KenPom ToS prohibits public redistribution or committing raw data to GitHub (`.gitignore` enforced) | Web sub active; Official API `$145/yr` (`~$120.05` prorated) — **not purchased** | `KENPOM_API_KEY`: **NOT configured** |
| **NHL** | Official NHL Stats REST API + MoneyPuck | `stage3_ingest.py` (`fetch_and_cache_nhl`, `_build_nhl_advanced_and_goalie_features`) | `5,794` games (`2022-10-07`–`2026-12-15`, 5 seasons) + `57,940` MoneyPuck rows (`moneypuck_nhl_xg.parquet`) | Shots, goals, 5v5 Fenwick/Corsi-Close/PDO, MoneyPuck flurry/venue-adjusted xG & HDxG, goalie GSAx | Daily | **Zero historical sportsbook odds**; **no pregame confirmed starter timestamps** (uses post-game `gamesStarted==1`!); no skater injury history | **Low for goalies**: boxscore starter identity leaks post-puck-drop info into pregame backtests | NHL API: public; MoneyPuck: free with mandatory attribution (`MoneyPuck.com`) | Free | Not required |
| **NFL Player Props** | `nflverse` (`nflreadpy` weekly player stats) | `pm_us_props.py` (`fetch_and_cache_nfl_player_weeks`) | `33,771` player-weeks (`2025-09-04`–`2026-12-13`, 2 seasons) | Attempts, completions, pass/rush/rec yards, TDs, INTs, carries, targets, receptions, PPR fantasy pts | Weekly / daemon | Only 2 seasons (`2025–2026`); no snap counts/route participation/injury practice participation; no historical prop odds archive | **Medium**: week/game-date granularity; live ESPN injuries not archived historically | Open (`nflverse` CC-BY-4.0 / MIT) | Free | Not required |
| **Sportsbook Odds** | (a) The Odds API v4 (`eu`/`us`)<br>(b) Direct Pinnacle Arcadia Guest API<br>(c) ESPN Scoreboard Odds | `sharp_consensus.py`, `book_edge.py`, `research/quant_lab/forward_tape.py` | **Live snapshots only** (`pinnacle_direct_*.json`, `sharp_consensus_*.json`, `espn_odds_*.json`); forward tape started Dec 15, 2026 | ML, spreads, totals, select props across Pinnacle & sharp/US books | Pinnacle Arcadia: 30-min tape + on-demand; Odds API: 1h TTL (currently out of credits) | **Zero multi-season historical odds** for NBA, NHL, NCAAB, or NFL multi-horizon (opening/T-24h/T-6h/T-60m/T-15m) | **High for forward tape** (UTC `as_of_utc` stamped); **Absent historically** | Odds API: commercial ToS, no raw redistribution; Pinnacle Guest: unofficial public endpoint, no SLA | Odds API: paid tiers (`10 credits/region/market` for historical); Pinnacle Arcadia: `$0` | `/etc/polymarket-quant-odds.env` **exists** (Odds API credits currently exhausted) |
| **Polymarket US** | Polymarket US Public Retail Gateway (`gateway.polymarket.us/v1`) + Public WS | `pm_us_paper.py`, `pm_us_mm.py`, `pm_us_ws_recorder.py`, `comparison.py` | Forward snapshots since `2026-12-15` (`data/snapshots/`, `data/mm/`, `/var/lib/edge-comparison/history.json`) | Events, open markets, `bestBidQuote`/`bestAskQuote`, L2 book depth, lines, volume, settlement status | 10-min (`edge-comparison`) / daemon snapshots / WS recorder | No multi-season historical Polymarket US archive (exchange launched recently); prior CLV bug captured post-tipoff prices on 50/108 legacy paper rows (fixed `c54f9da`) | **High going forward** (`checked` / `live_quote_utc` UTC); **Compromised on pre-Dec-17 legacy paper CLV** | Public unauthenticated market data (CFTC-regulated US exchange); read-only safe | Free | Public market data needs **no keys** (`/etc/polymarket-quant-account.env` exists on server; **strictly untouched**) |
| **Kalshi** | Kalshi Trade API v2 (`api.elections.kalshi.com/trade-api/v2`) | **NONE** (zero existing code in repo) | **0 rows** | Public markets, events, L2 orderbooks (YES bids + NO bids only), public trades, historical candlesticks | Not yet scheduled | Complete greenfield integration needed; must normalize bid-only book (`yes_ask = 1.00 - best_no_bid`) and exact contract settlement/OT/void rules | High (official exchange UTC timestamps & sequence/trade IDs) | Public unauthenticated read-only endpoints; subject to Kalshi Developer Agreement | Free for public market data | Not required for public market data (`KALSHI_API_KEY` not configured) |

---

## 3. Forensic Look-Ahead Bias Investigation (5 Required Audits)

### 3.1 Were historical NHL starting goalies known at prediction time?
- **Verdict: NO — CONFIRMED HINDSIGHT STARTER-IDENTITY LEAKAGE (High Severity).**
- **Code Evidence:** [`src/betting_analyst/stage3_ingest.py:1812-1859`](../../src/betting_analyst/stage3_ingest.py) fetches `api.nhle.com/stats/rest/en/goalie/summary` and selects starters via `g["started"] = (gamesStarted >= 1)` — a **post-game boxscore field**.
- **Mechanism:** While `_goalie_gsax()` updates cumulative saves/shots strictly *after* recording game `g`'s rating, knowing *which* goalie actually took the ice (e.g., surprise backup start or late scratch) is **not known at T-24h or T-6h** (and often not confirmed until warmups at T-30m). Live serving (`pregame_intel.py:729-773`) must approximate this with a starter/backup mixture, creating an optimistic backtest-to-live gap for `nhl_v6` (`home_goalie_gsax_pre`, `away_goalie_gsax_pre`, `goalie_gsax_diff_home`).
- **Required Remediation:** Separate `projected_lineups` (expected starter at `as_of_ts` from team start-share + B2B + injury report) from `confirmed_starters` (with explicit `published_ts` / `available_at_ts`). Historical backtests at T-24h/T-6h MUST NOT join post-game `gamesStarted == 1`.

### 3.2 Do NBA availability features use actual pregame reports?
- **Verdict: NO — CAUSAL `g-1` PROXY ONLY HISTORICALLY; UNVALIDATED LIVE SCRAPE AT SERVING TIME (Medium Severity — Train/Serve Mismatch).**
- **Code Evidence:** [`src/betting_analyst/stage3_ingest.py:1570-1705`](../../src/betting_analyst/stage3_ingest.py) (`_build_nba_rotation_features`) records players active in the prior 10 team games who missed **game `g-1`** (`rot_missed_pts_pre`, `rot_continuity_pre`).
- **Mechanism:** Strictly causal (zero future leakage), **but** it does not use actual pregame NBA injury reports. It misses every new game-day rest/injury scratch and every player returning from injury. Meanwhile, live serving (`pregame_intel.py:387-436`) applies ad-hoc ESPN injury point adjustments that were never trained or calibrated on historical official NBA injury reports (`ak-static.cms.nba.com/referee/injury/Injury-Report_YYYY-MM-DD_HHPM.pdf`).
- **Required Remediation:** Ingest official timestamped NBA injury report snapshots into `injuries` with exact `published_ts` (1:30/5:30/8:30 PM ET) and evaluate NBA availability features strictly as-of `available_at_ts <= cutoff_ts`.

### 3.3 Are historical KenPom ratings point-in-time?
- **Verdict: NO — SINGLE STATIC SNAPSHOT ONLY (High Risk if Backtested; Currently Unvalidated Train/Serve Gap).**
- **Code Evidence:** [`src/betting_analyst/ncaab_data.py:1147-1275`](../../src/betting_analyst/ncaab_data.py) loads `data/kenpom_ratings.csv` (one static `2026-12-15` file with no `as_of_date` column). [`src/betting_analyst/pm_us_paper.py:1418-1480`](../../src/betting_analyst/pm_us_paper.py) blends it at **45% weight (`kenpom_blend_weight=0.45`)** ONLY during live serving.
- **Mechanism:** Historical `model_lab.py` walk-forward CV does **not** load `kenpom_ratings.csv` (preventing end-of-season leakage in OOS backtests), **but** this creates a major train/serve divergence: the production `45%` KenPom blend weight has zero point-in-time walk-forward validation. *(Separately, on `2026-12-17` we discovered and fixed a KenPom name-collision bug where `Texas A&M Corpus Chris` overwrote `Texas A&M` by `-26.9` pts and `USC Upstate` overwrote `USC` by `-41.5` pts.)*
- **Required Remediation:** Store all ratings in `team_ratings` partitioned by `sport`/`season` with mandatory `published_ts` and `available_at_ts`. Backfill historical point-in-time ratings via KenPom Official API `/archive` (once approved) or Bart Torvik Time Machine (`timemachine/team_results/{YYYYMMDD}`), and archive daily snapshots going forward.

### 3.4 Were NFL quarterback identities and injuries known at prediction time?
- **Verdict: NO — CONFIRMED HINDSIGHT STARTER-IDENTITY LEAKAGE (High Severity).**
- **Code Evidence:** [`src/betting_analyst/stage3_ingest.py:575-628`](../../src/betting_analyst/stage3_ingest.py) reads `home_qb_id` and `away_qb_id` from nflverse `games.csv`, which records the **post-game actual starting quarterback**. Those IDs drive `home_qb_value_pre`, `away_qb_value_pre`, `home_qb_injury_delta`, `away_qb_injury_delta`, `qb_elo_adj_home`, and `qb_delta_edge_home` — **all active in `nfl_v6.json`**.
- **Mechanism:** If a starting QB is ruled out late Sunday morning (after a T-24h or T-6h decision cutoff), `games.csv` still shows the backup QB's ID, granting historical backtests **perfect foresight** of the backup start and inflating `nfl_v6`'s apparent OOS log-loss/ROI.
- **Required Remediation:** Ingest nflverse historical `injuries` (`date_modified` timestamp!) and `depth_charts` into the shared DuckDB/Parquet lake so QB starter projection is computed strictly from `available_at_ts <= decision_ts`, and flag post-game `home_qb_id` as `confirmed_starters` with `available_at_ts = kickoff_ts` (ineligible for pre-kickoff predictions).

### 3.5 Do closing prices leak into earlier predictions?
- **Verdict: PARTIAL LEAKAGE IN CALIBRATION & LEGACY CLV (Medium–High Severity).**
- **Code Evidence:**
  1. **ML Feature Exclusion (Clean):** `market_fair_prob_home`, `market_spread_home`, `market_total`, and `bt_public_home_prob` are NOT in `nfl_v6.json`, `nba_v6.json`, `nhl_v6.json`, or `ncaab_v8.json` feature lists.
  2. **Spread/Total Calibration Leakage (Confirmed):** [`src/betting_analyst/model_lab.py:788`](../../src/betting_analyst/model_lab.py) calibrates `spread_cal_temp` and `total_cal_temp` on NFL `market_spread_home` / `market_total`, which are **closing lines** from nflverse `games.csv`, not T-24h / T-6h lines.
  3. **Post-Tipoff CLV Leakage (Fixed Dec 17, Legacy Data Poisoned):** Prior to commit `c54f9da`, `pm_us_paper.capture_closing_prices` overwrote closing prices after games had already started (`50/108` legacy paper rows had `closing_captured_utc > start_time`). Fixed in `c54f9da` and archived in `archive_fresh_start_2026-12-17`.
  4. **Benchmark Mixing Risk:** Historical backtests previously compared NFL models solely against closing lines without contemporaneous T-24h / T-6h / T-60m market consensus, and had zero historical market odds benchmarks for NBA, NHL, and NCAAB.

---

## 4. Duplicated Integrations & Stale Datasets Identified
1. **Duplicated Caches on `seeker-02`:** `/opt/betting-analyst-quant/data/cache/` and `/var/lib/edge-comparison/cache/` store identical multi-megabyte CSVs (`ncaab_games.csv` 19 MB × 2, `nhl_games.csv` 8.9 MB × 2, `nba_games.csv` 6.8 MB × 2, `nfl_games.csv` 4.2 MB × 2) plus duplicate injury/weather JSONs.
2. **Duplicated Sportsbook Feeds:** Live odds are fetched across 3 separate code paths (`sharp_consensus.py`, `book_edge.py`, `research/quant_lab/forward_tape.py`) with inconsistent schemas and no canonical `game_id` / `bookmaker_id` / `available_at_ts`.
3. **Stale Local/Server Assets:**
   - `data/kenpom_ratings.csv` last updated `2026-12-15` (static manual export).
   - `data/models/backtest_report.json` last updated `2026-12-14` (predates `v5`/`v6`/`v8` configs and lacks NCAAB).
   - `nfl_player_weeks.csv` covers only `2025–2026` (2 seasons).
   - `AGENTS.md` active model table is stale vs `pm_us_paper.DEFAULT_SPORT_CONFIGS`.

---

## 5. Recommended Foundation Architecture
Use **DuckDB + Hive-partitioned Parquet (`data/research_lake/`)** — ideal for `seeker-02`'s single-node Linux VPS:
- Zero external DB daemon overhead (embedded OLAP engine with SQL views + Arrow zero-copy reads).
- Native read-only concurrency for Gemini, Claude, and OpenAI workers querying immutable partitioned Parquet files (`table/sport=.../season=.../part-*.parquet`).
- Strict SQL & Python point-in-time enforcement (`WHERE available_at_ts <= $as_of_ts`) plus raw source payload preservation in `data/research_lake/raw/` (gitignored for license compliance).
