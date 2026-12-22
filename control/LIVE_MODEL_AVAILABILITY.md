# Live Model Availability & DEC-011 Official Graded Play Status

**Verified (UTC):** `2026-12-22T23:58:00Z`  
**Production Branch:** `deploy/prod` @ `c6bf977` + DEC-011 Track 2 additive challenger reader (**READ-ONLY DASHBOARD & PAPER TRACKING ONLY — `POLYMARKET_LIVE_TRADING=0`, ZERO AUTOMATED ORDERS**)  
**Services Verified Active:** `polymarket-quant-dashboard` (`active`), `polymarket-quant-daemon` (`active`), `/etc/cron.d/quant-v2-paper-tracking` (`*/5` min), `/etc/cron.d/quant-v2-blind-prospective-inference` (`15:05` & `21:05 UTC` across `NCAAB,NHL,NBA,NFL,NCAAF`).

---

## 1. Operational 8-Stage Ladder — Antigravity V4 Raw-Warehouse Challengers (`RAW-LIVE-01` / `RL-AG`)

**Training Lineage:** `raw_v2_20261222T213826Z_228356` (`91,987` raw games, `346` files, `5,744,228` raw rows read, `38,646` chronological OOS games, `21` programmatic training receipts).  
**Live Feature Refresh (`2026-12-22T23:52Z`, strictly `antigravity-research` UID `993`):** Rebuilt causal team states from `raw_v2_20261222T213826Z_228356` (`data_cutoff_date = 2026-12-21`, future scheduled dates strictly excluded) + prior-day Official KenPom PIT (`kenpom_pit_2026-12-20`) for NCAAB Enhanced + ESPN public pregame schedules/opening odds (`0` fallbacks). Live Polymarket US `bestAsk` / `bestBid` quotes refreshed directly from `api.polymarket.us/v1/markets/<slug>/book` immediately before issuance (`0` timing exceptions, `0` stale quotes, `0` unpriced plays).

| Sport | Model Version | Family | Highest Verified Stage | Blind Sealed Forecasts | Official DEC-011 Plays Issued | Official Plays Graded | Flags / Exceptions | First Scheduled Start (UTC) |
|---|---|---|---|---:|---:|---:|---|---|
| **NCAAB** | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` | **`OFFICIAL PLAYS ISSUED`** | `50` | **`8`** (`4 ML, 3 SPREAD, 1 TOTAL`) | `0` *(pregame)* | `0` | `2026-12-23T00:00:00Z` |
| **NCAAB** | `ag_v4_enhanced_v4.0` | `ENHANCED` *(+KenPom PIT `12-20`)* | **`OFFICIAL PLAYS ISSUED`** | `50` | **`9`** (`5 ML, 3 SPREAD, 1 TOTAL`) | `0` *(pregame)* | `0` | `2026-12-23T00:00:00Z` |
| **NCAAB** | `ag_v4_market_residual_v4.0` | `MARKET_RESIDUAL` | **`OFFICIAL PLAYS ISSUED`** | `42` | **`5`** (`1 ML, 3 SPREAD, 1 TOTAL`) | `0` *(pregame)* | `0` | `2026-12-23T00:00:00Z` |
| **NHL** | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` *(own LGBM shot xG)* | **`OFFICIAL PLAYS ISSUED`** | `11` | **`10`** (`6 ML, 3 SPREAD, 1 TOTAL`) | `0` *(pregame)* | `0` | `2026-12-23T00:00:00Z` |
| **NBA** | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` | **`OFFICIAL PLAYS ISSUED`** | `43` | **`16`** (`14 ML, 2 SPREAD`) | `0` *(pregame)* | `0` | `2026-12-23T00:00:00Z` |
| **NBA** | `ag_v4_market_residual_v4.0` | `MARKET_RESIDUAL` | **`OFFICIAL PLAYS ISSUED`** | `14` | **`8`** (`6 ML, 2 SPREAD`) | `0` *(pregame)* | `0` | `2026-12-23T00:00:00Z` |
| **NFL** | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` | **`OFFICIAL PLAYS ISSUED`** | `31` | **`15`** (`15 ML`) | `0` *(pregame)* | `0` | `2026-12-25T01:15:00Z` |
| **NFL** | `ag_v4_enhanced_v4.0` | `ENHANCED` *(+nflverse injuries)* | **`OFFICIAL PLAYS ISSUED`** | `31` | **`15`** (`15 ML`) | `0` *(pregame)* | `0` | `2026-12-25T01:15:00Z` |
| **NCAAF** | `ag_v4_fundamental_v4.0` | `FUNDAMENTAL` | **`OFFICIAL PLAYS ISSUED`** | `31` | **`23`** (`7 ML, 7 SPREAD, 9 TOTAL`) | `0` *(pregame)* | `0` | `2026-12-23T01:30:00Z` |
| **NCAAF** | `ag_v4_market_residual_v4.0` | `MARKET_RESIDUAL` | **`OFFICIAL PLAYS ISSUED`** | `31` | **`20`** (`4 ML, 7 SPREAD, 9 TOTAL`) | `0` *(pregame)* | `0` | `2026-12-23T01:30:00Z` |
| **TOTAL (V4)** | **10 Operational Versions** | **3 Families** | **`OFFICIAL PLAYS ISSUED`** | **`334`** *(0 quarantined)* | **`129`** | **`0`** *(auto-grades post-final)* | **`0`** | `2026-12-23T00:00:00Z` |

---

## 2. Full Live DEC-011 Official Graded Model Availability (`603` Official Plays Recorded — Zero Legacy Deletions)

| Provider | Sport | Live Active Model Version(s) | Lifecycle Stage | Live Plays Active? | Raw Warehouse Consumed Live? | Last Verified Refresh (UTC) | Notes / Gap |
|---|---|---|---|---|---|---|---|
| **Antigravity** | **NCAAB** | **`ag_v4_{fundamental,enhanced,market_residual}_v4.0`** + `ncaab_v12` *(legacy)* | `OFFICIAL PLAYS ISSUED` / `GRADED` | **YES** (`43` total; `22` V4 + `21` legacy) | **YES (`ag_v4_*`)** + KenPom PIT `12-20` | `2026-12-22T23:56:36Z` | Legacy `ncaab_v12` preserved separately |
| **Antigravity** | **NHL** | **`ag_v4_fundamental_v4.0`** + `nhl_v8` *(legacy)* | `OFFICIAL PLAYS ISSUED` / `GRADED` | **YES** (`27` total; `10` V4 + `17` legacy) | **YES (`ag_v4_*`)** *(own LGBM shot xG)* | `2026-12-22T23:56:36Z` | Legacy `nhl_v8` preserved separately |
| **Antigravity** | **NBA** | **`ag_v4_{fundamental,market_residual}_v4.0`** + `nba_v8` *(legacy)* | `OFFICIAL PLAYS ISSUED` / `GRADED` | **YES** (`50` total; `24` V4 + `26` legacy) | **YES (`ag_v4_*`)** | `2026-12-22T23:56:36Z` | Legacy `nba_v8` preserved separately |
| **Antigravity** | **NFL** | **`ag_v4_{fundamental,enhanced}_v4.0`** + `nfl_v6` *(legacy)* | `OFFICIAL PLAYS ISSUED` / `GRADED` | **YES** (`48` total; `30` V4 + `18` legacy) | **YES (`ag_v4_*`)** + `nflverse_injuries` | `2026-12-22T23:56:36Z` | Legacy `nfl_v6` preserved separately |
| **Antigravity** | **NCAAF** | **`ag_v4_{fundamental,market_residual}_v4.0`** + `ncaaf_v4` *(legacy)* | `OFFICIAL PLAYS ISSUED` / `GRADED` | **YES** (`118` total; `43` V4 + `75` legacy) | **YES (`ag_v4_*`)** | `2026-12-22T23:56:36Z` | Legacy `ncaaf_v4` preserved separately |
| **Claude Code** | **NHL** | `nhl_fundamental_v3.0` *(V3)* + `claude_v1` *(legacy)* | `OFFICIALLY_GRADED` | **YES** (`14` plays) | **PENDING WIRE-UP** (`nhl_players_v3.1` frozen w/ receipt at `b4dc73a`) | `2026-12-22T23:56:36Z` | Ready for evaluator blind & DEC-011 registration once handoff verified |
| **Claude Code** | **NCAAB/NBA/NFL/NCAAF** | `claude_v1` / `claude_v2` / `claude_cfb_v1` *(Legacy Desk)* | `OFFICIALLY_GRADED` | **YES** *(legacy desk)* | **PENDING WIRE-UP** (`*_v3.1` frozen w/ receipts at `b4dc73a`) | `2026-12-22T23:56:36Z` | Claude froze 5 warehouse challengers; next step: evaluator registration |
| **Codex** | **NBA / NHL / NCAAB** | `codex_{nba,nhl,ncaab}_informed_paper_v4.1` | `OFFICIALLY_GRADED` | **YES** (`117` plays) | **NO** *(openai-utilization/u02 in progress)* | `2026-12-22T23:50:17Z` | Active live paper writer + blind prospective (`348` sealed) |
| **Codex** | **NFL / NCAAF** | *None Live* | `UNAVAILABLE` | **NO** (`0` plays) | **NO** | `None` | Explicitly marked `UNAVAILABLE` on dashboard |

## 3. Automatic Settlement & CLV Health
- All `603` official issued plays (`474` legacy/peer + `129` new Antigravity V4 challengers) are preserved permanently (`30` already settled, `502` upcoming, `0` unpriced plays).
- Fixed Polymarket US nested `{"value", "currency"}` money-object parsing in `fetch_pm_us_market_book()` (`paper_tracking.py`) so live `bestAsk`/`bestBid` refresh and pre-start CLV quote tape capture work natively against `api.polymarket.us` (`0` stale quotes on all `129` new V4 plays).
- Real-money execution remains **100% manual** (`POLYMARKET_LIVE_TRADING=0`).
