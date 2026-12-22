# DEC-011 Automatic Settlement, CLV Tape, Timestamp Integrity & NCAAF/NCAAB Quality Control Report

**Date (UTC):** `2026-12-22T21:10:00Z`  
**Production Branch:** `deploy/prod` @ `c6bf977` (live on `seeker-02`, read-only / `POLYMARKET_LIVE_TRADING=0`, zero automated orders)  
**Control Branch:** `research/project-control`  
**Owner Authorization:** DEC-011 + Owner directive (`2026-12-22T20:54Z`)

---

## 1. Non-Destructive Preservation Guarantee
- **Original 379 official plays preserved intact** (`issued_plays.jsonl` grew append-only from `379` -> `385` plays as new pre-game plays qualified; `0` deleted, `0` reset, `0` retroactively modified).
- **Ledger snapshot (`2026-12-22T21:08Z`):**
  - `385` official issued plays (`302` unique exposures) across `905` recorded forecasts
  - By agent: **Antigravity** `138` | **Claude** `174` | **Codex** `73`
  - `9` withdrawn plays retained permanently in the official ledger and automatically graded on original terms when games settle
  - `80` revised-line events logged in `play_events.jsonl` while preserving original issued price/line/edge for grading
  - `0` `LATE_ISSUE` exceptions, `0` `LATE_PERSISTENCE` exceptions, `0` `UNPRICED` exceptions
  - `231` plays transparently flagged `STALE_QUOTE` (`quote_age_seconds > 300s`) at read time without mutating any historical record
  - `123` live pre-start Polymarket US orderbook quotes already persisted to `prestart_quote_tape.jsonl` for upcoming tonight games

---

## 2. Remediations Implemented (Including OpenAI Synthetic Audit Findings)

### 2.1 Automatic Settlement (`capture_clv_and_settle`)
- Grades every official issued play (`WON`, `LOST`, `PUSH`, `VOID`) strictly on its **original issued market, selection, line, and price**, including **withdrawn plays**.
- **Dual-source official resolution:**
  1. Primary: Polymarket US public market resolution (`fetch_pm_us_market_status` -> `grade_play_from_pm_market`), covering moneylines, spreads, totals, alternate lines, and **player props**.
  2. Secondary: Free public ESPN final scoreboards (`_fetch_espn_final_scores` -> `grade_play_from_scores`), handling OT (`F/OT`), exact integer `PUSH` on spreads/totals, and postponements/cancellations (`VOID`).
- **Cadence & Retries:** `/etc/cron.d/quant-v2-paper-tracking` runs every **5 minutes** (`*/5 * * * * root`, `POLYMARKET_LIVE_TRADING=0`), retrying unresolved in-progress games automatically until settled and mirroring the ledger to root-only `/opt/quant-lab-v2/prospective_holdout/paper_tracking/`.
- **Live Network Settlement Verification (Isolated Temp Dir, Real `2026-12-21` ESPN Final Scores, Zero Mutation of Production Ledger):**
  - `WITHDRAWN codex NHL` (`STL 7 @ FLA 5`, Over `6.5`) -> **`WON` (`+0.9327u`)** (proves withdrawn plays stay graded)
  - `claude NHL ML` (`CBJ 4 @ PHI 3`, `F/OT`) -> **`WON` (`+1.1404u`)** (proves overtime resolution)
  - `antigravity NHL TOTAL 7.0` (`CBJ 4 @ PHI 3`) -> **`PUSH` (`0.0u`)** (proves exact push)
  - `antigravity NCAAB SPREAD -5.5` (`Jacksonville St 80 @ Wichita St 79`) -> **`LOST` (`-1.0u`)**
- **First Live DEC-011 Official Settlement Window:** Earliest official DEC-011 games (`28` plays starting `2026-12-22T21:00:00Z`) are currently in progress and will settle automatically around `23:00 UTC`; `9` plays starting `22:00 UTC`, `37` at `23:00 UTC`, and `57` at `00:00 UTC` already have pre-start quotes recorded in `prestart_quote_tape.jsonl`.

### 2.2 Independent Pre-Start Closing-Line Value (`CLV`)
- Captures closing quotes strictly before `scheduled_start_utc` (`closing_quote_utc < scheduled_start_utc`) from three sources:
  1. Live pre-start Polymarket US book within `0 < sec_to_start <= 1200s` (20 minutes before start).
  2. Dedicated `prestart_quote_tape.jsonl` (appends live pre-start quotes for up to `300` earliest-starting unique upcoming official play slugs every 5 minutes — solves the `max_events=24` cap in `prospective_collector.py` and guarantees 100% upcoming official play CLV coverage).
  3. Protected `prospective_holdout` tape (`polymarket_orderbooks_and_trades.jsonl`), rejecting any row with `captured_utc >= scheduled_start_utc`.
- Missing closing quotes remain `None` (`clv_n` excludes them; never fabricated as `0.0`).

### 2.3 Quote Freshness (`STALE_QUOTE` + Pre-Issuance Live Book Refresh)
- Historical quotes with `quote_age_seconds > 300s` are transparently flagged `STALE_QUOTE` via `evaluate_record_integrity()` while keeping all historical plays preserved.
- For all future official plays, `_refresh_play_quote_before_issue()` fetches the live Polymarket US public orderbook immediately before issuance, recomputes fees and qualifying net edge, rejects plays whose live edge drops below threshold, and records `quote_utc`, `quote_age_seconds`, `quote_source`, `best_bid`, `best_ask`, `bid_size`, `ask_size`, and `fee`.

### 2.4 Durable Timestamp Integrity (OpenAI Synthetic Defect Fixed)
- Fixed the synthetic defect identified by OpenAI where a pre-game `issue_utc` paired with a post-start `durable_write_utc` previously passed pre-game validation:
  - `record_durable_issues()` now stamps actual persistence-completion UTC (`durable_write_utc`) rather than reusing the tick-start timestamp.
  - `evaluate_record_integrity()` enforces strict chronological ordering: `feature_availability_utc <= prediction_utc <= issue_utc <= durable_write_utc < scheduled_start_utc` and `quote_utc <= issue_utc`, flagging `LATE_ISSUE`, `LATE_PERSISTENCE`, and `CHRONOLOGY_VIOLATION`.
  - Flagged records remain in the permanent ledger and are displayed with explicit badges while excluded from `pregame_valid_totals`.

### 2.5 Dashboard Upgrade (`Model Plays & Records`)
- Renamed `Live Paper` tab to **`Model Plays & Records`** (`nt-paper` / `tab-paper`) on the live dashboard (`deploy/prod` @ `c6bf977`, verified HTTP `200` on `/` and `/api/paper-tracking`).
- Kept calculated model performance clearly separated from actual personal wagering activity (manual real-money execution only; zero automated orders).
- Displays: Today's Official Plays, Upcoming Plays, Recently Graded Plays; Daily / Weekly / Monthly / All-Time records; W-L-P-V, Units won/lost (`1.0u` flat risk), ROI, CLV (`clv_n` + average cents); breakdowns by Agent, Sport, Market, Model Version, and **Consensus & Disagreement Performance** (`solo_1_agent: 190`, `consensus_2_agents: 148`, `consensus_3_agents: 6`, `disagreement_opposite_sides: 41`); **Original Issued Odds vs Current Odds vs Closing Odds**; Available Model Versions & Last Successful Refresh timestamps.
- Cleanly preserved Codex desk paper integration (`#cx-paper` / `drawCxPaper()` / `sync_codex_results`) from upstream `90ef79f` and `8196f48`.

---

## 3. Quality Control Investigation: High NCAAF & NCAAB Play Counts

Read-only forensic inspection of the initial `379` official plays (without mutating a single existing play):

| Provider | Sport | Plays | Unique Games | Key Finding |
|---|---|---|---|---|
| **Antigravity** | **NCAAF** | `70` | `29` (max `5`/game) | **Opposite-side duplicate bug + stale quotes:** `model_arena_latest.json` emitted BOTH `YES` and `NO` sides of the exact same market (e.g., `MINN @ UCF`: both `MINN ML (YES)` AND `UCF ML (NO)`, AND both `UCF -3.5 (NO)` AND `MINN +3.5 (YES)`; `TOL @ GASO`: both `GASO -10.5` AND `TOL +10.5`, and both ML sides) due to stale `18:01:59Z` quotes + un-deduplicated `consensus_board` sides. Also `5` games had same-type alternate lines (e.g., `WYO @ TULN`: `TULN +2.5`, `+1.5`, and `ML`). |
| **Claude** | **NCAAF** | `49` | `24` | **Correlated multi-market same-game exposure (`0` opposite-side dupes, `0` stale quotes):** `17` of `24` games triggered multiple correlated markets (ML + Spread + Total on the same game). |
| **Antigravity** | **NCAAB** | `14` | `12` | `100%` stale quotes (`median 9,833s` ~`2h44m`), `2` multi-market games. |
| **Claude** | **NCAAB** | `82` | `53` | `82/82` stale quotes (`median 1,090s` ~`18m`), `22` multi-market same-game exposures, `0` alternate-line duplicates. |
| **Codex** | **NCAAB** | `58` | `33` | Only `4/58` stale quotes (`median 35s`), `22` multi-market games, including `2` adjacent alternate-total games (`UMBC @ Grand Canyon` Over `151.5` & `152.5`; `UC Riverside @ UCLA` Over `151.5` & `152.5`). |

### Stale Quote Distribution Across Initial `379` Plays
- **Antigravity (all sports):** `138 / 138` (`100%`) stale `> 5m` (median `9,833s`).
- **Claude NCAAB:** `82 / 82` (`100%`) stale `> 5m` (median `1,090s`).
- **Claude NHL (`nhl_fundamental_v3.0`):** `7 / 7` (`100%`) stale `> 5m` (median `1,113s`).
- **Codex NCAAB:** `4 / 58` (`6.9%`) stale `> 5m` (median `35s`).
- **Claude NFL/NBA/NCAAF & Codex NBA/NHL:** `0` stale quotes.

### Prospective Fixes Deployed (Zero Retroactive Changes)
1. **Opposite-side market deduplication:** `collect_antigravity_live_records()` now deduplicates prospectively by `(sport, model_version, market_slug)`, retaining only the single highest net-edge side per market.
2. **Pre-issuance live book refresh:** `_refresh_play_quote_before_issue()` refreshes live Polymarket US bestAsk/bestBid immediately before issuance and drops any candidate whose live net edge falls below threshold.
3. **Unique exposure tracking:** Dashboard explicitly reports both `issued_plays` (`385`) and `unique_exposures` (`302`) alongside `consensus_disagreement` buckets so correlated multi-market or multi-provider plays are transparent.

---

## 4. Verification Summary
- Dedicated DEC-011 tests: `8/8` passing (`tests/test_paper_tracking.py` `7/7` + `tests/test_codex_paper_results.py` `1/1`), covering:
  - Automatic settlement (`WON`, `LOST`, `PUSH`, `VOID`, `F/OT`, ML/Spread/Total/Alt/Player Props)
  - Withdrawn plays staying permanently counted, receiving CLV, and auto-grading on original terms
  - Post-start durable persistence (`LATE_PERSISTENCE`) and full chronological ordering (`CHRONOLOGY_VIOLATION`)
  - Stale quote flagging (`STALE_QUOTE`) and live pre-issuance book refresh + edge recompute
  - Pre-start quote tape (`prestart_quote_tape.jsonl`) CLV capture + post-start quote rejection
  - Duplicate prevention on replay and consensus/disagreement scoreboard reconciliation
  - Hard refusal if `POLYMARKET_LIVE_TRADING=1`
- Live deployment verified on `seeker-02` (`deploy/prod` @ `c6bf977`, `polymarket-quant-dashboard` & `polymarket-quant-daemon` both `active`, `GET /` and `GET /api/paper-tracking` HTTP `200`).
