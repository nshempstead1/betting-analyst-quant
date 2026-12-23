# Quant V2 Multi-Agent Research Platform — Project Progress Report

**Updated (UTC):** `2026-12-23T20:00:00Z`  
**Authoritative Control Branch:** `research/project-control`  
**Live Operations:** `deploy/prod` + DEC-011 multi-agent raw-warehouse challenger ingestion (Uninterrupted, `POLYMARKET_LIVE_TRADING=0`, **`1,702`** official DEC-011 plays, **`625`** settled, `1,001` upcoming, `12,693` forecasts, automatic grading active every 5 minutes).

---

## 1. Completed Milestones (DEC-017 through DEC-022)
1. **Automated Daily Warehouse & External Data Pipelines Verified (`2026-12-23`):**
   - `raw_warehouse` auto-refreshed at `12:30 UTC` → `raw_v2_20261223T123039Z_814111`.
   - `sportsdataio_discovery` auto-resumed at `00:15 UTC` → `dlab_v2_20261223T001520Z_363170`.
   - Official KenPom PIT daily sync active (`kenpom_pit_2026-12-20.csv` latest published archive).
2. **ALL THREE INDEPENDENT AGENTS LIVE OFF THE 78M+ RAW WAREHOUSE ACROSS ALL 5 SPORTS (`DEC-021` + `DEC-022`):**
   - **Antigravity V4 (`antigravity-research`, UID `993`):** All 5 sports (`10` operational versions across `FUNDAMENTAL`, `ENHANCED`, `MARKET_RESIDUAL`) live in blind holdout (`228` sealed today) and **`OFFICIAL PLAYS GRADED`** (`623` plays, **`90` auto-graded: `50W–40L`, `+4.73u`**).
   - **Claude Code `v3.1` (`quant-lab`):** Wired all 5 frozen raw-warehouse runners (`ncaab_fundamental_v3.1`, `nhl_players_v3.1`, `nba_players_v3.1`, `nfl_fundamental_v3.1`, `ncaaf_fundamental_v3.1`) into centralized `blind_prospective_runner.py` (`58` sealed today across `NCAAB`, `NBA`, `NFL`, `NCAAF`; `0` quarantined) and additive DEC-011 `paper_tracking.py` (**`42` newly issued pregame plays** with live Polymarket US `bestAsk`/`bestBid` refresh and `0` flags).
   - **Codex / OpenAI `U02` (`quant-lab`):** Wired `/opt/quant-lab-v2/data/artifacts/openai-utilization/u02/code/cycle.sh` and `u02/out/live/` into centralized `blind_prospective_runner.py` (`80` sealed today across `NBA`, `NCAAB`, `NCAAF`, `NFL`; `0` quarantined) and additive DEC-011 `paper_tracking.py` (**`357` plays across all 15 `codex_*_U02_1` models covering all 5 sports — bringing Codex `NFL` and `NCAAF` from `UNAVAILABLE` to `ACTIVE`** — with **`259` already auto-graded** via SHA-256 verified receipts).
   - **15/15 Provider × Sport Grid Active:** Zero legacy incumbents removed or modified (`nfl_v6`, `nba_v8`, `nhl_v8`, `ncaab_v12`, `ncaaf_v4`, `nhl_fundamental_v3.0`, `claude_v1/v2/cfb_v1`, `codex_*_v4.1` all preserved side-by-side).
   - **Regression Suite:** **`31/31` local tests + `7/7` server DEC-011 tests PASS**.

---

## 2. Open Follow-Up Items
1. **Claude `nhl_players_v3.1` Runtime Bug (for Claude Code to fix before NHL returns Dec 26):** Today's automated blind run hit `KeyError: '_warehouse_games'` at `/opt/quant-lab-v2/workspaces/claude/independent-v3/v3/nhl/players_prospective.py:55`. Evaluator did NOT modify Claude's frozen workspace (hash-checked); Claude should patch and publish updated `model_sha256`. *(NHL has `0` games on Dec 23 anyway, and `nhl_fundamental_v3.0` + Antigravity V4 NHL + Codex U02 NHL remain active.)*
2. **Main Dashboard Consensus Board (`Plays` / `Games` tabs):** Still intentionally shows the frozen `deploy/prod` legacy board; **`Model Plays & Records`** (`GET /api/paper-tracking`) is the authoritative multi-agent raw-warehouse scoreboard while forward sample size builds.
3. **Warehouse T05 Hygiene Items Noted by Claude (`CHALLENGER_REGISTRATION.md`):** Strip supplier/sportsbook columns (`game_spread`/`home_favorite` in `sdv_espn_pbp`, `no_score_prob`/`td_prob` in `nflverse_pbp`, `homePregameElo` in `cfbd_games`) at warehouse normalization time in a future `raw_v3` release so `RAW_EVENT`/`RAW_BOX_STATS` tables remain 100% pure by construction.
