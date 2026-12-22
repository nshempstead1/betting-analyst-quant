# Live Model Availability & DEC-011 Official Graded Play Status

**Verified (UTC):** `2026-12-22T23:38:00Z`  
**Production Branch:** `deploy/prod` @ `c6bf977` (**READ-ONLY DASHBOARD & PAPER TRACKING ONLY — `POLYMARKET_LIVE_TRADING=0`, ZERO AUTOMATED ORDERS**)  
**Services Verified Active:** `polymarket-quant-dashboard` (`active`), `polymarket-quant-daemon` (`active`), `/etc/cron.d/quant-v2-paper-tracking` (`*/5` min), `/etc/cron.d/quant-v2-blind-prospective-inference` (`15:05` & `21:05 UTC`).

---

## 1. Live DEC-011 Official Graded Model Availability (`454` Official Plays Recorded)

| Provider | Sport | Live Active Model Version(s) | Lifecycle Stage | Live Plays Active? | Raw Warehouse Consumed Live? | Last Verified Refresh (UTC) | Notes / Gap |
|---|---|---|---|---|---|---|---|
| **Antigravity** | **NFL** | `nfl_v6` *(legacy incumbent)* | `OFFICIALLY_GRADED` | **YES** (`16` plays) | **NO** *(legacy CSV)* | `2026-12-22T22:50:19Z` | `ag_v4` (`HISTORICALLY_TESTED`) ready for blind prospective registration |
| **Antigravity** | **NBA** | `nba_v8` *(legacy incumbent)* | `OFFICIALLY_GRADED` | **YES** (`24` plays) | **NO** *(legacy CSV)* | `2026-12-22T22:50:19Z` | `ag_v4` (`HISTORICALLY_TESTED`) ready for blind prospective registration |
| **Antigravity** | **NHL** | `nhl_v8` *(legacy incumbent)* | `OFFICIALLY_GRADED` | **YES** (`15` plays) | **NO** *(legacy CSV)* | `2026-12-22T22:50:19Z` | `ag_v4` (`HISTORICALLY_TESTED`) ready for blind prospective registration |
| **Antigravity** | **NCAAB** | `ncaab_v12` *(legacy incumbent)* | `OFFICIALLY_GRADED` | **YES** (`15` plays) | **NO** *(legacy CSV + static KP)* | `2026-12-22T22:50:19Z` | `ag_v4` (`HISTORICALLY_TESTED`) ready for blind prospective registration |
| **Antigravity** | **NCAAF** | `ncaaf_v4` *(legacy incumbent)* | `OFFICIALLY_GRADED` | **YES** (`72` plays) | **NO** *(legacy CSV)* | `2026-12-22T22:50:19Z` | `ag_v4` (`HISTORICALLY_TESTED`) ready for blind prospective registration |
| **Claude Code** | **NHL** | **`nhl_fundamental_v3.0`** *(Independent V3)* | `OFFICIALLY_GRADED` | **YES** (`9` plays) | **NO** *(offline `RD07` running)* | `2026-12-22T22:50:19Z` | True Independent V3 live; `exp011_nhl_players_raw` running offline |
| **Claude Code** | **NFL/NBA/NCAAB/NCAAF** | `claude_v1` / `claude_v2` / `claude_cfb_v1` *(Legacy Desk)* | `OFFICIALLY_GRADED` | **YES** *(legacy desk)* | **NO** | `2026-12-22T22:50:19Z` | Retire legacy desk configs once Claude Independent V3 ships per sport |
| **Codex** | **NBA** | `codex_nba_informed_paper_v4.1` | `OFFICIALLY_GRADED` | **YES** (`7` plays) | **NO** *(utilization audit active)* | `2026-12-22T22:50:16Z` | Active live paper writer + blind prospective (`12` sealed) |
| **Codex** | **NHL** | `codex_nhl_informed_paper_v4.1` | `OFFICIALLY_GRADED` | **YES** (`10` plays) | **NO** | `2026-12-22T22:50:16Z` | Active live paper writer + blind prospective (`55` sealed) |
| **Codex** | **NCAAB** | `codex_ncaab_full_paper_v4.1` & `informed_v4.1` | `OFFICIALLY_GRADED` | **YES** (`88` plays) | **NO** | `2026-12-22T22:50:16Z` | Active live paper writer + blind prospective (`281` sealed) |
| **Codex** | **NFL / NCAAF** | *None Live* | `UNAVAILABLE` | **NO** (`0` plays) | **NO** | `None` | Explicitly marked `UNAVAILABLE` on dashboard |

## 2. Automatic Settlement & CLV Health
- All `454` official issued plays preserved permanently (zero deletions; withdrawn plays retained & graded; `0` unpriced plays; automatic ESPN + Polymarket settlement every 5 minutes; independent `prestart_quote_tape.jsonl` capturing live Polymarket `bestAsk`/`bestBid` prior to game start).
- Real-money execution remains **100% manual** (`POLYMARKET_LIVE_TRADING=0`).
