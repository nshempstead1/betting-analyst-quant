# Live Model Availability & DEC-011 Official Graded Play Status

**Verified (UTC):** `2026-12-23T19:58:30Z`  
**Active Raw Warehouse Release:** `raw_v2_20261223T123039Z_814111` (auto-refreshed `12:30 UTC`) · **Discovery Lab v2:** `dlab_v2_20261223T001520Z_363170` · **Official KenPom PIT:** `kenpom_pit_2026-12-20.csv`  
**Live Operations:** `deploy/prod` + DEC-011 additive multi-agent challenger ingestion (**READ-ONLY DASHBOARD & PAPER TRACKING ONLY — `POLYMARKET_LIVE_TRADING=0`, ZERO AUTOMATED ORDERS**)  
**Services Verified Active:** `polymarket-quant-dashboard` (`active`), `polymarket-quant-daemon` (`active`), `/etc/cron.d/quant-v2-paper-tracking` (`*/5` min), `/etc/cron.d/quant-v2-blind-prospective-inference` (`15:05` & `21:05 UTC` across all 3 agents × 5 sports).

---

## 1. Full 15/15 Multi-Agent Raw-Warehouse Availability (`1,702` Official Plays, `625` Settled, `1,001` Upcoming)

**ALL 15 Provider × Sport slots (`Antigravity`, `Claude`, `Codex` × `NFL`, `NBA`, `NHL`, `NCAAB`, `NCAAF`) are now `ACTIVE` off the 78M+ raw warehouse alongside preserved legacy models (zero legacy records modified or deleted).**

| Provider | Sport | Live Raw-Warehouse Challenger(s) | Preserved Legacy Model(s) | Total Plays (`DEC-011`) | Raw-Warehouse Plays (Settled W-L) | Blind Sealed Today (`2026-12-23`) | Notes |
|---|---|---|---|---:|---|---:|---|
| **Antigravity** | **NCAAB** | `ag_v4_{fundamental,enhanced,market_residual}_v4.0` | `ncaab_v12` | `165` | Active & auto-grading (incl. KenPom PIT) | `29` | OS-isolated `antigravity-research` |
| **Antigravity** | **NHL** | `ag_v4_fundamental_v4.0` *(own LGBM shot xG)* | `nhl_v8` | `44` | Active & auto-grading | `11` | OS-isolated `antigravity-research` |
| **Antigravity** | **NBA** | `ag_v4_{fundamental,market_residual}_v4.0` | `nba_v8` | `217` | Active & auto-grading | `64` | OS-isolated `antigravity-research` |
| **Antigravity** | **NFL** | `ag_v4_{fundamental,enhanced}_v4.0` | `nfl_v6` | `181` | Active & auto-grading (incl. injuries) | `64` | OS-isolated `antigravity-research` |
| **Antigravity** | **NCAAF** | `ag_v4_{fundamental,market_residual}_v4.0` | `ncaaf_v4` | `263` | Active & auto-grading | `60` | OS-isolated `antigravity-research` |
| **Claude Code** | **NCAAB** | **`ncaab_fundamental_v3.1`** | `claude_v2` | `88` | **`6` issued** (`0` flags, pregame) | `7` | Live on `raw_v2_20261223T123039Z_814111` |
| **Claude Code** | **NHL** | **`nhl_players_v3.1`** | `nhl_fundamental_v3.0`, `claude_v1` | `17` | Wired (`0` NHL games Dec 23) | `0` *(no slate)* | Note: `v3/nhl/players_prospective.py:55` threw `KeyError: '_warehouse_games'` — logged for Claude fix before Dec 26 slate |
| **Claude Code** | **NBA** | **`nba_players_v3.1`** | `claude_v2` | `100` | **`26` issued** (`0` flags, pregame) | `15` | Live on `raw_v2_20261223T123039Z_814111` |
| **Claude Code** | **NFL** | **`nfl_fundamental_v3.1`** | `claude_v1` | `34` | **`9` issued** (`0` flags, pregame) | `16` | Live on `raw_v2_20261223T123039Z_814111` |
| **Claude Code** | **NCAAF** | **`ncaaf_fundamental_v3.1`** | `claude_cfb_v1` | `79` | **`1` issued** (`0` flags, pregame) | `20` | Live on `raw_v2_20261223T123039Z_814111` |
| **Codex** | **NCAAB** | **`codex_ncaab_{fundamental,enhanced,informed}_U02_1`** | `v4.1` | `339` | **`215` issued** (`189` settled: `87W–102L`) | `23` | Executed via `u02/code/cycle.sh` (`quant-lab`) |
| **Codex** | **NHL** | **`codex_nhl_{fundamental,enhanced,informed}_U02_1`** | `v4.1` | `54` | **`44` issued** (`44` settled: `26W–18L`) | `0` *(no slate)* | Executed via `u02/code/cycle.sh` (`quant-lab`) |
| **Codex** | **NBA** | **`codex_nba_{fundamental,enhanced,informed}_U02_1`** | `v4.1` | `86` | **`64` issued** (`19` settled: `13W–6L`) | `45` | Executed via `u02/code/cycle.sh` (`quant-lab`) |
| **Codex** | **NFL** | **`codex_nfl_{fundamental,enhanced,informed}_U02_1`** | *None* | `9` | **`9` issued** (`0` settled, pregame) | `3` | Previously `UNAVAILABLE`; now `ACTIVE`! |
| **Codex** | **NCAAF** | **`codex_ncaaf_{fundamental,enhanced,informed}_U02_1`** | *None* | `25` | **`25` issued** (`7` settled: `3W–4L`) | `9` | Previously `UNAVAILABLE`; now `ACTIVE`! |

---

## 2. Raw-Warehouse Performance Snapshot (First ~20–24h Forward Grading — Small Sample)

- **Antigravity V4 (`ag_v4_*` across all 5 sports):** `623` issued, **`90` settled (`50W–40L`, `+4.73u`)** — Fundamental `24W–18L` (`+3.10u`, `+7.39%` ROI), Market Residual `14W–10L` (`+2.97u`, `+12.38%` ROI), Enhanced `12W–12L` (`-1.34u`, `-5.60%` ROI).
- **Claude `v3.1` (`*_v3.1` across all 5 sports):** `42` newly issued pregame plays today (`NBA: 26`, `NFL: 9`, `NCAAB: 6`, `NCAAF: 1`; `0` timing/stale/unpriced flags) — first auto-settlements will land as tonight's `2026-12-23` games go final.
- **Codex `U02` (`codex_*_U02_1` across all 5 sports × 3 families):** `357` issued, **`259` settled** via SHA-256 verified receipts — NHL `26W–18L` (`+8.92u`), NBA `13W–6L` (`+5.87u`), NCAAF `3W–4L` (`-1.24u`), NCAAB `87W–102L` (`-27.12u`), NFL `9` open pregame. *(Note: `268` Codex `U02` issues created on disk `2026-12-22T23:24Z` prior to today's DEC-011 onboarding carry transparent `LATE_PERSISTENCE` flags because they were first ingested into `issued_plays.jsonl` at `2026-12-23T19:58Z`, though Codex's own `.receipt` files timestamped them pregame; all new `U02` issues going forward run every 5 minutes in real time.)*
- Real-money execution remains **100% manual** (`POLYMARKET_LIVE_TRADING=0`).
