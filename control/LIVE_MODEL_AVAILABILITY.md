# Live Model Availability & DEC-011 Official Graded Play Status

**Verified (UTC):** `2026-12-23T21:19:06Z`  
**Active Raw Warehouse Release:** `raw_v2_20261223T123039Z_814111` (auto-refreshed `12:30 UTC`) · **Discovery Lab v2:** `dlab_v2_20261223T001520Z_363170` · **Official KenPom PIT:** `kenpom_pit_2026-12-20.csv`  
**Live Operations:** `deploy/prod` + DEC-011 additive multi-agent challenger ingestion (**READ-ONLY DASHBOARD & PAPER TRACKING ONLY — `POLYMARKET_LIVE_TRADING=0`, ZERO AUTOMATED ORDERS**)  
**Services Verified Active:** `polymarket-quant-dashboard` (`active`, `GET /api/paper-tracking` HTTP `200`), `polymarket-quant-daemon` (`active`), `/etc/cron.d/quant-v2-paper-tracking` (`*/5` min), `/etc/cron.d/quant-v2-blind-prospective-inference` (`15:05` & `21:05 UTC` across all 3 agents × 5 sports).

---

## 1. Full 15/15 Multi-Agent Raw-Warehouse Availability (`1,891` Official Plays, `654` Settled, `1,180` Upcoming)

**ALL 15 Provider × Sport slots (`Antigravity`, `Claude`, `Codex` × `NFL`, `NBA`, `NHL`, `NCAAB`, `NCAAF`) are `ACTIVE` off the 78M+ raw warehouse alongside preserved legacy models (zero legacy records modified or deleted). Antigravity V4.1 (`8` proven OOS winners across all 5 sports, `DEC-023`) is now live alongside V4.0.**

| Provider | Sport | Live Raw-Warehouse Challenger(s) | Preserved Legacy Model(s) | Live V4.1 / Peer Plays (`DEC-011`) | Blind Sealed Today (`2026-12-23`) | Notes |
|---|---|---|---|---|---:|---|
| **Antigravity** | **NCAAB** | **`ag_v4_1_{fundamental,enhanced}_v4.1`** + `ag_v4_{fundamental,enhanced,market_residual}_v4.0` | `ncaab_v12` | **`21` V4.1** (`0` flags; `12` fund, `9` enh KP PIT) + V4.0 auto-grading | `41` (`12` V4.1 + `29` V4.0) | V4.1 beats V4.0 (`p=0.008–0.012`, Margin `-2.93 pts`); OS-isolated `antigravity-research` |
| **Antigravity** | **NHL** | **`ag_v4_1_fundamental_v4.1`** *(own xG + causal Ridge)* + `ag_v4_fundamental_v4.0` | `nhl_v8` | **`2` V4.1** (`0` flags) + V4.0 auto-grading | `22` (`11` V4.1 + `11` V4.0) | V4.1 beats V4.0 (`0.66986` vs `0.67047`); OS-isolated `antigravity-research` |
| **Antigravity** | **NBA** | **`ag_v4_1_{fundamental,market_residual}_v4.1`** + `ag_v4_{fundamental,market_residual}_v4.0` | `nba_v8` | **`28` V4.1** (`0` flags; `18` fund, `10` res) + V4.0 auto-grading | `128` (`64` V4.1 + `64` V4.0) | V4.1 fund `p=0.000` (`-1.03 pts` Marg, `-2.13 pts` Tot); V4.1 res beats Open (`0.58765 < 0.58823`) |
| **Antigravity** | **NFL** | **`ag_v4_1_{fundamental,enhanced}_v4.1`** + `ag_v4_{fundamental,enhanced}_v4.0` | `nfl_v6` | **`20` V4.1** (`0` flags; `10` fund, `10` pos-inj enh) + V4.0 auto-grading | `128` (`64` V4.1 + `64` V4.0) | V4.1 beats V4.0 (`-0.66 pts` Margin MAE; pos-weighted injuries beat fund) |
| **Antigravity** | **NCAAF** | **`ag_v4_1_fundamental_v4.1`** + `ag_v4_{fundamental,market_residual}_v4.0` | `ncaaf_v4` | **`24` V4.1** (`0` flags) + V4.0 auto-grading | `89` (`29` V4.1 + `60` V4.0) | V4.1 fund `p=0.000` (`0.49847`, `-3.88 pts` Margin MAE!) |
| **Claude Code** | **NCAAB** | **`ncaab_fundamental_v3.1`** | `claude_v2` | **`6` issued** (`0` flags, pregame) | `7` | Live on `raw_v2_20261223T123039Z_814111` |
| **Claude Code** | **NHL** | **`nhl_players_v3.1`** | `nhl_fundamental_v3.0`, `claude_v1` | Wired (`0` NHL games Dec 23) | `0` *(no slate)* | Note: `v3/nhl/players_prospective.py:55` threw `KeyError: '_warehouse_games'` — logged in `STRENGTHEN-01` |
| **Claude Code** | **NBA** | **`nba_players_v3.1`** | `claude_v2` | **`26` issued** (`0` flags, pregame) | `15` | Live on `raw_v2_20261223T123039Z_814111` |
| **Claude Code** | **NFL** | **`nfl_fundamental_v3.1`** | `claude_v1` | **`9` issued** (`0` flags, pregame) | `16` | Live on `raw_v2_20261223T123039Z_814111` |
| **Claude Code** | **NCAAF** | **`ncaaf_fundamental_v3.1`** | `claude_cfb_v1` | **`1` issued** (`0` flags, pregame) | `20` | Live on `raw_v2_20261223T123039Z_814111` |
| **Codex** | **NCAAB** | **`codex_ncaab_{fundamental,enhanced,informed}_U02_1`** | `v4.1` | **`215` issued** (`189` settled: `87W–102L`) | `23` | Executed via `u02/code/cycle.sh` (`quant-lab`) |
| **Codex** | **NHL** | **`codex_nhl_{fundamental,enhanced,informed}_U02_1`** | `v4.1` | **`44` issued** (`44` settled: `26W–18L`) | `0` *(no slate)* | Executed via `u02/code/cycle.sh` (`quant-lab`) |
| **Codex** | **NBA** | **`codex_nba_{fundamental,enhanced,informed}_U02_1`** | `v4.1` | **`64` issued** (`19` settled: `13W–6L`) | `45` | Executed via `u02/code/cycle.sh` (`quant-lab`) |
| **Codex** | **NFL** | **`codex_nfl_{fundamental,enhanced,informed}_U02_1`** | *None* | **`9` issued** (`0` settled, pregame) | `3` | Active on `raw_v2_20261223T123039Z_814111` |
| **Codex** | **NCAAF** | **`codex_ncaaf_{fundamental,enhanced,informed}_U02_1`** | *None* | **`25` issued** (`7` settled: `3W–4L`) | `9` | Active on `raw_v2_20261223T123039Z_814111` |

---

## 2. Raw-Warehouse Forward Grading Snapshot (`1,891` Total Plays, `654` Settled, `1,180` Upcoming)

- **Antigravity V4.1 (`8` promoted models across all 5 sports, `DEC-023`):** **`95` newly issued strictly pregame official plays** (`NBA: 28`, `NCAAB: 21`, `NCAAF: 24`, `NFL: 20`, `NHL: 2`; **`0` flags, `0` stale quotes, `0` timing exceptions**) and **`180` blind-sealed pregame forecasts (`0` quarantined)**; auto-grading begins as tonight's `2026-12-23` slate finishes. Full OOS A/B proof: [`control/evaluations/ANTIGRAVITY_V41_VS_V40_AB_REPORT.md`](evaluations/ANTIGRAVITY_V41_VS_V40_AB_REPORT.md).
- **Antigravity V4.0 (`10` preserved models across all 5 sports):** `623+` issued, **`90+` settled (`50W–40L`, `+4.73u`)** — preserved side-by-side with V4.1 for clean forward A/B comparison.
- **Claude `v3.1` (`5` sports):** `42` newly issued pregame plays today (`0` flags); awaiting tonight's settlements.
- **Codex `U02` (`15` models across all 5 sports):** `357` issued, **`259` settled** via SHA-256 verified receipts.
- Real-money execution remains **100% manual** (`POLYMARKET_LIVE_TRADING=0`).
