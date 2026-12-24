# DASHBOARD-INTEGRITY-01 — Complete Before-and-After Audit, Reconciliation & Architecture Report

**Completed (UTC):** `2026-12-24T19:09:09Z`  
**Owner / Executor:** Antigravity (Central Evaluator & Dashboard Engineering)  
**Deployed Production Commit (`seeker-02:/opt/betting-analyst-quant`, branch `deploy/prod`):** `6caa0de0a9846833edc740f64d31e649e8787af4`  
**Live Service Verified:** `polymarket-quant-dashboard.service` (`127.0.0.1:8787`, `systemctl is-active` = `active`)  
**Safety Posture:** Automated trading **DISABLED (`0` bots, `POLYMARKET_LIVE_TRADING=0` across all daemons, crons & research processes)**; owner handles all real-money orders manually; zero secrets logged or exposed; zero historical plays or losses deleted.

---

## 1. Executive Summary (Before vs. After)

| Audit Area | Before (`deploy/prod @ d5e59a2`) | After (`deploy/prod @ 6caa0de`) | Verified Live Evidence |
|---|---|---|---|
| **1. Trading Safety & UI Label** | Top header & Bet Slip showed ambiguous `"LIVE"` / `"Live Armed"`; systemd unit comment falsely claimed `"ZERO order-placing code"`. | Unambiguous **`AUTO-TRADING OFF • MANUAL TICKET`** & **`Manual Ticket (Auto-Trade OFF)`** badges; systemd description corrected. Verified **`0`** automated order submissions across `1,201` rows in `pm_us_order_audit.jsonl` (`405` manual owner clicks only). | `GET /` verified zero `"Live Armed"` strings; `/api/official-plays` returns `automated_trading_enabled: false, manual_execution_only: true`. |
| **2. Plays Model Source** | `Plays` tab fetched `/api/comparison` (`/var/lib/edge-comparison/latest.json`) running deprecated legacy clones (`nfl_v6`/`nba_v8`/`ncaaf_v4` + `openai_*_v2` + `claude_v1/v2`). | Primary **Official Model Plays** board wired to **`GET /api/official-plays`** backed by **`configs/model_registry_v2.json`**. Uses ONLY `PRIMARY_ACTIVE` models (`ag_v4_1_*`, `claude *_v3.1/v3.0`, `codex_*_U02_1`). **Zero silent legacy fallback**—unavailable models show explicit **`UNAVAILABLE` + reason + last inference UTC**. Legacy comparison quarantined into collapsed archive drawer & labeled archive tab. | `GET /api/official-plays` evaluated `142` upcoming markets (`105` multi-agent, `32` single-agent, `5` all-unavailable) with **0** legacy versions leaked. |
| **3. Single Source of Truth** | No unified registry; `Plays`, `Model Records`, and `Model Arena` pointed to 3 separate files/model sets. | Declarative **`configs/model_registry_v2.json`** + **`src/betting_analyst/model_registry_v2.py`** + **`GET /api/model-registry`** shared across Official Plays and Model Records. Future `antigravity_v6.0`, `claude_v3.2`, and `codex_U03` pre-slotted as `RESEARCH_OFFLINE` (declarative promotion, zero dashboard rewrite). | `GET /api/model-registry`: `15` `PRIMARY_ACTIVE`, `13` `SECONDARY_VARIANT`, `1` `UNAVAILABLE` (`nhl_players_v3.1`), `3` `RESEARCH_OFFLINE`, `9` `LEGACY_ARCHIVE`; live provenance (`raw_v2_20261224T123054Z_622015`, `dlab_v2_20261224T001533Z_899705`, `kenpom_pit_2026-12-23.csv`). |
| **4. Grading Ledger Reconciliation** | `Model Records` defaulted to **`PAPER_WIN = 'daily'`** (rolling 24h) while nav badge showed All-Time (`2,526`), causing `1,024 / 412` vs `1,891 / 654` confusion and hiding Codex NHL (`0–0` in 24h vs `28W–26L` All-Time). `plays` payload truncated at `500` rows. Internal `"DEC-011"` labels exposed to user. | Default changed to **`PAPER_WIN = 'all_time'`** (`All-Time (Since Dec 22, 2026)`). Window switch consistently updates badge, header, KPIs, breakdown tables, and plays table. `plays` cap raised to `5,000` (`plays_payload_truncated: false`, all `2,528` rows visible). Plain-English labels everywhere. | `GET /api/paper-tracking` (`schema_version: 2.1`) reconciles **1:1** against `issued_plays.jsonl`: **`2,528`** all-time plays, **`1,271`** settled, Codex NHL **`28W–26L` (`+2.805u`, `+5.20% ROI`)**. |
| **5. Consensus & Independence** | Equal arithmetic average `(pCx + pAg + pCl)/3` over legacy clones (`72.2%` within 1pp, `r=0.9966`). `consensus_disagreement` extended ALL variants per agent (up to 8x vote inflation). | Strict **1-agent-1-vote** (`PRIMARY_ACTIVE` only) per `(event, market, line, side, horizon)`. Separate **`unique_consensus_record`** graded independently (`12W–24L`, `-11.003u`, `-30.56% ROI` on `n=36` settled 2+ agent plays—honestly showing consensus is NOT profitable yet). Walk-forward OOS combiner benchmark (`n=45`) compares equal arithmetic, equal log-odds, performance-weighted, correlation-adjusted, and market ask. | Primary `within_1pp` dropped from `72.2%` -> **`9.8%–11.1%`**. `test_unique_consensus_deduplicates_agent_variants` proves 5 multi-variant plays collapse to **1** unique consensus decision. |
| **6. Honest Edge & Pricing** | Defaulted to **`PRICE_MODE = 'bid'`** (unfilled resting bid) and applied **`netFeeOf = fee * 0.30`** (assuming expiring Dec 31, 2026 70% API taker rebate on AG/Combined!). | Default **`PRICE_MODE = 'now'`** (**Executable Best Ask + Full Gross Official API Fee** `ceil(6.95*p*(1-p))/100`). Dec-31-expiring 70% promo rebate strictly excluded from default Net EV (API taker only, not mobile app/maker bids). Separate columns/fields for Executable Ask, Unfilled Resting Bid (`UNFILLED_NOT_EXECUTABLE`), Gross Edge, Net EV (Gross Fee), Slippage (+1c) EV, Original Issued Price, and CLV (`Unavailable` when missing). | `test_honest_pricing_excludes_promo_rebate_and_separates_resting_bid` PASS; live `/api/official-plays` reports `default_pricing_basis: EXECUTABLE_BEST_ASK_PLUS_GROSS_OFFICIAL_API_FEE`. |

---

## 2. Trading Safety Audit (Item 1 — First Priority)

Verified live across all running processes, systemd units, crontabs, and `/opt/betting-analyst-quant/data/pm_us_order_audit.jsonl` on `seeker-02` (without reading or logging any secrets or env file values):

| Process / Cron | Effective `POLYMARKET_LIVE_TRADING` | Secrets Mounted | Automated Orders Placed |
|---|---|---|---|
| `polymarket-quant-daemon.service` | `0` | None | **0** |
| `quant-lab-dashboard.service` (`:8788`) | `0` | None | **0** |
| `quant-lab-controller.service` | `0` | None | **0** |
| `/etc/cron.d/quant-v2-paper-tracking` (`*/5 * * * *`) | `0` | None | **0** |
| `/etc/cron.d/quant-v2-blind-prospective-inference` | `0` | None | **0** |
| `/etc/cron.d/quant-v2-prospective-holdout` | `0` | None | **0** |
| `/etc/cron.d/quant-v2-kenpom-pit-archive` | `0` | None | **0** |
| `/etc/cron.d/quant-v2-raw-warehouse-daily` | `0` | None | **0** |
| `/etc/cron.d/quant-v2-discovery-lab-resume` | `0` | None | **0** |
| `polymarket-quant-dashboard.service` (`:8787`) | Owner manual ticket env (`EnvironmentFile=/etc/polymarket-quant-account.env`, untouched) | Read balances + manual browser preview/submit ONLY | **0 automated** (`405` manual owner browser clicks in `pm_us_order_audit.jsonl` `2026-12-14..2026-12-24`; `0` `pm_us_bot` / `auto_order` / `bot_` entries) |

**Root cause of `"Live Armed"` finding:** The browser UI rendered `"LIVE"` / `"Live Armed"` whenever `DATA.trading_armed` was true for the owner's manual browser ticket, while the systemd description comment still read `"Strictly Read-Only ... ZERO order-placing code"`. Both are now corrected to explicitly distinguish **`AUTO-TRADING OFF (0 BOTS)`** from **`MANUAL TICKET (OWNER CLICK ONLY)`**.

---

## 3. Complete Grading Ledger Reconciliation (Item 4)

All numbers below were verified directly against the immutable append-only ledger `/opt/betting-analyst-quant/data/paper_tracking/issued_plays.jsonl` and live `GET /api/paper-tracking` at **`2026-12-24T19:09:09Z`**. Zero rows or losses were deleted or modified.

### 3.1 Why Dec 23 (`1,891 / 654`) vs. Browser Audit (`1,024 / 412`) vs. Current (`2,528 / 1,271`) Disagreed

1. **Hardcoded Rolling 24h Default (`let PAPER_WIN = 'daily';`):** The browser audit viewed the default `Daily (24h)` tab, which filters strictly to `issue_utc >= now - 24h` (`1,024` plays / `412` graded during the Dec 23–24 browser audit; `962` plays / `373` graded at `2026-12-24T19:09Z`), whereas the navigation tab badge `pt-cnt` displayed `counts.total_dec011_plays` (**All-Time**).
2. **Why Codex NHL Showed `0–0`:** No NHL games were scheduled or issued in the rolling 24h window (`codex | NHL` in `daily` = `0` plays / `0–0`), while All-Time (`since 2026-12-22T20:22:33Z`) contains all **`54` settled Codex NHL plays (`28W–26L`, `+2.805u`, `+5.20% ROI`)** (up from `26W–18L` on Dec 23 after the final 10 Dec 23 NHL games settled).
3. **Payload Truncation (`plays[:500]`):** The previous `/api/paper-tracking` response sliced `plays` to the latest `500` records, hiding older settled records (including Codex NHL) from the plays ledger table. Raised to `5,000` (`plays_payload_truncated: false`, `2,528 / 2,528` rows present).
4. **Growth from `1,891` -> `2,528`:** Normal additive 5-minute prospective issuance of Dec 24–27 NFL, NBA, NCAAB, and NCAAF bowl markets since the Dec 23 snapshot.

### 3.2 Reconciled Window Totals (`as of 2026-12-24T19:09:09Z`, Tracking Since `2026-12-22T20:22:33Z`)

| Reporting Window | Issued Plays | Unique Exposures | Settled | Open / Pending | Pregame Valid | Late Exceptions | Stale Quote Flags | Withdrawn (Still Graded) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All-Time (Default)** | **2,528** | **927** | **1,271** | **1,257** | **2,021** | 271 | 241 | 384 |
| **Monthly (30d)** | 2,528 | 927 | 1,271 | 1,257 | 2,021 | 271 | 241 | 384 |
| **Weekly (7d)** | 2,528 | 927 | 1,271 | 1,257 | 2,021 | 271 | 241 | 384 |
| **Daily (Rolling 24h)** | 962 | 430 | 373 | 589 | — | — | — | — |
| *Pre-Cutover Archive (`< 2026-12-22T20:22:33Z`, preserved separately)* | *70* | — | — | — | — | — | — | — |

### 3.3 Reconciled All-Time Performance by Agent & Sport (`2026-12-24T19:09:09Z`)

| Agent | Sport | Issued | Settled | W–L | Units P&L | Paper ROI | Daily (24h) Issued / Settled |
|---|---|---:|---:|---:|---:|---:|---:|
| **Antigravity** | **All Sports** | **1,429** | **468** | **232–236** | **-26.477u** | **-5.66%** | 559 / 140 |
| Antigravity | NBA | 453 | 184 | 95–89 | -0.588u | -0.32% | — |
| Antigravity | NCAAB | 194 | 192 | 102–90 | -1.421u | -0.74% | — |
| Antigravity | NCAAF | 369 | 72 | 24–48 | -26.133u | -36.30% | — |
| Antigravity | NFL | 328 | 0 | 0–0 | +0.000u | — | — |
| Antigravity | NFL_PROPS | 5 | 0 | 0–0 | +0.000u | — | — |
| Antigravity | NHL | 80 | 20 | 11–9 | +1.665u | +8.32% | — |
| **Claude** | **All Sports** | **464** | **201** | **90–111** | **-31.354u** | **-15.60%** | 191 / 45 |
| Claude | NBA | 163 | 75 | 31–44 | -14.728u | -19.64% | — |
| Claude | NCAAB | 92 | 90 | 40–50 | -16.851u | -18.72% | — |
| Claude | NCAAF | 102 | 26 | 10–16 | -6.215u | -23.90% | — |
| Claude | NFL | 90 | 0 | 0–0 | +0.000u | — | — |
| Claude | NHL | 17 | 10 | 9–1 | +6.439u | +64.39% | — |
| **Codex** | **All Sports** | **635** | **602** | **252–350** | **-112.853u** | **-18.75%** | 212 / 188 |
| Codex | NBA | 152 | 152 | 61–91 | -27.493u | -18.09% | — |
| Codex | NCAAB | 361 | 361 | 151–210 | -77.274u | -21.41% | — |
| Codex | NCAAF | 53 | 35 | 12–23 | -10.892u | -31.12% | — |
| Codex | NFL | 15 | 0 | 0–0 | +0.000u | — | — |
| Codex | NHL | **54** | **54** | **28–26** | **+2.805u** | **+5.20%** | **0 / 0 (Holiday break)** |

Avg All-Time CLV by Agent: Antigravity `-0.391c (n=571)`, Claude `-0.164c (n=216)`, Codex `-0.724c (n=446)`.

---

## 4. Model Independence & 1-Agent-1-Vote Consensus Audit (Item 5)

### 4.1 Why Legacy Antigravity & Codex Were Within 1pp (`342/426` Historical / `2,261/3,130` Current)

`src/betting_analyst/comparison.py:166-175` invoked the exact same `betting_analyst.pm_us_paper.ConfigurableEnsemble` class on the exact same ESPN CSV cache for both `original` (`nfl_v6`/`nba_v8`/`ncaaf_v4`) and `codex` (`/opt/quant-lab-v2/workspaces/openai/research/providers/openai/<sport>/challenger_v2.json`).

| Regime / Pair | Matched N | Raw Prob Corr ($r$) | Within 1pp | Market-Rel Residual Corr | Forecast Error Corr | Same Side % | Shared Dependencies |
|---|---:|---:|---:|---:|---:|---:|---|
| **Legacy Snapshot (`original` vs `codex`, QUARANTINED)** | 3,130 | **0.9966** | **72.2% (2,261)** | — | — | — | Same `ConfigurableEnsemble` + ESPN caches |
| **Legacy History (`original` vs `codex`, QUARANTINED)** | 496 | **0.9838** | **43.8% (217)** | **0.9032** | — | — | Same `ConfigurableEnsemble` + ESPN caches |
| **Primary Registered: `antigravity` vs `codex`** | 27 fc / 27 set | 0.9148 | **11.1% (3)** | 0.6139 | 0.9936 | 92.6% | Shared raw warehouse & PM US quotes ONLY |
| **Primary Registered: `antigravity` vs `claude`** | 61 fc / 27 set | 0.8463 | **9.8% (6)** | 0.6668 | 0.9815 | 59.3% | Shared raw warehouse & PM US quotes ONLY |
| **Primary Registered: `codex` vs `claude`** | 39 fc / 19 set | 0.8130 | **10.3% (4)** | **-0.1627** | 0.9824 | 73.7% | Shared raw warehouse & PM US quotes ONLY |

### 4.2 Strict 1-Agent-1-Vote Unique Consensus Record (Graded Separately from Individual Models)

Restricted strictly to `PRIMARY_ACTIVE` models (1 vote per agent per `(sport, market_slug, line)`):

| Unique Consensus Bucket (All-Time) | Unique Decisions | Settled | W–L | Win % | Units P&L | Paper ROI | Avg CLV |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All 2+ Agent Consensus (Unique)** | **86** | **36** | **12–24** | **33.33%** | **-11.003u** | **-30.56%** | -0.256c |
| 2-Agent Agreement (Unique) | 72 | 28 | 9–19 | 32.14% | -10.672u | -38.11% | -0.053c |
| 3-Agent Agreement (Unique) | 14 | 8 | 3–5 | 37.50% | -0.331u | -4.13% | -0.864c |
| Split Disagreement (Opposite Sides) | 24 | 12 | 9–3 | 75.00% | +4.414u | +36.78% | -0.031c |
| Solo 1-Agent Only (Unique) | 334 | 162 | 74–88 | 45.68% | -23.220u | -14.33% | -0.834c |

> **Honest Assessment:** Consensus is **NOT** assumed profitable and currently loses (`-30.56% ROI`, `-0.256c CLV` on `n=36` settled unique primary consensus decisions).

### 4.3 Walk-Forward Earlier-OOS Combiner Comparison (`n=45` Multi-Agent Settled Primary Markets)

| Combiner Method (Weights Trained Strictly on Earlier Settled Games) | Settled N | Brier (lower better) | Log-Loss (lower better) |
|---|---:|---:|---:|
| `equal_arithmetic` (Baseline) | 45 | 0.25883 | 0.71057 |
| `equal_log_odds` | 45 | **0.25863** | **0.71005** |
| `performance_weighted_oos` | 45 | 0.25872 | 0.71026 |
| `correlation_adjusted_oos` | 45 | 0.25872 | 0.71026 |
| **`market_ask_baseline`** | **45** | **0.25083** | **0.69848** |

---

## 5. Declarative Model Source Mapping (`configs/model_registry_v2.json`)

| Sport | Antigravity (`PRIMARY_ACTIVE`) | Claude (`PRIMARY_ACTIVE`) | Codex (`PRIMARY_ACTIVE`) | Explicit `UNAVAILABLE` / Future Slots |
|---|---|---|---|---|
| **NFL** | `ag_v4_1_enhanced_v4.1` (`ML/SPREAD/TOTAL`) | `nfl_fundamental_v3.1` (`ML/SPREAD/TOTAL`) | `codex_nfl_fundamental_U02_1` (`ML` only) | `antigravity_v6.0`, `claude_v3.2`, `codex_U03` (`RESEARCH_OFFLINE`) |
| **NBA** | `ag_v4_1_fundamental_v4.1` (`ML/SPREAD/TOTAL`) | `nba_players_v3.1` (`ML/SPREAD/TOTAL`) | `codex_nba_fundamental_U02_1` (`ML` only) | Same declarative future slots |
| **NHL** | `ag_v4_1_fundamental_v4.1` (`ML/SPREAD/TOTAL`) | `nhl_fundamental_v3.0` (`ML/SPREAD/TOTAL`) | `codex_nhl_fundamental_U02_1` (`ML` only) | `claude:NHL:nhl_players_v3.1` = **`UNAVAILABLE`** (`KeyError: '_warehouse_games'`) |
| **NCAAB** | `ag_v4_1_enhanced_v4.1` (+KenPom PIT `2026-12-23`) | `ncaab_fundamental_v3.1` (`ML/SPREAD/TOTAL`) | `codex_ncaab_fundamental_U02_1` (`ML` only) | Same declarative future slots |
| **NCAAF** | `ag_v4_1_fundamental_v4.1` (`ML/SPREAD/TOTAL`) | `ncaaf_fundamental_v3.1` (`ML/SPREAD/TOTAL`) | `codex_ncaaf_fundamental_U02_1` (`ML` only) | Same declarative future slots |

All 9 legacy models (`nfl_v6`, `nba_v8`, `nhl_v8`, `ncaab_v12`, `ncaaf_v4`, `claude_v1`, `claude_v2`, `claude_cfb_v1`, `openai_challenger_v2`) are explicitly tagged `LEGACY_ARCHIVE` / `DEPRECATED_LEGACY_QUARANTINED` and blocked from voting or filling in.

---

## 6. Verification & Test Evidence

- **New Regression Suite (`tests/test_dashboard_integrity.py`):** **6/6 PASS** locally and on `seeker-02` (registry invariants, zero legacy fallback, honest gross-fee vs expiring Dec-31 70% promo rebate & resting bid separation, 1-agent-1-vote deduplication, correlation-adjusted combiner downweighting, trading safety flags).
- **Combined Server Targeted Suite (`test_dashboard_integrity`, `test_paper_tracking`, `test_comparison`, `test_model_arena`):** **26/26 PASS** (`0.051s`, `POLYMARKET_LIVE_TRADING=0`).
- **Runtime JS Syntax Check:** `node --check` on live `DASHBOARD_HTML` runtime script (`422,909` chars) **PASS** (`0` errors).
- **Live HTTP Verification (`http://127.0.0.1:8787`):**
  - `GET /`: HTTP `200`, `PAPER_WIN = 'all_time'`, `"AUTO-TRADING OFF"`, `"Tracking since Dec 22, 2026"`, zero `"Live Armed"`.
  - `GET /api/model-registry`: HTTP `200`, `15` primary / `13` secondary / `1` unavailable / `3` research / `9` legacy quarantined.
  - `GET /api/official-plays`: HTTP `200`, `142` upcoming markets evaluated, zero legacy model leakage.
  - `GET /api/paper-tracking`: HTTP `200`, `schema_version: 2.1`, **1:1 match (`2,528` plays, `1,271` settled, Codex NHL `28W–26L`)** against `issued_plays.jsonl`.
  - `GET /api/comparison`: HTTP `200` (quarantined legacy research archive preserved intact).

---

## 7. Remaining Blockers

1. **Claude NHL `nhl_players_v3.1` (`UNAVAILABLE`):** Blocked by `KeyError: '_warehouse_games'` in Claude's workspace (Claude Code is actively rebuilding `experiments.rebuild.stage1 nhl_players` on `seeker-02`). Dashboard currently uses frozen `nhl_fundamental_v3.0` as primary and explicitly flags `nhl_players_v3.1` as `UNAVAILABLE` with reason.
2. **Codex Spread/Total Coverage (`UNAVAILABLE` on SPREAD/TOTAL):** Codex `U02_1` currently exports `p_home` (moneyline) only; `pred_margin`/`pred_total` are `null`. Dashboard transparently displays `UNAVAILABLE: Model exports moneyline only` on Spread/Total markets rather than falling back to legacy `openai_*_v2`.
3. **Peer Research Coverage on Holiday Slates:** Codex `U02_1` currently has upcoming Dec 24–27 forecasts on 1 NFL + 2 NCAAF games (0 NBA/NHL/NCAAB holiday games published yet), and Claude `v3.1` has 17 NFL + 2 NBA + 19 NCAAF (0 NCAAB/NHL holiday games published yet). Missing games display `UNAVAILABLE` + last successful inference UTC cleanly.
4. **Prospective Sample Size for Adaptive Combiner Weights:** Walk-forward adaptive weights (`OOS_CORR_PERF_LOG_ODDS`) require `>= 15` earlier settled primary plays per participating agent and currently fall back honestly to `EQUAL_LOG_ODDS_BASELINE` where sample size is still accumulating; `market_ask_baseline` (`0.25083` Brier) still outperforms all 4 combiners (`0.25863–0.25883`) on `n=45` settled markets.
