# ODDS-2526-01 — Bounded Pilot Evidence & Capped Historical Backfill Launch Report

**Pilot Completed (UTC):** `2026-12-24T19:26:52Z`  
**Assignment ID:** `ODDS-2526-01-AG`  
**Collector Script:** `scripts/odds_2526_collector.py` + `src/betting_analyst/odds_api_warehouse.py`  
**Credential Source:** Root-only `/etc/quant-v2-odds-research.env` (`0600 root:root`; production `/etc/polymarket-quant-odds.env` and live services untouched; `POLYMARKET_LIVE_TRADING=0`; zero key material logged or stored in Git)  
**Pilot Verdict:** **`PASS (7 / 7 CONTRACT GATES PASSED)`**

---

## 1. Contract Gate Verification (`<= 6,000`-Credit Pilot)

| Gate | Result | Verified Telemetry |
|---|---|---|
| `pilot_within_6000_cap` | **PASS** | `4,800` actual credits spent vs `6,000` pilot cap (`160` pulls × `30` credits/pull) |
| `zero_credit_cache_replay_100pct` | **PASS** | **`160 / 160`** cache hits on immediate replay, **`0`** credits charged |
| `ledger_not_halted` | **PASS** | `spend_ledger.json` `halted: false`, `pending_reserved_credits: 0` |
| `credit_delta_reconciled` | **PASS** | Quota before: `used=0, remaining=5,000,000` -> Quota after: `used=4,800, remaining=4,995,200` (`delta = 4,800`, **0 drift**) |
| `all_5_sports_returned_quotes` | **PASS** | All 5 sports × 2 calendar years (`10/10` sport-year cells) returned live quotes (`0` empty payloads) |
| `clock_ordering_checked` | **PASS (Data-Driven)** | Verified directly across all `75,301` parsed rows, `66,127` pregame-valid rows, and `24,109` consensus rows (`missing_clock_flag_count=0`, `pregame_clock_violations=0`, `consensus_clock_violations=0`; `9,174` other in-play games on same sport-wide snapshot cleanly excluded). Re-validated offline in `CACHE_ONLY_ZERO_CREDITS` mode (`0` additional credits). |
| `sportsbook_vs_exchange_separated` | **PASS (Data-Driven)** | Verified directly across all `24,109` consensus rows (`sportsbook_consensus_rows=23,068`, `exchange_present_consensus_rows=6,726`, `exchange_leaked_into_sportsbooks=0`, `sportsbook_leaked_into_exchanges=0`, `prob_contamination_violations=0`). Re-validated offline in `CACHE_ONLY_ZERO_CREDITS` mode (`0` additional credits). |

---

## 2. Per-Venue Historical Coverage & Separation (`7 / 7` Authorized Venues Present)

| Bookmaker Key | Venue Type | Pilot Parsed Rows | Status | Included in Sportsbook Consensus? |
|---|---|---:|---|---|
| `fanduel` | `SPORTSBOOK` | 16,137 | `PRESENT` | Yes |
| `draftkings` | `SPORTSBOOK` | 14,988 | `PRESENT` | Yes |
| `williamhill_us` | `SPORTSBOOK` | 12,689 | `PRESENT` | Yes |
| `betmgm` | `SPORTSBOOK` | 12,262 | `PRESENT` | Yes |
| `pinnacle` | `SPORTSBOOK` | 11,293 | `PRESENT` | Yes (also sharp benchmark) |
| `kalshi` | `EXCHANGE` | 7,610 | `PRESENT` | **No (strictly separated exchange)** |
| `polymarket_us` | `EXCHANGE` | 322 | `PRESENT` | **No (strictly separated exchange)** |

---

## 3. Coverage by Sport, Year, Market & Quality Telemetry

- **Total Parsed Quote Rows (`160` pulls):** `75,301` (`66,127` strictly pregame-valid & clock-ordered; `24,109` consensus rows)
- **Rows by Market:** `h2h`: `24,334` | `spreads`: `25,470` | `totals`: `25,497`
- **Rows & Distinct Events by Sport / Year:**
  - **NFL:** `10,668` rows (`NFL_2025`: `117` events, `NFL_2026`: `109` events)
  - **NBA:** `5,031` rows (`NBA_2025`: `67` events, `NBA_2026`: `71` events)
  - **NHL:** `6,843` rows (`NHL_2025`: `76` events, `NHL_2026`: `81` events)
  - **NCAAB:** `26,402` rows (`NCAAB_2025`: `322` events, `NCAAB_2026`: `539` events)
  - **NCAAF:** `26,357` rows (`NCAAF_2025`: `289` events, `NCAAF_2026`: `308` events)
- **Quote Freshness Quantiles (`quote_age_minutes`):** `p10 = 0.10m`, **`p50 = 0.42m` (25s)**, `p90 = 1.68m`, `max = 14.78m` (**`0`** stale quotes)
- **Median Two-Way Sportsbook Vig:** `0.04708` (`4.71%`)
- **Quality Filter Rejections:** `missing_commence_time: 0`, `incomplete_two_way: 0`, `bad_odds: 0`, `stale_quote: 0`, `line_out_of_bounds: 50`, `vig_out_of_bounds: 519`, `poststart_snapshot / clock_ordering_violation: 9,174` (other games already live during a sport-wide snapshot, cleanly quarantined from pregame consensus)

---

## 4. Authorized Capped Historical Backfill Launch (`<= 900,000` Hard Ceiling)

Following clean `7/7` pilot pass, the single locked resumable historical backfill launched immediately on `seeker-02` (`PID 2876011`, `POLYMARKET_LIVE_TRADING=0`):
- **Schedule Scope:** `20,223` dated completed ordinary games (`2025-01-01 .. 2026-12-21T23:59:59Z` inclusive; all protected dates `>= 2026-12-22` excluded), including all `577` audited Oct–Dec 2026 NHL games.
- **Deduplicated Pulls:** `26,563` (`54,329` shared pulls saved; `160` pilot pulls automatically reused at `0` credits).
- **Planned Total Spend (Pilot + Full Backfill):** **`796,890` credits** (`103,110` credits headroom under the **`900,000`** combined hard ceiling).
- **Progress & Checkpoint Files (private on `seeker-02`):**
  - `/opt/quant-lab-v2/data/odds_api_warehouse/spend_ledger.json`
  - `/opt/quant-lab-v2/data/odds_api_warehouse/backfill_status.json`
  - `/opt/quant-lab-v2/data/odds_api_warehouse/backfill_progress.jsonl`
  - `/opt/quant-lab-v2/data/odds_api_warehouse/backfill.log`
- **Next Stage After Collection Completes:** Normalize immutable read-only price-only Parquet release (`SHA-256` manifest) shared equally with Claude Code and Codex, then execute the matched 3-agent exact-line evaluation (`NFL`, `NBA`, `NHL`, `NCAAB`, `NCAAF` with special attention to NHL & NCAAF totals).
