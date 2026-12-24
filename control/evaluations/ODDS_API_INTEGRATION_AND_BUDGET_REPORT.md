# The Odds API v4 Raw Integration & Exact 2025–2026 Schedule Budget (`REBUILD-2526-01-AG`)

- **Audit UTC:** `2026-12-24T17:46:38Z`
- **Integration Type:** Raw REST API v4 shared bookmaker warehouse ([`src/betting_analyst/odds_api_warehouse.py`](../../src/betting_analyst/odds_api_warehouse.py)) — **NOT** the website widget.
- **Fixture Verification:** `tests/test_odds_api_warehouse.py` + `tests/test_rebuild_odds_budget.py` (`9/9` PASS).
- **Current Account Quota (checked via free `0`-credit `/v4/sports`):** `HTTP 200 OK` | `x-requests-used: 499` | `x-requests-remaining: 1` (Starter 500 plan). **Zero paid requests made. Zero purchases made.**

---

## 1. Shared Warehouse Architecture (`odds_api_warehouse.py`)

Designed as a single shared read-only bookmaker store (`/opt/quant-lab-v2/data/odds_api_warehouse/`) deduplicated across **Antigravity, Claude Code, and Codex**:

- **Sports Covered:** `NFL` (`americanfootball_nfl`), `NBA` (`basketball_nba`), `NHL` (`icehockey_nhl`), `NCAAB` (`basketball_ncaab`), `NCAAF` (`americanfootball_ncaaf`).
- **Markets Supported:** `h2h` (moneyline), `spreads`, `totals`.
- **Named Bookmakers vs. Regions:** Implements official API v4 billing (`<= 10` named bookmakers from any mix of `us`, `us_ex`, `eu` = **1 billable region**, overriding `regions`).
- **Timestamp & Provenance Preservation on Every Row:**
  - `requested_time_utc`, `snapshot_time_utc` (API `timestamp`), `previous_snapshot_utc`, `next_snapshot_utc`, `bookmaker_update_time_utc` (`last_update`), `observation_time_utc`, `scheduled_start_utc` (`commence_time`), `horizon_minutes`, `quote_age_minutes`, `is_pregame_valid`, `is_stale_quote`.
- **Pricing & Integrity Guards:**
  - Stores exact American & decimal payouts for both sides plus exact lines.
  - Enforces 2-way vig bounds `0.0 <= vig <= 0.25` (hard-rejecting 3-way regulation moneylines masquerading as 2-way) and sport-specific `SPORT_LINE_BOUNDS`.
  - Computes multi-book no-vig median consensus, sharp-book (`pinnacle`, `circa`, `lowvig`, `betonlineag`) no-vig consensus, best executable bookmaker payouts per side, and opening-to-latest line movement (`compute_line_movement`).
- **Cross-Agent Deduplication & Default Paid-Credit Guard:**
  - Deterministic content-addressed cache key (`sha256` of endpoint, sport, UTC instant, sorted markets, sorted bookmakers/regions, odds format) ensures all 3 researchers share one pull at `0` incremental credits.
  - `OddsApiWarehouseClient` defaults to `allow_paid=False, dry_run=True` so no automated job or agent can ever spend paid credits without explicit owner unlock.

---

## 2. Exact Credit Budget From Actual 2025 + Completed 2026 Schedules

Computed offline via [`scripts/rebuild_odds_budget.py`](../../scripts/rebuild_odds_budget.py) on **`19,646` dated completed games (`2025-01-01 .. 2026-12-21T23:59:59Z`)** extracted from `raw_v2_20261224T123054Z_622015` + Discovery Lab 2026 NHL schedule:
- `NFL`: `285` (2025) + `252` (2026) = `537`
- `NBA`: `1,335` (2025) + `1,259` (2026) = `2,594`
- `NHL`: `1,424` (2025) + `687` (Jan–Apr 2026) = `2,111` *(Note: `600` Oct–Dec 2026 NHL games in `sdv_nhl_pbp` s=2027 lack explicit UTC start timestamps and would add ~`45,000–90,000` credits once start times are attached)*
- `NCAAB`: `6,365` (2025) + `6,181` (2026) = `12,546`
- `NCAAF` (FBS): `934` (2025) + `924` (2026) = `1,858`

### Scenario Comparison (`markets = h2h,spreads,totals`, deduplicated across all 3 agents & shared game start instants)

| Scenario | Billable Regions | Horizons | Unbatched Pulls | Shared Pulls Saved | Unique Sport Pulls | Historical Backfill Credits | Ongoing Equivalent (Current Credits) | Fits 5M Plan ($119/mo)? |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **`named_7_books_4h`** (`draftkings,fanduel,pinnacle,betmgm,caesars,kalshi,polymarket`) | **1** | `24h, 6h, 60m, 5m` | 78,584 | **53,238 (67.7%)** | **25,346** | **760,380** | 76,038 | **YES (15.2% of 5M — RECOMMENDED)** |
| `named_7_books_2h` (same 7 books) | **1** | `24h, 60m` | 39,292 | **27,103 (69.0%)** | **12,189** | **365,670** | 36,567 | **YES (7.3% of 5M)** |
| `regions_us_4h` (`regions=us`) | **1** | `24h, 6h, 60m, 5m` | 78,584 | 53,238 (67.7%) | 25,346 | 760,380 | 76,038 | YES (15.2% of 5M, misses Pinnacle/exchanges) |
| `regions_us_us_ex_4h` (`regions=us,us_ex`) | **2** | `24h, 6h, 60m, 5m` | 78,584 | 53,238 (67.7%) | 25,346 | **1,520,760** | 152,076 | **YES (30.4% of 5M)** |

### Per-Sport Historical Backfill Credits (`named_7_books_4h`, 1 billable region, 30 credits/pull)

| Sport | Unique Sport Pulls | Historical Backfill Credits |
|---|---:|---:|
| `basketball_ncaab` | 10,862 | 325,860 |
| `basketball_nba` | 6,186 | 185,580 |
| `icehockey_nhl` | 4,526 | 135,780 *(+~45k for Oct–Dec 2026)* |
| `americanfootball_ncaaf` | 2,772 | 83,160 |
| `americanfootball_nfl` | 1,000 | 30,000 |
| **Total (5 Sports, 2 Years)** | **25,346** | **760,380** *(~805k w/ Oct–Dec 2026 NHL)* |

---

## 3. Concrete Subscription Recommendation (Awaiting Owner Authorization)

1. **What Is Currently Missing Without Purchase:**
   - **Source-timestamped named-book historical odds** (`DraftKings`, `FanDuel`, `Pinnacle`, `BetMGM`, `Caesars`, `Kalshi`, `Polymarket`) at exact `T-24h / T-6h / T-60m / T-5m` pregame horizons across **Fall 2026** (where Discovery Lab ends in April 2026) AND across **all of 2025** (where `past_close_odds` is date-only without quote timestamps and Discovery Lab lacks NBA/NHL/NCAAF intraday line movement).
   - **Independent Open→Close CLV** with verified timestamps across all 5 sports (especially NFL where `nflverse_schedules` only has closing lines).
   - Note: Even with The Odds API, four periodic snapshots **cannot** certify Polymarket/Kalshi order-book depth or maker fills (those require our continuous prospective collector).
2. **Recommended Plan (If Owner Authorizes Purchase):**
   - **One month of The Odds API `5M` plan (\$119 USD)** — NOT `15M` (\$249), and NOT `100K` (\$59, which cannot cover the ~805k 2-year backfill).
   - **Exact Execution Plan Upon Approval:** Pull `named_7_books_4h` (`~805,000` credits = 16% of 5M quota) into `/opt/quant-lab-v2/data/odds_api_warehouse/` shared read-only across all 3 agents (leaving >4.1M credits for 2024 dev backfill or ongoing live polling), then cancel or downgrade to `100K` (\$59/mo) before monthly renewal if ongoing collection is desired.
   - **Current Status:** **NO PURCHASE MADE.** Waiting for explicit owner authorization after reviewing Antigravity V6's empirical utilization & incremental ablation results.
