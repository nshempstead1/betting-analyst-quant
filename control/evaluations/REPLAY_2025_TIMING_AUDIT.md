# REPLAY-2025-02 — Pricing-Time Integrity Audit (`TIMING_AUDIT`)

> **Superseded.** Read the [DEC-026 correction](REPLAY_2025_CORRECTION.md) before using these tables. The pricing and feature timestamps do not support the reported verification. The original historical results follow for audit purposes.

**Generated (UTC):** `2026-12-24T01:42:06Z`  
**Parent Directive:** [`control/REPLAY_2025_TIMING_REBUILD.md`](../REPLAY_2025_TIMING_REBUILD.md) (`REPLAY-2025-02`, commit `95d0b57`/`17c11f9`)  
**Contract Implementation:** [`src/betting_analyst/replay_2025/timing_contract.py`](../../src/betting_analyst/replay_2025/timing_contract.py) & [`universe_and_prices.py`](../../src/betting_analyst/replay_2025/universe_and_prices.py) (`13/13` unit tests PASS across all 7 failure modes)  
**Evidence Classification:** `HISTORICAL_DEVELOPMENT_EVIDENCE` (paper-only, `POLYMARKET_LIVE_TRADING=0`, `POLYMARKET_US_2025 = UNAVAILABLE`)

---

## 1. Exact Root-Cause Defects Found in `DEC-025` (Commit `5b41d72`) & Repairs Implemented

| # | Defect Found at Commit `5b41d72` | Scope Affected | Concrete Repair Implemented (`REPLAY-2025-02`) | Impact on `DEC-025` Profitability Claims |
|---:|---|---|---|---|
| 1 | `past_close_odds_*.jsonl` opening quotes have **no publication timestamp** (`minutes_before_start=None`), yet were graded alongside timestamped benchmarks | **9,325** `SPORTSBOOK_OPEN_SIM` game-price rows (NBA `1,243`, NHL `1,343`, NCAAB `5,806`, NCAAF `933`) | Explicitly tagged `UNVERIFIED_OPEN_TIMING` (`validated_for_profitability=False`). Retained ONLY as descriptive simulations. | **NBA & NHL Open gains (`+$4,723` NBA / `+$9,109` NHL in DEC-025) are downgraded from validated profitability to `UNVERIFIED_OPEN_TIMING` descriptive evidence.** |
| 2 | `nflverse_injuries` 2025 has **`0/6,068` non-null `date_modified` timestamps** (vs `6,215/6,215` in 2024) | All NFL `enhanced` models consuming `nflverse_injuries` on 2025 games (`ag_v4_1_enhanced_v4.1`, `ag_v4_2_enhanced_v4.2`) | Explicitly tagged `UNVERIFIED_FEATURE_TIMING` (`validated_for_profitability=False`) on 2025 horizons; injury-free `FUNDAMENTAL` models remain `VERIFIED_DECISION_TIME`. | **NFL `T-24h` `ag_v4_1_enhanced_v4.1` `+$1,113 (+7.42%)` in DEC-025 is downgraded to `UNVERIFIED_FEATURE_TIMING`; validated NFL `T-24h` now uses `ag_v4_1/v4_2_fundamental` + expanded 173-game coverage.** |
| 3 | `universe_and_prices.py:117` appended `Z` directly to `nflverse` Eastern local `gametime` (`13:00 ET` stored as `13:00Z` instead of `18:00Z` EST / `17:00Z` EDT) | All **285** CY 2025 NFL games (`4–5h` early shift in `scheduled_start_utc`) | Repaired via `ZoneInfo('America/New_York').astimezone(timezone.utc)` (`_et_date_time_to_utc`) + unit test `test_nfl_et_to_utc_conversion`. | Corrected `decision_timestamp_utc` and `minutes_before_start` alignment across all 5 NFL fixed horizons (`T-24h..T-5m`). |
| 4 | College team-name join (`school` vs `school + mascot`) missed NCAAB & NCAAF Discovery Lab v2 verified-timestamp odds, and stale ticks had no age limit | Unlocked **+2,926** new `VERIFIED_DECISION_TIME` rows (NCAAB `1,776` pregame + `75–117` fixed horizons, NCAAF `669` pregame, NFL expanded `75 -> 173` games) | Added strict 1-to-1 date+school matcher + explicit horizon staleness caps (`T-24h <= 24h`, `T-6h <= 6h`, `T-60m <= 3h`, `T-15m/T-5m <= 60m`); **63 stale quotes** (`30` T-15m, `25` T-5m, `7` T-60m, `1` NCAAF pregame) caught & excluded as `STALE_QUOTE_EXCLUDED`. | Expanded timing-verified multi-sport benchmark coverage from `2,113` to **`5,039`** verified-timestamp game-horizon rows while excluding `63` stale last-known ticks. |
| 5 | Closing-input & later-trained weight contamination needed explicit automated contract enforcement | Codex live `U02` (2026 training cutoffs) + all `market_residual` / `informed` models | Enforced `LATER_TRAINED_WEIGHTS_REJECTED` (Codex live `U02` strictly excluded from 2025 OOS) & `CLOSING_INPUT_CONTAMINATION_REJECTED` (audited across all 3 agents: **`0`** closing-input violations). Undated open-odds inputs at `T-24h/T-6h` tagged `UNVERIFIED_FEATURE_TIMING`. | Zero closing-input contamination; strict separation between `VERIFIED_DECISION_TIME` and `UNVERIFIED_*` tables. |

---

## 2. Complete Timing Classification Breakdown (All Audited Forecast × Price Pairs)

**Total `(model × game × horizon)` Pairs Audited:** `342,487`

| Timing Classification | Pairs Count | Share % | Validated for Profitability? | Policy Handling |
|---|---:|---:|---|---|
| `VERIFIED_PREGAME_CLOSE_SIM` | 132,060 | 38.56% | YES (Close Benchmark) | Closing snapshot at tipoff/kickoff; all features/weights strictly pre-date start |
| `UNVERIFIED_OPEN_TIMING` | 130,366 | 38.06% | NO (Descriptive Only) | Undated sportsbook opening quote (`quote_ts=None`); excluded from validated profitability |
| `VERIFIED_DECISION_TIME` | 71,514 | 20.88% | YES (Fixed Horizon) | Exact quote_ts <= decision_ts < start, fresh within staleness cap, all features strictly <= decision_ts |
| `UNVERIFIED_FEATURE_TIMING` | 7,572 | 2.21% | NO (Descriptive Only) | Feature lacks verified pre-decision timestamp (e.g., 2025 NFL injuries `date_modified=NULL` or undated open-odds prior at T-24h) |
| `STALE_QUOTE_EXCLUDED` | 925 | 0.27% | NO (Hard Excluded) | Last-known tick exceeded horizon staleness limit; excluded from all play grading |
| `LATER_TRAINED_WEIGHTS_REJECTED` | 50 | 0.01% | NO (Hard Excluded) | Weights trained >= decision_ts (e.g., Codex U02 2026 weights excluded prior to grading) |

### 2.1 Hard-Excluded Forecast × Price Pairs by Sport, Regime & Reason

| Sport | Price Regime | Exclusion Reason | Pairs Excluded |
|---|---|---|---:|
| NCAAB | `CONSENSUS_DLAB_T15M` | `STALE_QUOTE_EXCLUDED` | 441 |
| NCAAB | `CONSENSUS_DLAB_T5M` | `STALE_QUOTE_EXCLUDED` | 366 |
| NCAAB | `CONSENSUS_DLAB_T60M` | `STALE_QUOTE_EXCLUDED` | 102 |
| NHL | `SPORTSBOOK_CLOSE_SIM` | `LATER_TRAINED_WEIGHTS_REJECTED` | 19 |
| NHL | `SPORTSBOOK_OPEN_SIM` | `LATER_TRAINED_WEIGHTS_REJECTED` | 19 |
| NCAAF | `CONSENSUS_DLAB_PREGAME` | `STALE_QUOTE_EXCLUDED` | 16 |
| NCAAF | `SPORTSBOOK_CLOSE_SIM` | `LATER_TRAINED_WEIGHTS_REJECTED` | 6 |
| NCAAF | `SPORTSBOOK_OPEN_SIM` | `LATER_TRAINED_WEIGHTS_REJECTED` | 6 |

---

## 3. Before (`DEC-025`) vs After (`REPLAY-2025-02`) Attribution Table

Separates what changed purely due to **timing repairs** vs what changed due to **Antigravity V4.2 model rebuild** (detailed in `REPLAY_2025_TIMING_REPAIRED_COMPARISON.md`).

| Benchmark / Claim in `DEC-025` | `DEC-025` Status | `REPLAY-2025-02` Status After Timing Repair | Reason for Change |
|---|---|---|---|
| NBA Open `3%` EV (`AG V4.1 +$4,283 / +1.77%`, `MktRes +$4,723 / +2.41%`) | Reported alongside verified benchmarks | **`UNVERIFIED_OPEN_TIMING` (Descriptive Only)** | `past_close_odds_nba.jsonl` lacks open quote timestamps; cannot prove features existed before open quote time |
| NHL Open `3%` EV (`Claude v3.0 +$9,109 / +4.09%`, `AG V4.1 +$7,360 / +2.83%`) | Reported alongside verified benchmarks | **`UNVERIFIED_OPEN_TIMING` (Descriptive Only)** | `past_close_odds_nhl.jsonl` lacks open quote timestamps |
| NFL `T-24h` `ag_v4_1_enhanced_v4.1` (`N=75`, `+$1,113 / +7.42%`) | Reported as verified `T-24h` | **`UNVERIFIED_FEATURE_TIMING` (Descriptive Only)** | `nflverse_injuries` 2025 has `0/6,068` non-null `date_modified`; weekly injury publication before `T-24h` is unverified |
| NFL `T-24h..T-5m` Fundamental (`ag_v4_1/v4_2_fundamental`, `Claude`, `Codex`) | `N=75` games (`4–5h` ET/UTC shift) | **`VERIFIED_DECISION_TIME` (`N=173` games, exact ET→UTC)** | `dlab_v2_20261224T001533Z_899705` + `_et_date_time_to_utc` repair + strictly prior-week features |
| NCAAB `T-24h..T-5m` & `PREGAME` Consensus (`dlab_v2`) | `0` games matched (`DEC-025`) | **`VERIFIED_DECISION_TIME` (`75–117` fixed-horizon fresh, `1,776` pregame; `62` stale excluded)** | Strict 1-to-1 college school+mascot matcher + horizon staleness filter |
| All 5 Sports `SPORTSBOOK_CLOSE_SIM` (Fundamental models) | `N=9,563` game-price rows | **`VERIFIED_PREGAME_CLOSE_SIM` (`N=9,563`, unchanged)** | All prior-day features strictly `< game_date 07:00Z` < tipoff/kickoff |
