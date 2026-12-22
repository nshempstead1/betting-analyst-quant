# Shared Evaluation Contract (Mandatory for All Independent Model Submissions)

**Contract Version:** `2.0` (`2026-12-22`)  
**Enforcing Verifier:** `scripts/verify_audit_package.py` (independent 14-category first-principles math) + `src/betting_analyst/audit_verify.py`

---

## 1. Two Strictly Separated Verification Tiers
Every experiment submission MUST declare `"verification_tier"` in its manifest:
1. **`HISTORICALLY_RECONSTRUCTED`**:
   - Evaluated on historical datasets through `2026-12-21` (`nfl_games.csv`, `nba_games.csv`, `nhl_games.csv`, `ncaab_games.csv`, `ncaaf_games.csv`, plus multi-book opening/closing odds).
   - **Never** claim this tier is an untouched holdout or fully timestamp-verified pregame.
   - Must still pass strict whole-date chronological walk-forward (`train_cutoff_date <= game_date`) and automated future-mutation prefix-invariance tests (`atol=1e-12`).
2. **`TIMESTAMP_VERIFIED_PROSPECTIVE`**:
   - Evaluated on prospective games starting `>= 2026-12-22T18:50Z` against the protected holdout (`/opt/quant-lab-v2/prospective_holdout/`).
   - **EVERY row MUST include valid UTC timestamps:**
     - `scheduled_start_utc` (missing or invalid -> **AUTOMATIC REJECTION**)
     - `prediction_utc` (must satisfy `prediction_utc < scheduled_start_utc` -> otherwise **AUTOMATIC REJECTION**)
     - `feature_availability_utc` (must satisfy `feature_availability_utc <= prediction_utc` -> otherwise **AUTOMATIC REJECTION**)
     - `data_cutoff_utc` and `quote_utc`

## 2. Common Prediction CSV Schema
Every submitted prediction file (`predictions/{sport}_{model_key}.csv`) MUST include:
```text
game_id, game_date, season, home_team, away_team, neutral_site,
home_score, away_score, actual_margin, actual_total, home_win,
provider, model_version, train_cutoff_date,
p_home, pred_margin, pred_total, pred_margin_sd, pred_total_sd,
p_home_cover, p_over,
open_p_home, open_spread_home, open_total,
close_p_home, close_spread_home, close_total
```
*(Plus `scheduled_start_utc`, `prediction_utc`, `feature_availability_utc`, `data_cutoff_utc`, `quote_utc` for `TIMESTAMP_VERIFIED_PROSPECTIVE`.)*

## 3. Mandatory Benchmark & Statistical Rules
1. **Identical Matched Game IDs:** Every head-to-head comparison (model vs Vegas, model vs model, stacked ensemble vs individual provider) MUST use the exact same game IDs. Stacked ensembles MUST compare against every individual provider on the **exact same post-warmup OOF game IDs**.
2. **Pushes Included in Forecasting MAE/RMSE:** Vegas Spread MAE and Total MAE MUST include pushes (`0.0` market error). Pushes are excluded ONLY for ATS/O-U betting settlement.
3. **Uncertainty Quantification:** All Log-Loss deltas, MAE deltas, and ROI figures MUST include calendar-date block-bootstrap 95% confidence intervals (clustering correlated same-day games).
4. **No Silent Duplicate Submissions:** Every new Claude Code or Codex submission will be tested against `prod_antigravity` and Antigravity's research baselines via `compute_independence_matrix()` (raw prob, log-odds, residual, and market-relative correlation).

## 4. Mandatory Execution Terminology Rules
- **NEVER** describe modeled sportsbook price simulations (`HISTORICAL_SPORTSBOOK_PRICE_SIMULATION`) or modeled maker fill rules (`MODELED_SCENARIO_MAKER_100PCT_FILL`, `MODELED_SCENARIO_MAKER_ADVERSE_SELECTION_100_35_0`) as verified historical execution.
- Always distinguish:
  1. `HISTORICAL_SPORTSBOOK_PRICE_SIMULATION` (modeled mid ± half-spread + fee, modeled fill rates)
  2. `HISTORICAL_EXCHANGE_ORDERBOOK_REPLAY` (actual historical bid/ask/through-bid tape)
  3. `VERIFIED_LIVE_EXCHANGE_FILLS` (personal live exchange fill receipts — currently `UNAVAILABLE`)

## 5. Automatic Rejection Gates
Any experiment fails automatically if it triggers ANY of:
- `FUTURE_INFORMATION_LEAKAGE` (`train_cutoff_date > game_date` or failed prefix-invariance test)
- `POST_START_CONTAMINATION` (`prediction_utc >= scheduled_start_utc`)
- `MISSING_OR_INVALID_SCHEDULED_START` (in prospective tier)
- `FEATURE_AVAILABILITY_AFTER_PREDICTION` (`feature_availability_utc > prediction_utc`)
- `DUPLICATE_EVALUATION_ROWS`
- `MISMATCHED_BENCHMARK_SAMPLES`
- `INVALID_PROBABILITY_VALUES` (NaN, Inf, <0, >1)
- `MISSING_PROVIDER_IDENTITY` or `UNTRACEABLE_MODEL_VERSION`
- `MISLABELED_VERIFIED_EXECUTION` or missing `execution_tier`
