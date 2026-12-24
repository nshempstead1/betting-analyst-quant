# Pre-Registered Validation Gate — Antigravity V4.2 (`REPLAY-2025-02`)

**Declared (UTC):** `2026-12-24T01:08:00Z` (BEFORE executing any V4.2 training or 2025 evaluation)  
**Owner:** Antigravity (`antigravity-research`, OS UID `993`, isolated from protected holdout & peer submissions)  
**Parent Directive:** [`control/REPLAY_2025_TIMING_REBUILD.md`](../REPLAY_2025_TIMING_REBUILD.md) (`REPLAY-2025-02`)

---

## 1. Diagnosed Antigravity V4.1 Failure Modes (Targeted by V4.2 Hypotheses)

| Sport / Market | V4.1 Failure Diagnosed (`DEC-025`) | Root Cause Hypothesis | Planned V4.2 Principled Revision |
|---|---|---|---|
| **NCAAB ML** (`-$55,323` / `-15.76%` Open) | `odds (10,200]`: predicted `12.2%` vs actual `2.2%` (`-$26,100`, `-64.6%`); `odds (3,10]`: predicted `28%` vs actual `15%` (`-$19,220`) | Heavy Ridge L2 (`alpha=14`, `cap=22`) compresses 25–35pt D1 talent mismatches; single-slope logit stacker + Gaussian CDF over-prices extreme tails | Add **H1** low-damping separation Ridge (`alpha=3.5, cap=38`) + causal conference-strength Ridge + Four Factors/PBP shot-profile + **H2** 3-fold inner-CV Beta Calibration + Student-t heavy-tail margin CDF + heteroscedastic sigma (`|mu|`-dependent) |
| **NCAAF ML** (`-$6,842` / `-12.88%` Open) | `odds (5,200]`: predicted `17.8%` vs actual `7.0%` (`-$6,300`, `-44.4%`) | Missing FBS-vs-FCS class indicator & conference-tier Ridge; compressed blowouts (`cap=24`) | Add FBS-vs-FCS indicator, causal conference-strength Ridge, `cfbd_rosters` returning-roster continuity, PBP yards-per-play/explosive-play rates, plus Beta Calibration + Student-t tails |
| **NCAAB & NCAAF Market-Residual** (failed V4.0 in `DEC-023`) | Degraded LL (`+0.00196` NCAAB, `+0.00123` NCAAF) | `MarketResidualV41` received in-sample `fund_p` on training fold, overfitting `w_fund` | **H3:** Strict out-of-fold inner-CV `fund_p` + L2 shrinkage penalty toward `0` inside `MarketResidualV42` |
| **NFL Totals** (`-$1,607` / `-8.11%` Close) & **2025 Injury Timing** | Totals lost `-8.11%` at Close; `nflverse_injuries` 2025 has `0/6,068` non-null `date_modified` (unverified at `T-24h`) | Missing dome/roof/temp/wind/pace features for totals; injury timestamps missing in 2025 | Add pregame venue/weather (`is_dome`, `temp`, `wind`, `wind_x_pass`) + raw PBP pace/red-zone/3rd-down + `nflverse_snap_counts` stability to `ag_v4_2_fundamental` (100% verified pregame timing at `T-24h`..`Close`); keep injuries isolated in `ag_v4_2_enhanced` with explicit timestamp check |
| **NBA Spread/Total** (`-1.10% / -0.59%`) & **NHL Underdogs** | NBA `odds > 10` (`0-13`, `-$1,300`), NHL `odds (3,5]` (`-16.7%`) | Missing pace-normalized Four Factors + B2B/3-in-4 total fatigue (NBA); missing observable shot-danger/rebound/rush rates & goalie workload (NHL); flat EV threshold ignores pillar disagreement | Add Four Factors + schedule fatigue + top-8 rotation continuity (NBA), observable MoneyPuck rebound/rush/high-danger + shift fatigue (NHL), and test **H4** pre-registered epistemic-uncertainty shrinkage (`p_cons = p - z * pillar_std`, `z` selected on `<=2024` dev window ONLY) |

---

## 2. Pre-Registered Pass / Fail Rules (Strictly Frozen Before Evaluation)

- **Hyperparameter / Calibration / Threshold Selection Window:** Strictly pre-2025 (`<= 2024` inner chronological folds). CY 2025 (`2025-01-01..2025-12-31`) is evaluated strictly with frozen pre-2025 architecture/selection rules and explicitly classified as **`HISTORICAL_DEVELOPMENT_EVIDENCE`** (never claimed as untouched holdout).
- **Verdict Criteria (per sport × family, matched identical CY 2025 games vs frozen V4.1):**
  1. **`VALIDATED_IMPROVEMENT` (PASS):**
     - `ΔLL (V4.2 - V4.1) < 0.0` AND `ΔBrier <= 0.0`, AND
     - `ECE <= 0.025` with `abs(cal_slope - 1.0) <= 0.12` (or `>= 40%` reduction in extreme-longshot ML `dec > 5` overconfidence bias), AND
     - Non-degraded timing-verified ROI (`SPORTSBOOK_CLOSE_SIM` and/or `CONSENSUS_DLAB_PREGAME`/`T-24h`) AND lower or equal max dollar drawdown vs V4.1, AND
     - Zero timing-contract violations.
  2. **`INCONCLUSIVE`:** Improves predictive accuracy/calibration OR betting ROI/drawdown, but splits metrics or 95% game-clustered ROI CI spans zero / remains negative against closing lines.
  3. **`FAILED`:** Worse Log-Loss than V4.1 (`ΔLL > 0`) OR `ECE > 0.035` OR any timing/leakage violation. Failed iterations are preserved in `control/experiments/EXPERIMENT_REGISTRY.jsonl` and withheld from live promotion.
- **Live Promotion Rule:** Only `VALIDATED_IMPROVEMENT` (or `INCONCLUSIVE` strictly beating V4.1 on both OOS Log-Loss and Brier with zero timing flaws, clearly labeled) may be registered additively for prospective blind evaluation alongside (never replacing) V4.1, V4.0, and legacy models.
