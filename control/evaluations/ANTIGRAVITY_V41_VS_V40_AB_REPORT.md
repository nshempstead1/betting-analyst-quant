# Antigravity V4.1 vs V4.0 — 5-Sport Strictly Chronological OOS A/B Evaluation Report (`DEC-023`)

**Evaluated & Verified (UTC):** `2026-12-23T21:18:47Z`  
**OS Isolation:** Trained & executed strictly as unprivileged `antigravity-research` (`UID 993`; refuses `root`; verified `SECRET_DENIED_OK` and `HOLDOUT_DENIED_OK`).  
**Warehouse Release:** `raw_v2_20261223T123039Z_814111` (78M+ raw sports warehouse, auto-refreshed `12:30 UTC`) + Official KenPom PIT CSV archive (`archive_date < game_date`, 13 retrospective columns stripped & asserted absent).  
**Safety & Governance:** Zero automated orders (`POLYMARKET_LIVE_TRADING=0`), zero legacy records altered, zero V4.0 models replaced (strictly additive promotion).

---

## 1. Root-Cause Diagnosis & Architectural Upgrades (`V4.0` → `V4.1`)

Audit of V4.0 OOS performance identified three major structural bottlenecks that V4.1 directly resolves:

1. **Broken V4.0 Margin/Total Regression (`Huber(alpha=1.0)`):** V4.0's LightGBM `objective="huber"` defaulted to `alpha=1.0`, severely under-fitting score margins (`Margin MAE` was `0.6–3.9 pts` worse than linear baselines). **`NonlinearDistributionalStackV41`** replaces this with an inner-chronological simplex-weighted stack of standardized `RidgeCV + L2 LGBMRegressor + L2 XGBRegressor`, calibrated heteroskedastic residual scale (`0.65 * val_rmse + 0.35 * quantile_sigma`), and a **5-pillar win stack** (`LGBM`, `XGB`, `SplineGAM`, `L2 Logistic`, `Distributional Margin CDF`) combined via convex **`NonNegativeLogitStacker`** (`w >= 0`, preventing collinear negative weights and overconfident logit scaling).
2. **Causal Multi-Horizon Sparse Ridge Efficiency (`causal_ridge.py`):** Added strictly causal (`game_date < block_start_date`, future-immutability verified to `1e-12`) sparse Ridge offense/defense/pace/short-window/momentum ratings with exponential recency decay, season-boundary carry, and smooth Huber blowout damping (`cap * tanh(m / cap)`) across all 5 sports (plus opponent-adjusted own-LGBM shot-quality xG and shots for NHL).
3. **New Raw-Warehouse Player/Injury & Fixed Official KenPom PIT Inputs (`feature_builders_v41.py`):**
   - **NBA & NCAAB (`sdv_espn_player_box`, 12 seasons):** Strictly pregame (`shift(1)`) top-3 minutes Hollinger GameScore/min EWMA, 5-game core roster continuity (Jaccard), returning prior-season minutes share (`athlete_id`), and bench minutes share.
   - **NCAAB Enhanced (`kenpom_pit_*.csv`):** Fixed V4.0's broken `*.json` glob that yielded `0` historical KenPom training rows; V4.1 loads strictly prior-day Official KenPom PIT CSV snapshots (`6,337` matched historical games + `kenpom_pit_2026-12-20.csv` live) with early-season games-played decay (`em / (1 + min_gp/8)`) and `kp_vs_ridge_gap`.
   - **NFL Enhanced (`nflverse_injuries`):** Position-weighted pregame injury impact (`QB=5.0`, `OL/WR/CB/EDGE=1.4–1.6`, `RB/TE/LB/S=1.0` × `Out/Doubtful/Questionable`) producing `nfl_pos_inj_diff` and `nfl_qb_inj_diff`.

---

## 2. Matched Head-to-Head OOS A/B Results (`V4.1` vs `V4.0` on Identical Games)

| Sport | V4.1 Candidate | Matched `N` | V4.0 LL | **V4.1 LL** | **ΔLL (V4.1 − V4.0)** | 95% Block-Bootstrap CI (`p`) | Δ Brier | **Δ Margin MAE** | **Δ Total MAE** | Cal Slope / ECE | vs Open LL | vs Close LL | Decision |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---|
| **NCAAB** | `ag_v4_1_fundamental` | `18,825` | `0.50442` | **`0.50307`** | **`-0.00135`** | `[-0.00246, -0.00025]` (`p=0.012`) | `+0.00002` | **`-2.936 pts`** (`9.841`) | **`-1.537 pts`** (`13.572`) | `0.998` / `0.0107` | `+0.02159` | `+0.02520` | **PROMOTED LIVE** |
| **NCAAB** | `ag_v4_1_enhanced` *(KP PIT)* | `18,825` | `0.50471` | **`0.50324`** | **`-0.00147`** | `[-0.00263, -0.00037]` (`p=0.008`) | **`-0.00009`** | **`-2.933 pts`** (`9.844`) | **`-1.547 pts`** (`13.562`) | `1.001` / `0.0103` | `+0.02170` | `+0.02530` | **PROMOTED LIVE** |
| **NHL** | `ag_v4_1_fundamental` *(own xG)* | `6,992` | `0.67047` | **`0.66986`** | **`-0.00061`** | `[-0.00174, +0.00055]` (`p=0.280`) | **`-0.00027`** | **`-0.017 gls`** (`2.115`) | **`-0.004 gls`** (`1.853`) | `0.930` / `0.0171` | *N/A* | *N/A* | **PROMOTED LIVE** |
| **NBA** | `ag_v4_1_fundamental` | `6,615` | `0.62038` | **`0.61696`** | **`-0.00342`** | `[-0.00513, -0.00161]` (`p=0.000`) | **`-0.00148`** | **`-1.025 pts`** (`10.935`) | **`-2.134 pts`** (`14.990`) | `1.021` / `0.0124` | `+0.01092` | `+0.02233` | **PROMOTED LIVE** |
| **NBA** | `ag_v4_1_market_residual` | `2,917` | `0.58850` | **`0.58765`** | **`-0.00085`** | `[-0.00308, +0.00113]` (`p=0.344`) | **`-0.00043`** | **`-1.300 pts`** (`11.091`) | **`-0.873 pts`** (`14.878`) | `1.027` / `0.0081` | **`-0.00058`** | `+0.01109` | **PROMOTED LIVE** |
| **NFL** | `ag_v4_1_fundamental` | `1,642` | `0.63718` | **`0.63502`** | **`-0.00216`** | `[-0.00521, +0.00145]` (`p=0.188`) | **`-0.00099`** | **`-0.645 pts`** (`10.063`) | **`-0.299 pts`** (`10.563`) | `0.941` / `0.0298` | *N/A* | `+0.02436` | **PROMOTED LIVE** |
| **NFL** | `ag_v4_1_enhanced` *(pos inj)* | `1,642` | `0.63566` | **`0.63448`** | **`-0.00118`** | `[-0.00436, +0.00256]` (`p=0.508`) | **`-0.00051`** | **`-0.660 pts`** (`10.036`) | **`-0.263 pts`** (`10.594`) | `0.930` / `0.0293` | *N/A* | `+0.02382` | **PROMOTED LIVE** |
| **NCAAF** | `ag_v4_1_fundamental` | `4,572` | `0.50324` | **`0.49847`** | **`-0.00477`** | `[-0.00701, -0.00259]` (`p=0.000`) | **`-0.00139`** | **`-3.883 pts`** (`12.772`) | **`-0.818 pts`** (`12.749`) | `1.067` / `0.0149` | `+0.01950` | `+0.02457` | **PROMOTED LIVE** |
| *NCAAB* | *`ag_v4_1_market_residual`* | `8,270` | `0.53659` | `0.53855` | `+0.00196` | `[+0.00077, +0.00315]` (`p=0.000`) | `+0.00069` | `-1.245 pts` (`9.178`) | `-1.256 pts` (`13.579`) | `1.109` / `0.0156` | `+0.00119` | `+0.00537` | **WITHHELD (Archived)** |
| *NCAAF* | *`ag_v4_1_market_residual`* | `2,524` | `0.51393` | `0.51516` | `+0.00123` | `[-0.00067, +0.00320]` (`p=0.224`) | `+0.00036` | `-2.659 pts` (`12.544`) | `-0.488 pts` (`12.631`) | `1.069` / `0.0247` | `+0.00167` | `+0.00562` | **WITHHELD (Archived)** |

### Honest Assessment of Remaining Market Gap
- **5-for-5 sweep vs V4.0:** Every single one of the 5 sports (`NCAAB`, `NHL`, `NBA`, `NFL`, `NCAAF`) improved on Log-Loss, Margin MAE (`-0.65` to `-3.88 pts` across football/basketball!), and Total MAE (`-0.26` to `-2.13 pts`), with statistically significant OOS Log-Loss gains on `NBA` (`p=0.000`), `NCAAF` (`p=0.000`), and `NCAAB` (`p=0.008–0.012`).
- **Beats Open Market on NBA:** `ag_v4_1_market_residual` (`0.58765`) beats historical opening market (`0.58823`, `N=2,917`, `ECE=0.0081`), while V4.0's retained `ag_v4_market_residual` on NCAAB (`0.53659`) continues to beat NCAAB opening market (`0.53736`, `N=8,270`).
- **Pure fundamentals still trail closing lines:** Pure raw-observation models still trail historical closing sportsbook lines by `+0.022–0.025` Log-Loss on `NBA`, `NFL`, `NCAAF`, and `NCAAB`, confirming why prospective blind grading + live pregame injury/lineup/goalie confirmation feeds remain essential for the next V4.2 iteration.

---

## 3. Live Deployment & Verification Receipt (`2026-12-23T21:18:47Z`)

- **10/10 V4.1 Training Receipts:** Validated cleanly via `utilization_receipts.validate_receipt()` (zero forbidden data classes in `FUNDAMENTAL`).
- **Non-Winners Archived:** `ncaab_ag_v4_1_market_residual.pkl` and `ncaaf_ag_v4_1_market_residual.pkl` moved to `artifacts/archive_not_promoted/` so live inference retains V4.0's stronger market-residual artifacts on those two sports.
- **Live Pregame Inference (`antigravity-research`):** Emitted `394` total V4.0 + V4.1 rows across all 5 sports (`0` fallbacks, `raw_v2_20261223T123039Z_814111`, KenPom PIT `2026-12-20`).
- **Protected Blind Holdout (`root`):** Sealed **`180` strictly pregame V4.1 forecasts (`0` quarantined)** across all 8 promoted V4.1 models (`NBA: 64`, `NCAAB: 12`, `NCAAF: 29`, `NFL: 64`, `NHL: 11`).
- **DEC-011 Official Graded Plays (`Model Plays & Records`):** Issued **`95` strictly pregame V4.1 official plays (`0` flags, `0` stale quotes, `0` timing exceptions)** across all 8 promoted models (`NBA: 28`, `NCAAB: 21`, `NCAAF: 24`, `NFL: 20`, `NHL: 2`), expanding the live DEC-011 ledger to `1,891` plays (`654` settled, `1,180` upcoming, `0` legacy plays altered). `GET /api/paper-tracking` HTTP `200`, `polymarket-quant-dashboard` & `polymarket-quant-daemon` `active`.
