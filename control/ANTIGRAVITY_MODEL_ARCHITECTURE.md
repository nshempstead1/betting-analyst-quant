# Antigravity V4 — Independent Model Architecture Specification

**Owner:** Antigravity Research (`antigravity-research`, UID `993`, OS-isolated workspace `/opt/quant-lab-v2/workspaces/antigravity/independent-v4/`)  
**Version:** `v4.0`  
**Status:** Built from scratch on the certified `78.0M`-row raw sports data warehouse (`raw_v2_20261222T213826Z_228356`) — **ZERO shared code, ZERO shared weights, ZERO legacy `*_games.csv` features** from `prod_antigravity`, Claude Code V3, or Codex V3.1/V4.

---

## 1. Architectural Differentiation Across the Three Independent Providers

| Dimension | **Antigravity V4 (This Architecture)** | Claude Code V3 (Peer — Isolated) | Codex V3.1/V4 (Peer — Isolated) |
|---|---|---|---|
| **Core Paradigm** | **Nonlinear Distributional ML & Situational Interaction Stack** (`LightGBM` + `XGBoost` + `Spline-GAM` + **Heteroskedastic Quantile Regression**) | Bayesian hierarchical models, partial pooling & player/roster impact | Dynamic state-space / sequential Kalman filtering & time-varying covariance |
| **Spread & Total Distribution** | **Conditional Heteroskedastic Quantile Regression:** predicts median $\hat{\mu}(x)$ via Huber loss AND conditional scale $\hat{\sigma}(x) = (\hat{q}_{0.90}(x) - \hat{q}_{0.10}(x)) / 2.563$ via LightGBM quantile loss — variance adapts to pace, wind, blowout risk, and early-season uncertainty! | Hierarchical score / Poisson-normal posterior predictive | State-space linear-Gaussian predictive variance |
| **NHL Shot Quality** | **Own Chronologically-Trained LightGBM Observable Shot-Quality Model (`ag_v4_shot_xg`)** trained strictly on prior seasons' observable geometry (`shotDistance`, `shotAngleAdjusted`, `shotRebound`, `shotRush`, `manpower_diff`, `shotType`, `speedFromLastEvent`) — **ZERO MoneyPuck `xGoal`!** | Own Bayesian shot/player model on raw PBP & shifts | Own state-space team/event model |
| **Calibration & Stacking** | Strictly training-only internal chronological validation split (first 80% / last 20% whole dates inside training window) selecting nested hyperparameters and fitting an L2-regularized logit meta-stacker across `[LGBM, XGB, SplineGAM, Distributional]` | Bayesian posterior calibration | Dynamic likelihood calibration |
| **Market-Residual Family (D)** | **Boosted Log-Odds Offset Residual Learning:** `lgb.Dataset(..., init_score=logit(open_p_home))` with strong L1/L2 shrinkage (`num_leaves=7`, `lambda_l2=20`) learning strictly nonlinear situational corrections beyond opening market prices | Separate market comparison | State-space residual updating |

---

## 2. Five Strictly Separated Model Families Per Sport

| Family | Model ID | Permitted Inputs | Forbidden Inputs | Purpose |
|---|---|---|---|---|
| **E (Baseline)** | `ag_v4_baseline_glm` | Raw-warehouse rolling margin, causal opp-adjusted net, neutral/rest | All nonlinear interactions, vendor metrics, market odds | Transparent linear benchmark |
| **A (Fundamental)** | `ag_v4_fundamental` | Pure `RAW_EVENT`, `RAW_BOX_STATS`, `ROSTER_AVAILABILITY`, `SCHEDULE_VENUE` via `DatasetAccessTracker` | All `VENDOR_DERIVED` (`epa`, `wp`, `xGoal`, CFBD Elo), KenPom, Discovery Lab projections, ALL market odds | Pure proprietary sports forecasting edge |
| **B (Enhanced)** | `ag_v4_enhanced` | Family A + authorized PIT-verified non-market external data (**NCAAB:** Official KenPom PIT `archive_date <= game_date - 1`, 13 retro fields stripped; **NFL:** weekly pregame `nflverse_injuries`) | Closing/opening market odds, unverified-PIT historical Discovery Lab projections | Quantify exact incremental value of authorized non-market external feeds |
| **C (Market-Informed)** | `ag_v4_market_informed` | Family A + pregame opening market features (`open_p_home`, `open_spread_home`, `open_total`) | Closing odds as features | Nonlinear fusion of fundamental state & opening price |
| **D (Market-Residual)** | `ag_v4_market_residual` | `init_score = logit(open_p_home)` + Family A situational features | Closing odds as features | Direct test of whether nonlinear features extract incremental log-odds beyond opening market |

---

## 3. Sport-Specific Raw-Event & Interaction Engineering (`feature_builders.py`)

- **NFL (`2016–2026`, `nflverse_pbp` + `pbp_participation` + `schedules` + `injuries`):** 11-personnel vs box-defender matchup (`pers_11 × avg_box_defenders`), pass-protection vs pass-rush pressure interaction (`pressure_allowed × def_pressure`), explosive pass/rush matchup interactions, 3rd-down & red-zone TD conversion, 4th-down coaching aggressiveness, starting field position, turnover regression, wind × pass-rate interaction, dome/temp, causal QB-change detection, rest & divisional indicators. *(Family B adds weekly pregame injury Out/Doubtful & QB injury flags.)*
- **NBA (`2016–2027`, `sdv_espn_team_box` + `sdv_espn_player_box` + `schedules`):** Shot-profile matchup interactions (`3PA_rate × opp_3PT_allowed`, `paint_share × opp_paint_allowed`), fastbreak & assist ratios, pace sum & pace mismatch (`|pace_H - pace_A|`), top-5 rotation concentration, bench scoring share, **strictly causal prior-game top-8 Jaccard lineup continuity** (measures injury/rotation churn without post-game leakage!), rest, B2B, 3-in-4, 4-in-6, road-trip streak.
- **NHL (`2015–2026`, `moneypuck_shots` [ZERO `xGoal`!] + `nhl_api_shifts`):** Own chronological LightGBM shot-quality model (`ag_v4_shot_xg`), 5v5 & all-strength own-xG share, rush & rebound generation differentials, PP × opponent PK special-teams interaction, **observable goalie GSAx above our own xG** (`own_xGA - GA`), shooting luck regression, B2B/3-in-4/road-trip fatigue.
- **NCAAB (`2019–2027`, `sdv_espn_team_box` + `sdv_espn_player_box` + `schedules` + `cbbd_recruiting_players`):** 3PT style matchup interactions, Four Factors (`eFG%`, `OREB%`, `TOV%`, `FTr`), foul-rate environment, pace sum & pace mismatch, 4-year prior recruiting composite, top-5 minute concentration, neutral site, conference game, rest, early-season `min_gp` interaction, causal online opponent-adjusted rating. *(Family B adds strictly prior-day Official KenPom PIT.)*
- **NCAAF (`2016–2026`, `cfbd_games` [supplier Elo stripped!] + `cfbd_drives` + `cfbd_recruiting_teams` + `cfbd_returning_production` + `cfbd_transfer_portal` + `cfbd_coaches`):** Drive-level yards/drive, scoring-drive rate, explosive-drive matchup interactions, plays/drive tempo, turnover-drive rate, 4-year decayed recruiting talent composite, returning production PPA%, net transfer-portal inflow, FBS vs FCS & Power-4 tier mismatch, neutral site & conference game.

---

## 4. Strict Point-in-Time & OS-Isolation Guarantees
1. **Whole-Date Expanding Walk-Forward:** Every training fold satisfies `max(train_date) < min(test_date)` (enforced by runtime `assert`), with nested internal 80/20 whole-date temporal validation for hyperparameter tuning and stacking.
2. **Causal Feature Immutability Tested:** Automated unit test [`test_antigravity_v4.py`](file:///tmp/wt_project_control/tests/test_antigravity_v4.py) perturbs future game outcomes by `±99` points and verifies earlier causal features remain bit-for-bit identical (`rtol=0, atol=0`).
3. **OS-Level Execution Isolation:** `run_all_sports.py` refuses to execute as `root` (`os.geteuid() == 0` raises `PermissionError`) and runs strictly as unprivileged `antigravity-research` (`UID 993`), which is OS-DENIED from reading `prospective_holdout/`, Claude's workspace, Codex's workspace, audit evaluation directories, `sportsdataio_trial/`, and all `/etc/polymarket-quant-*.env` secrets.
