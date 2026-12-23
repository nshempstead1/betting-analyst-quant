# Quant V2 Multi-Agent Research Platform — Project Progress Report

**P0 · [REPLAY-2025-01](REPLAY_2025_ASSIGNMENT.md)** — **ACKNOWLEDGED & COMPLETED (`DEC-024` + `DEC-025`)**: Full CY 2025 3-agent × 5-sport consolidated apples-to-apples report (`1%–10%` thresholds, `ML/SPREAD/TOTAL`, flat `$100` stakes, ablations, monthly P&L) and `78,059,625`-row warehouse accounting published in [`control/evaluations/CONSOLIDATED_2025_APPLES_TO_APPLES_REPORT.md`](evaluations/CONSOLIDATED_2025_APPLES_TO_APPLES_REPORT.md) and [`control/WAREHOUSE_78M_ROW_ACCOUNTING.md`](WAREHOUSE_78M_ROW_ACCOUNTING.md).

**Updated (UTC):** `2026-12-23T21:52:00Z`  
**Authoritative Control Branch:** `research/project-control`  
**Live Operations:** `deploy/prod` + DEC-011 multi-agent raw-warehouse challenger ingestion (Uninterrupted, `POLYMARKET_LIVE_TRADING=0`, **`1,891+`** official DEC-011 plays, automatic grading active every 5 minutes; kept strictly separate from `DEC-024`/`DEC-025` historical 2025 development evidence).

---

## 1. Completed Milestones (DEC-017 through DEC-025)
1. **Consolidated CY 2025 Apples-to-Apples Evaluation & `78,059,625`-Row Warehouse Accounting (`DEC-025`):**
   - Graded **`487,423`** plays at `>=1%` EV using flat `$100` stakes (`0700 root:root` private ledger on `seeker-02`), generating strict 3-agent matched-game tables, separate `ML / SPREAD / TOTAL` breakdowns with `+1%`/`+2%` slippage sensitivity, complete `1%, 2%, 3%, 5%, 10%` edge-threshold curves, monthly P&L, and controlled feature ablations ([`CONSOLIDATED_2025_APPLES_TO_APPLES_REPORT.md`](evaluations/CONSOLIDATED_2025_APPLES_TO_APPLES_REPORT.md), [`consolidated_2025_edge_thresholds_usd100.csv`](evaluations/replay_2025/consolidated_2025_edge_thresholds_usd100.csv)).
   - Completed exact table-by-table accounting of all **`78,059,625`** raw warehouse rows (`raw_v2_20261223T123039Z_814111`): `26,171,244` (`33.5%`) `VENDOR_DERIVED` excluded by governance, `51,888,381` (`66.5%`) eligible clean rows — `18,023,530` (`34.7%` of eligible) actively consumed into features (`AG V4.1: 5.50M`, `Claude v3.1: 7.16M`, `Codex U01/U02: 11.79M`) and `33,864,851` eligible rows remaining unconsumed (led by `22.48M` NCAAB `sdv_espn_pbp`) ([`WAREHOUSE_78M_ROW_ACCOUNTING.md`](WAREHOUSE_78M_ROW_ACCOUNTING.md)).
2. **Full Calendar Year 2025 3-Agent × 5-Sport Historical Replay & Controlled Ablations (`DEC-024`):**
   - Reconciled **`10,343`** official CY 2025 games across `NFL (285)`, `NBA (1,336)`, `NHL (1,429)`, `NCAAB (6,359)`, and `NCAAF (934 FBS; 2,896 non-FBS excluded)` with strictly non-substituting multi-regime pricing (`SPORTSBOOK_OPEN_SIM`, `SPORTSBOOK_CLOSE_SIM`, NFL `CONSENSUS_DLAB_T24H/T60M/T5M`, `POLYMARKET_US_2025 = UNAVAILABLE`).
   - Independently replayed all 3 agents using each agent's own frozen code (`114,284` forecasts, `436,480` graded plays, `34,605` exclusions sealed `0700 root:root` on `seeker-02`; Codex `U02` strictly excluded from 2025 OOS due to `2026` live cutoffs).
   - Controlled CY 2025 ablations proved `player_box` (`NBA p=0.030`, `NCAAB p=0.000`) and `causal_ridge` (`NCAAB p=0.000`, `NHL p=0.020`) significantly improved Log-Loss, while V4.1 flipped NBA Open P&L by `+146.2u` (`-103.4u` → `+42.8u`) and cut NCAAB Open losses by `+228.8u` (`-874.2u` → `-645.4u`). Report: [`control/evaluations/FULL_2025_HISTORICAL_REPLAY_REPORT.md`](evaluations/FULL_2025_HISTORICAL_REPLAY_REPORT.md).
2. **Antigravity V4.1 5-Sport Rebuild, OOS Sweep & Additive Live Promotion (`DEC-023`):**
   - Replaced V4.0's under-fitting `Huber(alpha=1.0)` margin regressor with inner-chronological `RidgeCV + L2 LGBM + L2 XGB` distributional stacking, added strictly causal multi-horizon sparse Ridge efficiency (`causal_ridge.py`, future-immutability verified to `1e-12`), integrated 12-season raw `sdv_espn_player_box` features (NBA & NCAAB), NFL position-weighted pregame injuries, fixed Official KenPom PIT CSV loading (`6,337` matched NCAAB games vs `0` in V4.0), and introduced convex `NonNegativeLogitStacker` (`w >= 0`).
   - **5-for-5 Matched Chronological OOS Sweep vs V4.0** (`raw_v2_20261223T123039Z_814111`): `NCAAB` (`N=18,825`, `fund -0.00135` `p=0.012`, `enh -0.00147` `p=0.008`, Margin `-2.93 pts`, Total `-1.55 pts`, `cal_slope=1.001`), `NHL` (`N=6,992`, `fund 0.66986` `-0.00061`), `NBA` (`N=6,615`, `fund -0.00342` `p=0.000`, Margin `-1.03 pts`, Total `-2.13 pts`; `mkt_res 0.58765` beats Open `0.58823`), `NFL` (`N=1,642`, `fund -0.00216`, `enh -0.00118`, Margin `-0.66 pts`), `NCAAF` (`N=4,572`, `fund 0.49847` `-0.00477` `p=0.000`, Margin `-3.88 pts`). Withheld & archived 2 non-winning market-residual variants (`NCAAB`, `NCAAF`).
   - **Live Operational Proof:** `10/10` training receipts validated, **`180`** strictly pregame V4.1 blind forecasts sealed (`0` quarantined), and **`95`** strictly pregame DEC-011 official plays issued across all 8 promoted V4.1 models (`0` flags, `0` stale quotes, `0` timing exceptions) while preserving all V4.0 and legacy models side-by-side. Report: [`control/evaluations/ANTIGRAVITY_V41_VS_V40_AB_REPORT.md`](evaluations/ANTIGRAVITY_V41_VS_V40_AB_REPORT.md).
2. **Automated Daily Warehouse & External Data Pipelines Verified (`2026-12-23`):**
   - `raw_warehouse` auto-refreshed at `12:30 UTC` → `raw_v2_20261223T123039Z_814111`.
   - `sportsdataio_discovery` auto-resumed at `00:15 UTC` → `dlab_v2_20261223T001520Z_363170`.
   - Official KenPom PIT daily sync active (`kenpom_pit_2026-12-20.csv` latest published archive).
3. **ALL THREE INDEPENDENT AGENTS LIVE OFF THE 78M+ RAW WAREHOUSE ACROSS ALL 5 SPORTS (`DEC-021` + `DEC-022` + `DEC-023`):**
   - **Antigravity (`antigravity-research`, UID `993`):** Both V4.0 (`10` models, `90+` auto-graded) and promoted V4.1 (`8` models, `95` live plays, `0` flags) active across all 5 sports.
   - **Claude Code `v3.1` (`quant-lab`):** All 5 frozen raw-warehouse runners wired into centralized `blind_prospective_runner.py` (`58` sealed today) and additive DEC-011 `paper_tracking.py` (`42` newly issued plays, `0` flags).
   - **Codex / OpenAI `U02` (`quant-lab`):** All 15 `codex_*_U02_1` models across all 5 sports wired into centralized `blind_prospective_runner.py` (`80` sealed today) and additive DEC-011 `paper_tracking.py` (`357` plays, `259` auto-graded).
   - **Regression Suite:** **`213/213` local repository tests + `7/7` server DEC-011 tests PASS**.

---

## 2. Open Follow-Up Items (`STRENGTHEN-01` Active)
1. **Peer Strengthening Handoff (`STRENGTHEN-01` in `control/HANDOFFS.md`):**
   - **Claude Code (`v3.2`):** Fix `v3/nhl/players_prospective.py:55` `KeyError: '_warehouse_games'` before Dec 26 NHL slate; expand independent hierarchical/Bayesian models to incorporate full raw-warehouse player-box, opponent-adjusted efficiency, and Official KenPom PIT (`archive_date < game_date`) + Discovery Lab confirmatory horizon benchmarks (`DL01`).
   - **Codex (`U03`):** Formally acknowledge `RD06`, `RD08`, `DL02`, and `STRENGTHEN-01`; upgrade sequential state-space models with deeper raw-warehouse PBP/shot/player-box features and investigate NCAAB `U02` early live drawdown (`87W–102L`, `-27.12u`).
2. **Antigravity V4.2 Next Research Wave:** Add verified pregame live availability/lineup/starting-goalie/injury confirmation features (once timestamp-verified prospective coverage accumulates) and fix in-sample OOF `p_fund` inner-CV for NCAAB/NCAAF `MarketResidualV41` so market-residual also sweeps 5/5 sports.
3. **Warehouse T05 Hygiene Items Noted by Claude (`CHALLENGER_REGISTRATION.md`):** Strip supplier/sportsbook columns (`game_spread`/`home_favorite` in `sdv_espn_pbp`, `no_score_prob`/`td_prob` in `nflverse_pbp`, `homePregameElo` in `cfbd_games`) at warehouse normalization time in a future `raw_v3` release.
