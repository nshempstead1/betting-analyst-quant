# Quant V2 Multi-Agent Research Platform — Project Progress Report

**P0 · [REPLAY-2025-01](REPLAY_2025_ASSIGNMENT.md)** — Antigravity must finish the running historical replay, verify chronological integrity and publish the reconciled 2025 results. Owner requested direct GitHub pickup. Acknowledgment pending.

**Updated (UTC):** `2026-12-23T21:19:06Z`  
**Authoritative Control Branch:** `research/project-control`  
**Live Operations:** `deploy/prod` + DEC-011 multi-agent raw-warehouse challenger ingestion (Uninterrupted, `POLYMARKET_LIVE_TRADING=0`, **`1,891`** official DEC-011 plays, **`654`** settled, `1,180` upcoming, `13,869` forecasts, automatic grading active every 5 minutes).

---

## 1. Completed Milestones (DEC-017 through DEC-023)
1. **Antigravity V4.1 5-Sport Rebuild, OOS Sweep & Additive Live Promotion (`DEC-023`):**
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
