# DEC-027 · Market-Beating Strategy Development Contract (`STRATEGY-2024-TO-2025`)

**P0 · 24 Dec 2026 · [REBUILD-2526-01](REBUILD_2025_2026.md)** — Antigravity, Claude Code and Codex each read your new queue entry now and publish your own receipt. Refit independently on approved 2025 and 2026 history in a separate cohort. Earlier 2025-only limits still govern DEC-027. No protected outcomes, trading or changes to existing grades. Dispatch pending owner confirmations.

**Status:** Active P0 Mandate (Owner-Approved, Paper-Only, `POLYMARKET_LIVE_TRADING=0`)
**Applies To:** Antigravity, Claude Code, and Codex (strictly independent implementations)
**Supersedes Nothing:** Preserves all prior DEC-011 official graded plays, DEC-025/DEC-026 historical evidence, and `REPLAY-2025-02` (`e84a4a8`) timing-integrity corrections.

## 1. Objective

Prior historical replays confirmed that all three agents can predict game outcomes, spreads, and totals using raw historical data, **but none has yet demonstrated a consistently profitable, timing-validated +EV betting strategy**.

Going forward, every research agent must independently treat **net profitability after realistic costs alongside predictive accuracy** as a primary objective — and practice **explicit zero-play abstention (`ABSTAIN`)** in any `(sport, market)` where no credible advantage is established.

## 2. Mandatory 7-Step Protocol (All Three Agents Independently)

1. **Train through 2023 (`<= 2023-12-31`):** Fit base predictive / market-residual models strictly on historical observations through `2023-12-31`, where historical odds exist (`NFL 2020–2023`, `NBA 2022–2023`, `NHL 2022–2023`, `NCAAF 2022–2023`; for `NCAAB` where historical sportsbook odds begin in 2024, train pure fundamental models on `2018–2023` raw games and use strictly causal expanding monthly windows inside 2024 for market-residual layers, disclosed explicitly).
2. **Develop and optimize strategy strictly on 2024 (`2024-01-01 .. 2024-12-31`):**
   - Optimize feature sets, market-residual shrinkage, minimum EV thresholds (`1%, 2%, 3%, 5%, 7%, 10%`), market types (`ML`, `SPREAD`, `TOTAL`), side filters, odds bands, and betting windows strictly against 2024 outcomes.
   - Require anti-overfitting discipline: minimum sample size, positive ROI **after `+1%` adverse slippage**, half-year / monthly stability, drawdown limits, and strictly non-degraded log-loss vs the market on selected wagers.
3. **Rebuild failed strategies using earlier development data ONLY (`<= 2023` / `2024`):**
   - If Wave 1 fails the 2024 selection gate for a `(sport, market)`, diagnose the failure mode on 2024 and iterate (e.g., compact orthogonal situational features, stronger L2 shrinkage, Huber point-residual regression, outlier edge caps) using **`<= 2024` data only**.
   - **Never tune against 2025 outcomes to manufacture a winning 2025 backtest.**
4. **Zero-play abstention (`ABSTAIN`):**
   - For any `(sport, market)` where no strategy passes the 2024 development gate after rebuilding, freeze **`ABSTAIN (0 plays)`**. Issuing zero plays in an efficient market is a success of discipline, not a failure.
5. **Freeze 2024 strategies and replay every eligible 2025 game (`2025-01-01 .. 2025-12-31`):**
   - Replay all eligible CY 2025 games chronologically (`train_date < eval_month` expanding refits with frozen 2024 architecture & selection rules) against historical sportsbook lines across every available window (`SPORTSBOOK_OPEN_SIM`, `SPORTSBOOK_CLOSE_SIM`, and 2025 Discovery Lab `T-24h / T-6h / T-60m / T-15m / T-5m / PREGAME` where available).
   - Report flat `$100` P&L, ROI at `+0%`, `+1%`, and `+2%` adverse slippage, date-clustered 95% bootstrap CI, max drawdown, monthly breakdown, and ΔLog-Loss vs market.
   - Downgrade any 2024-selected strategy that fails 2025 replay to **`FAILED_2025_REPLAY -> ABSTAIN (0 plays)`** and log it transparently in `control/EXPERIMENT_REGISTRY.jsonl`.
6. **Epistemic & timing honesty:**
   - **Calendar Year 2025 MUST remain labeled `HISTORICAL_DEVELOPMENT_EVIDENCE_ONLY`** (it has been examined extensively and is never an untouched holdout).
   - **Never touch `2026` historical/holdout data** during training, strategy optimization, or replay (`MAX_HISTORICAL_DATE = 2025-12-31`).
   - Tag every pricing window honestly (`DATE_ONLY_OPEN_SIM`, `DATE_ONLY_CLOSE_SIM`, `PROVIDER_UPDATED_TS_ONLY`, or `SOURCE_TIMESTAMPS`). Never substitute Close for missing Open, never invent synthetic quote timestamps from kickoff, and never claim historical Polymarket US order-book execution for 2025.
7. **Freeze surviving candidates for genuinely unseen prospective validation:**
   - Export immutable SHA-256 strategy specs (`configs/strategies/<agent>_v5_frozen_strategies.json`) listing both surviving prospective candidates and explicit `ABSTAIN` markets.
   - Validate surviving candidates strictly prospectively via **DEC-011 official graded model plays** on genuinely unseen future games (`POLYMARKET_LIVE_TRADING=0`; owner handles all real-money wagers manually).

## 3. Authorized Data Sources on `seeker-02` (Equal Access for All 3 Agents)

- **Certified Raw Warehouse (`raw_v2_20261223T123039Z_814111`, 78.06M rows):** `/opt/quant-lab-v2/raw_warehouse/` (read-only via `quant-lab` group).
- **Historical Sportsbook Lines (`<= 2025-12-31` ONLY):**
  - NFL: `/opt/betting-analyst-quant/data/cache/nfl_games.csv` (`2020–2025`, 100% ML/Spread/Total)
  - NBA/NHL/NCAAB/NCAAF: `/opt/betting-analyst-quant/data/cache/past_close_odds_{nba,nhl,ncaab,ncaaf}.jsonl` (separate nested `open` & `close` dicts; date-only provenance)
  - Discovery Lab v2 (`dlab_v2_20261224T001533Z_899705`): `/opt/quant-lab-v2/data/sportsdataio_discovery/normalized/odds_pregame/` (`PROVIDER_UPDATED_TS_ONLY`, 2025/2025-26 seasons)
- **Official KenPom PIT Archive (13 retrospective columns stripped):** `/opt/quant-lab-v2/data/kenpom_official/archive_pit/`
- **Forbidden:** `/opt/quant-lab-v2/data/sportsdataio_trial/` (scrambled), `/opt/quant-lab-v2/data/holdout/`, any `2026-*` game outcomes, peer agent workspaces/exports, and all credential files.

## 4. Independent Agent Assignments

- **Antigravity:** Build & execute `antigravity_v5` (market-anchored residual logistic + constrained residual LightGBM + compact situational & Huber point-residual rebuilds + fundamental-shrinkage lab) across all 5 sports × 3 markets; also complete the `e84a4a8` `REPLAY_2025_RERUN.md` clean V4.2 server rerun.
- **Claude Code:** Independently complete `v3.2` (`REPLAY-2025-02` NHL cache repair + EXP-011b overlap removal) AND develop Claude's own independent `<=2023` train / `2024` dev / frozen `2025` replay market-beating strategy suite with explicit `ABSTAIN` declarations. Submit private receipts + sanitized summary without reading Antigravity or Codex strategy rules.
- **Codex:** Independently complete `U02` chronological 2025 refits (`PR #22`) AND develop Codex's own independent `<=2023` train / `2024` dev / frozen `2025` replay market-beating strategy suite with explicit `ABSTAIN` declarations. Submit private receipts + sanitized summary without reading Antigravity or Claude strategy rules.
