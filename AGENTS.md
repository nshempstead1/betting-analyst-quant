# AGENTS.md — Quant Sports Betting & Polymarket US Edge Platform

## Project Overview
Multi-sport quantitative sports betting analytics, prediction modeling, walk-forward backtesting, and read-only Polymarket US edge-detection platform covering **NCAAB, NBA, NHL, NFL, and NFL Player Props**.

## STRICT SAFETY RULES (NEVER VIOLATE)
1. **Read-Only Cloud & Agent Execution Only:** Polymarket US has NO retail sandbox — every authenticated order is real money.
2. **NEVER** create, modify, cancel, or close any real Polymarket US order, and **NEVER** run, start, deploy, or schedule `pm_us_bot.py` or `pm_us_trade.py submit` with `POLYMARKET_LIVE_TRADING=1`.
3. **NEVER** read, print, log, or commit `.env`, `POLYMARKET_KEY_ID`, `POLYMARKET_SECRET_KEY`, or signing headers. Never put Polymarket trading keys in cloud environments or GitHub Secrets.
4. Always state which price field (`bestAsk` / `bestBid`) and UTC timestamp were checked. Give no investment advice.

## First-Boot Setup (Cloud / Remote Agent)
```bash
pip install -e .
export PYTHONPATH=src
# Optional: set read-only Pinnacle sharp odds feed (3 credits/pull, 1h disk cache)
# export THE_ODDS_API_KEY="<user_key>"
export ODDS_API_REGIONS=eu
export ODDS_API_CACHE_TTL_SECONDS=3600
```

## Active Production Models (`configs/models/`)
- **NCAAB (`ncaab_v5.json`)**: Season-boundary decayed & current-season-only Ridge, Huber blowout damping, opponent-adjusted Four Factors Ridge (`eFG%`, `TOV%`, `ORB%`, `FTr`), venue-specific HCA + altitude, 3-pillar stacked ensemble (Elo/Ridge + Linear + XGBoost) + 25k Monte Carlo. Walk-forward OOS (`7,346` games): `0.52974` Log-Loss, `0.18025` Brier, `71.64%` Acc. Auto-blends `data/kenpom_ratings.csv` (`365/365` D1 teams) when present.
- **NBA (`nba_v1.json`)**: Opponent-adjusted ORtg/DRtg Ridge, Four Factors EWMA, schedule fatigue (`B2B`, `3-in-4`, `4-in-6`), altitude, 25k MC.
- **NHL (`nhl_v1.json`)**: Shots/goals Ridge, PDO luck regression, special teams, fatigue, bivariate Poisson + OT/SO 25k MC.
- **NFL (`nfl_v1.json`)**: EPA/play & trench sack rate EWMA, QB value pre-game, dome/wind/temp weather, key-number score 25k MC + optional `--overrides configs/overrides/*.json`.
- **NFL Player Props (`nfl_props_v1.json`)**: Zero-Inflated Gamma / NegBin / Poisson across 8 prop types (`INT`, `REC`, `REC_YDS`, `RUSH_YDS`, `PASS_YDS`, `PASS_TD`, `ANYTIME_TD`, `SCRIM_YDS`), opponent defense multipliers, and inverted-rung ladder detection.

## Core Read-Only Commands
```bash
# 1. Unified Best Value Bets (Prediction Model + Pinnacle Sharp Combined, 0-100 Value Score)
python -m betting_analyst.best_value --balance 500 --mode slate --sharp-only --top 15
python -m betting_analyst.best_value --scan --balance 500 --sharp-only --date YYYY-MM-DD

# 2. Refresh caches, grade completed paper bets, capture CLV, or run full scheduled tick
python -m betting_analyst.daemon_24x7 --once --job morning_grade
python -m betting_analyst.daemon_24x7 --once --job snapshot
python -m betting_analyst.daemon_24x7 --once --job clv_capture

# 3. Single-sport live read-only scan or NFL player props scan
python -m betting_analyst.pm_us_paper snapshot --sport NCAAB --top 15
python -m betting_analyst.pm_us_props snapshot --event-slug nfl-pit-jax-2026-12-14 --top 12

# 4. Walk-Forward A/B Model Lab (ALWAYS prove new config beats current OOS before promoting!)
python -m betting_analyst.model_lab --config configs/models/ncaab_v5.json --compare configs/models/ncaab_v6.json --mc-sims 1500

# 5. Export static mobile dashboard (docs/index.html) & run full unit test suite (19 tests)
python -m betting_analyst.dashboard --export-static docs/index.html
python -m unittest discover -s tests -v
```

## Self-Learning Improvement Workflow
1. Inspect `data/reports/daily_health_*.json` and `pm_us_paper diagnose --sport ALL` to check Brier, Log-Loss, CLV, calibration gap, and `optimal_blend_weight` by sport/market/tier.
2. Create a new versioned config in `configs/models/<sport>_vN.json` (never overwrite proven versions without A/B testing).
3. Run `model_lab --config <old> --compare <new>` on chronological OOS games; promote in `DEFAULT_SPORT_CONFIGS` (`pm_us_paper.py`) only when OOS Log-Loss and Brier improve.
4. Run full `unittest discover -s tests -v` before committing.

## Standing research queue · RL-CX

At startup, before switching tasks and after each research run, fetch the latest `research/project-control` from `nshempstead1/betting-analyst-quant` without changing the working tree. Read only your own assignment in `control/agents/codex.json`, [RAW-LIVE-01](https://github.com/nshempstead1/betting-analyst-quant/blob/research/project-control/control/RAW_TO_LIVE.md) and applicable project contracts. Follow future owner assignments from this queue within existing permissions. Keep research isolated and preserve all frozen submissions and live records.

First action for this revision: acknowledge RAW-LIVE-01 / RL-CX and RD06 RD08 DL02 with control SHA, verified release IDs, UTC time, first action and blockers in a control PR updating your own agent JSON and the V4 status file. Your focus is possession ratings and original shot-quality models. Report actual training and live inference separately. Only your own follow-up counts as acknowledgment.
