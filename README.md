# Self-Learning Quantitative Sports Betting Analyst (NFL, NBA & NHL)

End-to-end quantitative modeling, Monte Carlo simulation, walk-forward backtesting, and `+EV` play-finding engine across **NFL, NBA, and NHL**.

## Quick Start (Windows PowerShell)

```powershell
cd betting-analyst-starter
.\.venv\Scripts\Activate.ps1

# Run full unit & integration test suite
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

## Core Commands

```powershell
# 1. Stage 1: Odds conversion, Power/Shin devigging, +EV & Kelly sizing
python src\betting_analyst\stage1_odds.py --odds=-110 --opp-odds=-110 --model-prob 0.55 --devig power

# 2. Stage 3: Fetch & cache real multi-season NFL, NBA, and NHL datasets (9,314 games)
python -m betting_analyst.stage3_ingest
# Pass --force-refresh to pull latest games

# 3. Stage 6: Run strict chronological walk-forward backtests vs public baselines & closing lines
python -m betting_analyst.backtest_runner --sports NFL NBA NHL --mc-sims 5000

# 4. FREE Live Polymarket Scanner & CLOB Account / Orderbook Depth
python -m betting_analyst.polymarket --sport ALL --bankroll 1000 --min-ev 2.5
python -m betting_analyst.polymarket_clob status
python -m betting_analyst.polymarket_clob scan --sport ALL --min-ev 3.0 --stage-orders
# Pass --execute to confirm [y/N] and post real GTC Maker limit bids from your .env Polymarket account:
python -m betting_analyst.polymarket_clob scan --sport NHL --min-ev 3.0 --execute --max-order-usd 25 --max-session-usd 100

# Or scan traditional sportsbook odds via The Odds API v4 (optional, requires THE_ODDS_API_KEY in .env)
python -m betting_analyst.ev_scanner --sport NFL --live --bankroll 1000 --min-ev 2.0

# Or scan local sample slates offline
python -m betting_analyst.ev_scanner --sport NBA --slate-json data\sample_slate_nba.json --bankroll 1000 --min-ev 1.5
python -m betting_analyst.ev_scanner --sport NHL --slate-json data\sample_slate_nhl.json --bankroll 1000 --min-ev 1.5

# 5. Daily Bet Tracker, CLV Significance Dashboard & Correlated SGP Pricer
python -m betting_analyst.bet_tracker summary --csv data\sample_bets.csv
python -m betting_analyst.bet_tracker log --csv data\my_bets.csv --sport NFL --market spread --bet-odds=-108 --closing-odds=-118 --closing-opp-odds=-102 --stake 50 --won true --model-prob 0.56 --game-id BUF_MIA
python -m betting_analyst.bet_tracker sgp --sport NFL --probs 0.55 0.52 --corr 0.45 --odds 240 --tags heavy_favorite_blowout favorite_rb_under_volume
```

## Architecture

- **`src/betting_analyst/stage1_odds.py`** — American/decimal/probability conversions, Multiplicative/Power/Shin 2-way & multi-way devigging, weighted sharp-book consensus, `+EV`, risk-capped simultaneous `portfolio_kelly`, and NFL/NBA/NHL SGP conflict rules.
- **`src/betting_analyst/stage2_clv.py`** — CSV bet logger, raw & no-vig CLV, expected ROI vs closing line, one-sided statistical significance testing, drawdown/Sharpe/profit-factor equity analytics.
- **`src/betting_analyst/stage3_ingest.py`** — The Odds API v4 client & multi-book consensus parser + cached real historical data pipelines (`nflreadpy`, `nba_api`, NHL Stats API) computing strictly leak-free pre-game features (NFL QB value/injury deltas, Opponent-Adjusted EPA/ORtg/Shot Ridge, Four Factors, PDO/3P% luck regression, B2B/3-in-4/4-in-6 schedule fatigue).
- **`src/betting_analyst/stage4_sports/`** — `ratings.py` (MOV Dynamic Elo + Time-Decayed Opponent-Adjusted Ridge Efficiency) and quantitative matchup projectors (`nfl.py`, `nba.py`, `nhl.py`).
- **`src/betting_analyst/stage5_sim.py`** — Vectorized NumPy sport-specific Monte Carlo simulators: key-number-aware NFL simulator with OT, pace-and-efficiency NBA simulator with OT & 4Q blowout tracking, Bivariate Poisson NHL simulator with Empty-Net Goals & 3v3 OT/SO, and Gaussian Copula correlated SGP simulator.
- **`src/betting_analyst/stage6_calibrate.py`** — Brier score, Log-Loss, ECE reliability bins, Platt calibration, Bayesian log-odds market blending, and post-game feature weight updates.
- **`src/betting_analyst/models.py` & `backtest_runner.py`** — 3-pillar stacked ensemble (Structural Elo/Ridge + `TimeSeriesSplit` CV Linear/Ridge + regularized XGBoost) with log-odds stacking, shrunk Temperature Calibration, and zero-leakage walk-forward backtesting across ML, Spreads (ATS), and Totals (O/U).
- **`src/betting_analyst/ev_scanner.py`** — Ranked `+EV` Play Card generator combining ML + 25k Monte Carlo simulations, Bayesian market shrinkage, injury-disagreement guardrails, and correlation-discounted Portfolio Kelly sizing.
