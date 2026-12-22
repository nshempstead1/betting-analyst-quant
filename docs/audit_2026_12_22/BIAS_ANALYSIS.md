# Phase 7 — Systematic Bias Analysis (Home/Away, Fav/Dog, Totals, Rest, Season Timing)
**Generated (UTC):** `2026-12-22T18:15:58Z`

## Away-Team & Underdog Systematic Preference vs Closing Market (`prod_antigravity` & Differentiated Challengers)
| Sport | Model | N Matched | Mean Home Bias vs Close (pp) | Picks Away >2pp (%) | Picks Home >2pp (%) | Picks Underdog >2pp (%) | Picks Favorite >2pp (%) | Overall Pred−Actual Home Bias (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **NFL** | `prod_antigravity` | 1062 | +0.12 pp | 39.1% | 41.0% | 55.8% | 24.1% | +0.86 pp |
| **NFL** | `challenger_claude_bayes` | 1062 | +0.62 pp | 42.8% | 44.3% | 67.1% | 19.5% | +1.36 pp |
| **NFL** | `challenger_openai_statespace` | 1062 | +0.36 pp | 39.7% | 40.2% | 59.2% | 20.5% | +1.09 pp |
| **NFL** | `challenger_gemini_stat` | 1062 | -0.90 pp | 48.6% | 39.5% | 78.6% | 9.1% | -0.16 pp |
| **NBA** | `prod_antigravity` | 2954 | +0.23 pp | 36.6% | 40.0% | 47.5% | 28.8% | +0.81 pp |
| **NBA** | `challenger_claude_bayes` | 2954 | -0.28 pp | 44.9% | 40.4% | 66.7% | 18.1% | +0.29 pp |
| **NBA** | `challenger_openai_statespace` | 2954 | -0.65 pp | 43.7% | 39.1% | 52.9% | 29.4% | -0.08 pp |
| **NBA** | `challenger_gemini_stat` | 2954 | +0.28 pp | 45.7% | 43.9% | 72.1% | 17.0% | +0.85 pp |
| **NHL** | `prod_antigravity` | 3207 | +1.21 pp | 20.9% | 41.9% | 39.2% | 22.4% | +0.86 pp |
| **NHL** | `challenger_claude_bayes` | 3207 | -0.00 pp | 38.4% | 37.1% | 57.1% | 16.9% | -0.35 pp |
| **NHL** | `challenger_openai_statespace` | 3207 | +0.58 pp | 39.9% | 46.4% | 38.2% | 46.1% | +0.23 pp |
| **NHL** | `challenger_gemini_stat` | 3207 | +1.02 pp | 35.8% | 44.8% | 63.2% | 15.8% | +0.67 pp |
| **NCAAB** | `prod_antigravity` | 7040 | +1.18 pp | 23.1% | 40.3% | 27.5% | 35.5% | +0.91 pp |
| **NCAAB** | `challenger_claude_bayes` | 7040 | +3.12 pp | 38.4% | 51.5% | 65.5% | 24.1% | +2.19 pp |
| **NCAAB** | `challenger_openai_statespace` | 7040 | +0.25 pp | 40.1% | 38.7% | 46.9% | 31.6% | +0.06 pp |
| **NCAAB** | `challenger_gemini_stat` | 7040 | +1.28 pp | 41.2% | 46.5% | 61.3% | 26.1% | +0.71 pp |
| **NCAAF** | `prod_antigravity` | 2269 | +1.05 pp | 33.2% | 43.5% | 40.9% | 35.2% | -0.79 pp |
| **NCAAF** | `challenger_claude_bayes` | 2269 | +8.94 pp | 29.4% | 62.7% | 65.2% | 26.2% | +5.49 pp |
| **NCAAF** | `challenger_openai_statespace` | 2269 | +4.35 pp | 25.2% | 59.7% | 56.2% | 28.1% | +1.75 pp |
| **NCAAF** | `challenger_gemini_stat` | 2269 | +2.88 pp | 38.7% | 50.2% | 70.2% | 18.1% | +0.19 pp |

## Segment Calibration Gaps (`prod_antigravity`: Pred − Actual Home Win Rate in pp)
| Sport | Neutral Site | Home Fav (>=55%) | Away Fav (<=45%) | Heavy Fav (>=70%) | Large Dog (<=30%) | Early Season | Late Season | Totals Lean Over% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NFL** | -4.90 | +0.01 | +1.64 | +2.35 | -3.49 | +1.56 | -2.81 | 64.5% |
| **NBA** | UNAVAILABLE | +0.77 | +1.75 | +1.34 | -0.00 | +1.06 | -0.71 | 52.7% |
| **NHL** | UNAVAILABLE | +1.04 | +0.62 | -3.39 | +1.31 | +0.30 | +0.52 | 47.8% |
| **NCAAB** | +2.89 | +1.29 | -0.09 | +0.17 | +1.14 | +1.82 | -0.30 | 63.1% |
| **NCAAF** | +0.23 | -0.76 | -0.84 | -0.03 | -3.76 | -0.31 | -0.01 | 63.3% |
