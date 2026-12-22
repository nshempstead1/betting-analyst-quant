# Phase 2.5 — Data Leakage & Point-in-Time Chronological Integrity Audit
**Generated (UTC):** `2026-12-22T18:15:58Z`

## Specific Leakage Vectors Investigated & Status
| Vector | Pre-Audit Status | Audit Finding | Remediation Applied |
|---|---|---|---|
| Same-day train/eval overlap (`model_lab.py`) | **DEFECT FOUND** | Row-index `work.iloc[:cut]` allowed games on the exact same `game_date` to straddle train & eval folds | Fixed in `model_lab.py`: folds now snap strictly to whole-date chronological boundaries (`_date_key < d_start` vs `>= d_start`) |
| Future outcomes in historical ratings / challengers | Verified | Verified via automated bit-for-bit prefix-invariance mutation tests (`tests/test_audit_integrity.py::test_2_5_prefix_invariance_zero_future_leakage_all_challengers`) | All 3 new challengers & `ConfigurableEnsemble` pass 1e-12 invariance when future dates are corrupted |
| Historical KenPom ratings point-in-time | **NOT POINT-IN-TIME** | Only December 2026 live/static KenPom snapshot exists on server; NEVER used in historical walk-forward backtests (used only for live forward predictions) | Documented explicitly; historical KenPom benchmark marked `UNAVAILABLE` |
| Historical NHL starting goalies | **NOT KNOWN PRE-GAME HISTORICALLY** | Historical `nhl_games.csv` lacks verified pre-game goalie announcement timestamps; live DailyFaceoff confirmed starters added Dec 2026 only for prospective games | Historical goalie features strictly lagged/proxy only; no future goalie leakage in walk-forward |
| Historical NBA injury/availability reports | **NOT KNOWN PRE-GAME HISTORICALLY** | Historical `nba_games.csv` lacks point-in-time pregame official NBA injury PDFs | Live pregame intel used only prospectively; historical backtests rely purely on lagged box/schedule features |
| Historical NFL QB identities & injuries | **PARTIALLY AVAILABLE** | nflverse rosters/QB EPA lagged causally; historical pregame injury publication timestamps unavailable | No future game stats enter pre-game QB rolling EPA |
| Closing-line leakage into earlier predictions | **CLEAN IN CHALLENGERS / FLAGGED IN PAST CLOSE** | `past_close_odds` only joins lagged historical games (`date < current_date`), never current-game closing line. `GeminiMicrostructureModel` strictly uses `open_p_home`/`open_spread_home` ONLY, never `close_*` | Enforced in `audit_verify.py` (`train_cutoff_date <= game_date` & `closing_captured_utc < scheduled_start_utc`) |
| Post-start predictions in live Arena | **DEFECT FOUND** | `run_arena_snapshot` and `pm_us_paper.snapshot_sport` lacked `now_utc >= start_time` rejection (`724` settled Arena rows contaminated) | Fixed in both `model_arena.py` and `pm_us_paper.py`; historical records preserved & quarantined |
| Simulation count inconsistency (2.6) | **DEFECT FOUND** | Production configs used `25,000`, `model_lab` used `1,500`, Arena clamped to `2,500` | Made `mc_sims` explicit & logged in every prediction record and report; convergence quantified below |

## Phase 2.6 — Monte Carlo Convergence Across 5 Random Seeds (ML Prob SD in percentage points)
| Sport | 1,000 sims (SD pp / ms) | 2,500 sims | 10,000 sims | 25,000 sims | 100,000 sims |
|---|---|---|---|---|---|
| **NFL** | 1.403 pp (0.8 ms) | 1.215 pp (1.0 ms) | 0.451 pp (2.5 ms) | 0.198 pp (4.6 ms) | 0.094 pp (16.9 ms) |
| **NBA** | 0.607 pp (0.5 ms) | 0.735 pp (0.6 ms) | 0.247 pp (1.3 ms) | 0.343 pp (2.8 ms) | 0.173 pp (9.3 ms) |
| **NHL** | 1.158 pp (0.6 ms) | 0.819 pp (1.1 ms) | 0.254 pp (2.8 ms) | 0.225 pp (6.4 ms) | 0.125 pp (21.3 ms) |
| **NCAAB** | 1.092 pp (0.5 ms) | 0.694 pp (0.6 ms) | 0.344 pp (1.3 ms) | 0.349 pp (2.6 ms) | 0.177 pp (9.2 ms) |
| **NCAAF** | 0.449 pp (0.7 ms) | 1.352 pp (1.0 ms) | 0.568 pp (2.1 ms) | 0.256 pp (4.5 ms) | 0.083 pp (16.3 ms) |
