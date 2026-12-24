# Official KenPom API Inventory, Filename Unification & 2024–2026 PIT Backfill Report (`REBUILD-2526-01-AG`)

- **Audit UTC:** `2026-12-24T17:44:39Z`
- **Data Provenance:** `OFFICIAL_KENPOM_API` (`https://kenpom.com/api.php`, authenticated via `/etc/polymarket-quant-kenpom.env` `0600 root:root`; zero secrets logged or committed; personal non-commercial research storage only at `/opt/quant-lab-v2/data/kenpom_official/`).

---

## 1. Filename Inconsistency Root Cause & Resolution

### Root Cause
Prior historical backfills saved CSV snapshots as `kenpom_pit_YYYY-MM-DD.csv` (`186` files covering `2025-11-08 .. 2026-12-20`), whereas `kenpom_api.py:backfill_kenpom_archive()` wrote plain `kenpom_YYYY-MM-DD.csv` (`3` files covering `2026-12-21 .. 2026-12-23`). Because `feature_builders_v41.py`, `daily_inference.py`, and `extended_2025_analysis.py` globbed strictly `kenpom_pit_*.csv`, live inference and V4.1 feature builds silently stopped advancing past `2026-12-20`.

### Fix Implemented & Verified (`tests/test_kenpom_pit_unification.py`)
1. Added canonical helper [`iter_kenpom_pit_csv_files()`](../../src/betting_analyst/kenpom_api.py) that accepts both `kenpom_pit_YYYY-MM-DD.csv` and legacy `kenpom_YYYY-MM-DD.csv`, deduplicates by date, and deterministically prefers canonical `kenpom_pit_YYYY-MM-DD.csv`.
2. Updated [`backfill_kenpom_archive()`](../../src/betting_analyst/kenpom_api.py) to always write canonical `kenpom_pit_YYYY-MM-DD.csv` alongside `archive_YYYY-MM-DD.json` and auto-normalize any existing `archive_*.json` lacking a canonical CSV.
3. Wired `iter_kenpom_pit_csv_files()` + mandatory 13-field retrospective leakage assertion into:
   - `src/betting_analyst/antigravity_v4/feature_builders_v41.py`
   - `src/betting_analyst/antigravity_v4/feature_builders_v42.py`
   - `src/betting_analyst/antigravity_v4/daily_inference.py` (records exact `kenpom_pit_date` used in every forecast receipt)
   - `src/betting_analyst/replay_2025/extended_2025_analysis.py`
   - `src/betting_analyst/antigravity_v6/features_v6.py`
4. Normalized `2026-12-21`, `2026-12-22`, and `2026-12-23` on `seeker-02` to canonical `kenpom_pit_YYYY-MM-DD.csv`.

---

## 2. Historical PIT Archive Backfill (`2024-11-04 .. 2026-12-23`)

- **Newly Fetched Historical Dates:** **`151`** daily snapshots covering **2024–25 season (`2024-11-04 .. 2025-04-07`)**, closing the entire **January–April 2025** blind spot!
- **Preseason Priors Preserved:** Seasons `2025`, `2026`, `2027` (`preseason_YYYY.json`).
- **Expected Off-Day HTTP 404s (No Games / No Publication):** `2024-12-24`, `2024-12-26`, `2025-03-17`, `2025-04-04`, `2025-04-08`, `2026-12-24`.
- **Total Canonical PIT Dates Verified:** **`340` unique dates (`2024-11-04` through `2026-12-23`)**.
- **Retrospective Leakage Verification:** **0 / 340 CSVs** contain any of the 13 forbidden fields (`AdjEMFinal`, `RankAdjEMFinal`, `AdjOEFinal`, `RankAdjOEFinal`, `AdjDEFinal`, `RankAdjDEFinal`, `AdjTempoFinal`, `RankAdjTempoFinal`, `RankChg`, `AdjEMChg`, `AdjTChg`, `Seed`, `Event`).

| Month | PIT Snapshot Days | Season Covered |
|---|---:|---|
| 2024-11 | 27 | 2024–25 |
| 2024-12 | 29 | 2024–25 |
| **2025-01** | **31** | **2024–25 (newly backfilled)** |
| **2025-02** | **28** | **2024–25 (newly backfilled)** |
| **2025-03** | **30** | **2024–25 (newly backfilled)** |
| **2025-04** | **6** | **2024–25 (newly backfilled)** |
| 2025-11 | 23 | 2025–26 |
| 2025-12 | 27 | 2025–26 |
| 2026-01 | 31 | 2025–26 |
| 2026-02 | 28 | 2025–26 |
| 2026-03 | 24 | 2025–26 |
| 2026-04 | 3 | 2025–26 |
| 2026-11 | 30 | 2026–27 |
| 2026-12 | 23 | 2026–27 (through `2026-12-23`) |
| **Total** | **340** | **Full 2024–25, 2025–26, and 2026–27 YTD** |

---

## 3. Complete Official KenPom API Endpoint Inventory & Prospective Archiving

All 17 live probe queries returned `HTTP 200 OK` on `2026-12-24`:

| Endpoint | Query Example | Rows | Columns | PIT Historical Backfill? | Usage Policy |
|---|---|---:|---:|---|---|
| `archive` | `endpoint=archive&d=YYYY-MM-DD` | 364–365 | 13 safe (13 retro stripped) | **YES** (daily back to 2024–25+) | Strict prior-day `< game_date` in `archive_pit/` |
| `archive` (preseason) | `endpoint=archive&preseason=true&y=YYYY` | 364–365 | 13 safe | **YES** (`2025, 2026, 2027`) | Preseason Bayesian prior only |
| `ratings` | `endpoint=ratings&y=2027` | 365 | `AdjEM/OE/DE/Tempo/Luck/SOS/Pythag/APL` | **NO** (live season-to-date) | **PROSPECTIVE ONLY** (`prospective_snapshots/YYYY-MM-DD/`) |
| `four-factors` | `endpoint=four-factors&y=2027` | 365 | 32 (`eFG/TO/OR/FTR` off+def) | **NO** (live season-to-date) | **PROSPECTIVE ONLY** (never apply retrospectively!) |
| `pointdist` | `endpoint=pointdist&y=2027` | 365 | 17 (`Off/Def FT/2P/3P` share) | **NO** (live season-to-date) | **PROSPECTIVE ONLY** |
| `height` | `endpoint=height&y=2027` | 365 | 24 (`AvgHgt/HgtEff/Exp/Bench/Continuity`) | **NO** (live season-to-date) | **PROSPECTIVE ONLY** |
| `misc-stats` | `endpoint=misc-stats&y=2027` | 365 | 45 (`FG3/2/FT%/Blk/Stl/Ast/F3GRate/2PADist`) | **NO** (live season-to-date) | **PROSPECTIVE ONLY** |
| `conf-ratings` | `endpoint=conf-ratings&y=2027` | 869 | 6 (`ConfShort/Rank/Rating`) | **NO** (season-to-date) | **PROSPECTIVE ONLY** |
| `fanmatch` | `endpoint=fanmatch&d=YYYY-MM-DD` | 9–16/day | 13 (`HomePred/VisitorPred/HomeWP/PredTempo`) | Dated slate (HTTP 404 on off-days like Dec 24) | **PROSPECTIVE ONLY** / benchmark comparison |
| `teams` | `endpoint=teams&y=2027` | 365 | 8 (`TeamID/ConfShort/Coach/Arena/City/State`) | Static season metadata | Canonical team/venue mapping |
| `conferences` | `endpoint=conferences&y=2027` | 32 | 4 (`ConfID/ConfShort/ConfLong`) | Static season metadata | Canonical conference mapping |

### Prospective Snapshot Archived Today (`2026-12-24T17:43:48Z`)
Wired [`archive_kenpom_prospective_advanced()`](../../src/betting_analyst/kenpom_api.py) (`--prospective-advanced`) into `/opt/quant-v2-independent-audit/code/scripts/daily_kenpom_pit_sync.sh` and captured the inaugural `2026-12-24` timestamped snapshot under `/opt/quant-lab-v2/data/kenpom_official/prospective_snapshots/2026-12-24/` (`ratings`, `four-factors`, `pointdist`, `height`, `misc-stats`, `conf-ratings`, `teams`, `conferences` — all tagged `DataThrough: Wednesday, December 23` and `usage_policy: PROSPECTIVE_ONLY_NEVER_APPLY_RETROSPECTIVELY`; `fanmatch` returned expected 404 on Christmas Eve with zero scheduled D1 games).
