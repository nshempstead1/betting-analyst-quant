# Multi-Agent Onboarding Guide — Connecting Claude & OpenAI to the Shared Research Platform

**Flagship Sport:** `NCAAB` (extensible to `NFL`, `NBA`, `NHL`, `NFL_PROPS`)  
**Shared Lake Root:** `data/research_lake/` (DuckDB catalog `research.duckdb` + Hive-partitioned Parquet under `parquet/<table>/sport=<SPORT>/season=<SEASON>/`)

---

## 1. Strict Workspace & Safety Boundaries
1. **Isolated Write Zones:**
   - **Claude** writes ONLY under `research/claude/{models,experiments,predictions}/`
   - **OpenAI** writes ONLY under `research/openai/{models,experiments,predictions}/`
   - **Gemini** writes ONLY under `research/gemini/{models,experiments,predictions}/`
   - Shared registry (`research/shared/experiment_registry.jsonl`) is append-only via `ResearchExperimentRegistry` (POSIX `flock` protected).
2. **Read-Only Data Lake:** Always open the shared research lake with `ResearchDatabase(read_only=True)` during modeling & feature development so multiple agents can run concurrently without lock conflicts.
3. **Hard Bans (NEVER VIOLATE):**
   - Zero trading credentials, zero order placement/modification/cancellation, zero edits to `src/betting_analyst/pm_us_paper.py` serving defaults or systemd services.
   - Zero look-ahead bias: NEVER query raw tables without `available_at_ts <= decision_cutoff_ts`, and NEVER substitute `last_valid_pregame_close` odds for unavailable `T-24h` / `T-6h` / `T-60m` lines.
   - Zero raw proprietary data (KenPom, CBBD, Odds API) committed to git.

---

## 2. Quickstart: Connecting in 4 Steps (Python)

### Step 1 — Bootstrap or Inspect the Shared Lake
```bash
# Ensure duckdb & pyarrow are installed in your research venv
pip install duckdb pyarrow

# Inspect lake counts & get the immutable data_snapshot_hash
PYTHONPATH=.:src python3 -m research.evaluation.cli manifest

# (If initializing a fresh local copy from data/cache/)
PYTHONPATH=.:src python3 -m research.shared.ingest --sports NCAAB,NFL,NBA,NHL
```

### Step 2 — Query Strictly Point-in-Time Data
```python
from research.shared.db import ResearchDatabase
from research.evaluation.features import build_point_in_time_game_features

db = ResearchDatabase(read_only=True)
snap_hash = db.snapshot_manifest()["data_snapshot_hash"]

# Point-in-time query (hard-enforces available_at_ts <= as_of_ts)
ratings_as_of = db.as_of_query("team_ratings", as_of_ts="2026-12-17T18:00:00Z", sport="NCAAB")

# Pre-built leak-free NCAAB feature panel + Simple Elo benchmark at T-6h cutoff
feats = build_point_in_time_game_features(db, "NCAAB", horizon_hours=6.0)
```

### Step 3 — Pre-Register Your Hypothesis & Run Chronological Walk-Forward
```python
from research.shared.registry import ResearchExperimentRegistry, write_provider_predictions
from research.shared.schema import canonical_hash
from research.evaluation.framework import (
    create_frozen_holdout_split,
    chronological_walk_forward_predict,
    evaluate_model_predictions,
)

provider = "claude"  # or "openai" / "gemini"
exp_id = f"{provider}_ncaab_exp001"
cfg = {"model": "my_model_v1", "horizon_hours": 6.0}

reg = ResearchExperimentRegistry()
reg.register_experiment(
    experiment_id=exp_id,
    provider=provider,
    sport="NCAAB",
    model_version="my_model_v1",
    hypothesis="Test hierarchical conference-adjusted tempo-free model vs Simple Elo & production.",
    config=cfg,
    data_snapshot_hash=snap_hash,
    horizon_bucket="T-6h",
)

split = create_frozen_holdout_split(feats, sport="NCAAB", holdout_fraction=0.20)
dev_df = feats[feats["game_id"].isin(set(split.dev_game_ids))].copy()

# Plug in your own fit_predict_fn(train_df, test_df) -> DataFrame[game_id, raw_prob, calibrated_prob, pred_margin_home, pred_total]
preds_df = chronological_walk_forward_predict(dev_df, my_fit_predict_fn, n_folds=6)
```

### Step 4 — Save Standardized Predictions & Evaluate Against All 4 Benchmarks + 8 Bias Reports
```python
report = evaluate_model_predictions(
    db,
    sport="NCAAB",
    experiment_id=exp_id,
    provider=provider,
    model_version="my_model_v1",
    config_hash=canonical_hash(cfg, length=24),
    predictions_df=preds_df,
    features_df=dev_df,
    horizon_bucket="T-6h",
    split_name="walk_forward_dev",
    is_holdout=False,
    persist_to_db=False,  # Use ResearchDatabase(read_only=False) when writing to shared catalog
)
reg.record_evaluation(
    experiment_id=exp_id,
    provider=provider,
    sport="NCAAB",
    split_name="walk_forward_dev",
    metrics=report["candidate"],
)
```

---

## 3. Common Prediction Schema (`model_predictions`)
Every prediction emitted to `research/<provider>/predictions/<experiment_id>.parquet` MUST include:
- `game_id`, `sport`, `season`, `market_type` (`ML`/`SPREAD`/`TOTAL`/`PROP`), `side`, `line`
- `decision_cutoff_ts` (UTC), `horizon_bucket` (`opening`/`T-24h`/`T-6h`/`T-60m`/`T-15m`/`last_valid_pregame_close`)
- `features_available_at_ts` (UTC — **hard-asserted `<= decision_cutoff_ts`**)
- `raw_prob`, `calibrated_prob` (`[0, 1]`), `pred_margin_home`, `pred_total`, `uncertainty_std`
- `provider`, `model_version`, `config_hash`, `data_snapshot_hash`, `is_holdout`

---

## 4. Combining All 3 Models in `research/ensemble/`
Once `claude`, `gemini`, and `openai` emit predictions on the exact same `data_snapshot_hash` and `horizon_bucket`:
```python
from research.ensemble.blender import blend_provider_predictions
blended = blend_provider_predictions({"claude": cl_df, "gemini": gm_df, "openai": oa_df}, method="log_odds")
```
