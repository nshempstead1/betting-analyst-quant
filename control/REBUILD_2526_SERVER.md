# REBUILD-2526-01 • Server run and verification

See the [three owner assignments](REBUILD_2025_2026.md). Dispatch [8a0602cc](https://github.com/nshempstead1/betting-analyst-quant/commit/8a0602cc7afb4299186d155d8e22c24cff89a52d) requires personal confirmation from each owner. The changes below are research code tested on synthetic fixtures. They supply no evidence of a server run, model improvement or production activity.

## Evaluator • verify the sources

Use a fresh research checkout from the latest research/project-control, the lab Python environment with pandas, NumPy, PyArrow, SciPy, scikit-learn and LightGBM, and the existing isolated identities. Verify the active release ID and checksums with the source custodian. Preserve the original snapshots, file permissions and all existing reports. Work from the project root. Use new private paths for each run, set by the local evaluator. Do not commit exports, credentials, logs with private records or any game-level data.

```bash
set -eu
umask 077
export POLYMARKET_LIVE_TRADING=0 PYTHONPATH=src
git rev-parse HEAD
python3 -m unittest discover -s tests -p 'test*dlab*.py' -v
python3 -m betting_analyst.antigravity_v5.dlab_bridge
python3 -m betting_analyst.antigravity_v5.dlab_bridge --output "${PRICE_ONLY_2025:?}"
sha256sum "$PRICE_ONLY_2025"
```

The default input is the approved replay_2025_v3/prices_2025.parquet evaluation table. If missing, first verify its release and run the [evaluator steps](REPLAY_2025_RERUN.md) only in a fresh isolated location. Do not reuse the unverified earlier replay or overwrite prior evaluations. An alternate source must be explicitly passed with --source. A failed read, schema or match is a blocker. A partial export still requires a coverage report by sport. Missing independent observation remains unverified. For legitimate price research the evaluator may stage only a read-only copy of the new projection for each isolated owner. Do not grant access to the source directory.

For the **new 2026 cohort only**, supply a separate, independently matched price table using the same canonical schema. Verify game start, identity, market, side and line from the source before projection. The command below validates that table. It does not fetch missing history or grant a subscription. Use the actual extraction UTC and an approved table of ordinary historical events only. Enforce finalized status and exclude reserved events upstream. Report unavailable dates, coverage and any rights restrictions if the licensed source does not cover them.

```bash
python3 -m betting_analyst.antigravity_v5.dlab_bridge \
  --source "${APPROVED_PRICES_2026:?}" --as-of-2026 "${EXTRACTION_UTC:?}" \
  --output "${PRICE_ONLY_2026:?}"
sha256sum "$PRICE_ONLY_2026"
```

Use the [offline quota estimator](ODDS_API_2025_2026.md) on a private two-column schedule. Measure coverage gaps by bookmaker, market and UTC decision. No purchase or paid requests are authorized.

## Antigravity • repeat the original comparison before the new fit

Use the same eligible source releases for a controlled comparison, the full research package including replay_2025/timing_contract.py, and a **new** result directory. Run under the existing Antigravity research identity. Set RESEARCH_PRICE_COPY to the 2025 projection only and verify its digest.

```bash
export PYTHONPATH=src POLYMARKET_LIVE_TRADING=0
export QUANT_V5_DLAB_PRICES="${RESEARCH_PRICE_COPY:?}"
export QUANT_V5_REPLAY_OUT="${FRESH_V5_REPLAY_DIRECTORY:?}"
python3 -m betting_analyst.antigravity_v5.strategy_lab NFL NBA NHL NCAAB NCAAF
python3 -m betting_analyst.antigravity_v5.render_v5_report \
  "$QUANT_V5_REPLAY_OUT" "$QUANT_V5_REPLAY_OUT/report" "$QUANT_V5_REPLAY_OUT/research_specs"
```

Inspect dlab_audit even on a nonzero exit. Report the release IDs, accepted and matched rows, unique games, missing windows, actual independent observations, exclusions and scored windows. No frozen strategy means abstention. Scoring is recomputed on each quote using prior training samples. A prior-day decision cannot use daily game-day features. Rebuild those earlier snapshots from inputs known at the decision before attempting to validate them. Treat daily results as descriptive. Keep all original DEC-027 files unchanged.

This diagnostic is only the first step. Independently fit the 2025–26 successor from [the contract](REBUILD_2025_2026.md) in a separate workspace. Verify the shared input release across agents and test residual independence before comparing. Do not use the 2025 validator as a 2026 training pipeline.

## Claude Code • independent chronological refit

Use the existing private Claude research checkout. First verify the registered NHL repair and repeat-run test, remove the tuning overlap and archive the evidence. Record the actual date coverage of each roster, goalie, player and KenPom input. Run the chronological 2025–26 refit and the fixed end-2025 comparison in that workspace. Publish only the aggregate receipt in the Claude issue or STATUS.json. Never use another owner's model outputs or scoring code to construct features.

## Codex • establish a score baseline before adding features

Use [this research runner](https://github.com/nshempstead1/betting-analyst-quant/blob/e5d7a7422e3868120d5b5153b19ca9c304c5304b/research/openai/independent_v4/utilization/refit_2026.py) from draft PR #22, alongside refit_2025.py. In its utilization directory, run the following separately per sport. Each owner-approved history.parquet must contain pre-2025 history and the permitted 2025 and 2026 games with day, game_id, h, a, home_score and away_score. Use a fresh approved release with its expected digest and final completed day, never older live weights or sealed forecasts.

```bash
export POLYMARKET_LIVE_TRADING=0 OPENBLAS_NUM_THREADS=1
python3 -m unittest -v test_refit_2026 test_refit_2025 test_strategy_trial
python3 refit_2026.py --sport "${SPORT:?}" --history "${HISTORY:?}" \
  --release-id "${RELEASE_ID:?}" --expected-sha256 "${HISTORY_SHA256:?}" \
  --through "${FINAL_DAY_2026:?}" --out "${NEW_OUTPUT_DIR:?}"
(cd "$NEW_OUTPUT_DIR" && sha256sum --check receipt.sha256)
```

Daily expanding refits exclude the immediately preceding day from both state and fit. Report both years, monthly gaps and receipt hash. This baseline only uses scores. Complete the independent raw-feature, enhanced, market-aware and fixed end-2025 fits separately. Publish the training source and ablation evidence, including what was actually consumed during inference. Model use must be demonstrated beyond the baseline.

## What counts as completion

For each owner require a personal receipt, a training manifest for both years across all five sports, then a separate evaluation on identical games at identical quotes with confidence intervals and all abstentions. Report missing sports or periods explicitly. A research result cannot change a previous grade or establish a live deployment. An actual new model play counts once it is issued before start, irrespective of whether anyone places it.
