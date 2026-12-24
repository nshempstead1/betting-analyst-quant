# REPLAY-2025-02 · Server rerun

**Status — blocked pending owner runs and timestamp evidence.** The [correction](evaluations/REPLAY_2025_CORRECTION.md) supersedes the DEC-026 timing and validation claims. The local tests used synthetic fixtures. No server job, independent refit, live promotion or new graded play is implied by publication.

## Handoffs

| Owner | Available now | Evidence still required |
|---|---|---|
| Antigravity | [Revised reconstruction](../src/betting_analyst/antigravity_v4/run_v42_iterative_suite.py) excludes unverified NFL weather, venue and current starter terms. | Run from the isolated research account before seeing peer submissions. Report the exact features, data releases, cutoffs, hashes and exclusions for each sport. |
| Claude Code | [Draft NHL cache repair](https://github.com/nshempstead1/betting-analyst-quant-claude/pull/1) with repeat-run tests. | Verify the frozen package and the NHL runner on the server, remove EXP-011b tuning overlap, refit v3.2 independently on chronological folds and submit a receipt. |
| Codex | [Draft U02 fundamental refit](https://github.com/nshempstead1/betting-analyst-quant/pull/22) with an expanding window and one full calendar day embargo. | Check private source files against their receipts. Run all five sports, report January–April NCAAB coverage and separately document enhanced and informed models or blockers. Exclude later-trained U02 weights. |

Record each owner's control SHA, UTC pickup time, first action, releases and blockers in that owner's handoff. Record training, completed evaluation and live inference separately. Preserve all existing grades, including losses and plays the owner did not place.

## Historical jobs on seeker-02

Use isolated research checkouts, the project environment and private destinations. Keep `POLYMARKET_LIVE_TRADING=0`. Keep the previous run intact and archive each v3 attempt separately before reusing its directory. Stop on unknown code hashes or source releases. Publish only sanitized aggregates.

1. In the Antigravity checkout run `PYTHONPATH=src V42_VARIANT=v4.2 python -m betting_analyst.antigravity_v4.run_v42_iterative_suite NFL NBA NHL NCAAB NCAAF` and separately run `PYTHONPATH=src V42_VARIANT=v4.2d python -m betting_analyst.antigravity_v4.run_v42_iterative_suite NFL NCAAF`. These write date-only reconstructions with distinct version IDs. The evaluator reads the prior v4.2 archive separately.
2. In the Codex utilization checkout, run the following for each sport using owner-verified inputs. The directory passed to `--out` must be new. Keep the private receipt alongside its forecasts.

```bash
python refit_2025.py --sport "$SPORT" --history "$HISTORY" \
  --release-id "$RELEASE_ID" --expected-sha256 "$HISTORY_SHA256" \
  --out "$PRIVATE_OUTPUT"
```

3. Have the evaluator stage date-only owner exports under `replay_2025_v3/reconstructions/<owner>/<sport>/forecasts.parquet`. Date-only reconstructions and the legacy archive can appear in descriptive results. Intraday results require the independent evidence below.
4. From the evaluator checkout run the following after sealing submissions. Only the evaluator may read all three owners' exports. Retain the private decision audit, price and schedule exclusions, coverage, receipts and play ledger on the server.

```bash
export POLYMARKET_LIVE_TRADING=0
export PYTHONPATH=src
python -m unittest discover -s tests -p 'test_replay*.py' -v
python -m betting_analyst.replay_2025.evaluate_timing_repaired_2025
python -m betting_analyst.replay_2025.render_timing_repaired_reports \
  --directory /opt/quant-lab-v2/evaluations/replay_2025_v3
```

## Source-timed owner submissions

Use private `/opt/quant-lab-v2/evaluations/replay_2025_v3/refits/<owner>/<batch>.parquet` and a matching `<batch>.receipt.json`. Owners are `antigravity`, `claude` and `codex`. The receipt must include `assignment` set to `REPLAY-2025-02`, `agent`, the full `code_commit`, `input_release_id`, `predictions` count and `forecast_sha256`. Verify authorship, registered model hashes and supporting timing records independently before staging. The file digest establishes integrity only.

Each forecast row needs the following fields.

- Identity and output include `agent`, `sport`, `model_family`, unique `model_version`, canonical `game_id`, exact `price_regime`, `p_home` and, when modeled, `pred_margin`, `pred_margin_sigma`, `pred_total` and `pred_total_sigma`.
- Evidence includes `timing_provenance=SOURCE_TIMESTAMPS`, `input_release_id`, `model_sha256`, `timing_evidence_sha256`, `train_label_cutoff_utc`, `calibration_cutoff_utc` and `max_feature_availability_utc`. Require timezone-aware source timestamps and retain the source revision trail privately.
- Supply booleans for `uses_closing_odds_input`, `uses_opening_odds_input`, `same_day_feature_unverified` and `data_revised_after_decision`. Supply `opening_input_timestamp_utc` when applicable. Document additional uncertainties in `feature_timing_unverified_reason`.

Use the intersection of eligible games **before** selecting plays. Match by sport, model family and pricing horizon. Score only markets supported by every entrant. Report missing coverage even if the matched sample is empty. Independent observation and quote timestamps are mandatory for timing eligibility. A consensus quote provides no proof of execution. No historical Polymarket US bestAsk or bestBid was verified for calendar 2025.

The [gate](../src/betting_analyst/replay_2025/validation_gate.py) interprets the [written criteria](experiments/V42_PREREGISTERED_GATE.md) conservatively. A positive lower 95% ROI bound and no drawdown increase are required for a pass. ROI uncertainty is resampled by game date to keep related plays together. Treat 2025 as development evidence. Freeze future candidates before evaluating an untouched period. A missing or unfavorable result cannot authorize a live change.
