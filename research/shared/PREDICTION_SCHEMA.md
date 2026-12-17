# Common prediction export v1

One row per agent, event, as-of time, market, side, line and model run. CSV names below. All probabilities in [0,1]. Use SHA-256 IDs over run identity plus event and contract. Do not mutate earlier exports.

- prediction_id, agent, model_version, git_commit, dataset_version, sport, game_id
- event_start, prediction_timestamp, data_cutoff in UTC. Historical calendar-only simulations set all three null, provide game_date, as_of_date and fit_through, and are ineligible for execution.
- market_type, side (home implied in ML v1), line (null for ML), probability, available_market_probability (null if unavailable)
- expected_margin (home minus away), expected_total, uncertainty (simulation SE of unconditional win frequency), simulations, seed

The ML ledger has one forecast per event. The JSONL sidecar uses id equal to prediction_id. Maps contain integer final-score distributions and derived contracts, with home handicap added to margin and totals graded over. Use win, loss and push separately and no_push only for conditional comparisons. Derive each additional contract ID from the parent plus market, side and canonical line. Missing start times cannot be imputed. Use event-level aggregation for multiple markets and weekly blocks for inference. Keep outcomes and retrospective prices separate.
