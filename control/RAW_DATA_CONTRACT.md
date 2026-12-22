# Data contract and acceptance tests · v1

**Proposed implementation specification** for the [raw data plan](RAW_DATA_PLAN.md). This describes required behavior, not deployed services. Extend the [evaluation contract](EVALUATION_CONTRACT.md) without changing its existing export format.

## From source observation to score

1. **Capture** permitted source payloads privately, with request parameters stripped of credentials. Record provider, endpoint, league, season, retrieval time, source revision and content digest. Honor access and retention terms. If storage is restricted, record only permitted provenance and the reproducibility limitation.
2. **Normalize** into separate versioned tables, partitioned by sport, season and source. Use stable internal IDs with a source ID crosswalk. Keep original units, coordinates, time zone, home designation, period and clock direction. Store converted values separately. Quarantine ambiguous mappings.
3. **Reconcile** against official schedules and final box scores. Account separately for canceled, rescheduled, suspended and postponed games. A reschedule updates the known start history without silently creating a second game.
4. **Publish** a validated, read-only snapshot for researchers. Write to staging first, verify counts and checksums, then switch the active manifest atomically. Reprocessing identical inputs must produce the same logical rows. Keep the last good manifest for rollback.
5. **Forecast** from eligible facts only. Freeze the prediction before joining evaluation labels or later quotes. Preserve source lineage, including any fallback, in a private sidecar keyed by forecast ID.
6. **Grade** official plays independently of personal wagering. Follow [DEC-011](PAPER_TRACKING.md). Preserve every issuance including exceptions and withdrawals.

## Minimum records

| Record | Identity and required facts |
|---|---|
| Source observation | Provider, source record ID, payload hash, schema version, event time, publication time if known, first observed time, revision ID, superseded ID, rights class |
| Entity map | Sport, source, source team/player/venue ID, canonical ID, valid interval, resolution method, review status |
| Game | Game ID, season convention, home and away IDs, venue, neutral flag, scheduled start history, actual start if known, status, regulation and final scores in the outcome table |
| Play or shot | Game ID, source play ID, sequence and revision, period, clock, team, participants and roles, event type, result, score state before play, available location and strength context |
| Player appearance | Game, team, player, role, stint boundaries, minutes or seconds, starter and participation status. Distinguish DNP, zero and unknown |
| Availability update | Player, team, applicable game, source status, normalized status, publication and first observed times. Preserve projected, confirmed and actual appearances separately |
| Market observation | Event, venue/book, market and settlement rules, side, exact line, odds format, price, depth if available, source quote time, local observation time |
| Feature snapshot | Snapshot ID, feature code revision, input observation IDs or manifest, forecast cutoff, latest availability, source class, missingness and fallback reason |
| Release manifest | Dataset ID, source, partition, schema, adapter commit, capture window, date range, expected and observed game counts, duplicates, unmatched IDs, null rates, quarantines, checksums, rights, status and prior release ID |

## Clocks and leakage

Persist timezone-aware UTC timestamps. Event time answers when a play happened. Publication time answers when the provider released it. First observed time answers when our system actually received it. Preserve every correction as a new observation. For prospective use, require observation by the cutoff and reject a known later publication. Unknown publication time stays unknown. Never derive availability from the final game date.

For a historical replay, use the latest eligible revision as of the cutoff. If contemporaneous evidence is absent, label the run HISTORICALLY_RECONSTRUCTED and state the lag assumption. Do not infer a pregame goalie announcement from a final starter flag. Use earlier whole dates for fitting and current-game labels only for later grading. Keep the evaluator's protected tape inaccessible to researchers.

Example fixture, all times UTC. A goalie is projected at 17:00, confirmed by the source at 18:05 and first observed at 18:07. A forecast at 18:06 must still use the projection. A forecast at 18:08 can use the confirmation. A correction at 19:00 cannot change either saved forecast.

## Required checks before accepting a dataset or model

| ID | Test | Pass condition |
|---|---|---|
| T01 | Retry a page, overlap two downloads and interrupt one partition | Replay is idempotent, unmatched rows are counted, prior release remains readable |
| T02 | Include a doubleheader, renamed team, transfer and postponed game | Correct IDs and as-of roster, ambiguous rows isolated, no silent merges |
| T03 | Replay scoring from event order, including overtime and corrections | Final totals reconcile to source box or mismatch is quarantined with reason |
| T04 | Insert future results and late revisions, rerun fixed-seed forecasts | Earlier eligible features unchanged and prediction differences at most 1e-12 |
| T05 | Inject sportsbook fields, vendor ratings, trial records and future labels into a fundamental input | Dependency checks reject contaminated inputs even through cached features or model targets |
| T06 | Remove one provider's price or team mapping | Report lost coverage and compare on identical events, sides, lines and horizons. No fabricated zero values |
| T07 | Request same-day KenPom, a final field and an external fallback | Prior-day archive only, retrospective fields excluded, true source reported. Never expose licensed rows or derived outputs publicly |
| T08 | Simulate delayed quotes, late durable writes and repeat scans | Preserve original issue, flag timing failures, no duplicate on retry. Report quote age and enforce the declared freshness policy |
| T09 | Grade a skipped play, withdrawal, push, void, loss and corrected result twice | Original terms and one effective grade per issue, auditable corrections, no dependence on personal execution |
| T10 | Replay a season from the pinned release | Same eligible-game list, declared exclusions, model hash or documented numerical tolerance and independently reproducible metrics |

## Sport-specific reconciliation

- **NCAAB and NBA** — reconcile team points and minutes including overtime. Track technical free throws, offensive rebounds and period ends when reconstructing possessions. Flag unknown five-player lineups instead of guessing.
- **NHL** — reconcile shots on goal by team. Separate misses, blocks, saved shots, goals, shootouts and empty nets. Check rink direction, skater counts and goalie identity at shot time. Keep supplier xG out of own-shot-model inputs.
- **NFL and NCAAF** — verify drive boundaries, direction of possession, nullified plays, penalties, special teams and scoring. Keep in-game win probabilities and vendor expected points separate from raw down, distance and field position.

## Live acceptance evidence

For each provider and sport reconcile scheduled games, eligible games, forecasts, official issues, first durable writes, unmatched IDs, stale inputs, missing prices and settlements. Keep forecasts and plays distinct. Record quote time and price side (YES ask or one minus the YES bid for NO where applicable). Require actual persistence before scheduled start for verified pregame inclusion. A later write carrying an earlier issue time remains in the official record with a timing flag.

Never overwrite a losing or withdrawn play. Grade at the original terms. Missing closing prices stay unavailable. Report distinct exposures separately from provider totals. Verify grading using real completed fixtures and evidence of scheduled runs before calling the workflow operational.
