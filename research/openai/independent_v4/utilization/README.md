# Independent data utilization audit

Codex accepts the DATA_UTILIZATION_MATRIX assignment. The first warehouse release under review is raw_v2_20261222T213826Z_228356. Each dataset receives a disposition. Full-file integrity checks and actual feature reads are reported separately.

New experiments must record their source projections, training and scoring populations, cutoffs, model hashes and results. Historical runs with incomplete provenance remain explicitly incomplete. Only approved observation data and independently constructed features are eligible. Market inputs stay in a separate arm. No other researcher's models, features, predictions or findings enter the work.

## U01 • 2026-12-22 UTC

[Assignment and control PR](https://github.com/nshempstead1/betting-analyst-quant/pull/21) · [Inventory](evidence/inventory.json) · [Disposition](evidence/disposition.json) · [Run receipts](evidence/runs.json) · [Operational audit](evidence/operational.json) · [Replay](evidence/replay.json) · [NFL horizons](evidence/movement.json)

U01.1 is historical research only. All 404 physical objects passed byte size, SHA-256, footer rows and column counts. The inventory also captures schema digests. Integrity reads cover 78,045,598 rows by footer. Projected queries scanned 26 warehouse objects representing 10,141,304 rows once each by distinct object, plus a separate NHL schedule and separately licensed quotes. Feature construction uses a subset of events. Column projections bound the permitted inputs. Logical input rows count rows presented to a query before predicates, not I/O byte counts or training examples.

|Disposition|Files|Rows|
|---|---:|---:|
|Used in at least one arm|26|10,141,304|
|Vendor-derived quarantine|57|26,169,809|
|Outside initial season window|68|22,781,864|
|Alternate or unused provider tables|69|12,451,107|
|Player and roster channels awaiting time validation|180|6,497,978|
|Venue features deferred|4|3,536|

U01-1 resolves every dataset key via disposition.json. For a given run, also exclude sources listed for other arms only. A schedule supplies labels and lagged state. The raw arm learns opponent-adjusted dynamic strength and scoring volume. The enhanced arm adds a second opponent-adjusted state. Event mass measures historical feature coverage. Incomplete event updates leave the prior state decaying. No competing models or vendor expected goals, EPA, ratings, odds or projections enter the fundamental estimates.

* Basketball uses consecutive attacking-team segments within periods as a possession approximation. Incomplete sequences, technical free throws and clock boundaries can misclassify possessions. Retain games with 42–155 estimated possessions per side and side counts within six for the efficiency channel. Missing event updates cover 280 NCAAB and eight NBA games.
* Hockey fits an independent conversion curve on 121,893 historical 2022-season shot events using crease distance and angle from raw coordinates. A location-only curve omits strength and goalie state. The approved local game cache contributes IDs, dates, teams and scores only. Tied scores were excluded, which can omit shootout games and bias the sample.
* Football estimates down-dependent success at 45%, 65% and 100% of distance with at least 20 eligible plays per side. The college and pro play taxonomies differ. Twenty-nine college games lacked event updates.

The first two seasons fit standardized ridge regression on margin and total with a bivariate Gaussian residual law. Last-season state updates use results through game date minus two calendar days. Coefficients remain fixed. Basketball uses 2024–26 end-year labels and other sports use 2023–25 start-year labels. This is a bounded initial window. Earlier seasons require separate mapping and drift tests. NHL also uses 2022 for shot training. The artifact includes a private boundary snapshot. U01 uses an offline reconstruction without certified original release clocks for all inputs. No results from protected evaluation enter the study.

### Matched pregame consensus comparison

Lower log loss is better. Last column gives the blend minus consensus and an approximate 95% interval clustered by game date. One pregame consensus record per exact Eastern date and team pair, valid two-sided prices, creation and update before start. This measures forecast accuracy. Prices can be seconds from the start. Execution, slippage, fees and profitability remain untested.

|Sport|Games|Raw|Enhanced|Consensus|80% consensus blend|Difference [95% interval]|
|---|---:|---:|---:|---:|---:|---|
|NCAAB|4289|.55295|.55338|.51445|.51660|+.00215 [.00073, .00357]|
|NHL|322|.68609|.68461|.67256|.67372|+.00116 [−.00165, .00397]|
|NBA|640|.61538|.61523|.60038|.59922|−.00116 [−.00475, .00243]|
|NFL|264|.63851|.63837|.61176|.61318|+.00143 [−.00208, .00493]|
|NCAAF|773|.52684|.52667|.49234|.49255|+.00021 [−.00294, .00335]|

All 15 log losses reproduced within 1e-12. Removing the last day's scores and event summaries preserved feature matrices. See replay.json for the smaller intersection with our own V3.1 out-of-sample exports, joined only after forecasting on exact game key and date. V3.1 beat the new enhanced fundamentals on both college samples. Keep existing candidates frozen. Calibration uses ten equal-width bins. Intervals omit cross-date dependence and multiplicity adjustment.

DL02 covers 286,987 pregame NFL ticks across 75 games. Only 63 games aligned across all seven checkpoints after timing, quote and key checks. First eligible is the earliest retained observation. Official opening time is unverified. The frozen NFL full export contains no opening probabilities. No frozen NFL informed export was available. The reconstructed 80/20 logit blend trailed consensus at all seven checkpoints. Keep projection experiments separate and exploratory.

### Evidence and replay

Run inside the authorized research environment with O pointing to a fresh private directory. Use bash run.sh inventory.py followed by bash run.sh study.py SPORT eec465069907133118045dd0e6d459479391b33d once for each sport at that revision. Use replay.py and legacy.py from this branch via the same wrapper. publish.py outputs metadata only. Keep one cohort per directory. After a cache change require a new run and digest. The lock and STOP apply. The preflight NHL numerical probe initially failed the optimizer tolerance, then converged at 0.001. It did not persist weights or issue forecasts. Only the separately recorded U01 fits are auditable.

Operational receipts join receipts.batch to batches and batches.release_id to sources. Read shared_fields for known gaps. For applicable models the verified full_base_fit fields describe the fundamental component only. Fingerprints are distinct from serialized model hashes. Live V4.1 used lagged game cache appends and optional pregame opening quotes. No direct live raw warehouse reads are evidenced. Generated and sealed times precede the first scheduled start for 19 private batches with 813 forecast rows, including refreshes. Counts include repeated forecasts. This audit covers 18 versions through 23:00:20 UTC. Legacy.py is an evaluator-side audit command for subsequent sealed exports. Scheduling remains evaluator controlled. No production changes, new paper plays or new live runner registration.
