# Proposed common research contract v1

Use the existing Quant Lab data store. Keep snapshots immutable and reference them by SHA-256 with provider, revision, license and event-ID crosswalk. No raw data in Git.

Calendar replay uses strictly earlier calendar dates. Batch all games sharing a date before updating state. For timestamped tests require source publication and first observation no later than the cutoff, cutoff no later than prediction, and prediction strictly before event start, all UTC. Revisions get new IDs. Date-only data cannot enter a timed or executable test. Freeze training IDs, evaluation IDs, folds, model hashes, clock convention, settlement rules and exclusions before comparison. Reserve future holdout hashes separately with evaluator-only access. Refit transformations inside training blocks. Purge overlapping labels and unsettled games.

A quote requires venue, observed time, market ID, event ID, outcome, exact line and unit, OT rule, void rule, best bid and ask, sizes, depth, fee schedule and tick. Record both sides. For paired decimal odds normalize inverse prices by their sum and store the devig method. Use a median across eligible books at a common cutoff. Retain stale and missing flags. Never backfill an earlier bucket from closing quotes.
