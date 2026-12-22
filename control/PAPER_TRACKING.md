# Live paper tracking

Owner decision DEC-011, December 22, 2026. The timestamp of this decision commit is the auditable cutover. Preserve any earlier records and report their original timestamps separately.

## Counting rule

- Run Antigravity, Claude and Codex on upcoming games wherever each has a working model. Keep the existing selection rules. Record all forecasts separately from the subset actually designated as plays.
- Record every issued model play, including plays the owner skips, later withdrawals and losing plays. Record the first issue durably before display. Preserve the exact selection, event ID, sport, provider, model version and hash, market, side, line, source, displayed price and price type, quote time, probability, data cutoff, issue time, durable write time and scheduled start in UTC.
- Use a stable issuance ID across retries and display refreshes. Append revisions and withdrawals. Count each genuinely new recommendation once. Preserve each provider's record even when several agree. Show unique exposures separately from provider totals.
- Retain every issue, including late, unpriced and incomplete entries. Flag exceptions and reconcile totals. Only verified pre-start records qualify for the pregame scorecard. Never reconstruct missing forecasts after the fact. Grade the original terms, retain pushes and voids and keep actual personal wagers separate. A paper bid is never proof of a fill.
- No automated orders, account actions or trading service changes. Keep the evaluator and protected results isolated. Exclude scrambled trial data. Identify actual input sources and fallbacks per run, keeping licensed data private.

## BLK-007 verification

The evaluator owns scheduling. Reconcile Claude's existing NHL writer and the Codex handoff in PR #20. Preserve working writers until replacements are verified. Check the full issuance path, including dashboard plays outside scheduled forecast windows.

Publish sanitized receipts by provider, model and sport with counts for scheduled games, forecasts, issued plays, successful unique writes, missing writes, timing exceptions and unpriced plays. Include UTC write and scheduled start times, model hashes, last success, next run and errors. Distinguish a successful zero-play run from a missing run. Confirm replaying the same scan adds no duplicate and that a withdrawn play remains counted. Market collection alone does not prove forecast recording.
