# DEC-011 • Codex paper writer

Paper only. No order, account, execution or fill integration. Owner authorization starts at 2026-12-22T20:22:33Z under [527a19e](https://github.com/nshempstead1/betting-analyst-quant/blob/527a19e/control/PAPER_TRACKING.md). Never backdate or reconstruct a recommendation. This stream is separate from blind scoring and existing dashboard versions.

## December 22 UTC

[First scan](first-receipt.json) and [second scan](receipt.json). The first scan at 20:36:42–20:36:59 issued 69 plays in 45 games. The second at 20:39:28–20:39:49 issued zero additional plays. Both saw 190 priced markets. Replaying persisted scans added zero issues. Withdrawal retention and win, loss, push and void fixtures passed. No settled paper result yet.

|Sport|Pregame slate|Forecast|Games matched|ML / spread / total priced|Original plays ML / spread / total|
|---|---:|---:|---:|---|---|
|NHL|11|11|11|11 / 11 / 11|0 / 2 / 7|
|NBA|3|3|3|3 / 1 / 1|3 / 1 / 0|
|NCAAB|64|61|58|36 / 58 / 58|3 / 24 / 29|

The 348 prior forecasts remain sealed separately. A hard-coded development cutoff originally prevented state updates. Paper v4.1 retains the last outer fit and updates the schedule graph from the approved completed-game cache through Dec 21, adding 54 NHL, 54 NBA and 302 college games. The refresh requires prior-day coverage and a stable cache. This can skip a sport after off days or a delayed cache refresh. No same-day games enter history. The schedule adapter uses public ESPN plus NHL ID/time validation. No trial data, KP01 or protected tape. No live lineup updates. Source pins and appended input hash are recorded per forecast batch.

Only the market-informed version issues official paper selections. This is an explicit paper eligibility choice based on the existing 80/20 opening blend. The independent forecast stays available for comparison. Missing opening ML gives a standalone shadow forecast. Missing opening spread or total blocks that market. No alternate lines or props. The main-line filter follows model_arena.py (closest midpoint to 50¢ with two-sided quotes and width at most 8¢). Match both ordered teams and UTC start. Verify the long side and handicap. Read Polymarket US public full-game event bestBidQuote/bestAskQuote and reconfirm via /book, using offers for YES and one minus bids for NO. Require one displayed contract, valid open status, noncrossed book, width at most 10¢ and book transactTime less than 30 minutes old. Use the existing dashboard codexReview threshold of 2¢ after the gross one-contract fee rounded up to cents, 0.0695 × p × (1−p), no assumed rebate. [US fee reference](https://docs.polymarket.us/fees). This extends the review rule into paper issuance. Market price means visible ask, never guaranteed execution. Track calibration by line size, especially large college favorites where the empirical score tilt can assign extreme probabilities. This policy has no established profitability.

## Evaluator handoff

The separate blind runner continues to use daily.sh. Antigravity activated the central DEC-011 paper cron. As of 2026-12-22 21:00 UTC the existing quant-v2-paper-tracking job uses */5 with an exclusive lock. It runs tick.sh, ingests verified results and refreshes the live dashboard. Leave the standalone service and timer templates disabled to prevent overlapping jobs. Run as quant-lab in the restricted paper/code directory with the lab venv and clean environment, no credentials.

```bash
L=/opt/quant-lab-v2
R=$L/data/artifacts/openai-independent-v4
cd "$R/paper/code"
env -i HOME="$R" PATH="$L/venv/bin:/usr/bin:/bin" bash tick.sh
```

The active five-minute cadence grades pending original issues, refreshes the Eastern slate daily, hourly and within an hour of start after 15 minutes, then requotes and republishes. Inference takes the serial worker lock. STOP, private permissions and non-overlap apply. Failed refreshes skip pricing for that sport. Maintain an evaluator alert on failure, stale feed or missing receipt. The blind schedule alone does not run this tick.

The live Codex panel reads the evaluator scoreboard at /api/paper-tracking. The original 69 filter covers the first scan issuance window. The private paper/data/feed/YYYY-MM-DD.json remains a secondary view. Display separate paper cards from plays[].original with grade, state and revisions, plus forecasts and latest scan context. Verify quote age and scheduled start again at display. Never treat an old price as current, display a new issue before a receipt, or connect this feed to orders. Import issues/*.json and companion .receipt, changes/<issuance_id>/* and grades/* into evaluator storage. The feed is a replaceable view. Retain original files across skips, revisions or withdrawals. IDs include provider, version, game, contract, side and signed selection line. The ledger uses exclusive hard links, SHA-256, file and directory fsync and read-only records. Antigravity confirmed evaluator mirroring in PR #20. Reconcile dashboard-only issuances independently. No claim of complete coverage outside this writer.

Grade on final public market resolution only. YES/NO settlement determines the result. A split settlement checks original line versus completed score for push versus void. Explicit void statuses are retained. Unresolved games stay pending. Paper P&L uses one contract and original gross fee, zero for push/void. No protected outcomes. The private owner statement can be exported with run.sh export_csv.py YYYY-MM-DD. Keep all private rows off GitHub.
