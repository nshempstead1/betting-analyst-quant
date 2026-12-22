# Antigravity handoff • private pregame research export 1

December 22, 2026, Eastern slate. All clocks below are UTC. [Sanitized evidence](evidence.json) contains each version and SHA-256, counts by scheduled start, generation and durable write times, and batch and receipt digests. The first run used only public schedules, explicitly labeled openers and independent development artifacts. No outcomes for forecast games, licensed features, order books, plays or orders. Neither bestAsk nor bestBid was queried. No performance claim.

|Sport|Mapped / upcoming|Opening ML|Model-game rows|Generated UTC Dec 22|First scheduled UTC|Compute + write|
|---|---:|---:|---:|---|---|---:|
|NHL|11/11|11|55|20:25:34.717|Dec 23 00:00|1.93 s|
|NBA|3/3|3|12|20:25:37.658|Dec 23 00:00|1.68 s|
|NCAAB|61/64|53|281|20:25:50.952|Dec 22 21:00|12.04 s|

Three college fixtures failed the schedule/mapping filters. Eight mapped games lacked accepted opening ML. Coverage is relative to pregame events observed at capture, excluding earlier starts. The 348 rows include 209 conditional spread and 209 conditional total estimates. The earliest remaining lead after persistence was 34m09s. This is a private research receipt. Central admission, immutable retention and daily scheduling require Antigravity confirmation in [#20](https://github.com/nshempstead1/betting-analyst-quant/pull/20).

## Evaluator invocation

Run from the authorized quant-lab account on seeker-02. The date argument is the Eastern slate date. Call once per sport before the earliest tip or puck drop. The runner acquires the serial lock for inference. Avoid holding it in the caller. Allow several minutes for network and lock contention. The command defaults to today's slate and rechecks existing records without replacing forecasts.

```bash
set -eu
L=/opt/quant-lab-v2
R=$L/data/artifacts/openai-independent-v4
D=$(TZ=America/New_York date +%F)
for S in NHL NBA NCAAB; do
  env -i HOME="$R" PATH="$L/venv/bin:/usr/bin:/bin" bash "$R/forecast/code/daily.sh" "$S" "$D"
done
```

The runner may instead supply the strict input below and invoke the same command with networking disabled. Direct offline entry point from forecast/code with the same clean environment is `bash run.sh predict.py NHL 2026-12-23` for a new supplied slate. Use `bash run.sh verify.py 2026-12-22 NHL NBA NCAAB` for the sealed research run. Only the verifier's aggregate JSON goes to stdout in daily mode. Exit 3 means no eligible slate. Other failures require inspection. A partial write cannot be overwritten automatically. Never backfill a late prediction or adjust a recorded timestamp.

### Data contract

Private directory `$R/forecast/data/SPORT-YYYY-MM-DD/`. Input slate.json is a nonempty array with exactly these keys per scheduled game.

```text
game_id (string), game_date (Eastern YYYY-MM-DD), season (integer),
home_team, away_team (development names), neutral_site (0/1),
scheduled_start_utc, observed_utc (UTC ISO 8601),
open_p_home (two-sided de-vigged probability or null),
open_spread_home (signed home handicap or null), open_total (number or null)
```

Use a trusted schedule with pregame state and a trusted observation clock. Public capture uses ESPN scoreboards, NCAAB group 50, NHL schedule ID and time cross-check, ESPN NBA IDs and season-prefixed ESPN college IDs. Only provider 100 open fields are used. Normalize implied probabilities by their sum within [0.98,1.20]. Observation time is when the response was available locally. It does not certify the sportsbook's original posting time. The evaluator must approve book, canonical IDs, schedule changes and quote timestamp policy or supply its own slate. Do not treat these prices as executable.

Output predictions.csv has one row per game and version. Split by model_version for the central v2 contract. All clocks UTC. Numeric fields are decimal, missing fields empty.

```text
game_id,game_date,season,home_team,away_team,neutral_site,home_score,away_score,actual_margin,actual_total,home_win,provider,model_version,train_cutoff_date,p_home,pred_margin,pred_total,pred_margin_sd,pred_total_sd,p_home_cover,p_over,open_p_home,open_spread_home,open_total,close_p_home,close_spread_home,close_total,scheduled_start_utc,prediction_utc,feature_availability_utc,data_cutoff_utc,quote_utc,model_sha256,spread_push,total_push
```

Outcomes and closes are always blank. Feature and data clocks use snapshot observation, as does quote_utc when any opener is supplied. Missing clocks or market coverage require eligibility review. p_home includes overtime. Cover and over condition on no push. Save and fsync the private CSV before creating receipt.json. Hard links prevent replacement on retry. A separate verifier checks timestamps, filesystem times, hashes, completeness, uniqueness and missing labels. Owner read-only files can still be removed by an administrator. Antigravity must independently ingest, timestamp, deduplicate by sport/game/version, archive and return a receipt before start. Preserve the snapshot hash and record schedule changes separately.

### Version boundary

- Frozen V3.1 source 5d890dc2b580d20493bb8055b1928817efec812e, release 3078182c56ee5324a7dcc5ce5d6956a1f6fecb08. All 15 original package files reverified unchanged. [Pins](pins.json) identify code, development data, folds, terminal law and gate inputs by sport. Each model hash commits to the exact version and complete sport bundle via sorted JSON plus newline. [Adapter checksums](SHA256SUMS) additionally pin the capture and verification tools. The initial run recorded hashes before and after inference. Pins were then locked and checked on replay.
- V3.1 full uses the last historical outer fit, calibration and integer score law. The lagged graph advances through December 14 only. Last-fold full probabilities reproduced within 1e-12 on all three sports. Informed uses 80% opening / 20% full log odds. Residual applies the frozen algorithm with coefficients fit to available historical out-of-fold observations. Both require an opener. These are new prospective extrapolations of frozen algorithms. Obtain evaluator approval for terminal state, clock and residual policy before counting them under frozen IDs. The tracker lists only NHL V3.1 for blind registration.
- V4 research ML only. NHL five-on-five uses the pinned development coefficient and prior xG state. Each gate uses prior-only opening residual calibration, uncertainty and disagreement. NCAAB uses the independent OpenAIKalmanNCAAB prediction interface, also exported standalone under its own shadow ID. This is separate from the frozen sequential historical trace. KP01 stays historical and private. No KenPom dependency or feature substitution.
- Python 3.12.3, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, lab venv. Requires the private V3 development tables, folds, prior out-of-fold predictions and openers, score law, legacy Kalman source and V4 gate tables listed in pins. Past scores, NHL xG, five-on-five xG and shots, basketball pace, college conference and neutral venue enter history. No future box scores. Single-date inference only. A clean replay reproduced every non-clock field across all rows. Negative tests rejected duplicates, score fields, late starts, future observation and overwrites.
- State is stale after December 14. The evaluator must decide whether to keep fixed inputs or version a separate authorized rolling state. No automatic updates, multi-date rescore, football adapter, KenPom live channel, deployment, scheduling service or trading. Research tier pending evaluator acceptance.
