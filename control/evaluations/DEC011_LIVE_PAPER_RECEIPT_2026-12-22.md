# DEC-011 Live Paper Forecasting & Play Tracking Activation Receipt

- **Owner Authorization:** `DEC-011` (commit `527a19e`, auditable cutover `2026-12-22T20:22:33Z`)
- **First Live Verified Durable Write (UTC):** `2026-12-22T20:45:52Z` (before the first `21:00 UTC` game start)
- **Live Dashboard Deployment:** `deploy/prod` @ `6cb5db7` (`GET /api/paper-tracking` verified `HTTP 200`, `Live Paper` tab `id="tab-paper"` verified active on `polymarket-quant-dashboard` @ `2026-12-22T20:49:26Z`)
- **Execution Mode:** **STRICTLY PAPER-ONLY / READ-ONLY (`POLYMARKET_LIVE_TRADING=0`).** No automated order placement is authorized; owner handles all real-money wagers personally. A paper bid is never proof of a fill.
- **Evaluator-Owned Timers Installed on `seeker-02`:**
  - `/etc/cron.d/quant-v2-paper-tracking` (`2,17,32,47 * * * * root`, runs `betting_analyst.paper_tracking`, invokes Codex `tick.sh` as unprivileged `quant-lab` with `POLYMARKET_LIVE_TRADING=0` and zero secrets, ingests Claude & Antigravity, detects withdrawals, mirrors immutable copy to root-only `/opt/quant-lab-v2/prospective_holdout/paper_tracking/`).
  - `/etc/cron.d/quant-v2-blind-prospective-inference` (`5 15,21 * * * root`, keeps original `348` Codex blind pre-game forecasts + Claude `nhl_fundamental_v3.0` + Antigravity blind baselines completely separate in `/opt/quant-lab-v2/prospective_holdout/blind_predictions/`).
  - Standalone `/etc/cron.d/claude-v3-prospective` retired & archived (zero duplicate crons).

---

## 1. Per-Provider, Model & Sport Durable-Write Receipt (`2026-12-22T20:49Z`)

- **Total Forecasts Recorded (separate from plays):** `712`
- **Total DEC-011 Issued Paper Plays:** `379` (`0` timing exceptions, `0` unpriced plays, `0` missing writes)
- **Unique Exposures (deduped `(sport, market_slug, side)`):** `297` (shown separately from provider totals)
- **Idempotent Replay Check:** Verified — replaying the exact same scan produced `0` new writes and `379` duplicate skips.
- **Withdrawal Retention Check:** Unit-tested (`tests/test_paper_tracking.py`) — absent pre-game plays append a `WITHDRAWN` event in `play_events.jsonl` and remain permanently counted on original terms.
- **Preserved Pre-Cutover Archive:** `33` legacy rows across `*_paper_ledger.jsonl` preserved untouched and reported separately.

| Provider | Sport | Status | Model Version(s) | Model SHA-256 | Forecasts | Issued Plays | Timing Exc. | Unpriced | First Sched. Start (UTC) |
|---|---|---|---|---|---:|---:|---:|---:|---|
| **antigravity** | NFL | **ACTIVE** | `nfl_v6` | production config | `93` | `16` | `0` | `0` | `2026-12-25T01:15:00Z` |
| **antigravity** | NBA | **ACTIVE** | `nba_v8` | production config | `39` | `23` | `0` | `0` | `2026-12-23T00:00:00Z` |
| **antigravity** | NHL | **ACTIVE** | `nhl_v8` | production config | `63` | `15` | `0` | `0` | `2026-12-23T00:00:00Z` |
| **antigravity** | NCAAB | **ACTIVE** | `ncaab_v12` | production config | `149` | `14` | `0` | `0` | `2026-12-22T21:00:00Z` |
| **antigravity** | NCAAF | **ACTIVE** | `ncaaf_v4` | production config | `141` | `70` | `0` | `0` | `2026-12-22T22:00:00Z` |
| **antigravity** | NFL_PROPS | *NO POST-CUTOVER PLAYS YET* | `nfl_props_v4` (5 pre-cutover rows preserved) | production config | `0` | `0` | `0` | `0` | Next NFL prop slate |
| **claude** | NFL | **ACTIVE (Live Desk)** | `claude_v1` *(V3 not built)* | `eca53ee8fc81fe3d` | `16` | `15` | `0` | `0` | `2026-12-25T01:15:00Z` |
| **claude** | NBA | **ACTIVE (Live Desk)** | `claude_v2` *(V3 `EXP-004` running)* | `eca53ee8fc81fe3d` | `18` | `11` | `0` | `0` | `2026-12-23T03:30:00Z` |
| **claude** | NHL | **ACTIVE (V3 Frozen + Desk)** | `nhl_fundamental_v3.0` + `claude_v1` | `74843dea6d1e9d1f...` / `eca53ee8...` | `22` | `13` (`7` V3 + `6` Desk) | `0` | `0` | `2026-12-23T00:00:00Z` |
| **claude** | NCAAB | **ACTIVE (Live Desk)** | `claude_v2` *(V3 KenPom awaiting freeze)* | `eca53ee8fc81fe3d` | `70` | `82` | `0` | `0` | `2026-12-22T21:00:00Z` |
| **claude** | NCAAF | **ACTIVE (Live Desk)** | `claude_cfb_v1` *(V3 not built)* | `eca53ee8fc81fe3d` | `26` | `49` | `0` | `0` | `2026-12-22T22:00:00Z` |
| **codex** | NBA | **ACTIVE** | `codex_nba_informed_paper_v4.1` | `e1ceedbe612ea918...` | `3` | `4` | `0` | `0` | `2026-12-23T00:00:00Z` |
| **codex** | NHL | **ACTIVE** | `codex_nhl_informed_paper_v4.1` | `c21192e569c468e0...` | `11` | `9` | `0` | `0` | `2026-12-23T00:00:00Z` |
| **codex** | NCAAB | **ACTIVE** | `codex_ncaab_informed_paper_v4.1` | `d8fb96a51b7372c3...` | `61` | `58` | `0` | `0` | `2026-12-22T21:00:00Z` |
| **codex** | NFL | **UNAVAILABLE** | — | — | `0` | `0` | `0` | `0` | No live paper writer yet |
| **codex** | NCAAF | **UNAVAILABLE** | — | — | `0` | `0` | `0` | `0` | No live paper writer yet |

- **Codex PR #20 Verification:** `71/71` Codex issue `.receipt` files verified (`0` missing), original `348` blind forecasts preserved separately in `/opt/quant-lab-v2/prospective_holdout/blind_predictions/2026-12-22/`, evaluator tick registered every 15 minutes as unprivileged `quant-lab` with `POLYMARKET_LIVE_TRADING=0`.

---

## 2. Actual Timestamped Sample Issued-Play Records (1 Per Active Provider Track)

1. **Antigravity (`ncaaf_v4`):** `issuance_id=8c365c6fdb39...` | `NCAAF ML` `LT ML (NO)` | `displayed_price=0.28` (`bestAsk`) | `prob=0.4888` | `edge=+0.1948` | `quote_utc=2026-12-22T18:01:59Z` | `issue_utc=2026-12-22T20:45:52Z` | `scheduled_start_utc=2027-01-02T20:30:00Z` | `status=OPEN` | `flags=[]`
2. **Claude Independent V3 Frozen (`nhl_fundamental_v3.0`, SHA `74843dea...`):** `issuance_id=501b6de0128e...` | `NHL TOTAL` `Over 5.5 (YES)` | `displayed_price=0.55` (`bestAsk`) | `prob=0.612381` | `edge=+0.045181` | `quote_utc=2026-12-22T20:27:19Z` | `issue_utc=2026-12-22T20:45:52Z` | `scheduled_start_utc=2026-12-23T00:00:00Z` | `status=OPEN` | `flags=[]`
3. **Claude Live Desk (`claude_v1`):** `issuance_id=e7ebe8c1ae71...` | `NFL TOTAL` `Over 36.5 (YES)` | `displayed_price=0.52` (`bestAsk`) | `prob=0.5938` | `edge=+0.0565` | `quote_utc=2026-12-22T20:27:04Z` | `issue_utc=2026-12-22T20:28:23Z` | `scheduled_start_utc=2026-12-25T01:15:00Z` | `status=OPEN` | `flags=[]`
4. **Codex Independent V4 (`codex_ncaab_informed_paper_v4.1`, SHA `d8fb96a5...`):** `issuance_id=0a52dae375be...` | `NCAAB TOTAL` `Over` | `displayed_price=0.52` (`bestAsk`) | `prob=0.600577` | `edge=+0.060577` | `quote_utc=2026-12-22T20:44:54Z` | `issue_utc=2026-12-22T20:45:18Z` | `durable_write_utc=2026-12-22T20:45:52Z` | `scheduled_start_utc=2026-12-23T01:00:00Z` | `status=OPEN` | `flags=[]`
