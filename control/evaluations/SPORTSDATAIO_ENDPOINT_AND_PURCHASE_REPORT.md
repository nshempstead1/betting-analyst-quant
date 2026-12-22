# SportsDataIO 5-Sport Read-Only Assessment & Purchasing Recommendation

- **Probed UTC:** `2026-12-22T20:20:12Z` – `2026-12-22T20:25:04Z` (read-only on `seeker-02`)
- **Credentials & Isolation:** Trial key stored in `/etc/polymarket-quant-sportsdataio.env` (`0600 root:root`, `quant-lab` DENIED). All trial probe outputs quarantined in `/opt/quant-lab-v2/data/sportsdataio_trial/` (`0700 root:root`). Zero Odds API credits consumed (`1` credit preserved). Zero purchases made.
- **Hard Guardrail Implemented:** `src/betting_analyst/sportsdataio_isolated.py` (`5/5` unit tests passing in `tests/test_sportsdataio_isolated.py`) enforces provenance gating (`SPORTSDATAIO_TRIAL_SCRAMBLED_QUARANTINED` vs `SPORTSDATAIO_REPLAY_UNSCRAMBLED_DEV` vs `SPORTSDATAIO_DISCOVERY_LAB_PERSONAL`) and blocks any scrambled trial data from entering training, backtesting, production, or prospective holdout datasets.

---

## 1. Executive Verdict: Verified API Behavior vs Vendor Documentation

> **Distinction enforced throughout:** Items marked **VERIFIED** were directly observed via live `HTTP` responses on `2026-12-22`. Items marked **VENDOR DOCS / EXTERNAL REPORTING** come from SportsDataIO public documentation or 2026 third-party comparisons and have **not** been tested on a paid commercial key.

### 1.1 Empirical Scrambling Proof (VERIFIED — Trial Key MUST Stay Quarantined)
Comparing `2026-12-21` Trial API outputs against our verified real game caches proves that **every numeric stat, score, odds line, betting split, sportsbook name, and injury status on the Free Trial is actively scrambled**:

| Sport | Matchup (`2026-12-21`) | SportsDataIO Trial Output (VERIFIED) | Real Verified Score | Observed Scrambling |
|---|---|---|---|---|
| **NHL** | `STL @ FLA` | `11–8`, spread `-1.9`, O/U `10.5` | `7–5` | Scores/totals scaled `~1.6x` |
| **NHL** | `CBJ @ PHI` | `6–5` (F/OT), O/U `8.9` | `4–3` | Scores/totals scaled `~1.5x` |
| **NHL** | `UTA @ VAN` | `2–8`, O/U `10.5` | `1–5` | Scores/totals scaled `~1.6x` |
| **NCAAB** | `Jax St @ Wichita St` | `96–95`, O/U `174.1` | `80–79` | Scores/totals scaled `~1.2x` |
| **NCAAB** | `UNC Asheville @ UAB` | `66–78`, O/U `178.9` | `55–65` | Scores/totals scaled `~1.2x` |
| **All 5 Sports** | `ActiveSportsbooks` | All `17` books named `"Scrambled"` | Named books | Sportsbook names replaced |
| **All 5 Sports** | `BettingSplitsByGameId` | `BetPercentage: 126`, `MoneyPercentage: 136` | `0–100%` | Percentages scaled past `100%` |
| **NFL / NBA / CBB** | `Injuries` / `StartingLineups` | `Status: "Scrambled"`, `BodyPart: "Scrambled"`, `LineupStatus: "Scrambled"` | Real status | Categorical injury fields scrambled |
| **NHL** | `StartingGoaltendersByDate` | `TOR` paired with `Sergei Bobrovsky`, `Jersey: 104` | Real roster | Goalie-team pairing & jersey scrambled |

**What IS unscrambled on Trial (VERIFIED):** Schedule `GameID`/`DateTimeUTC`, team identifiers, second-level line-movement timestamp sequences (`Created`/`Updated`), and `RotoBaller` `News` text + `Updated` timestamps (e.g., `"Stephen Curry Questionable vs. Mavericks"` at `2026-12-22T08:24:18` ET). Despite this, **100% of trial files remain quarantined (`0700 root:root`)** and strictly blocked from modeling.

### 1.2 Timestamp Semantics (VERIFIED + VENDOR DOCS)
- **Critical Timezone Gotcha:** SportsDataIO `DateTime`, `Created`, `Updated`, and `LastSeen` fields are **naive US Eastern Time (`America/New_York`)**, NOT UTC (`DateTimeUTC` is only present on select `Games`/`Scores` endpoints). Confirmed both in official SportsDataIO Data Dictionaries and in live payloads (`DateTime: "2026-12-22T19:00:00"` alongside `DateTimeUTC: "2026-12-23T00:00:00"`). `sportsdataio_isolated.py` converts all Eastern timestamps to explicit UTC ISO-8601 (`...Z`) with DST handling.
- **Line Movement Timestamp Granularity (VERIFIED):** `GameOddsLineMovement` returns **second-level** pregame timestamps (`OddType: "pregame"`), spanning opening through final pregame ticks (`104–209` distinct timestamps per game; e.g., CFB `Hawaii @ Stanford` from `2026-05-31T22:41:21` ET to `2026-08-29T18:59:38` ET — 22 seconds before kickoff; NBA `2025-11-15` game from `2025-11-14T20:49:09` ET to `2025-11-15T16:59:56` ET — 4 seconds before tipoff).
- **Critical Availability Timestamp Gap (VERIFIED):** `NHL StartingGoaltendersByDate` includes `Confirmed: true/false` per goalie, **but NO `ConfirmedTimestamp` or `Updated` field on the goalie record** — meaning historical queries tell you *who started*, NOT *when* the starter was announced before puck drop. Similarly, `NBA StartingLineupsByDate` has `Confirmed: true/false` per player with **no per-player announcement timestamp**. Only polling prospectively (which our free collector already does every 15 minutes) establishes true announcement timing.

### 1.3 Historical Season Depth on Trial (VERIFIED)
- **NFL & NCAAF:** `2025` & `2026` return `HTTP 200`; `2024` and `2023` return **`HTTP 401 Unauthorized Season`**.
- **NBA, NHL, NCAAB:** `2024–25`, `2025–26`, `2026–27` return `HTTP 200`; `2023–24` and `2022–23` return **`HTTP 401 Unauthorized Season`**.
- **Vendor Docs (not yet verified on paid key):** SportsDataIO commercial Historical Odds documentation states coverage from `2019` onward for game lines and `2020` onward for props/futures, available via API or S3 bulk delivery under a commercial contract.

---

## 2. Five-Sport Endpoint Assessment Matrix (VERIFIED Live Probe)

| Category | NFL | NBA | NHL | NCAAB (CBB) | NCAAF (CFB) | Timestamp Semantics | Scrambled on Trial? | Duplicates Existing Free/Paid? | Incremental Predictive Value | Recommended Experiment |
|---|---|---|---|---|---|---|---|---|---|---|
| **Injuries & Status Updates** | `HTTP 200` (`520` cur, `448` hist25; `BodyPart`, `Status`, `Practice`, `PracticeDescription`, `Updated`) | `HTTP 200` (`112` injured; `InjuryStartDate`, `Updated`) | `HTTP 200` (`112` injured; `InjuryStartDate`) | `HTTP 200` (`181` injured; `InjuryStartDate`, `InjuryStatus`) | `HTTP 200` (`632` injured; `Created`, `Updated`, `InjuryStartDate`) | `Updated` in ET; NFL has weekly snapshots, **no full intra-day history log** | **YES** (`"Scrambled"`) | Partially: we already collect free ESPN/NFL/NBA/NHL injuries prospectively (`prospective_collector.py`) + `nflverse` historical injuries | **High for NCAAB/NCAAF** (standardized injury table vs sparse ESPN); **Medium for NBA/NFL** (single-schema normalization) | Test unscrambled `2025–26` Discovery Lab Free Tier NBA/NCAAB/NFL injury impact vs fundamental models |
| **Projected & Confirmed Lineups / NHL Goalies** | `DepthCharts` `HTTP 200` (`32` teams) | `StartingLineupsByDate` `HTTP 200` (`cur`, `yday`, `hist25`; `Starting`, `Confirmed`, `LineupStatus`) + `DepthCharts` `HTTP 200` | `StartingGoaltendersByDate` `HTTP 200` (`cur`, `yday`, `hist25`; `Confirmed`); `StartingLineups`/`DepthCharts` **`404`** | **`404`** (not offered) | **`404`** (not offered) | **No confirmation timestamp** on NHL goalies or NBA lineups (only game `DateTime`) | **YES** (NBA `LineupStatus`, NHL goalie pairings) | Partially: free prospective collector already captures confirmed NHL goalies every 15m; NBA official injury reports free | **Medium (prospective live)** if commercial live feed confirms faster than free scrapers; **Low historically** without announcement timestamps | Compare latency of free NHL/NBA pregame feeds vs paid trial before considering commercial spend |
| **Expected Player Minutes & Projections** | `PlayerGameProjectionStatsByWeek` `HTTP 200` (`847` rows) | `PlayerGameProjectionStatsByDate` `HTTP 200` (`107` rows; `Minutes`, `Started`, `Points`, `Reb`, `Ast`, `Updated`) | `PlayerGameProjectionStatsByDate` `HTTP 200` (`860` rows incl. goalies `GoaltendingMinutes`) | **`404`** | **`404`** | `Updated` in ET | **YES** (numeric scaling) | **NEW** (we have no commercial player minutes/projection feed) | **High for NBA & NFL Props** (expected minutes + rotation shifts are the #1 driver of NBA injury impact) | Evaluate Discovery Lab Free Tier (`2025–26`) NBA expected-minutes delta as feature in Claude/Codex NBA models |
| **Player News & Announcement Timestamps** | `News` `HTTP 200` (`4` items, `RotoBaller`, `Updated` ET) | `News` `HTTP 200` (`14` items, `RotoBaller`, `Updated` ET) | `News` `HTTP 200` (`20` items, `RotoBaller`, `Updated` ET) | Not probed / sparse | Not probed / sparse | Exact `Updated` ET timestamp (`YYYY-MM-DDTHH:MM:SS`) | **NO** (text unscrambled even on Trial, still quarantined!) | **NEW** (structured player-ID-linked news with exact announcement timestamp) | **Medium–High** as an event-study / prospective pre-game injury alert & market-divergence red flag | Run prospective alert check flagging large model-vs-market divergences backed by timestamped player news |
| **Advanced Player Stats & Rosters** | `Players` `200` (`6,253`), `SeasonStats` `200` (`2,198`) | `Players` `200` (`527`), `GameStats` `200` (`350`), `SeasonStats` `200` (`541`) | `Players` `200` (`1,742`), `GameStats` `200` (`227`), `SeasonStats` `200` (`969`) | `Players` `200` (`17,405`), `GameStats` `200` (`1,251`), `SeasonStats` `200` (`5,371`) | `Players` `200` (`27,296`), `SeasonStats` `200` (`13,260`) | `Updated` ET | **YES** (numeric stats) | **DUPLICATES FREE:** `nflverse` (NFL), `nba_api` / ESPN (NBA), NHL API + MoneyPuck (NHL), CBBD + ESPN (CBB/CFB) | **Low** (already have richer free EPA, xG, MoneyPuck, CBBD, and KenPom data) | None — keep existing free/paid stat pipelines |
| **Play-by-Play** | `PlayByPlay` `HTTP 200` | `PlayByPlay` `HTTP 200` | `PlayByPlay` `HTTP 200` | **`404`** | **`404`** | Game-level | **YES** | **DUPLICATES FREE:** `nflverse` PBP (NFL), NHL API + MoneyPuck (NHL), ESPN/NBA API (NBA) | **Low** | None — existing free PBP sources are richer and unscrambled |
| **Historical Opening / Closing Odds & Line Movement** | `GameOddsByWeek` `200` (2025–26; `401` 2024), `LineMovement` `200` (`129` ticks/game) | `GameOddsByDate` `200` (2024–26; `401` 2023), `LineMovement` `200` (`102–209` ticks/game) | `GameOddsByDate` `200` (2024–26; `401` 2023), `LineMovement` `200` (`185` ticks/game) | `GameOddsByDate` `200` (2024–26; `401` 2023), `LineMovement` `200` (`129` ticks/game) | `GameOddsByWeek` `200` (2025–26; `401` 2024), `LineMovement` `200` (`146` ticks/game) | Second-level `Created`/`Updated` in ET; `OddType="pregame"` cleanly separated | **YES** (prices & book names) | **PARTIAL UPGRADE** over free ESPN odds (second-level full path T-24h/T-6h/T-1h/T-15m/T-5m/Close!), **MISSING PINNACLE** on standard tier | **High** for historical horizon/CLV research (via Discovery Lab), **Blocked** for real-time sharp pricing without enterprise tier | Pull `2025–26` unscrambled line movement via Free Discovery Lab to benchmark T-24h -> T-5m price discovery |
| **Player Props & Betting Markets** | `BettingMarkets` `200` (`900` mkts/game), `BettingMetadata` `200` (`1,147` bet types) | `PlayerPropsByDate` `200` (`631`), `BettingMarkets` `200` (`778` mkts/game) | `PlayerPropsByDate` `200` (`1,134`), `BettingMarkets` `200` (`697`) | `BettingMarkets` `200` (`45`) | `BettingMarkets` `200` (`326`) | `Created`/`Updated` ET | **YES** | Partially: Polymarket US public props free; no free historical sportsbook prop archive | **High for NFL/NBA Player Props** modeling | Backtest `nfl_props` against `2025` Discovery Lab Free Tier unscrambled historical prop markets |
| **Betting Splits (`Bet%` / `Money%`)** | `BettingSplitsByGameId` `HTTP 200` (`3` mkts: ML/Spread/Total) | `HTTP 200` (`3` mkts) | `HTTP 200` (`3` mkts) | `HTTP 200` (`3` mkts) | `HTTP 200` | `Created` & `LastSeen` ET | **YES** (`126%` / `136%`!) | **NEW** (we have no ticket/handle split source) | **Low–Medium** (known to be retail-book-skewed; must test empirically OOF before trusting) | Test reverse-line-movement (`Money% - Bet%`) on Discovery Lab `2025–26` unscrambled splits |
| **Weather & Venue** | `Scores` (`ForecastTempLow/High`, `ForecastWindSpeed`, `ForecastDescription`) + `Stadiums` (`60`, surface/type) | `Stadiums` (`79`) | `Stadiums` (`91`) | `Stadiums` (`648`) | `Stadiums` (`246`) | Game-level forecast | **YES** (numeric temp/wind) | **DUPLICATES FREE:** Open-Meteo historical/live weather + `nflverse` + ESPN venues | **Low** | None — keep free Open-Meteo + `nflverse` weather |

---

## 3. Historical Odds Investigation: SportsDataIO vs The Odds API (Pinnacle & Circa)

### 3.1 Sportsbook Coverage (VERIFIED + VENDOR DOCS)
- **VERIFIED via Trial API (`ActiveSportsbooks` across all 5 sports):** Returns **`17` sportsbook IDs**: `[7, 8, 9, 10, 12, 14, 19, 22, 24, 25, 30, 39, 40, 41, 42, 43, 46]`, all masked as `"Name": "Scrambled"`. In `GameOddsLineMovement`, `4–9` books appear per game (`[7, 8, 9, 10, 12, 14, 19, 22, 24, 40]`).
- **VERIFIED Gating of Sharp Sportsbook Groups:** Probing `BettingMarketsByGameID/{id}/G1000` returned **`HTTP 401 Unauthorized Sportsbook Grouping`**, confirming that specialized Sportsbook Groupings (which third-party 2026 reviews report are required to access offshore/sharp feeds like Pinnacle and Bookmaker.eu) are **not** included in standard/trial tiers.
- **VENDOR DOCS / 2026 INDUSTRY REPORTING:** SportsDataIO's standard Aggregated Odds Service focuses on **regulated US retail sportsbooks** (DraftKings, FanDuel, BetMGM, Caesars, BetRivers, Fanatics, ESPN BET, Bet365, Hard Rock) and added **Circa**, Bookmaker.eu, BetOnline, Bovada, Westgate, and SuperBook in 2024+. Pinnacle is **not** part of the standard retail US feed and is only reportedly exposed via commercial Sportsbook Grouping add-ons.

### 3.2 Head-to-Head: Can SportsDataIO Replace The Odds API?

| Dimension | The Odds API (Current Integration) | SportsDataIO Discovery Lab (`\$0` / `\$99–\$149/mo`) | SportsDataIO Commercial Live API |
|---|---|---|---|
| **Live Real-Time Pinnacle Odds** | **YES** (EU region `pinnacle`, verified previously in production) | **NO** (next-day delayed only; cannot run live pregame!) | Unverified / gated behind enterprise Sportsbook Group contract |
| **Live Circa / US Retail Books** | Yes (US retail books; Circa via US/US2 regions where available) | **NO** (next-day delayed only) | Yes (enterprise contract) |
| **Self-Serve Cost** | **`\$25–\$79/mo`** (20k–100k credits; no sales call) | **`\$0`** (last season only) / **`\$99/mo`** (`\$599/yr`) Odds / **`\$149/mo`** (`\$899/yr`) Fantasy+Odds | **Enterprise sales quote** (typically `\$500–\$2,500+/mo`) |
| **Historical Line-Movement Granularity** | Snapshot polling (`10x` credit multiplier per historical query; expensive for multi-season 5-sport backfill) | **EXCELLENT** (`104–209` second-level `Created`/`Updated` pregame ticks per game for a flat monthly fee!) | Full history since 2019 (commercial S3 / API) |
| **Player Props / Injuries / Lineups** | Player props only (no injuries/lineups/stats) | Injuries + lineups + projections + props + splits (next-day delayed) | Real-time (enterprise) |

### 3.3 Verdict on Replacing The Odds API
- **NO — SportsDataIO CANNOT replace The Odds API for live/prospective sharp pricing (`Pinnacle`) at our current research budget.**
- **SportsDataIO Discovery Lab IS strictly complementary to The Odds API** (NOT a replacement):
  1. **For live & prospective sharp CLV/edge benchmarking (`T-24h` to `T-5m` Pinnacle):** **The Odds API** (or a sharp-book specialist like TheRundown / OddsLink if evaluated later) is dramatically cheaper (`\$25–\$79/mo` self-serve) and actually provides live real-time Pinnacle quotes.
  2. **For cheap multi-sport historical line-movement & prop/minutes backtesting:** **SportsDataIO Discovery Lab Free Tier (`\$0`)** gives unscrambled last-season historical data with second-level line movement at **zero cost**, and if validated, Discovery Lab Paid (`\$99/mo` for 1 month to archive historical seasons) avoids The Odds API's `10x` historical credit burn — while still being unsuitable for live pre-game execution because Discovery Lab is next-day delayed.

---

## 4. SportsDataIO Replay & Discovery Lab (Isolated Pathways Prepared)

1. **SportsDataIO Replay (`https://sportsdata.io/developers/replay`, VENDOR DOCS + PROBE):**
   - **What it is:** 100% free, **unscrambled** recorded snapshots of select multi-day event windows (e.g., NHL Nov 14–15 2025, Oct 7–10 2025, Stanley Cup Finals 2024; CFB Dec 2 2023). Note: direct unauthenticated `replay.sportsdata.io` probes returned `HTTP 404` because Replay requires starting a session in the SportsDataIO developer portal.
   - **Permitted Role:** Schema, parser, and pipeline integration testing ONLY — **NOT** multi-season backtesting.
   - **Isolated Pathway:** `/opt/quant-lab-v2/data/sportsdataio_replay/` (`0750 root:quant-lab`, provenance `SPORTSDATAIO_REPLAY_UNSCRAMBLED_DEV`). Blocked from training/backtesting loaders by `sportsdataio_isolated.py`.

2. **SportsDataIO Discovery Lab (`https://discoverylab.sportsdata.io/`, VENDOR DOCS):**
   - **What it is:** Separate personal-use API covering NFL, NBA, NHL, CFB, CBB, MLB, Golf, NASCAR. **Free Tier (`\$0`, no credit card)** provides **real, unscrambled data for last completed season (`2025–26` / `2025`)**. Paid tiers (`\$99/mo` Odds, `\$149/mo` Fantasy+Odds) add current-season **next-day delayed** personal data (strictly non-commercial, not real-time).
   - **Permitted Role:** Personal historical backtesting research ONLY (zero live betting, zero redistribution).
   - **Isolated Pathway:** `/opt/quant-lab-v2/data/sportsdataio_discovery/` (`0750 root:quant-lab`, provenance `SPORTSDATAIO_DISCOVERY_LAB_PERSONAL`). Requires a dedicated key (`SPORTSDATAIO_DISCOVERY_API_KEY`); `fetch_discovery_lab_json()` explicitly **refuses** to fall back to the scrambled trial `SPORTSDATAIO_API_KEY`.

3. **SportsDataIO Trial Quarantine (VERIFIED):**
   - `/opt/quant-lab-v2/data/sportsdataio_trial/` remains `chmod 700 root:root` (`quant-lab` DENIED) and tagged `SPORTSDATAIO_TRIAL_SCRAMBLED_QUARANTINED`. Hard-blocked by `assert_not_scrambled_trial_data()` (unit-tested in `tests/test_sportsdataio_isolated.py`).

---

## 5. Concise Purchasing Recommendation Matrix

| Category | Specific Item / Source | Cost | Status / Action | Experiment Justifying Any Expense |
|---|---|---|---|---|
| **Obtain for FREE (`\$0`)** | **SportsDataIO Discovery Lab Free Tier** (separate key at `discoverylab.sportsdata.io`) | `\$0` | **RECOMMENDED IMMEDIATELY** — gives real, unscrambled last-season (`2025–26`) NBA expected minutes, lineups, injuries, betting splits, player props, and second-level US line movement across all 5 sports | (1) Test NBA expected-minutes injury deltas OOF; (2) Benchmark T-24h -> T-5m US retail line movement; (3) Backtest NFL/NBA player props |
| **Obtain for FREE (`\$0`)** | **Existing Free Stack:** `nflverse`, `MoneyPuck`, NHL official API, ESPN public multi-book odds/injuries/starts, Open-Meteo weather, Polymarket US public REST/WS, CBBD free tier (`1,000 req/mo`), SportsDataIO Replay | `\$0` | **ALREADY ACTIVE** — covers stats, PBP, weather, live prospective collection (`prospective_collector.py`) | Continues powering zero-cost prospective blind holdout (`2026-12-22+`) |
| **Already Paid / Keep** | **KenPom Official API** (personal non-commercial subscription) | Active | **KEEP** — empirically verified `-0.0083` to `-0.0088` OOF log-loss gain on Codex NCAAB and `-0.0068` on Claude NCAAB, concentrated in Nov / `<5` games played | Active across Antigravity, Claude, and Codex NCAAB research |
| **Consider Purchasing (Highest ROI First)** | **1. The Odds API Paid Tier** (e.g., `\$25–\$79/mo`, 20k–100k credits) | `\$25–\$79/mo` | **PRIORITY #1 PAID UPGRADE** (when ready to spend; currently `1` credit left -> `BLK-001`). Restores real-time + prospective **Pinnacle** sharp closing/opening benchmarks (`T-24h`, `T-6h`, `T-1h`, `T-15m`, `T-5m`, Close) for blind holdout CLV | Required to prove true positive CLV against Pinnacle on prospective blind forecasts (`blind_predictions/`) |
| **Consider Purchasing (Conditional / Later)** | **2. SportsDataIO Discovery Lab Paid** (`\$99/mo` Odds or `\$149/mo` Fantasy+Odds, 1-month burst or annual) | `\$99–\$149/mo` | **DEFER until Free Discovery Lab proves signal.** Only worth 1–2 months of next-day historical ingestion if `2025–26` Free Discovery Lab NBA minutes / splits / prop experiments demonstrate statistically significant OOF improvement over market | Must first pass OOF gate on free `2025–26` Discovery Lab dataset |
| **Do NOT Purchase Now** | **SportsDataIO Commercial Live API** (enterprise sales quote) | `\$500–\$2,500+/mo` | **DO NOT BUY.** Enterprise overhead, no proof yet that our models beat Pinnacle prospectively, and free prospective polling already captures NHL goalies, NBA/NFL injuries, ESPN odds, and Polymarket L2 books every 15 minutes | Only revisit if prospective blind holdout demonstrates verified post-cost alpha over 1,000+ games and latency becomes the bottleneck |
| **Already Have Elsewhere** | SportsDataIO Play-by-Play, Player Season/Game Stats, Stadiums/Weather, NCAAB Efficiency | Duplicate | Covered for free or better by `nflverse`, `MoneyPuck`, NHL API, ESPN, Open-Meteo, CBBD, and KenPom Official API | Zero incremental spend justified |
| **Remains UNAVAILABLE** | Historical timestamped NHL goalie *confirmation timestamps*, historical NBA *announcement timestamps*, historical Polymarket L2 orderbook ticks prior to `2026-12-22`, historical Kalshi / ESPN FPI/BPI archives | N/A | **Cannot be retroactively bought accurately from SportsDataIO** (no goalie/lineup announcement timestamps even in API schema). Solved prospectively going forward via our free 15-minute `prospective_collector.py` starting `2026-12-22T18:55Z` | Accumulate clean timestamp-verified prospective holdout daily |
