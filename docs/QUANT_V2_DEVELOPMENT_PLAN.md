# Quant V2 — Development and Validation Plan

**Date:** 2026-12-15 | **Status:** Proposed; no implementation authorized by this document.
**Scope:** NFL, men's NCAAB, NBA, NHL, optional NFL props; Polymarket US and Kalshi research.
**Repository:** betting-analyst-quant. All seven work packages below are proposed future PRs, not existing PR numbers. Owners are proposed roles, not assigned personnel or running agents.

## 1. Objective and non-negotiable boundaries

Build a reproducible research platform that measures forecast quality, execution feasibility, and risk separately. A model must beat appropriate contemporaneous benchmarks before claiming incremental value. A simulated spread is not realized profit. Negative findings are valid outcomes.

This plan is documentation only. Follow AGENTS.md: no real order creation, modification, cancellation or closure; no live-trading flags, trading bot execution, deployment, credentials or signing headers. Extend those restrictions to Kalshi. Use public/read-only data and offline fixtures; no authenticated trading endpoints, autonomous execution, secret retrieval, or changes to serving defaults, workflows or production schedules. Any future change to deployed behavior requires separate explicit approval. No live-trading promotion is within scope.

This is a public repository: do not publish keys, account balances, order IDs, private account data, proprietary licensed feeds or raw data without redistribution rights. Record license and retention constraints before acquisition. Do not assume institutional access, rebates or market-maker designation.

## 2. Audit baseline and evidence

Read-only audit of main on Dec 15; historical reports and code inspected, not independently executed. Preserve immutable snapshots and commit/data hashes before implementation. Re-check line references and actual serving defaults on the implementation branch; AGENTS.md lists older active versions than the newest configs.

### 2.1 Observed results (not validated trading returns)

Source: [daily health report](../data/reports/daily_health_2026-12-14.json).
- 151 opportunities, 92 settled, 59 pending; 33 wins, 59 losses. Expected win rate 42.57%, observed 35.87%; average predicted EV 11.26% (13.8% settled). Taker paper ROI -4.91%, maker hypothetical ROI -4.32%, not exchange-verified fills.
- NCAAB: 64 settled, +5.47% taker paper ROI; mean CLV -1.23 cents across 58 observations; 12.1% beat close. All reported CLV observations are NCAAB.
- NFL props: 19 settled, -9.13% taker ROI; NBA: six, -41.76%; NFL: two with zero stake; NHL: one, -100%. These are very small samples, correlated selections possible.
- Overall Brier 0.2252 vs market midpoint 0.2206; reported optimal model blend zero on 92 selected outcomes; clean-tier optimum 0.325 is exploratory, not a holdout result.

Source: [historical backtest](../data/models/backtest_report.json).
- NFL 1,016 OOS games, 2022-11-03 through 2026-02-08: ensemble log loss 0.61750 vs closing market 0.59883; optimal model blend zero. Flat ROI at 2%, 3.5%, 5% estimated edge thresholds: -7.33%, -10.53%, -14.68%, respectively (617/511/387 selections).
- NBA 2,211 OOS games, NHL 2,357: no equivalent closing-market benchmark in this committed report; NCAAB absent. Closing odds are a retrospective reference, not necessarily executable at forecast time.
- Latest candidate configs: NFL v4, NBA v4, NHL v4, NCAAB v6. Descriptions claim comparative improvements but need reproducible artifacts and independent verification. Freeze actual incumbent serving version separately from latest candidate. Do not promote on description strings.

### 2.2 Confirmed code behaviors and severity

Source: [pm_us_mm.py](../src/betting_analyst/pm_us_mm.py), [daemon_24x7.py](../src/betting_analyst/daemon_24x7.py), [pm_us_paper.py](../src/betting_analyst/pm_us_paper.py).
| ID | Severity | Observed behavior | Required resolution |
|---|---|---|---|
| A1 | P0 | Shadow toxicity/stale checks precede fill check (MM 1413–1432) | Event ordering and cancel-ack race fixtures; ambiguous snapshots not credited as avoided losses |
| A2 | P0 | Bid disappearance, crossed ask or 20-minute passive heuristic implies whole fill (1251–1290) | Trade/queue evidence, partial fill bounds; unknown is unknown |
| A3 | P0 | Midpoint >= .99 or <= .01 used as settlement (1447–1456) | Official terminal result, void/refund rules, unresolved state |
| A4 | P0 | Equal USD per complementary leg (1486) | Equal contract quantities in paired scenario; separately ledger unmatched exposure |
| A5 | P0 | Cached sharp/model anchors without explicit age enforcement (590–664) | Source timestamps, validity and expiry; reject missing/stale data |
| A6 | P0 | Live game adds 60 toxicity points vs existing-order pull threshold 70 (266–340, 1413); missing BBO may leave quote for 36h | Hard offline invalidation for live, unknown status, feed gap, expiry |
| A7 | P1 | 1,200s MM interval, up to 24 books per scan (daemon 207–210, 253–256) | Label as snapshots; research event replay, never claim millisecond execution |
| A8 | P1 | Latest midpoint overwrites markout (1444–1446) | Immutable fixed-horizon measurements with missing-data flags |
| A9 | P1 | Maker fee assumption and fixed blend/uncertainty heuristics | Effective-dated fee provenance; compare calibration on untouched data |
| A10 | P1 | Paper maker P&L derived from hypothetical entry (paper ~1839) | Separate counterfactual entry P&L from evidence-based simulated fills |
| A11 | P1 | Incomplete historical market benchmarks and version reconciliation | Reproduce incumbent, collect point-in-time odds, track model hashes |

The existing tests for EWMA and Elo/Ridge prefix invariance, prohibited feature names, serving parity, uncertainty and push/OT are valuable but do not establish timestamp availability for all inputs. Keep and extend them. The current simulator counts paired minimum quantities for locked gross P&L; that does not eliminate unmatched inventory or prove exchange fills.

## 3. Shared architecture and data contracts

Keep existing sport modules and versioned configs. Proposed research-only boundaries (names illustrative, not created): data capture -> canonical event/contract map -> as-of feature store -> forecast registry -> evaluation/replay -> independent risk/measurement -> reporting. Separate sports forecast quality, market comparison, and shadow execution; do not add a live execution adapter.

Every record must carry schema version, source/provider, source timestamp, observed UTC, available-at UTC, ingest UTC, event/contract ID, source revision and quality flags. Market records include exact side, line, rules hash, venue, bid/ask, sizes, tick, sequence and trade ID where available. Forecasts include decision cutoff, model/config/data hashes, seed, raw/calibrated probability and uncertainty, feature availability, benchmark timestamp. Settlement includes official result, rule version, void/push/OT semantics and correction history. Immutable append-only records; deduplicate by source/event ID and replay deterministically; never silently backfill unavailable data into an earlier decision.

Missing, stale, ambiguous, mismatched and not-applicable are distinct states. No invented fills, probabilities or zero-valued missing metrics. Historical data artifacts live in access-controlled storage when necessary; commit manifests and safe synthetic fixtures only.

## 4. Seven proposed pull requests

### PR 1 — Market-making simulator integrity (P0)
**Owner:** Microstructure engineer + independent risk reviewer. **Dependencies:** None for offline fixtures; full replay awaits PR 2.
**Scope:** Offline correction of shadow ledger and simulator, retaining legacy reports as explicitly invalidated/legacy. No daemon activation or production default change. Use official-result fixtures, causal event ordering and modeled cancel acknowledgement, partial fill quantities, equal-count complementary pairs and residual exposures, immutable markouts (e.g. 1s/10s/60s/5m where sampled), explicit fee/settlement status. Snapshots alone cannot prove fills; record uncertainty or no confirmed fill. If data are unavailable, defer rather than invent. Hard simulated invalidation for live/unknown or stale data. Distinguish gross matched payout from net P&L and capital locked; prevent double-counting.
**Acceptance:**
- [ ] Regression fixtures for A1–A6, A8–A10, including fill-before-cancel, cancel-before-fill, ambiguous event ordering, cancellation-only book change, partial fills, reconnect gap, missing timestamp, near-99c nonterminal market, official void/correction.
- [ ] Equal-contract accounting conserves cash and positions; unmatched inventory separately reconciles for both terminal outcomes; fees never silently default to zero when unknown.
- [ ] Shadow metrics show unknown rather than claiming fills on unverified snapshots; old and new ledgers versioned separately; historical figures not silently rewritten.
- [ ] Deterministic replay of fixtures, full offline unit suite, no order endpoint calls; reviewed diff and test logs.
**Rollback:** Disable new offline report path/revert isolated commit; retain original ledgers and manifest.

### PR 2 — Historical data and streaming research infrastructure (P0)
**Owner:** Data engineer. **Dependencies:** PR 1 schema decisions; discovery and offline capture design may run in parallel.
**Scope:** Research-only public market data adapters for Polymarket US and Kalshi, snapshots/deltas/trades when documented, licensed historical sportsbook odds and point-in-time injury/lineup/weather sources. Source catalog: sport coverage, latency, availability, cost, terms, historical depth and redistribution. No account/trading credentials. Verify actual API semantics, rate limits, auth requirements and US vs international distinctions; no unapproved subscriptions or deployment.
**Acceptance:**
- [ ] Recorded/synthetic fixtures reconstruct order books with sequence validation, resync after gap, duplicate/out-of-order handling, monotonic receipt time and source-clock drift reporting.
- [ ] Historical odds store both sides, exact line, book, timestamp, settlement terms and missingness; no closing-line substitution for earlier snapshots.
- [ ] Data contracts enforce available-at <= decision time; future-row perturbation and same-day ordering tests pass.
- [ ] Explicit source-level freshness thresholds and failure behavior; document measured coverage, gaps, storage and data-rights budget; unknown institutional access remains unknown.
- [ ] Offline adapters tested without keys or network writes; any continuous capture deployment separately approved.
**Rollback:** Stop research capture only if separately enabled; preserve manifests and raw read-only data under permitted retention.

### PR 3 — Backtesting and calibration framework (P0/P1)
**Owner:** Quant validation lead + independent auditor. **Dependencies:** PR 2 as-of odds/history; PR 1 for execution-derived metrics. Begin incumbent reproduction with existing frozen inputs.
**Scope:** Reconcile AGENTS.md, serving defaults and latest configs; record active model and candidate hashes. Expanding/rolling chronological outer folds, nested inner hyperparameter selection, training-only transformations and calibration, final untouched season/time block; compare at identical forecast cutoffs. Report coverage and abstentions. Compare naive, Elo/ratings, market-only (de-vig), model-only, hybrid and incumbent. Closing line is ex-post benchmark only. Evaluate moneyline, spread and totals separately, including push/void accounting, probability bins, home/away, favorites, totals, price bands and lead time. Use event/date-clustered bootstrap intervals, multiplicity controls and fixed test sets. No selection of favorable thresholds on the test set.
**Acceptance:**
- [ ] Reproduce committed reports or explain discrepancies with exact data/config/code hashes; all four sports included or gaps explicitly marked.
- [ ] Market benchmark at same decision time for every eligible observation; common-sample comparisons and counts; no fabricated missing lines.
- [ ] Log loss, Brier, reliability/ECE with counts, margin/total MAE, signed CLV with exact-price/line comparability, hypothetical ROI separately from execution results; confidence intervals and calibration curves.
- [ ] Leakage tests cover provider publication time, injuries, confirmed starters, season aggregates, neutral venue joins, training/test boundaries and training-serving parity; seeded replay reproducible.
- [ ] Candidate comparison protocol pre-registered before final holdout; independent approval required for any research model designation; no production config promotion.
**Rollback:** Retain frozen baseline outputs, version evaluator, invalidate affected reports if a leak is found.

### PR 4 — Four sport-specific model experiments (P1)
**Owner:** NFL/NCAAB/NBA/NHL quant roles; independent audit. **Dependencies:** PR 3 validation protocol; PR 2 appropriate timestamped inputs. Parallel experiments permitted with separate configs; do not overwrite incumbent.
| Sport | Existing candidate | Proposed hypotheses to test independently |
|---|---|---|
| NFL | v4 EPA, QB, weather, key-number MC | As-of QB/injury and offensive-line availability, matchup effects, weather uncertainty, distinct ML/ATS/totals calibration; compare to contemporaneous sharp benchmark |
| NCAAB | v6 conference/venue, pace and PPP, four factors | Roster continuity/transfers, hierarchical team/conference strength, venue HCA, late fouling; explicit home/away and over/under bias audit, timestamped external ratings |
| NBA | v4 rotations, rest, efficiency | Expected-minute and lineup scenarios, regularized player impact, travel/rest, garbage-time scoring; distinguish known absences from hindsight |
| NHL | v4 Fenwick/Corsi/PDO/GSAx | As-of goalie starter uncertainty, shot-quality xG, score-adjusted 5v5, special teams, empty net and OT/SO rules |
| NFL props (optional) | v1 serving per AGENTS; newer configs exist | Opportunity/usage uncertainty and exact ladder/void mapping; separate experiment, no cross-market pooling by default |
**Acceptance:**
- [ ] Each sport has versioned challenger, feature provenance, ablations, training-only tuning and identical OOS comparison versus incumbent and market baseline.
- [ ] Point-in-time tests, missing-feed fallbacks documented and evaluated; settlement fixtures for ties/pushes/OT/void and contract-specific rules.
- [ ] No claims of improvement based solely on accuracy, config text or selected winning subgroups; report effect sizes and uncertainty.
- [ ] Candidate only if pre-registered metrics improve without material calibration degradation; inconclusive/negative results archived, not promoted. No serving-default changes.
**Rollback:** Keep incumbent immutable; discard challenger from research registry without erasing results.

### PR 5 — Cross-exchange and market-microstructure research (P1/P2)
**Owner:** Microstructure researcher + data engineer + risk reviewer. **Dependencies:** PR 1 and PR 2; PR 3 for comparable forecast evaluation; independent of PR 4 results.
**Scope:** Read-only comparison of contract equivalence and market behavior across Kalshi and Polymarket US; no order routing or execution. Canonical mapping includes event, line, time period, OT, cancellation/void rules, payout, fees, and settlement source. Unmatched contracts excluded. Use historical event replay to quantify latency uncertainty, depth, price changes, queue/fill bounds, partial fills, adverse selection, capital lockup and correlated exposures. Distinguish pregame, futures and live observation; live is research-only and not a permitted shadow quote universe until separately reviewed. Large walls are anonymous liquidity, not proof of an institutional participant. No assumed institutional fee benefits or undocumented API access.
**Acceptance:**
- [ ] Hand-reviewed equivalent/non-equivalent fixture pairs, exact contract rule hashes, side inversion tests and settlement divergence tests.
- [ ] Replay respects information arrival and available liquidity; cancellation races, leg imbalance, fees, data gaps and delayed settlement stress-tested.
- [ ] Gross vs net and hypothetical vs evidence-based quantities reported separately; incentives excluded from base case and separately documented if verified.
- [ ] Research comparisons report uncertainty, unmatched exposure and capital utilization; no live order code, keys, automated trade alerts or route execution.
**Rollback:** Disable research adapter/report; preserve original observations.

### PR 6 — Quant performance dashboard (P1/P2)
**Owner:** Reporting engineer + independent reviewer. **Dependencies:** PR 1, PR 3 metric schemas; PR 2 coverage and PR 5 outputs when ready.
**Scope:** New isolated research report/dashboard, not deployed automatically. Separate views for independent forecasts, market consensus, hybrid, hypothetical entry returns, simulated liquidity and cross-venue observations. Show active vs challenger version, sample sizes, as-of timestamps, data gaps, benchmark coverage, calibration, CLV, execution-evidence tiers, fee coverage, realized/marked/unknown status, residual exposure and uncertainty. Do not expose private account data or license-restricted data on public Pages.
**Acceptance:**
- [ ] Every KPI traceable to immutable ledger and manifest; reconcile quantities and P&L with fixtures; unknown displayed as N/A, never zero.
- [ ] Legacy maker ROI labeled hypothetical; no mixing of actual and simulated returns; matched gross vs residual inventory clearly distinguished.
- [ ] Filters by sport, market, version, time and evaluation cohort; report generation reproducible; accessibility/mobile and privacy checks.
- [ ] No dashboard deployment, scheduler change or production overwrite in the research PR.
**Rollback:** Retain prior dashboard and export; remove isolated report route/artifact if necessary.

### PR 7 — Specialist research governance (P0 design / P2 tooling)
**Owner:** Quant Chief + independent auditor + risk reviewer. **Dependencies:** None for written charter; tooling references PR 1–6 schemas.
**Scope:** Proposed roles: Chief coordinates; four sports researchers own challenger experiments; microstructure researcher owns replay; data engineer owns provenance; risk reviewer owns limits and invariants; independent auditor reproduces results. Roles may be humans or isolated research agents; no agent deployment or autonomous scheduling in scope. Research agents never access trading credentials, execute trades, change production defaults or self-approve. Use one experiment record per hypothesis; branch isolation, review handoffs, explicit unresolved blockers and evidence.
**Acceptance:**
- [ ] Written role charter, permission matrix, experiment template, independent reviewer checklist and escalation/stop conditions.
- [ ] Every experiment has owner (or unassigned), commit/config/data hashes, hypothesis, pre-registered split/metrics, results, failure notes and next action.
- [ ] Approval record separates documentation acceptance, offline implementation, research designation and deployment; none implies live trading authorization.
- [ ] Offline tests and diff allowlist verify no trading endpoints/secrets; no automatic promotions, merges or agent scheduling.
**Rollback:** Revert governance tooling; preserve audit history and existing AGENTS.md restrictions.

## 5. Dependency and delivery sequence

PR 1 first; PR 2 source discovery and PR 7 charter in parallel; PR 3 after data contracts and baseline snapshots; PR 4 after validation protocol; PR 5 after integrity + data; PR 6 after trustworthy metric schemas; PR 7 governance tooling follows schemas. Start with bounded offline fixtures, not a broad rewrite. Illustrative planning milestones: days 1–3 integrity fixtures, days 4–7 data/baselines, week 2 sport experiments, week 3 replay research, week 4 reporting/governance. Not a commitment or runtime estimate; licensed historical odds, missing logs and data access may block milestones.

## 6. Evaluation and research gates

All metrics must state denominator, time range, benchmark, missingness, uncertainty and strategy version. Pre-register thresholds using development data only; no universal sample-size guarantee. Use event-clustered confidence intervals and power analysis for each market; repeated correlated selections are not independent evidence. Suggested research gates:
1. Integrity: zero unexplained cash/quantity reconciliation errors and all required regression fixtures pass.
2. Provenance: no known lookahead; every eligible observation has valid cutoff and exact rules mapping; missing rows excluded and counted.
3. Forecast: report paired log-loss/Brier differences and confidence intervals on untouched data; require evidence of improvement over incumbent and market before claiming incremental information.
4. Execution research: report fill evidence coverage, markouts by fixed horizon, residual positions, adverse scenario outcomes, fee uncertainty, and conservative replay bounds. No claims of profit from midpoint-only snapshots or incentives.
5. Operational research: stale feeds, time drift, sequence gaps and unknown settlement fail closed in simulation; inspect test logs and reproducibility.
6. Independent review: reviewer not author; record accept/reject/inconclusive and reasons. No deployment or real-money activity authorized by passing any gate.

## 7. Risk register and blockers

| Risk | Mitigation / owner |
|---|---|
| Missing licensed historical odds for NBA/NHL/NCAAB | Data engineer: source inventory, cost/rights approval; mark incomplete |
| Outcome/lineup hindsight leakage | Auditor: as-of joins and perturbation tests |
| Overfitting repeated challengers | Quant lead: nested folds, locked holdout, experiment registry |
| False fills and optimistic cancel timing | Microstructure: event replay and uncertainty bounds |
| Contract rule mismatch | Risk: exact rule matching, reject ambiguous pairs |
| Fee/rebate assumptions | Data engineer: dated official schedules; unknown not zero |
| Correlated exposure and capital lockup | Risk: scenario accounting, report unmatched positions |
| Public repository disclosure | All roles: no credentials, private data or restricted feed redistribution |
| Production vs candidate drift | Chief: reconcile serving defaults, no unapproved promotion |
| Institutional capability unknown | Researcher: document public evidence; no claims about anonymous order walls |
| Prior research reports not available as immutable artifacts | Chief: attach verified bibliography and date-stamped extracts before relying on claims |

## 8. Research source verification checklist

Use official documentation as starting points, not claims of current entitlement or fee rates: [Polymarket US docs](https://docs.polymarket.us/), [Kalshi docs](https://docs.kalshi.com/), [Kalshi fee schedule](https://kalshi.com/fee-schedule), [Pinnacle API](https://www.pinnacle.com/en/api/), [The Odds API](https://the-odds-api.com/), [nflverse](https://nflverse.nflverse.com/), [NBA statistics](https://www.nba.com/stats), [NHL statistics](https://www.nhl.com/stats), [SportsDataverse](https://sportsdataverse.org/). For each, verify access, terms, current endpoints, publication timestamp, revision and cost before use. Earlier deep-research conclusions are not independently reproduced in this plan; no proprietary firm practices or performance asserted. Consult primary literature on proper scoring rules, chronological validation, market microstructure, inventory and adverse selection; reproduce applicable assumptions rather than blindly transplanting models.

## 9. PR evidence template and status tracker

Each future PR must include scope/non-goals, linked audit IDs, dependency status, owner/reviewer, exact changed files, reproducible offline test command and results, baseline/challenger manifests, known failures, privacy/risk review, rollback and approval requested. Existing project test command: `PYTHONPATH=src python -m unittest discover -s tests -v` (run in isolated offline environment, mocked network and no trading secrets). Report failures honestly; do not claim a suite passed without execution.

| Work package | Status | Owner | Blocker / next step |
|---|---|---|---|
| PR 1 | Proposed | Unassigned | Review plan, freeze baseline, build fixtures |
| PR 2 | Proposed | Unassigned | Inventory data rights and sources |
| PR 3 | Proposed | Unassigned | Reproduce baseline and agree validation protocol |
| PR 4 | Proposed | Unassigned | Await protocol and data |
| PR 5 | Proposed | Unassigned | Await integrity and capture evidence |
| PR 6 | Proposed | Unassigned | Await metric definitions |
| PR 7 | Proposed | Unassigned | Approve charter and reviewer independence |

**Immediate next action:** review this document, then separately authorize PR 1 offline implementation. Do not merge, deploy, enable trading, purchase data or change schedules on the basis of this plan.
