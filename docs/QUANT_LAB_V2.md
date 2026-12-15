# Quant Lab V2 — multi-provider research foundation

Status: proposed architecture, offline starter only. Related: [Quant V2 roadmap PR #2](https://github.com/nshempstead1/betting-analyst-quant/pull/2). Existing production and paper processes are not replaced. No live orders, credentials, trading endpoints, deployment, schedules, or automatic model promotion.

## Design
One shared repository and eventual isolated server workspace. OpenAI, Claude and Gemini are research authors, not outcome predictors; reproducible mathematical models are the forecast engines. Each provider may develop NFL, NCAAB, NBA and NHL candidates. Preserve existing models as incumbent and reconcile actual serving versions before importing the Claude repository. Gemini has no existing implementation verified. Do not assume API subscriptions or server resources are available.

## Shared contract
The offline scaffold in research/quant_lab defines provider/sport identities, versioned experiment manifests and a common binary forecast evaluation contract. It is not a betting engine. All forecasts carry decision cutoff, event identity and availability timestamp. Common cohorts require identical IDs and cutoffs. Use Brier and log loss, not simulated profit, to establish initial predictive validity. Separate future spread/total/prop evaluation and official push/void settlement. No model receives final holdout outcomes during development. Final holdout access belongs to independent reviewer.

## Research workflow
1. Chief freezes incumbent, data snapshot and chronological development split; auditor retains holdout privately.
2. Providers independently register hypotheses and isolated branches before seeing other results.
3. Shared evaluator runs on identical development folds; record dataset/config/code hashes, failures, missingness, cost and reproducibility.
4. Cross-review: OpenAI reviews Claude; Claude reviews Gemini; Gemini reviews OpenAI; independent human/auditor owns acceptance. No self-promotion.
5. Share approved findings (including negative results) in append-only experiment records. Incorporate discoveries in new versions, not retroactive edits. Learn through research memory, not automatic provider weight training.
6. Evaluate ensemble only on paired cohorts, train weights on development folds; never fit weights on final holdout. Report disagreement and uncertainty.
7. Final holdout is evaluated once per preregistered release; preserve baseline and roll back by selecting prior artifact. No serving change authorized.

## Work packages
| Stage | Deliverable | Gate |
|---|---|---|
| A | Offline identities, manifest and evaluator scaffold | Synthetic tests; no runtime imports |
| B | Existing model inventory and Claude comparison | Exact commits, version hashes, reproducible baseline; no copy of private/restricted data |
| C | Quant V2 integrity PR and shared as-of data | Fix shadow accounting, fill evidence, settlement, stale inputs; immutable fixtures; data rights verified |
| D | Provider research adapters | Separate scoped credentials managed outside repo, cost ceilings, explicit human review, no order access |
| E | Twelve candidate families | One per provider/sport; common chronological evaluation; negative findings retained |
| F | Ensemble and research dashboard | Independent validation, same cohort, confidence intervals, missingness, no fabricated metrics |
| G | Server rollout (separate approval) | Resource inventory, isolated containers, read-only data permissions, backups and rollback; no live execution |

## Proposed server layout
Shared immutable Parquet data and DuckDB evaluation; PostgreSQL/MLflow only if scale warrants. Three isolated research workers with separate worktrees, a shared read-only data mount, experiment artifact store, and offline validation worker. Start with local files and simple process isolation rather than unnecessary services. Provider calls only for research tasks, not routine probability inference. Budget caps per task/provider, kill switch and no secrets in prompts/logs. No server connection, installation or scheduling performed by this PR.

## Acceptance and blockers
- Existing source/config/daemon/workflows untouched; no network or exchange client in scaffold.
- Provider/sport matrix explicit; no invented forecasts or results.
- Common evaluator rejects missing, duplicated, mismatched, future-available or nonfinite inputs. Synthetic examples only.
- Full repository suite and independent review required before integrating with incumbent.
- Blockers: verified historical as-of odds and rules, independent holdout, simulator integrity work, provider access/budget, server capacity, data licenses. No live activity authorized.
