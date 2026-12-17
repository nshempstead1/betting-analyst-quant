# OpenAI simulation lab • NCAAB

Research only. [Results and audit](RESEARCH_LOG.md) · [Sources](BIBLIOGRAPHY.md) · [Next tests](ROADMAP.md) · [Shared contract](../shared/DATA_CONTRACT.md)

## Offline replication

Run from the repository root using Python 3.12 with numpy 2.5.5, pandas 3.1.2, scipy 1.18.1 and scikit-learn 1.10.0. No service imports or API keys required. For public synthetic checks run the first two Python commands. The historical commands require authorized immutable Quant Lab Round 3 development artifacts. Set DEV to the NCAAB folder containing data.csv, folds.json and the incumbent, claude and gemini CSV/JSON pairs. LINES points to the archived NCAAB closing CSV with game_id, close_p, close_spread and close_total. OUT must be a fresh private scratch path outside Git. Coordinate intensive jobs with the lab serial lock and STOP.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLYMARKET_LIVE_TRADING=0
python -m unittest research.openai.test_research
python -m research.openai.benchmark
python -m research.openai.forecast "$DEV/data.csv" "$DEV/folds.json" "$OUT/predictions" --dynamic --n 1500
python -m research.openai.evaluate "$DEV" "$OUT/predictions" "$LINES" "$OUT/comparison"
python -m research.openai.audit "$DEV" "$OUT/predictions"
python -m research.openai.diagram "$OUT/comparison"
python -m research.openai.archive "$(dirname "$DEV")"
```

The exact v3 export commit is cd8bbd807cbd9404ad35bf08645ae5058eec8aaa. Check out that revision separately to reproduce the ledger digest. Commit-dependent IDs change on later revisions. Output directories are exclusive. The loader accepts the specific development hashes in reports/sources.json. Keep holdout data outside the input tree. A different window or purge changes the estimand and requires equally rerun baselines. Window and purge limit training rows only. Previously computed features retain their native histories. Use --window in days for rolling estimation and --purge in days for a fit gap. Published runs used expanding blocks and no purge beyond calendar boundaries.

## Model assumptions

Pregame rolling statistics come from the shared dated reconstruction. Each outer fit learns margin, total and pace jointly by standardized ridge with training-only mean imputation and fixed regularization. Dynamic v3 adds opponent-adjusted latent margin strength and scoring environment with a diagonal Kalman-style update. The prior margin is home strength minus visitor strength plus 3.4 on non-neutral courts. The prior total is 146 plus both scoring effects. Observation variances are 132 and 260, with unit process variance per game and season regression. These are heuristic priors. Daily innovations enter after the entire date. Within a test block the filter advances on earlier eligible games only. At refits it reconstructs all training games. Non-eligible games within the test block are therefore omitted from interim updates.

Each team targets (total ± margin)/(2 × pace) points per possession. A turnover ends a possession. Otherwise, a foul trip has probability FTr/(2 + FTr). Remaining attempts split into twos and threes. With shot branch probabilities a and b, turnover probability u, conditional foul probability f, free-throw accuracy q, rebound rate r and shooting probabilities x and y, the renewal expectation is

```
PPP = [2(1-u)fq + 2ax + 3by] / [1 - r(a(1-x) + b(1-y))]
```

Solve for x, then clip to plausible support. Rates shrink toward fixed baselines, opposing three-point defense modifies y. Offensive rebounds restart a possession. Binomial thinning groups equivalent independent states without iterating individual shots. Shared pace and repeated possession profiles induce dependence. A common shooting skill shock per team (SD .012) represents parameter sensitivity, with extra game SDs .014 and .018. These are assumed variances, no fitted posterior. The final leading possession at a one-to-six point lead becomes two free throws with probability .65. Repeat five-minute-equivalent periods until untied. Regulation fitting uses final box scores including OT and can inflate mean scores. Foul trips omit and-ones, bonus rules and missed free-throw rebounds. FT accuracy is fixed at .72. The historical replay excludes unsupported availability and travel distances. Rest, venue, altitude and neutral flags enter the ridge where available.

The analytical alternatives use training residual SD in a Gaussian CDF and the empirical training residual CDF. Absolute error, CRPS, 90% coverage and width use final scores. Simulation SE covers random draws only. Full PMFs retain integer support. Compare derived spread and total lines using their own push rules.

## Experimental extensions

scenarios.py has synthetic kernels only. NCAAB context accepts pre-cutoff absence and travel impacts. Football uses paired drives, short fields, turnovers, scripted clock effects, EPA/success, QB, trench and weather shifts. OT is one paired approximation. Hockey models shared tempo, penalties, quality, goalie mixtures, late empty nets, OT and shootouts. NBA allocates capped minutes and shared attempts, two/three/free-throw counts, player impact and late scoring scenarios. Joint attempts provide a correlated count-prop fixture. The settlement helper covers explicitly flagged overs only. These kernels use assumed parameters, lack venue rule certification and are excluded from rankings. No automated trading path exists.

consensus.py filters paired book updates at a common cutoff, normalizes both sides and returns a median, range and quorum. For a single contract family, residual() estimates a bounded log-odds correction with an explicit market-only endpoint using strictly earlier settled games. Invoke it separately per horizon after aligning one forecast per event. This path has synthetic tests only. execution() is a scenario cost calculation conditional on a supplied one-contract fill assumption. It cannot infer a fill. The archived closing experiment uses already derived probabilities, not this timed path.
