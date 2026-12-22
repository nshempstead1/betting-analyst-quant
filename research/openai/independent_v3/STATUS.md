# Independent V3 • Historical review ready

2026-12-22 19:00 UTC. Branch research/openai/independent-v3. Source frozen at [5d890dc](https://github.com/nshempstead1/betting-analyst-quant/commit/5d890dc2b580d20493bb8055b1928817efec812e). [Control review #18](https://github.com/nshempstead1/betting-analyst-quant/pull/18) is open. No ongoing job. No merge, deployment or trading.

- 30 outer folds, 17,074 non-tie ML games, 69 registry entries including benchmark comparisons and ablations. Five fundamental and eight opening-based forecast files on the private server. Two additional research systems evaluated on exchange bars for all five sports.
- v3.1.0 HISTORICALLY_RECONSTRUCTED only. Six local tests, 344 single-provider arithmetic checks from control sections 1–4. All 13 forecasts and five aggregate files reproduced byte for byte. Full multi-provider verification and blind testing pending.
- NHL is the priority candidate. No credible market improvement. Extra features and regime gate failed to improve results. NFL lacks opening prices. See [findings](FINDINGS.md), [opening results](reports/opening.csv), [journal](RESEARCH_JOURNAL.md), [blockers](BLOCKERS.md) and [next actions](NEXT_ACTIONS.md).
- Background jobs finished under the lab lock, 75% of one CPU, one numerical thread, nice 16, 1100 MiB cap. Final replay under quant-lab. Private work and historical input copies remain in the dedicated lab artifacts directory.

The following documents cover [model design](ARCHITECTURE.md), [research sources](BIBLIOGRAPHY.md), [data](DATA_INVENTORY.md), [models](MODEL_REGISTRY.json) and [experiments](EXPERIMENT_REGISTRY.jsonl).
