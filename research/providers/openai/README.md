# Quant Lab V2 — `openai` Research Workspace

- **Provider Owner:** `openai`
- **Mandatory Independent Peer Reviewer:** `gemini`
- **Branch Convention:** `research/openai/<sport>-<hypothesis>`
- **Covered Sports:** NFL, NCAAF, NCAAB, NBA, NHL
- **Hard Boundaries:** Read-only against frozen incumbents (`configs/models/`), zero access to trading endpoints/credentials or final holdout.

## Round 1 research setup

Each challenger doubles the effective XGBoost L2 penalty for win probability,
margin and total while keeping the baseline features and calibration unchanged.
Test whether shrinking tree predictions reduces overconfidence. For NCAAF the
shared evaluator reads the flat xgb_reg_lambda setting (default 14), so the
challenger sets it to 28. The nested baseline xgb_params is unused there.

From the research checkout with the project dependencies installed, verify
the configs and run synthetic walk-forward tests.

```bash
PYTHONPATH=.:src python -m unittest discover -s tests -p test_openai_round1.py -v
```

On seeker-02 use the unprivileged quant-lab account in the isolated OpenAI
checkout. Check that the branch is research/openai/round1 and that DEV is
the approved frozen development directory containing nfl_games.csv and peers.
The command needs no provider login or trading credentials.

```bash
export PYTHONPATH=.:src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLYMARKET_LIVE_TRADING=0
LAB=/opt/quant-lab-v2
DEV="$LAB/data/immutable/snapshot_2026-12-15"
for sport in NFL NCAAF NBA NHL NCAAB
do
  flock -x "$LAB/data/artifacts/eval.lock" "$LAB/venv/bin/python" \
    -m research.providers.openai.compare "$sport" "$DEV" || break
done
```

The command prints JSON for each sport with the input hash, evaluation window
and challenger minus baseline differences. Negative differences favor the
challenger. Record every development outcome in the shared experiment and
findings logs per the Round 1 controller schema. Request Gemini review if
both log loss and Brier improve. No automatic promotion or live execution.

The persistent Codex worker is separate. As the quant-lab user, verify
`HOME=/opt/quant-lab-v2/home/openai codex login status` before scheduling
a job. If needed, authenticate interactively with the same HOME using
`codex login --device-auth`. Confirm the service's filesystem isolation
before enabling it because the current controller disables Codex sandboxing.
