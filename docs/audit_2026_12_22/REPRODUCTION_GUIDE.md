# Independent Reproduction & Verification Guide
**Generated (UTC):** `2026-12-22T18:47:33Z`
**Integrity Checks Passed:** `52 / 52`

## 1. Standalone Verification (No Model Retraining Required)
Independently reconstructs all headline Log-Loss, Brier, Margin MAE (incl. pushes), Vegas MAE (incl. pushes), and pairwise correlation matrices directly from `predictions/*.csv`:
```bash
python3 verification/verify_package.py .
```

## 2. Automated Anti-Leakage & Audit Integrity Regression Suite
```bash
PYTHONPATH=src:. python3 -m unittest discover -s tests -v
```

## 3. Full Server-Side Re-Execution (Hetzner `seeker-02`, Isolated Read-Only)
```bash
cd /opt/quant-v2-independent-audit/code
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=/opt/quant-v2-independent-audit/code/src:/opt/quant-v2-independent-audit/code \
  /opt/betting-analyst-quant/.venv/bin/python scripts/run_independent_audit.py --job all
/opt/betting-analyst-quant/.venv/bin/python scripts/build_audit_reports.py /opt/quant-v2-independent-audit/quant-v2-independent-audit
/opt/betting-analyst-quant/.venv/bin/python scripts/verify_audit_package.py /opt/quant-v2-independent-audit/quant-v2-independent-audit
```
