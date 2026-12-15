# Quant Lab V2 Server Isolation Templates (`seeker-02`)

**Status:** Repository templates only — **NOT deployed to `seeker-02`**.

## Design Constraints (Verified on `seeker-02`)
- **Host:** 4 vCPU, 7.6 GiB RAM (`3.8 GiB` available; OpenClaw uses `2.71 GB` RSS), 127 GB free disk.
- **No Interference:** Must never compete with or restart `hq-api`, `corpus-matters-demo`, `postgresql@16-main`, `openclaw`, `polymarket-quant-dashboard`, or `polymarket-quant-daemon`.
- **Serialized Execution:** `flock -x /opt/quant-lab-v2/data/artifacts/eval.lock` ensures only one Python evaluation job runs at a time, capped at `1.5 GiB` RAM (`MemoryMax=1536M`) and `150%` CPU (`OMP_NUM_THREADS=2`).
- **Hard Secret Boundary:** Dedicated unprivileged user `quant-lab` with `InaccessiblePaths` covering `/etc/polymarket-quant-account.env`, `/etc/polymarket-quant-odds.env`, `/root`, and `/opt/quant-lab-v2/data/holdout`.
- **Provider Topology:** Gemini, Claude, and OpenAI author code in their own environments via GitHub branches (`research/<provider>/*`); `seeker-02` runs deterministic Python research/evaluation workloads only (no provider API credentials on the server).
