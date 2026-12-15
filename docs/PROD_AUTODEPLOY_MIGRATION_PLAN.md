# Production Autodeploy Safe Migration Plan (`main` → Pinned `deploy/prod`)

**Status:** Proposed for explicit human approval — **NOT deployed to `seeker-02`**.  
**Target Host:** `seeker-02` (`5.78.210.190`)  
**Verified Currently Deployed Commit:** `f2649f68d49215f44731d6a7d53381666c3b2dee` (`2026-12-15T20:54Z`)  
**Services Affected:** `polymarket-quant-dashboard.service`, `polymarket-quant-daemon.service`, `polymarket-quant-autodeploy.timer`

---

## 1. Why This Migration Is Required
Currently on `seeker-02`, `/etc/systemd/system/polymarket-quant-autodeploy.timer` triggers `/usr/local/bin/polymarket-quant-autodeploy.sh` every **60 seconds**:

```bash
#!/usr/bin/env bash
set -euo pipefail
REPO="/opt/betting-analyst-quant"
cd "$REPO"
git fetch -q origin main
LOCAL="$(git rev-parse HEAD)"
REMOTE_SHA="$(git rev-parse origin/main)"
if [ "$LOCAL" != "$REMOTE_SHA" ]; then
  git pull --ff-only origin main
  systemctl restart polymarket-quant-dashboard polymarket-quant-daemon
  echo "[autodeploy] Updated $LOCAL -> $REMOTE_SHA and restarted services at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi
```

Because Quant Lab V2 involves three AI providers (Gemini, Claude, OpenAI) merging shared research infrastructure, experiments, registries, and evaluation tooling into `main`, leaving autodeploy coupled to `origin/main` creates two unacceptable risks:
1. Every research merge to `main` automatically restarts the live dashboard and drops the active Polymarket US WebSocket L2 stream within 60 seconds.
2. Any accidental config or import regression merged to `main` would hit production immediately without a release gate.

---

## 2. Exact Proposed Architecture
- **Create a pinned production branch `deploy/prod`** initialized at the verified deployed commit `f2649f68d49215f44731d6a7d53381666c3b2dee` (and tag `prod-2026-12-15-f2649f6` as an immutable rollback anchor).
- **Replace `/usr/local/bin/polymarket-quant-autodeploy.sh`** with the hardened candidate [`deploy/hetzner-readonly/polymarket-quant-autodeploy-pinned.sh`](../deploy/hetzner-readonly/polymarket-quant-autodeploy-pinned.sh):
  - Fetches **only** `origin deploy/prod` (completely ignores `origin/main` and `research/*`).
  - **Fails closed** (`exit 3`) if tracked code files outside `data/` have uncommitted local edits.
  - **Fails closed** (`exit 5`) if `deploy/prod` is not a strict fast-forward descendant of `HEAD` (prevents accidental force-push rollouts).
  - Supports `--dry-run`, `--repo`, `--ref`, and `--restart-cmd` so every change is offline-tested before touching `seeker-02`.
- **Update systemd unit description** in `/etc/systemd/system/polymarket-quant-autodeploy.service` and `.timer` to reflect `deploy/prod`.

---

## 3. Offline Verification Completed (Zero Live Changes)
Tested in `tests/test_incumbent_freeze_and_deploy.py` using an isolated temporary bare origin repo + simulated `/opt/betting-analyst-quant` clone:
1. **Commits pushed to `main` are completely ignored** — `HEAD` stays on `deploy/prod` and the restart command is **never** invoked.
2. **Fast-forward promotion on `deploy/prod`** updates `HEAD` cleanly and invokes the restart hook once.
3. **`--dry-run` mode** prints the exact transition without modifying `HEAD` or restarting services.
4. **Dirty tracked code file** fails closed (`exit 3`, zero restarts); runtime changes under `data/` are tolerated so live ledgers never block valid deploys.
5. **Non-fast-forward / force-pushed `deploy/prod`** fails closed (`exit 5`, zero restarts).
6. **Rollback test** confirms deterministic rollback to `f2649f68d49215f44731d6a7d53381666c3b2dee` via explicit operator command.

---

## 4. Exact Execution Steps (ONLY After Explicit Human Approval)

### Step A — Create Pinned Branch & Rollback Tag on GitHub
```bash
git checkout f2649f68d49215f44731d6a7d53381666c3b2dee
git branch deploy/prod f2649f68d49215f44731d6a7d53381666c3b2dee
git tag -a prod-2026-12-15-f2649f6 -m "Frozen production baseline before Quant Lab V2" f2649f68d49215f44731d6a7d53381666c3b2dee
git push origin deploy/prod prod-2026-12-15-f2649f6
```
*(Recommended GitHub branch protection on `deploy/prod`: require PR approval from `nshempstead1`, disallow force pushes, restrict pushes to maintainer only.)*

### Step B — Switch `seeker-02` Checkout & Install Pinned Script (Zero-Downtime)
```bash
# 1. Pause timer during switchover (services remain running uninterrupted)
systemctl stop polymarket-quant-autodeploy.timer

# 2. Backup existing script
cp -a /usr/local/bin/polymarket-quant-autodeploy.sh /usr/local/bin/polymarket-quant-autodeploy.sh.bak.20261215

# 3. Point /opt/betting-analyst-quant local branch to deploy/prod at the SAME commit (f2649f6)
cd /opt/betting-analyst-quant
git fetch origin deploy/prod
git checkout -B deploy/prod origin/deploy/prod

# 4. Install hardened pinned script and dry-run verify
install -m 0755 deploy/hetzner-readonly/polymarket-quant-autodeploy-pinned.sh /usr/local/bin/polymarket-quant-autodeploy.sh
/usr/local/bin/polymarket-quant-autodeploy.sh --dry-run

# 5. Re-enable timer and verify services stay active without unnecessary restart
systemctl start polymarket-quant-autodeploy.timer
systemctl status polymarket-quant-autodeploy.timer polymarket-quant-dashboard polymarket-quant-daemon --no-pager
```

### Step C — How Future Approved Production Releases Work
1. Quant Lab V2 work merges into `main` freely without disturbing live production.
2. When a release is explicitly approved for production, fast-forward `deploy/prod` to the approved commit SHA (and tag `prod-YYYY-MM-DD-<sha>`), then push `deploy/prod`.
3. `seeker-02` deploys only that approved commit within 60 seconds.

---

## 5. Rollback Procedure (< 30 Seconds)
If anything behaves unexpectedly during or after migration:
```bash
systemctl stop polymarket-quant-autodeploy.timer
cp -a /usr/local/bin/polymarket-quant-autodeploy.sh.bak.20261215 /usr/local/bin/polymarket-quant-autodeploy.sh
cd /opt/betting-analyst-quant
git checkout -B main prod-2026-12-15-f2649f6
systemctl restart polymarket-quant-dashboard polymarket-quant-daemon
systemctl start polymarket-quant-autodeploy.timer
```
