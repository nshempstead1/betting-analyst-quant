#!/usr/bin/env bash
# Quant Lab V2 Isolated Server Provisioning Script (Template — NOT Deployed)
#
# Creates `/opt/quant-lab-v2`, unprivileged `quant-lab` user, isolated 0700 provider
# homes & env dirs, 3 separate git worktrees, read-only immutable data mount,
# auditor-only 0700 holdout vault, isolated Python research venv, and optional
# official OpenAI Codex & Gemini CLI installs.
#
# Supports `--dry-run` (default safe check). DO NOT execute on seeker-02 without
# explicit operator approval after `deploy/prod` autodeploy migration.

set -euo pipefail

DRY_RUN=0
INSTALL_CLIS=0
BASE_DIR="${QUANT_LAB_BASE:-/opt/quant-lab-v2}"
REPO_URL="${QUANT_LAB_REPO_URL:-https://github.com/nshempstead1/betting-analyst-quant.git}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --install-clis) INSTALL_CLIS=1; shift ;;
    --base) BASE_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

run() {
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] $*"
  else
    eval "$@"
  fi
}

echo "=== Quant Lab V2 Provisioning (base=$BASE_DIR dry_run=$DRY_RUN) ==="

# 1. Create unprivileged system user `quant-lab` (zero sudo, zero access to /etc/polymarket-quant-*.env)
if ! id -u quant-lab >/dev/null 2>&1; then
  run "useradd --system --create-home --home-dir $BASE_DIR/home/controller --shell /bin/bash quant-lab"
fi

# 2. Directory tree with strict least-privilege permissions
run "mkdir -p $BASE_DIR/{workspaces,home/{controller,openai,claude,gemini},data/{immutable,holdout,artifacts},state} /etc/quant-lab-v2"
run "chown -R quant-lab:quant-lab $BASE_DIR/workspaces $BASE_DIR/home $BASE_DIR/data/artifacts $BASE_DIR/state"
run "chmod 0700 $BASE_DIR/home/openai $BASE_DIR/home/claude $BASE_DIR/home/gemini"
# Immutable data: root writes, quant-lab reads ONLY (0550)
run "chown root:quant-lab $BASE_DIR/data/immutable && chmod 0550 $BASE_DIR/data/immutable"
# Holdout vault: auditor/root ONLY (0700 — NEVER readable by quant-lab!)
run "chown root:root $BASE_DIR/data/holdout && chmod 0700 $BASE_DIR/data/holdout"
# Provider env directory (0750 root:quant-lab, individual files 0600 quant-lab:quant-lab)
run "chown root:quant-lab /etc/quant-lab-v2 && chmod 0750 /etc/quant-lab-v2"

# 3. Shared bare mirror + 3 isolated provider git worktrees
if [ ! -d "$BASE_DIR/repo.git" ]; then
  run "sudo -u quant-lab git clone --bare $REPO_URL $BASE_DIR/repo.git"
fi
for prov in openai claude gemini; do
  if [ ! -d "$BASE_DIR/workspaces/$prov/.git" ] && [ ! -f "$BASE_DIR/workspaces/$prov/.git" ]; then
    run "sudo -u quant-lab git -C $BASE_DIR/repo.git worktree add -B research/$prov/main $BASE_DIR/workspaces/$prov main"
  fi
done

# 4. Isolated Python research venv (zero impact on /opt/betting-analyst-quant/.venv)
if [ ! -x "$BASE_DIR/venv/bin/python" ]; then
  run "sudo -u quant-lab python3 -m venv $BASE_DIR/venv"
  run "sudo -u quant-lab $BASE_DIR/venv/bin/pip install --upgrade pip"
  run "sudo -u quant-lab $BASE_DIR/venv/bin/pip install polars duckdb pyarrow pandas numpy scipy scikit-learn xgboost"
fi

# 5. Optional official OpenAI Codex & Gemini CLIs (Claude Code 2.1.323 already installed globally)
if [ "$INSTALL_CLIS" -eq 1 ]; then
  run "npm install -g @openai/codex @google/gemini-cli"
fi

echo "=== Provisioning complete (no services started; install systemd units separately after provider auth) ==="
