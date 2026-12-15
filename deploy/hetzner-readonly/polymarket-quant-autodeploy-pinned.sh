#!/usr/bin/env bash
# Production Autodeploy Script (Pinned Release Branch/Tag — Candidate for Approval)
#
# Replaces direct `origin/main` tracking with an explicit pinned release branch
# (`deploy/prod` by default) or release tag so Quant Lab V2 research merges into
# `main` NEVER auto-deploy or restart live services on `seeker-02`.
#
# Safety guarantees:
#   - Fails closed if the local working tree has tracked modifications (unless data/* only)
#   - Strictly fast-forward only (`git merge --ff-only`)
#   - Ignores all commits on `main` or `research/*`
#   - Supports `--dry-run`, `--repo`, `--ref`, and `--restart-cmd` for offline testing
#
# DO NOT install to /usr/local/bin/polymarket-quant-autodeploy.sh without explicit
# operator approval per docs/PROD_AUTODEPLOY_MIGRATION_PLAN.md.

set -euo pipefail

REPO="${QUANT_DEPLOY_REPO:-/opt/betting-analyst-quant}"
REMOTE="${QUANT_DEPLOY_REMOTE:-origin}"
DEPLOY_REF="${QUANT_DEPLOY_REF:-deploy/prod}"
RESTART_CMD="${QUANT_DEPLOY_RESTART_CMD:-systemctl restart polymarket-quant-dashboard polymarket-quant-daemon}"
DRY_RUN=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --repo)
      REPO="$2"
      shift 2
      ;;
    --remote)
      REMOTE="$2"
      shift 2
      ;;
    --ref)
      DEPLOY_REF="$2"
      shift 2
      ;;
    --restart-cmd)
      RESTART_CMD="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift 1
      ;;
    *)
      echo "[autodeploy] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ ! -d "$REPO/.git" ]; then
  echo "[autodeploy] ERROR: $REPO is not a git repository" >&2
  exit 1
fi

cd "$REPO"

# Refuse to deploy if tracked code files (outside runtime data/) are dirty
DIRTY_CODE="$(git status --porcelain --untracked-files=no -- ':!data/')"
if [ -n "$DIRTY_CODE" ]; then
  echo "[autodeploy] FAIL-CLOSED: tracked code files have uncommitted local changes:" >&2
  echo "$DIRTY_CODE" >&2
  exit 3
fi

# Fetch ONLY the pinned production ref (never `main`)
if ! git fetch -q "$REMOTE" "$DEPLOY_REF"; then
  echo "[autodeploy] FAIL-CLOSED: unable to fetch $REMOTE/$DEPLOY_REF" >&2
  exit 4
fi

LOCAL="$(git rev-parse HEAD)"
TARGET_SHA="$(git rev-parse FETCH_HEAD)"

if [ "$LOCAL" = "$TARGET_SHA" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[autodeploy][dry-run] Up to date on $DEPLOY_REF ($LOCAL)"
  fi
  exit 0
fi

# Verify strict fast-forward ancestry before touching HEAD
if ! git merge-base --is-ancestor "$LOCAL" "$TARGET_SHA"; then
  echo "[autodeploy] FAIL-CLOSED: $TARGET_SHA ($DEPLOY_REF) is NOT a fast-forward descendant of $LOCAL (manual intervention required)" >&2
  exit 5
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[autodeploy][dry-run] Would fast-forward $LOCAL -> $TARGET_SHA ($REMOTE/$DEPLOY_REF) and run: $RESTART_CMD"
  exit 0
fi

git merge --ff-only --quiet "$TARGET_SHA"
eval "$RESTART_CMD"
echo "[autodeploy] Updated $LOCAL -> $TARGET_SHA ($REMOTE/$DEPLOY_REF) and restarted services at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
