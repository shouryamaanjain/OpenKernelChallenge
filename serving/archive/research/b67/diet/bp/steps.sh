#!/usr/bin/env bash
# Batch 67: rig/build_patch.sh's steps up to the patch file, on a scratch tree (no apply check, no /tmp worktree),
# with the pinned binaries in place of `uvx ruff@0.15.1` / `uvx isort@7.0.0` (same versions, no network).
#   steps.sh TREE OUT FIXED   FIXED=1 adds the two-line fix (skip paths that no longer exist)
set -euo pipefail
WT=$(realpath "$1"); OUT=$(realpath "$2"); FIXED=$3
RUFF=/home/ubuntu/.cache/uv/archive-v0/79FqZcbtA8cx42bH/bin/ruff
ISORT=/home/ubuntu/.cache/uv/archive-v0/F2f4-Uqn_vCFsNC1/bin/isort
BASE=297e54fd
cd $WT
changed=$(git status --short -- python/sglang | awk '{print $NF}' | grep '\.py$' || true)
if [[ $FIXED == 1 ]]; then
# Deleted paths (item b's swap.py) have nothing to format or sort.
changed=$(for f in $changed; do if [[ -f $f ]]; then echo "$f"; fi; done)
fi
if [[ -n $changed ]]; then
  $RUFF format $changed | tail -1
  $ISORT $changed
  $RUFF check $changed | tail -1 || true  # upstream arg_groups files carry F722 findings
fi
git add -A python/sglang
git diff --cached $BASE -- python/sglang > $OUT
ls -l $OUT
echo "sha256 prefix: $(sha256sum $OUT | cut -c1-16)"
