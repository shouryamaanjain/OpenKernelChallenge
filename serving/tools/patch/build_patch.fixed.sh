#!/usr/bin/env bash
# Write a worktree's changes against the base commit as a patch file and check it against the patch rules.
#   build_patch.sh WORKTREE OUT.diff      e.g. build_patch.sh ../wt-sp2 ../patch-I.diff
set -euo pipefail
WT=$(realpath "$1"); OUT=$(realpath "$2")
SERVING=/home/ubuntu/okc-work/serving
BASE=297e54fd
cd $WT
changed=$(git status --short -- python/sglang | awk '{print $NF}' | grep '\.py$' || true)
# Paths deleted in the working tree (item b's swap.py: "AD") have nothing to format or sort.
changed=$(for f in $changed; do if [[ -f $f ]]; then echo "$f"; fi; done)
if [[ -n $changed ]]; then
  uvx ruff@0.15.1 format $changed | tail -1
  uvx isort@7.0.0 $changed
  uvx ruff@0.15.1 check $changed | tail -1 || true  # upstream arg_groups files carry F722 findings
fi
git add -A python/sglang
git diff --cached $BASE -- python/sglang > $OUT
ls -l $OUT
echo "sha256 prefix: $(sha256sum $OUT | cut -c1-16)"
echo "size: $(stat -c %s $OUT) B (judge cap 409,600; own margin 400,000: $(( $(stat -c %s $OUT) <= 400000 ? 1 : 0 )))"
echo "added lines over 400 chars: $(awk 'length($0) > 400 && /^\+/' $OUT | wc -l)"
echo "forbidden words: $(grep -c 'KC_RESULT\|KC_SERVING\|/kc-root\|result_secret\|serviceaccount' $OUT || true)"
echo "files: $(grep -c '^diff --git' $OUT); outside python/sglang or under model_loader: $(grep '^diff --git' $OUT | grep -vc ' a/python/sglang/' || true) / $(grep '^diff --git' $OUT | grep -c 'srt/model_loader/' || true)"
rm -rf /tmp/chkP; git -C $SERVING/sglang worktree prune
git -C $SERVING/sglang worktree add --detach /tmp/chkP $BASE > /dev/null 2>&1 || { echo "APPLY CHECK NOT RUN: cannot create the base worktree"; exit 5; }
(cd /tmp/chkP && git apply --check $OUT && git apply $OUT && echo "applies cleanly to $BASE" &&
  diff -r -q python/sglang $WT/python/sglang -x __pycache__ -x '*.so' -x '*.pyc' | head -3; echo "(no lines above = tree identical to the worktree)")
git -C $SERVING/sglang worktree remove --force /tmp/chkP
