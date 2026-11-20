#!/usr/bin/env bash
# Build a patch file from a full tree against the pristine base 297e54fd, without touching any shared git repo.
#   mkpatch.sh TREE OUT.diff
# Equivalent to rig/build_patch.sh's "git add -A python/sglang; git diff --cached 297e54fd -- python/sglang" (default
# 3-line context, 7-char index abbreviations, __pycache__ excluded), minus its formatter step: the tree is taken as is.
# The base comes from `git archive` of rig/upstream/base-wt (HEAD = 297e54fd) into a private scratch repository; the
# root .gitignore is included so that `git add -A` ignores what the original worktree ignored.
set -euo pipefail
S=/home/ubuntu/okc-work/serving
TREE=$(realpath "$1"); OUT=$(realpath -m "$2")
head=$(git -C $S/rig/upstream/base-wt rev-parse HEAD)
[[ $head == 297e54fd* ]] || { echo "base-wt HEAD is $head, not 297e54fd"; exit 3; }
SCR=$(mktemp -d $S/research/b127/assembler/scratch.XXXX)
trap 'rm -rf "$SCR"' EXIT
git -C $S/rig/upstream/base-wt archive HEAD python/sglang .gitignore | tar -x -C $SCR
cd $SCR
git init -q
git -c user.name=asm -c user.email=asm@localhost -c commit.gpgsign=false add -A
git -c user.name=asm -c user.email=asm@localhost -c commit.gpgsign=false commit -q -m base
rsync -a --delete --exclude __pycache__ $TREE/python/sglang/ $SCR/python/sglang/
git add -A python/sglang
git -c core.abbrev=7 -c diff.noprefix=false -c diff.mnemonicPrefix=false -c diff.algorithm=myers -c diff.renames=false \
  diff --cached HEAD -- python/sglang > $OUT
echo "$OUT: $(stat -c %s $OUT) B sha256 $(sha256sum $OUT | cut -c1-16)"
