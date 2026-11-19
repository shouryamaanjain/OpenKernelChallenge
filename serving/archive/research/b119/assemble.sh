#!/usr/bin/env bash
# b119 L0 (CPU only): assemble the candidate "PL9q12s + lookup substitution" and prove its shape.
#   assemble.sh [CAND_TREE] [OUT_PATCH]      env BASE_TREE (research/b114/tree-q12s) ASTRA (wt-astra-dp, read only)
# 1. CAND = cp -a BASE_TREE; the five lookup files copied from ASTRA (nothing else).
# 2. Patch with rig/build_patch.sh (git diff --cached 297e54fd -- python/sglang, as PL9q12; never -U1) on a scratch
#    worktree; the formatter's result is copied back into CAND (and reported if it changed an ASTRA file).
# 3. check_cand.py: size, fresh apply, line length, ASCII, paths, identity outside the five, .cuh identity (L3).
set -euo pipefail
S=/home/ubuntu/okc-work/serving; B=$S/research/b119
BASE_TREE=${BASE_TREE:-$S/research/b114/tree-q12s}; ASTRA=${ASTRA:-$S/wt-astra-dp}
CAND=$(realpath -m ${1:-$B/tree-cand}); OUT=$(realpath -m ${2:-$B/patch-cand.diff})
FILES="python/sglang/kernels/ops/speculative/dflash.py python/sglang/srt/models/dflash.py python/sglang/srt/speculative/dflash_worker_v2.py python/sglang/srt/speculative/dflash_disaggregation.py python/sglang/srt/environ.py"
echo "=== L0 $(date -u +%T): base $BASE_TREE, lookup files from $ASTRA, candidate $CAND"
# Anything ASTRA changes outside the five files would be missing from the candidate: say so loudly.
others=$(diff -rq $S/wt-codex-q12/python/sglang $ASTRA/python/sglang -x __pycache__ -x '*.pyc' 2>&1 | grep -v -F "$(for f in $FILES; do echo "${f#python/sglang/}"; done)" || true)
[[ -z $others ]] && echo "ASTRA differs from PL9q12 (wt-codex-q12) only in the five files (or not at all in some)" || { echo "WARNING: ASTRA ALSO DIFFERS HERE (NOT COPIED):"; echo "$others"; }
# servers leave root-owned __pycache__ files in a tree they ran: remove the old candidate through the container
docker exec okc-serve rm -rf ${CAND/\/home\/ubuntu\/okc-work\//\/work\/}; rm -rf $CAND
cp -a $BASE_TREE $CAND; rm -f $CAND/.git
for f in $FILES; do cp $ASTRA/$f $CAND/$f; done
W=/tmp/b119-wt
git -C $S/sglang worktree remove --force $W > /dev/null 2>&1 || true; rm -rf $W; git -C $S/sglang worktree prune
git -C $S/sglang worktree add --detach $W 297e54fd > /dev/null 2>&1
rsync -a --delete --exclude __pycache__ $CAND/python/sglang/ $W/python/sglang/
$S/rig/build_patch.sh $W $OUT
for f in $FILES; do cmp -s $W/$f $CAND/$f || echo "NOTE: the formatter (ruff / isort in build_patch.sh) changed $f; the candidate takes the formatted file"; done
rsync -a --exclude __pycache__ $W/python/sglang/ $CAND/python/sglang/
git -C $S/sglang worktree remove --force $W; git -C $S/sglang worktree prune
python3 $B/check_cand.py $CAND $OUT $BASE_TREE
