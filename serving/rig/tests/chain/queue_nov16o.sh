#!/usr/bin/env bash
# Rig queue of Nov 16, fifteenth version: what made the 1,300-row forward of step 5r differ with the pull flag
# (real-like weights, first eager SP forward after load, rel L2 1.16 at the last layer, 6.8e-2 at the first tap)?
# Block-wise GEMMs are NOT it (tests/block_gemm_bits.py: 22 of 22 sizes bit-identical to one F.linear), and the
# same forward differs by the same amounts between two runs WITHOUT the flag that differ in the o_proj flag.
# Runs after queue n. Real-like weights, lending on both sides, pool 45K, prefill graphs to 640 rows, lazy loading.
#   1. determinism: the 5r prompts with NO pull flag on both sides (a against 5r's own side a, b a second run)
#   2. order: prompts 9000,1300,20000 without / with the pull flag (the 1,300-row forward no longer first)
#   3. the 5r prompts with the pull flag on BOTH sides (is the pulled form reproducible run to run?)
cd /home/ubuntu/okc-work/serving/rig
N=CE5; T=/work/serving/snap-$N; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
until grep -q "queue n done" logs/chain-np.status 2> /dev/null; do sleep 30; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
pair() {  # tag, lengths, flags of side b, flags of both sides; RIG_PULL_CHECK logs input / output bit checks of the pulled calls
  MAX_TOTAL_TOKENS=45000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_PULL=1 RIG_PULL_CHECK=1" \
    TAG=$1 PGM=640 FLAGS_MORE="--layernorm-sp-lend-experts $4" FLAGS_MORE_B="$3" \
    tests/run_sp_tree_pair.sh 4 -e128-real $T $T $2 24 > logs/chain-$N-pull.$1.out 2>&1
}
first() {  # per-dump bit comparison of two runs
  docker exec okc-serve python3 -I -c "
import glob, os, sys, torch
a, b = sys.argv[1:3]
out = []
for f in sorted(glob.glob(a + '/hs-*.pt')):
    g = os.path.join(b, os.path.basename(f))
    if not os.path.exists(g):
        out.append(os.path.basename(f) + ' missing'); continue
    x, y = torch.load(f).float(), torch.load(g).float()
    out.append('%s %d rows %s' % (os.path.basename(f)[:-3], x.shape[0], 'same' if x.shape == y.shape and bool((x == y).all()) else 'rel %.1e' % float((x - y).norm() / x.norm()) if x.shape == y.shape else 'shape'))
print('; '.join(out))" "$1" "$2" 2>&1 | tail -1 | cut -c1-330
}
# 0. no real weights: dummy pair with every pass eager (prefill graphs to 640 rows) at small shard sizes, without /
#    with the flag, the check on: which sizes differ, and whether inputs or GEMM outputs differ inside the server.
MAX_TOTAL_TOKENS=45000 EXTRA_ENV_MORE="RIG_LOG_PULL=1 RIG_PULL_CHECK=1" TAG=-dz$N PGM=640 FLAGS_MORE_B="--layernorm-sp-pull-gather 1" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 1100,1300,1500,2000,2600,3616 24 > logs/chain-$N-pull.-dz$N.out 2>&1
st "o0 dummy, eager passes of 1,100-3,616 rows, without / with the pull flag: $(first $D/sppair-tp4-e128h64-dz$N-a $D/sppair-tp4-e128h64-dz$N-b) | checks: $(grep -h 'rig: pull check' logs/sppair-tp4-e128h64-dz$N/server-b.log | sed 's/.*rig: pull check //' | awk '$3 == 0' | sed -n '13,20p' | cut -c1-150 | tr '\n' ';')"
pair -da$N 1300,9000,20000 "" ""
st "o1 determinism, no pull flag on either side: a vs b $(first $D/sppair-tp4-e128-real-da$N-a $D/sppair-tp4-e128-real-da$N-b) | a vs 5r's a $(first $D/sppair-tp4-e128-real-da$N-a /work/serving/rig/keep/plqCE5-a)"
pair -db$N 9000,1300,20000 "--layernorm-sp-pull-gather 1" ""
st "o2 1,300-row prompt second, without / with the pull flag: $(first $D/sppair-tp4-e128-real-db$N-a $D/sppair-tp4-e128-real-db$N-b) | checks: $(grep -h 'rig: pull check' logs/sppair-tp4-e128-real-db$N/server-b.log | sed 's/.*rig: pull check //' | awk '$3 == 0' | sed -n '13,18p' | cut -c1-150 | tr '\n' ';')"
pair -dc$N 1300,9000,20000 "" "--layernorm-sp-pull-gather 1"
st "o3 pull flag on both sides: a vs b $(first $D/sppair-tp4-e128-real-dc$N-a $D/sppair-tp4-e128-real-dc$N-b) | a vs 5r's b $(first $D/sppair-tp4-e128-real-dc$N-a /work/serving/rig/keep/plqCE5-b) | checks: $(grep -h 'rig: pull check' logs/sppair-tp4-e128-real-dc$N/server-a.log | sed 's/.*rig: pull check //' | awk '$3 == 0' | sed -n '13,18p' | cut -c1-150 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue o done"
