#!/usr/bin/env bash
# Queue 24 (after pl23): snap-PL9n = PL9a (in-place partial sums, o_proj pulled, staggered start for more than two
# parts) + the pass-level bound on reserved memory. 4 ranks, lazy loading. Pairs: side a without the pull flag,
# RIG_RS_SUM=1 on both sides, side b with a trim forced at nearly every exchange: bit-identical expected.
# side b with trims forced at every eager SP pass: bit-identical expected.
#   1. two-part passes + whole passes, dummy
#   2. four staggered parts, real-like weights + lending
#   3. judge shape, lending + pull (16,384-row passes in two parts), the tree's own bound
#   4. judge shape, no lending, whole first turns as one pass of staggered parts, trims forced
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9n; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl23 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cmp() { docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$1-a $D/$1-b 2>&1 | tr '\n' ';' | cut -c1-420; }
bad() { echo "exceptions b $(grep -c 'Scheduler hit an exception' logs/$1/server-b.log), OOM b $(grep -c OutOfMemory logs/$1/server-b.log), trims b $(grep -c 'rig: cache trim' logs/$1/server-b.log)"; }
PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 TAG=-q1 CHUNK=8192 EXTRA_ENV_BOTH="RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 20000,2x16384,20000 24 > logs/q1.out 2>&1
st "pl24-1 PL9n two-part passes + whole passes, trims forced (bit-identical expected): $(cmp sppair-tp4-e128h64-q1) | greedy $(grep 'greedy prefix' logs/q1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| $(bad sppair-tp4-e128h64-q1)"
env MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=2048 PGM=640 TAG=-q2 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" \
  FLAGS_MORE_B="--chunked-prefill-size 8192 --max-prefill-tokens 8192 --layernorm-sp-pipeline-part-tokens 2048 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/q2.out 2>&1
st "pl24-2 PL9n four staggered parts, real-like weights + lending, trims forced (bit-identical expected): $(cmp sppair-tp4-e128-real-q2) | greedy $(grep 'greedy prefix' logs/q2.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| $(bad sppair-tp4-e128-real-q2)"
TAG=-q3 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9n-q3.out 2>&1
st "pl24-3 PL9n judge shape (lending + pull, two parts), the tree's own bound: $(grep -c 'failed=0' logs/shape-PL9n-q3.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL9n-q3/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL9n-q3/server.log); trims $(grep -c 'rig: cache trim' logs/shape-snap-PL9n-q3/server.log); $(grep 'rung' logs/shape-PL9n-q3.out | cut -c1-100 | tr '\n' ';')"
TAG=-q4 RUNGS="1 4" FIRST1=30000 FIRST4=6000 TURNS=6 KV=50000 PGM=640 CHUNK=65536 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T \
  --max-prefill-tokens 65536 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9n-q4.out 2>&1
st "pl24-4 PL9n judge shape, whole first turns as one pass of staggered parts, trims forced: $(grep -c 'failed=0' logs/shape-PL9n-q4.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL9n-q4/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL9n-q4/server.log); trims $(grep -c 'rig: cache trim' logs/shape-snap-PL9n-q4/server.log); $(grep 'rung' logs/shape-PL9n-q4.out | cut -c1-100 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl24 done"
