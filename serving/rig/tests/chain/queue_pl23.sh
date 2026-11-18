#!/usr/bin/env bash
# Queue 23: snap-PL5n (PL5m with the pass-level bound on reserved memory, checked at pass start and at every SP
# exchange). 4 ranks, lazy loading.
#   1. pair, dummy: side a = snap-PL5, side b = snap-PL5n, both with 32,768-row passes in two pulled parts; b with the
#      pass budget forced to 1,024 B per row (a trim at nearly every exchange, also inside pipelined passes):
#      bit-identical expected, no hang
#   2. pair, real-like weights + lending, 16,384-row passes in two parts, same forcing on b: bit-identical expected
#   3. judge shape on snap-PL5n, lending + pipeline (16,384-row passes in two halves), trims forced and logged
#   4. the same with the tree's own bound
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL5n; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
export RIG_LAZY=1
pair() {  # tag, title
  N=sppair-tp4$2-$1
  st "pl23-$3 $4: $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$N-a $D/$N-b 2>&1 | tr '\n' ';' | cut -c1-520) | trims logged b $(grep -c 'rig: cache trim' logs/$N/server-b.log) (last: $(grep -h 'rig: cache trim' logs/$N/server-b.log | tail -1 | sed 's/.*rig: cache trim //' | cut -c1-110)) | greedy $(grep 'greedy prefix' logs/$1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| exceptions b $(grep -c 'Scheduler hit an exception' logs/$N/server-b.log), OOM b $(grep -c OutOfMemory logs/$N/server-b.log)"
}
TAG=-n1 CHUNK=32768 PGM=640 MAX_TOTAL_TOKENS=80000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" \
  FLAGS_MORE="--max-prefill-tokens 32768 --layernorm-sp-pipeline-min-tokens 32768 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 /work/serving/snap-PL5 $T 40000,2x16500,30000 24 > logs/n1.out 2>&1
pair n1 -e128h64 1 "PL5n against PL5, 32,768-row passes in two pulled parts + whole passes, a trim forced at nearly every exchange (bit-identical expected)"
TAG=-n2 CHUNK=16384 PGM=640 MAX_TOTAL_TOKENS=60000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" \
  FLAGS_MORE="--max-prefill-tokens 16384 --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull --layernorm-sp-lend-experts" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500,20000 24 > logs/n2.out 2>&1
pair n2 -e128-real 2 "PL5n same tree, real-like weights + lending, 16,384-row passes in two parts, trims forced on side b (bit-identical expected)"
TAG=-n3 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-PL5n-n3.out 2>&1
st "pl23-3 PL5n judge shape (lending + pipeline), trims forced: $(grep -c 'failed=0' logs/shape-PL5n-n3.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL5n-n3/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL5n-n3/server.log); trims logged $(grep -c 'rig: cache trim' logs/shape-snap-PL5n-n3/server.log); $(grep 'rung' logs/shape-PL5n-n3.out | cut -c1-100 | tr '\n' ';')"
TAG=-n4 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_SEG_MAP=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-PL5n-n4.out 2>&1
st "pl23-4 PL5n judge shape (lending + pipeline), the tree's own bound: $(grep -c 'failed=0' logs/shape-PL5n-n4.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL5n-n4/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL5n-n4/server.log); trims logged $(grep -c 'rig: cache trim' logs/shape-snap-PL5n-n4/server.log); $(grep 'rung' logs/shape-PL5n-n4.out | cut -c1-100 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl23 done"
