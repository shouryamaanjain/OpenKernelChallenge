#!/usr/bin/env bash
# Queue 20: snap-PL5m (tonight's scored tree + trim_idle_cache). 4 ranks, lazy loading.
#   1. pair, dummy: side a = snap-PL5, 16,384-row chunks; side b = snap-PL5m, 32,768-row passes in two pulled parts with
#      the idle-cache bound forced to 1,024 B per row (a trim at every eager SP pass): bit-identical expected
#   2. judge shape on snap-PL5m, lending + pipeline (16,384-row passes in two halves), trims forced and logged
#   3. the same with the tree's own bound: no trim expected in a short run
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL5m; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
export RIG_LAZY=1
TAG=-m1 CHUNK=16384 PGM=640 MAX_TOTAL_TOKENS=80000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_IDLE_ROW_BYTES=1024 RIG_LOG_TRIM=1 RIG_PASS_MEM=1" FLAGS_MORE="--max-prefill-tokens 16384" \
  FLAGS_MORE_B="--chunked-prefill-size 32768 --max-prefill-tokens 32768 --layernorm-sp-pipeline-min-tokens 32768 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 /work/serving/snap-PL5 $T 40000,2x16500,30000 24 > logs/m1.out 2>&1
N=sppair-tp4-e128h64-m1
st "pl20-1 PL5m against PL5, trims forced at every eager SP pass (bit-identical expected): $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$N-a $D/$N-b 2>&1 | grep -v 'bit-identical' | tr '\n' ';' | cut -c1-420) | trims logged $(grep -c 'rig: idle cache trim' logs/$N/server-b.log); $(grep -h 'rig: idle cache trim [12]:' logs/$N/server-b.log | sed 's/.*rig: //' | head -2 | tr '\n' ';' | cut -c1-200) | greedy $(grep 'greedy prefix' logs/m1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| exceptions b $(grep -c 'Scheduler hit an exception' logs/$N/server-b.log)"
TAG=-m2 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_IDLE_ROW_BYTES=1024 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-PL5m-m2.out 2>&1
st "pl20-2 PL5m judge shape (lending + pipeline), trims forced: $(grep -c 'failed=0' logs/shape-PL5m-m2.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL5m-m2/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL5m-m2/server.log); trims logged $(grep -c 'rig: idle cache trim' logs/shape-snap-PL5m-m2/server.log); $(grep 'rung' logs/shape-PL5m-m2.out | cut -c1-100 | tr '\n' ';')"
TAG=-m3 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-PL5m-m3.out 2>&1
st "pl20-3 PL5m judge shape (lending + pipeline), the tree's own bound: $(grep -c 'failed=0' logs/shape-PL5m-m3.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL5m-m3/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL5m-m3/server.log); trims logged $(grep -c 'rig: idle cache trim' logs/shape-snap-PL5m-m3/server.log); $(grep 'rung' logs/shape-PL5m-m3.out | cut -c1-100 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl20 done"
