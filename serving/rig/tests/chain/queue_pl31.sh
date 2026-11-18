#!/usr/bin/env bash
# Queue 31 (after pl30): THREE staggered parts per pass on snap-PL9p, bit-identity against chunked prefill with
# the same boundaries (the simulator puts three 16,384-row-equivalent parts at 6.19 ms per layer-chunk against 6.86
# for two and 6.17 for four). Part sizes are multiples of the rank count. Side b: a trim forced at nearly every gather.
#   1. dummy: side a chunks of 5,464 rows without the pull flag; side b passes of 16,392 rows as three pulled parts
#   2. real-like weights + lending: side a chunks of 2,048 rows; side b passes of 6,144 rows as three pulled parts
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl30 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cmp() { docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$1-a $D/$1-b 2>&1 | tr '\n' ';' | cut -c1-420; }
bad() { echo "exceptions b $(grep -c 'Scheduler hit an exception' logs/$1/server-b.log), OOM b $(grep -c OutOfMemory logs/$1/server-b.log), trims logged b $(grep -c 'rig: cache trim' logs/$1/server-b.log), three-part passes b $(grep -c 'rig: pipelined pass.* 3 parts\|3 parts' logs/$1/server-b.log)"; }
PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 TAG=-t1 CHUNK=5464 EXTRA_ENV_BOTH="RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" FLAGS_MORE="--max-prefill-tokens 5464" \
  FLAGS_MORE_B="--chunked-prefill-size 16392 --max-prefill-tokens 16392 --layernorm-sp-pipeline-part-tokens 5464 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 20000,2x16392,12000 24 > logs/t1.out 2>&1
st "pl31-1 PL9p three parts of 5,464 rows per 16,392-row pass + whole passes, trims forced (bit-identical expected): $(cmp sppair-tp4-e128h64-t1) | greedy $(grep 'greedy prefix' logs/t1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| $(bad sppair-tp4-e128h64-t1)"
env MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=2048 PGM=640 TAG=-t2 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" \
  FLAGS_MORE_B="--chunked-prefill-size 6144 --max-prefill-tokens 6144 --layernorm-sp-pipeline-part-tokens 2048 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/t2.out 2>&1
st "pl31-2 PL9p three staggered parts, real-like weights + lending, trims forced (bit-identical expected): $(cmp sppair-tp4-e128-real-t2) | greedy $(grep 'greedy prefix' logs/t2.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| $(bad sppair-tp4-e128-real-t2)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl31 done"
