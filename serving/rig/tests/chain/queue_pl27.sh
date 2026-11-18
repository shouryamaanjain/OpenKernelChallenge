#!/usr/bin/env bash
# Queue 27 (after pl26): snap-PL5p / snap-PL9p = PL5n / PL9n with the bound read from memory_stats_as_nested_dict
# (10 us instead of 70-150 for memory_reserved) and checked at the pass start and at all-gathers only. Same steps as
# pl23 / pl24, 4 ranks, lazy loading; forcing = pass budget 1,024 B per row on side b (a trim at nearly every gather).
#   1. PL5p against PL5: 32,768-row passes in two pulled parts + whole passes, dummy            (bit-identical)
#   2. PL9p pair (side a without the pull flag, RIG_RS_SUM=1 both): two-part + whole passes     (bit-identical)
#   3. PL9p pair: four staggered parts, real-like weights + lending                             (bit-identical)
#   4. PL9p judge shape, lending + pull, two parts, the tree's own bound
#   5. PL5p judge shape, lending + pipeline, the tree's own bound
#   6. PL9p host time, two parts of 16,384 rows (against pl26-3 on PL9n)
cd /home/ubuntu/okc-work/serving/rig
D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl26 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
bad() { echo "exceptions b $(grep -c 'Scheduler hit an exception' logs/$1/server-b.log), OOM b $(grep -c OutOfMemory logs/$1/server-b.log), trims logged b $(grep -c 'rig: cache trim' logs/$1/server-b.log)"; }
T=/work/serving/snap-PL5p
TAG=-s1 CHUNK=32768 PGM=640 MAX_TOTAL_TOKENS=80000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" \
  FLAGS_MORE="--max-prefill-tokens 32768 --layernorm-sp-pipeline-min-tokens 32768 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 /work/serving/snap-PL5 $T 40000,2x16500,30000 24 > logs/s1.out 2>&1
N=sppair-tp4-e128h64-s1
st "pl27-1 PL5p against PL5, 32,768-row passes in two pulled parts + whole passes, trims forced (bit-identical expected): $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$N-a $D/$N-b 2>&1 | grep -c 'bit-identical') of 8 dumps bit-identical, $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$N-a $D/$N-b 2>&1 | grep -c 'differ') differ | greedy $(grep 'greedy prefix' logs/s1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| $(bad $N)"
T=/work/serving/snap-PL9p
cmp() { docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$1-a $D/$1-b 2>&1 | tr '\n' ';' | cut -c1-420; }
PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 TAG=-s2 CHUNK=8192 EXTRA_ENV_BOTH="RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 20000,2x16384,20000 24 > logs/s2.out 2>&1
st "pl27-2 PL9p two-part passes + whole passes, trims forced (bit-identical expected): $(cmp sppair-tp4-e128h64-s2) | greedy $(grep 'greedy prefix' logs/s2.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| $(bad sppair-tp4-e128h64-s2)"
env MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=2048 PGM=640 TAG=-s3 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048 RIG_PASS_ROW_BYTES=1024 RIG_LOG_TRIM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" \
  FLAGS_MORE_B="--chunked-prefill-size 8192 --max-prefill-tokens 8192 --layernorm-sp-pipeline-part-tokens 2048 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/s3.out 2>&1
st "pl27-3 PL9p four staggered parts, real-like weights + lending, trims forced (bit-identical expected): $(cmp sppair-tp4-e128-real-s3) | greedy $(grep 'greedy prefix' logs/s3.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| $(bad sppair-tp4-e128-real-s3)"
TAG=-s4 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9p-s4.out 2>&1
st "pl27-4 PL9p judge shape (lending + pull, two parts), the tree's own bound: $(grep -c 'failed=0' logs/shape-PL9p-s4.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL9p-s4/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL9p-s4/server.log); trims $(grep -c 'rig: cache trim' logs/shape-snap-PL9p-s4/server.log); $(grep 'rung' logs/shape-PL9p-s4.out | cut -c1-100 | tr '\n' ';')"
T=/work/serving/snap-PL5p
TAG=-s5 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-PL5p-s5.out 2>&1
st "pl27-5 PL5p judge shape (lending + pipeline), the tree's own bound: $(grep -c 'failed=0' logs/shape-PL5p-s5.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL5p-s5/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL5p-s5/server.log); trims $(grep -c 'rig: cache trim' logs/shape-snap-PL5p-s5/server.log); $(grep 'rung' logs/shape-PL5p-s5.out | cut -c1-100 | tr '\n' ';')"
T=/work/serving/snap-PL9p
TAG=-s6 RUNGS="1" FIRST1=40000 TURNS=2 KV=50000 PGM=640 CHUNK=32768 EXTRA_ENV="RIG_HOST_TIME=1" tests/judge_shape_repro.sh $T \
  --max-prefill-tokens 32768 --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull > logs/shape-PL9p-s6.out 2>&1
st "pl27-6 PL9p host time, two parts of 16,384 rows, no lending: $(grep -c 'failed=0' logs/shape-PL9p-s6.out) of 1 rungs clean; rank 0: $(grep -h 'rig: host time' logs/shape-snap-PL9p-s6/server.log | awk 'NR%4==1' | sed -n '2p;$p' | sed 's/.*rig: host time: //' | cut -c1-430 | tr '\n' '|')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl27 done"
