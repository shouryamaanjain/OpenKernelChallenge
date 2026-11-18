#!/usr/bin/env bash
# Pipelined SP passes, queue 9 (after pl8): tomorrow's tree snap-PL6a = PL5 + up to four parts per pass (each at
# least half the threshold) + layer-start ordering between the parts + one flat target view per pulled exchange +
# a pass the upstream split refuses runs unpipelined. 4 ranks, lazy loading.
#   1. two parts (tonight's shape), dummy, pull: 8,192-row chunks vs 16,384-row passes        (bit-identical)
#   2. FOUR parts, dummy, pull: 4,096-row chunks vs 16,384-row passes cut in four             (bit-identical)
#   3. three parts of unequal size (12,345 rows from 8,192): same tree without the pipeline   (near-equal: other row partition)
#   4. four parts, real-like weights + lending, collectives on part streams: 2,048-row chunks vs 8,192-row passes (bit-identical)
#   5. the same with the pull transport and the exact sum check
#   6. judge shape, lending + pipeline pull: 16,384-row passes in two parts, then in four parts (threshold 8,192)
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL6a; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl8 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cat_diff() { docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$1-a $D/$2-b 2>&1 | grep -v "bit-identical" | tr '\n' ';' | cut -c1-520; }
facts() { grep -h "rig: pipelined pass\|rig: pipeline sum check\|SP pipeline" logs/$1/server-b.log | sed 's/.*rig: //; s/.*\] SP pipeline/SP pipeline/' | sort | uniq -c | sort -rn | head -${2:-3} | tr '\n' ';' | cut -c1-480; }
greedy() { grep 'greedy prefix' logs/$1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' '; }
bad() { echo "exceptions b $(grep -c 'Scheduler hit an exception' logs/$1/server-b.log), OOM b $(grep -c OutOfMemory logs/$1/server-b.log), gathers differing $(grep -c DIFFERS logs/$1/server-b.log)"; }

TAG=-plS CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,33000 24 > logs/plS.out 2>&1
st "pl9-1 PL6a two parts, dummy, pull: $(cat_diff sppair-tp4-e128h64-plS sppair-tp4-e128h64-plS) | $(facts sppair-tp4-e128h64-plS) | greedy $(greedy plS)| $(bad sppair-tp4-e128h64-plS)"
TAG=-plT CHUNK=4096 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--max-prefill-tokens 4096" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-min-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,33000 24 > logs/plT.out 2>&1
st "pl9-2 PL6a FOUR parts, dummy, pull (4,096-row chunks vs 16,384-row passes): $(cat_diff sppair-tp4-e128h64-plT sppair-tp4-e128h64-plT) | $(facts sppair-tp4-e128h64-plT) | greedy $(greedy plT)| $(bad sppair-tp4-e128h64-plT)"
TAG=-plU CHUNK=16384 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--max-prefill-tokens 16384" \
  FLAGS_MORE_B="--layernorm-sp-pipeline-min-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 12345,10238,3x6000 24 > logs/plU.out 2>&1
st "pl9-3 PL6a three unequal parts and other odd passes (near-equal expected, other row partition): $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/sppair-tp4-e128h64-plU-a $D/sppair-tp4-e128h64-plU-b --kinds hs 2>&1 | grep -v 'bit-identical' | tr '\n' ';' | cut -c1-600) | $(facts sppair-tp4-e128h64-plU) | greedy $(greedy plU)| $(bad sppair-tp4-e128h64-plU)"
REAL="MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=2048 PGM=640"
PL8="--chunked-prefill-size 8192 --max-prefill-tokens 8192 --layernorm-sp-pipeline-min-tokens 4096"
env $REAL TAG=-plV EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" FLAGS_MORE_B="$PL8" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/plV.out 2>&1
st "pl9-4 PL6a four parts, real-like weights + lending, collectives on part streams (2,048-row chunks vs 8,192-row passes; bit-identical expected): $(cat_diff sppair-tp4-e128-real-plV sppair-tp4-e128-real-plV) | $(facts sppair-tp4-e128-real-plV) | lending b $(grep -h 'rig: expert lending' logs/sppair-tp4-e128-real-plV/server-b.log | tail -1 | sed 's/.*rig: //' | cut -c1-70) | greedy $(greedy plV)| $(bad sppair-tp4-e128-real-plV)"
env $REAL TAG=-plW REUSE_A=-plV EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" FLAGS_MORE_B="$PL8 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/plW.out 2>&1
L=logs/sppair-tp4-e128-real-plW/server-b.log
st "pl9-5 PL6a four parts, real-like weights + lending, pull, exact sum check: sum-check lines $(grep -c 'rig: pipeline sum check' $L), with a difference $(grep 'rig: pipeline sum check' $L | grep -vc ': 0 of'); $(facts sppair-tp4-e128-real-plW 4) | $(bad sppair-tp4-e128-real-plW)"
for v in two four; do
  min=16384; [[ $v == four ]] && min=8192
  TAG=-$v KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
    --layernorm-sp-pipeline-min-tokens $min --layernorm-sp-pipeline-pull > logs/shape-PL6a-$v.out 2>&1
  st "pl9-6 PL6a judge shape, 16,384-row passes in $v parts: $(grep -c 'failed=0' logs/shape-PL6a-$v.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL6a-$v.out | sed 's/.*| //'); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL6a-$v/server.log); $(grep -h 'rig: pipelined pass' logs/shape-snap-PL6a-$v/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -2 | tr '\n' ';' | cut -c1-200) $(grep 'rung' logs/shape-PL6a-$v.out | cut -c1-100 | tr '\n' ';')"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl9 done"
