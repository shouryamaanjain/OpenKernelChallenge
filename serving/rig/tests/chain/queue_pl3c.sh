#!/usr/bin/env bash
# Pipelined SP passes, queue 3: the candidate tree snap-PL5 (= PL3 + fall-back to the collectives when a rank cannot
# map its peers over CUDA IPC). Runs after queue pl2. 4 ranks, lazy loading.
#   1. dummy, pull transport                                                   (bit-identical expected)
#   2. forced fall-backs: rank 1 cannot open the peers' events / the load-time rate floor is not reached
#      (both: bit-identical through the collectives, 0 exchanges over CUDA IPC, the "unusable" line)
#   3. real-like weights + lending, pull transport, with the checks
#   4. judge shape with tonight's flag set (lending + pipeline pull), rungs of 1 and 4 users, peak memory
#   5. the same flag set WITHOUT the pipeline flags (memory baseline of the same tree)
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL5; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl2 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
PL="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull"
cat_diff() { docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$1-a $D/$2-b 2>&1 | grep -v "bit-identical" | tr '\n' ';' | cut -c1-460; }
facts() { grep -h "rig: pipelined pass\|rig: pipeline check\|SP pipeline" logs/$1/server-b.log | sed 's/.*rig: //; s/.*\] SP pipeline/SP pipeline/' | sort | uniq -c | sort -rn | head -${2:-3} | tr '\n' ';' | cut -c1-520; }

TAG=-plJ CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" \
  FLAGS_MORE="--max-prefill-tokens 8192" FLAGS_MORE_B="$PL" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x9000 24 > logs/plJ.out 2>&1
st "pl3-1 PL5 dummy, pull transport: $(cat_diff sppair-tp4-e128h64-plJ sppair-tp4-e128h64-plJ) | $(facts sppair-tp4-e128h64-plJ 5) | greedy-equal prompts $(grep -c 'greedy prefix: 24/24' logs/plJ.out)"
for kind in ipc slow; do
  TAG=-plJ$kind REUSE_A=-plJ CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_BREAK=$kind" \
    FLAGS_MORE="--max-prefill-tokens 8192" FLAGS_MORE_B="$PL" \
    tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x9000 24 > logs/plJ$kind.out 2>&1
  st "pl3-2 PL5 forced fall-back $kind (bit-identical through the collectives expected): $(cat_diff sppair-tp4-e128h64-plJ sppair-tp4-e128h64-plJ$kind) | $(facts sppair-tp4-e128h64-plJ$kind 5) | greedy-equal prompts $(grep -c 'greedy prefix: 24/24' logs/plJ$kind.out)"
done
# Real-like weights, 4 ranks with unshared experts: the card has no room for a 16,384-row pipelined pass with its
# taps (queue pl2's step OOMed), so 4,096-row chunks against 8,192-row passes run as two 4,096-row halves, with the
# lending threshold lowered to 2,048 rows on BOTH sides (rig shim) so that the halves lend.
REAL="MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=4096 PGM=640"
PL8="--chunked-prefill-size 8192 --max-prefill-tokens 8192 --layernorm-sp-pipeline-min-tokens 8192"
env $REAL TAG=-plK EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=2048" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 4096" FLAGS_MORE_B="$PL8 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,12400,16500 24 > logs/plK.out 2>&1
st "pl3-3 PL5 real-like weights + lending, pull transport (8,192-row passes): $(cat_diff sppair-tp4-e128-real-plK sppair-tp4-e128-real-plK) | $(facts sppair-tp4-e128-real-plK 6) | lending b: $(grep -h 'rig: expert lending' logs/sppair-tp4-e128-real-plK/server-b.log | tail -1 | sed 's/.*rig: //' | cut -c1-80) | OOM $(grep -c OutOfMemory logs/sppair-tp4-e128-real-plK/server-b.log) | $(grep 'greedy prefix' logs/plK.out | sed 's/.*greedy prefix: //' | cut -c1-8 | tr '\n' ' ')"
env $REAL TAG=-plL REUSE_A=-plK EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=2048" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 4096" FLAGS_MORE_B="$PL8" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,12400,16500 24 > logs/plL.out 2>&1
st "pl3-3b PL5 real-like weights + lending, collectives on part streams (8,192-row passes; bit-identical expected): $(cat_diff sppair-tp4-e128-real-plK sppair-tp4-e128-real-plL) | $(facts sppair-tp4-e128-real-plL 3) | OOM $(grep -c OutOfMemory logs/sppair-tp4-e128-real-plL/server-b.log) | $(grep 'greedy prefix' logs/plL.out | sed 's/.*greedy prefix: //' | cut -c1-8 | tr '\n' ' ')"
for v in pl base; do
  flags="--layernorm-sp-lend-experts"; [[ $v == pl ]] && flags="$flags --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull"
  ( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > logs/shape-PL5-$v.smi 2>&1 & echo $! > logs/shape-PL5-$v.smi.pid )
  TAG=-$v KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T $flags > logs/shape-PL5-$v.out 2>&1
  kill $(cat logs/shape-PL5-$v.smi.pid) 2> /dev/null
  st "pl3-4 PL5 judge shape ($v: $flags): $(grep -c 'failed=0' logs/shape-PL5-$v.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL5-$v.out | sed 's/.*| //'); peak used $(sort -n logs/shape-PL5-$v.smi | tail -1) MiB; $(grep -h 'rig: pipelined pass' logs/shape-snap-PL5-$v/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -2 | tr '\n' ';' | cut -c1-200) non-shutdown tracebacks $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL5-$v/server.log); $(grep 'rung' logs/shape-PL5-$v.out | cut -c1-100 | tr '\n' ';')"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl3 done"
