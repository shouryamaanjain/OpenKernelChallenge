#!/usr/bin/env bash
# Pipelined SP passes, queue 12 (after pl11): snap-PL7a = snap-PL6b with comments trimmed (code-identical kernels,
# research/b84) + the decode replica rows' Python side back (the three files are CE5's). 4 ranks.
#   1. the replica chain (kernel check, real-weights pairs with both negative controls, sign-scale model, soak)
#   2. pipeline regression on this tree: two parts, dummy, pull, 8,192-row chunks vs 16,384-row passes (bit-identical)
#   3. judge shape with tomorrow's kind of flag set: lending + 4 replica rows + pipeline pull (16,384-row passes in two parts)
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL7a; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl11 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
tests/chain/chain_replicas.sh $T PL7a "--layernorm-sp-lend-experts" > logs/chain-PL7a-rep.out 2>&1
st "pl12-1 PL7a replica chain exit $?: $(grep -c ' PASS ' logs/chain-PL7a-rep.summary) PASS, $(grep -c ' FAIL ' logs/chain-PL7a-rep.summary) FAIL; $(grep ' FAIL ' logs/chain-PL7a-rep.summary | cut -c1-200 | tr '\n' ';')"
TAG=-pl7S CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,33000 24 > logs/pl7S.out 2>&1
st "pl12-2 PL7a two parts, dummy, pull: $(docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/sppair-tp4-e128h64-pl7S-a $D/sppair-tp4-e128h64-pl7S-b 2>&1 | grep -v 'bit-identical' | tr '\n' ';' | cut -c1-400) | greedy $(grep 'greedy prefix' logs/pl7S.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' ')| exceptions b $(grep -c 'Scheduler hit an exception' logs/sppair-tp4-e128h64-pl7S/server-b.log)"
TAG=-n18 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4 \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL7a-n18.out 2>&1
st "pl12-3 PL7a judge shape (lending + 4 replica rows + pipeline pull, two parts): $(grep -c 'failed=0' logs/shape-PL7a-n18.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL7a-n18.out | sed 's/.*| //'); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL7a-n18/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL7a-n18/server.log); fills $(grep -c 'rig: replicas filled' logs/shape-snap-PL7a-n18/server.log); $(grep -h 'rig: pipelined pass' logs/shape-snap-PL7a-n18/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -2 | tr '\n' ';' | cut -c1-200) $(grep 'rung' logs/shape-PL7a-n18.out | cut -c1-100 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl12 done"
