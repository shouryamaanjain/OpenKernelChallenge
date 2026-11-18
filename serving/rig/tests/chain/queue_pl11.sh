#!/usr/bin/env bash
# Pipelined SP passes, queue 11 (after pl10): the replicated-o_proj exchange (all-to-all of the heads' outputs) under
# the pipeline's pull transport - the one pulled path no run has taken yet. Tree snap-PL6b, both sides with
# --layernorm-sp-replicate-o-proj; the synchronous side chunks at the part size (bit-identical expected).
#   1. dummy: 8,192-row chunks vs 16,384-row passes in two parts, pull, every pulled all-to-all checked against the collective
#   2. real-like weights + lending: 2,048-row chunks vs 8,192-row passes in four parts, collectives on part streams
#   3. the same with the pull transport, with the gather / all-to-all checks and the exact sum check
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL6b; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl10 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cat_diff() { docker exec okc-serve python3 /work/serving/rig/tests/hidden_cat_diff.py $D/$1-a $D/$2-b 2>&1 | grep -v "bit-identical" | tr '\n' ';' | cut -c1-520; }
facts() { grep -h "rig: pipelined pass\|rig: pipeline sum check\|pulled all-to-all\|SP pipeline" logs/$1/server-b.log | sed 's/.*rig: //; s/.*\] SP pipeline/SP pipeline/' | sort | uniq -c | sort -rn | head -${2:-4} | tr '\n' ';' | cut -c1-560; }
greedy() { grep 'greedy prefix' logs/$1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' '; }
bad() { echo "exceptions b $(grep -c 'Scheduler hit an exception' logs/$1/server-b.log), OOM b $(grep -c OutOfMemory logs/$1/server-b.log), gathers differing $(grep -c DIFFERS logs/$1/server-b.log), all-to-alls differing $(grep 'pulled all-to-all' logs/$1/server-b.log | grep -vc ': 0 of')"; }
OP="--layernorm-sp-replicate-o-proj"
TAG=-plY CHUNK=8192 PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9 EXTRA_ENV_BOTH="RIG_LOG_OPROJ=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1" FLAGS_MORE="$OP --max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,33000 24 > logs/plY.out 2>&1
st "pl11-1 PL6b replicated o_proj + pipeline pull, dummy: $(cat_diff sppair-tp4-e128h64-plY sppair-tp4-e128h64-plY) | $(facts sppair-tp4-e128h64-plY) | greedy $(greedy plY)| $(bad sppair-tp4-e128h64-plY)"
REAL="MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=2048 PGM=640"
PL8="--chunked-prefill-size 8192 --max-prefill-tokens 8192 --layernorm-sp-pipeline-part-tokens 2048"
env $REAL TAG=-plZ EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_LOG_OPROJ=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="$OP --layernorm-sp-lend-experts --max-prefill-tokens 2048" FLAGS_MORE_B="$PL8" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/plZ.out 2>&1
st "pl11-2 PL6b replicated o_proj + lending, real-like weights, four parts, collectives on part streams: $(cat_diff sppair-tp4-e128-real-plZ sppair-tp4-e128-real-plZ) | $(facts sppair-tp4-e128-real-plZ 2) | greedy $(greedy plZ)| $(bad sppair-tp4-e128-real-plZ)"
env $REAL TAG=-plZp REUSE_A=-plZ EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_LOG_OPROJ=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="$OP --layernorm-sp-lend-experts --max-prefill-tokens 2048" FLAGS_MORE_B="$PL8 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/plZp.out 2>&1
L=logs/sppair-tp4-e128-real-plZp/server-b.log
st "pl11-3 PL6b replicated o_proj + lending, real-like weights, four parts, pull, exact checks: sum-check lines $(grep -c 'rig: pipeline sum check' $L), with a difference $(grep 'rig: pipeline sum check' $L | grep -vc ': 0 of'); $(facts sppair-tp4-e128-real-plZp 5) | $(bad sppair-tp4-e128-real-plZp)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl11 done"
