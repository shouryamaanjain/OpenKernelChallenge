#!/usr/bin/env bash
# Pipelined SP passes, queue 6 (after pl5): the pulled reduce-scatter checked EXACTLY on real-like weights + lending:
# each call's result against the sum (same torch.sum) of the addends delivered by an all-gather collective.
# Only side b runs (side a's recordings of pl3-3 are reused; end to end the two sides differ by summation order).
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL5
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl5 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
REAL="MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=4096 PGM=640"
PL8="--chunked-prefill-size 8192 --max-prefill-tokens 8192 --layernorm-sp-pipeline-min-tokens 8192"
env $REAL TAG=-plQ REUSE_A=-plK EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=2048" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 4096" FLAGS_MORE_B="$PL8 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,12400,16500 24 > logs/plQ.out 2>&1
L=logs/sppair-tp4-e128-real-plQ/server-b.log
st "pl6 PL5 real-like weights + lending, pulled reduce-scatter against the sum of all-gathered addends: sum-check lines $(grep -c 'rig: pipeline sum check' $L), with a difference $(grep 'rig: pipeline sum check' $L | grep -vc ': 0 of'), last: $(grep -h 'rig: pipeline sum check' $L | tail -1 | sed 's/.*rig: //' | cut -c1-170); gathers differing $(grep -c 'DIFFERS' $L); OOM $(grep -c OutOfMemory $L); exceptions $(grep -c 'Scheduler hit an exception' $L)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl6 done"
