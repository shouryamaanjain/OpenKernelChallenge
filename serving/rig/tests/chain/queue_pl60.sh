#!/usr/bin/env bash
# Queue 60 (after pl54, before pl46): regression pair for the Nov 19 candidate: snap-PL9q1 (tonight's tree) against
# snap-PL9q9 on an all-NVFP4 model with real-like weights, the Nov 19 flag set at the rig's scale (three staggered
# 2,732-row parts per 8,196-row pass, lending forced + pull, two replica rows on both sides). The BF16 path cannot
# run here (no BF16 layer), so everything else PL9q9 changed (the load-time exchange timing, condensed docstrings)
# must leave hidden states, taps and answers bit-identical.
cd /home/ubuntu/okc-work/serving/rig
D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl54 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cmp() { docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$1-a $D/$1-b 2>&1 | tr '\n' ';' | cut -c1-520; }
env MAX_TOTAL_TOKENS=40000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=8196 PGM=640 TAG=-q9 \
  EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_RS_SUM=1 RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048" \
  FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 8196 --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 2" \
  tests/run_sp_tree_pair.sh 4 -e128-real /work/serving/snap-PL9q1 /work/serving/snap-PL9q9 8196,7511,12400,4x900,300 48 > logs/q9pair.out 2>&1
S=logs/sppair-tp4-e128-real-q9/server-b.log
st "pl60 PL9q1 against PL9q9, all-NVFP4 real-like weights, three parts + two replica rows + forced lending + pull (bit-identical expected): $(cmp sppair-tp4-e128-real-q9) | $(grep -E 'greedy prefix|dlogprob|^PASS|^FAIL' logs/q9pair.out | tr '\n' ';' | cut -c1-400) | load line b: $(grep -h 'SP pipeline exchange over CUDA IPC' $S | head -1 | sed 's/^.*SP pipeline exchange over CUDA IPC: //' | cut -c1-120); pipelined-pass lines b $(grep -c 'rig: pipelined pass' $S); exceptions b $(grep -c 'Scheduler hit an exception' $S), OOM b $(grep -c OutOfMemory $S); $(tail -1 logs/q9pair.out | cut -c1-40)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl60 done"
