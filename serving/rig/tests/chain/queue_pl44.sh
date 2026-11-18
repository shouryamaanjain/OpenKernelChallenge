#!/usr/bin/env bash
# Queue 44 (after pl50): wt-pl9r (= PL9q3 + no draft context outside the drafter's window + no last-layer FFN where
# no logits are taken, NOT a submission candidate until the rules question is answered) against snap-PL9q3.
#   0. real-like weights for the 6-layer rig model (its last layer is not tapped by the drafter), once
#   1. tree pair at TP4, 8,192-row passes as two 4,096-row parts, lending + pull: KV writes, drafts, answers, the
#      prefix-reuse scenario
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl50 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
if [[ ! -f models/muse-L6-e128-real/model.safetensors.index.json ]]; then
  MODEL_SUFFIX=-e128 CHUNKED_PREFILL=16384 LOG=/work/serving/rig/logs/dump-L6-e128.log \
    EXTRA_ENV="RIG_DUMP_STATE=/work/serving/rig/models/muse-L6-e128-real RIG_DUMP_SRC=/work/serving/rig/models/muse-L6-e128" \
    timeout 1200 ./launch.sh 1 6 /work/serving/snap-PL9q3 > /tmp/dump-L6-e128.out 2>&1
  docker exec okc-serve python3 /work/serving/rig/real_ckpt_fix.py /work/serving/rig/models/muse-L6-e128-real > /tmp/dump-L6-fix.out 2>&1
  ./ctl.sh stop > /dev/null 2>&1
  st "pl44-0 6-layer real-like weights: $(grep 'RIG_DUMP_STATE: wrote' logs/dump-L6-e128.log | sed 's/^.*RIG_DUMP_STATE: //' | cut -c1-90); $(tail -1 /tmp/dump-L6-fix.out | cut -c1-120)"
fi
TAG=-r0 FLAGS="--layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull" \
  EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" \
  tests/run_kv_pair.sh 4 6 -e128-real /work/serving/snap-PL9q3 /work/serving/wt-pl9r > logs/kvpair-r0.out 2>&1
st "pl44-1 PL9q3 against wt-pl9r (6 layers, real-like weights, TP4, lending + pull): $(grep -E 'KV PAIR|WINDOW SCENARIO|DRAFTS|^PASS|^FAIL|greedy prefix' logs/kvpair-r0.out | tr '\n' ';' | cut -c1-300) | $(grep -E 'float8|bfloat16' logs/kvpair-r0.out | cut -c1-200 | tr '\n' ';') | tracebacks $(grep -c 'tracebacks [1-9]' logs/kvpair-r0.out)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl44 done"
