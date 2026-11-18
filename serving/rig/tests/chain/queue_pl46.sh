#!/usr/bin/env bash
# Queue 46 (after pl54): wt-pl9s = wt-pl9r + the last layer as a K / V write only (no attention) where no logits
# are taken + no gather of the unread final hidden rows, against snap-PL9q3. Same pair as pl44-1.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl61 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
TAG=-s0 FLAGS="--layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull" \
  EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" \
  tests/run_kv_pair.sh 4 6 -e128-real /work/serving/snap-PL9q3 /work/serving/wt-pl9s > logs/kvpair-s0.out 2>&1
st "pl46-1 PL9q3 against wt-pl9s (6 layers, real-like weights, TP4, lending + pull): $(grep -E 'KV PAIR|WINDOW SCENARIO|DRAFTS|^PASS|^FAIL|greedy prefix|launch . failed' logs/kvpair-s0.out | tr '\n' ';' | cut -c1-300) | $(grep -E 'float8|bfloat16' logs/kvpair-s0.out | cut -c1-200 | tr '\n' ';') | tracebacks $(grep -c 'tracebacks [1-9]' logs/kvpair-s0.out)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl46 done"
