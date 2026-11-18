#!/usr/bin/env bash
# Queue 44b (after pl52): pl44-1 again. pl44's first launch died in graph capture: the KV dump shim copied to the
# host inside a captured set_kv_buffer (shim fixed: no dump while a graph is being captured).
# wt-pl9r (= PL9q3 + no draft context outside the drafter's window + no last-layer FFN where no logits are taken,
# NOT a submission candidate until the rules question is answered) against snap-PL9q3; then wt-pl9s (pl46).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl52 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
TAG=-r0 FLAGS="--layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull" \
  EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" \
  tests/run_kv_pair.sh 4 6 -e128-real /work/serving/snap-PL9q3 /work/serving/wt-pl9r > logs/kvpair-r0.out 2>&1
st "pl44b-1 PL9q3 against wt-pl9r (6 layers, real-like weights, TP4, lending + pull): $(grep -E 'KV PAIR|WINDOW SCENARIO|DRAFTS|^PASS|^FAIL|greedy prefix|launch . failed' logs/kvpair-r0.out | tr '\n' ';' | cut -c1-400) | $(grep -E 'float8|bfloat16' logs/kvpair-r0.out | cut -c1-200 | tr '\n' ';') | tracebacks $(grep -c 'tracebacks [1-9]' logs/kvpair-r0.out)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl44b done"
