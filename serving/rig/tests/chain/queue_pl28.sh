#!/usr/bin/env bash
# Queue 28 (after pl25): soaks of snap-PL9p for rare hangs of the pipeline (baton, exchanges, trims), ~50 min each:
# rungs of 1 / 4 / 2 conversations with fresh prompts per rung (tests/varied_mem.sh seeds each rung), 13 turns.
#   1. tonight's shape: lending + pull, 16,384-row passes in two 8,192-row parts
#   2. the Nov 19 shape: the same passes in FOUR staggered 4,096-row parts, lending down to 1,024 rows
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl25 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
soak() {  # tag title
  local S=logs/varied-snap-PL9p-$1/server.log O=logs/varied-PL9p-$1.out
  st "$2: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); hung $(grep -c 'HUNG\|exit 124' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep '^rung' $O | sed 's/ | GPU MiB.*//' | cut -c1-90 | tr '\n' ';' | cut -c1-600)"
}
PLAN="1:74160:13:753:0 4:10000:13:753:0 1:60000:13:753:0 4:9000-11000:13:753:1 2:30000:13:753:0 4:10000:13:753:0.5" KV=95000 CHUNK=16384 RUNG_S=1500 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1" \
  tests/varied_mem.sh $T k1 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-PL9p-k1.out 2>&1
soak k1 "pl28-1 PL9p soak, two 8,192-row parts, lending + pull"
PLAN="1:74160:13:753:0 4:10000:13:753:0 1:60000:13:753:0 4:9000-11000:13:753:1" KV=95000 CHUNK=16384 RUNG_S=1500 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" \
  tests/varied_mem.sh $T k2 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull > logs/varied-PL9p-k2.out 2>&1
soak k2 "pl28-2 PL9p soak, four staggered 4,096-row parts, lending + pull"
./ctl.sh stop > /dev/null 2>&1
st "queue pl28 done"
