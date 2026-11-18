#!/usr/bin/env bash
# Queue 33 (after pl32): the soaks of more than two parts per pass again, with a pool the rig card holds (pl28-2 ran
# out in its first pass: 4 ranks at 19.5 GiB with the 95,000-token pool and four parts' outboxes, 0.8-1.1 GiB free,
# the 1.25 GiB taps block asked): 70,000-token pool, no 74,160-token conversation.
#   1. four staggered 4,096-row parts per 16,384-row pass, lending down to 1,024 rows
#   2. three staggered 5,464-row parts per 16,392-row pass (only if pl29-2 did not come through clean)
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl32 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
soak() {  # tag title
  local S=logs/varied-snap-PL9p-$1/server.log O=logs/varied-PL9p-$1.out
  st "$2: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); hung $(grep -c 'HUNG\|exit 124' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep '^rung' $O | sed 's/ | GPU MiB.*//' | cut -c1-90 | tr '\n' ';' | cut -c1-500)"
}
PLAN="1:58000:6:753:0 4:10000:13:753:0 2:30000:13:753:0 4:9000-11000:13:753:1" KV=70000 CHUNK=16384 RUNG_S=1500 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" \
  tests/varied_mem.sh $T k5 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull > logs/varied-PL9p-k5.out 2>&1
soak k5 "pl33-1 PL9p soak, four staggered 4,096-row parts, lending + pull (70,000-token pool)"
if ! grep -q "pl29-2 .*rungs clean 3 of 3" logs/chain-pl.status; then
  PLAN="1:58000:6:753:0 4:10000:13:753:0 2:30000:13:753:0" KV=70000 CHUNK=16392 RUNG_S=1500 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024" \
    tests/varied_mem.sh $T k6 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 5464 --layernorm-sp-pipeline-pull > logs/varied-PL9p-k6.out 2>&1
  soak k6 "pl33-2 PL9p soak, three staggered 5,464-row parts per 16,392-row pass, lending + pull (70,000-token pool)"
fi
./ctl.sh stop > /dev/null 2>&1
st "queue pl33 done"
