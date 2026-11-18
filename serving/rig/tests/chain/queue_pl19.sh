#!/usr/bin/env bash
# Queue 19 (after pl18): PL10a judge shape with lending + replica rows + pull at sizes the one card holds.
# pl16-6 / pl18-2 could not show it: at 95,000 pool tokens the card is full (four ranks; replica rows + the doubled
# outboxes), and at 70,000 the 74,160-token first turn does not fit the pool (13 requests "ok" in 5 s = refused).
# Here: first turn 40,000 tokens at 1 user, 6,000 at 4 users, pool 55,000 tokens; 4 replica rows, then 2.
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL10a
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl18 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
for R in 4 2; do
  TAG=-s$R RUNGS="1 4" FIRST1=40000 FIRST4=6000 TURNS=6 KV=55000 PGM=640 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-expert-replicas $R \
    --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL10a-s$R.out 2>&1
  st "pl19 PL10a judge shape, 40,000-token first turn (lending + $R replica rows + pull; two parts, other SP passes pulled whole): $(grep -c 'failed=0' logs/shape-PL10a-s$R.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL10a-s$R.out | sed 's/.*| //'); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL10a-s$R/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL10a-s$R/server.log); fills $(grep -c 'rig: replicas filled' logs/shape-snap-PL10a-s$R/server.log); $(grep -h 'rig: pipelined pass\|outside pipelined' logs/shape-snap-PL10a-s$R/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -3 | tr '\n' ';' | cut -c1-260) $(grep 'rung' logs/shape-PL10a-s$R.out | cut -c1-110 | tr '\n' ';')"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl19 done"
