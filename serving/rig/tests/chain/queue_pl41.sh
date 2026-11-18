#!/usr/bin/env bash
# Queue 41 (after pl40): snap-PL9q1 with tonight's exact flag set (in case it replaces PL9p as tonight's candidate):
#   1. judge shape WITHOUT the host KV tier, full 74,160-token first turn, 13 turns (as pl25-1 for PL9p): lending +
#      pull, two 8,192-row parts per 16,384-row pass.
#   2. soak, no host tier, varied rungs (as pl28-1 for PL9p, four rungs).
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9q1
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl40b done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
TAG=-t1 KV=95000 PGM=640 FIRST4=10000 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9q1-t1.out 2>&1
S=logs/shape-snap-PL9q1-t1/server.log
st "pl41-1 PL9q1 judge shape without the host KV tier (lending + pull, two parts, 74,160-token first turn, 13 turns): $(grep -c 'failed=0' logs/shape-PL9q1-t1.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep '^rung' logs/shape-PL9q1-t1.out | cut -c1-100 | tr '\n' ';'); $(grep -h 'rig: unreleasable' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-110); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-110)"
PLAN="1:74160:13:753:0 4:10000:13:753:0 1:60000:13:753:0 4:9000-11000:13:753:1" KV=95000 CHUNK=16384 RUNG_S=1500 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1" \
  tests/varied_mem.sh $T t2 --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-PL9q1-t2.out 2>&1
S=logs/varied-snap-PL9q1-t2/server.log; O=logs/varied-PL9q1-t2.out
st "pl41-2 PL9q1 soak without the host tier, two 8,192-row parts, lending + pull: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); hung $(grep -c 'HUNG\|exit 124' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep '^rung' $O | sed 's/^rung //' | cut -c1-90 | tr '\n' ';' | cut -c1-400)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl41 done"
