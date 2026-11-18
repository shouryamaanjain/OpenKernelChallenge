#!/usr/bin/env bash
# Queue 49 (after pl48, before pl43): snap-PL9q4 (the tree that may be submitted tonight: PL9q1 + the BF16 experts
# called in slices of at most 4,096 rows) with tonight's exact flag set on the standard all-NVFP4 rig model, as
# pl41-1 did for PL9q1: judge shape WITHOUT the host KV tier, 74,160-token first turn, 13 turns, lending + pull,
# two 8,192-row parts per 16,384-row pass. The changed branch runs here for every NVFP4 layer of a pass that does
# not lend (one call, as before) and never slices.
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9q4
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl48b done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
TAG=-t1 KV=95000 PGM=640 FIRST4=10000 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9q4-t1.out 2>&1
S=logs/shape-snap-PL9q4-t1/server.log
st "pl49 PL9q4 judge shape without the host KV tier (lending + pull, two parts, 74,160-token first turn, 13 turns): $(grep -c 'failed=0' logs/shape-PL9q4-t1.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep '^rung' logs/shape-PL9q4-t1.out | cut -c1-130 | tr '\n' ';'); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-120)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl49 done"
