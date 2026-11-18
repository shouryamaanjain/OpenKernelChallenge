#!/usr/bin/env bash
# Queue 76 (after pl75b): host time of the scheduler around each first-wave pass at the JUDGE's token counts
# (shim RIG_SCHED_TIME=1): 16 concurrent first turns of 74,160 tokens as 32,768-row passes of two 16,384-row parts,
# snap-PL9q9, TP 2 (memory: two ranks at judge rows fit the card), model -e128b2, one turn each.
# Hypothesis: the fixed cost per pass of the calibrated model (SP0 70-200 ms) is host work between passes that
# grows with the waiting queue (every GPU idle meanwhile). Kill: gap + pre + post under 15 ms per pass at queue 15.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl75b done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-sched TP=2 MODEL=-e128b2 KV=1300000 PGM=2048 FIRST1=74160 FIRST4=74160 TURNS=1 RUNGS="1 16" CHUNK=32768 NO_HICACHE=1 RUNG_S=1500 \
  EXTRA_ENV="RIG_SCHED_TIME=1 RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" \
  tests/judge_shape_repro.sh $T --max-prefill-tokens 32768 --layernorm-sp-pipeline-part-tokens 16384 --layernorm-sp-pipeline-pull \
  > logs/shape-q9-sched.out 2>&1
S=logs/shape-snap-PL9q9-sched/server.log; O=logs/shape-q9-sched.out
st "pl76 snap-PL9q9 scheduler host time at judge token counts (TP 2, 32,768-row passes, 16 x 74,160-token first turns): $(grep -c 'failed=0' $O) of 2 rungs clean; sched lines $(grep -c 'rig: sched rows' $S); OOM $(grep -c OutOfMemory $S); $(grep 'rung' $O | cut -c1-110 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl76 done"
