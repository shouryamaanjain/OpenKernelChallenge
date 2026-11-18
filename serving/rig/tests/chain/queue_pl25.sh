#!/usr/bin/env bash
# Queue 25 (after pl27): snap-PL9p with the flag sets of the Nov 19 candidates, functional runs on the judge shape
# (lending + pull, two 8,192-row parts per 16,384-row pass), then the allocation replay under the new bound.
#   1. no host KV tier (NO_HICACHE=1)
#   2. two decode replica rows (--layernorm-sp-expert-replicas 2)
#   3. analysis/alloc_replay.py: the judge-like ladder under none / soft:7 / soft:3.5 (one process each, card free)
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl27 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
shape() {  # tag title env... -- flags...
  local tag=$1 title=$2; shift 2
  local S=logs/shape-snap-PL9p-$tag/server.log
  st "$title: $(grep -c 'failed=0' logs/shape-PL9p-$tag.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep 'rung' logs/shape-PL9p-$tag.out | cut -c1-100 | tr '\n' ';') $(grep -h 'replica' logs/shape-PL9p-$tag.out $S 2> /dev/null | grep -i 'rig:\|filled' | tail -1 | cut -c1-160)"
}
TAG=-r1 KV=95000 PGM=640 FIRST4=10000 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL9p-r1.out 2>&1
shape r1 "pl25-1 PL9p judge shape without the host KV tier (lending + pull, two parts)"
TAG=-r2 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 2 > logs/shape-PL9p-r2.out 2>&1
shape r2 "pl25-2 PL9p judge shape with two replica rows (lending + pull, two parts)"
./ctl.sh stop > /dev/null 2>&1
sleep 5
for P in none soft:7 soft:3.5; do
  docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/logs/alloc-trace-a --ladder --scale 2 --policy $P > logs/replay-ladder-$P.out 2>&1
  st "pl25-3 allocation replay, judge-like ladder x2, policy $P: $(grep -c 'users rep' logs/replay-ladder-$P.out) repetitions; last: $(grep 'users rep' logs/replay-ladder-$P.out | tail -1 | sed 's/^ *//' | cut -c1-210)"
done
st "queue pl25 done"
