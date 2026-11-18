#!/usr/bin/env bash
# Queue 42 (after pl39): the Nov 19 flag set on the q trees (pl36-3 ran it on PL9p): three staggered 2,732-row
# parts per 8,196-row pass, two decode replica rows, lending (two-row scratch) + pull, no host tier.
#   1. snap-PL9q1   2. snap-PL9q3 (with the halves rule; only if pl37-1 was bit-identical)
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl39 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
one() {  # tree-name
  local N=$1 T=/work/serving/snap-$1
  TAG=-s1r KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=8196 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts \
    --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 2 > logs/shape-$N-s1r.out 2>&1
  local S=logs/shape-snap-$N-s1r/server.log
  st "pl42 $N judge shape, three staggered 2,732-row parts + two replica rows + lending + pull, no host tier: $(grep -c 'failed=0' logs/shape-$N-s1r.out) of 2 rungs clean; exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep 'GPU MiB per rank at' logs/shape-$N-s1r.out | cut -c1-110); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-100); $(grep -h 'rig: unreleasable' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-100)"
}
one PL9q1
grep -q "pl37-1 .*aux-[0-9]*: [0-9]* rows, 0 differ (bit-identical); |" logs/chain-pl.status && ! grep "pl37-1" logs/chain-pl.status | grep -q "rows, [1-9][0-9]* differ" && one PL9q3
./ctl.sh stop > /dev/null 2>&1
st "queue pl42 done"
