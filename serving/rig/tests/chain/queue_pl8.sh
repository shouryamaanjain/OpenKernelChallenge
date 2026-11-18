#!/usr/bin/env bash
# Pipelined SP passes, queue 8 (after pl7): 32,768-row passes end to end in a shape the one card holds. Queue pl5's
# rungs ran out of memory with AND without the pipeline (four ranks' 32,768-row transients + 0.9 GB of lending scratch
# per rank), so: no lending here (the halves' lending path is that of today's 16,384-row passes, validated), tree
# snap-PL5, chunk and max-prefill 32,768, pipeline from 16,384 rows, pull.
#   1. 1 user, first turn 40,000 tokens (one 32,768-row pass + a 7,232-row tail), 6 turns
#   2. 4 users, first turns 6,000 tokens (one 24,000-row pass of four sequences, cut on a sequence boundary), 6 turns
#   3. the same two rungs without the pipeline flags (32,768-row synchronous passes): baseline for memory and replies
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL5
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl7 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
for v in pl32n sync32n; do
  flags="--max-prefill-tokens 32768"
  [[ $v == pl32n ]] && flags="$flags --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull"
  ( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > logs/shape-PL5-$v.smi 2>&1 & echo $! > logs/shape-PL5-$v.smi.pid )
  TAG=-$v RUNGS="1 4" FIRST1=40000 FIRST4=6000 TURNS=6 KV=50000 PGM=640 CHUNK=32768 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T $flags > logs/shape-PL5-$v.out 2>&1
  kill $(cat logs/shape-PL5-$v.smi.pid) 2> /dev/null
  st "pl8 PL5 judge shape with 32,768-row passes, no lending ($v): $(grep -c 'failed=0' logs/shape-PL5-$v.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL5-$v.out | sed 's/.*| //'); peak used $(sort -n logs/shape-PL5-$v.smi | tail -1) MiB; OOM $(grep -c OutOfMemory logs/shape-snap-PL5-$v/server.log); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL5-$v/server.log); $(grep -h 'rig: pipelined pass' logs/shape-snap-PL5-$v/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -3 | tr '\n' ';' | cut -c1-260) $(grep 'rung\|prefill batch sizes' logs/shape-PL5-$v.out | cut -c1-170 | tr '\n' ';')"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl8 done"
