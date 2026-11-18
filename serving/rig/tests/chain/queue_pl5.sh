#!/usr/bin/env bash
# Pipelined SP passes, queue 5: 32,768-row passes end to end on the candidate tree snap-PL5 (the flag set considered
# for tonight's check: chunk and max-prefill 32,768, pipeline from 16,384 rows = two 16,384-row halves, pull). After pl4.
#   1. judge shape, 1 user, first turn 40,000 tokens (one 32,768-row pass + a 7,232-row tail), 6 turns, KV 50,000
#      (the card has no room for more beside four ranks' 32,768-row transients); peak memory sampled
#   2. the same without the pipeline flags (32,768-row synchronous passes): memory and behaviour baseline
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL5
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl4 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
for v in pl32 sync32; do
  flags="--max-prefill-tokens 32768 --layernorm-sp-lend-experts"
  [[ $v == pl32 ]] && flags="$flags --layernorm-sp-pipeline-min-tokens 16384 --layernorm-sp-pipeline-pull"
  ( nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > logs/shape-PL5-$v.smi 2>&1 & echo $! > logs/shape-PL5-$v.smi.pid )
  TAG=-$v RUNGS=1 FIRST1=40000 TURNS=6 KV=50000 PGM=640 CHUNK=32768 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T $flags > logs/shape-PL5-$v.out 2>&1
  kill $(cat logs/shape-PL5-$v.smi.pid) 2> /dev/null
  st "pl5 PL5 judge shape with 32,768-row passes ($v): $(grep -c 'failed=0' logs/shape-PL5-$v.out) of 1 rung clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL5-$v.out | sed 's/.*| //'); peak used $(sort -n logs/shape-PL5-$v.smi | tail -1) MiB; OOM $(grep -c OutOfMemory logs/shape-snap-PL5-$v/server.log); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL5-$v/server.log); $(grep -h 'rig: pipelined pass' logs/shape-snap-PL5-$v/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -2 | tr '\n' ';' | cut -c1-200) $(grep 'rung\|prefill batch sizes' logs/shape-PL5-$v.out | cut -c1-140 | tr '\n' ';')"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl5 done"
