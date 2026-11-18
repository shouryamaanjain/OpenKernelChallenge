#!/usr/bin/env bash
# Queue 78 (after pl77): soak of the Nov 19 candidate's layout at the rig's scale with VARIED first-turn lengths:
# snap-PL9q9, 9,216-row passes as three staggered 3,072-row parts, lending + pull, no tier, one replica row; first
# turns drawn from 6,000-30,000 tokens (passes of three, two and one part, mixed tails), rungs of 2, 6 and 8
# conversations x 13 turns, KV pool 200,000 tokens (no eviction churn).
# Hypothesis: no hang, exception or OOM in any rung (the judge's prompts are "lengths: varied"; pl75b had fixed ones).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl77 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-dsoak MODEL=-e128b2 KV=200000 PGM=640 FIRST1=6000-30000 FIRST4=6000-30000 TURNS=13 RUNGS="2 6 8" CHUNK=9216 NO_HICACHE=1 RUNG_S=3000 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 1 > logs/shape-q9-dsoak.out 2>&1
S=logs/shape-snap-PL9q9-dsoak/server.log; O=logs/shape-q9-dsoak.out
st "pl78 snap-PL9q9 layout D + one replica row, varied first turns (6,000-30,000), rungs 2 / 6 / 8: $(grep -c 'failed=0' $O) of 3 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); trims $(grep -ac 'rig: cache trim' $S); pipelined passes by hand-overs: $(grep -a 'rig: pipelined pass' $S | grep -o '[0-9]* hand-overs' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}' | cut -c1-300); $(grep 'rung' $O | cut -c1-100 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl78 done"
