#!/usr/bin/env bash
# Queue 81b (after pl82; pl81 without lending, which needs 32 experts per rank): layout D on EIGHT ranks, functional only (all on the one card): snap-PL9q9, model -e64
# (8 experts and 2 heads per rank), 6,144-row passes as three staggered 2,048-row parts, lending + pull, no tier, no
# replica rows (tonight's flag structure). First turns 20,000 / 9,000 tokens, 3 turns, rungs of 1 and 4.
# Hypothesis: the three-part baton and the pulled exchanges with 7 peers run clean (no hang, exception, timeout);
# the judge has run two parts on 8 ranks, the rig three parts on 4 ranks, nothing three parts on 8.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl82 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-d8b TP=8 MODEL=-e64 KV=40000 PGM=256 FIRST1=20000 FIRST4=9000 TURNS=3 RUNGS="1 4" CHUNK=6144 NO_HICACHE=1 RUNG_S=2400 READY_S=2400 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=1024 RIG_LEND_MIN_TOKENS=1024" \
  tests/judge_shape_repro.sh $T --max-prefill-tokens 6144 --layernorm-sp-pipeline-part-tokens 2048 --layernorm-sp-pipeline-pull \
  > logs/shape-q9-d8b.out 2>&1
S=logs/shape-snap-PL9q9-d8b/server.log; O=logs/shape-q9-d8b.out
st "pl81b snap-PL9q9 layout D on 8 ranks (6,144-row passes as three 2,048-row parts, pull, NO lending: it needs 32 experts a rank): $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); launch $(grep -c 'launch failed' $O); pipelined passes by hand-overs: $(grep -a 'rig: pipelined pass' $S | grep -o '[0-9]* hand-overs' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}' | cut -c1-200); lending $(grep -ah 'rig: expert lending' $S | tail -1 | cut -c1-120); $(grep 'rung' $O | cut -c1-100 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl81b done"
