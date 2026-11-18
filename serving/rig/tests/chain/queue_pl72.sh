#!/usr/bin/env bash
# Queue 72 (Nov 18, after arming Nov 19): a longer soak of the armed candidate under its own gating: snap-PL9q9 on
# model -e128b2 (32 experts per rank, BF16 first + last layer) with the Nov 19 flag set at the rig's scale (8,196-row
# passes as three staggered 2,732-row parts, two replica rows, lending + pull, no tier): rungs of 1, 4 and 8
# conversations of 13 turns (first turns 40,000 / 8,000 tokens), then the same again with first turns that leave
# one-part remainders (37,184 / 9,296). Looks for: a hang, an exception, an OOM, trims, lending / replica activity.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
for v in "soakA:40000:8000" "soakB:37184:9296"; do
  IFS=: read -r tag f1 f4 <<< "$v"
  TAG=-$tag MODEL=-e128b2 KV=52000 PGM=640 FIRST1=$f1 FIRST4=$f4 TURNS=13 RUNGS="1 4 8" CHUNK=8196 NO_HICACHE=1 RUNG_S=2400 \
    EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1" \
    tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull \
    --layernorm-sp-expert-replicas 2 > logs/shape-q9-$tag.out 2>&1
  S=logs/shape-snap-PL9q9-$tag/server.log; O=logs/shape-q9-$tag.out
  st "pl72 snap-PL9q9 soak $tag (first turns $f1 / $f4, 13 turns, rungs 1 / 4 / 8): $(grep -c 'failed=0' $O) of 3 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); pipelined passes $(grep -c 'rig: pipelined pass' $S); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-90); $(grep '^rung' $O | sed 's/ (first turn [0-9]*)//' | cut -c1-90 | tr '\n' ';')"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl72 done"
