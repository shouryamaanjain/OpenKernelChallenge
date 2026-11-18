#!/usr/bin/env bash
# Queue 54 (after pl53): idea round 3, item 1: does the load line's host formula (40 launches + 5.4 exchange host
# shares) undercount what a part-layer costs the host? snap-PL9q1 with the Nov 19 flag set at the rig's scale (three
# staggered 2,732-row parts, lending + pull, no tier) under RIG_HOST_TIME=1: per-part host CPU of each pipelined
# pass against the same launch's load line. 5 layers, so per part-layer = work / 5.
#   Kill: measured / formula <= 1.15. Otherwise the Nov 19 rule's thresholds move (three parts: 3.5 -> 3.0 ms on
#   the formula value; halves: 2.5 -> 1.0).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl57 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q1
for v in "h3p:2732:--layernorm-sp-lend-experts" "h2p:4098:--layernorm-sp-lend-experts" "h3n:2732:"; do
  IFS=: read -r tag part lend <<< "$v"
  TAG=-$tag RUNGS="1" FIRST1=40000 TURNS=2 KV=52000 PGM=640 CHUNK=8196 NO_HICACHE=1 \
    EXTRA_ENV="RIG_HOST_TIME=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024" \
    tests/judge_shape_repro.sh $T $lend --layernorm-sp-pipeline-part-tokens $part --layernorm-sp-pipeline-pull > logs/shape-PL9q1-$tag.out 2>&1
  S=logs/shape-snap-PL9q1-$tag/server.log
  st "pl54 PL9q1 host time, 8,196-row passes in parts of $part rows, lending '${lend:+on}': $(grep -c 'failed=0' logs/shape-PL9q1-$tag.out) of 1 rungs clean | load line: $(grep -h 'SP pipeline exchange over CUDA IPC' $S | head -1 | sed 's/^.*SP pipeline exchange over CUDA IPC: //' | cut -c1-200) | rank 0: $(grep -h 'rig: host time' $S | awk 'NR%4==1' | sed -n '2p;3p;$p' | sed 's/.*rig: host time: //' | cut -c1-400 | tr '\n' '|')"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl54 done"
