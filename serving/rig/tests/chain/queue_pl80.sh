#!/usr/bin/env bash
# Queue 75b (Nov 18; pl75 ran the shared card full at 12,288-row passes: four ranks at 19.2-20.1 GiB of 79.2, a rig limit; here 9,216-row passes as three 3,072-row parts): Nov 20's layout-D option with ONE replica row, exact flag shape at the rig's scale: snap-PL9q9
# under its own gating on -e128b2, 12,288-row passes as three staggered 4,096-row parts (judge: 49,152 / 16,384),
# lending + pull, no tier, TWO replica rows; rungs of 1 / 4 / 8 conversations x 13 turns; first turns 40,000 / 9,000
# (a lone prompt's second pass of two parts, as 74,160 = 49,152 + 25,008 on the judge).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl79 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
TAG=-d2 MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=9000 TURNS=13 RUNGS="1 4" CHUNK=9216 NO_HICACHE=1 RUNG_S=2400 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 2 > logs/shape-q9-d2.out 2>&1
S=logs/shape-snap-PL9q9-d2/server.log; O=logs/shape-q9-d2.out
st "pl80 snap-PL9q9, layout D + TWO replica rows at the rig's scale (9,216-row passes as three 3,072-row parts, lending + pull, no tier), own gating: $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); pipelined passes by hand-overs: $(grep -h 'rig: pipelined pass' $S | grep -o '[0-9]* hand-overs' | sort | uniq -c | sort -rn | head -4 | awk '{printf "%sx%s ", $1, $2}'); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-90); passes: $(grep 'prefill batch sizes seen' $O | sed 's/^.*: //' | cut -c1-140); $(grep '^rung' $O | sed 's/ (first turn [0-9]*)//' | cut -c1-90 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl80 done"
