#!/usr/bin/env bash
# Queue 65 (rig idle before the Nov 18 judge window): two Nov 20 options on the Nov 19 candidate tree snap-PL9q9,
# under its own gating on model -e128b2 (32 experts per rank, BF16 first + last layer), lending + pull + no tier.
#   1. layout D at the rig's scale: 12,288-row passes as three staggered 4,096-row parts (judge: 49,152 rows as
#      three 16,384-row parts), two replica rows. pl62 ran D with the BF16 path forced and no lending.
#   2. the Nov 19 layout (8,196-row passes as three 2,732-row parts) with FOUR replica rows.
# (No in-server comparison here: rank 0's second, fused call would not fit beside 12,288-row passes on the card.)
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
one() {  # tag chunk part rows label
  TAG=-$1 MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=$2 NO_HICACHE=1 \
    EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1" \
    tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens $2 --layernorm-sp-pipeline-part-tokens $3 --layernorm-sp-pipeline-pull \
    --layernorm-sp-expert-replicas $4 > logs/shape-$1.out 2>&1
  local S=logs/shape-snap-PL9q9-$1/server.log O=logs/shape-$1.out
  st "pl65 snap-PL9q9 own gating, $5: $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep 'GPU MiB per rank at' $O | cut -c1-100); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-100); pipelined passes by hand-overs: $(grep -h 'rig: pipelined pass' $S | grep -o '[0-9]* hand-overs' | sort | uniq -c | sort -rn | head -4 | awk '{printf "%sx%s ", $1, $2}'); passes: $(grep 'prefill batch sizes seen' $O | sed 's/^.*: //' | cut -c1-150); $(grep '^rung' $O | cut -c1-100 | tr '\n' ';')"
}
one q9d 12288 4096 2 "layout D at the rig's scale (12,288-row passes as three 4,096-row parts), two replica rows"
one q9r4 8196 2732 4 "three 2,732-row parts per 8,196-row pass, FOUR replica rows"
./ctl.sh stop > /dev/null 2>&1
st "queue pl65 done"
