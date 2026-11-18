#!/usr/bin/env bash
# Queue 71 (Nov 18): do the ranks of tonight's tree trim at the SAME exchanges when their sizes differ? snap-PL9q1
# under its own flags on model -e128b2 (32 experts per rank, BF16 first + last layer: lending + the fused BF16
# scratch in the same passes), 8,192-row passes as two 4,096-row parts, RIG_LOG_TRIM=1. Per rank: number of trims
# and their sizes. (Timing on the shared card means nothing; the counts and their alignment do.)
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
for T in snap-PL9q1 snap-PL9q9; do
  TAG=-trims MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=9000 TURNS=3 CHUNK=8192 NO_HICACHE=1 \
    EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=4096 RIG_SORT_BF16_BLOCK=4096" \
    tests/judge_shape_repro.sh /work/serving/$T --layernorm-sp-lend-experts --max-prefill-tokens 8192 --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull > logs/shape-$T-trims.out 2>&1
  S=logs/shape-$T-trims/server.log
  st "pl71 $T, 8,192-row passes as two 4,096-row parts, lending + pull on -e128b2: $(grep -c 'failed=0' logs/shape-$T-trims.out) of 2 rungs clean; pipelined passes $(grep -c 'rig: pipelined pass' $S); trims per rank: $(grep -h 'rig: cache trim' $S | grep -o 'pid=[0-9]*' | sort | uniq -c | awk '{printf "%s ", $1}'); distinct (trim number, reserved before -> after) tuples over the ranks: $(grep -h 'rig: cache trim' $S | sed 's/^.*rig: cache trim //' | cut -d'(' -f1 | sort | uniq -c | awk '{print $1}' | sort -n | uniq -c | awk '{printf "%s tuples seen on %s rank(s); ", $1, $2}') first: $(grep -h 'rig: cache trim' $S | head -4 | sed 's/^.*pid=\([0-9]*\)\] rig: cache trim /\1: /' | cut -c1-70 | tr '\n' '|')"
done
./ctl.sh stop > /dev/null 2>&1
st "queue pl71 done"
