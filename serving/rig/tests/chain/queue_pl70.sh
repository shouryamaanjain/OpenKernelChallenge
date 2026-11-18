#!/usr/bin/env bash
# Queue 70: what 6b (wt-pl9v: an SP pass's draft context projected per shard before the gather) does to the pass
# peak, measured on the tree itself instead of the stand-in replay (--taps-kb 16). Model -e64b2 at half the judge's
# sizes, BF16 path forced, no tier, pull; allocation history recorded and replayed at the judge's rows (rank 1).
#   1. three 5,464-row parts per 16,384-row pass (judge: three 10,928 per 32,768): against pl57 (wt-pl9q9: fresh 32
#      users +9.41 GiB, ladder +8.82).
#   2. layout D: 24,576-row passes as three 8,192-row parts (judge: 49,152 / 16,384): against pl62 (+10.99 / +12.31).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/wt-pl9v
run() {  # tag chunk part kv plan extra-env pass-rows bound label
  docker exec okc-serve rm -rf /work/serving/rig/alloc/$1
  PLAN="$5" MODEL=-e64b2 KV=$4 CHUNK=$2 RUNG_S=1200 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_SORT_BF16=1 $6 RIG_ALLOC_TRACE=/work/serving/rig/alloc/$1" \
    tests/varied_mem.sh $T $1 --layernorm-sp-pipeline-part-tokens $3 --layernorm-sp-pipeline-pull > logs/varied-$1.out 2>&1
  local S=logs/varied-wt-pl9v-$1/server.log O=logs/varied-$1.out
  ./ctl.sh stop > /dev/null 2>&1
  one() { timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$1 --rank 1 --ladder --scale 2 --pass-rows $7 --policy $2 --users $3 --reps $4 > logs/replay-$1-$2-u$3.out 2>&1
          echo "$2 $3 users x$4: $(grep -E 'users rep' logs/replay-$1-$2-u$3.out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)"; }
  local tag=$1 pr=$7 bd=$8
  rep() { timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$tag --rank 1 --ladder --scale 2 --pass-rows $pr --policy $1 --users $2 --reps $3 > logs/replay-$tag-$1-u$2.out 2>&1
          echo "$1 $2 users x$3: $(grep -E 'users rep' logs/replay-$tag-$1-u$2.out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)"; }
  st "pl70 wt-pl9v (6b), $9: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); GPU at ready $(grep 'GPU MiB per rank at ready' $O | sed 's/^.*ready: //' | cut -c1-60) | replay at the judge's rows: $(rep soft:$bd 32 1) | $(rep soft:$bd 1,4,16,32 3) | $(rep none 32 1) | live peak per pass: $(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$tag --analyze --rank 1 2>&1 | grep 'pass rows' | grep -o 'rows *[0-9]*:.*KB per row)' | sed 's/:.*live at peak/ /' | head -4 | tr '\n' ';' | cut -c1-220)"
}
run tv9a3 16384 5464 70000 "1:58000:3:753:0 4:10000:3:753:0" "RIG_SORT_BF16_MIN=4096 RIG_SORT_BF16_BLOCK=4096" 32768 7.0 "three 5,464-row parts per 16,384-row pass"
run tv9d 24576 8192 80000 "1:58000:3:753:0 4:14000:3:753:0" "" 49152 10.5 "layout D at half scale (24,576-row passes as three 8,192-row parts)"
st "queue pl70 done"
