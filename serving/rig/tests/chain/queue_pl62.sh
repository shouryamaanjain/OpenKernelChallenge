#!/usr/bin/env bash
# Queue 62 (after pl59): layout D on the Nov 19 candidate, for Nov 20: snap-PL9q9 on model -e64b2 at half the
# judge's sizes: 24,576-row passes as three 8,192-row parts (judge: 49,152 rows as three 16,384-row parts), no tier,
# pull, the BF16 path forced (16 experts per rank); allocation history recorded and replayed at the judge's rows
# with 49,152-row passes (rank 1), under the tree's bound (224 KiB a row of the largest pass = 10.5 GiB) and
# without it. Gives layout D's pass peak for the memory prediction (the flags' other costs, KV activation reserve
# and symmetric buffers at max-prefill-tokens 49,152, are outside torch's allocator and not in this number).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl59 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
docker exec okc-serve rm -rf /work/serving/rig/alloc/tq9d
PLAN="1:58000:3:753:0 4:14000:3:753:0" MODEL=-e64b2 KV=80000 CHUNK=24576 RUNG_S=1200 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_SORT_BF16=1 RIG_ALLOC_TRACE=/work/serving/rig/alloc/tq9d" \
  tests/varied_mem.sh $T tq9d --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-tq9d.out 2>&1
S=logs/varied-snap-PL9q9-tq9d/server.log; O=logs/varied-tq9d.out
st "pl62-1 snap-PL9q9, layout D at half scale (24,576-row passes as three 8,192-row parts, no tier, pull), BF16 first + last layers: rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); peak reserved $(grep -o 'peak [0-9.]*' $S | awk '{print $2}' | sort -n | tail -1) GiB; GPU at ready $(grep 'GPU MiB per rank at ready' $O | cut -c1-90); passes: $(grep 'prefill batch sizes seen' $O | cut -c1-200)"
./ctl.sh stop > /dev/null 2>&1
one() {  # policy users reps
  timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/tq9d --rank 1 --ladder --scale 2 --pass-rows 49152 --policy $1 --users $2 --reps $3 > logs/replay-tq9d-$1-u$2.out 2>&1
  echo "$1 $2 users x$3: $(grep -E 'users rep' logs/replay-tq9d-$1-u$2.out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)"
}
st "pl62-2 replay of the layout-D history (rank 1) at the judge's rows, 49,152-row passes | $(one soft:10.5 32 1) | $(one soft:10.5 1,4,16,32 3) | $(one none 32 1) | live peak per pass: $(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/tq9d --analyze --rank 1 2>&1 | grep 'pass rows' | grep -o 'rows *[0-9]*:.*KB per row)' | sed 's/:.*live at peak/ /' | head -5 | tr '\n' ';' | cut -c1-260)"
st "queue pl62 done"
