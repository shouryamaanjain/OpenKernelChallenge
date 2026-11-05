#!/bin/bash
# HS full attention split shape in-layer: Ca 2 (default) vs Ca 1 with the same Ka*Ca (d32 f 4x2 -> 8x1, d16 f 8x2 -> 16x1). Python-only.
run() { echo "== $1 $2 round $3 $(date -u +%H:%M:%S)"; local sh=$2; shift 3
  docker exec -e REPS=30 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/spl_f62d.py '$sh'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -4; }
for rnd in 1 2; do
  run S0 "32:full:1,16:full:1" $rnd -e ATST_ASPLIT=
  run S32 "32:full:1" $rnd -e ATST_ASPLIT=8,1
  run S16 "16:full:1" $rnd -e ATST_ASPLIT=16,1
done
echo SPLDONE
