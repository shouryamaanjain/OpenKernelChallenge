#!/bin/bash
# attn8q (L 8 full) more splits in-layer: default 256 CTAs vs 512 CTAs. Python-only (spl_f62d.py, ATST_ASPLIT = global (K, C)).
run() { echo "== $1 $2 round $3 $(date -u +%H:%M:%S)"; local sh=$2; shift 3
  docker exec -e REPS=20 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/spl_f62d.py '$sh'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -4; }
for rnd in 1 2; do
  run R0 "16:full:8,32:full:8" $rnd -e ATST_ASPLIT=
  run R16a "16:full:8" $rnd -e ATST_ASPLIT=8,2
  run R16b "16:full:8" $rnd -e ATST_ASPLIT=4,4
  run R32a "32:full:8" $rnd -e ATST_ASPLIT=4,2
  run R32b "32:full:8" $rnd -e ATST_ASPLIT=2,4
done
echo SPL8BDONE
