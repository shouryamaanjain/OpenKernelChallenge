#!/bin/bash
# attn8q (L 8 full) split shape in-layer: default (v16 f 4x2, v32 f 2x2 = 256 CTAs ~1.94 waves) vs one-wave splits. Python-only.
D=/home/ubuntu/okc-work/muse_attention_decode/scratch/layernb
until grep -q SPLDONE $D/splab_f62d.txt 2>/dev/null; do sleep 5; done
run() { echo "== $1 $2 round $3 $(date -u +%H:%M:%S)"; local sh=$2; shift 3
  docker exec -e REPS=20 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/spl_f62d.py '$sh'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -4; }
for rnd in 1 2; do
  run Q0 "16:full:8,32:full:8" $rnd -e ATST_ASPLIT=
  run Q16 "16:full:8" $rnd -e ATST_ASPLIT=2,2
  run Q32 "32:full:8" $rnd -e ATST_ASPLIT=1,2
done
echo SPL8DONE
