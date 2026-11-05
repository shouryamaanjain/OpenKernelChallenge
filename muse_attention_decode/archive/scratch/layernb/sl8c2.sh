#!/bin/bash
# confirm v16 s attn8g3 C 2 (forced) vs table C 3 on the final62f base; v16 f = control (unaffected)
SH="16:sliding:8,16:sliding:8:20000,16:sliding:8:120000,16:full:8"
run() { echo "== $1 round $2 $(date -u +%H:%M:%S)"; shift 2
  docker exec -e REPS=20 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/sl8_f62f.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -6; }
for rnd in 1 2 3; do
  run B0 $rnd -e ATST_SL8C=
  run B2 $rnd -e ATST_SL8C=16:2
done
echo SL8C2DONE
