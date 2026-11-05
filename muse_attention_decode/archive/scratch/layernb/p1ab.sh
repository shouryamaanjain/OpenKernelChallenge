#!/bin/bash
# A7 pre-wait K/V gather (PDLKV) at d1 f: MUSE_A7PDLKV_MINB=1 (PDLKV on for every A7 launch) vs default 17 (off for B < 17).
# A7 at d1 f co-resides with the T 1 qkv since A7_CARVE1 (starts ~2 us vs 10), so the pre-wait gathers can now overlap the qkv.
SH="1:full:1,2:full:1,3:sliding:1,1:full:1:20000"
run() { echo "== $1 round $2 $(date -u +%H:%M:%S)"; shift 2
  docker exec -e REPS=30 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/val_f62d.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -6; }
for rnd in 1 2; do
  run P0 $rnd -e MUSE_A7PDLKV_MINB=17
  run P1 $rnd -e MUSE_A7PDLKV_MINB=1
done
echo P1DONE
