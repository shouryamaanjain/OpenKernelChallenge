#!/bin/bash
# v16 s / v32 s attn8g3 / attn8g cluster size forced (bypasses the _A_MAX_CLUSTERS_H occ-1 table): default v16 C 3, v32 C 2.
D=/home/ubuntu/okc-work/muse_attention_decode/scratch/layernb
run() { echo "== $1 round $2 $(date -u +%H:%M:%S)"; shift 2
  docker exec -e REPS=20 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/sl8_f62d.py '16:sliding:8,32:sliding:8'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -4; }
for rnd in 1 2; do
  run C0 $rnd -e ATST_SL8C=
  run C4 $rnd -e ATST_SL8C=16:4,32:3
  run C2 $rnd -e ATST_SL8C=16:2
done
echo SL8DONE
