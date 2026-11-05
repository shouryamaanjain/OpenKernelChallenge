#!/bin/bash
# final62f (XRTC bucket 2 = T 97-192) vs final62e on bucket-2 shapes (+ B 12 q8 = T 96 bucket-1 control). No-build renamed copies.
SH="16:sliding:8,16:full:8,15:sliding:8,15:full:8,17:sliding:8,17:full:8,13:sliding:8,24:full:8,12:sliding:8,16:sliding:8:20000,16:full:8:120000"
run() { echo "== $1 round $2 $(date -u +%H:%M:%S)"
  docker exec -e REPS=20 okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/val_$1.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -12; }
for rnd in 1 2; do run f62e $rnd; run f62f $rnd; done
echo V62FDONE
