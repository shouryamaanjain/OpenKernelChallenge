#!/bin/bash
# env-only attention knob values in-layer on final62d (renamed copy val_f62d.py; same modules, no rebuild).
# Each knob touches a different scored shape: HSU16 -> d16 f (HS, B <= 16), HSU -> d32 f (HS, B > 16), SLIDE_ST3=1 -> d1 s (3-stage).
D=/home/ubuntu/okc-work/muse_attention_decode/scratch/layernb
until grep -q G3DONE2 $D/g3ab2_f62d.txt 2>/dev/null; do sleep 10; done
SH="16:full:1,32:full:1,1:sliding:1"
run() { echo "== $1 round $2 $(date -u +%H:%M:%S)"; shift 2
  docker exec -e REPS=30 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/val_f62d.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -6; }
for rnd in 1 2; do
  run V0 $rnd -e MUSE_A_HSU16=8
  run V1 $rnd -e MUSE_A_HSU16=12 -e MUSE_A_HSU=8 -e MUSE_A_SLIDE_ST3=1
  run V2 $rnd -e MUSE_A_HSU16=16 -e MUSE_A_HSU=16
done
echo KNOBDONE
