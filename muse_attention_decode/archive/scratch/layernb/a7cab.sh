#!/bin/bash
# combined env-only attention knob A/B on final62d + MUSE_A7C32 knob (a7c_f62d.py: renamed copy, same modules, no rebuild).
# Knob -> shape: A7C32 -> d32 s (A7 carveout 58; bit 2 also the T 17-32 qkv wq carve); SLIDE_ST3=1 -> d1 s; HSU16 -> d16 f; HSU -> d32 f.
SH="32:sliding:1,1:sliding:1,16:full:1,32:full:1"
run() { echo "== $1 round $2 $(date -u +%H:%M:%S)"; shift 2
  docker exec -e REPS=30 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/a7c_f62d.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -6; }
for rnd in 1 2; do
  run V0 $rnd -e MUSE_A7C32=0
  run V1 $rnd -e MUSE_A7C32=3 -e MUSE_A_SLIDE_ST3=1 -e MUSE_A_HSU16=12 -e MUSE_A_HSU=8
  run V2 $rnd -e MUSE_A7C32=1 -e MUSE_A_HSU16=16 -e MUSE_A_HSU=16
done
echo A7CDONE
