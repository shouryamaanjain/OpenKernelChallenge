#!/bin/bash
# follow-up: MUSE_A7C32 bit 4 (A7 pre-wait K/V gather at sliding 16 < B <= 32) alone and with the carve bits (7), on a7c4_f62d.py
D=/home/ubuntu/okc-work/muse_attention_decode/scratch/layernb
SH="32:sliding:1,31:sliding:1,32:full:1"
run() { echo "== $1 round $2 $(date -u +%H:%M:%S)"; shift 2
  docker exec -e REPS=30 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/a7c4_f62d.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -6; }
for rnd in 1 2; do
  run W0 $rnd -e MUSE_A7C32=0
  run W4 $rnd -e MUSE_A7C32=4
  run W7 $rnd -e MUSE_A7C32=7
done
echo A7C4DONE
