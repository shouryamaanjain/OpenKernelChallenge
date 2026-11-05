#!/bin/bash
# nearby check of MUSE_A7C32=1 on the other A7 sliding shapes it touches (B > 16), 2 rounds
SH="17:sliding:1,31:sliding:1,33:sliding:1,32:sliding:1:20000,32:sliding:1:120000"
run() { echo "== $1 round $2 $(date -u +%H:%M:%S)"; shift 2
  docker exec -e REPS=30 "$@" okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/a7c_f62d.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -6; }
for rnd in 1 2; do
  run N0 $rnd -e MUSE_A7C32=0
  run N1 $rnd -e MUSE_A7C32=1
done
echo A7CNBDONE
