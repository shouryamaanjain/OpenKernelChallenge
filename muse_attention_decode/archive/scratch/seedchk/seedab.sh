#!/bin/bash
# held-out-input robustness: final62d vs final62f (XRTC buckets 0 / 2) at input seeds 4242 / 31337; v32 s = unchanged control
SH="32:sliding:1,32:full:1,16:sliding:8,16:full:8,32:sliding:8"
run() { echo "== $1 seed $2 $(date -u +%H:%M:%S)"
  docker exec -e REPS=20 -e SEED=$2 okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 /work/muse_attention_decode/scratch/seedchk/nearby_seed.py /work/muse_attention_decode/scratch/layernb/val_$1.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -6; }
for s in 4242 31337; do run f62d $s; run f62f $s; done
echo SEEDDONE
