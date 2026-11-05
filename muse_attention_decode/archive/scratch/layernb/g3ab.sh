#!/bin/bash
# v32s G3 A/B in-layer (final62d renamed copy val_f62d.py = A; g3_f62d.py = A + G3_BATCHES (1, 16, 32) = B; same CUDA modules)
D=/home/ubuntu/okc-work/muse_attention_decode/scratch/layernb
until grep -q DONE80 $D/nb80_f62d.txt 2>/dev/null; do sleep 20; done
SH="32:sliding:8,33:sliding:8,32:sliding:8:40000"
for rnd in 1 2; do
for V in val g3; do
  echo "== $V round $rnd $(date -u +%H:%M:%S)"
  docker exec -e REPS=30 okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/${V}_f62d.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -6
done; done
echo G3DONE
