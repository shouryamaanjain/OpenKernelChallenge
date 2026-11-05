#!/bin/bash
SH="32:sliding:8,32:sliding:8:120000"
for rnd in 3 4 5; do
for V in g3 val; do
  echo "== $V round $rnd $(date -u +%H:%M:%S)"
  docker exec -e REPS=40 okc bash -lc "cd /work/muse_decode_layer && timeout 1500 python3 dev/nearby.py /work/muse_attention_decode/scratch/layernb/${V}_f62d.py '$SH'" 2>&1 | grep -E "bs |Error|error:|Traceback|FAIL|mismatch" | head -6
done; done
echo G3DONE2
