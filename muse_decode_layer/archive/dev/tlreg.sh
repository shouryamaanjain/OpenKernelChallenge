#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do
for v in 161 166 167; do
  echo "== v$v"
  TL_SHAPES=d1s,d1f,v1s MUSE_MOE8_MAXT=8 python3 dev/tl_local.py sub_tl_r$v.py 2>&1 | grep "^TL \|rror" | cut -c1-420
done
done
