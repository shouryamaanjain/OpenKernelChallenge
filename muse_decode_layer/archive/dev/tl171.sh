#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do
for f in sub_tl170.py sub_tl171.py; do
  echo "== $f"
  TL_SHAPES=d1s,v1s,d16s,d32s MUSE_MOEH=0 MUSE_MOE8_MAXT=32 MUSE_M8DYN=25 python3 dev/tl_local.py $f 2>&1 | grep "^TL \|rror" | cut -c1-400
done
done
