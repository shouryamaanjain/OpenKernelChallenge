#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do
for f in sub_tl170.py sub_tl172.py; do
  echo "== $f"
  TL_SHAPES=v1s,v1f,v16s MUSE_MOEH=0 python3 dev/tl_local.py $f 2>&1 | grep "^TL \|rror" | cut -c1-330
done
done
