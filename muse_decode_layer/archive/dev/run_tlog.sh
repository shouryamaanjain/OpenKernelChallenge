#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do
for g in 132 68 100; do
  MUSE_OGRID8=$g TL_SHAPES=v1s,d1s timeout 900 python3 dev/tl_local.py dev/scratch_tl57.py 2>&1 | grep "^TL [dv]" | sed "s/^/R$r g$g /"
done
done
echo ALLDONE
