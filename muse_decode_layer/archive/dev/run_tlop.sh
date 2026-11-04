#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do
for op in 6 0; do
  MUSE_OPREW=$op TL_SHAPES=d1s,d16s timeout 900 python3 dev/tl_local.py dev/scratch_tl55.py 2>&1 | grep "^TL d" | sed "s/^/R$r op$op /"
done
done
echo ALLDONE
