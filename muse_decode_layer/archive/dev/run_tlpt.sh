#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do
for pt in none ws_acc qkvf+ws0 m8z cnt scr; do
  if [ "$pt" = none ]; then e=""; else e="$pt"; fi
  TL_PRETOUCH=$e TL_SHAPES=d1s,d16s timeout 900 python3 dev/tl_local.py dev/scratch_tl55pt.py 2>&1 | grep "^TL \|rror" | grep -v "TL done" | sed "s/^/R$r $pt /"
done
done
echo ALLDONE
