#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do
for ov in "" "16:1:1=cs:16;32:1:1=cs:8" "16:1:1=cs:8;32:1:1=cs:4" "16:1:1=cs:4;32:1:1=cs:2"; do
  MUSE_A7T="$ov" TL_SHAPES=d16s,d32s timeout 1500 python dev/tl_local.py dev/tl/tl_a7t.py 2>&1 | grep -E "^TL (d|v)|Traceback|rror" | sed "s/^/[$ov] r$r /" >> dev/qa7t.log
done; done
echo DONE >> dev/qa7t.log
