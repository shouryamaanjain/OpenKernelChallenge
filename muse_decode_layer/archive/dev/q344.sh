#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do for v in v338 v344; do
  TL_SHAPES=v32s,v32f,v16s,d32s timeout 1500 python dev/tl_local.py dev/tl/tl_$v.py 2>&1 | grep -E "^TL (d|v)" | sed "s/^/$v r$r /" >> dev/q344_tl.log
done; done
echo DONE >> dev/q344_tl.log
