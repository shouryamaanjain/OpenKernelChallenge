#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do
for h in 0 8; do
  echo "== MOEH $h"
  TL_SHAPES=v16s,v32s,v16f MUSE_MOEH=$h python3 dev/tl_local.py sub_tlh169.py 2>&1 | grep "TL \|Error\|error" | cut -c1-400
done
done
