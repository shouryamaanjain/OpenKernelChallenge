#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do
for cfg in "1 0" "32 0" "32 25"; do
  set -- $cfg
  echo "== MAXT $1 DYN $2"
  TL_SHAPES=d1s,v1s,d16s,d32s MUSE_MOEH=0 MUSE_MOE8_MAXT=$1 MUSE_M8DYN=$2 python3 dev/tl_local.py sub_tl170.py 2>&1 | grep "^TL \|rror" | cut -c1-330
done
done
