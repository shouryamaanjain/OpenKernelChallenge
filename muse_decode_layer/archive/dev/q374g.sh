#!/bin/bash
cd /work/muse_decode_layer
for b in 32 31 33 24; do
  flock /work/.gpu.lock timeout 900 python3 dev/_one_nearby.py sub_v374g.py $b sliding 8 80000 2>&1 | grep -E "ok|FAIL|rror|Trace" | tail -2 | sed "s/^/B$b: /"
done > dev/q374g.log 2>&1
echo DONE >> dev/q374g.log
