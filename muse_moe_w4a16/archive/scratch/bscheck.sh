#!/bin/bash
cd /work/muse_moe_w4a16
for f in sub_v296.py sub_v297.py sub_v299.py; do
echo "== $f $(date -u +%H:%M:%S)"; flock /work/.gpu.lock timeout 1500 python3 tools/hybcheck_bs.py $f 2>&1 | tail -3
done
echo "== done $(date -u +%H:%M:%S)"
