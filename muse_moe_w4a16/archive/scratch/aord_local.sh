#!/bin/bash
cd /work/muse_moe_w4a16
for L in R F; do
echo "== aord$L native $(date -u +%H:%M:%S)"
timeout 700 python -u tools/runlab_local.py sub_aord$L.py 2>&1 | grep "aord"
done
echo "== done $(date -u +%H:%M:%S)"
