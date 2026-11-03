#!/bin/bash
cd /work/muse_moe_w4a16
for L in E F; do
echo "== d1ord$L native $(date -u +%H:%M:%S)"
timeout 600 python -u tools/runlab_local.py sub_d1ord$L.py 2>&1 | grep "d1ab"
done
echo "== done $(date -u +%H:%M:%S)"
