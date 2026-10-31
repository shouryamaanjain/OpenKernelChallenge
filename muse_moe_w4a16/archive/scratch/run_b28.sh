#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B27DONE scratch/run_b27.log 2>/dev/null; do sleep 10; done
echo "== lab xlab20 full"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab20.py > scratch/xlab20_local.log 2>&1; grep -E "useg" scratch/xlab20_local.log | head -60
echo B28DONE
