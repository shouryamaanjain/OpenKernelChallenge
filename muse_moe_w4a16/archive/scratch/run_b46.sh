#!/bin/bash
cd /work/muse_moe_w4a16
echo "== xlab26e emulated (grid 80): refit WGS cost tables"; XLAB_GRID=80 flock /work/.gpu.lock timeout 1800 python tools/labrun.py scratch/xlab26e.py > scratch/xlab26e_g80.log 2>&1; grep -E "grid override|xlab bs|xlab total|built|Error|Traceback" scratch/xlab26e_g80.log | cut -c1-260 | head -16
echo B46DONE
