#!/bin/bash
cd /work/muse_moe_w4a16
while pgrep -f "run_b4[23].sh" > /dev/null; do sleep 10; done
echo "== xlab20e emulated (grid 80)"; XLAB_GRID=80 flock /work/.gpu.lock timeout 1800 python tools/labrun.py scratch/xlab20e.py > scratch/xlab20e_g80.log 2>&1; grep -E "grid override|xlab total|end spread|latest|per-CTA budget|useg .* phase|dbg |Error|Traceback" scratch/xlab20e_g80.log | cut -c1-330 | head -60
echo B44DONE
