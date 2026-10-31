#!/bin/bash
cd /work/muse_moe_w4a16
echo "== xlab20 (per-CTA ends, local)"; flock /work/.gpu.lock timeout 1500 python tools/labrun.py sub_xlab20.py > scratch/xlab20_local2.log 2>&1; grep -E "xlab total|end spread|latest|analysis failed|Error|Traceback|prepare total" scratch/xlab20_local2.log | cut -c1-400 | head -50
echo B34DONE
