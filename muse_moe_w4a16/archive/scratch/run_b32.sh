#!/bin/bash
cd /work/muse_moe_w4a16
echo "== lab146 (IT2 traces, local)"; flock /work/.gpu.lock timeout 1500 python tools/labrun.py sub_lab146.py > scratch/lab146_local.log 2>&1; grep -E "^i2|lab |built|Error|Traceback|prepare total" scratch/lab146_local.log | head -60
echo B32DONE
