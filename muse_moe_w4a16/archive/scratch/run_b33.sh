#!/bin/bash
cd /work/muse_moe_w4a16
echo "== lab147 (BPF, local)"; flock /work/.gpu.lock timeout 1800 python tools/labrun.py sub_lab147.py > scratch/lab147_local.log 2>&1; grep -E "^lab |A/B|^i2.*(items|B by class)|built|Error|error|Traceback|prepare total|failed" scratch/lab147_local.log | cut -c1-500 | head -60
echo B33DONE
