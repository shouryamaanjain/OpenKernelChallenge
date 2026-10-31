#!/bin/bash
cd /work/muse_moe_w4a16
echo "== lab xlab24 (smw)"; flock /work/.gpu.lock timeout 1200 python tools/labrun.py sub_xlab24.py > scratch/xlab24_local.log 2>&1; grep -E "xlab|SMW|smw|built|prepare total|Error|Traceback" scratch/xlab24_local.log | head -30
echo B30DONE
