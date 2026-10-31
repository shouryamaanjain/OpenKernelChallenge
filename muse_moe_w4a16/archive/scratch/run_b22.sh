#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B21DONE scratch/run_b21.log 2>/dev/null; do sleep 10; done
echo "== lab xlab22"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab22.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -8
echo B22DONE
