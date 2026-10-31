#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B12DONE scratch/run_b12.log 2>/dev/null; do sleep 10; done
for L in sub_xlab17 sub_xlab19; do echo "== lab $L"; flock /work/.gpu.lock timeout 900 python tools/labrun.py $L.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -8; done
echo "== lab145"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_lab145.py 2>&1 | grep -E "^lab |builds joined|prepare total|True|False|Error|Traceback" | head -30
echo B13DONE
