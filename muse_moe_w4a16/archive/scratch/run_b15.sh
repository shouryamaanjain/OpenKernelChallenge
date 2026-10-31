#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B14DONE scratch/run_b14.log 2>/dev/null; do sleep 10; done
for L in sub_xlab18 sub_xlab19 sub_xlab17 sub_xlab20; do echo "== lab $L"; flock /work/.gpu.lock timeout 900 python tools/labrun.py $L.py 2>&1 | grep -E "xlab total|built|prepare total|useg .*phase A|True|False|Error|Traceback" | head -12; done
echo "== lab145"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_lab145.py 2>&1 | grep -E "^lab |builds joined|prepare total|True|False|Error|Traceback" | head -30
echo B15DONE
