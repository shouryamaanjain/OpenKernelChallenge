#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q CSCXDONE scratch/run_cscx.log 2>/dev/null; do sleep 10; done
echo "== freshstress v161ih"; for c in 5 4 0 3; do flock /work/.gpu.lock timeout 600 python tools/freshstress.py sub_v161ih.py $c 60 2>&1 | tail -1; done
echo "== lab xlab16"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab16.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -20
echo "== lab144"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_lab144.py 2>&1 | grep -E "^lab |builds joined|prepare total|True|False|Error|Traceback" | head -30
echo B3DONE
