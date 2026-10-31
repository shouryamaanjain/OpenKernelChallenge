#!/bin/bash
cd /work/muse_moe_w4a16
for f in sub_v172ic sub_v161ia; do echo "== hybcheck $f"; python tools/hybcheck_l.py $f.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2; done
for c in 5 4; do echo "== freshstress sub_v172ic $c"; flock /work/.gpu.lock timeout 600 python tools/freshstress.py sub_v172ic.py $c 40 2>&1 | tail -1; done
echo "== harness tests v172ic"; timeout 1200 python /work/harness/run.py /work/muse_moe_w4a16 sub_v172ic.py --no-bench 2>&1 | grep -E "PASS|FAIL|prepare"
echo "== lab xlab20 (useg)"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab20.py > scratch/xlab20_local.log 2>&1; grep -E "xlab total|useg .* phase|prepare total|Error|Traceback" scratch/xlab20_local.log | head -40
echo "== lab xlab21"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab21.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -6
echo "== lab xlab22"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab22.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -6
echo B29DONE
