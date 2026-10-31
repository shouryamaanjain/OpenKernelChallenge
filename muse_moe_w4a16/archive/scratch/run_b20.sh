#!/bin/bash
cd /work/muse_moe_w4a16
echo "== hybcheck sub_v161icp"; python tools/hybcheck_l.py sub_v161icp.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
for c in 5 4; do echo "== freshstress sub_v161icp $c"; flock /work/.gpu.lock timeout 600 python tools/freshstress.py sub_v161icp.py $c 40 2>&1 | tail -1; done
echo "== judge W"; python tools/judge_local.py --check-every 10 --reps 40 --only 128,256 sub_v155h.py sub_v161ic.py sub_v161icp.py 2>&1 | grep -E "GEOMEAN|A/B|FAIL|Error|Traceback"
echo "== lab xlab14b"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab14b.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -8
echo B20DONE
