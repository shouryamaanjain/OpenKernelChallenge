#!/bin/bash
cd /work/muse_moe_w4a16
echo "== hybcheck sub_v174ic"; python tools/hybcheck_l.py sub_v174ic.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
echo "== judge bs1/bs8"; python tools/judge_local.py --check-every 10 --reps 80 --only 1,8 sub_v155h.py sub_v172ic.py sub_v174ic.py 2>&1 | grep -E "GEOMEAN|A/B|FAIL|Error|Traceback"
echo B25DONE
