#!/bin/bash
cd /work/muse_moe_w4a16
for f in sub_v172m sub_v172x sub_v172mx sub_v172e sub_v172l sub_v172mxe sub_v174ic sub_v172cc; do echo "== hybcheck $f"; python tools/hybcheck_l.py $f.py 2>&1 | grep -E "pass|FAIL|WATCHDOG|Error" | tail -2; done
echo B36DONE
