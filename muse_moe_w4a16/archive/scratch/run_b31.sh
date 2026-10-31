#!/bin/bash
cd /work/muse_moe_w4a16
echo "== lab xlab24 (smw, STACK 0)"; flock /work/.gpu.lock timeout 1200 python tools/labrun.py sub_xlab24.py > scratch/xlab24_local.log 2>&1; grep -E "xlab|smw probe|built|prepare total|Error|Traceback" scratch/xlab24_local.log | head -30
echo "== hybcheck v172icw2 (SMW on)"; python tools/hybcheck_l.py sub_v172icw2.py 2>&1 | grep -E "pass|FAIL|WATCHDOG|smw probe" | tail -3
echo B31DONE
