#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B6DONE scratch/run_b6.log 2>/dev/null; do sleep 10; done
echo "== bitwise v163c (CSCL2) vs v150par"; python scratch/csc_check.py sub_v150par.py sub_v163c.py 2>&1 | tail -1
echo "== judge A"; python tools/judge_local.py --check-every 0 --reps 60 --only 1,8,16,32 sub_v150par.py sub_v161c.py sub_v163c.py scratch/sub_csc_nop.py 2>&1 | grep -E "GEOMEAN|A/B|Error|Traceback"
echo B9DONE
