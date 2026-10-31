#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B4DONE scratch/run_b4.log 2>/dev/null; do sleep 10; done
echo "== bitwise v161c_x vs v150par"; python scratch/csc_check.py sub_v150par.py scratch/sub_v161c_x.py 2>&1 | tail -1
echo "== judge A"; python tools/judge_local.py --check-every 0 --reps 60 --only 1,8,16,32 sub_v150par.py sub_v161c.py scratch/sub_v161c_x.py scratch/sub_v161c_noexp.py scratch/sub_csc_nop.py 2>&1 | grep -E "GEOMEAN|A/B|Error|Traceback"
echo B5DONE
