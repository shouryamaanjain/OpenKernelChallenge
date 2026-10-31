#!/bin/bash
cd /work/muse_moe_w4a16
echo "== bitwise v161c vs v150par"; python scratch/csc_check.py sub_v150par.py sub_v161c.py 2>&1 | tail -3
echo "== judge A"; python tools/judge_local.py --check-every 0 --reps 60 --only 1,8,16,32 sub_v150par.py sub_v159c_new.py sub_v161c.py scratch/sub_csc_nop.py 2>&1 | grep -E "bs=|GEOMEAN|A/B|Error|Traceback"
echo CSCLDONE
