#!/bin/bash
cd /work/muse_moe_w4a16
echo "== bitwise v168c"; python scratch/csc_check.py sub_v150par.py sub_v168c.py 2>&1 | tail -1
echo "== bitwise v169c"; python scratch/csc_check.py sub_v150par.py sub_v169c.py 2>&1 | tail -1
echo "== judge A"; python tools/judge_local.py --check-every 0 --reps 60 --only 1,8,16,32 sub_v150par.py sub_v161c.py sub_v168c.py sub_v169c.py scratch/sub_csc_nop.py 2>&1 | grep -E "GEOMEAN|A/B|Error|Traceback"
echo "== hybcheck v168ih"; python tools/hybcheck_l.py sub_v168ih.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -3
echo "== freshstress v168ih"; for c in 5 4; do flock /work/.gpu.lock timeout 600 python tools/freshstress.py sub_v168ih.py $c 60 2>&1 | tail -1; done
echo "== judge W"; python tools/judge_local.py --check-every 10 --reps 40 --only 128,256 sub_v155h.py sub_v159ih.py sub_v168ih.py 2>&1 | grep -E "GEOMEAN|A/B|FAIL|Error|Traceback"
echo B14DONE
