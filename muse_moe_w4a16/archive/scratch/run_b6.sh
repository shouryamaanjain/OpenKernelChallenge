#!/bin/bash
cd /work/muse_moe_w4a16
echo "== bitwise v161c (vectorized CSCL) vs v150par"; python scratch/csc_check.py sub_v150par.py sub_v161c.py 2>&1 | tail -1
echo "== hybcheck v161ih"; timeout 900 python tools/hybcheck_l.py sub_v161ih.py 2>&1 | grep -E "pass|FAIL" | tail -5
echo "== freshstress v161ih"; for c in 5 4 0 3; do flock /work/.gpu.lock timeout 600 python tools/freshstress.py sub_v161ih.py $c 60 2>&1 | tail -1; done
echo "== judge A"; python tools/judge_local.py --check-every 0 --reps 60 --only 1,8,16,32 sub_v150par.py sub_v161c.py scratch/sub_v161c_noexp.py scratch/sub_csc_nop.py 2>&1 | grep -E "GEOMEAN|A/B|Error|Traceback"
echo "== judge W"; python tools/judge_local.py --check-every 10 --reps 40 --only 128,256 sub_v155h.py sub_v159ih.py sub_v161ih.py 2>&1 | grep -E "GEOMEAN|A/B|FAIL|Error|Traceback"
echo "== lab xlab16"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab16.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -20
echo "== lab144"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_lab144.py 2>&1 | grep -E "^lab |builds joined|prepare total|True|False|Error|Traceback" | head -30
echo B6DONE
