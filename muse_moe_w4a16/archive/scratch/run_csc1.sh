#!/bin/bash
cd /work/muse_moe_w4a16
echo "== hybcheck v159ih"; python tools/hybcheck_l.py sub_v159ih.py 2>&1 | tail -4
echo "== hybcheck v160mh"; python tools/hybcheck_l.py sub_v160mh.py 2>&1 | tail -4
echo "== judge A path"; python tools/judge_local.py --check-every 10 --reps 60 --only 1,8,16,32 sub_v150par.py sub_v159c_new.py 2>&1 | grep -E "bs=|GEOMEAN|A/B|FAIL"
echo "== judge W path"; python tools/judge_local.py --check-every 10 --reps 40 --only 128,256 sub_v155h.py sub_v159ih.py sub_v160mh.py 2>&1 | grep -E "bs=|GEOMEAN|A/B|FAIL"
echo ALLDONE
