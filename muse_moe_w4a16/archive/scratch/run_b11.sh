#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B9DONE scratch/run_b9.log 2>/dev/null; do sleep 10; done
echo "== bitwise v165c (CSCL2 split waits) vs v150par"; python scratch/csc_check.py sub_v150par.py sub_v165c.py 2>&1 | tail -1
echo "== judge A"; python tools/judge_local.py --check-every 0 --reps 60 --only 1,8,16,32 sub_v150par.py sub_v161c.py sub_v165c.py scratch/sub_csc_nop.py 2>&1 | grep -E "GEOMEAN|A/B|Error|Traceback"
echo "== hybcheck v165ih"; python tools/hybcheck_l.py sub_v165ih.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -3
echo "== freshstress v165ih"; for c in 5 4; do flock /work/.gpu.lock timeout 600 python tools/freshstress.py sub_v165ih.py $c 60 2>&1 | tail -1; done
echo "== judge W"; python tools/judge_local.py --check-every 10 --reps 40 --only 128,256 sub_v155h.py sub_v159ih.py sub_v165ih.py 2>&1 | grep -E "GEOMEAN|A/B|FAIL|Error|Traceback"
echo "== lab xlab18"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab18.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -10
for f in sub_v165ch sub_v166m sub_v166x sub_v166e sub_v166mx sub_v166me sub_v166mxe; do
  echo "== hybcheck $f"; python tools/hybcheck_l.py $f.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
  for c in 5 4; do flock /work/.gpu.lock timeout 600 python tools/freshstress.py $f.py $c 30 2>&1 | tail -1; done
done
echo B11DONE
