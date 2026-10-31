#!/bin/bash
cd /work/muse_moe_w4a16
echo "== hybcheck sub_v172ic"; python tools/hybcheck_l.py sub_v172ic.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
for c in 5 4; do echo "== freshstress sub_v172ic $c"; flock /work/.gpu.lock timeout 600 python tools/freshstress.py sub_v172ic.py $c 40 2>&1 | tail -1; done
echo "== judge W"; python tools/judge_local.py --check-every 10 --reps 40 --only 128,256 sub_v155h.py sub_v161ic.py sub_v172ic.py 2>&1 | grep -E "GEOMEAN|A/B|FAIL|Error|Traceback"
for f in sub_v172m sub_v172x sub_v172mx sub_v172e sub_v172me sub_v172mxe; do
  echo "== hybcheck $f"; python tools/hybcheck_l.py $f.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
done
for f in sub_v172mx sub_v172mxe; do for c in 5 4; do echo "== freshstress $f $c"; flock /work/.gpu.lock timeout 600 python tools/freshstress.py $f.py $c 40 2>&1 | tail -1; done; done
echo "== lab xlab21"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab21.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -8
echo B21DONE
