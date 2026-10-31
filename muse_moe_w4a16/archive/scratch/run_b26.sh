#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B25DONE scratch/run_b25.log 2>/dev/null; do sleep 10; done
for f in sub_v172ic sub_v172l sub_v172ml sub_v172mxl sub_v172xl; do
  echo "== hybcheck $f"; python tools/hybcheck_l.py $f.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
done
for f in sub_v172l sub_v172mxl; do for c in 5 4; do echo "== freshstress $f $c"; flock /work/.gpu.lock timeout 600 python tools/freshstress.py $f.py $c 40 2>&1 | tail -1; done; done
echo "== lab xlab21 (new glue)"; flock /work/.gpu.lock timeout 900 python tools/labrun.py sub_xlab21.py 2>&1 | grep -E "xlab total|built|prepare total|True|False|Error|Traceback" | head -6
echo B26DONE
