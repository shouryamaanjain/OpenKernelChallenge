#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B17DONE scratch/run_b17.log 2>/dev/null; do sleep 10; done
for f in sub_v161ia sub_v161ic sub_v161ix sub_v161iy; do
  echo "== hybcheck $f"; python tools/hybcheck_l.py $f.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
done
for f in sub_v161ic sub_v161ix sub_v161iy; do for c in 5 4; do echo "== freshstress $f $c"; flock /work/.gpu.lock timeout 600 python tools/freshstress.py $f.py $c 40 2>&1 | tail -1; done; done
echo B18DONE
