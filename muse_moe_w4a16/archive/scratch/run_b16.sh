#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B15DONE scratch/run_b15.log 2>/dev/null; do sleep 10; done
for f in sub_v170m sub_v170x sub_v170mx sub_v170e sub_v170me sub_v170mxe sub_v168ia sub_v168ic; do
  echo "== hybcheck $f"; python tools/hybcheck_l.py $f.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
done
for f in sub_v170mx sub_v170mxe; do for c in 5 4; do echo "== freshstress $f $c"; flock /work/.gpu.lock timeout 600 python tools/freshstress.py $f.py $c 40 2>&1 | tail -1; done; done
echo B16DONE
