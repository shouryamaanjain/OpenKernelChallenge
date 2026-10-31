#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B7DONE scratch/run_b7.log 2>/dev/null; do sleep 10; done
for c in m x e mx me mxe; do
  echo "== hybcheck v162$c"; timeout 900 python tools/hybcheck_l.py sub_v162$c.py 2>&1 | grep -E "pass|FAIL" | tail -2
  for k in 5 4; do flock /work/.gpu.lock timeout 600 python tools/freshstress.py sub_v162$c.py $k 40 2>&1 | tail -1; done
done
echo B8DONE
