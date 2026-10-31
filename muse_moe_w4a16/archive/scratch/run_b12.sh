#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B11DONE scratch/run_b11.log 2>/dev/null; do sleep 10; done
for f in sub_v165ia sub_v165ic sub_v167m sub_v167x sub_v167mx sub_v167e sub_v167me sub_v167mxe; do
  echo "== hybcheck $f"; python tools/hybcheck_l.py $f.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
done
echo B12DONE
