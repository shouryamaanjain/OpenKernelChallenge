#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B26DONE scratch/run_b26.log 2>/dev/null; do sleep 10; done
for f in sub_v172cc sub_v174ic; do echo "== hybcheck $f"; python tools/hybcheck_l.py $f.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2; done
echo B27DONE
