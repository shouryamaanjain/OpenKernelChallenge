#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B6DONE scratch/run_b6.log 2>/dev/null; do sleep 10; done
echo "== hybcheck v161ch"; timeout 900 python tools/hybcheck_l.py sub_v161ch.py 2>&1 | grep -E "pass|FAIL" | tail -3
echo "== hybcheck v161ia"; timeout 900 python tools/hybcheck_l.py sub_v161ia.py 2>&1 | grep -E "pass|FAIL" | tail -3
echo B7DONE
