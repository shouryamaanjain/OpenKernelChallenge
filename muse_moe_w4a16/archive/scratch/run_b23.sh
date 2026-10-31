#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q B22DONE scratch/run_b22.log 2>/dev/null; do sleep 10; done
echo "== judge all shapes"; python tools/judge_local.py --check-every 10 --reps 60 sub_v155h.py sub_v172ic.py 2>&1 | grep -E "bs=|GEOMEAN|A/B|FAIL|Error|Traceback"
echo B23DONE
