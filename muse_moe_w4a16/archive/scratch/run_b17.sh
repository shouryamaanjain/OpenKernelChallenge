#!/bin/bash
cd /work/muse_moe_w4a16
while ! grep -q "== judge W" scratch/run_b14.log 2>/dev/null; do sleep 10; done
while ! grep -q B14DONE scratch/run_b14.log 2>/dev/null; do sleep 10; done
echo "== judge W (spin vs suspend expander, consumer-side)"; python tools/judge_local.py --check-every 10 --reps 40 --only 128,256 sub_v155h.py sub_v159ih.py sub_v165ih.py sub_v168ih.py 2>&1 | grep -E "GEOMEAN|A/B|FAIL|Error|Traceback"
echo B17DONE
