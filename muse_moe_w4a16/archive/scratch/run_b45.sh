#!/bin/bash
cd /work/muse_moe_w4a16
while pgrep -f "run_b4[234].sh" > /dev/null; do sleep 10; done
echo "== hybcheck sub_v176mp"; python tools/hybcheck_l.py sub_v176mp.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
echo B45DONE
