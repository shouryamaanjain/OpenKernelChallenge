#!/bin/bash
cd /work/muse_moe_w4a16
while pgrep -f "run_b42.sh" > /dev/null; do sleep 10; done
echo "== emu84 A-path calibration rerun (full log: scratch/b43_emu84.log)"; timeout 3000 python tools/judge_local.py --no-base --reps 40 --grid 84 --only 1,16,32,8 sub_v155h.py scratch/emu_ae.py scratch/emu_n16.py scratch/emu_d3.py > scratch/b43_emu84.log 2>&1; echo "exit $?"; grep -E "A/B|Error|Traceback|error" scratch/b43_emu84.log | tail -8
echo B43DONE
