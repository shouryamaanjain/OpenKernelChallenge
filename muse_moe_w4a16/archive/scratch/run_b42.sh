#!/bin/bash
cd /work/muse_moe_w4a16
echo "== hybcheck sub_v176m (MS1, no CSC)"; python tools/hybcheck_l.py sub_v176m.py 2>&1 | grep -E "pass|FAIL|WATCHDOG" | tail -2
echo "== emu88 A-path compute screen"; timeout 3600 python tools/judge_local.py --no-base --reps 40 --grid 88 --only 1,16,32,8 sub_v155h.py scratch/emu_nt.py scratch/emu_rotred.py scratch/emu_packsc.py scratch/emu_acc4.py scratch/emu_dq3.py 2>&1 | grep -E "A/B|Error|Traceback" | tail -8
echo "== emu84 W: v155h vs v176m (MS1, no CSC)"; timeout 2400 python tools/judge_local.py --no-base --reps 40 --grid 84 --only 128,256 sub_v155h.py sub_v176m.py 2>&1 | grep -E "A/B" | tail -2
echo B42DONE
