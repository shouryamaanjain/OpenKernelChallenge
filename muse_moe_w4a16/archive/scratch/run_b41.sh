#!/bin/bash
cd /work/muse_moe_w4a16
echo "== emu84 A-path calibration (known H200: AEARLY +1.7..+3.2%, NCW16 0..+1.3%, DEPTHF3 ~+0.3%)"; timeout 3000 python tools/judge_local.py --no-base --reps 40 --grid 84 --only 1,16,32,8 sub_v155h.py scratch/emu_ae.py scratch/emu_n16.py scratch/emu_d3.py 2>&1 | grep -E "A/B|grid|Error|Traceback" | tail -8
echo "== native A-path same set"; timeout 3000 python tools/judge_local.py --no-base --reps 40 --only 1,16,32,8 sub_v155h.py scratch/emu_ae.py scratch/emu_n16.py scratch/emu_d3.py 2>&1 | grep -E "A/B" | tail -4
echo B41DONE
