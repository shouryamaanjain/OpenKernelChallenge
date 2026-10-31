#!/bin/bash
cd /work/muse_moe_w4a16
for g in 96 88; do echo "== emu$g CSC (all shapes)"; timeout 3000 python tools/judge_local.py --no-base --reps 40 --grid $g sub_v155h.py sub_v161ia.py sub_v172ic.py 2>&1 | grep -E "A/B" | tail -4; done
echo B40DONE
