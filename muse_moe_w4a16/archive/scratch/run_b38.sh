#!/bin/bash
cd /work/muse_moe_w4a16
for g in 84 76; do echo "== emulation grid $g: v150c vs v151 (bs128/256)"; timeout 2400 python tools/judge_local.py --no-base --only 128,256 --reps 40 --grid $g sub_v150c.py sub_v151.py 2>&1 | grep -E "verify|A/B" | tail -4; done
echo B38DONE
