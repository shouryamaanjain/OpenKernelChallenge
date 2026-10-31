#!/bin/bash
cd /work/muse_moe_w4a16
echo "== emulation grid 96: v150c vs v151 (bs128/256)"; timeout 2400 python tools/judge_local.py --no-base --only 128,256 --reps 40 --grid 96 sub_v150c.py sub_v151.py 2>&1 | grep -vE "^\s*$|Warning|warn" | tail -14
echo "== native grid 132: v150c vs v151 (bs128/256)"; timeout 2400 python tools/judge_local.py --no-base --only 128,256 --reps 40 sub_v150c.py sub_v151.py 2>&1 | grep -vE "^\s*$|Warning|warn" | tail -14
echo B37DONE
