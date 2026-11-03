#!/bin/bash
cd /work/muse_moe_w4a16
echo "== d1 judge grid80 $(date -u +%H:%M:%S)"
timeout 2400 python -u tools/judge_local.py --grid 80 --only 1 --reps 200 sub_v277.py sub_v289.py sub_v293.py sub_v294.py 2>&1 | tail -16
echo "== d1 judge native $(date -u +%H:%M:%S)"
timeout 2400 python -u tools/judge_local.py --only 1 --reps 200 sub_v277.py sub_v289.py sub_v293.py sub_v294.py 2>&1 | tail -16
echo "== done $(date -u +%H:%M:%S)"
