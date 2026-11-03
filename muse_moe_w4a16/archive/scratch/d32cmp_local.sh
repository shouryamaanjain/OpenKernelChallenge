#!/bin/bash
cd /work/muse_moe_w4a16
echo "== d32 cmp grid80 $(date -u +%H:%M:%S)"
timeout 2400 python -u tools/judge_local.py --grid 80 --only 32 --extra-bs 24 --reps 100 --no-base sub_v277.py sub_v281.py 2>&1 | tail -14
echo "== done $(date -u +%H:%M:%S)"
