#!/bin/bash
cd /work/muse_moe_w4a16
echo "== apairseq grid80 $(date -u +%H:%M:%S)"
timeout 2400 python -u tools/judge_local.py --grid 80 --only 8,16 --reps 100 --no-base sub_v285.py scratch/v285a_n16.py scratch/v285a_seq.py 2>&1 | tail -25
echo "== done $(date -u +%H:%M:%S)"
