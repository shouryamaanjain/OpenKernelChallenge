#!/bin/bash
cd /work/muse_attention_decode
echo "== GTP23 half / pair-full / random"; python3 scratch/occ/run_gtp3.py 2>&1 | grep -v Warn | tail -8
echo "== G3FL sweep (attn8g3 sliding)"; python3 scratch/abtime.py 8,10,8,10 sub_v373g32.py scratch/sub_v373g32fl6.py scratch/sub_v373g32fl8.py sub_v373g32.py 2>&1 | grep -v Warn | tail -4
