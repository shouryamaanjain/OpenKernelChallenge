#!/bin/bash
cd /work/muse_attention_decode/scratch/tl
timeout 900 python tl_clk.py sub_v256tl3f.py 6,7 names_8g3fine.json 2>&1 | grep -v Warn | tail -60
echo DONE
