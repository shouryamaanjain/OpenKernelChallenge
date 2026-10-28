#!/bin/bash
cd /work/muse_attention_decode/scratch/tl
timeout 900 python tl_clk.py sub_v256tl3f2.py 6,7 names_8g3fine2.json 2>&1 | grep -v Warn | grep -E "case| 0 | 4[0-5] | 3[0-5] | 4 C| 5 pro| 6 C0" 
echo DONE
