#!/bin/bash
cd /work/muse_attention_decode/scratch/tl
timeout 900 python tl_clk.py sub_v256tl1.py 2,4 names_l1m4.json 2>&1 | grep -v Warn | tail -40
echo DONE
