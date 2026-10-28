#!/bin/bash
cd /work/muse_attention_decode/scratch/tl
for v in 256 259 256 259; do
  echo "=== v$v"
  timeout 600 python tl_clk.py sub_v${v}tl1.py 0 names_l1m4.json 2>&1 | tail -22
done
echo DONE
