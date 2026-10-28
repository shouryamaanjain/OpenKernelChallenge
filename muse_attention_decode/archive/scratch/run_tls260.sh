#!/bin/bash
cd /work/muse_attention_decode/scratch/tl
for v in 256 260; do echo "=== v$v"; timeout 900 python tl_clk.py sub_v${v}tls.py 3,5 names_l1sort260.json 2>&1 | grep -v Warn | tail -40; done
echo DONE
