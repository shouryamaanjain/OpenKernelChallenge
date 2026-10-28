#!/bin/bash
cd /work/muse_attention_decode
for v in 238 258; do echo "== v$v"; python scratch/tl/tl_clk.py scratch/tl/sub_v${v}tl3g.py 6,7 scratch/tl/names_8g3b.json 2>&1 | grep -vE "^\s*$"; done
