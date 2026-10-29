#!/bin/bash
cd /work/muse_attention_decode
for f in scratch/tl/sub_v315tl1.py scratch/tl/sub_v328tl1.py; do
echo "== $f"
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py $f 0 scratch/tl/names_l1_320.json 2>&1 | grep -v Warn
done
echo DONE
