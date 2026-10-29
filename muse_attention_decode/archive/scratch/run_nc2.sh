#!/bin/bash
cd /work/muse_attention_decode
for f in sub_v315tl8g3e2 sub_v318tl8g3e; do echo "== $f"; flock /work/.gpu.lock timeout 600 python scratch/tl/tl_clk.py scratch/tl/$f.py 6 scratch/tl/names_8g3epi315.json 2>&1 | grep -v Warn | tail -13; done
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,6,6,6 sub_v315.py sub_v318.py sub_v315.py 2>&1 | grep -v Warn | tail -4
echo DONE
