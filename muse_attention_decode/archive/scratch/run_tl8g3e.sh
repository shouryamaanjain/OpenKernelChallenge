#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py scratch/tl/sub_v276tl8g3e.py 6,8 scratch/tl/names_8g3epi.json 2>&1 | grep -v Warn | grep -E "case| 9 | 10 | 11 |1[2-6] |2[0-7] "
echo WARM
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk_warm.py scratch/tl/sub_v276tl8g3e.py 6 scratch/tl/names_8g3epi.json 2>&1 | grep -v Warn | grep -E "case| 9 | 10 | 11 |1[2-6] |2[0-7] "
echo DONE
