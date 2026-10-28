#!/bin/bash
cd /work/muse_attention_decode
python scratch/ptxas_stats.py sub_v283.py attn8g3 2>&1 | tail -4
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v283.py 6,7,8,0 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py scratch/tl/sub_v283tl8g3e.py 6 scratch/tl/names_8g3epi.json 2>&1 | grep -v Warn | grep -E "case| 9 | 10 | 11 |1[2-6] |2[0-7] "
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,7,8,6,7,8 sub_v276.py sub_v283.py 2>&1 | grep -v Warn | tail -6
flock /work/.gpu.lock timeout 900 python scratch/icache/ic.py 6,7,8 sub_v283.py 9 2>&1 | grep -v Warn | tail -3
echo DONE
