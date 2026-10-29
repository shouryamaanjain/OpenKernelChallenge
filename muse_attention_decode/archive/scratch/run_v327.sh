#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py scratch/tl/sub_v327tl8g3e.py 6 scratch/tl/names_8g3epi327.json 2>&1 | grep -v Warn
flock /work/.gpu.lock timeout 1200 python scratch/abtime.py 6,7,8,6,7,8,6,8 sub_v315.py sub_v327.py sub_v315.py 2>&1 | grep -v Warn | tail -8
echo DONE
