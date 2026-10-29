#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 600 python scratch/tl/tl_clk.py scratch/tl/sub_v334tl1.py 0 scratch/tl/names_l1_320.json 2>&1 | grep -v Warn | tail -16
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 0,0,0,0,0,0 sub_v331b.py sub_v334.py sub_v331b.py 2>&1 | grep -v Warn | tail -6
echo DONE
