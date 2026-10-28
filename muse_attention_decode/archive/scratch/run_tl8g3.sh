#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py scratch/tl/sub_v276tl8g3.py 8,6,7 scratch/tl/names_8g3fine2.json 2>&1 | grep -v Warn | tail -120
echo DONE
