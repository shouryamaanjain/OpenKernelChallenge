#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 600 python scratch/tl/tl_clk.py scratch/tl/sub_v332tl.py 7 scratch/tl/names_8g3coop2.json 2>&1 | grep -v Warn | tail -11
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 7,7,7,7 sub_v315.py sub_v332.py sub_v329.py 2>&1 | grep -v Warn | tail -4
echo DONE
