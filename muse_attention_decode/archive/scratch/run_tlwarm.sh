#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk_warm.py scratch/tl/sub_v276tl8g3.py 6,8 scratch/tl/names_8g3fine2.json 2>&1 | grep -v Warn | grep -E "case|rx landed|cluster merged|push done|loop end|first QK|idx|gathers|inits" 
echo DONE
