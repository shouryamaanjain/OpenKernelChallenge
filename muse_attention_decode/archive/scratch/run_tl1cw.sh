#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v283.txt 2>/dev/null; do sleep 5; done
echo COLD
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py scratch/tl/sub_v276tls.py 0,1,2 scratch/tl/names_l1sort276.json 2>&1 | grep -v Warn | grep -vE " 1[12] | 2[56] "
echo WARM
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk_warm.py scratch/tl/sub_v276tls.py 0,1,2 scratch/tl/names_l1sort276.json 2>&1 | grep -v Warn | grep -vE " 1[12] | 2[56] "
echo DONE
