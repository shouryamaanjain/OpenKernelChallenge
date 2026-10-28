#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v261.py 3,5,1,4 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 600 python scratch/abtime.py 3,5,3,5 sub_v256.py sub_v261.py 2>&1 | tail -6
cd /work/muse_attention_decode/scratch/tl
flock /work/.gpu.lock timeout 900 python tl_clk.py sub_v261tls.py 3,5 names_l1sort260.json 2>&1 | grep -v Warn | tail -36
echo DONE
