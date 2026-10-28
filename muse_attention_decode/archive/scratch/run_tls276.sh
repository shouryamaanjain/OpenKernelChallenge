#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/tl/tl_clk.py scratch/tl/sub_v276tls.py 3,5 scratch/tl/names_l1sort276.json 2>&1 | grep -v Warn | tail -50
echo DONE
