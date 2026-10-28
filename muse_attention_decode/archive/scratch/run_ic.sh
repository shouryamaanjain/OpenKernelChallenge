#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/icache/ic.py 0,6,1,7,2 sub_v276.py 9 2>&1 | grep -v Warn | tail -8
echo DONE
