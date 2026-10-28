#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,8,6,8,6,8 sub_v276.py sub_abl1.py sub_abl3.py 2>&1 | grep -v Warn | tail -6
echo DONE
