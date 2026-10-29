#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 8,10,8,10,8,10 sub_v333.py sub_v333k.py sub_v333.py 2>&1 | grep -v Warn | tail -6
echo DONE
