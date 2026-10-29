#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 8,8,8,8 sub_v333.py sub_v333k22.py sub_v333.py 2>&1 | grep -v Warn | tail -4
echo DONE
