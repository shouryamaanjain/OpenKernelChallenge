#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 2,4,2,4,2,4 sub_v315.py sub_v330k8.py sub_v330k16.py sub_v315.py 2>&1 | grep -v Warn | tail -6
echo DONE
