#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1200 python scratch/l2proxy.py 9,11 150000 sub_v331b.py sub_v337b.py sub_v331b.py 2>&1 | grep -v Warn | tail -2
flock /work/.gpu.lock timeout 1200 python scratch/abtime.py 9,11,9,11 sub_v331b.py sub_v337b.py sub_v331b.py 2>&1 | grep -v Warn | tail -4
echo DONE
