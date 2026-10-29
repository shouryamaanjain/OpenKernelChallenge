#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 3,5,3,5 sub_v341off.py sub_v341f80.py sub_v341f90.py sub_v341off.py 2>&1 | grep -v Warn | tail -4
echo DONE
