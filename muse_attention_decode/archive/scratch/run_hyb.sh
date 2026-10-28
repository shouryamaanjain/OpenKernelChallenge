#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/sweep/presort_hyb.py 3,5,3,5 sub_v276.py 4,8,14 2>&1 | grep -v Warn | tail -5
echo DONE
