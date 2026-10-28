#!/bin/bash
cd /work/muse_attention_decode
for x in 0 2 3 -3; do echo "SHX=$x"; SHX=$x flock /work/.gpu.lock timeout 900 python scratch/sweep/presort_shx.py 3,5 "sub_v262b.py:SORT_L1=False" 2>&1 | grep -E "decode"; done
echo DONE
