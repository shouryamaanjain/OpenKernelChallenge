#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v262.py 0,6,7,8,10 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 0,6,7,8,10,0,6,7,8,10 sub_v256.py sub_v262.py 2>&1 | tail -12
echo DONE
