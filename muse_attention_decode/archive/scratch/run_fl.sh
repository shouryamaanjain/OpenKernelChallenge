#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 7,7,7 sub_v262b.py sub_v262fl8.py sub_v262fl12.py sub_v262fl14.py 2>&1 | tail -4
echo DONE
