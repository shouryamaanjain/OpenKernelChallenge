#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v264t.py 10 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 10,10,10 sub_v262b.py sub_v264t.py 2>&1 | tail -4
echo DONE
