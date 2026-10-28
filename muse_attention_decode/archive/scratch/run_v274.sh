#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v273.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v274.py 0,1,6,7,8,10 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 0,1,6,7,0,1,6,7 sub_v262b.py sub_v274.py 2>&1 | tail -10
echo DONE
