#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v274.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v275.py 9,11 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 9,11,9,11 sub_v262b.py sub_v275.py 2>&1 | tail -6
echo DONE
