#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v279k.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v279d.py 3,5 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 3,5,3,5 sub_v276.py sub_v279d.py 2>&1 | grep -v Warn | tail -4
echo DONE
