#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_tl8g3.txt 2>/dev/null; do sleep 5; done
for v in 6 8 11; do flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v282f$v.py 8 2>&1 | cut -c1-90; done
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 8,8,8 sub_v276.py sub_v282f6.py sub_v282f8.py sub_v282f11.py 2>&1 | grep -v Warn | tail -3
echo DONE
