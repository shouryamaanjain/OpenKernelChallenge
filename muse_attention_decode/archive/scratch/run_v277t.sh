#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_l2p275.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v277t.py 6,7,8 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,7,8,6,7,8 sub_v262b.py sub_v277t.py 2>&1 | tail -8
flock /work/.gpu.lock timeout 900 python scratch/l2proxy.py 7,8,7,8 150000 sub_v262b.py sub_v277t.py 2>&1 | tail -6
echo DONE
