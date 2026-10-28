#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v276.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 900 python scratch/l2proxy.py 9,11,9,11 150000 sub_v262b.py sub_v275.py 2>&1 | tail -8
echo DONE
