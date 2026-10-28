#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v287.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 900 python scratch/balproxy2.py 9,11,3,5 sub_v276.py 2>&1 | grep -v Warn | tail -5
flock /work/.gpu.lock timeout 900 python scratch/l2proxy.py 9 150000 sub_v276.py 2>&1 | grep -v Warn | tail -1
echo DONE
