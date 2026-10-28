#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_ic.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 900 python scratch/l2proxy.py 3,9,5,11 150000 sub_v276.py 2>&1 | grep -v Warn | tail -4
flock /work/.gpu.lock timeout 900 python scratch/l2proxy.py 3,9,5,11 60000 sub_v276.py 2>&1 | grep -v Warn | tail -4
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 3,9,5,11 sub_v276.py 2>&1 | grep -v Warn | tail -4
echo DONE
