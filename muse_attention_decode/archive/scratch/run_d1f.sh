#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v285.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 900 python scratch/abknob.py 1,1 "sub_v276.py" "sub_v276.py:D1F_K=18" "sub_v276.py:D1F_K=21" "sub_v276.py:D1F_K=7" 2>&1 | grep -v Warn | tail -12
echo DONE
