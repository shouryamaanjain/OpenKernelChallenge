#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_hyb.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 900 python scratch/abknob.py 10,10 "sub_v276.py" "sub_v276.py:G3_BATCHES=(1,16,32)" 2>&1 | grep -v Warn | tail -6
echo DONE
