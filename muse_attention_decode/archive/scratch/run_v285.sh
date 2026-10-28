#!/bin/bash
cd /work/muse_attention_decode
python scratch/ptxas_stats.py sub_v285.py attn8g3 2>&1 | tail -4
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v284.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v285.py 6,7,8 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,7,8,6,7,8,6,7,8 sub_v276.py sub_v284.py sub_v285.py 2>&1 | grep -v Warn | tail -9
echo DONE
