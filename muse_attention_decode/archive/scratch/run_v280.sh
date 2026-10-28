#!/bin/bash
cd /work/muse_attention_decode
python scratch/ptxas_stats.py sub_v280.py attn8q 2>&1 | tail -6
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v280.py 9,11,9 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 9,11,9,11 sub_v276.py sub_v280.py 2>&1 | grep -v Warn | tail -4
flock /work/.gpu.lock timeout 900 python scratch/l2proxy.py 9,11 150000 sub_v276.py sub_v280.py 2>&1 | grep -v Warn | tail -2
echo DONE
