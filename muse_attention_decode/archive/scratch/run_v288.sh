#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_bal2.txt 2>/dev/null; do sleep 5; done
for st in 5 6; do flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v288s$st.py 2,4,0 2>&1 | cut -c1-90; done
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 2,4,0,2,4,0 sub_v276.py sub_v288s5.py sub_v288s6.py 2>&1 | grep -v Warn | tail -6
echo DONE
