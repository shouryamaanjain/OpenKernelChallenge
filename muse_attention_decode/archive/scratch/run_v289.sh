#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_san287.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v289.py 0,1,2,3,4,5,6,7,8,9,10,11 2>&1 | cut -c1-90
cd /work && timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v289.py --no-bench 2>&1 | grep -c "test PASS"
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,7,8,6,7,8,6,7,8 sub_v276.py sub_v289.py 2>&1 | grep -v Warn | tail -9
echo DONE
