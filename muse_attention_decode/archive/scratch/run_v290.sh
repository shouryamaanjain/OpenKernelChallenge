#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v287b.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v290.py 6,7,8 2>&1 | cut -c1-90
cd /work && timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v290.py --no-bench 2>&1 | grep -c "test PASS"
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 7,8,7,8,7,8 sub_v289.py sub_v290.py 2>&1 | grep -v Warn | tail -6
echo DONE
