#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_tlb.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v287.py 3,5,8,1 2>&1 | cut -c1-90
cd /work && timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v287.py --no-bench 2>&1 | grep -c "test PASS"
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 3,5,3,5,3,5 sub_v276.py sub_v287.py 2>&1 | grep -v Warn | tail -6
echo DONE
