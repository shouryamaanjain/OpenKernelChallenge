#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v277t.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v278.py 0,1,3,5,6,7,8,9,10,11 2>&1 | cut -c1-90
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v278.py --no-bench 2>&1 | grep -E "test (PASS|FAIL)" | cut -c1-12 | sort | uniq -c
echo DONE
