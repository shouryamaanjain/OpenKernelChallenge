#!/bin/bash
cd /work/muse_attention_decode
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v275.txt 2>/dev/null; do sleep 5; done
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v276.py 0,1,2,3,4,5 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 0,1,2,4,0,1,2,4 sub_v262b.py sub_v276.py 2>&1 | tail -10
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v276.py --no-bench 2>&1 | grep -E "test (PASS|FAIL)" | cut -c1-12 | sort | uniq -c
echo DONE
