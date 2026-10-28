#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v260.py 0,1,2,3,4,5,6,7,8,9,10,11 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 600 python scratch/abtime.py 3,5,3,5 sub_v256.py sub_v260.py 2>&1 | tail -12
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v260.py --no-bench 2>&1 | grep -E "test (PASS|FAIL)" | cut -c1-12 | sort | uniq -c
echo DONE
