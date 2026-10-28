#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 300 python scratch/vtest.py sub_v252.py 0,1,2,3,4,5,6,7,8,9,10,11 2>&1 | cut -c1-70
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v252.py --no-bench 2>&1 | grep -E "test (PASS|FAIL)" | cut -c1-12 | sort | uniq -c
