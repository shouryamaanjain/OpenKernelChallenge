#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v272.py 3,5,1,0,2 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 3,5,3,5 sub_v262b.py sub_v272.py 2>&1 | tail -6
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v272.py --no-bench 2>&1 | grep -E "test (PASS|FAIL)" | cut -c1-12 | sort | uniq -c
echo DONE
