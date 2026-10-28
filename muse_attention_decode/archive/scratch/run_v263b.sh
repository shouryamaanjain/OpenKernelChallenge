#!/bin/bash
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v263b.py 6,7,8 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 6,7,8,6,7,8 sub_v262b.py sub_v263a.py sub_v263b.py 2>&1 | tail -8
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v263b.py --no-bench 2>&1 | grep -E "test (PASS|FAIL)" | cut -c1-12 | sort | uniq -c
echo DONE
