#!/bin/bash
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v328.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror" | cut -c1-60 | sort | uniq -c | head -20
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 0,1,2,4,6,7,8,0,6,0,6 sub_v315.py sub_v328.py sub_v315.py 2>&1 | grep -v Warn | tail -11
echo DONE
