#!/bin/bash
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v325.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror" | cut -c1-100 | sort | uniq -c | head -20
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 1200 python scratch/abtime.py 6,7,8,6,7,8 sub_v315.py sub_v325.py sub_v315.py 2>&1 | grep -v Warn | tail -4
echo DONE
