#!/bin/bash
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v339.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror" | cut -c1-40 | sort | uniq -c | head -5
cd /work/muse_attention_decode
timeout 900 python scratch/vtest.py sub_v339.py 0,1,2,3,4,5,6,7,8,9,10,11 2>&1 | grep -v Warn | awk '{print $1, $2}' | tr '\n' ' '; echo
cd scratch; for c in 9 11 6; do timeout 600 flock /work/.gpu.lock python stress.py /work/muse_attention_decode/sub_v339.py $c 200 2>&1 | tail -1; done
echo DONE
