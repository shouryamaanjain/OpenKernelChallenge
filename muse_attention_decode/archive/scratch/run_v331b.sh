#!/bin/bash
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v331b.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror" | cut -c1-60 | sort | uniq -c | head -20
cd /work/muse_attention_decode/scratch
for c in 7 6 8 10; do timeout 600 flock /work/.gpu.lock python stress.py /work/muse_attention_decode/sub_v331b.py $c 300 2>&1 | tail -1; done
echo DONE
