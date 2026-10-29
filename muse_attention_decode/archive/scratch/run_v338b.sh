#!/bin/bash
cd /work
timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v338b.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror" | cut -c1-60 | sort | uniq -c | head -20
cd /work/muse_attention_decode
timeout 900 python scratch/vtest.py sub_v338b.py 6,7,8,9,10,11 2>&1 | grep -v Warn | tail -6
cd scratch; for c in 7 9 10; do timeout 600 flock /work/.gpu.lock python stress.py /work/muse_attention_decode/sub_v338b.py $c 200 2>&1 | tail -1; done; cd ..
flock /work/.gpu.lock timeout 1500 python scratch/abtime.py 6,7,8,10,6,7,8,10 sub_v329.py sub_v338b.py sub_v329.py 2>&1 | grep -v Warn | tail -8
echo DONE
