#!/bin/bash
cd /work/muse_attention_decode
python scratch/ptxas_stats.py sub_v291.py attn_kernel 2>&1 | grep -A1 "Li1ELi3E" | grep -v "^--" | tail -8
cd /work && timeout 1500 python harness/run.py muse_attention_decode muse_attention_decode/sub_v291.py --no-bench 2>&1 | grep -E "test (PASS|FAIL)" | grep -c PASS
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 400 python scratch/vtest.py sub_v291.py 3,5,1,0 2>&1 | cut -c1-90
flock /work/.gpu.lock timeout 900 python scratch/abtime.py 3,5,3,5,3,5 sub_v276.py sub_v291.py 2>&1 | grep -v Warn | tail -6
echo DONE
