#!/bin/bash
cd /home/ubuntu/okc-work/muse_attention_decode
out=sub_v596.py
docker exec okc bash -lc "cd /work/muse_attention_decode && python3 scratch/argcmp.py /work/muse_attention_decode/sub_v592.py /work/muse_attention_decode/$out" 2>&1 | grep -E "^[0-9]+ DIFF|ALL SAME|DIFFERENT" | cut -c1-300
docker exec okc bash -lc "cd /work/muse_attention_decode && python3 scratch/compile_only.py /work/muse_attention_decode/$out" 2>&1 | grep -E "error|compiled"
docker exec okc bash -lc "cd /work/muse_attention_decode && flock /work/.gpu.lock timeout 1500 python3 scratch/hsb/stress.py /work/muse_attention_decode/$out 0,1,2,3,4,5,6,7,8,9,10,11 4" 2>&1 | tail -2
echo -n "judge tests passed: "; docker exec okc bash -lc "cd /work && timeout 1200 python3 harness/run.py muse_attention_decode muse_attention_decode/$out --no-bench" 2>&1 | grep -c "test PASS"
echo VAL_DONE
