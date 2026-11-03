#!/bin/bash
# FB correctness (decode full + d1f) then real-DRAM timing v555 vs v556fb on d1f (1), d16f (3), d32f (5)
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python3 scratch/hsb/stress.py /work/muse_attention_decode/scratch/lr/v556fb.py 1,2,3,5 6
for r in 1 2 3; do
  for c in 1 2 3 5; do
    flock /work/.gpu.lock timeout 600 python3 scratch/bal/l2proxy_ctx.py $c 1000000000 80000 /work/muse_attention_decode/sub_v555.py /work/muse_attention_decode/scratch/lr/v556fb.py 2>&1 | grep -E "L2hot|Err|error" | sed 's/L2hot/REAL/'
  done
done
echo DONE556
