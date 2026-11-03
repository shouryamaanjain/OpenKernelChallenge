#!/bin/bash
# stress the verify shapes, then L2-hot + real timings of v553 vs v554 on v1f (7), v16s (8), v32s (10)
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python3 scratch/hsb/stress.py /work/muse_attention_decode/sub_v554.py 6,7,8,9,10,11 6
for r in 1 2; do
  for c in 7 8 10; do
    flock /work/.gpu.lock timeout 600 python3 scratch/bal/l2proxy_ctx.py $c 60000 80000 /work/muse_attention_decode/sub_v553.py /work/muse_attention_decode/sub_v554.py 2>&1 | grep -E "L2hot|Err|error" 
    flock /work/.gpu.lock timeout 600 python3 scratch/bal/l2proxy_ctx.py $c 1000000000 80000 /work/muse_attention_decode/sub_v553.py /work/muse_attention_decode/sub_v554.py 2>&1 | grep -E "L2hot|Err|error" | sed 's/L2hot/REAL/'
  done
done
echo DONE554
