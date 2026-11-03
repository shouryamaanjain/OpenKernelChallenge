#!/bin/bash
# stress v555 with SP on (v1f / v16s / v32s + all verify), then L2-hot + real: v554 vs v555sp (SP on v16s / v32s) vs v555sp1 (+ v1f)
cd /work/muse_attention_decode
flock /work/.gpu.lock timeout 900 python3 scratch/hsb/stress.py /work/muse_attention_decode/scratch/lr/v555sp1.py 6,7,8,9,10,11 6
for r in 1 2; do
  for c in 7 8 10; do
    flock /work/.gpu.lock timeout 600 python3 scratch/bal/l2proxy_ctx.py $c 60000 80000 /work/muse_attention_decode/sub_v554.py /work/muse_attention_decode/scratch/lr/v555sp.py /work/muse_attention_decode/scratch/lr/v555sp1.py 2>&1 | grep -E "L2hot|Err|error"
    flock /work/.gpu.lock timeout 600 python3 scratch/bal/l2proxy_ctx.py $c 1000000000 80000 /work/muse_attention_decode/sub_v554.py /work/muse_attention_decode/scratch/lr/v555sp.py /work/muse_attention_decode/scratch/lr/v555sp1.py 2>&1 | grep -E "L2hot|Err|error" | sed 's/L2hot/REAL/'
  done
done
echo DONE555
