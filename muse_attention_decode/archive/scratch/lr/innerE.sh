#!/bin/bash
cd /work/muse_attention_decode
W=/work/muse_attention_decode
P() { timeout 600 python3 scratch/bal/l2proxy_ctx.py "$@" 2>&1 | grep -E "^ctx |Error|error" ; }
python3 scratch/hsb/stress.py $W/scratch/lr/v557c4.py 4 4
python3 scratch/hsb/stress.py $W/scratch/lr/v557c4s3.py 4 4
for r in 1 2 3; do
  P 4 1000000000 80000 $W/sub_v557.py $W/scratch/lr/v557c4.py $W/scratch/lr/v557c4s3.py | sed "s/^/c4 REAL  /"
done
