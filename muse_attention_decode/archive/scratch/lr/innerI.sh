#!/bin/bash
cd /work/muse_attention_decode
W=/work/muse_attention_decode
P() { timeout 600 python3 scratch/bal/l2proxy_ctx.py "$@" 2>&1 | grep -E "^ctx |Error|error" ; }
for r in 1 2 3 4; do
  P 6 1000000000 80000 $W/sub_v561.py $W/scratch/l8x/sub_l8x.py | sed "s/^/c6 REAL  /"
done
P 6 60000 80000 $W/sub_v561.py $W/scratch/l8x/sub_l8x.py | sed "s/^/c6 L2hot /"
