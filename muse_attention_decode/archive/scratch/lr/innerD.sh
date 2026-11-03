#!/bin/bash
cd /work/muse_attention_decode
W=/work/muse_attention_decode
P() { timeout 600 python3 scratch/bal/l2proxy_ctx.py "$@" 2>&1 | grep -E "^ctx |Error|error" ; }
python3 scratch/hsb/stress.py $W/scratch/lr/v557dc.py 6,7,8,9,10,11 6
for r in 1 2; do
  for c in 7 8 10; do
    P $c 60000 80000 $W/sub_v556.py $W/scratch/lr/v557dc.py | sed "s/^/c$c L2hot /"
    P $c 1000000000 80000 $W/sub_v556.py $W/scratch/lr/v557dc.py | sed "s/^/c$c REAL  /"
  done
done
