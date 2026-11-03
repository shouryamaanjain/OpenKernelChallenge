#!/bin/bash
cd /work/muse_attention_decode
W=/work/muse_attention_decode
P() { timeout 600 python3 scratch/bal/l2proxy_ctx.py "$@" 2>&1 | grep -E "^ctx |Error|error" ; }
python3 scratch/hsb/stress.py $W/scratch/lr/v556fb.py 1,2,3,5 6
python3 scratch/hsb/stress.py $W/scratch/lr/v556fb3.py 2,4 6
for r in 1 2 3; do
  for c in 1 2 3 5; do
    P $c 1000000000 80000 $W/sub_v555.py $W/scratch/lr/v556fb.py | sed "s/^/c$c REAL  /"
  done
done
