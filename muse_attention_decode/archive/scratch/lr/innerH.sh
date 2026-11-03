#!/bin/bash
cd /work/muse_attention_decode
W=/work/muse_attention_decode
P() { timeout 900 python3 scratch/bal/l2proxy_ctx.py "$@" 2>&1 | grep -E "^ctx |Error|error" ; }
for ctx in 40000 120000; do
  for c in 0 1 2 3 4 5 6 7 8 9 10 11; do
    P $c 1000000000 $ctx $W/baseline.py $W/sub_v561a.py | sed "s/^/c$c REAL  /"
  done
done
