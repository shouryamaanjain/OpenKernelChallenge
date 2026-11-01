#!/bin/bash
# per-kernel timelines (cold L2, judge-like routing) of the public layer vs ours at T >= 32 and d16/v1
cd /work/muse_decode_layer
for f in xk_layer.py sub_v338r.py; do
  echo "=== $f $(date -u +%H:%M:%S)"
  python3 dev/kprof.py $f 4,5,8,9,10,11,2,6 12 2>&1 | grep -vE "USDT|^\s*$" | cut -c1-200
done
echo DONE
