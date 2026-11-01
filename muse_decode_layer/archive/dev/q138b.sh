#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab138.py --no-bench > dev/q138.log 2>&1
echo DONE >> dev/q138.log
python3 dev/kprof.py sub_v347r.py 8,10 12 2>&1 | grep -vE "USDT|^\s*$" | grep -E "^==|bnd7|lfin|moe_fused" | cut -c1-120 > dev/q347b_kprof.log
echo DONE >> dev/q347b_kprof.log
for f in sub_v338k.py sub_v347k.py sub_v338k.py sub_v347k.py; do
  echo "=== $f $(date -u +%H:%M:%S)"
  python3 dev/run_judge.py /work/muse_decode_layer $f --no-tests --sub-only 2>&1 | grep -E "^load" | cut -c1-200
done > dev/q347t2.log 2>&1
echo DONE >> dev/q347t2.log
