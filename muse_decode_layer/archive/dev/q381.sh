#!/bin/bash
cd /work/muse_decode_layer
for b in 16 32 33 48; do
  flock /work/.gpu.lock timeout 900 python3 dev/_one_nearby.py sub_v381h.py $b full 8 80000 2>&1 | grep -E "ok|FAIL|rror|Trace" | tail -2 | sed "s/^/B$b f: /"
done > dev/q381_ok.log 2>&1
echo DONE >> dev/q381_ok.log
for r in 1 2; do for v in sub_v381h sub_v375h; do
  echo "=== $v r$r"
  python3 dev/kprof.py $v.py 11,9 12 2>&1 | grep -E "^==|^    [01] |Trace|Error" | cut -c1-110
done; done > dev/q381_kprof.log 2>&1
echo DONE >> dev/q381_kprof.log
