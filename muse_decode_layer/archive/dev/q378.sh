#!/bin/bash
cd /work/muse_decode_layer
for b in 32 24 40; do
  flock /work/.gpu.lock timeout 900 python3 dev/_one_nearby.py sub_v378h.py $b sliding 8 80000 2>&1 | grep -E "ok|FAIL|rror|Trace" | tail -1 | sed "s/^/B$b s: /"
done > dev/q378_ok.log 2>&1
flock /work/.gpu.lock timeout 900 python3 dev/_one_nearby.py sub_v378h.py 32 full 8 80000 2>&1 | grep -E "ok|FAIL|rror|Trace" | tail -1 | sed "s/^/B32 f: /" >> dev/q378_ok.log
echo DONE >> dev/q378_ok.log
for r in 1 2; do for v in sub_v378h sub_v376h; do
  echo "=== $v r$r"
  python3 dev/kprof.py $v.py 10,11 12 2>&1 | grep -E "^==|moe_fused|lfin|Trace|Error" | cut -c1-110
done; done > dev/q378_kprof.log 2>&1
echo DONE >> dev/q378_kprof.log
