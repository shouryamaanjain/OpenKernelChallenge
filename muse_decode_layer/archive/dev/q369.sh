#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v369k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q369_tests.log
echo DONE >> dev/q369_tests.log
for r in 1 2; do for v in k k0; do
  echo "=== $v r$r"
  python3 dev/kprof.py sub_v369$v.py 4,8,10 12 2>&1 | grep -E "^==|moe_fused|lfin|Trace|rror" | cut -c1-110
done; done > dev/q369_kprof.log 2>&1
echo DONE >> dev/q369_kprof.log
