#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/q347t2.log 2>/dev/null; do sleep 10; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v348k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q348_tests.log
echo TESTS_DONE >> dev/q348_tests.log
python3 dev/kprof.py sub_v348k.py 4,8,10,11 12 2>&1 | grep -vE "USDT|^\s*$" | cut -c1-120 > dev/q348_kprof.log
echo DONE >> dev/q348_kprof.log
for f in sub_v347k.py sub_v348k.py sub_v347k.py sub_v348k.py; do
  echo "=== $f $(date -u +%H:%M:%S)"
  python3 dev/run_judge.py /work/muse_decode_layer $f --no-tests --sub-only 2>&1 | grep -E "^load" | cut -c1-200
done > dev/q348t.log 2>&1
echo DONE >> dev/q348t.log
