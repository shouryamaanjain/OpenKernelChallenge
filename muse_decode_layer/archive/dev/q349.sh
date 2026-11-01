#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/q348t.log 2>/dev/null; do sleep 10; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v349k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q349_tests.log
echo TESTS_DONE >> dev/q349_tests.log
python3 dev/kprof.py sub_v349k.py 2,3,4,5 12 2>&1 | grep -E "^==|^ +[0-9]+ start" | cut -c1-120 > dev/q349_kprof.log
python3 dev/kprof.py sub_v348k.py 2,3 12 2>&1 | grep -E "^==|^ +[0-9]+ start" | cut -c1-120 >> dev/q349_kprof.log
echo DONE >> dev/q349_kprof.log
