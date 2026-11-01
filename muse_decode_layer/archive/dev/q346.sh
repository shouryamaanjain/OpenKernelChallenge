#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/q345_emu.log 2>/dev/null; do sleep 10; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v346r.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q346_tests.log
echo TESTS_DONE >> dev/q346_tests.log
python3 dev/kprof.py sub_v346r.py 4,8,9,10,11 12 2>&1 | grep -vE "USDT|^\s*$" | cut -c1-200 > dev/q346_kprof.log
echo DONE >> dev/q346_kprof.log
