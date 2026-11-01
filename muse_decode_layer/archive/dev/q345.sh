#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v345r.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q345_tests.log
echo TESTS_DONE >> dev/q345_tests.log
MUSE_XSC6_BOTH=1 python3 dev/kprof_emu.py sub_v345r.py 4,8,10 '_XSC6=0;_XFCI=3;_XCEPI=0;_XPACE=0;_XWPR=0' '' '_XSC6=0;_XFCI=3;_XCEPI=0;_XPACE=0;_XWPR=0' '' '_XSC6=1;_XFCI=3;_XCEPI=0;_XPACE=0;_XWPR=0' '_XSC6=0' --grid 92 --reps 12 2>&1 | grep -vE "USDT|^\s*$" | cut -c1-200 > dev/q345_emu.log
echo DONE >> dev/q345_emu.log
