#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/q142.log 2>/dev/null; do sleep 15; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_tl353.py --no-bench > dev/qtl353.log 2>&1
echo DONE >> dev/qtl353.log
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_final6.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/qf6_tests.log
echo DONE >> dev/qf6_tests.log
