#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/qf6_tests.log 2>/dev/null; do sleep 15; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_final6m.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/qf6m_tests.log
echo DONE >> dev/qf6m_tests.log
