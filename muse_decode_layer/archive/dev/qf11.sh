#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_final11.py --no-bench 2>&1 | grep -E "PASS|FAIL|Trace" | cut -c1-100 > dev/final11_tests.log
echo DONE >> dev/final11_tests.log
