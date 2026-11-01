#!/bin/bash
# local dry run of the ab147 probe file: 13 tests + the in-prepare d1 probe output
cd /work/muse_decode_layer
while pgrep -f "dev/q359.sh" > /dev/null; do sleep 5; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab147.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace|AB|ratio|decode|B2|A2" | cut -c1-200 > dev/q147.log
echo DONE >> dev/q147.log
