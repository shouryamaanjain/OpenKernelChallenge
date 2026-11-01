#!/bin/bash
cd /work/muse_decode_layer
while pgrep -f "dev/q360.sh" > /dev/null; do sleep 5; done
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_xdbg.py --no-bench 2>&1 | grep -E "XDBG|TL |PASS|FAIL|rror|Trace|prepare" | cut -c1-260 > dev/qxdbg.log
echo DONE >> dev/qxdbg.log
