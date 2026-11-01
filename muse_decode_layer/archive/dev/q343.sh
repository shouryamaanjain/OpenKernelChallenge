#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v343r.py --no-bench 2>&1 | grep -E "test PASS|test FAIL|Traceback" | cut -c1-120 > dev/q343_tests.log
SWEEP_SHAPES="24:8:full:4000,24:8:sliding:4000,32:8:sliding:80000,32:8:full:30000,33:8:sliding:4000,40:8:full:4000,17:8:sliding:4000,36:8:full:4000" timeout 2400 python3 dev/robust_sweep2.py sub_v343r.py 2>&1 | grep -E "^\[|SWEEP|Traceback" > dev/q343_sweep.log
for r in 1 2; do for lf in 0 1; do
  MUSE_LF2=$lf TL_SHAPES=v32s,v32f timeout 1500 python dev/tl_local.py dev/tl/tl_v343.py 2>&1 | grep -E "^TL (d|v)" | sed "s/^/LF2=$lf r$r /" >> dev/q343_tl.log
done; done
echo DONE >> dev/q343_tl.log
