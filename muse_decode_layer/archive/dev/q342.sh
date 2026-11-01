#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/t342_prk.py sub_v342r.py 2>&1 | grep -E "^T=|rror|Trace|assert|failed" > dev/q342_chk.log
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v342r.py --no-bench 2>&1 | grep -E "PASS|FAIL|Traceback|prepare" | cut -c1-140 > dev/q342_tests.log
for r in 1 2; do for pk in 0 1; do
  MUSE_PRK=$pk TL_SHAPES=d16s,d16f timeout 1500 python dev/tl_local.py dev/tl/tl_v342.py 2>&1 | grep -E "^TL (d|v)" | sed "s/^/PRK=$pk r$r /" >> dev/q342_tl.log
done; done
echo DONE >> dev/q342_tl.log
